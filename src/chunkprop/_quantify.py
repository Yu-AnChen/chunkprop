"""
Chunked morphology and intensity passes with incremental accumulators.

Which intensity path runs
-------------------------
=========================  ===========================  ======================
Requested intensity props  Path                         Chunks
=========================  ===========================  ======================
none (default mean),       sum-based mean:              no overlap; sums add
tiled image                ``mean_tasks`` /             up across chunks, so
                           ``collect_means``            whole labels are exact
only pixel-value props     grouped: pixels sorted by    overlapping; each cell
(mean, std, min, max,      label once per chunk, stats  from the chunk where
median, gini, sum), or     per cell's 1-D values        its area is largest
the default on a
non-tiled image
anything else (weighted    regionprops_table            overlapping, as above
centroid, moments, ...)
=========================  ===========================  ======================

Tiled images run chunk-major in a process pool: a task is (chunk, channel
group), reading the mask chunks once and the image one channel at a time.
Non-tiled TIFF and HDF5 load one full channel and run its chunks in threads.

RAM contract
------------
Morphology pass : dict accumulator — one entry per cell, updated in-place as
                  chunks arrive; no intermediate DataFrames.
Intensity pass  : pre-allocated numpy arrays of length n_cells per mask
                  (indexed by position in the sorted label list, so sparse or
                  huge label IDs cost nothing), updated in-place per chunk. A
                  worker holds one chunk per mask plus one image chunk.

Neither pass materialises more than ``n_jobs`` chunks at once.

Parallelism notes
-----------------
Process-based parallelism (ProcessPoolExecutor, spawn) is used for tiled images
so that skimage regionprops — which holds the GIL — actually runs in parallel.

``cache=False`` in regionprops_table was benchmarked and rejected: it produced
slightly lower RAM accumulation between chunks but increased wall-clock time and
did not move the needle on peak RSS because the worker process memory footprint
(chunk data + skimage internals) is the actual bottleneck, not the property cache.
"""

import functools
import logging
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import tifffile
import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import zarr

from ._chunks import iter_chunk_coords, read_mask_chunk, regionprops_table
from ._props import EXTRA_PROPS, MORPHOLOGY_PROPS, NAME_MAP, TAIL_COLS

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------- #
#                               Worker functions                               #
# ---------------------------------------------------------------------------- #

# regionprops_table keys in image coordinates -> axis (0 = row, 1 = col).
# Workers shift them by the chunk origin so results are in global coordinates.
_COORD_KEYS = {
    "centroid-0": 0,
    "centroid-1": 1,
    "centroid_weighted-0": 0,
    "centroid_weighted-1": 1,
    "bbox-0": 0,
    "bbox-1": 1,
    "bbox-2": 0,
    "bbox-3": 1,
}


def _to_global(table: dict, rrs: int, ccs: int) -> dict:
    for key, axis in _COORD_KEYS.items():
        if key in table:
            table[key] = table[key] + (rrs, ccs)[axis]
    return table


def _morph_worker(
    mask_src: str,
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    props: tuple[str, ...],
) -> dict:
    chunk = read_mask_chunk(mask_src, rrs, rre, ccs, cce)
    result = regionprops_table(chunk, properties=props)
    return _to_global(result, rrs, ccs)


@functools.lru_cache(maxsize=None)
def _open_image(img_path: str) -> zarr.Array:
    """
    Open the level-0 image once per worker process and reuse it for every
    chunk and channel. Opening re-parses the TIFF/OME-XML headers: ~40-125 ms
    for a 40-channel pyramid on a network share, times chunks x channels.
    """
    return zarr.open(tifffile.imread(img_path, aszarr=True, level=0), mode="r")


def _read_masks(
    mask_srcs: tuple[str, ...], rrs: int, rre: int, ccs: int, cce: int
) -> list[np.ndarray]:
    return [read_mask_chunk(src, rrs, rre, ccs, cce) for src in mask_srcs]


# Built-in props that depend only on each cell's pixel values, not on where
# the pixels are. With only these (plus EXTRA_PROPS, which use just
# intensity[mask]) a chunk is measured from label-grouped pixels instead of
# regionprops, whose per-cell region objects cost more than the stats.
_VALUE_ONLY_BUILTINS = frozenset(
    [
        "label",
        "area",
        "intensity_mean",
        "intensity_std",
        "intensity_min",
        "intensity_max",
    ]
)


def _group_pixels(
    chunk_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Flat pixel indices of a mask chunk sorted by label, so each cell's pixels
    are one contiguous run. Returns ``(order, labels, starts, counts)``.
    Computed once per chunk and reused for every channel.
    """
    flat = chunk_mask.ravel()
    fg = np.flatnonzero(flat)
    order = fg[np.argsort(flat[fg], kind="stable")]
    sorted_labels = flat[order]
    if sorted_labels.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return order, sorted_labels, empty, empty
    starts = np.flatnonzero(np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
    counts = np.diff(np.r_[starts, sorted_labels.size])
    return order, sorted_labels[starts], starts, counts


def _grouped_table(
    group: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    chunk_img: np.ndarray,
    builtin_props: tuple[str, ...],
    extra_fns: tuple,
) -> dict:
    """
    regionprops_table-like output for value-only props from grouped pixels,
    keys in the same order regionprops_table would give them.
    """
    order, labels, starts, counts = group
    table = {"label": labels, "area": counts.astype(np.float64)}
    if labels.size == 0:
        for key in [*builtin_props[2:], *(fn.__name__ for fn in extra_fns)]:
            table[key] = np.empty(0)
        return table
    values = chunk_img.ravel()[order]
    mean = np.add.reduceat(values, starts, dtype=np.float64) / counts
    for prop in builtin_props[2:]:  # after label, area
        if prop == "intensity_mean":
            table[prop] = mean
        elif prop == "intensity_std":  # population std, as np.std / skimage
            dev = values - np.repeat(mean, counts)
            table[prop] = np.sqrt(np.add.reduceat(dev * dev, starts) / counts)
        elif prop == "intensity_min":
            table[prop] = np.minimum.reduceat(values, starts).astype(np.float64)
        elif prop == "intensity_max":
            table[prop] = np.maximum.reduceat(values, starts).astype(np.float64)
        else:
            raise ValueError(f"{prop!r} is not computed on the grouped path")
    # Extra props take (mask, intensity) and use only intensity[mask]; each
    # cell's values are already one 1-D run, so the "mask" selects all of it.
    everything = slice(None)
    for fn in extra_fns:
        table[fn.__name__] = np.array(
            [fn(everything, values[s : s + c]) for s, c in zip(starts, counts)],
            dtype=np.float64,
        )
    return table


def _quantify_masks(
    chunk_masks: list[np.ndarray],
    chunk_img: np.ndarray,
    rrs: int,
    ccs: int,
    builtin_props: tuple[str, ...],
    extra_prop_names: tuple[str, ...],
    groups: list | None = None,
) -> list[dict]:
    """
    Measure every mask chunk against one image chunk: from ``groups``
    (``_group_pixels`` per mask) for value-only props, else regionprops.
    """
    extra_fns = tuple(EXTRA_PROPS[n] for n in extra_prop_names)
    if groups is not None:
        return [_grouped_table(g, chunk_img, builtin_props, extra_fns) for g in groups]
    return [
        _to_global(
            regionprops_table(
                chunk_mask,
                chunk_img,
                properties=builtin_props,
                extra_properties=extra_fns,
            ),
            rrs,
            ccs,
        )
        for chunk_mask in chunk_masks
    ]


def _read_channel(
    img_path: str,
    channel_idx: int,
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    channel_axis: int | None,
) -> np.ndarray:
    img_z = _open_image(img_path)
    if channel_axis is None:
        return np.asarray(img_z[rrs:rre, ccs:cce])
    if channel_axis == 0:
        return np.asarray(img_z[channel_idx, rrs:rre, ccs:cce])
    if channel_axis == 2:
        return np.asarray(img_z[rrs:rre, ccs:cce, channel_idx])
    raise ValueError(f"Unsupported channel_axis {channel_axis}")


def _mean_worker_tiled(
    mask_srcs: tuple[str, ...],
    img_path: str,
    channel_idxs: tuple[int, ...],
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    channel_axis: int | None,
    count_pixels: bool,
) -> tuple[tuple[int, ...], list[tuple]]:
    """
    Per-label pixel counts and per-channel intensity sums for one chunk (no
    overlap needed: sums from different chunks add up exactly).
    Returns ``(channel_idxs, per_mask)`` with, per mask,
    ``(labels, counts or None, [sums per channel])``, label 0 dropped. Counts
    are returned only if ``count_pixels`` (one channel group per chunk).
    """
    per_mask = []  # (bins, n_bins, selected bins) per mask
    results = []
    for chunk_mask in _read_masks(mask_srcs, rrs, rre, ccs, cce):
        flat = chunk_mask.ravel()
        if flat.size and flat.max() > flat.size:
            # Huge label IDs: bin by position among this chunk's labels.
            uniq, bins = np.unique(flat, return_inverse=True)
            counts = np.bincount(bins, minlength=len(uniq))
            sel = np.flatnonzero(uniq != 0)
            labels = uniq[sel]
        else:
            bins = flat.astype(np.intp, copy=False)  # bincount rejects uint64
            counts = np.bincount(bins)
            sel = np.flatnonzero(counts)
            sel = sel[sel != 0]
            labels = sel
        per_mask.append((bins, len(counts), sel))
        results.append((labels, counts[sel] if count_pixels else None, []))

    for channel_idx in channel_idxs:
        chunk_img = _read_channel(
            img_path, channel_idx, rrs, rre, ccs, cce, channel_axis
        )
        weights = chunk_img.ravel()
        for (bins, n_bins, sel), (_, _, sums) in zip(per_mask, results):
            sums.append(np.bincount(bins, weights=weights, minlength=n_bins)[sel])
    return channel_idxs, results


def _intensity_worker_tiled(
    mask_srcs: tuple[str, ...],
    img_path: str,
    channel_idxs: tuple[int, ...],
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    builtin_props: tuple[str, ...],
    extra_prop_names: tuple[str, ...],
    grouped: bool,
    channel_axis: int | None,
) -> list[list[dict]]:
    """
    Quantify a group of channels in one chunk. The mask chunks are read once
    and reused for every channel; only one channel chunk is held at a time.
    Returns ``results[channel][mask]``.
    """
    chunk_masks = _read_masks(mask_srcs, rrs, rre, ccs, cce)
    groups = [_group_pixels(m) for m in chunk_masks] if grouped else None
    results = []
    for channel_idx in channel_idxs:
        chunk_img = _read_channel(
            img_path, channel_idx, rrs, rre, ccs, cce, channel_axis
        )
        results.append(
            _quantify_masks(
                chunk_masks,
                chunk_img,
                rrs,
                ccs,
                builtin_props,
                extra_prop_names,
                groups,
            )
        )
    return results


def _intensity_worker_nontiled(
    mask_srcs: tuple[str, ...],
    full_channel: np.ndarray,
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    builtin_props: tuple[str, ...],
    extra_prop_names: tuple[str, ...],
    grouped: bool,
) -> list[list[dict]]:
    """Used for non-tiled TIFFs and HDF5 (full channel already in RAM)."""
    chunk_masks = _read_masks(mask_srcs, rrs, rre, ccs, cce)
    chunk_img = full_channel[rrs:rre, ccs:cce]
    groups = [_group_pixels(m) for m in chunk_masks] if grouped else None
    return [
        _quantify_masks(
            chunk_masks, chunk_img, rrs, ccs, builtin_props, extra_prop_names, groups
        )
    ]


# ---------------------------------------------------------------------------- #
#                             Morphology pass                                  #
# ---------------------------------------------------------------------------- #


def morphology_tasks(
    mask_src: str,
    shape: tuple[int, int],
    chunk_size: int,
    overlap: int,
    extra_mask_props: list[str] | None,
) -> list[tuple]:
    """``(fn, *args)`` per overlapping chunk, for ``executor.submit``."""
    props = list(MORPHOLOGY_PROPS)
    if extra_mask_props:
        props = list(dict.fromkeys(props + extra_mask_props))  # dedup, preserve order
    return [
        (_morph_worker, mask_src, rrs, rre, ccs, cce, tuple(props))
        for rrs, rre, ccs, cce in iter_chunk_coords(shape, chunk_size, overlap)
    ]


def collect_morphology(futures: list) -> pd.DataFrame:
    """
    Merge morphology chunk results (futures of ``morphology_tasks``, in
    submission order) into one row per cell.

    Returns a DataFrame with columns matching NAME_MAP output names,
    CellID as the first column.  No DataFrame is built until the end.
    """
    # Dict accumulator: label -> property dict (largest area seen wins)
    acc: dict[int, dict] = {}

    # Consume in submission order, not completion order: when no chunk holds a
    # whole cell (cell larger than the overlap cap), equal-area pieces tie, and
    # a fixed order makes both passes pick the same piece on every run.
    with logging_redirect_tqdm():
        for future in tqdm.tqdm(
            futures,
            desc="morphology",
            disable=not sys.stderr.isatty(),
        ):
            chunk_result = future.result()
            labels = chunk_result["label"]
            areas = chunk_result["area"]
            n = len(labels)
            if n == 0:
                continue
            for i in range(n):
                lbl = int(labels[i])
                area = int(areas[i])
                if lbl == 0:
                    continue
                existing = acc.get(lbl)
                if existing is None or area > existing["area"]:
                    acc[lbl] = {k: chunk_result[k][i] for k in chunk_result}

    if not acc:
        raise RuntimeError("No labelled cells found in mask.")

    # Build DataFrame in one allocation from numpy arrays
    keys = list(next(iter(acc.values())).keys())
    arrays = {k: np.array([acc[lbl][k] for lbl in sorted(acc)]) for k in keys}

    # Rename and reorder columns
    df = pd.DataFrame(
        {NAME_MAP.get(k, k): arrays[k] for k in keys},
    )
    # CellID must come from 'label' key
    df = _reorder_columns(df)
    return df


# ---------------------------------------------------------------------------- #
#                             Intensity pass                                   #
# ---------------------------------------------------------------------------- #


# Fewest channel groups that still give each worker this many tasks: every
# channel in a group shares one mask read, but too few tasks leave workers idle
# while the last chunks finish.
_TASKS_PER_WORKER = 8


def _channel_groups(
    n_channels: int, n_chunks: int, n_jobs: int
) -> list[tuple[int, ...]]:
    n_groups = min(n_channels, max(1, -(-_TASKS_PER_WORKER * n_jobs // n_chunks)))
    return [
        tuple(int(c) for c in group)
        for group in np.array_split(np.arange(n_channels), n_groups)
    ]


def intensity_pass(
    mask_srcs: list[str],
    img_path: str,
    img_format: str,
    hdf5_key: str | None,
    shape: tuple[int, int],
    channel_names: list[str],
    chunk_size: int,
    overlap: int,
    valid_labels: list[np.ndarray],
    intensity_props: list[str] | None,
    executor: ProcessPoolExecutor,
    n_jobs: int,
    channel_axis: int | None = None,
) -> list[dict[str, np.ndarray]]:
    """
    Quantify every channel against every mask.

    Overlapping chunks, measured from label-grouped pixels when only
    pixel-value props are requested, else with regionprops (see the module
    docstring). When only the default ``intensity_mean`` is requested on a
    tiled image the pipeline uses ``mean_tasks`` / ``collect_means`` instead.

    Tiled images run chunk-major: each task covers one chunk and a group of
    channels, reading the mask chunks once and the image one channel at a
    time, and measuring each image chunk against all masks. Non-tiled TIFF and
    HDF5 load a full channel at a time, so they run channel by channel.

    ``valid_labels[m]`` must be sorted (as returned by the morphology pass for
    mask ``m``). Returns one dict per mask, mapping column name -> 1-D numpy
    array of length ``len(valid_labels[m])``, columns in channel order.
    """
    _props = list(intensity_props or [])
    builtin_props = tuple(
        dict.fromkeys(
            ["label", "area", "intensity_mean"]
            + [p for p in _props if p not in EXTRA_PROPS]
        )
    )
    extra_prop_names = tuple(p for p in _props if p in EXTRA_PROPS)
    # Only pixel-value props requested: measure from label-grouped pixels.
    grouped = _VALUE_ONLY_BUILTINS.issuperset(builtin_props)
    props = (builtin_props, extra_prop_names, grouped)
    mask_dirs = tuple(mask_srcs)
    coords = list(iter_chunk_coords(shape, chunk_size, overlap))
    n_channels = len(channel_names)

    # accs[mask][channel]: regionprops_table output key (e.g. 'intensity_mean',
    # 'centroid_weighted-0', 'gini_index') -> array indexed by position in
    # valid_labels[mask], created on first sight because multi-valued props
    # expand into several keys.
    accs: list[list[dict[str, np.ndarray]]] = [
        [{} for _ in range(n_channels)] for _ in valid_labels
    ]

    if img_format == "tiff_tiled":
        groups = _channel_groups(n_channels, len(coords), n_jobs)
        log.info(
            "Intensity pass (%s): %d chunks x %d channel group(s)",
            "grouped pixel values" if grouped else "regionprops",
            len(coords),
            len(groups),
        )
        futures = [
            (
                group,
                executor.submit(
                    _intensity_worker_tiled,
                    mask_dirs,
                    img_path,
                    group,
                    *chunk,
                    *props,
                    channel_axis,
                ),
            )
            for chunk in coords
            for group in groups
        ]
        _consume(futures, valid_labels, accs, "intensity")
    else:
        # Non-tiled TIFF or HDF5: load full channel once, slice per chunk in threads.
        for ch, name in enumerate(channel_names):
            log.info("Channel %d/%d: %s", ch + 1, n_channels, name)
            full_channel = _load_full_channel(
                img_path, img_format, hdf5_key, ch, channel_axis
            )
            with ThreadPoolExecutor(max_workers=n_jobs) as pool:
                futures = [
                    (
                        (ch,),
                        pool.submit(
                            _intensity_worker_nontiled,
                            mask_dirs,
                            full_channel,
                            *chunk,
                            *props,
                        ),
                    )
                    for chunk in coords
                ]
                _consume(futures, valid_labels, accs, f"  {name}")

    # intensity_mean goes under the bare channel name.
    return [
        {
            (name if key == "intensity_mean" else f"{name}_{key}"): acc
            for name, channel_accs in zip(channel_names, mask_accs)
            for key, acc in channel_accs.items()
        }
        for mask_accs in accs
    ]


def mean_tasks(
    mask_srcs: list[str],
    img_path: str,
    shape: tuple[int, int],
    n_channels: int,
    chunk_size: int,
    n_jobs: int,
    channel_axis: int | None,
) -> list[tuple]:
    """
    ``(fn, *args)`` per (chunk, channel group) for the sum-based mean: chunks
    are tile-aligned with no overlap, since sums from different chunks add up
    exactly. Tasks need no morphology results, so they can run alongside it.
    """
    coords = list(iter_chunk_coords(shape, chunk_size, overlap=0))
    groups = _channel_groups(n_channels, len(coords), n_jobs)
    log.info(
        "Intensity pass (sum-based mean): %d chunks x %d channel group(s)",
        len(coords),
        len(groups),
    )
    mask_dirs = tuple(mask_srcs)
    return [
        (
            _mean_worker_tiled,
            mask_dirs,
            img_path,
            group,
            *chunk,
            channel_axis,
            g == 0,  # count each chunk's pixels in its first channel group only
        )
        for chunk in coords
        for g, group in enumerate(groups)
    ]


def collect_means(
    futures: list,
    channel_names: list[str],
    valid_labels: list[np.ndarray],
    areas: list[np.ndarray],
) -> list[dict[str, np.ndarray]]:
    """
    Mean intensity as (sum of pixel values) / (pixel count) from the futures
    of ``mean_tasks``, over every pixel of each label.

    The pixel count differs from the morphology pass's Area when a label is
    split: a cell larger than the overlap cap, or one label used in separate
    places. Morphology then describes the largest piece while the mean covers
    the whole label (as whole-image regionprops / mcquant does); this warns
    with the affected CellIDs.
    """
    counts = [np.zeros(len(v), dtype=np.int64) for v in valid_labels]
    sums = [np.zeros((len(channel_names), len(v))) for v in valid_labels]
    with logging_redirect_tqdm():
        for future in tqdm.tqdm(
            futures, desc="intensity", leave=False, disable=not sys.stderr.isatty()
        ):
            group, per_mask = future.result()
            for m, (labels, chunk_counts, chunk_sums) in enumerate(per_mask):
                idx = np.searchsorted(valid_labels[m], labels)
                if chunk_counts is not None:
                    counts[m][idx] += chunk_counts
                for ch, channel_sums in zip(group, chunk_sums):
                    sums[m][ch, idx] += channel_sums

    for m, (c, a) in enumerate(zip(counts, areas)):
        split = valid_labels[m][c != a]
        if len(split):
            shown = ", ".join(str(i) for i in split[:10])
            more = f" and {len(split) - 10} more" if len(split) > 10 else ""
            warnings.warn(
                f"Mask {m}: {len(split)} cell(s) are split (larger than the chunk "
                f"overlap, or one label used in separate places): CellID {shown}"
                f"{more}. Their mean intensity covers every pixel of the label; "
                "Area and other morphology describe the largest piece.",
                UserWarning,
                stacklevel=2,
            )
    return [
        {name: s[ch] / c for ch, name in enumerate(channel_names)}
        for s, c in zip(sums, counts)
    ]


def _consume(
    futures: list,
    valid_labels: list[np.ndarray],
    accs: list[list[dict[str, np.ndarray]]],
    desc: str,
) -> None:
    """
    Fold (channel group, future) results into ``accs``, keeping each cell's
    values from the chunk where its area is largest. All channels of a task
    share one mask chunk, so they share one winner decision.
    """
    # Largest area seen so far, per (mask, channel group).
    best_area: dict[tuple, np.ndarray] = {}
    with logging_redirect_tqdm():
        # Submission order — see collect_morphology.
        for group, future in tqdm.tqdm(
            futures, desc=desc, leave=False, disable=not sys.stderr.isatty()
        ):
            per_channel = future.result()
            for m, labels in enumerate(valid_labels):
                first = per_channel[0][m]
                if len(first["label"]) == 0:
                    continue
                # Same mask as the morphology pass, so every label is present.
                idx = np.searchsorted(labels, first["label"])
                areas = first["area"]
                best = best_area.setdefault(
                    (m, group), np.zeros(len(labels), dtype=np.int64)
                )
                better = areas > best[idx]
                win = idx[better]
                if len(win) == 0:
                    continue
                best[win] = areas[better]
                for ch, per_mask in zip(group, per_channel):
                    channel_accs = accs[m][ch]
                    for key, values in per_mask[m].items():
                        if key in ("label", "area"):
                            continue
                        if key not in channel_accs:
                            channel_accs[key] = np.full(
                                len(labels), np.nan, dtype=np.float64
                            )
                        channel_accs[key][win] = values[better]


def _load_full_channel(
    img_path: str,
    img_format: str,
    hdf5_key: str | None,
    channel_idx: int,
    channel_axis: int | None,
) -> np.ndarray:
    if img_format == "hdf5":
        with h5py.File(img_path, "r") as f:
            return np.asarray(f[hdf5_key][0, :, :, channel_idx])
    # Non-tiled TIFF: channel_axis == 0 means each channel is a separate page;
    # channel_axis == 2 (YXC) means channels are interleaved in a single page.
    if channel_axis is None:
        return tifffile.imread(img_path)
    elif channel_axis == 0:
        return tifffile.imread(img_path, key=channel_idx)
    else:
        return tifffile.imread(img_path)[..., channel_idx]


# ---------------------------------------------------------------------------- #
#                            Column ordering                                   #
# ---------------------------------------------------------------------------- #


def _reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Place CellID first, morphology tail last, intensity columns in the middle.
    Matches ori's histoCAT convention.
    """
    tail = [c for c in TAIL_COLS if c in df.columns]
    middle = [c for c in df.columns if c not in ("CellID",) + TAIL_COLS]
    ordered = ["CellID"] + middle + tail
    return df[ordered]


def build_output(
    morph_df: pd.DataFrame,
    channel_arrays: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Combine morphology DataFrame with per-channel intensity arrays.

    ``channel_arrays`` maps column_name -> 1-D array of length len(valid_labels).
    All arrays are assembled into a single new DataFrame (one allocation).
    """
    # Collect all column data as numpy arrays to avoid CoW copies
    all_arrays: dict[str, np.ndarray] = {}

    # Intensity columns first (will be reordered later)
    for col, arr in channel_arrays.items():
        all_arrays[col] = arr

    # Morphology columns
    for col in morph_df.columns:
        all_arrays[col] = morph_df[col].to_numpy()

    result = pd.DataFrame(all_arrays)
    return _reorder_columns(result)
