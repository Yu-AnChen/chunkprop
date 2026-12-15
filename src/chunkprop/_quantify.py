"""
Chunked regionprops passes with incremental accumulators.

RAM contract
------------
Morphology pass : dict accumulator — one entry per cell, updated in-place as
                  chunks arrive; no intermediate DataFrames.
Intensity pass  : pre-allocated numpy arrays of length n_cells per mask
                  (indexed by position in the sorted label list, so sparse or
                  huge label IDs cost nothing) — one per intensity property
                  plus one for best-area tracking; updated in-place per chunk.
                  Each image chunk is read once and measured against all
                  masks, so a worker holds one image chunk plus one chunk per
                  mask.

Neither pass materialises more than ``n_jobs`` chunks at once.

Parallelism notes
-----------------
Process-based parallelism (ProcessPoolExecutor / loky) is used for tiled images
so that skimage regionprops — which holds the GIL — actually runs in parallel.

``cache=False`` in regionprops_table was benchmarked and rejected: it produced
slightly lower RAM accumulation between chunks but increased wall-clock time and
did not move the needle on peak RSS because the worker process memory footprint
(chunk data + skimage internals) is the actual bottleneck, not the property cache.
"""

import functools
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext

import h5py
import numpy as np
import pandas as pd
import tifffile
import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import zarr

from ._chunks import iter_chunk_coords, regionprops_table
from ._props import EXTRA_PROPS, MORPHOLOGY_PROPS, NAME_MAP, TAIL_COLS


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
    mask_zarr_dir: str,
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    props: tuple[str, ...],
) -> dict:
    z = zarr.open_array(mask_zarr_dir, mode="r")
    chunk = np.asarray(z[rrs:rre, ccs:cce])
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


def _quantify_masks(
    mask_zarr_dirs: tuple[str, ...],
    chunk_img: np.ndarray,
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    builtin_props: tuple[str, ...],
    extra_prop_names: tuple[str, ...],
) -> list[dict]:
    """Run regionprops for every mask against one already-read image chunk."""
    extra_fns = tuple(EXTRA_PROPS[n] for n in extra_prop_names)
    results = []
    for mask_zarr_dir in mask_zarr_dirs:
        mask_z = zarr.open_array(mask_zarr_dir, mode="r")
        chunk_mask = np.asarray(mask_z[rrs:rre, ccs:cce])
        result = regionprops_table(
            chunk_mask,
            chunk_img,
            properties=builtin_props,
            extra_properties=extra_fns,
        )
        results.append(_to_global(result, rrs, ccs))
    return results


def _intensity_worker_tiled(
    mask_zarr_dirs: tuple[str, ...],
    img_path: str,
    channel_idx: int,
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    builtin_props: tuple[str, ...],
    extra_prop_names: tuple[str, ...],
    channel_axis: int | None,
) -> list[dict]:
    img_z = _open_image(img_path)
    if channel_axis is None:
        chunk_img = np.asarray(img_z[rrs:rre, ccs:cce])
    elif channel_axis == 0:
        chunk_img = np.asarray(img_z[channel_idx, rrs:rre, ccs:cce])
    elif channel_axis == 2:
        chunk_img = np.asarray(img_z[rrs:rre, ccs:cce, channel_idx])
    else:
        raise ValueError(f"Unsupported channel_axis {channel_axis}")
    return _quantify_masks(
        mask_zarr_dirs, chunk_img, rrs, rre, ccs, cce, builtin_props, extra_prop_names
    )


def _intensity_worker_nontiled(
    mask_zarr_dirs: tuple[str, ...],
    full_channel: np.ndarray,
    rrs: int,
    rre: int,
    ccs: int,
    cce: int,
    builtin_props: tuple[str, ...],
    extra_prop_names: tuple[str, ...],
) -> list[dict]:
    """Used for non-tiled TIFFs and HDF5 (full channel already in RAM)."""
    chunk_img = full_channel[rrs:rre, ccs:cce]
    return _quantify_masks(
        mask_zarr_dirs, chunk_img, rrs, rre, ccs, cce, builtin_props, extra_prop_names
    )


# ---------------------------------------------------------------------------- #
#                             Morphology pass                                  #
# ---------------------------------------------------------------------------- #


def morphology_pass(
    mask_zarr_dir: str,
    shape: tuple[int, int],
    chunk_size: int,
    overlap: int,
    extra_mask_props: list[str] | None,
    executor: ProcessPoolExecutor,
) -> pd.DataFrame:
    """
    Compute morphological properties for all cells in the mask.

    Returns a DataFrame with columns matching NAME_MAP output names,
    CellID as the first column.  No DataFrame is built until the end.
    """
    props = list(MORPHOLOGY_PROPS)
    if extra_mask_props:
        props = list(dict.fromkeys(props + extra_mask_props))  # dedup, preserve order

    coords = list(iter_chunk_coords(shape, chunk_size, overlap))

    futures = [
        executor.submit(_morph_worker, mask_zarr_dir, rrs, rre, ccs, cce, tuple(props))
        for rrs, rre, ccs, cce in coords
    ]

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


def intensity_pass(
    mask_zarr_dirs: list[str],
    img_path: str,
    img_format: str,
    hdf5_key: str | None,
    shape: tuple[int, int],
    channel_idx: int,
    channel_name: str,
    chunk_size: int,
    overlap: int,
    valid_labels: list[np.ndarray],
    intensity_props: list[str] | None,
    executor: ProcessPoolExecutor,
    n_jobs: int,
    channel_axis: int | None = None,
) -> list[dict[str, np.ndarray]]:
    """
    Quantify one image channel against every mask.

    Each image chunk is read and decoded once and measured against all masks,
    so adding a mask costs regionprops time but no extra image I/O.

    ``valid_labels[m]`` must be sorted (as returned by the morphology pass for
    mask ``m``). Returns one dict per mask, mapping column name -> 1-D numpy
    array of length ``len(valid_labels[m])``, in the same order.
    """
    # Determine which props to compute
    _props = list(intensity_props or [])
    builtin_props = tuple(
        dict.fromkeys(
            ["label", "area", "intensity_mean"]
            + [p for p in _props if p not in EXTRA_PROPS]
        )
    )
    extra_prop_names = tuple(p for p in _props if p in EXTRA_PROPS)
    mask_dirs = tuple(mask_zarr_dirs)

    # Accumulators indexed by position in valid_labels, one set per mask. One
    # per regionprops_table output key (e.g. 'intensity_mean',
    # 'centroid_weighted-0', 'gini_index'), created on first sight because
    # multi-valued props expand into several keys.
    best_area = [np.zeros(len(v), dtype=np.int64) for v in valid_labels]
    accs: list[dict[str, np.ndarray]] = [{} for _ in valid_labels]

    coords = list(iter_chunk_coords(shape, chunk_size, overlap))

    if img_format == "tiff_tiled":
        # Tiled: use the shared process pool passed from the pipeline.
        # nullcontext leaves the caller-owned executor open after this function returns.
        exec_ctx = nullcontext()
        futures = [
            executor.submit(
                _intensity_worker_tiled,
                mask_dirs,
                img_path,
                channel_idx,
                rrs,
                rre,
                ccs,
                cce,
                builtin_props,
                extra_prop_names,
                channel_axis,
            )
            for rrs, rre, ccs, cce in coords
        ]
    else:
        # Non-tiled TIFF or HDF5: load full channel once, slice per chunk in threads.
        full_channel = _load_full_channel(
            img_path, img_format, hdf5_key, channel_idx, channel_axis
        )
        exec_ctx = ThreadPoolExecutor(max_workers=n_jobs)
        futures = [
            exec_ctx.submit(
                _intensity_worker_nontiled,
                mask_dirs,
                full_channel,
                rrs,
                rre,
                ccs,
                cce,
                builtin_props,
                extra_prop_names,
            )
            for rrs, rre, ccs, cce in coords
        ]

    with exec_ctx:
        with logging_redirect_tqdm():
            # Submission order — see morphology_pass.
            for future in tqdm.tqdm(
                futures,
                desc=f"  {channel_name}",
                leave=False,
                disable=not sys.stderr.isatty(),
            ):
                for m, chunk_result in enumerate(future.result()):
                    _accumulate(chunk_result, valid_labels[m], best_area[m], accs[m])

    # intensity_mean goes under the bare channel name.
    return [
        {
            (channel_name if key == "intensity_mean" else f"{channel_name}_{key}"): acc
            for key, acc in mask_accs.items()
        }
        for mask_accs in accs
    ]


def _accumulate(
    chunk_result: dict,
    valid_labels: np.ndarray,
    best_area: np.ndarray,
    accs: dict[str, np.ndarray],
) -> None:
    """Keep each cell's values from the chunk where its area is largest."""
    if len(chunk_result["label"]) == 0:
        return
    # Same mask as the morphology pass, so every label is present.
    idx = np.searchsorted(valid_labels, chunk_result["label"])
    areas = chunk_result["area"]
    better = areas > best_area[idx]
    win = idx[better]
    if len(win) == 0:
        return

    best_area[win] = areas[better]
    for key, values in chunk_result.items():
        if key in ("label", "area"):
            continue
        if key not in accs:
            accs[key] = np.full(len(valid_labels), np.nan, dtype=np.float64)
        accs[key][win] = values[better]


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
