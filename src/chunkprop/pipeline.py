"""
Pipeline: orchestrates mask preparation (tiled masks read in place, others
converted to zarr), overlap computation, the morphology and intensity passes
in one process pool, and CSV/parquet output.
"""

import logging
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ._chunks import (
    close_mask_tiffs,
    compute_chunk_size,
    compute_overlap,
    mask_reads_in_place,
    mask_to_zarr,
)
from ._io import get_img_metadata, load_marker_csv, validate_masks, write_table
from ._props import (
    INTENSITY_PROPS_ALLOWED,
    MASK_PROPS_ALLOWED,
    apply_precision,
    validate_props,
)
from ._quantify import (
    build_output,
    collect_means,
    collect_morphology,
    intensity_pass,
    mean_tasks,
    morphology_tasks,
)

log = logging.getLogger(__name__)


class Pipeline:
    """
    Parameters
    ----------
    mask_paths : list of str
        Paths to segmentation mask TIFFs (integer labels, one per mask type).
    img_path : str
        Path to multichannel OME-TIFF or HDF5 image.
    marker_csv_path : str
        CSV with channel names (``marker_name`` column or legacy single-column).
    output_dir : str
        Directory for output files.
    mask_props : list of str, optional
        Extra morphological properties to compute (skimage names).
    intensity_props : list of str, optional
        Extra intensity properties beyond ``intensity_mean``
        (e.g. ``gini_index``, ``intensity_median``, ``intensity_sum``).
    n_jobs : int
        Number of parallel workers.
    chunk_size : int, optional
        Override the automatic chunk size (must be divisible by 16).
    output_format : {'csv', 'parquet'}
        Output file format.
    """

    def __init__(
        self,
        mask_paths: list[str],
        img_path: str,
        marker_csv_path: str,
        output_dir: str,
        mask_props: list[str] | None = None,
        intensity_props: list[str] | None = None,
        n_jobs: int = 4,
        chunk_size: int | None = None,
        output_format: str = "csv",
    ) -> None:
        validate_props(mask_props, MASK_PROPS_ALLOWED, "mask")
        validate_props(intensity_props, INTENSITY_PROPS_ALLOWED, "intensity")
        mask_shape = validate_masks(mask_paths)

        self.mask_paths = mask_paths
        self.img_path = img_path
        self.marker_csv_path = marker_csv_path
        self.output_dir = output_dir
        self.mask_props = mask_props
        self.intensity_props = intensity_props
        self.n_jobs = n_jobs
        self.output_format = output_format

        img_meta = get_img_metadata(img_path)
        channel_names = load_marker_csv(marker_csv_path)

        n_img_channels = img_meta["n_channels"]
        n_names = len(channel_names)
        if n_names != n_img_channels:
            raise ValueError(
                f"Channel name count ({n_names}) does not match "
                f"image channel count ({n_img_channels}) in {img_path}."
            )
        if tuple(img_meta["shape"]) != tuple(mask_shape):
            raise ValueError(
                f"Image spatial shape {img_meta['shape']} does not match "
                f"mask shape {mask_shape}."
            )

        self._img_meta = img_meta
        self._channel_names = channel_names
        self._mask_shape = mask_shape
        self._chunk_size = compute_chunk_size(img_meta["tile_size"], chunk_size)

        # Determine image read mode for intensity workers
        if img_meta["format"] == "hdf5":
            self._img_mode = "hdf5"
        elif img_meta["tile_size"] is not None:
            self._img_mode = "tiff_tiled"
        else:
            self._img_mode = "tiff_nontiled"

        log.info(
            "Image: %d channels, shape %s, tile_size=%s, chunk_size=%d, mode=%s",
            img_meta["n_channels"],
            img_meta["shape"],
            img_meta["tile_size"],
            self._chunk_size,
            self._img_mode,
        )

    def run(self) -> None:
        try:
            self._run()
        finally:
            close_mask_tiffs()  # opened here by the overlap scan / thread paths

    def _run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Prepare every mask first so one image pass can serve them all:
            # tiled masks are read in place, others converted to zarr.
            mask_srcs = []
            overlaps = []
            for i, mask_path in enumerate(self.mask_paths):
                name = os.path.basename(mask_path)
                if mask_reads_in_place(mask_path, self._chunk_size):
                    log.info("Reading tiled mask in place: %s", name)
                    mask_src = mask_path
                else:
                    log.info("Converting mask to zarr store: %s", name)
                    mask_src = os.path.join(tmp_dir, f"mask{i}.zarr")
                    mask_to_zarr(mask_path, self._chunk_size, mask_src)
                overlaps.append(
                    compute_overlap(
                        mask_src, self._mask_shape, self._chunk_size, self.n_jobs
                    )
                )
                mask_srcs.append(mask_src)

            # All masks share the same chunk windows, so use the largest
            # overlap: extra context never changes a whole cell's result. The
            # morphology pass uses the same windows as the intensity pass, so
            # cells larger than the overlap cap still resolve to the same piece.
            overlap = max(overlaps)
            log.info("Overlap: %d px (per mask: %s)", overlap, overlaps)

            # One process pool shared by morphology and every intensity pass.
            # Spawn on every platform: workers open their own file handles.
            # Forked workers would inherit the parent's open mask TIFFs and
            # race on their shared file offset (Linux default before 3.14).
            with ProcessPoolExecutor(
                max_workers=self.n_jobs,
                mp_context=multiprocessing.get_context("spawn"),
            ) as executor:
                try:
                    morph_dfs, channel_arrays = self._quantify(
                        executor, mask_srcs, overlap
                    )
                except BaseException:
                    # Don't wait for the queued tasks of a run that failed.
                    executor.shutdown(cancel_futures=True)
                    raise

        for mask_path, morph_df, arrays in zip(
            self.mask_paths, morph_dfs, channel_arrays
        ):
            # Build final DataFrame (one allocation, outside tempdir)
            result = apply_precision(build_output(morph_df, arrays))
            out_path = write_table(
                result,
                self.output_dir,
                mask_path,
                self.img_path,
                self.output_format,
            )
            log.info("Written: %s", out_path)

    def _quantify(
        self, executor: ProcessPoolExecutor, mask_srcs: list[str], overlap: int
    ) -> tuple[list, list]:
        """Morphology and intensity for every mask; returns (morph_dfs, arrays)."""
        # Default output on a tiled image: sum-based mean, which needs no
        # morphology results and can run alongside it.
        sum_mean = not self.intensity_props and self._img_mode == "tiff_tiled"

        morph_tasks = [
            morphology_tasks(
                d, self._mask_shape, self._chunk_size, overlap, self.mask_props
            )
            for d in mask_srcs
        ]
        m_tasks = (
            mean_tasks(
                mask_srcs,
                self.img_path,
                self._mask_shape,
                len(self._channel_names),
                self._chunk_size,
                self.n_jobs,
                self._img_meta["channel_axis"],
            )
            if sum_mean
            else []
        )
        # Interleave submissions: mean tasks mostly wait on image reads
        # (network-bound on a share) while morphology tasks are
        # CPU-bound on the local mask store, so running them side by
        # side hides most of the morphology time.
        morph_futs, mean_futs = _submit_interleaved(
            executor, [t for ts in morph_tasks for t in ts], m_tasks
        )

        morph_dfs = []
        start = 0
        for mask_path, ts in zip(self.mask_paths, morph_tasks):
            morph_df = collect_morphology(morph_futs[start : start + len(ts)])
            start += len(ts)
            log.info(
                "%s: %d cells (max label: %d)",
                os.path.basename(mask_path),
                len(morph_df),
                int(morph_df["CellID"].max()),
            )
            morph_dfs.append(morph_df)
        valid_labels = [df["CellID"].to_numpy(dtype=np.int64) for df in morph_dfs]

        if sum_mean:
            channel_arrays = collect_means(
                mean_futs,
                self._channel_names,
                valid_labels,
                [df["Area"].to_numpy() for df in morph_dfs],
            )
        else:
            channel_arrays = intensity_pass(
                mask_srcs=mask_srcs,
                img_path=self.img_path,
                img_format=self._img_mode,
                hdf5_key=self._img_meta["hdf5_key"],
                shape=self._mask_shape,
                channel_names=self._channel_names,
                chunk_size=self._chunk_size,
                overlap=overlap,
                valid_labels=valid_labels,
                intensity_props=self.intensity_props,
                executor=executor,
                n_jobs=self.n_jobs,
                channel_axis=self._img_meta["channel_axis"],
            )
        return morph_dfs, channel_arrays


def _submit_interleaved(executor, a: list[tuple], b: list[tuple]):
    """
    Submit two task lists spread evenly through each other (by fractional
    position, so a list twice as long gets two tasks per task of the other);
    return their futures as two lists, each in its own order.
    """
    tagged = [((i + 0.5) / len(a), 0, t) for i, t in enumerate(a)]
    tagged += [((i + 0.5) / len(b), 1, t) for i, t in enumerate(b)]
    futures = ([], [])
    for _, which, task in sorted(tagged, key=lambda x: x[:2]):
        futures[which].append(executor.submit(*task))
    return futures
