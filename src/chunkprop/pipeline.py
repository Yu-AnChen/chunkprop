"""
Pipeline: orchestrates mask loading, zarr conversion, overlap computation,
morphology pass, per-channel intensity passes, and CSV/parquet output.
"""

import logging
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ._chunks import compute_chunk_size, compute_overlap, mask_to_zarr
from ._io import get_img_metadata, load_marker_csv, validate_masks, write_table
from ._props import (
    INTENSITY_PROPS_ALLOWED,
    MASK_PROPS_ALLOWED,
    apply_precision,
    validate_props,
)
from ._quantify import build_output, intensity_pass, morphology_pass

log = logging.getLogger(__name__)


class Pipeline:
    """
    Parameters
    ----------
    mask_paths : list of str
        Paths to segmentation mask TIFFs (int32, one per mask type).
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
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Convert every mask first so one image pass can serve them all.
            mask_zarr_dirs = []
            overlaps = []
            for i, mask_path in enumerate(self.mask_paths):
                log.info(
                    "Converting mask to zarr store: %s", os.path.basename(mask_path)
                )
                mask_zarr_dir = os.path.join(tmp_dir, f"mask{i}.zarr")
                mask_to_zarr(mask_path, self._chunk_size, mask_zarr_dir)
                overlaps.append(
                    compute_overlap(
                        mask_zarr_dir, self._mask_shape, self._chunk_size, self.n_jobs
                    )
                )
                mask_zarr_dirs.append(mask_zarr_dir)

            # All masks share the same chunk windows, so use the largest
            # overlap: extra context never changes a whole cell's result. The
            # morphology pass uses the same windows as the intensity pass, so
            # cells larger than the overlap cap still resolve to the same piece.
            overlap = max(overlaps)
            log.info("Overlap: %d px (per mask: %s)", overlap, overlaps)

            # Single process pool shared across morphology + all intensity passes
            # to avoid per-channel process spawn overhead.
            with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
                morph_dfs = []
                for mask_path, mask_zarr_dir in zip(self.mask_paths, mask_zarr_dirs):
                    morph_df = morphology_pass(
                        mask_zarr_dir,
                        self._mask_shape,
                        self._chunk_size,
                        overlap,
                        self.mask_props,
                        executor,
                    )
                    log.info(
                        "%s: %d cells (max label: %d)",
                        os.path.basename(mask_path),
                        len(morph_df),
                        int(morph_df["CellID"].max()),
                    )
                    morph_dfs.append(morph_df)
                valid_labels = [
                    df["CellID"].to_numpy(dtype=np.int64) for df in morph_dfs
                ]

                # Intensity passes — one per channel, each covering every mask
                n_channels = len(self._channel_names)
                channel_arrays: list[dict[str, np.ndarray]] = [{} for _ in morph_dfs]
                for ch_idx, ch_name in enumerate(self._channel_names):
                    log.info("Channel %d/%d: %s", ch_idx + 1, n_channels, ch_name)
                    per_mask = intensity_pass(
                        mask_zarr_dirs=mask_zarr_dirs,
                        img_path=self.img_path,
                        img_format=self._img_mode,
                        hdf5_key=self._img_meta["hdf5_key"],
                        shape=self._mask_shape,
                        channel_idx=ch_idx,
                        channel_name=ch_name,
                        chunk_size=self._chunk_size,
                        overlap=overlap,
                        valid_labels=valid_labels,
                        intensity_props=self.intensity_props,
                        executor=executor,
                        n_jobs=self.n_jobs,
                        channel_axis=self._img_meta["channel_axis"],
                    )
                    for acc, arrays in zip(channel_arrays, per_mask):
                        acc.update(arrays)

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
