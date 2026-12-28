"""
Synthetic end-to-end test.

Creates a small tiled OME-TIFF image + mask, runs the pipeline, and checks:
  - All cells present
  - Centroids are in global (not chunk-local) coordinates
  - Column order matches ori convention
  - Intensity and morphology values are sensible
"""

import logging
import os
import pathlib

import h5py
import numpy as np
import pandas as pd
import skimage.measure
import skimage.morphology
import tifffile
import pytest

import chunkprop
from chunkprop._props import EXTRA_PROPS


# ---------------------------------------------------------------------------- #
#                              Fixtures / helpers                              #
# ---------------------------------------------------------------------------- #


def make_synthetic_data(
    tmp_path, n_cells=20, img_h=512, img_w=512, n_channels=3, tile_size=128
):
    """
    Create a synthetic mask and multichannel image saved as tiled OME-TIFFs.
    Returns (mask_path, img_path, marker_csv_path, expected_centroids).
    """
    # --- Mask: place non-overlapping square cells ---
    mask = np.zeros((img_h, img_w), dtype=np.int32)
    cell_size = 20
    cell_id = 1
    positions = []
    for r in range(cell_size, img_h - cell_size, cell_size + 5):
        for c in range(cell_size, img_w - cell_size, cell_size + 5):
            if cell_id > n_cells:
                break
            mask[r : r + cell_size, c : c + cell_size] = cell_id
            positions.append(
                (r + cell_size / 2, c + cell_size / 2)
            )  # row, col centroid
            cell_id += 1
        if cell_id > n_cells:
            break
    actual_n_cells = cell_id - 1

    # --- Image: constant intensity per channel per cell ---
    img = np.zeros((n_channels, img_h, img_w), dtype=np.uint16)
    for ch in range(n_channels):
        for cid in range(1, actual_n_cells + 1):
            img[ch][mask == cid] = cid * 100 + ch * 10  # deterministic

    # --- Save files ---
    mask_path = str(tmp_path / "mask.ome.tif")
    img_path = str(tmp_path / "image.ome.tif")
    marker_csv_path = str(tmp_path / "markers.csv")

    options = {"tile": (tile_size, tile_size), "compression": "zlib"}
    tifffile.imwrite(mask_path, mask, **options)
    tifffile.imwrite(img_path, img, **options)

    pd.DataFrame({"marker_name": [f"CH{i}" for i in range(n_channels)]}).to_csv(
        marker_csv_path, index=False
    )

    expected_centroids = {i + 1: positions[i] for i in range(actual_n_cells)}
    return mask_path, img_path, marker_csv_path, expected_centroids, actual_n_cells


# ---------------------------------------------------------------------------- #
#                                    Tests                                     #
# ---------------------------------------------------------------------------- #


def test_all_cells_found(tmp_path):
    mask_path, img_path, markers, expected, n_cells = make_synthetic_data(tmp_path)
    out = str(tmp_path / "output")

    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=out,
        n_jobs=2,
    )

    csvs = list(pathlib.Path(out).glob("*.csv"))
    assert len(csvs) == 1, f"Expected 1 CSV, got {csvs}"
    df = pd.read_csv(csvs[0])
    assert len(df) == n_cells, f"Expected {n_cells} rows, got {len(df)}"


def test_centroids_are_global(tmp_path):
    """Centroids must be in global image coordinates, not chunk-local."""
    mask_path, img_path, markers, expected, n_cells = make_synthetic_data(
        tmp_path,
        img_h=512,
        img_w=512,
        tile_size=64,
    )
    out = str(tmp_path / "output")
    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=out,
        n_jobs=2,
        chunk_size=64,  # auto size would be 4096 → a single chunk
    )
    df = pd.read_csv(list(pathlib.Path(out).glob("*.csv"))[0])
    df = df.set_index("CellID")

    for cell_id, (exp_row, exp_col) in expected.items():
        row = df.loc[cell_id]
        assert abs(row["Y_centroid"] - exp_row) < 1.0, (
            f"Cell {cell_id}: Y_centroid {row['Y_centroid']} != expected {exp_row}"
        )
        assert abs(row["X_centroid"] - exp_col) < 1.0, (
            f"Cell {cell_id}: X_centroid {row['X_centroid']} != expected {exp_col}"
        )


def test_column_order(tmp_path):
    """CellID first, morphology tail last, intensity columns in middle."""
    mask_path, img_path, markers, _, _ = make_synthetic_data(tmp_path)
    out = str(tmp_path / "output")
    chunkprop.ExtractSingleCells(
        masks=[mask_path], image=img_path, channel_names=markers, output=out, n_jobs=2
    )
    df = pd.read_csv(list(pathlib.Path(out).glob("*.csv"))[0])

    assert df.columns[0] == "CellID", "CellID must be the first column"

    tail_cols = (
        "X_centroid",
        "Y_centroid",
        "Area",
        "MajorAxisLength",
        "MinorAxisLength",
        "Eccentricity",
        "Solidity",
        "Extent",
        "Orientation",
    )
    present_tail = [c for c in tail_cols if c in df.columns]
    last_cols = list(df.columns[-len(present_tail) :])
    assert last_cols == list(present_tail), (
        f"Tail columns out of order.\nExpected: {present_tail}\nGot: {last_cols}"
    )


def test_intensity_values(tmp_path):
    """intensity_mean should match the constant pixel value set per cell per channel."""
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(
        tmp_path, n_channels=2
    )
    out = str(tmp_path / "output")
    chunkprop.ExtractSingleCells(
        masks=[mask_path], image=img_path, channel_names=markers, output=out, n_jobs=2
    )
    df = pd.read_csv(list(pathlib.Path(out).glob("*.csv"))[0]).set_index("CellID")

    for cell_id in range(1, n_cells + 1):
        if cell_id not in df.index:
            continue
        for ch in range(2):
            expected = cell_id * 100 + ch * 10
            got = df.loc[cell_id, f"CH{ch}"]
            assert abs(got - expected) < 1.0, (
                f"Cell {cell_id} CH{ch}: expected {expected}, got {got}"
            )


def test_multi_chunk_matches_whole_image(tmp_path):
    """Chunked results must equal regionprops on the whole, unchunked image."""
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(
        tmp_path, n_cells=200, n_channels=2, tile_size=64
    )
    mask = tifffile.imread(mask_path)
    # One elongated cell spanning three 64-px chunks vertically.
    mask[300:400, 495:505] = n_cells + 1
    tifffile.imwrite(mask_path, mask, tile=(64, 64), compression="zlib")
    # Non-uniform intensities so weighted centroids differ from plain ones.
    img = np.random.default_rng(0).integers(1, 1000, (2, 512, 512), dtype=np.uint16)
    tifffile.imwrite(img_path, img, tile=(64, 64), compression="zlib")

    out = str(tmp_path / "output")
    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=out,
        n_jobs=2,
        chunk_size=64,
        mask_props=["bbox"],
        intensity_props=["centroid_weighted"],
    )
    df = pd.read_csv(list(pathlib.Path(out).glob("*.csv"))[0]).set_index("CellID")

    props = ("label", "area", "bbox", "centroid", "intensity_mean", "centroid_weighted")
    ref = pd.DataFrame(
        skimage.measure.regionprops_table(mask, img[1], properties=props)
    ).set_index("label")

    assert len(df) == len(ref) == n_cells + 1
    np.testing.assert_array_equal(df["Area"], ref["area"])
    np.testing.assert_allclose(df["Y_centroid"], ref["centroid-0"], atol=0.01)
    np.testing.assert_allclose(df["X_centroid"], ref["centroid-1"], atol=0.01)
    np.testing.assert_allclose(df["CH1"], ref["intensity_mean"], atol=1e-3)
    for i in range(4):
        np.testing.assert_array_equal(df[f"bbox-{i}"], ref[f"bbox-{i}"])
    for i in range(2):
        np.testing.assert_allclose(
            df[f"CH1_centroid_weighted-{i}"], ref[f"centroid_weighted-{i}"], atol=1e-3
        )


@pytest.mark.parametrize(
    "mask_options, in_place",
    [
        ({"tile": (64, 64), "compression": "zlib"}, True),
        ({"compression": "zlib"}, False),  # strips: converted to zarr
        ({"tile": (128, 128)}, False),  # tiles larger than a chunk: converted
    ],
)
def test_mask_read_in_place_or_converted(tmp_path, caplog, mask_options, in_place):
    """Masks read in place and masks converted to zarr give the same results."""
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(
        tmp_path, n_cells=200, n_channels=2, tile_size=64
    )
    mask = tifffile.imread(mask_path)
    mask[300:400, 495:505] = n_cells + 1  # spans several 64-px chunks
    tifffile.imwrite(mask_path, mask, **mask_options)
    img = np.random.default_rng(0).integers(1, 1000, (2, 512, 512), dtype=np.uint16)
    tifffile.imwrite(img_path, img, tile=(64, 64), compression="zlib")

    out = str(tmp_path / "output")
    with caplog.at_level(logging.INFO, logger="chunkprop"):
        chunkprop.ExtractSingleCells(
            masks=[mask_path],
            image=img_path,
            channel_names=markers,
            output=out,
            n_jobs=2,
            chunk_size=64,
        )
    assert ("Reading tiled mask in place" in caplog.text) == in_place
    df = pd.read_csv(list(pathlib.Path(out).glob("*.csv"))[0]).set_index("CellID")

    ref = pd.DataFrame(
        skimage.measure.regionprops_table(
            mask, img[1], properties=("label", "area", "intensity_mean")
        )
    ).set_index("label")
    assert len(df) == len(ref) == n_cells + 1
    np.testing.assert_array_equal(df["Area"], ref["area"])
    np.testing.assert_allclose(df["CH1"], ref["intensity_mean"], atol=1e-3)


@pytest.mark.parametrize("tasks_per_worker", [8, 64])  # 1 and 2 channel groups
@pytest.mark.parametrize(
    "props",
    [None, ["intensity_median"], ["centroid_weighted"]],
    ids=["sum-mean", "grouped", "regionprops"],
)
def test_multiple_masks_share_one_image_pass(
    tmp_path, monkeypatch, tasks_per_worker, props
):
    """
    Masks quantified together (one image read per chunk, shared overlap) must
    each match whole-image regionprops, even when only one of them needs a
    large overlap, with channels done in one group per chunk or split.
    """
    monkeypatch.setattr(chunkprop._quantify, "_TASKS_PER_WORKER", tasks_per_worker)
    cell_path, img_path, markers, _, n_cells = make_synthetic_data(
        tmp_path, n_cells=200, n_channels=2, tile_size=64
    )
    cell = tifffile.imread(cell_path)
    cell[300:400, 495:505] = n_cells + 1  # needs a large overlap
    tifffile.imwrite(cell_path, cell, tile=(64, 64), compression="zlib")
    # Second mask: shrunken cells, sparse labels, no elongated cell.
    nucleus = np.where(skimage.morphology.erosion(cell, np.ones((7, 7))) > 0, cell, 0)
    nucleus[300:400, 495:505] = 0
    nucleus = np.where(nucleus > 0, nucleus * 7, 0).astype(np.int32)
    nucleus_path = str(tmp_path / "nucleus.ome.tif")
    tifffile.imwrite(nucleus_path, nucleus, tile=(64, 64), compression="zlib")
    img = np.random.default_rng(1).integers(1, 1000, (2, 512, 512), dtype=np.uint16)
    tifffile.imwrite(img_path, img, tile=(64, 64), compression="zlib")

    out = tmp_path / "output"
    chunkprop.ExtractSingleCells(
        masks=[cell_path, nucleus_path],
        image=img_path,
        channel_names=markers,
        output=str(out),
        n_jobs=2,
        chunk_size=64,
        intensity_props=props,
    )

    median = props == ["intensity_median"]
    extra = (EXTRA_PROPS["intensity_median"],) if median else ()
    for mask, stem in ((cell, "mask"), (nucleus, "nucleus")):
        (csv,) = out.glob(f"*_{stem}.csv")
        df = pd.read_csv(csv).set_index("CellID")
        for ch in range(2):
            ref = pd.DataFrame(
                skimage.measure.regionprops_table(
                    mask,
                    img[ch],
                    properties=("label", "area", "intensity_mean"),
                    extra_properties=extra,
                )
            ).set_index("label")
            assert df.index.equals(ref.index)
            np.testing.assert_array_equal(df["Area"], ref["area"])
            np.testing.assert_allclose(df[f"CH{ch}"], ref["intensity_mean"], atol=1e-3)
            if median:
                np.testing.assert_allclose(
                    df[f"CH{ch}_intensity_median"], ref["intensity_median"], atol=1e-3
                )


def _write_tiled_cyx(path, img):
    tifffile.imwrite(path + ".ome.tif", img, tile=(32, 32), compression="zlib")
    return path + ".ome.tif"


def _write_strip_cyx(path, img):
    tifffile.imwrite(path + ".ome.tif", img, compression="zlib")
    return path + ".ome.tif"


def _write_tiled_yxc(path, img):
    tifffile.imwrite(
        path + ".tif",
        np.moveaxis(img, 0, -1),
        tile=(32, 32),
        photometric="rgb",
        planarconfig="contig",
    )
    return path + ".tif"


def _write_strip_yxc(path, img):
    tifffile.imwrite(
        path + ".tif", np.moveaxis(img, 0, -1), photometric="rgb", planarconfig="contig"
    )
    return path + ".tif"


def _write_hdf5(path, img):
    with h5py.File(path + ".h5", "w") as f:
        f["data"] = np.moveaxis(img, 0, -1)[None]  # (1, Y, X, C)
    return path + ".h5"


_FORMATS = {
    "tiled-cyx-u16": (_write_tiled_cyx, np.uint16),
    "tiled-cyx-f32": (_write_tiled_cyx, np.float32),
    "strip-cyx-u16": (_write_strip_cyx, np.uint16),
    "hdf5-u16": (_write_hdf5, np.uint16),
    "tiled-yxc-rgb": (_write_tiled_yxc, np.uint8),
    "strip-yxc-rgb": (_write_strip_yxc, np.uint8),
}
_VALUE_PROPS = ["intensity_std", "intensity_max", "intensity_median", "gini_index"]


@pytest.mark.parametrize("fmt", list(_FORMATS))
@pytest.mark.parametrize(
    "props",
    [None, _VALUE_PROPS, ["intensity_max", "centroid_weighted"]],
    ids=["sum-mean", "grouped", "regionprops"],
)
def test_image_formats_all_paths(tmp_path, fmt, props):
    """
    Every image layout (tiled/strip TIFF, CYX/YXC, HDF5, integer/float) on each
    intensity path matches whole-image regionprops, on a 200 px image whose
    edge chunks are ragged and with cells on the border spanning chunks.
    """
    writer, dtype = _FORMATS[fmt]
    h = w = 200
    mask = np.zeros((h, w), np.uint32)
    k = 1
    for r in range(3, h - 12, 13):
        for c in range(3, w - 12, 13):
            mask[r : r + 11, c : c + 11] = k
            k += 1
    mask[100:180, 197:200] = k  # right border, spans chunks
    mask[197:200, 0:90] = k + 1  # bottom border
    mask_path = str(tmp_path / "mask.ome.tif")
    tifffile.imwrite(mask_path, mask, tile=(32, 32), compression="zlib")
    n_ch = 3 if "rgb" in fmt else 2
    rng = np.random.default_rng(0)
    if dtype == np.float32:
        img = rng.normal(100, 30, (n_ch, h, w)).astype(np.float32)
    else:
        img = rng.integers(0, np.iinfo(dtype).max, (n_ch, h, w), dtype=dtype)
    img_path = writer(str(tmp_path / "img"), img)
    markers = str(tmp_path / "markers.csv")
    pd.DataFrame({"marker_name": [f"CH{i}" for i in range(n_ch)]}).to_csv(
        markers, index=False
    )

    out = tmp_path / "output"
    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=str(out),
        n_jobs=2,
        chunk_size=64,
        intensity_props=props,
    )
    df = pd.read_csv(next(out.glob("*.csv"))).set_index("CellID")

    builtins = [p for p in props or [] if p not in EXTRA_PROPS]
    extras = [p for p in props or [] if p in EXTRA_PROPS]
    for ch in range(n_ch):
        ref = pd.DataFrame(
            skimage.measure.regionprops_table(
                mask,
                img[ch],
                properties=("label", "area", "intensity_mean", *builtins),
                extra_properties=tuple(EXTRA_PROPS[p] for p in extras),
            )
        ).set_index("label")
        assert df.index.equals(ref.index)
        np.testing.assert_array_equal(df["Area"], ref["area"])
        pairs = [(f"CH{ch}", "intensity_mean")]
        pairs += [(f"CH{ch}_{p}", p) for p in builtins + extras if p in ref]
        pairs += [(f"CH{ch}_{p}-{i}", f"{p}-{i}") for p in builtins for i in (0, 1)]
        for col, ref_col in pairs:
            if ref_col in ref:
                np.testing.assert_allclose(df[col], ref[ref_col], rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("label_offset", [0, 3_000_000_000])
def test_value_only_props_match_regionprops(tmp_path, label_offset):
    """Pixel-value-only props (grouped path) match whole-image regionprops."""
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(
        tmp_path, n_cells=200, n_channels=2, tile_size=64
    )
    mask = tifffile.imread(mask_path).astype(np.uint32)
    mask[300:400, 495:505] = n_cells + 1  # spans several 64-px chunks
    shifted = mask.copy()
    shifted[mask > 0] += np.uint32(label_offset)
    tifffile.imwrite(mask_path, shifted, tile=(64, 64), compression="zlib")
    img = np.random.default_rng(0).integers(1, 1000, (2, 512, 512), dtype=np.uint16)
    tifffile.imwrite(img_path, img, tile=(64, 64), compression="zlib")

    out = str(tmp_path / "output")
    builtins = ["intensity_std", "intensity_min", "intensity_max"]
    props = ["intensity_median", "gini_index", "intensity_sum"]
    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=out,
        n_jobs=2,
        chunk_size=64,
        intensity_props=builtins + props,
    )
    df = pd.read_csv(list(pathlib.Path(out).glob("*.csv"))[0]).set_index("CellID")
    # Reference on the unshifted labels: skimage allocates per label value.
    np.testing.assert_array_equal(df.index - label_offset, np.arange(1, n_cells + 2))

    extra = tuple(EXTRA_PROPS[p] for p in props)
    for ch in range(2):
        ref = pd.DataFrame(
            skimage.measure.regionprops_table(
                mask,
                img[ch],
                properties=("label", "intensity_mean", *builtins),
                extra_properties=extra,
            )
        ).set_index("label")
        assert len(df) == len(ref) == n_cells + 1
        np.testing.assert_allclose(df[f"CH{ch}"], ref["intensity_mean"], atol=1e-3)
        for p in builtins + props:
            np.testing.assert_allclose(df[f"CH{ch}_{p}"], ref[p], rtol=1e-6, atol=1e-3)


@pytest.mark.parametrize(
    "dtype, offset",
    [
        (np.int32, 2_000_000_000),  # huge IDs: no label-sized arrays (~16 GB)
        (np.uint32, 3_000_000_000),  # above int32 max: must not wrap
    ],
)
def test_large_label_ids(tmp_path, dtype, offset):
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(tmp_path)
    mask = tifffile.imread(mask_path).astype(dtype)
    mask[mask > 0] += dtype(offset)
    tifffile.imwrite(mask_path, mask, tile=(128, 128), compression="zlib")

    out = tmp_path / "output"
    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=str(out),
        n_jobs=2,
        chunk_size=64,
    )
    df = pd.read_csv(next(out.glob("*.csv"))).set_index("CellID")

    assert list(df.index) == list(range(offset + 1, offset + n_cells + 1))
    np.testing.assert_allclose(df["CH0"], (df.index - offset) * 100)


@pytest.mark.parametrize(
    "tiled, props",
    [
        (True, None),  # sum-based mean
        (True, ["intensity_max"]),  # grouped pixel values
        (True, ["centroid_weighted", "gini_index"]),  # regionprops
        (False, None),  # non-tiled image
    ],
)
def test_empty_mask(tmp_path, tiled, props):
    """
    An empty mask writes an empty table with the columns a non-empty one has,
    and the other masks in the run are still quantified.
    """
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(
        tmp_path, n_channels=2, tile_size=64
    )
    empty_path = str(tmp_path / "empty.ome.tif")
    tifffile.imwrite(empty_path, np.zeros((512, 512), np.int32), tile=(64, 64))
    if not tiled:
        tifffile.imwrite(img_path, tifffile.imread(img_path))

    out = tmp_path / "output"
    chunkprop.ExtractSingleCells(
        masks=[mask_path, empty_path],
        image=img_path,
        channel_names=markers,
        output=str(out),
        n_jobs=2,
        chunk_size=128,
        intensity_props=props,
    )
    cells = pd.read_csv(out / "image_mask.csv")
    empty = pd.read_csv(out / "image_empty.csv")

    assert len(cells) == n_cells
    assert empty.empty
    assert list(empty.columns) == list(cells.columns)


def test_negative_labels_are_background(tmp_path):
    """Labels below 0 are background, as in regionprops and mcquant."""
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(tmp_path)
    mask = tifffile.imread(mask_path)
    mask[mask == 0] = -1
    tifffile.imwrite(mask_path, mask, tile=(128, 128), compression="zlib")

    out = tmp_path / "output"
    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=str(out),
        n_jobs=2,
        chunk_size=64,
    )
    df = pd.read_csv(next(out.glob("*.csv")))

    assert list(df["CellID"]) == list(range(1, n_cells + 1))
    np.testing.assert_allclose(df["CH0"], df["CellID"] * 100)


def test_mask_files_released_after_run(tmp_path):
    """
    A run leaves no mask TIFF open: the file can be replaced, and a second run
    in the same process reads the new mask (non-tiled image, so masks are also
    read by threads in this process).
    """
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(
        tmp_path,
        n_channels=1,
        tile_size=64,  # mask tiles fit a chunk: in place
    )
    img = tifffile.imread(img_path)
    tifffile.imwrite(img_path, img)  # strips: non-tiled intensity path
    mask = tifffile.imread(mask_path)

    def run(out):
        chunkprop.ExtractSingleCells(
            masks=[mask_path],
            image=img_path,
            channel_names=markers,
            output=str(out),
            n_jobs=2,
            chunk_size=64,
        )
        return pd.read_csv(next(out.glob("*.csv")))

    first = run(tmp_path / "out1")
    os.remove(mask_path)  # fails on Windows if a handle is still open
    shifted = np.where(mask > 0, mask + 1000, 0).astype(mask.dtype)
    tifffile.imwrite(mask_path, shifted, tile=(64, 64), compression="zlib")
    second = run(tmp_path / "out2")

    np.testing.assert_array_equal(second["CellID"], first["CellID"] + 1000)
    np.testing.assert_allclose(second["CH0"], first["CH0"])


@pytest.mark.parametrize("case", ["oversized", "repeated_label"])
def test_split_cell_default_mean(tmp_path, case):
    """
    Default props (sum-based mean): a label split into pieces, by the overlap
    cap or by reuse in separate places, warns instead of failing, and its mean
    covers the whole label, as whole-image regionprops does.
    """
    mask_path, img_path, markers, _, _ = make_synthetic_data(tmp_path, n_channels=1)
    mask = np.zeros((512, 512), dtype=np.int32)
    if case == "oversized":
        mask[100:105, :] = 1  # 512 px long; chunk windows are at most 160 px
    else:
        mask[10:20, 10:20] = 1
        mask[400:415, 400:415] = 1  # same label, far away
    mask[200:210, 200:210] = 2  # an ordinary cell
    tifffile.imwrite(mask_path, mask, tile=(64, 64))
    img = np.random.default_rng(0).integers(1, 1000, (1, 512, 512), dtype=np.uint16)
    tifffile.imwrite(img_path, img, tile=(64, 64))
    pd.DataFrame({"marker_name": ["CH0"]}).to_csv(markers, index=False)

    out = tmp_path / "output"
    with pytest.warns(UserWarning, match=r"1 cell\(s\) are split.*CellID 1\."):
        chunkprop.ExtractSingleCells(
            masks=[mask_path],
            image=img_path,
            channel_names=markers,
            output=str(out),
            n_jobs=2,
            chunk_size=64,
        )
    df = pd.read_csv(next(out.glob("*.csv"))).set_index("CellID")
    ref = pd.DataFrame(
        skimage.measure.regionprops_table(
            mask, img[0], properties=("label", "area", "intensity_mean")
        )
    ).set_index("label")
    np.testing.assert_allclose(df["CH0"], ref["intensity_mean"], atol=1e-3)
    assert df.loc[2, "Area"] == ref.loc[2, "area"]
    assert df.loc[1, "Area"] < ref.loc[1, "area"]  # largest piece only


def test_oversized_cell_consistent_across_passes(tmp_path):
    """
    A cell longer than any chunk window is truncated, and several chunks hold
    equal-area pieces. Morphology and intensity must pick the same piece.
    """
    mask_path, img_path, markers, _, _ = make_synthetic_data(tmp_path, n_channels=1)
    mask = np.zeros((512, 512), dtype=np.int32)
    mask[100:105, :] = 1  # 512 px long; chunk windows are at most 160 px
    tifffile.imwrite(mask_path, mask, tile=(64, 64))
    tifffile.imwrite(img_path, np.ones((1, 512, 512), np.uint16), tile=(64, 64))
    pd.DataFrame({"marker_name": ["CH0"]}).to_csv(markers, index=False)

    out = tmp_path / "output"
    with pytest.warns(UserWarning, match="Capping overlap"):
        chunkprop.ExtractSingleCells(
            masks=[mask_path],
            image=img_path,
            channel_names=markers,
            output=str(out),
            n_jobs=4,
            chunk_size=64,
            intensity_props=["centroid_weighted"],
        )
    row = pd.read_csv(next(out.glob("*.csv"))).iloc[0]

    # Uniform intensity: weighted centroid == centroid of the same piece.
    assert row["X_centroid"] == pytest.approx(row["CH0_centroid_weighted-1"])


def test_parquet_output(tmp_path):
    mask_path, img_path, markers, _, n_cells = make_synthetic_data(tmp_path)
    out = tmp_path / "output"
    chunkprop.ExtractSingleCells(
        masks=[mask_path],
        image=img_path,
        channel_names=markers,
        output=str(out),
        n_jobs=2,
        output_format="parquet",
    )
    df = pd.read_parquet(next(out.glob("*.parquet")))
    assert len(df) == n_cells
    assert df.columns[0] == "CellID"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mask_props": ["gini_index"]},  # custom intensity prop
        {"mask_props": ["intensity_max"]},  # needs an intensity image
        {"mask_props": ["coords"]},  # non-scalar
        {"intensity_props": ["solidity"]},  # morphology, not intensity
        {"intensity_props": ["no_such_prop"]},
    ],
)
def test_invalid_props_rejected(tmp_path, kwargs):
    mask_path, img_path, markers, _, _ = make_synthetic_data(tmp_path)
    with pytest.raises(ValueError, match="Unsupported"):
        chunkprop.Pipeline(
            mask_paths=[mask_path],
            img_path=img_path,
            marker_csv_path=markers,
            output_dir=str(tmp_path / "output"),
            **kwargs,
        )


def test_channel_groups():
    from chunkprop._quantify import _channel_groups

    # Enough chunks for every worker: all channels share one mask read.
    assert _channel_groups(40, n_chunks=42, n_jobs=4) == [tuple(range(40))]
    # Few chunks: split channels so 8 workers get ~8 tasks each.
    groups = _channel_groups(40, n_chunks=42, n_jobs=8)
    assert [len(g) for g in groups] == [20, 20]
    assert sum(groups, ()) == tuple(range(40))
    # Never more groups than channels.
    assert len(_channel_groups(3, n_chunks=1, n_jobs=8)) == 3


def test_chunk_size_snap():
    from chunkprop._chunks import compute_chunk_size

    assert compute_chunk_size(1024) == 4096
    assert compute_chunk_size(1240) == 3720
    assert compute_chunk_size(256) == 4096
    assert compute_chunk_size(None) == 4096
    assert compute_chunk_size(None, user_override=2048) == 2048
    try:
        compute_chunk_size(None, user_override=100)  # not divisible by 16
        assert False, "Should have raised"
    except ValueError:
        pass


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
