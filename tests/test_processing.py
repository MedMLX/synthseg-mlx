"""Array processing against pinned upstream recordings made on macOS arm64."""

from pathlib import Path
from typing import cast

import mlx.core as mx
import nibabel as nib_runtime
import numpy as np
import pytest
from medmlx_core.volumes import read_volume
from recording_types import Recording
from variant_fixtures import assert_reporting_units, postprocess_gpu

from synthseg_mlx import crop_for_qc, load_label_data, postprocess, preprocess
from synthseg_mlx._typing import (
    DoubleArray,
    IndexArray,
    LabelArray,
    NameArray,
    NiftiApi,
    RealArray,
)
from synthseg_mlx.label_data import LABEL_FILES

nib = cast(NiftiApi, nib_runtime)

type Postprocessed = tuple[LabelArray, RealArray | None, RealArray]


@pytest.mark.parametrize(
    "name", ["resample", "orientation", "crop_ct", "constant", "downsample", "multichannel"]
)
def test_preprocess_matches_upstream(reference_fixtures: dict[str, Recording], name: str) -> None:
    """Compare preprocessing and geometry with recorded upstream cases."""
    fixture = reference_fixtures[f"preprocess_{name}"]
    captured: dict[str, RealArray] = {}

    def on_resample(image: RealArray, affine: DoubleArray) -> None:
        """Capture resampled data and affine from preprocessing."""
        captured.update(resampled_image=image.copy(), resampled_affine=affine.copy())

    actual = preprocess(
        fixture["input"],
        fixture["affine"],
        fixture["image_resolution"],
        bool(fixture["ct"]),
        target_res=fixture["target_res"],
        n_levels=int(fixture["n_levels"]),
        crop=cast(IndexArray, fixture["crop"]) if fixture["crop"].size else None,
        min_pad=int(fixture["min_pad"]),
        on_resample=on_resample,
    )
    for field, value in zip(
        ("image", "affine", "resolution", "shape", "pad_idx", "crop_idx"), actual, strict=True
    ):
        expected = cast(RealArray, fixture[f"expected_{field}"])
        if field == "crop_idx" and expected.size == 0:
            assert value is None
        elif field in ("shape", "pad_idx", "crop_idx"):
            np.testing.assert_array_equal(cast(RealArray, value), expected)
        else:
            np.testing.assert_allclose(
                cast(RealArray, value), expected, rtol=1e-6, atol=1e-6, err_msg=field
            )
    expected_resampled = {
        key: value for key, value in fixture.items() if key.startswith("resampled_")
    }
    assert captured.keys() == expected_resampled.keys()
    for field, value in captured.items():
        # The upstream NIfTI saves float32; the callback receives float64 samples.
        np.testing.assert_allclose(
            value, cast(RealArray, expected_resampled[field]), rtol=1e-6, atol=1e-5
        )


@pytest.mark.parametrize("name", ["standard", "crop", "fast", "no_topology", "v1_no_parc"])
@pytest.mark.parametrize("return_posteriors", [True, False])
@pytest.mark.parametrize("gpu", [False, True], ids=["numpy", "mlx"])
def test_postprocess_matches_upstream(
    reference_fixtures: dict[str, Recording], name: str, return_posteriors: bool, gpu: bool
) -> None:
    """Compare the NumPy and runner (MLX) postprocessing with recorded source outputs."""
    fixture = reference_fixtures[f"postprocess_{name}"]
    segmentation = fixture["segmentation"]
    has_parc = bool(fixture["has_parcellation"])
    parcellation = fixture["parcellation"] if has_parc else None
    crop_idx = cast(IndexArray, fixture["crop_idx"]) if fixture["crop_idx"].size else None
    classes = cast(IndexArray, fixture["topology_classes"])
    topology = classes if classes.size else None
    shape = cast(list[int], fixture["shape"].tolist())

    def run(gpu: bool, volume_dtype: type[np.float64] | None) -> Postprocessed:
        """Postprocess fresh copies with the NumPy reference or the runner's MLX path."""
        common = (fixture["labels_segmentation"], fixture["labels_parcellation"], fixture["aff"])
        resolution, fast, v1 = fixture["im_res"], bool(fixture["fast"]), bool(fixture["v1"])
        if gpu:
            parc = None if parcellation is None else mx.array(parcellation)
            return postprocess_gpu(
                mx.array(segmentation), parc, shape, fixture["pad_idx"], crop_idx, *common,
                resolution, fast=fast, topology_classes=topology, v1=v1,
                return_posteriors=return_posteriors,
            )
        parc_host = None if parcellation is None else parcellation.copy()
        return postprocess(
            segmentation.copy(), parc_host, shape, fixture["pad_idx"], crop_idx, *common,
            resolution, fast=fast, topology_classes=topology, v1=v1,
            volume_dtype=volume_dtype, return_posteriors=return_posteriors,
        )

    mask, posteriors, volumes = run(gpu, None)
    # Upstream accumulates uncropped non-Standard volumes in float32. The MLX sums are
    # exact to float64 level, so they are held to the reference's float64 result.
    expected_volumes = run(False, np.float64)[2] if gpu else fixture["expected_volumes"]
    np.testing.assert_array_equal(mask, fixture["expected_mask"])
    if return_posteriors:
        np.testing.assert_allclose(
            cast(RealArray, posteriors), fixture["expected_posteriors"], rtol=1e-6, atol=1e-7
        )
    else:
        assert posteriors is None
    assert_reporting_units(volumes, expected_volumes, decimals=3)
    assert mask.dtype == np.int32
    assert mask[0, 0, 0] == 0  # The disconnected island is removed in every mode.
    island = (12, 9, 10) if name == "crop" else (10, 6, 6)
    assert (mask[island] == 0) == (name in ("standard", "crop", "v1_no_parc"))


@pytest.mark.parametrize(("v1", "robust"), [(False, False), (False, True), (True, False)])
def test_bundled_label_data_matches_upstream(
    reference_fixtures: dict[str, Recording],
    v1: bool,
    robust: bool,
) -> None:
    """Compare bundled label arrays with the upstream recording."""
    fixture = reference_fixtures["labels"]
    data = load_label_data(v1=v1, robust=robust)
    assert set(data) == set(LABEL_FILES) | ({"denoiser"} if robust else set())
    for field, array in data.items():
        name = "synthseg_denoiser_labels_2.0.npy" if field == "denoiser" else LABEL_FILES[field]
        if v1:
            name = name.replace("_2.0.npy", ".npy")
        np.testing.assert_array_equal(
            cast(RealArray | NameArray, array),
            cast(RealArray | NameArray, fixture[name.removesuffix(".npy")]),
        )


@pytest.mark.parametrize("v1", [False, True])
def test_declared_label_names_match_upstream(
    reference_fixtures: dict[str, Recording],
    v1: bool,
) -> None:
    """Compare declared label names with source values."""
    from synthseg_mlx.medmlx import label_names

    fixture, expected = reference_fixtures["labels"], {}
    expected: dict[int, str]
    for prefix in ("segmentation", "parcellation"):
        suffix = "_2.0" if prefix == "segmentation" and not v1 else ""
        values = cast(IndexArray, fixture[f"synthseg_{prefix}_labels{suffix}"])
        names = cast(NameArray, fixture[f"synthseg_{prefix}_names{suffix}"])
        expected.update({int(value): str(name) for value, name in zip(values, names, strict=True)})
    assert label_names(v1=v1) == expected


@pytest.mark.parametrize("target", [8, 32])
@pytest.mark.parametrize("index", [0, 1, 2], ids=["centered", "edge", "excluded"])
def test_qc_crop_matches_tensorflow(
    reference_fixtures: dict[str, Recording],
    target: int,
    index: int,
) -> None:
    """Compare native QC cropping with recorded TensorFlow outputs."""
    fixture = reference_fixtures[f"qc_crop_{target}"]
    actual = cast(
        IndexArray, np.array(crop_for_qc(mx.array(fixture["input"][index]), target=target))
    )
    np.testing.assert_array_equal(actual, fixture["expected"][index])
    assert actual.dtype == np.int32


def test_resampled_input_keeps_resampled_values_for_integer_source(tmp_path: Path) -> None:
    """The resampled image is stored as float32, not rounded into the source's uint8 type."""
    from synthseg_mlx._lab2im.edit_volumes import resample_volume
    from synthseg_mlx.medmlx import prepare_image

    values = np.random.default_rng(0).integers(0, 200, size=(20, 22, 24))
    affine = np.diag([0.9, 0.9, 3.0, 1.0])
    source_path = tmp_path / "source.nii.gz"
    nib.save(nib.Nifti1Image(values.astype(np.uint8), affine), str(source_path))
    resampled_path = tmp_path / "resampled.nii.gz"
    source = read_volume(source_path, dtype=None)
    prepared = prepare_image(source, resampled_path, ct=False)
    assert prepared.resampled
    written = nib.load(str(resampled_path))
    assert written.get_data_dtype() == np.dtype(np.float32)
    expected, _ = resample_volume(values.astype(np.float64), source.affine.copy(), np.ones(3))
    np.testing.assert_allclose(np.asarray(written.dataobj), expected, rtol=1e-6, atol=0)


def test_topology_tie_across_channels_before_cropping() -> None:
    """The first tied component wins on the padded grid, across the 32nd class."""
    seg = np.zeros((1, 5, 5, 9, 36), dtype=np.float32)
    seg[..., 0] = 1
    line = seg[0, 2, 2]
    line[:, 0] = 0.25
    line[np.arange(9), [32, 35, 32, 33, 33, 34, 32, 32, 32]] = 0.75
    labels = np.arange(36, dtype=np.int32)
    topology = labels.copy()
    topology[35] = 32
    # Channels 32 and 35 form a three-voxel component, tied with the last three.
    # Cropping away the first two voxels must not change the winning component.
    mask, post, _ = postprocess_gpu(
        mx.array(seg), None, (5, 5, 7), np.array([0, 0, 2, 5, 5, 9]), None,
        labels, np.array([], dtype=np.int32), np.eye(4), np.ones(3),
        fast=False, topology_classes=topology, v1=False,
    )
    np.testing.assert_array_equal(mask[2, 2], [32, 33, 33, 34, 0, 0, 0])
    assert post is not None
    np.testing.assert_array_equal(post[2, 2, :, 0], [0.25] * 4 + [1] * 3)


def test_parcellation_preserves_partial_planes_and_volumes() -> None:
    """A noncontiguous crop can split a plane between parcellation batches."""
    seg = np.zeros((1, 17, 257, 129, 3), dtype=np.float32)
    seg[..., 0] = 0.25
    seg[:, :16, ..., 1] = 0.75
    seg[:, 16:, ..., 2] = 0.75
    parcels = np.zeros((1, 17, 257, 129, 5), dtype=np.float32)
    parcels[:, :15, ..., 1] = 1
    parcels[:, 15, ..., 2] = 1
    parcels[:, 16, ..., 3] = 1
    mask, _, volumes = postprocess_gpu(
        mx.array(seg), mx.array(parcels), (17, 255, 129), np.array([0, 1, 0, 17, 256, 129]),
        None, np.array([0, 3, 42]), np.array([0, 1001, 1002, 2001, 2002]), np.eye(4), np.ones(3),
        fast=True, topology_classes=None, v1=False, return_posteriors=False,
    )
    assert np.all(mask[:15] == 1001)
    assert np.all(mask[15] == 1002)
    assert np.all(mask[16] == 2001)
    plane = 255 * 129 * 0.75
    np.testing.assert_array_equal(volumes, plane * np.array([17, 16, 1, 15, 1, 1, 0]))
