"""Hypothesis property tests for bug regressions, geometry, and runtime invariants."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import cast

import mlx.core as mx
import nibabel as nib_runtime
import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_volume
from test_variant_equivalence import model_case, reduced_runner

from synthseg_mlx import (
    QCNet,
    SynthSegModel,
    medmlx,
    postprocess,
    postprocess_arrays,
    predict_numpy,
    preprocess,
)
from synthseg_mlx._lab2im import edit_volumes, utils
from synthseg_mlx._typing import DoubleArray, FloatArray, NiftiApi
from synthseg_mlx.mlx_model import NaxConv5x5x5, UNet
from synthseg_mlx.mlx_postprocess import postprocess_mlx

nib = cast(NiftiApi, nib_runtime)
mlxc = cast(MlxRuntime, mx)


def _orthogonal_affine(
    spacing: tuple[float, float, float],
    perm: tuple[int, int, int],
    signs: tuple[int, int, int],
) -> DoubleArray:
    """Construct an invertible orthogonal 4x4 affine with specified spacing."""
    rot = np.zeros((3, 3), dtype=np.float64)
    for col, (axis, sign) in enumerate(zip(perm, signs, strict=True)):
        rot[axis, col] = float(sign) * spacing[col]
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = rot
    return aff


def _flatten_params(module: object) -> list[tuple[str, mx.array]]:
    """Flatten MLX module parameters into ``(name, array)`` pairs."""
    mod = cast("SynthSegModel", module)
    flat: list[tuple[str, mx.array]] = []

    def walk(node: object, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in cast("dict[str, object]", node).items():
                walk(value, f"{prefix}.{key}" if prefix else key)
        elif isinstance(node, list):
            for idx, value in enumerate(cast("list[object]", node)):
                walk(value, f"{prefix}.{idx}" if prefix else str(idx))
        else:
            flat.append((prefix, cast(mx.array, node)))

    walk(mod.parameters())
    return flat


@settings(max_examples=25, deadline=None)
@example(shape=(5, 8, 9), pixdim=(1.0, 1.0, 1.0), new_vox=(1.0 / 0.45, 1.0 / 0.85, 1.0 / 1.2))
@example(shape=(10, 5, 8), pixdim=(1.0, 1.0, 1.0), new_vox=(1.0 / 1.3, 1.0 / 0.45, 1.0 / 0.85))
@given(
    shape=st.tuples(
        st.integers(min_value=4, max_value=14),
        st.integers(min_value=4, max_value=14),
        st.integers(min_value=4, max_value=14),
    ),
    pixdim=st.tuples(
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    ),
    new_vox=st.tuples(
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_resample_volume_exact_output_shape(
    shape: tuple[int, int, int],
    pixdim: tuple[float, float, float],
    new_vox: tuple[float, float, float],
) -> None:
    """``resample_volume`` produces exact ceil(n * factor) shape even on float64 boundaries."""
    rng = np.random.default_rng(0)
    vol = rng.normal(size=shape).astype(np.float32)
    aff = np.diag([*pixdim, 1.0]).astype(np.float64)
    factor = np.array(pixdim, dtype=np.float64) / np.array(new_vox, dtype=np.float64)
    expected_shape = tuple(int(v) for v in np.ceil(np.array(shape) * factor))
    out, out_aff = edit_volumes.resample_volume(vol, aff, np.array(new_vox), blur=False)
    assert out.shape == expected_shape
    np.testing.assert_allclose(np.linalg.norm(out_aff[:3, :3], axis=0), new_vox, rtol=1e-6)


@settings(max_examples=20, deadline=None)
@given(
    d=st.integers(min_value=11, max_value=20),
    h=st.integers(min_value=11, max_value=20),
    w=st.integers(min_value=4, max_value=10),
    channels=st.integers(min_value=1, max_value=6),
)
def test_get_dims_and_padding_honor_explicit_n_dims_3(
    d: int, h: int, w: int, channels: int
) -> None:
    """Explicit ``n_dims=3`` prevents re-inferring 2D when ``shape[2]`` is in 4..10."""
    assert utils.get_dims((d, h, w), n_dims=3) == (3, 1)
    assert utils.get_dims((d, h, w, channels), n_dims=3) == (3, channels)
    vol = np.arange(d * h * w, dtype=np.float32).reshape((d, h, w))
    padded, pad_idx = edit_volumes.pad_volume(vol, padding_shape=32, return_pad_idx=True, n_dims=3)
    assert padded.shape == (32, 32, 32)
    assert pad_idx.shape == (6,)
    recovered = edit_volumes.crop_volume_with_idx(padded, pad_idx, n_dims=3)
    np.testing.assert_array_equal(recovered, vol)
    pre_im, _, _, pre_shape, _, _ = preprocess(vol, np.eye(4), np.ones(3), ct=False, min_pad=32)
    assert pre_shape == [d, h, w]
    assert pre_im.shape == (1, 32, 32, 32, 1)


@settings(max_examples=20, deadline=None)
@example(sigma=0.1, compensated=False)
@example(sigma=0.4, compensated=True)
@example(sigma=0.5, compensated=False)
@given(
    sigma=st.floats(min_value=1e-4, max_value=5.0, allow_nan=False, allow_infinity=False),
    compensated=st.booleans(),
)
def test_gaussian_weight_positive_sigma_has_odd_width_ge_3(
    sigma: float, compensated: bool
) -> None:
    """Positive sigma yields a normalized odd kernel of width >= 3; <=0 is guarded."""
    seg_labels = np.array([0, 2, 3, 42], dtype=np.int32)
    parc_labels = np.array([0, 1001, 2001], dtype=np.int32)
    qc_labels = np.array([0, 1, 2, 2], dtype=np.int32)
    flip = np.array([0, 1, 3, 2], dtype=np.int32)
    precision = "compensated-fp32" if compensated else "source-fp32"
    model = SynthSegModel(
        seg_labels,
        parc_labels,
        qc_labels,
        flip,
        sigma=sigma,
        qc_shape=16,
        features=2,
        parc=False,
        precision=precision,
    )
    kernel = cast(FloatArray, np.array(model.segmentation_kernel))
    assert kernel.ndim == 3
    assert kernel.shape[0] == kernel.shape[1] == kernel.shape[2]
    assert kernel.shape[0] >= 3 and kernel.shape[0] % 2 == 1
    assert np.isfinite(kernel).all()
    assert (kernel >= 0).all()
    np.testing.assert_allclose(kernel.sum(), 1.0, rtol=1e-5, atol=1e-5)

    zero_model = SynthSegModel(
        seg_labels, parc_labels, qc_labels, flip, sigma=0.0, qc_shape=16, features=2, parc=False
    )
    zero_kernel = cast(FloatArray, np.array(zero_model.segmentation_kernel))
    assert zero_kernel.shape == (1, 1, 1)
    np.testing.assert_array_equal(zero_kernel, np.ones((1, 1, 1), dtype=np.float32))
    x = mlxc.zeros((1, 4, 4, 4, 2), dtype=mx.float32)
    assert zero_model.blur(x) is x

    with pytest.raises(ModelExecutionError):
        SynthSegModel(
            seg_labels,
            parc_labels,
            qc_labels,
            flip,
            sigma=-sigma,
            qc_shape=16,
            features=2,
            parc=False,
        )
    with pytest.raises(ModelExecutionError):
        SynthSegModel(
            seg_labels,
            parc_labels,
            qc_labels,
            flip,
            sigma=float("nan"),
            qc_shape=16,
            features=2,
            parc=False,
        )


@settings(
    max_examples=6,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@example(stem="brain", suffix=".nii")
@example(stem="sub.nii.gz_01", suffix=".nii.gz")
@given(
    stem=st.from_regex(r"[A-Za-z0-9][A-Za-z0-9._-]{0,16}", fullmatch=True).filter(
        lambda s: not s.endswith((".nii", ".gz"))
    ),
    suffix=st.sampled_from([".nii", ".nii.gz"]),
)
def test_runner_subject_name_strips_only_trailing_nifti_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem: str, suffix: str
) -> None:
    """Subject IDs in CSVs strip only trailing ``.nii`` or ``.nii.gz``."""
    with monkeypatch.context() as mp:
        case_dir = tmp_path / f"case_{abs(hash((stem, suffix)))}"
        weights_dir = case_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        fixture, model, weights, options = model_case(weights_dir, "fast")
        reduced_runner(fixture, model, weights, mp)
        image = case_dir / f"{stem}{suffix}"
        nib.save(
            nib.Nifti1Image(fixture["runner_input"], fixture["runner_input_affine"]), str(image)
        )
        result = medmlx.run(
            image_path=image,
            weights_path=weights_dir,
            output_dir=case_dir / "out",
            **options,
        )
        for role in ("volumes", "qc_scores"):
            with Path(result["outputs"][role]).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            assert rows[1][0] == stem


@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    unit=st.sampled_from([("meter", 1e-3), ("micron", 1e3)]),
    spacing=st.tuples(
        st.floats(min_value=0.7, max_value=2.5, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.7, max_value=2.5, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.7, max_value=2.5, allow_nan=False, allow_infinity=False),
    ),
    perm=st.permutations([0, 1, 2]),
    signs=st.tuples(st.sampled_from([-1, 1]), st.sampled_from([-1, 1]), st.sampled_from([-1, 1])),
)
def test_meter_and_micron_headers_convert_to_millimeters(
    tmp_path: Path,
    unit: tuple[str, float],
    spacing: tuple[float, float, float],
    perm: list[int],
    signs: tuple[int, int, int],
) -> None:
    """Meter and micron NIfTI headers scale back to exact millimeter geometry (e96cac0)."""
    unit_name, scale = unit
    aff_mm = _orthogonal_affine(spacing, (perm[0], perm[1], perm[2]), signs)
    aff_unit = aff_mm.copy()
    aff_unit[:3] *= scale
    data = np.arange(6 * 7 * 8, dtype=np.float32).reshape((6, 7, 8))
    img = nib.Nifti1Image(data, aff_unit)
    img.header.set_xyzt_units(unit_name, "unknown")
    img.header["pixdim"] = np.array(
        [1.0, *np.linalg.norm(aff_unit[:3, :3], axis=0), 1.0, 1.0, 1.0, 1.0]
    )
    path = tmp_path / f"unit_{unit_name}.nii.gz"
    nib.save(img, str(path))
    vol = read_volume(path, dtype=None)
    np.testing.assert_allclose(vol.affine, aff_mm, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vol.zooms, spacing, rtol=1e-5, atol=1e-5)


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    bad_crop=st.one_of(
        st.booleans(),
        st.integers(max_value=0),
        st.text(min_size=1, max_size=6),
        st.lists(st.integers(min_value=1, max_value=64), min_size=0, max_size=0),
        st.lists(st.integers(min_value=1, max_value=64), min_size=2, max_size=2),
        st.lists(st.integers(min_value=1, max_value=64), min_size=4, max_size=5),
        st.lists(st.integers(max_value=0), min_size=3, max_size=3),
        st.tuples(st.booleans(), st.just(16), st.just(16)),
    )
)
def test_run_rejects_invalid_crop_before_reading_inputs(
    tmp_path: Path, bad_crop: object
) -> None:
    """Invalid crop shapes, booleans, strings, and non-positive values fail (8bc0901)."""
    with pytest.raises(InvalidInputError):
        medmlx.run(
            image_path=tmp_path / "missing.nii.gz",
            output_dir=tmp_path / "out",
            crop=cast("int | list[int] | None", bad_crop),
        )


@settings(max_examples=6, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_parc_false_preserves_seg_and_qc_and_postprocess_arrays_keeps_inputs(seed: int) -> None:
    """``parc=False`` preserves seg/QC identically and ``postprocess_arrays`` copies (5718580)."""
    rng = np.random.default_rng(seed)
    seg_labels = np.array([0, 2, 3, 42], dtype=np.int32)
    parc_labels = np.array([0, 1001, 2001], dtype=np.int32)
    qc_labels = np.array([0, 1, 2, 2], dtype=np.int32)
    flip = np.array([0, 1, 3, 2], dtype=np.int32)
    common = (seg_labels, parc_labels, qc_labels, flip)
    m_parc = SynthSegModel(*common, qc_shape=16, features=2, parc=True)
    m_noparc = SynthSegModel(*common, qc_shape=16, features=2, parc=False)
    m_noparc.segmentation.load_weights(_flatten_params(m_parc.segmentation), strict=True)
    m_noparc.qc.load_weights(_flatten_params(m_parc.qc), strict=True)
    mlxc.eval(m_parc.parameters(), m_noparc.parameters())

    vol = rng.uniform(0.0, 1.0, size=(1, 16, 16, 16, 1)).astype(np.float32)
    seg1, parc1, qc1 = predict_numpy(m_parc, vol)
    seg2, parc2, qc2 = predict_numpy(m_noparc, vol)
    assert parc1 is not None and parc2 is None
    np.testing.assert_array_equal(seg1, seg2)
    np.testing.assert_array_equal(qc1, qc2)

    seg1_copy, parc1_copy = seg1.copy(), parc1.copy()
    postprocess_arrays(
        seg1,
        parc1,
        shape=[16, 16, 16],
        pad_idx=np.array([0, 0, 0, 16, 16, 16]),
        crop_idx=None,
        labels_segmentation=seg_labels,
        labels_parcellation=parc_labels,
        affine=np.eye(4),
        image_resolution=np.ones(3),
        topology_classes=None,
    )
    np.testing.assert_array_equal(seg1, seg1_copy)
    np.testing.assert_array_equal(parc1, parc1_copy)


@settings(max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    use_crop=st.booleans(),
    fast=st.booleans(),
)
def test_postprocess_return_posteriors_false_and_accumulation_dtype(
    seed: int, use_crop: bool, fast: bool
) -> None:
    """``return_posteriors=False`` matches ``True``; MLX matches float64 sums (10eef8f, f41be34)."""
    rng = np.random.default_rng(seed)
    seg_labels = np.array([0, 2, 3, 42], dtype=np.int32)
    parc_labels = np.array([0, 1001, 2001], dtype=np.int32)
    topo = np.array([0, 1, 2, 3], dtype=np.int32)
    raw = rng.uniform(0.05, 1.0, size=(1, 10, 10, 10, 4)).astype(np.float32)
    raw[:, 3:7, 3:7, 3:7, 1:] += 2.0
    seg = raw / raw.sum(axis=-1, keepdims=True)
    raw_p = rng.uniform(0.05, 1.0, size=(1, 10, 10, 10, 3)).astype(np.float32)
    parc = raw_p / raw_p.sum(axis=-1, keepdims=True)
    pad_idx = np.array([1, 1, 1, 9, 9, 9])
    crop_idx = np.array([1, 1, 1, 9, 9, 9]) if use_crop else None
    shape = [10, 10, 10] if use_crop else [8, 8, 8]
    aff = _orthogonal_affine((1.2, 0.9, 1.1), (1, 0, 2), (1, -1, 1))
    res = np.array([1.2, 0.9, 1.1])

    mask_t, post_t, vol_t = postprocess(
        seg.copy(), parc.copy(), shape, pad_idx, crop_idx, seg_labels, parc_labels,
        aff, res, fast=fast, topology_classes=topo, v1=False,
        volume_dtype=np.float64, return_posteriors=True,
    )
    mask_f, post_f, vol_f = postprocess(
        seg.copy(), parc.copy(), shape, pad_idx, crop_idx, seg_labels, parc_labels,
        aff, res, fast=fast, topology_classes=topo, v1=False,
        volume_dtype=np.float64, return_posteriors=False,
    )
    assert post_t is not None and post_f is None
    np.testing.assert_array_equal(mask_t, mask_f)
    np.testing.assert_array_equal(vol_t, vol_f)

    if not fast or use_crop:
        _, _, arr_vols = postprocess_arrays(
            seg, parc, shape=shape, pad_idx=pad_idx, crop_idx=crop_idx,
            labels_segmentation=seg_labels, labels_parcellation=parc_labels,
            affine=aff, image_resolution=res, topology_classes=topo, fast=fast,
        )
        np.testing.assert_array_equal(arr_vols, vol_t)

    mask_g, post_g, vol_g = postprocess_mlx(
        mx.array(seg), mx.array(parc), shape, pad_idx, crop_idx, seg_labels, parc_labels,
        aff, res, fast=fast, topology_classes=topo, v1=False, return_posteriors=True,
    )
    np.testing.assert_array_equal(mask_g, mask_t)
    assert post_g is not None
    np.testing.assert_allclose(post_g, post_t, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(vol_g, vol_t, rtol=0.0, atol=2e-3)


@settings(
    max_examples=6,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_qc_bounded_matches_unbounded_and_nax5_matches_conv3d(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Bounded QC matches unbounded bit-for-bit (4193d59) and NaxConv5x5x5 matches Conv3d."""
    rng = np.random.default_rng(seed)
    qc = QCNet(labels=6, features=2)
    indices = mx.array(rng.integers(0, 6, size=(1, 16, 16, 16), dtype=np.int32))
    bounded = qc.score_indices(indices, bounded=True)
    unbounded = qc.score_indices(indices, bounded=False)
    mlxc.eval(bounded, unbounded)
    np.testing.assert_array_equal(
        cast(FloatArray, np.array(bounded)),
        cast(FloatArray, np.array(unbounded)),
    )

    nax5 = NaxConv5x5x5(16, 16, 5)
    mlxc.eval(nax5.parameters())
    x = mx.array(rng.uniform(-0.5, 0.5, size=(1, 32, 32, 32, 16)).astype(np.float32))
    with monkeypatch.context() as mp:
        mp.setenv("MEDMLX_NAX_CONV", "1")
        out_nax = nax5(x)
        mp.setenv("MEDMLX_NAX_CONV", "0")
        out_ref = nax5(x)
    mlxc.eval(out_nax, out_ref)
    out_nax_np = cast(FloatArray, np.array(out_nax))
    out_ref_np = cast(FloatArray, np.array(out_ref))
    np.testing.assert_allclose(out_nax_np, out_ref_np, rtol=1e-4, atol=1e-4)
    assert math.isfinite(float(np.max(np.abs(out_nax_np))))


@pytest.mark.parametrize("nax", ["1", "0"])
@pytest.mark.parametrize(
    ("kernel", "skipped", "fp16"),
    [(3, 0, False), (3, 0, True), (5, 2, False)],
    ids=["segmentation", "fp16", "denoiser"],
)
def test_unet_depth_slabs_match_whole_volume(
    monkeypatch: pytest.MonkeyPatch, nax: str, kernel: int, skipped: int, fp16: bool
) -> None:
    """The bounded U-Net's depth slabs reproduce the whole-volume graph bit-for-bit."""
    monkeypatch.setenv("MEDMLX_NAX_CONV", nax)
    mx.random.seed(7)
    net = UNet(
        2, 5, "unet", features=4, kernel_size=kernel, skip_n_concatenations=skipped,
        fp16_conv3d=fp16,
    )
    mlxc.eval(net.parameters())
    # Depth 48 spans three 16-slice slabs, so the middle one has neighbors on both sides.
    image = mx.random.uniform(-1.0, 1.0, (1, 48, 16, 32, 2))
    bounded = net(image, bounded=True)
    whole = net(image)
    mlxc.eval(bounded, whole)
    np.testing.assert_array_equal(
        cast(FloatArray, np.array(bounded)), cast(FloatArray, np.array(whole))
    )


def test_flipped_slabs_match_whole_volume_posteriors() -> None:
    """Keep depth placement and left-right label swapping across three decoder slabs."""
    mx.random.seed(142)
    model = SynthSegModel(
        np.array([0, 2, 3, 42], dtype=np.int32),
        np.array([0, 1001, 2001], dtype=np.int32),
        np.array([0, 1, 2, 2], dtype=np.int32),
        np.array([0, 1, 3, 2], dtype=np.int32),
        qc_shape=16, features=4, parc=False,
    )
    image = mx.random.uniform(-1.0, 1.0, (1, 48, 16, 32, 1))
    bounded, _ = model.segmentation_predictions(image, bounded=True)
    whole, _ = model.segmentation_predictions(image)
    mlxc.eval(bounded, whole)
    np.testing.assert_array_equal(
        np.asarray(bounded).view(np.uint32), np.asarray(whole).view(np.uint32)
    )


def test_parcellation_input_uses_first_winning_channel() -> None:
    """Ties and NaNs spanning channel 32 must preserve left/right cortex conditioning."""
    labels = np.arange(33, dtype=np.int32)
    model = SynthSegModel(
        labels, np.array([0, 1001, 2001], dtype=np.int32), labels % 2, labels, features=4,
    )
    scores = np.zeros((6, 33), dtype=np.float32)
    scores[0, [3, 32]] = 1
    scores[1, [3, 32]] = np.nan
    scores[2, 3] = 1
    scores[2, 32] = np.nan
    scores[3, [1, 3]] = 1
    scores[4, :] = np.nan
    scores[5, 3] = 1
    image = mx.zeros((1, 1, 1, 6, 1))
    inputs = model.parcellation_input(image, mx.array(scores[None, None, None]))
    cortex = np.asarray(inputs, dtype=np.float32)[0, 0, 0, :, 2]
    np.testing.assert_array_equal(cortex, [1, 1, 0, 0, 0, 1])


@pytest.mark.parametrize("outputs", [24, 48])
def test_qc_convolution_preserves_uniform_regions_and_their_boundaries(outputs: int) -> None:
    """Explicit zero padding leaves every output bit on the original grid unchanged."""
    mx.random.seed(197)
    layer = NaxConv5x5x5(24, outputs, 5)
    layer.eval()
    # The last threadgroup has unused SIMD groups beyond this slab.
    values = np.empty((2, 33, 36, 40, 24), dtype=np.float32)
    values[0] = 0.75
    values[1] = -0.125
    # Change one low-plane component at the far edge of an input halo.
    values[0, 18, 13, 17, -1] += 0.0001
    values[1, 14, 6, 6, 0] = 0.0
    padded = np.pad(values, [(0, 0), (0, 0), (0, 0), (0, 1), (0, 0)])
    actual = layer(mx.array(values))
    expected = layer(mx.array(padded))[:, :, :, :-1]
    mlxc.eval(actual, expected)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint32), np.asarray(expected).view(np.uint32)
    )


def test_full_width_qc_convolution_preserves_native_scores() -> None:
    """The 5³ quality-control convolution preserves every score bit."""
    mx.random.seed(39)
    qc = QCNet(labels=6, features=24)
    qc.eval()
    indices = mx.array(np.random.default_rng(39).integers(0, 6, (1, 16, 16, 32), np.int32))
    bounded = qc.score_indices(indices, bounded=True)
    native = qc.score_indices(indices)
    mlxc.eval(bounded, native)
    np.testing.assert_array_equal(
        np.asarray(bounded).view(np.uint32), np.asarray(native).view(np.uint32)
    )


@pytest.mark.parametrize(("batch", "width"), [(2, 32), (1, 48)])
def test_full_width_slab_probabilities_match_native_conv3d(
    monkeypatch: pytest.MonkeyPatch, batch: int, width: int,
) -> None:
    """Check both strip widths, slab halos and the second volume's depth offsets."""
    monkeypatch.setenv("MEDMLX_NAX_CONV", "0")
    mx.random.seed(17)
    net = UNet(1, 33, "unet", features=24)
    net.eval()
    mlxc.eval(net.parameters())
    image = mx.random.uniform(-1.0, 1.0, (batch, 48, 16, width, 1))
    bounded = net(image, bounded=True)
    whole = net(image)
    mlxc.eval(bounded, whole)
    np.testing.assert_array_equal(
        np.asarray(bounded).view(np.uint32), np.asarray(whole).view(np.uint32)
    )


def test_batch_norm_inv_std_weight_reflects_in_place_updates() -> None:
    """In-place slice mutations on BatchNorm3d.weight must not return stale scales."""
    from synthseg_mlx.mlx_model import BatchNorm3d

    bn = BatchNorm3d(4, eps=1e-3)
    before = np.array(bn.inv_std_weight(), dtype=np.float32)
    bn.weight[:] = 5.0
    after = np.array(bn.inv_std_weight(), dtype=np.float32)
    mlxc.eval(bn.weight)
    np.testing.assert_allclose(after, before * 5.0, rtol=1e-6, atol=1e-6)
