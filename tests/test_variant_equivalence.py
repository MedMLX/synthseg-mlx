"""Reduced seeded graphs and complete runners against upstream TensorFlow/Keras."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, TypedDict, Unpack, cast

import mlx.core as mx
import nibabel as nib_runtime
import numpy as np
import pytest
from medmlx_core.errors import ModelExecutionError
from medmlx_core.outputs import validate_outputs
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_volume
from recording_types import Recording
from variant_fixtures import (
    assert_reporting_units,
    load_standard_volume_reference,
    load_variant,
    write_weights,
)

from synthseg_mlx import (
    SynthSegModel,
    medmlx,
    postprocess_arrays,
    predict_numpy,
    processing,
    qc_scores,
)
from synthseg_mlx._typing import (
    DoubleArray,
    FloatArray,
    IndexArray,
    NiftiApi,
    RealArray,
    Size,
)
from synthseg_mlx.variants import SynthSegVariant


class Flags(TypedDict):
    robust: bool
    fast: bool
    v1: bool


class PreprocessOptions(TypedDict):
    ct: bool
    crop: Size | None
    min_pad: Size | None


class LoaderOptions(Flags):
    sigma: float
    qc_shape: int
    labels_denoiser: IndexArray | None
    parc: bool


class SafeTensorWriter(Protocol):
    def save_safetensors(self, file: str, arrays: dict[str, mx.array]) -> None:
        """Write named native arrays to a safetensors file."""
        ...


nib = cast(NiftiApi, nib_runtime)


type ModelCase = tuple[Recording, SynthSegModel, list[Path], Flags]


def model_case(
    directory: Path, name: str, *, parc: bool = True
) -> tuple[Recording, SynthSegModel, list[Path], Flags]:
    """Construct a reduced fixture model and checkpoint paths for a variant."""
    fixture = load_variant(name)
    paths = write_weights(directory, fixture)
    options = cast(Flags, {key: bool(fixture[key]) for key in ("robust", "fast", "v1")})
    model = SynthSegModel.from_safetensors(
        paths[0],
        fixture["labels_segmentation"],
        paths[1],
        fixture["labels_parcellation"],
        paths[2],
        fixture["labels_qc"],
        fixture["flip_indices"],
        labels_denoiser=fixture["labels_denoiser"],
        features=int(fixture["features"]),
        denoiser_features=int(fixture["denoiser_features"]),
        qc_shape=int(fixture["qc_shape"]),
        parc=parc,
        **options,
    )
    return fixture, model, paths, options


@pytest.fixture(params=["standard", "fast", "robust", "v1", "v1_fast"])
def variant_case(request: pytest.FixtureRequest, tmp_path: Path) -> ModelCase:
    """Provide each source variant with its recorded data and native graph."""
    return model_case(tmp_path, cast(str, request.param))


@pytest.mark.parametrize("invalid", ["dtype", "nonfinite", "missing", "shape"])
def test_safetensors_reject_invalid_parameters(tmp_path: Path, invalid: str) -> None:
    """Reject missing, malformed, or non-finite checkpoint tensors."""
    _, model, (seg, parc, qc), _ = model_case(tmp_path, "standard")
    weights = cast("dict[str, mx.array]", mx.load(str(seg), format="safetensors"))
    key = next(iter(weights))
    if invalid == "dtype":
        weights[key] = weights[key].astype(mx.float16)
    elif invalid == "nonfinite":
        weights[key] = mx.full(weights[key].shape, float("nan"), dtype=mx.float32)
    elif invalid == "missing":
        del weights[key]
    else:
        weights[key] = mx.zeros((1,), dtype=mx.float32)
    bad = tmp_path / "bad.safetensors"
    cast(SafeTensorWriter, mx).save_safetensors(str(bad), weights)
    with pytest.raises(ModelExecutionError):
        model.load_safetensors(bad, parc, qc)


def test_variant_graph_matches_tensorflow(variant_case: ModelCase) -> None:
    """Compare each native variant graph and its outputs with TensorFlow recordings."""
    fixture, model, _, options = variant_case
    predictions = predict_numpy(model, fixture["input"])
    whole_graph = model(cast(MlxRuntime, mx).array(fixture["input"]))
    cast(MlxRuntime, mx).eval(*(value for value in whole_graph if value is not None))
    for field, actual, unstaged in zip(
        ("segmentation", "parcellation", "qc"), predictions, whole_graph, strict=True
    ):
        assert actual is not None and unstaged is not None
        assert actual.dtype == fixture[field].dtype
        np.testing.assert_allclose(
            actual, cast(RealArray, fixture[field]), rtol=1e-5, atol=1e-6, err_msg=field
        )
        # Stage-by-stage evaluation must not change any value of the one-graph result.
        np.testing.assert_array_equal(actual, cast(RealArray, np.array(unstaged)), err_msg=field)
    _, conditioning = model.segmentation_predictions(
        cast(MlxRuntime, mx).array(fixture["input"])
    )
    actual_cortex = model.cortex_labels[mx.argmax(conditioning, axis=-1)]
    np.testing.assert_array_equal(
        cast(RealArray, np.array(actual_cortex)),
        fixture["parcellation_input"][..., 2] > 0,
    )
    quality = qc_scores(predictions[2], **options)
    expected_dtype = np.float64 if model.variant is SynthSegVariant.STANDARD else np.float32
    assert quality.dtype == expected_dtype
    assert_reporting_units(
        quality,
        np.around(np.clip(fixture["qc"].squeeze()[1:], 0, 1), 4),
        decimals=4,
    )
    mask, _, volumes = postprocess_arrays(
        *predictions[:2],
        shape=[16] * 3,
        pad_idx=np.array([0, 0, 0, 16, 16, 16]),
        crop_idx=None,
        labels_segmentation=fixture["labels_segmentation"],
        labels_parcellation=fixture["labels_parcellation"],
        affine=np.eye(4),
        image_resolution=np.ones(3),
        topology_classes=cast(IndexArray, fixture["topology_classes"]),
        **options,
    )
    np.testing.assert_array_equal(mask, fixture["mask"])
    reference_volumes = (
        load_standard_volume_reference()
        if model.variant is SynthSegVariant.STANDARD
        else fixture["volumes"]
    )
    assert_reporting_units(volumes, reference_volumes, decimals=3)


def reduced_runner(
    fixture: Recording,
    model: SynthSegModel,
    weights: list[Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configure the runner to use the reduced recorded graph and labels."""
    original_preprocess, original_loader = processing.preprocess, SynthSegModel.from_safetensors

    def small_preprocess(
        *args: *tuple[RealArray, DoubleArray, RealArray], **kwargs: Unpack[PreprocessOptions]
    ) -> tuple[RealArray, DoubleArray, RealArray, list[int], IndexArray, IndexArray | None]:
        """Run source-order preprocessing at the reduced fixture size."""
        return original_preprocess(*args, n_levels=4, **kwargs)

    def small_model(
        *args: *tuple[
            Path, IndexArray, Path | None, IndexArray, Path, IndexArray, IndexArray | None
        ],
        **kwargs: Unpack[LoaderOptions],
    ) -> SynthSegModel:
        """Load the selected model using reduced fixture feature counts."""
        return original_loader(*args, features=2, denoiser_features=1, **kwargs)

    # Only sizes and synthetic checkpoint pins change; every pipeline stage runs.
    monkeypatch.setattr(processing, "preprocess", small_preprocess)
    monkeypatch.setattr(medmlx, "_MIN_PAD", 16)
    monkeypatch.setattr(medmlx, "_QC_SHAPE", 16)
    monkeypatch.setattr(SynthSegModel, "from_safetensors", small_model)
    labels = medmlx.select_labels(model.variant)
    reduced = labels.__class__(
        segmentation=labels.segmentation,
        segmentation_names=labels.segmentation_names,
        topology_classes=labels.topology_classes,
        parcellation=fixture["labels_parcellation"],
        volume_labels=fixture["volume_labels"],
        volume_names=fixture["volume_names"],
        qc=labels.qc,
        qc_names=labels.qc_names,
        flip_indices=labels.flip_indices,
    )

    def reduced_labels(_variant: SynthSegVariant, *, parc: bool = True) -> medmlx.LabelSelection:
        """Return selected reduced label metadata for the fixture variant."""
        if parc:
            return reduced
        n_seg = len(fixture["labels_segmentation"])
        volume_labels, volume_names = reduced.volume_labels, reduced.volume_names
        if bool(fixture["v1"]):
            volume_labels, volume_names = volume_labels[:n_seg], volume_names[:n_seg]
        else:
            volume_labels = np.concatenate([volume_labels[:n_seg], volume_labels[-1:]])
            volume_names = np.concatenate([volume_names[:n_seg], volume_names[-1:]])
        return medmlx.LabelSelection(
            segmentation=reduced.segmentation,
            segmentation_names=reduced.segmentation_names,
            topology_classes=reduced.topology_classes,
            parcellation=reduced.parcellation,
            volume_labels=volume_labels,
            volume_names=volume_names,
            qc=reduced.qc,
            qc_names=reduced.qc_names,
            flip_indices=reduced.flip_indices,
        )

    monkeypatch.setattr(medmlx, "select_labels", reduced_labels)


def assert_runner_files(
    result: medmlx.RunResult,
    fixture: Recording,
    *,
    ct: bool = False,
    prefix: str | None = None,
) -> None:
    """Compare the written mask and resampled input with a recorded upstream runner."""
    prefix = ("ct_" if ct else "") if prefix is None else prefix
    checked = validate_outputs(cast(Mapping[str, object], result))
    assert {role: entry["kind"] for role, entry in checked.artifacts.items()} == {
        "mask": "label_map",
        "resampled_input": "registered_image",
        "volumes": "measurement",
        "qc_scores": "measurement",
        **({"posteriors": "feature_tensor"} if "posteriors" in checked.paths else {}),
    }
    mask = nib.load(result["outputs"]["mask"])
    resampled = nib.load(result["outputs"]["resampled_input"])
    data = cast(IndexArray, np.asanyarray(mask.dataobj))
    np.testing.assert_array_equal(data, cast(IndexArray, fixture[f"{prefix}runner_mask"]))
    np.testing.assert_allclose(
        mask.affine, cast(DoubleArray, fixture[f"{prefix}runner_affine"]), rtol=1e-6, atol=1e-6
    )
    assert mask.get_data_dtype() == np.dtype("int32")
    np.testing.assert_allclose(resampled.affine, mask.affine, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        cast(RealArray, np.asanyarray(resampled.dataobj)),
        cast(FloatArray, fixture[f"{prefix}runner_resampled"]),
        rtol=1e-6,
        atol=1e-5,
    )


def test_variant_runner_uses_the_same_graph_and_processing(
    variant_case: ModelCase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare end-to-end variant runner outputs with the source fixture."""
    fixture, model, weights, options = variant_case
    reduced_runner(fixture, model, weights, monkeypatch)
    image = tmp_path / "image.nii.gz"
    nib.save(nib.Nifti1Image(fixture["runner_input"], fixture["runner_input_affine"]), str(image))
    result = medmlx.run(
        image_path=image,
        weights_path=tmp_path,
        output_dir=tmp_path / "out",
        **options,
    )
    assert_runner_files(result, fixture)
    # Upstream sums non-Standard volumes in float32; the runner's sums are exact to
    # float64 level, so compare non-Standard variants against float64 NumPy accumulation
    # on the same prepared input and network output.
    if not options["fast"] and not options["robust"] and not options["v1"]:
        expected_volumes: RealArray = load_standard_volume_reference("runner")
    else:
        prepared = medmlx.prepare_image(
            read_volume(image, dtype=None), tmp_path / "ref_resampled.nii.gz", ct=False
        )
        labels = medmlx.select_labels(model.variant)
        segmentation, parcellation, _ = predict_numpy(model, prepared.network_input)
        expected_volumes = processing.postprocess(
            segmentation,
            parcellation,
            prepared.shape,
            prepared.pad_indices,
            prepared.crop_indices,
            labels.segmentation,
            labels.parcellation,
            prepared.affine,
            prepared.resolution,
            options["fast"],
            labels.topology_classes,
            options["v1"],
            volume_dtype=np.float64,
            return_posteriors=False,
        )[2]
    assert_reporting_units(
        list(result["details"]["volumes_mm3"].values()), expected_volumes, decimals=3
    )
    quality = np.around(np.clip(fixture["runner_qc"].squeeze()[1:], 0, 1), 4)
    assert_reporting_units(list(result["details"]["qc_scores"].values()), quality, decimals=4)


@pytest.mark.parametrize(("unit", "scale"), [("meter", 1e-3), ("micron", 1e3)])
def test_runner_converts_meter_and_micron_headers_to_millimeters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str, scale: float
) -> None:
    """A meter or micron copy of the input gives the millimeter run's outputs, in mm."""
    fixture, model, weights, options = model_case(tmp_path, "standard")
    reduced_runner(fixture, model, weights, monkeypatch)
    affine = fixture["runner_input_affine"].copy()
    affine[:3] *= scale
    image = tmp_path / "image.nii.gz"
    converted = nib.Nifti1Image(fixture["runner_input"], affine)
    converted.header.set_sform(affine, 4)
    converted.header.set_qform(affine, 1)
    converted.header.set_xyzt_units(unit, "unknown")
    converted.header["pixdim"] = np.array(
        [1.0, *np.linalg.norm(affine[:3, :3], axis=0), 1.0, 1.0, 1.0, 1.0]
    )
    nib.save(converted, str(image))
    result = medmlx.run(
        image_path=image, weights_path=tmp_path, output_dir=tmp_path / "out", **options
    )
    assert_runner_files(result, fixture)
    for role in ("mask", "resampled_input"):
        written = nib.load(result["outputs"][role])
        assert written.header.get_xyzt_units()[0] == "mm"
        if role == "mask":
            assert [int(written.header[key]) for key in ("sform_code", "qform_code")] == [4, 1]


def test_runner_rejects_unreported_translation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of the input cannot accompany a mask on a shifted voxel grid."""
    fixture, model, weights, options = model_case(tmp_path, "fast")
    reduced_runner(fixture, model, weights, monkeypatch)
    preprocess = processing.preprocess

    def shifted_preprocess(
        *args: *tuple[RealArray, DoubleArray, RealArray], **kwargs: Unpack[PreprocessOptions]
    ) -> tuple[RealArray, DoubleArray, RealArray, list[int], IndexArray, IndexArray | None]:
        data, affine, zooms, shape, padding, crop = preprocess(*args, **kwargs)
        shifted = affine.copy()
        shifted[0, 3] += 0.0078125
        return data, shifted, zooms, shape, padding, crop

    monkeypatch.setattr(processing, "preprocess", shifted_preprocess)
    image = tmp_path / "image.nii.gz"
    affine = np.eye(4)
    affine[0, 3] = 1024.0
    nib.save(nib.Nifti1Image(fixture["runner_input"], affine), str(image))
    with pytest.raises(ModelExecutionError, match="matching resampled image"):
        medmlx.run(
            image_path=image, weights_path=tmp_path, output_dir=tmp_path / "out", **options
        )


@pytest.mark.parametrize("failure", ["rename", "stale removal"])
def test_publication_failure_restores_prior_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    fixture, model, weights, options = model_case(tmp_path, "fast")
    reduced_runner(fixture, model, weights, monkeypatch)
    image = tmp_path / "image.nii.gz"
    nib.save(nib.Nifti1Image(fixture["runner_input"], fixture["runner_input_affine"]), str(image))
    output = tmp_path / "out"
    output.mkdir()
    old = {output / name: name.encode() for name in medmlx.OUTPUT_FILES.values()}
    for path, contents in old.items():
        path.write_bytes(contents)

    if failure == "rename":
        replace = os.replace
        failed = False

        def fail_second(source: Path, destination: Path) -> None:
            nonlocal failed
            if destination == output / medmlx.OUTPUT_FILES["resampled_input"] and not failed:
                failed = True
                raise OSError("injected publication failure")
            replace(source, destination)

        monkeypatch.setattr(medmlx.os, "replace", fail_second)
    else:
        unlink = Path.unlink
        failed = False

        def fail_stale(path: Path, missing_ok: bool = False) -> None:
            nonlocal failed
            if path == output / medmlx.OUTPUT_FILES["posteriors"] and not failed:
                failed = True
                raise OSError("injected publication failure")
            unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", fail_stale)

    with pytest.raises(OSError, match="injected publication failure"):
        medmlx.run(
            image_path=image,
            weights_path=tmp_path,
            output_dir=output,
            overwrite=True,
            save_posteriors=False,
            **options,
        )
    for path, contents in old.items():
        assert path.read_bytes() == contents
    assert not list(output.glob(".synthseg-*"))


@pytest.mark.parametrize("save_posteriors", [False, True])
def test_variant_runner_supports_crop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    save_posteriors: bool,
) -> None:
    """``crop`` matches upstream's ``--crop``: it also becomes the minimum pad."""

    fixture, model, weights, options = model_case(tmp_path, "fast")
    reduced_runner(fixture, model, weights, monkeypatch)
    image = tmp_path / "image.nii.gz"
    nib.save(
        nib.Nifti1Image(fixture["crop_runner_input"], fixture["crop_runner_input_affine"]),
        str(image),
    )
    result = medmlx.run(
        image_path=image,
        weights_path=tmp_path,
        output_dir=tmp_path / "out",
        crop=16,
        save_posteriors=save_posteriors,
        **options,
    )
    assert_runner_files(result, fixture, prefix="crop_")
    assert ("posteriors" in result["outputs"]) is save_posteriors
    assert_reporting_units(
        list(result["details"]["volumes_mm3"].values()), fixture["crop_runner_volumes"], decimals=3
    )


def test_ct_runner_matches_upstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the CT runner's clipping and 1 mm resampling with the source fixture."""
    fixture, model, weights, options = model_case(tmp_path, "fast")
    reduced_runner(fixture, model, weights, monkeypatch)
    image = tmp_path / "image.nii"
    nib.save(
        nib.Nifti1Image(fixture["ct_runner_input"], fixture["ct_runner_input_affine"]), str(image)
    )
    result = medmlx.run(
        image_path=image, weights_path=tmp_path, output_dir=tmp_path / "out", ct=True, **options
    )
    assert_runner_files(result, fixture, ct=True)



def test_loaded_model_matches_upstream_runner_across_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One loaded model reproduces the recorded MRI and CT runner outputs in turn."""
    fixture, model, weights, options = model_case(tmp_path, "fast")
    reduced_runner(fixture, model, weights, monkeypatch)
    mri = tmp_path / "mri.nii.gz"
    nib.save(nib.Nifti1Image(fixture["runner_input"], fixture["runner_input_affine"]), str(mri))
    ct = tmp_path / "ct.nii"
    nib.save(
        nib.Nifti1Image(fixture["ct_runner_input"], fixture["ct_runner_input_affine"]), str(ct)
    )
    marker = tmp_path / ".medmlx-revision"
    marker.write_text("a" * 40)
    with medmlx.load_model(weights_path=tmp_path, **options) as loaded:
        first = loaded.run(image_path=mri, output_dir=tmp_path / "mri")
        assert_runner_files(first, fixture)
        marker.write_text("b" * 40)
        second = loaded.run(image_path=ct, output_dir=tmp_path / "ct", ct=True)
        assert_runner_files(second, fixture, ct=True)
        assert first["details"]["weights_revision"] == "a" * 40
        assert second["details"]["weights_revision"] == "a" * 40
    with pytest.raises(RuntimeError, match="closed"):
        loaded.run(image_path=mri, output_dir=tmp_path / "again")

def test_runner_without_parcellation_needs_only_segmentation_and_qc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run segmentation and QC without loading a parcellation checkpoint."""
    fixture, model, weights, options = model_case(tmp_path, "fast")
    reduced_runner(fixture, model, weights, monkeypatch)
    weights[1].unlink()
    image = tmp_path / "image.nii.gz"
    nib.save(nib.Nifti1Image(fixture["runner_input"], fixture["runner_input_affine"]), str(image))
    result = medmlx.run(
        image_path=image,
        weights_path=tmp_path,
        output_dir=tmp_path / "out",
        parc=False,
        **options,
    )
    mask = cast(IndexArray, np.asanyarray(nib.load(result["outputs"]["mask"]).dataobj))
    assert np.isin(mask, fixture["labels_segmentation"]).all()
    assert set(result["details"]["volumes_mm3"]) == set(
        medmlx.select_labels(model.variant, parc=False).volume_names[1:]
    )
    quality = np.around(np.clip(fixture["runner_qc"].squeeze()[1:], 0, 1), 4)
    assert_reporting_units(list(result["details"]["qc_scores"].values()), quality, decimals=4)


@pytest.mark.parametrize("name", ["standard", "fast", "robust", "v1", "v1_fast"])
def test_segmentation_and_qc_without_parcellation(tmp_path: Path, name: str) -> None:
    """Omitting parcellation preserves the recorded segmentation and QC predictions."""
    fixture, model, _, _ = model_case(tmp_path, name, parc=False)
    segmentation, parcellation, quality = predict_numpy(model, fixture["input"])
    assert parcellation is None
    for actual, field in ((segmentation, "segmentation"), (quality, "qc")):
        np.testing.assert_allclose(
            actual, cast(RealArray, fixture[field]), rtol=1e-5, atol=1e-6, err_msg=field
        )


def test_fast_fp16_preserves_float32_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``fast-fp16`` keeps float32 outputs and matches the recorded standard predictions."""
    fixture = load_variant("standard")
    paths = write_weights(tmp_path, fixture)
    model = SynthSegModel.from_safetensors(
        paths[0],
        fixture["labels_segmentation"],
        paths[1],
        fixture["labels_parcellation"],
        paths[2],
        fixture["labels_qc"],
        fixture["flip_indices"],
        labels_denoiser=fixture["labels_denoiser"],
        features=int(fixture["features"]),
        denoiser_features=int(fixture["denoiser_features"]),
        qc_shape=int(fixture["qc_shape"]),
        precision="fast-fp16",
    )
    segmentation, parcellation, quality = predict_numpy(model, fixture["input"])
    assert parcellation is not None
    for actual, field in (
        (segmentation, "segmentation"),
        (parcellation, "parcellation"),
        (quality, "qc"),
    ):
        assert actual.dtype == np.float32
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(
            actual, cast(RealArray, fixture[field]), rtol=1e-2, atol=5e-3, err_msg=field
        )
    monkeypatch.setenv("MEDMLX_NAX_CONV", "0")
    fallback_seg, fallback_parc, fallback_qc = predict_numpy(model, fixture["input"])
    assert fallback_parc is not None
    for actual, field in (
        (fallback_seg, "segmentation"),
        (fallback_parc, "parcellation"),
        (fallback_qc, "qc"),
    ):
        assert actual.dtype == np.float32
        np.testing.assert_allclose(
            actual, cast(RealArray, fixture[field]), rtol=1e-2, atol=5e-3, err_msg=field
        )


@pytest.mark.parametrize("name", ["standard", "fast", "robust", "v1", "v1_fast"])
def test_upstream_labels_and_postprocessing(name: str) -> None:
    """Compare selected variant labels and postprocessing with upstream recordings."""
    fixture = load_variant(name)
    variant = SynthSegVariant(name)
    labels = medmlx.select_labels(variant)
    assert np.array_equal(labels.segmentation, fixture["labels_segmentation"])
    assert np.array_equal(labels.flip_indices, fixture["flip_indices"])
    assert np.array_equal(labels.qc, fixture["labels_qc"])
    assert np.array_equal(labels.topology_classes, fixture["topology_classes"])
    assert ("total intracranial" in labels.volume_names) is (not variant.v1)
    if variant.robust:
        assert np.array_equal(medmlx.denoiser_labels(), fixture["labels_denoiser"])
    original_segmentation = fixture["segmentation"].copy()
    original_parcellation = fixture["parcellation"].copy()
    actual = postprocess_arrays(
        fixture["segmentation"],
        fixture["parcellation"],
        shape=[16] * 3,
        pad_idx=np.array([0, 0, 0, 16, 16, 16]),
        crop_idx=None,
        labels_segmentation=fixture["labels_segmentation"],
        labels_parcellation=fixture["labels_parcellation"],
        affine=np.eye(4),
        image_resolution=np.ones(3),
        topology_classes=cast(IndexArray, fixture["topology_classes"]),
        robust=variant.robust,
        fast=variant.fast,
        v1=variant.v1,
    )
    np.testing.assert_array_equal(fixture["segmentation"], original_segmentation)
    np.testing.assert_array_equal(fixture["parcellation"], original_parcellation)
    for field, value in zip(("mask", "posteriors", "volumes"), actual, strict=True):
        assert cast(RealArray, value).dtype == fixture[field].dtype
        if field == "mask":
            np.testing.assert_array_equal(value, cast(RealArray, fixture[field]))
        elif field == "volumes":
            expected = load_standard_volume_reference() if name == "standard" else fixture[field]
            assert_reporting_units(value, expected, decimals=3)
        else:
            np.testing.assert_allclose(
                cast(RealArray, value), cast(RealArray, fixture[field]), rtol=1e-6, atol=1e-7
            )
