"""Record SynthSeg's five TensorFlow variants on HCC-TACE CT crops.

Runs the pinned upstream ``build_model``, ``preprocess`` and ``postprocess`` with the
reduced layer widths and seeded weights described by ``tests/fixtures/variants``.
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack, cast
from unittest.mock import patch

import nibabel as nib_runtime
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from record_preprocessing_reference import ArchiveWriter

    from synthseg_mlx._typing import NiftiApi, RealArray

# Keep the TensorFlow recorder independent of the MLX runtime environment.
nib = cast("NiftiApi", nib_runtime)
save_archive = cast("ArchiveWriter", np.savez_compressed)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/variants"
REVISION = "2a2aa3bbfccb83f8253a51ca8b329b9938a2646d"
VERSIONS = {"tensorflow": "2.20.0", "tf_keras": "2.20.1"}
SIZE = 16
CT_AFFINE = np.array(
    [[0, -0.8, 0, 8], [0, 0, 1.3, -9], [-1.2, 0, 0, 10], [0, 0, 0, 1]], dtype=np.float32
).astype(np.float64)

type Array = npt.NDArray[np.generic]
type Fixture = dict[str, Array]


class Variable(Protocol):
    """A Keras weight."""

    name: str

    def assign(self, value: Array) -> None: ...


class Graph[Output](Protocol):
    """The parts of a Keras model used here."""

    inputs: list[object]
    output: object
    weights: list[Variable]

    def predict(self, inputs: Array | list[Array], *, verbose: int) -> Output: ...


class Geometry(TypedDict):
    """Placement of a prepared image in its original grid."""

    shape: list[int]
    pad_idx: Array
    crop_idx: Array | None
    aff: Array
    im_res: Array


def load_upstream(source: Path, directory: Path) -> tuple[ModuleType, ModuleType]:
    """Import the pinned revision on TF-Keras and return its predictor and U-Net modules."""
    archive = subprocess.run(
        ["git", "-C", str(source), "archive", REVISION, "SynthSeg", "ext"],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=BytesIO(archive)) as files:
        files.extractall(directory, filter="data")
    # NumPy 2 rejects assigning this one-element array to a scalar.
    volumes = directory / "ext/lab2im/edit_volumes.py"
    old = "ras_axes_flo[i], ras_axes_flo[swapped_axis_idx]"
    code = volumes.read_text()
    if code.count(old) != 1:
        raise ValueError("Unexpected upstream orientation assignment")
    volumes.write_text(code.replace(old, old + ".item()"))

    keras = importlib.import_module("tf_keras")
    for package, expected in VERSIONS.items():
        found = importlib.import_module(package).__version__
        if found != expected:
            raise ValueError(f"{package} must be {expected}, got {found}")
    for name in ("", ".layers", ".backend", ".models"):
        sys.modules[f"keras{name}"] = importlib.import_module(f"tf_keras{name}")
    for name, scalar in (("int", int), ("float", float), ("bool", bool)):
        setattr(np, name, scalar)  # aliases that upstream uses and NumPy 2 removed
    sys.path.insert(0, str(directory))
    predictor = importlib.import_module("SynthSeg.predict_synthseg")

    def skip_checkpoint(*_args: object, **_kwargs: object) -> None:
        """The graph receives deterministic weights after construction."""

    keras.Model.load_weights = skip_checkpoint
    return predictor, importlib.import_module("ext.neuron.models")


def seeded_weights(fixture: Fixture) -> Fixture:
    """Generate the fixture's weights in Keras layout, keyed by variable name."""
    fields = ("layers", "keys", "shapes", "seeds", "scales", "offsets", "boost_indices",
              "boost_values")
    weights: Fixture = {}
    for layer, key, padded, seed, scale, offset, index, boost in zip(
        *(fixture[f"weight_{field}"] for field in fields), strict=True
    ):
        shape = tuple(int(size) for size in padded if size >= 0)
        values = np.random.default_rng(int(seed)).uniform(-1, 1, shape).astype(np.float32)
        values = values * scale + offset
        if index >= 0:
            values[int(index)] += boost
        weights[f"{layer}/{key}"] = values
    return weights


def build(
    predictor: ModuleType, unets: ModuleType, fixture: Fixture,
) -> tuple[Graph[list[Array]], Graph[Array]]:
    """Build upstream's graph at the fixture's widths; also return the parcellation input."""
    unet, encoder = unets.unet, unets.conv_enc
    widths = {"l2l": int(fixture["denoiser_features"])}
    captured: list[object] = []

    def small_unet(*args: object, **kwargs: object) -> Graph[object]:
        if kwargs["name"] == "unet_parc":
            captured.append(cast(Graph[object], kwargs["input_model"]).output)
        kwargs["nb_features"] = widths.get(str(kwargs["name"]), int(fixture["features"]))
        return unet(*args, **kwargs)

    def small_encoder(*args: object, **kwargs: object) -> Graph[object]:
        if "nb_features" in kwargs:  # the QC network; U-Nets pass their width by position
            kwargs["nb_features"] = int(fixture["features"])
        return encoder(*args, **kwargs)

    with patch.object(unets, "unet", small_unet), patch.object(unets, "conv_enc", small_encoder):
        flip = fixture["flip_indices"]
        model = predictor.build_model(
            path_model_segmentation=__file__,
            path_model_parcellation=__file__,
            path_model_qc=__file__,
            input_shape_qc=int(fixture["qc_shape"]),
            labels_segmentation=fixture["labels_segmentation"],
            labels_denoiser=fixture["labels_denoiser"],
            labels_parcellation=fixture["labels_parcellation"],
            labels_qc=fixture["labels_qc"],
            sigma_smoothing=0.5,
            flip_indices=flip if flip.size else None,
            robust=bool(fixture["robust"]),
            do_parcellation=True,
            do_qc=True,
        )
    weights = seeded_weights(fixture)
    names = {variable.name for variable in model.weights}
    if names != set(weights):
        raise ValueError(f"Weights differ from the graph: {sorted(names ^ set(weights))[:6]}")
    for variable in model.weights:
        variable.assign(weights[variable.name])
    parcellation_input = model.__class__(inputs=model.inputs[0], outputs=captured[0])
    return model, parcellation_input


def postprocess(
    predictor: ModuleType, fixture: Fixture, outputs: list[Array], dtype: type,
    **geometry: Unpack[Geometry],
) -> tuple[Array, Array, Array]:
    """Run upstream postprocessing on copies, because it edits its inputs."""
    return predictor.postprocess(
        outputs[0].astype(dtype),
        outputs[1].astype(dtype),
        labels_segmentation=fixture["labels_segmentation"],
        labels_parcellation=fixture["labels_parcellation"],
        fast=bool(fixture["fast"]),
        topology_classes=fixture["topology_classes"],
        v1=bool(fixture["v1"]),
        **geometry,
    )


def run_image(
    predictor: ModuleType, model: Graph[list[Array]], fixture: Fixture,
    image: RealArray, affine: RealArray, *,
    ct: bool = False, crop: int | None = None,
) -> tuple[Fixture, Array]:
    """Run upstream's file pipeline; also return volumes accumulated in float64."""
    with tempfile.TemporaryDirectory() as temporary:
        path, resampled = Path(temporary) / "image.nii.gz", Path(temporary) / "resampled.nii.gz"
        nib.save(nib.Nifti1Image(image, affine), str(path))
        data, grid, _, resolution, shape, padding, cropping = predictor.preprocess(
            str(path), ct=ct, n_levels=4, crop=crop, min_pad=crop or SIZE,
            path_resample=str(resampled),
        )
        prepared = np.asarray(nib.load(str(resampled if resampled.is_file() else path)).dataobj)
    outputs = model.predict([data, np.array([data.shape[1:-1]])], verbose=0)
    geometry = Geometry(
        shape=shape, pad_idx=padding, crop_idx=cropping, aff=grid, im_res=resolution
    )
    mask, _, volumes = postprocess(predictor, fixture, outputs, np.float32, **geometry)
    exact = postprocess(predictor, fixture, outputs, np.float64, **geometry)[2]
    return {
        "input": image, "input_affine": affine, "mask": mask, "affine": grid,
        "resampled": prepared.astype(np.float32), "qc": outputs[2], "volumes": volumes,
    }, exact


def main() -> None:
    """Record every variant and the Standard variant's float64 volumes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="SynthSeg Git checkout")
    default_ct = Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    parser.add_argument(
        "--ct", type=Path, default=Path(os.environ.get("MEDMLX_TEST_CT", default_ct))
    )
    parser.add_argument("--output", type=Path, default=ROOT / "work/real-reference")
    args = parser.parse_args()
    scan = np.asarray(nib.load(str(args.ct)).dataobj, dtype=np.float32)
    crop = scan[150 : 150 + SIZE, 220 : 220 + SIZE, 40 : 40 + SIZE]
    larger = scan[150 : 154 + SIZE, 220 : 224 + SIZE, 40 : 44 + SIZE]
    if crop.shape != (SIZE,) * 3 or larger.shape != (SIZE + 4,) * 3 or np.ptp(crop) == 0:
        raise ValueError(f"The CT is too small or constant at the recorded crop: {scan.shape}")
    network_input = ((crop - crop.min()) / np.ptp(crop))[::-1, :, ::-1][None, ..., None].copy()
    (args.output / "variants").mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="synthseg-source-") as directory:
        predictor, unets = load_upstream(args.source, Path(directory))
        for path in sorted(FIXTURES.glob("*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                fixture = dict(archive)
            model, parcellation_input = build(predictor, unets, fixture)
            outputs = model.predict([network_input, np.array([[SIZE] * 3])], verbose=0)
            geometry = Geometry(
                shape=[SIZE] * 3, pad_idx=np.array([0] * 3 + [SIZE] * 3), crop_idx=None,
                aff=np.eye(4), im_res=np.ones(3),
            )
            mask, posteriors, volumes = postprocess(
                predictor, fixture, outputs, np.float32, **geometry
            )
            record: Fixture = {
                "input": network_input, "segmentation": outputs[0], "parcellation": outputs[1],
                "qc": outputs[2], "mask": mask, "posteriors": posteriors, "volumes": volumes,
                "parcellation_input": parcellation_input.predict(network_input, verbose=0),
            }
            runs, exact = run_image(predictor, model, fixture, crop, np.eye(4))
            record |= {f"runner_{key}": value for key, value in runs.items()}
            if path.stem == "fast":
                tilted, _ = run_image(predictor, model, fixture, crop, CT_AFFINE, ct=True)
                cropped, _ = run_image(predictor, model, fixture, larger, np.eye(4), crop=SIZE)
                record |= {f"ct_runner_{key}": value for key, value in tilted.items()}
                record |= {f"crop_runner_{key}": value for key, value in cropped.items()}
            save_archive(args.output / "variants" / path.name, **record)
            if path.stem == "standard":
                np.savez_compressed(
                    args.output / "standard_reporting.npz",
                    source_revision=np.asarray(REVISION),
                    graph_volumes=postprocess(
                        predictor, fixture, outputs, np.float64, **geometry
                    )[2],
                    runner_volumes=exact,
                )
            print(f"Recorded {path.stem}: {len(np.unique(mask))} labels in the mask")


if __name__ == "__main__":
    main()
