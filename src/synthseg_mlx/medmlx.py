"""medmlx declaration and end-to-end runner for SynthSeg 2.0 and 1.0 variants.

Implements input admission, output checks and label names, and the native MLX
execution. SynthSeg's preprocessing, postprocessing, NIfTI and CSV helpers are
ported in this package (see THIRD_PARTY_NOTICES.md). The mask is returned in the
input's orientation, on the input grid or a resampled 1 mm grid; inside the networks
the volume is in RAS order.
"""

from __future__ import annotations

import gzip
import math
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

from synthseg_mlx._typing import (
    DoubleArray,
    FloatArray,
    ImageHeader,
    IndexArray,
    LabelArray,
    NameArray,
    RealArray,
    Size,
)

if TYPE_CHECKING:
    from medmlx_core.volumes import StoredScalar, Volume
    from mlx.core import array as NativeArray

    from synthseg_mlx.mlx_model import SynthSegModel

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file, output_targets, publish
from medmlx_core.geometry import same_grid
from medmlx_core.outputs import Artifact, OutputLabel, artifact
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.volumes import read_volume, write_volume
from medmlx_core.weights import model_folder, weights_revision

from synthseg_mlx.label_data import label_names
from synthseg_mlx.variants import (
    UPSTREAM_REVISION,
    Precision,
    SynthSegVariant,
    parse_variant,
)

MODEL: ModelDeclaration = {
    "id": "synthseg",
    "label": "SynthSeg 2.0",
    "task": "segmentation",
    "input_requirements": [
        {"images": {"image_path": {"modality": "MRI"}}, "arguments": {"ct": False}},
        {"images": {"image_path": {"modality": "CT", "units": "HU"}}, "arguments": {"ct": True}},
    ],
    "run": "synthseg_mlx.medmlx:run",
    "validate_arguments": "synthseg_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "synthseg_mlx.medmlx:estimate_peak_bytes",
    "cohort": "synthseg_mlx.medmlx:load_model",
    # Measured MLX peak for an uncropped 192x256x256 T1 MRI with parcellation, the
    # default `run` path; larger inputs need more and `crop` lowers it.
    "peak_memory_gb": 7.8,
    "summary": (
        "Brain MRI (or CT in Hounsfield units) segmentation with cortical parcellation, "
        "regional volumes and QC scores."
    ),
    "labels": {str(value): name for value, name in label_names().items()},
    "example_arguments": {
        "image_path": "brain_t1.nii.gz",
        "output_dir": "synthseg_out",
    },
}

# Source revision recorded for the standard variant (the code extracted into this
# package); the other variants record UPSTREAM_REVISION. See THIRD_PARTY_NOTICES.md.
SYNTHSEG_REVISION = "d6a64db19ec7b8b71c64edd59e7e485e0235c26c"
OUTPUT_FILES = {
    "mask": "mask.nii.gz",
    "resampled_input": "resampled_input.nii.gz",
    "volumes": "volumes.csv",
    "qc_scores": "qc.csv",
    "posteriors": "posteriors.nii.gz",
}
# Written only when save_posteriors is true; always reserved against overwrite.
_OPTIONAL_OUTPUT_ROLES = frozenset({"posteriors"})
# Fixed settings, as in upstream's CLI: minimum padded size per axis (voxels), the QC
# crop size (voxels), and the sigma (voxels) of the Gaussian smoothing of posteriors.
_MIN_PAD = 128
_QC_SHAPE = 224
_SIGMA = 0.5
_WEIGHTS_HINT = (
    "Omit weights_path to download the native MedMLX/synthseg-mlx bundle automatically, "
    "or supply a folder holding the selected variant's native safetensors files."
)


class LabelFact(TypedDict):
    """A segmentation or parcellation label value and its FreeSurfer-table name."""

    value: int
    name: str


class RuntimeFacts(TypedDict):
    """Runtime record under ``details.runtime``: versions, device and stage timings.

    Timings are seconds; ``peak_memory_bytes`` is MLX's peak memory from the start of
    execution through postprocessing and the output writes.
    ``source_revision`` is ``SYNTHSEG_REVISION`` for the standard variant and
    ``UPSTREAM_REVISION`` otherwise; ``volume_accumulator`` is float64 for every variant.
    """

    backend: str
    mlx: str
    numpy: str
    dtype: str
    precision: Precision
    volume_accumulator: str
    source_revision: str
    mlx_default_device: str
    preprocessing_seconds: float
    model_load_seconds: float
    network_seconds: float
    postprocessing_seconds: float
    peak_memory_bytes: int | None


class OutputDetails(TypedDict):
    """Facts validated from the run outputs.

    ``grid`` is ``synthseg_1mm`` when the image was resampled and ``input`` otherwise;
    ``affine`` and ``shape`` are the mask's; ``voxel_counts`` are keyed by label name.
    """

    labels: list[LabelFact]
    voxel_counts: dict[str, int]
    shape: list[int]
    dtype: str
    affine: list[list[float]]
    grid: str
    volumes_mm3: dict[str, float]
    qc_scores: dict[str, float]


class RunDetails(OutputDetails):
    """``OutputDetails`` plus the call options and runtime facts added by ``run``."""

    weights_revision: str | None
    ct: bool
    runtime: RuntimeFacts
    duration_seconds: float
    variant: str
    robust: bool
    fast: bool
    v1: bool
    parc: bool


class RunOutputs(TypedDict):
    """Output file paths by role; ``posteriors`` is present only with ``save_posteriors``."""

    mask: str
    resampled_input: str
    volumes: str
    qc_scores: str
    posteriors: NotRequired[str]


# Return value of ``run``: ``outputs`` and ``artifacts`` share the roles of ``RunOutputs``.
type RunResult = _RunResult[RunDetails, RunOutputs]


@dataclass(frozen=True, slots=True)
class LabelSelection:
    """Label arrays for one variant, each indexed like the network channels.

    ``segmentation`` and ``parcellation`` are sorted unique label values (background
    first); ``segmentation_names``, ``topology_classes``, ``qc`` and ``qc_names`` align
    with ``segmentation``, and the parcellation names omit the background.
    ``volume_labels`` and ``volume_names`` list the ``volumes.csv`` columns (the
    background is dropped on write); total intracranial is last here and written first.
    ``flip_indices`` swaps left and right labels and is empty for fast variants.
    """

    segmentation: IndexArray
    segmentation_names: NameArray
    topology_classes: IndexArray
    parcellation: IndexArray
    volume_labels: IndexArray
    volume_names: NameArray
    qc: IndexArray
    qc_names: NameArray
    flip_indices: IndexArray


@dataclass(frozen=True, slots=True)
class _PreparedImage:
    """Outputs of ``preprocess`` plus the source header used when writing results."""

    network_input: RealArray
    affine: DoubleArray
    resolution: RealArray
    shape: list[int]
    pad_indices: IndexArray
    crop_indices: IndexArray | None
    header: ImageHeader
    resampled: bool


def _move_from(staged: Path) -> Callable[[Path], None]:
    """Return a ``publish`` writer that moves an already checked file into place."""
    return lambda target: os.replace(staged, target)


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Scale the measured parcellation peak by padded 1 mm network volume."""
    if len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape, spacing = images[0]["shape"], images[0]["spacing_mm"]
    if len(shape) != 3 or not spacing or len(spacing) != 3:
        return None
    extent = [n * mm for n, mm in zip(shape, spacing, strict=True)]
    if not all(math.isfinite(x) and 0 < x < 2**31 for x in extent):
        return None
    from synthseg_mlx.processing import network_padded_shape

    crop = _validate_crop(cast(int | Sequence[int] | None, arguments.get("crop")))
    padded = math.prod(network_padded_shape(
        shape, spacing, crop=crop, min_pad=crop if crop is not None else _MIN_PAD,
    ))
    # Standard FP32 parcellation, decimal bytes (docs/technical.md). Use the
    # larger recorded Mac peak for an unknown device. Beyond the largest grid
    # retain the original full-volume slope rather than extrapolating a plateau.
    anchor = 160 * 192 * 192
    full = 192 * 256 * 256
    baseline = 424_000_000
    measured = 4_672_000_000 if device.get("device_name") == "Apple M5 Max" else 6_275_000_000
    if padded <= anchor:
        return baseline + math.ceil((measured - baseline) * padded / anchor)
    full_peak = 7_800_000_000
    if padded < full:
        return measured + math.ceil((full_peak - measured) * (padded - anchor) / (full - anchor))
    return baseline + math.ceil((full_peak - baseline) * padded / full)


def validate_arguments(
    *, robust: bool, fast: bool, v1: bool, parc: bool, precision: Precision,
    crop: int | Sequence[int] | None, **_: object,
) -> None:
    """Validate network selection, precision and crop dimensions without file I/O."""
    _check_variant(robust=robust, fast=fast, v1=v1, parc=parc, precision=precision)
    _validate_crop(crop)


def run(
    *,
    image_path: str | os.PathLike[str],
    weights_path: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str],
    ct: bool = False,
    robust: bool = False,
    fast: bool = False,
    v1: bool = False,
    crop: int | Sequence[int] | None = None,
    parc: bool = True,
    save_posteriors: bool = False,
    overwrite: bool = False,
    precision: Precision = "source-fp32",
) -> RunResult:
    """Segment one 3D brain NIfTI with SynthSeg, optionally parcellate cortex, and score QC.

    MRI intensities are clipped at the 0.5th and 99.5th percentiles and scaled to
    [0, 1]; CT is first clipped to [0, 80] HU. The input must be finite and
    nonconstant, with at least three voxels per axis. The source dimension heuristic
    additionally rejects a final axis of three voxels. Four through ten emit a
    warning and can fail later in padding when that axis remains ten or smaller.
    Normalization does not establish model accuracy for every contrast or acquisition.
    The image is resampled to 1 mm when a voxel size differs by more than 0.05 mm and
    reoriented to RAS for the networks; the written mask is oriented like the
    (resampled) input. Labels follow FreeSurfer's lookup table. To segment several
    images with one set of loaded networks, use :func:`load_model`.

    Args:
        image_path: One 3D brain MRI ``.nii``/``.nii.gz`` (any contrast or resolution),
            or a CT in Hounsfield units when ``ct`` is true. Meter and micron spatial units
            are converted to mm and unspecified is taken as mm; header spacing must match
            the affine, and the grid axes must be orthogonal.
        weights_path: Optional local folder with the selected segmentation
            checkpoint and the 2.0 QC checkpoint, plus the 2.0 parcellation checkpoint
            when ``parc=True``. All checkpoints must be native ``.safetensors`` files.
            Omit to download and reuse the MedMLX/synthseg-mlx bundle automatically.
        output_dir: Directory for the outputs; created if missing.
        ct: Clip intensities to [0, 80] before normalization, for CT input.
        robust: Use the separate 2.0 cascade; implies fast and excludes v1.
        fast: Skip left/right averaging and topological-class cleanup.
        v1: Use 1.0 weights/labels, 18 neutral labels and no intracranial volume.
        crop: Centre-crop size in voxels (one int, a one-element sequence or three ints
            in RAS order, rounded up to multiples of 32) analysed before padding, as
            upstream's ``--crop``. ``None`` (default) pads to 128 without cropping;
            otherwise this also becomes the minimum pad, matching upstream.
        parc: ``True`` (default) replaces cortex labels 3/42 with Desikan-Killiany
            parcels (1001-1035, 2001-2035) in the mask and reports their volumes, as
            upstream's ``--parc``. ``False`` keeps cortex labels 3/42 and omits parcel
            volume columns; QC uses the same segmentation output in both cases,
            which differs from upstream's ``--qc`` without ``--parc`` (see the
            README).
        save_posteriors: ``False`` (default); ``True`` also writes ``posteriors.nii.gz``
            (upstream's ``--post``): per-voxel segmentation-label probabilities, float32,
            channels in sorted unique segmentation-label order, background first,
            on the mask's grid. ``details.labels`` also includes parcellation labels.
        overwrite: Replace existing outputs once the run succeeds; a failed run keeps
            them. Input/output aliases are always refused. A rerun also removes a
            ``posteriors.nii.gz`` it does not write.
        precision: ``source-fp32`` (default) keeps each variant's arithmetic.
            ``fast-fp16`` casts 3x3x3 convolutions to float16 for NAX acceleration while
            keeping normalization, ELU, softmax, QC and returned posteriors in float32.
            ``compensated-fp32`` is limited to the standard 2.0 graph and uses
            compensated Metal operators for segmentation/parcellation convolution,
            normalization, ELU, softmax and smoothing. It smooths each segmentation
            prediction before averaging. QC retains its usual arithmetic.

    Writes ``mask.nii.gz`` (int32 FreeSurfer labels, with cortex parcellated when
    ``parc`` is true),
    ``resampled_input.nii.gz``, ``volumes.csv`` (mm³), ``qc.csv`` and, when
    ``save_posteriors`` is true, ``posteriors.nii.gz``. The mask is on SynthSeg's
    input grid or a resampled 1 mm grid: inputs whose voxel sizes differ
    from 1 mm by more than 0.05 mm are resampled, and ``resampled_input.nii.gz``
    holds the image on the mask's grid (a copy of the input when no resampling was
    needed).

    Returns:
        ``{"outputs": ..., "artifacts": ..., "details": ...}``; outputs and artifacts are
        keyed by role. Roles are ``mask``,
        ``resampled_input``, ``volumes``, ``qc_scores`` and, when requested,
        ``posteriors``. ``artifacts`` marks ``mask`` as a label map with its label names,
        ``resampled_input`` as a registered image, the posteriors as a feature tensor and
        the CSVs as measurements. ``details`` holds label facts, volumes (mm^3), QC scores, the
        variant flags and runtime timings.

    Raises:
        InvalidInputError: For invalid options, an unreadable, non-3D, non-finite or
            constant image, a degenerate affine, or existing outputs without ``overwrite``.
        AssetNotReadyError: If the weights directory or a required checkpoint is
            missing, or a checkpoint does not match the expected network.
        ModelExecutionError: If the written files fail the output checks.
    """

    started = time.perf_counter()
    variant = _check_variant(robust=robust, fast=fast, v1=v1, parc=parc, precision=precision)
    image, paths, source, crop = _case_inputs(
        image_path,
        output_dir,
        ct=ct,
        crop=crop,
        save_posteriors=save_posteriors,
        overwrite=overwrite,
    )
    # Every argument is checked; verify MLX before any weights download.
    if weights_path is None:
        from medmlx_core.runtime import import_mlx

        import_mlx()
    models_dir = model_folder("synthseg", weights_path)
    _require_weight_files(models_dir, variant, parc=parc)
    return _segment(
        image,
        source,
        paths,
        weights_revision(models_dir),
        lambda labels: _load_model(models_dir, labels, variant, parc=parc, precision=precision),
        ct=ct,
        variant=variant,
        crop=crop,
        parc=parc,
        save_posteriors=save_posteriors,
        precision=precision,
        started=started,
    )


class LoadedSynthSeg:
    """SynthSeg networks loaded once for several images; see :func:`load_model`."""

    def __init__(
        self,
        *,
        weights_path: str | os.PathLike[str] | None,
        robust: bool,
        fast: bool,
        v1: bool,
        parc: bool,
        precision: Precision,
    ) -> None:
        self._variant = _check_variant(
            robust=robust, fast=fast, v1=v1, parc=parc, precision=precision
        )
        from medmlx_core.runtime import import_mlx

        self._mx = import_mlx()
        self._models_dir = model_folder("synthseg", weights_path)
        _require_weight_files(self._models_dir, self._variant, parc=parc)
        self._parc = parc
        self._precision: Precision = precision
        self._revision = weights_revision(self._models_dir)
        self._network: SynthSegModel | None = _load_model(
            self._models_dir,
            select_labels(self._variant, parc=parc),
            self._variant,
            parc=parc,
            precision=precision,
        )

    def run(
        self,
        *,
        image_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        ct: bool = False,
        crop: int | Sequence[int] | None = None,
        save_posteriors: bool = False,
        overwrite: bool = False,
    ) -> RunResult:
        """Segment one image with the loaded networks; arguments and outputs as in :func:`run`."""

        network = self._network
        if network is None:
            raise RuntimeError("This SynthSeg model is closed")
        started = time.perf_counter()
        image, paths, source, checked_crop = _case_inputs(
            image_path,
            output_dir,
            ct=ct,
            crop=crop,
            save_posteriors=save_posteriors,
            overwrite=overwrite,
        )
        try:
            return _segment(
                image,
                source,
                paths,
                self._revision,
                lambda _labels: network,
                ct=ct,
                variant=self._variant,
                crop=checked_crop,
                parc=self._parc,
                save_posteriors=save_posteriors,
                precision=self._precision,
                started=started,
            )
        finally:
            # Weight copies made during the case and freed buffers left in MLX's cache
            # would otherwise add to the next case's peak and footprint.
            network.release_weight_caches()
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the networks; later calls to :meth:`run` fail."""

        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> LoadedSynthSeg:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def load_model(
    *,
    weights_path: str | os.PathLike[str] | None = None,
    robust: bool = False,
    fast: bool = False,
    v1: bool = False,
    parc: bool = True,
    precision: Precision = "source-fp32",
) -> LoadedSynthSeg:
    """Load the SynthSeg networks once for several images.

    The variant flags, ``parc`` and ``precision`` select the networks, as in
    :func:`run`; ``LoadedSynthSeg.run`` takes the per-image arguments and writes the
    same files :func:`run` writes for the same image and settings.

    Raises:
        InvalidInputError: For invalid variant, parcellation or precision options.
        AssetNotReadyError: If the weights directory or a required checkpoint is
            missing, or a checkpoint does not match the expected network.
    """

    return LoadedSynthSeg(
        weights_path=weights_path,
        robust=robust,
        fast=fast,
        v1=v1,
        parc=parc,
        precision=precision,
    )


def _check_variant(
    *, robust: bool, fast: bool, v1: bool, parc: bool, precision: Precision
) -> SynthSegVariant:
    """Return the variant the flags select once they and ``precision`` are valid."""

    variant = parse_variant(robust=robust, fast=fast, v1=v1)
    if precision not in {"source-fp32", "compensated-fp32", "fast-fp16"}:
        raise InvalidInputError(f"Unknown SynthSeg precision {precision!r}")
    if precision == "compensated-fp32" and variant is not SynthSegVariant.STANDARD:
        raise InvalidInputError("Compensated SynthSeg supports the standard 2.0 graph")
    if not isinstance(cast(object, parc), bool):
        raise InvalidInputError("SynthSeg parc must be true or false")
    return variant


def _case_inputs(
    image_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    ct: bool,
    crop: int | Sequence[int] | None,
    save_posteriors: bool,
    overwrite: bool,
) -> tuple[Path, dict[str, Path], Volume[StoredScalar], int | list[int] | None]:
    """Check one image's arguments; return its path, output targets, volume and crop."""

    if not isinstance(cast(object, ct), bool):
        raise InvalidInputError("SynthSeg ct must be true or false")
    if not isinstance(cast(object, save_posteriors), bool):
        raise InvalidInputError("SynthSeg save_posteriors must be true or false")
    checked_crop = _validate_crop(crop)
    # Absolute but unresolved, so a link keeps its .nii/.nii.gz name.
    image = input_file("image_path", image_path).absolute()
    if not image.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError("SynthSeg input must be a .nii or .nii.gz file")
    paths = output_targets(output_dir, OUTPUT_FILES, overwrite=overwrite, inputs=[image])
    return image, paths, _validate_image(image), checked_crop


def _segment(
    image: Path,
    source: Volume[StoredScalar],
    paths: dict[str, Path],
    revision: str | None,
    load: Callable[[LabelSelection], SynthSegModel],
    *,
    ct: bool,
    variant: SynthSegVariant,
    crop: int | list[int] | None,
    parc: bool,
    save_posteriors: bool,
    precision: Precision,
    started: float,
) -> RunResult:
    """Segment one checked image, publish its files and describe the result."""

    output = paths["mask"].parent
    output.mkdir(parents=True, exist_ok=True)

    # Stage privately because the CSV and image writers follow links when opening paths.
    # Fresh files matter: the CSV writer appends.
    written = [
        role for role in OUTPUT_FILES if role not in _OPTIONAL_OUTPUT_ROLES or save_posteriors
    ]
    with TemporaryDirectory(prefix=".synthseg-", dir=output) as staging_dir:
        partial = {role: Path(staging_dir) / name for role, name in OUTPUT_FILES.items()}
        runtime, details = _execute(
            image,
            source,
            load,
            partial,
            ct=ct,
            variant=variant,
            crop=crop,
            parc=parc,
            save_posteriors=save_posteriors,
            precision=precision,
        )
        # The checked files move into publish's staging; a stale posteriors file goes.
        publish(
            {paths[role]: _move_from(partial[role]) for role in written},
            remove=tuple(paths[role] for role in OUTPUT_FILES if role not in written),
        )
    cast(dict[str, object], details).update(
        ct=ct, runtime=runtime, duration_seconds=round(time.perf_counter() - started, 3),
        weights_revision=revision,
    )
    cast(dict[str, object], details).update(
        variant=variant.value,
        robust=variant.robust,
        fast=variant.fast,
        v1=variant.v1,
        parc=parc,
    )
    return {
        "outputs": cast(RunOutputs, {role: paths[role].as_posix() for role in written}),
        "artifacts": _describe_outputs(
            variant, parc=parc, resampled=details["grid"] != "input", written=written
        ),
        "details": cast(RunDetails, details),
    }


def _describe_outputs(
    variant: SynthSegVariant, *, parc: bool, resampled: bool, written: Sequence[str]
) -> dict[str, Artifact]:
    """Describe each written role: kind, space, mask labels and the grid it shares.

    The mask lists the variant's segmentation labels, plus the cortical parcels when
    ``parc`` is true, with the names of ``select_labels``. The mask, resampled image
    and posteriors share one grid, which is the input's only when nothing was resampled.
    """

    selection = select_labels(variant, parc=parc)
    count = len(selection.volume_labels) - (0 if variant.v1 else 1)
    labels: list[OutputLabel] = [
        {"value": int(value), "name": str(name)}
        for value, name in zip(
            selection.volume_labels[:count], selection.volume_names[:count], strict=True
        )
    ]
    grid_of = None if resampled else "image_path"
    described = {
        "mask": artifact(
            kind="label_map", coordinate_space="image_physical", labels=labels, grid_of=grid_of
        ),
        "resampled_input": artifact(
            kind="registered_image", coordinate_space="image_physical", grid_of=grid_of
        ),
        "volumes": artifact(kind="measurement", coordinate_space="not_applicable", units="mm3"),
        "qc_scores": artifact(kind="measurement", coordinate_space="not_applicable"),
        "posteriors": artifact(
            kind="feature_tensor", coordinate_space="image_physical", grid_of=grid_of
        ),
    }
    return {role: described[role] for role in written}


def _validate_crop(crop: int | Sequence[int] | None) -> int | list[int] | None:
    """Admission check for upstream's ``--crop``: one positive int, or one or three of them.

    The source preprocessor does not check these: sizes below 1 either fail inside
    normalization or are rounded up to a 32-voxel crop, and other lengths raise a bare
    ``ValueError``.
    """

    if crop is None:
        return None
    message = "SynthSeg crop must be a positive int, one or three positive ints, or null"
    value = cast(object, crop)
    if isinstance(value, bool):
        raise InvalidInputError(message)
    if isinstance(value, int):
        if value < 1:
            raise InvalidInputError(message)
        return value
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise InvalidInputError(message)
    items = list(cast("Sequence[object]", value))
    if len(items) not in (1, 3) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in items
    ):
        raise InvalidInputError(message)
    return cast(list[int], items)


def _require_weight_files(
    models_dir: Path, variant: SynthSegVariant, *, parc: bool = True
) -> None:
    """Raise ``AssetNotReadyError`` unless the directory holds the variant's checkpoints."""

    from synthseg_mlx.pinned_weights import checkpoint_paths

    if not models_dir.is_dir():
        raise AssetNotReadyError(
            f"SynthSeg weights directory not found: {models_dir}; expected a directory holding "
            + ", ".join(
                name for name in variant.checkpoints
                if parc or name != "synthseg_parc_2.0.safetensors"
            ),
            reason=f"missing {models_dir}",
            hint=_WEIGHTS_HINT,
        )
    try:
        checkpoint_paths(models_dir, variant, parc=parc)
    except ValueError as exc:
        raise AssetNotReadyError(
            f"SynthSeg weights directory {models_dir}: {exc}",
            reason=str(exc),
            hint=_WEIGHTS_HINT,
        ) from exc


def _validate_image(image: Path) -> Volume[StoredScalar]:
    """Read once and check intensities and millimeter geometry."""

    volume = read_volume(image, dtype=None)
    data = volume.data
    if min(data.shape) < 3:
        raise InvalidInputError("SynthSeg requires one 3D brain volume")
    if float(data.max()) <= float(data.min()):
        raise InvalidInputError("SynthSeg input must contain finite, nonconstant intensities")
    # Upstream reads pixdim for resampling but uses the selected affine for output
    # geometry. A disagreement would assign the wrong physical scale to the result.
    affine_spacing = np.linalg.norm(volume.affine[:3, :3], axis=0)
    if not np.allclose(volume.zooms, affine_spacing, rtol=1e-5, atol=1e-6):
        raise InvalidInputError("SynthSeg NIfTI voxel spacing must match its selected affine")
    # Source volume reporting multiplies axis lengths, which is only voxel volume
    # for orthogonal grids. Rotated axes are supported; sheared axes are not.
    directions = volume.affine[:3, :3] / affine_spacing
    if not np.allclose(directions.T @ directions, np.eye(3), rtol=0.0, atol=1e-5):
        raise InvalidInputError("SynthSeg does not support sheared NIfTI geometry")
    return volume


def _execute(
    image: Path,
    source: Volume[StoredScalar],
    load: Callable[[LabelSelection], SynthSegModel],
    paths: dict[str, Path],
    *,
    ct: bool,
    variant: SynthSegVariant,
    crop: Size | None = None,
    parc: bool = True,
    save_posteriors: bool = False,
    precision: Precision = "source-fp32",
) -> tuple[RuntimeFacts, OutputDetails]:
    """Run the selected segmentation, parcellation and QC graphs natively in MLX."""

    from medmlx_core.runtime import (
        import_mlx,
        mlx_default_device_name,
    )

    mlxc = import_mlx()
    from synthseg_mlx.mlx_engine import prepare_network_input
    from synthseg_mlx.mlx_model import PREDICT_CACHE_LIMIT, PROBABILITY_SLAB
    from synthseg_mlx.mlx_postprocess import (
        apply_parcellation_slab,
        finalize_postprocess,
        postprocess_segmentation,
    )

    labels = select_labels(variant, parc=parc)
    mlxc.reset_peak_memory()
    prepared_started = time.perf_counter()
    prepared = prepare_image(source, paths["resampled_input"], ct=ct, crop=crop)
    preprocessing_seconds = time.perf_counter() - prepared_started
    loaded_started = time.perf_counter()
    model = load(labels)
    model_load_seconds = time.perf_counter() - loaded_started
    _write_tables(paths, labels, variant)
    posteriors_path = paths["posteriors"] if save_posteriors else None
    previous_cache_limit = mlxc.set_cache_limit(PREDICT_CACHE_LIMIT)
    try:
        network_started = time.perf_counter()
        image_arr = prepare_network_input(prepared.network_input)
        segmentation, cortex_prediction = model.segmentation_predictions(
            image_arr, bounded=True
        )
        mlxc.eval(segmentation)
        if parc and model.parcellation is not None and cortex_prediction is not segmentation:
            mlxc.eval(cortex_prediction)
        qc_indices = model.qc_indices(segmentation)
        if parc and model.parcellation is not None:
            parc_input = model.parcellation_input(image_arr, cortex_prediction)
            mlxc.eval(qc_indices, parc_input)
        else:
            parc_input = None
            mlxc.eval(qc_indices)
        del cortex_prediction
        network_seconds = time.perf_counter() - network_started

        postprocess_started = time.perf_counter()
        # Stream segmentation postprocessing first so segmentation (1.66 GB) is freed
        # before QC and parcellation execute.
        state = postprocess_segmentation(
            segmentation,
            shape=prepared.shape,
            pad_idx=prepared.pad_indices,
            labels_segmentation=labels.segmentation,
            topology_classes=labels.topology_classes,
            fast=variant.fast,
            return_posteriors=posteriors_path is not None,
        )
        del segmentation
        postprocessing_seconds = time.perf_counter() - postprocess_started

        qc_started = time.perf_counter()
        quality = model.qc.score_indices(qc_indices, bounded=True)
        mlxc.eval(quality)
        del qc_indices
        network_seconds += time.perf_counter() - qc_started

        if parc_input is not None and model.parcellation is not None:
            parc_started = time.perf_counter()
            parc_features = model.parcellation.features(parc_input, bounded=True)
            mlxc.eval(parc_features)
            del parc_input
            parc_labels = mlxc.array(labels.parcellation.astype(np.int32))
            network_seconds += time.perf_counter() - parc_started
            slab_step = max(PROBABILITY_SLAB, min(state.rows, 16))
            for z0 in range(0, state.size[0], slab_step):
                z1 = min(z0 + slab_step, state.size[0])
                slab_started = time.perf_counter()
                slab_prob = model.parcellation.probability_slab(
                    parc_features, state.low[0] + z0, state.low[0] + z1
                )
                apply_parcellation_slab(state, z0, z1, slab_prob, parc_labels)
                postprocessing_seconds += time.perf_counter() - slab_started
            del parc_features, parc_labels

        del image_arr
        final_started = time.perf_counter()
        mask, posteriors, volumes = finalize_postprocess(
            state,
            shape=prepared.shape,
            crop_idx=prepared.crop_indices,
            labels_segmentation=labels.segmentation,
            aff=prepared.affine,
            im_res=prepared.resolution,
            v1=variant.v1,
        )
        mlxc.clear_cache()
        details = _write_prediction(
            image, source, paths, prepared, labels, mask, posteriors, volumes, quality,
            variant, posteriors_path,
        )
        postprocessing_seconds += time.perf_counter() - final_started
    finally:
        mlxc.set_cache_limit(previous_cache_limit)
    peak_memory_bytes = mlxc.get_peak_memory()
    runtime: RuntimeFacts = {
        "backend": "mlx",
        "mlx": version("mlx"),
        "numpy": np.__version__,
        "dtype": "float32",
        "precision": precision,
        "volume_accumulator": "float64",
        "source_revision": (
            SYNTHSEG_REVISION if variant is SynthSegVariant.STANDARD else UPSTREAM_REVISION
        ),
        "mlx_default_device": mlx_default_device_name(mlxc),
        "preprocessing_seconds": round(preprocessing_seconds, 6),
        "model_load_seconds": round(model_load_seconds, 6),
        "network_seconds": round(network_seconds, 6),
        "postprocessing_seconds": round(postprocessing_seconds, 6),
        "peak_memory_bytes": peak_memory_bytes,
    }
    return runtime, details


def prepare_image(
    source: Volume[StoredScalar],
    resampled_path: Path,
    *,
    ct: bool,
    crop: Size | None = None,
) -> _PreparedImage:
    """Preprocess ``source``; a resampled copy, if made, goes to ``resampled_path``."""

    from synthseg_mlx._lab2im import utils
    from synthseg_mlx.processing import preprocess

    loaded = np.asarray(source.data)
    # read_volume gives the affine and voxel sizes in millimeters, converting meter and
    # micron headers; the written files carry them with a millimeter spatial unit.
    affine = source.affine
    resolution = np.array(source.zooms)
    header = cast(ImageHeader, source.header)
    if int(source.header["xyzt_units"]) & 0x07 in (1, 3):
        header = header.copy()
        header.set_zooms(source.zooms)
        header.set_xyzt_units("mm", header.get_xyzt_units()[1])

    resampled = False

    def save_resampled(resampled_data: RealArray, resampled_affine: DoubleArray) -> None:
        """Write the prepared image and affine when resampling occurred."""
        nonlocal resampled
        resampled = True
        utils.save_volume(
            resampled_data, resampled_affine, header, str(resampled_path), dtype="float32"
        )

    # Upstream's CLI sets min_pad to the crop size when --crop is given, and to
    # 128 otherwise (SynthSeg_predict.py / predict_synthseg.py).
    network_input, affine, resolution, shape, pad_idx, crop_idx = preprocess(
        loaded,
        affine,
        resolution,
        ct=ct,
        crop=crop,
        min_pad=crop if crop is not None else _MIN_PAD,
        on_resample=save_resampled,
    )
    return _PreparedImage(
        network_input, affine, resolution, shape, pad_idx, crop_idx, header, resampled
    )


def _load_model(
    models_dir: Path,
    labels: LabelSelection,
    variant: SynthSegVariant,
    *,
    parc: bool = True,
    precision: Precision = "source-fp32",
) -> SynthSegModel:
    """Build the model from the variant's checkpoints; bad weights raise ``AssetNotReadyError``."""

    from synthseg_mlx.mlx_model import SynthSegModel
    from synthseg_mlx.pinned_weights import checkpoint_paths

    options = dict(robust=variant.robust, fast=variant.fast, v1=variant.v1)
    try:
        models = checkpoint_paths(models_dir, variant, parc=parc)
    except ValueError as exc:
        raise AssetNotReadyError(str(exc), reason=str(exc), hint=_WEIGHTS_HINT) from exc
    try:
        return SynthSegModel.from_safetensors(
            models[variant.segmentation_checkpoint],
            labels.segmentation,
            models.get("synthseg_parc_2.0.safetensors"),
            labels.parcellation,
            models["synthseg_qc_2.0.safetensors"],
            labels.qc,
            labels.flip_indices,
            sigma=_SIGMA,
            qc_shape=_QC_SHAPE,
            labels_denoiser=denoiser_labels() if variant.robust else None,
            precision=precision,
            parc=parc,
            **options,
        )
    except (ModelExecutionError, OSError) as exc:
        raise AssetNotReadyError(
            f"SynthSeg weights in {models_dir} do not match the "
            f"{'1.0' if variant.v1 else '2.0'} networks: {exc}",
            reason=str(exc),
            hint=_WEIGHTS_HINT,
        ) from exc


def _write_tables(
    paths: dict[str, Path],
    labels: LabelSelection,
    variant: SynthSegVariant,
    *,
    volumes_row: list[str] | None = None,
    qc_row: list[str] | None = None,
) -> None:
    """Write ``volumes.csv`` and ``qc.csv`` with SynthSeg's header and one subject row."""

    from synthseg_mlx.labels import write_csv

    # Initialize the source's subject/header contract, then append one result row.
    write_csv(
        str(paths["volumes"]),
        volumes_row,
        True,
        labels.volume_labels,
        labels.volume_names,
        last_first=not variant.v1,
    )
    write_csv(str(paths["qc_scores"]), qc_row, True, labels.qc, labels.qc_names)


def _write_prediction(
    image: Path,
    source: Volume[StoredScalar],
    paths: dict[str, Path],
    prepared: _PreparedImage,
    labels: LabelSelection,
    mask: LabelArray,
    posteriors: RealArray | None,
    volumes: RealArray,
    quality: NativeArray,
    variant: SynthSegVariant,
    posteriors_path: Path | None = None,
) -> OutputDetails:
    """Validate the postprocessed outputs in memory, then write them and the tables."""

    from synthseg_mlx._lab2im import utils
    from synthseg_mlx.labels import csv_header
    from synthseg_mlx.mlx_engine import qc_scores

    options = dict(robust=variant.robust, fast=variant.fast, v1=variant.v1)
    if not np.any(mask):
        raise ModelExecutionError("SynthSeg wrote an empty label map")
    names = label_names(v1=variant.v1)
    values, counts = np.unique(mask, return_counts=True)
    if not set(int(value) for value in values).issubset(names):
        raise ModelExecutionError("SynthSeg wrote labels outside its declared parcellation")

    if not prepared.resampled:
        if not same_grid(
            source.data.shape, source.affine, mask.shape, prepared.affine, atol_mm=1e-4
        ):
            raise ModelExecutionError("SynthSeg did not write the matching resampled image")
        if int(source.header["xyzt_units"]) & 0x07 in (1, 3):
            write_volume(
                paths["resampled_input"], source.data, source.affine, dtype=source.data.dtype.type
            )
        else:
            copy_nifti(image, paths["resampled_input"])

    if posteriors_path is not None:
        if (
            posteriors is None
            or posteriors.shape[:3] != mask.shape
            or posteriors.ndim != 4
            or posteriors.dtype != np.dtype("float32")
        ):
            raise ModelExecutionError("SynthSeg wrote invalid posteriors")
        utils.save_volume(
            posteriors,
            prepared.affine,
            prepared.header,
            str(posteriors_path),
            dtype="float32",
        )

    utils.save_volume(mask, prepared.affine, prepared.header, str(paths["mask"]), dtype="int32")

    quality_scores = qc_scores(cast(FloatArray, np.array(quality)), **options)
    if not np.isfinite(volumes).all():
        raise ModelExecutionError("SynthSeg wrote invalid volumes")
    if not np.isfinite(quality_scores).all():
        raise ModelExecutionError("SynthSeg wrote invalid qc_scores")

    lower_name = image.name.lower()
    suffix_len = 7 if lower_name.endswith(".nii.gz") else 4 if lower_name.endswith(".nii") else 0
    subject = image.name[: len(image.name) - suffix_len] if suffix_len else image.name
    volume_texts = [str(value) for value in volumes]
    qc_texts = [f"{value:.4f}" for value in quality_scores]
    _write_tables(
        paths,
        labels,
        variant,
        volumes_row=[subject, *volume_texts],
        qc_row=[subject, *qc_texts],
    )
    volume_columns = csv_header(
        labels.volume_labels, labels.volume_names, last_first=not variant.v1
    )
    qc_columns = csv_header(labels.qc, labels.qc_names)
    return {
        "labels": [{"value": value, "name": name} for value, name in sorted(names.items())],
        "voxel_counts": {
            names[int(value)]: int(count) for value, count in zip(values, counts, strict=True)
        },
        "shape": [int(size) for size in mask.shape],
        "dtype": "int32",
        "affine": cast(list[list[float]], np.asarray(prepared.affine, dtype=float).tolist()),
        "grid": "synthseg_1mm" if prepared.resampled else "input",
        "volumes_mm3": {
            name: float(text) for name, text in zip(volume_columns, volume_texts, strict=True)
        },
        "qc_scores": {
            name: float(text) for name, text in zip(qc_columns, qc_texts, strict=True)
        },
    }


def select_labels(
    variant: SynthSegVariant = SynthSegVariant.STANDARD, *, parc: bool = True
) -> LabelSelection:
    """Select the bundled label arrays for ``variant``, in network channel order.

    Non-fast variants (standard, v1) use ``get_flip_indices`` for sorted labels plus
    left/right flip indices; fast variants (fast, robust, v1_fast) only sort. ``parc``
    adds the parcellation labels to the volume columns; the total intracranial column
    (label ``max + 1``) is added unless v1.
    """

    from synthseg_mlx.label_data import load_label_data
    from synthseg_mlx.labels import get_flip_indices

    data = load_label_data(v1=variant.v1)
    segmentation = data["segmentation"].astype(np.int32, copy=False)
    if variant.fast:
        segmentation, unique_indices = np.unique(segmentation, return_index=True)
        flip_indices = np.array([], dtype=np.int32)
    else:
        segmentation, flip_indices, unique_indices = get_flip_indices(
            segmentation,
            variant.neutral_labels,
        )
    segmentation_names = data["segmentation_names"][unique_indices]
    topology_classes = data["topology_classes"][unique_indices]
    parcellation, parcellation_indices = np.unique(
        data["parcellation"].astype(np.int32, copy=False),
        return_index=True,
    )
    parcellation_names = data["parcellation_names"][parcellation_indices][1:]
    if parc:
        volume_labels = np.concatenate((segmentation, parcellation[1:]))
        volume_names = np.concatenate((segmentation_names, parcellation_names))
    else:
        volume_labels = np.asarray(segmentation)
        volume_names = np.asarray(segmentation_names)
    if not variant.v1:
        volume_labels = np.concatenate((volume_labels, np.array([np.max(volume_labels + 1)])))
        volume_names = np.concatenate((volume_names, np.array(["total intracranial"])))
    qc = data["qc"].astype(np.int32, copy=False)[unique_indices]
    qc_names = data["qc_names"][unique_indices]
    return LabelSelection(
        segmentation=np.asarray(segmentation),
        segmentation_names=np.asarray(segmentation_names),
        topology_classes=np.asarray(topology_classes),
        parcellation=np.asarray(parcellation),
        volume_labels=np.asarray(volume_labels),
        volume_names=np.asarray(volume_names),
        qc=np.asarray(qc),
        qc_names=np.asarray(qc_names),
        flip_indices=np.asarray(flip_indices),
    )


def denoiser_labels() -> LabelArray:
    """Tissue-group labels (0-4) of the robust denoiser, sorted and unique."""
    from synthseg_mlx.label_data import load_label_data

    return np.unique(load_label_data(robust=True)["denoiser"])


def copy_nifti(source: Path, destination: Path) -> None:
    """Copy a NIfTI file to a ``.nii.gz`` destination, gzipping a plain ``.nii`` source.

    When compressing a plain ``.nii``, the gzip header carries no file name or
    timestamp. A ``.nii.gz`` source is copied unchanged, including its header.
    """

    if source.name.lower().endswith(".nii.gz"):
        shutil.copy2(source, destination)
        return
    with (
        source.open("rb") as source_file,
        destination.open("wb") as raw_output,
        gzip.GzipFile(fileobj=raw_output, mode="wb", filename="", mtime=0) as output,
    ):
        shutil.copyfileobj(source_file, output)


__all__ = [
    "MODEL",
    "OUTPUT_FILES",
    "SYNTHSEG_REVISION",
    "LoadedSynthSeg",
    "label_names",
    "load_model",
    "run",
]
