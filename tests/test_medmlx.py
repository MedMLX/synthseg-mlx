"""Runner argument rejection before any weight download, without Metal."""

import os
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import nibabel as nib_runtime
import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError

from synthseg_mlx import medmlx
from synthseg_mlx._typing import NiftiApi
from synthseg_mlx.variants import Precision

nib = cast(NiftiApi, nib_runtime)


class RunArguments(TypedDict):
    image_path: Path
    output_dir: Path
    ct: NotRequired[bool]
    precision: NotRequired[Precision]


@pytest.mark.parametrize(
    "problem", ["bad-suffix", "out-of-range", "non-bool", "existing-output"]
)
def test_run_rejects_arguments_before_downloading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Each category of bad argument fails before the weights are requested."""
    import medmlx_core.weights as managed_weights

    def download(_model_id: str) -> Path:
        """Fail if the runner asks for weights before checking its arguments."""
        pytest.fail("weights were requested before the arguments were checked")

    monkeypatch.setattr(managed_weights, "weights_dir", download)
    image = tmp_path / "image.nii.gz"
    default = Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    source_path = Path(os.environ.get("MEDMLX_TEST_CT", str(default)))
    if not source_path.is_file():
        pytest.skip(f"Missing CT test fixture: {source_path}")
    source = nib.load(str(source_path))
    data = np.asarray(source.dataobj, dtype=np.float32)[100:112, 210:223, 55:69]
    assert data.shape == (12, 13, 14)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(image))
    output = tmp_path / "out"
    arguments: dict[str, object] = {"image_path": image, "output_dir": output}
    if problem == "bad-suffix":
        arguments["image_path"] = tmp_path / "image.mgz"
        (tmp_path / "image.mgz").write_bytes(b"")
    elif problem == "out-of-range":
        arguments["precision"] = "fp16"
    elif problem == "non-bool":
        arguments["ct"] = "yes"
    else:
        output.mkdir()
        (output / "mask.nii.gz").write_bytes(b"previous")
    with pytest.raises(InvalidInputError):
        medmlx.run(**cast(RunArguments, arguments))


def test_peak_respects_resampling_tolerance_and_measured_crops() -> None:
    def peak(side: int, mm: float) -> int:
        result = medmlx.estimate_peak_bytes(
            arguments={}, device={},
            images=[{"parameter": "image_path", "shape": [side] * 3, "spacing_mm": [mm] * 3}],
        )
        assert result is not None
        return result

    assert peak(128, 0.96) < peak(129, 0.96) == peak(160, 1.0) < peak(161, 1.0)
    assert peak(129, 0.90) == peak(128, 1.0)
    for device, measured in [("Apple M5 Max", 4_672_000_000), ("Apple M1 Max", 6_275_000_000),
                             ("unknown", 6_275_000_000)]:
        estimate = medmlx.estimate_peak_bytes(
            arguments={"crop": [160, 192, 192]}, device={"device_name": device},
            images=[{"parameter": "image_path", "shape": [256] * 3, "spacing_mm": [1.0] * 3}],
        )
        assert estimate is not None and estimate >= measured


@pytest.mark.parametrize(
    "bad_crop",
    [False, True, (True, 16, 16), 0, -16, "64", [], [16, 16], [16, 16, 16, 16], [16, 0, 16]],
)
def test_validate_arguments_rejects_invalid_crop(bad_crop: object) -> None:
    """Invalid crop types, shapes, booleans, and non-positive values fail argument validation."""
    with pytest.raises(InvalidInputError, match="crop"):
        medmlx.validate_arguments(
            robust=False,
            fast=False,
            v1=False,
            parc=True,
            precision="source-fp32",
            crop=cast("int | list[int] | None", bad_crop),
        )
