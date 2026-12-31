<div align="center">

# SynthSeg

Segment brain MRI or CT scans and measure regional volumes.

[![PyPI](https://img.shields.io/pypi/v/synthseg-mlx)](https://pypi.org/project/synthseg-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/synthseg-mlx)](https://pypi.org/project/synthseg-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/synthseg-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/synthseg-mlx/blob/v0.6.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/synthseg-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/synthseg-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/synthseg-mlx/main/docs/example.png" alt="SynthSeg cortical parcellation in axial and coronal brain MRI" width="100%"></a>

<sub>SynthSeg output on a synthetic T1-weighted brain image generated with NVIDIA NV-Generate-MR-Brain (seed 0). The generator's model weights retain their publisher terms.</sub>

[Model guide](https://medmlx.org/models/synthseg-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/synthseg-mlx) · [Original model](https://github.com/BBillot/SynthSeg)

</div>

| Input | Output |
| :--- | :--- |
| 3D brain MRI or CT · NIfTI | Brain labels, volumes and QC |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `synthseg` | 424 MB | 7.8 GB | Apple M5 Max, 192×256×256 T1 MRI with cortical parcellation |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "synthseg-mlx>=0.6.1"
```

## Run

```python
from synthseg_mlx import run

result = run(image_path="brain.nii.gz", output_dir="out")
print(result["outputs"]["mask"])
```

Weights download from `MedMLX/synthseg-mlx` on first use; `medmlx setup synthseg`
downloads them ahead of time. For local weights, pass a folder containing `synthseg_2.0.safetensors`,
`synthseg_parc_2.0.safetensors` and `synthseg_qc_2.0.safetensors` as `weights_path`.
With `parc=False`, the parcellation checkpoint is not needed.

Inputs are resampled to 1 mm if any voxel size differs from 1 mm by more than
0.05 mm; otherwise the input grid is kept. The mask shares its grid with
`resampled_input.nii.gz`.

To segment several images with one set of loaded networks, use `load_model`. It
takes `weights_path`, the variant flags (`robust`, `fast`, `v1`), `parc` and
`precision`; each `model.run` call takes the other arguments of `run`:

```python
from synthseg_mlx import load_model

with load_model() as model:
    for subject in ["sub-01", "sub-02"]:
        model.run(image_path=f"{subject}_T1w.nii.gz", output_dir=f"out/{subject}")
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One 3D brain MRI in NIfTI (`.nii` or `.nii.gz`) of any contrast and resolution, or a CT in Hounsfield units with `ct=True` |
| `output_dir` | Directory for the outputs; created if missing |
| `weights_path` | Optional folder of native safetensors files (see below) |
| `ct` | `False` by default; `True` clips intensities to 0–80 before normalization |
| `robust` | `False` by default; `True` runs the SynthSeg-robust cascade. Implies `fast`; cannot be combined with `v1` |
| `fast` | `False` by default; `True` skips left/right averaging and per-class topology cleanup |
| `v1` | `False` by default; `True` uses SynthSeg 1.0 and omits total intracranial volume. Combines with `fast` |
| `crop` | `None` by default; one or three sizes in voxels (RAS order, rounded up to multiples of 32) bounding the processed patch, as upstream `--crop`. It also replaces the 128-voxel minimum padding |
| `parc` | `True` by default; `False` keeps plain cortex labels 3 and 42 in the mask and volumes |
| `save_posteriors` | `False` by default; `True` also writes `posteriors.nii.gz`, as upstream `--post` |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |
| `precision` | `"source-fp32"` (default) keeps each variant's arithmetic; `"fast-fp16"` runs 3×3×3 convolutions in float16 and keeps softmax, QC and posteriors in float32; `"compensated-fp32"` uses compensated Metal operators for the standard model and smooths each prediction before averaging |

Upstream turns parcellation off by default; this runner turns it on. `parc=False`
skips loading and running the parcellation network. QC scores the same segmentation
output with or without `parc`, unlike upstream's QC without `--parc`.

| Output | File | Content |
| --- | --- | --- |
| `mask` | `mask.nii.gz` | int32 FreeSurfer labels; cortex replaced by Desikan-Killiany parcels 1001–1035 and 2001–2035 unless `parc=False` |
| `resampled_input` | `resampled_input.nii.gz` | The input on the mask's grid, or a copy when no resampling was needed |
| `volumes` | `volumes.csv` | Soft volumes in mm³; total intracranial volume comes first, except for v1 |
| `qc_scores` | `qc.csv` | Eight regional QC scores from 0 to 1 |
| `posteriors` | `posteriors.nii.gz` | With `save_posteriors=True`, a 4D float32 array on the mask grid. The last axis follows sorted segmentation label IDs, starting with background (0), even when `parc=True`. |

`run` returns `{"outputs": {...}, "artifacts": {...}, "details": {...}}`. `artifacts` describes each file by role (the mask as a label map with its label names), and `details` holds run metadata.

| Error | Raised when |
| :--- | :--- |
| `InvalidInputError` | Images, options or existing outputs are invalid |
| `AssetNotReadyError` | Checkpoints are missing or incompatible |
| `ModelExecutionError` | The written files fail the output checks |

### Limits

Images must be:

- finite, non-constant and 3D, with at least three voxels per axis;
- in millimeter, meter, micron or unspecified spatial units (meters and microns are
  converted to millimeters; unspecified is taken as millimeters), with header voxel
  sizes that match the affine;
- on orthogonal axes (rotation is fine).

A last axis of three voxels is rejected. Four to ten voxels trigger a warning.

### Local weights

Download the converted [SynthSeg weights](https://huggingface.co/MedMLX/synthseg-mlx)
and run:

```python
from huggingface_hub import snapshot_download
from synthseg_mlx import run

weights = snapshot_download(
    "MedMLX/synthseg-mlx",
    revision="107699f8aa8d069640bff56ff92de022636e2cb6",
    allow_patterns=["synthseg_2.0.safetensors", "synthseg_parc_2.0.safetensors",
                    "synthseg_qc_2.0.safetensors"],
)
result = run(image_path="brain.nii.gz", weights_path=weights, output_dir="out")
print(result["outputs"]["mask"])
```

| Variant | Segmentation file |
| :--- | :--- |
| `robust` | `synthseg_robust_2.0.safetensors` |
| `v1`, with or without `fast` | `synthseg_1.0.safetensors` |
| Any other run | `synthseg_2.0.safetensors` |

Every variant also needs `synthseg_qc_2.0.safetensors`; `synthseg_parc_2.0.safetensors`
is needed only with `parc=True`.

### Python API

The array functions read and write no files. Load the image yourself and pass the
loader's squeezed array (`loaded_image`), `affine` and voxel sizes
(`image_resolution`) without recasting; `models_dir` is the weights folder as a `Path`.

```python
import numpy as np
from synthseg_mlx import (
    SynthSegModel, SynthSegVariant, get_flip_indices, load_label_data, postprocess_arrays,
    predict_numpy, preprocess, qc_scores,
)

variant = SynthSegVariant.STANDARD  # or FAST, ROBUST, V1, V1_FAST
options = dict(robust=variant.robust, fast=variant.fast, v1=variant.v1)
assets = load_label_data(v1=variant.v1, robust=variant.robust)
if variant.fast:
    labels_segmentation, unique_idx = np.unique(assets["segmentation"], return_index=True)
    flip_indices = None
else:
    labels_segmentation, flip_indices, unique_idx = get_flip_indices(
        assets["segmentation"], variant.neutral_labels,
    )
labels_parcellation = np.unique(assets["parcellation"])

model = SynthSegModel.from_safetensors(
    models_dir / variant.segmentation_checkpoint, labels_segmentation,
    models_dir / "synthseg_parc_2.0.safetensors", labels_parcellation,
    models_dir / "synthseg_qc_2.0.safetensors", assets["qc"][unique_idx], flip_indices,
    labels_denoiser=np.unique(assets["denoiser"]) if variant.robust else None,
    **options,
)
image, affine, image_resolution, shape, pad_idx, crop_idx = preprocess(
    loaded_image, affine, image_resolution, ct=False, crop=None, min_pad=128,
)
segmentation, parcellation, raw_qc = predict_numpy(model, image)
label_map, posteriors, volumes = postprocess_arrays(
    segmentation, parcellation, shape=shape, pad_idx=pad_idx, crop_idx=crop_idx,
    labels_segmentation=labels_segmentation, labels_parcellation=labels_parcellation,
    affine=affine, image_resolution=image_resolution,
    topology_classes=assets["topology_classes"][unique_idx], **options,
)
quality = qc_scores(raw_qc, **options)
```

- Pass the same variant flags to loading, the model, postprocessing and `qc_scores`.
- `preprocess` keeps upstream resampling, RAS alignment, cropping, CT clipping,
  normalization and padding. An optional `on_resample(image, affine)` hook sees the
  resampled image.
- `predict_numpy` takes a padded, normalized NDHWC volume whose spatial sizes are
  divisible by 16.
- `postprocess` keeps the upstream parameter names and, like upstream, modifies its
  parcellation input.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `synthseg` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor synthseg
medmlx describe synthseg
```

For a resampled MRI, inspect `outputs/cli-brain/mask.nii.gz` on the resampled grid. For CT, also set `ct=true`.

```sh
medmlx run synthseg image_path=brain.nii.gz output_dir=outputs/cli-brain
```

## License

[Apache-2.0](https://github.com/MedMLX/synthseg-mlx/blob/v0.6.1/LICENSE). See [third-party notices](https://github.com/MedMLX/synthseg-mlx/blob/v0.6.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
