# Technical notes

These notes cover what the memory-saving changes in the runner do, how much
they save and what they leave unchanged. The [README](../README.md) covers
usage. Every change below keeps the label map and the volume and QC tables
identical; sections give the exact comparisons.

## Summary

| Change | Effect | Output change |
| :--- | :--- | :--- |
| [GPU postprocessing](#gpu-postprocessing) | Process resident memory 16.0 → 7.6 GB (standard with parcellation), 9.1 → 7.6 GB (other variants) | Label maps identical; posteriors differ by at most 1.8e-7 |
| [Staged QC network](#qc-network-staging) | QC stage peak 9.03 → 6.27 GB; whole-run peak 9.031 → 6.622 GB (standard, parcellation, M1 Max) | None |
| [Level-by-level evaluation](#level-by-level-evaluation) | Peak 6.875 → 4.806 GB (standard, parcellation, cropped, M5 Max) | Bit-identical |
| [Depth slabs](#depth-slabs-at-full-resolution) | Uncropped peak 9.840 → 7.764 GB on the M5 Max and 19.486 → 7.645 GB on the M1 Max | Bit-identical |

## Measurement setup

| Section | Mac | MLX | Input |
| :--- | :--- | :--- | :--- |
| GPU postprocessing | — | — | Real 1 mm T1-weighted brain MRI (192 × 256 × 256) |
| QC network staging | M1 Max, 64 GB, macOS 27.2.1 | 0.32.4 | 160 × 192 × 192 crop of an acquired 1 mm T1 MRI |
| Level-by-level evaluation | M5 Max | 0.32.5 | Public T1 MRI (1 × 1.33 × 1.33 mm, resampled to 1 mm) |
| Depth slabs | M5 Max and M1 Max | 0.32.5 | Uncropped 192 × 256 × 256 T1 MRI at 1 mm |

- **Data:** the T1 MRI is `sub-01_ses-mri_T1w` from
  [OpenNeuro ds000117](https://openneuro.org/datasets/ds000117). The QC
  network crop is voxel slices `16:176, 32:224, 32:224` of
  `sub-01/ses-mri/anat/sub-01_ses-mri_T1w.nii.gz`.
- **Weights:** released weights at revision
  `b4fa99020571cd5921f2205834dd5028fa804046`, precision `source-fp32` unless a
  row says otherwise.
- **Peak MLX memory:** the MLX allocator peak in decimal GB, read after
  evaluating the stage outputs. It includes tensors carried into the stage.
- **Calls:** every row uses the public `run` path.

## GPU postprocessing

The runner postprocesses the network outputs on the GPU
(`synthseg_mlx.mlx_postprocess`) and keeps the posteriors on the device until
the outputs are written. Volumes accumulate in float64 for every variant.
`postprocess_arrays` keeps the NumPy/SciPy path used by the equivalence tests.

Checked against the previous host postprocessing for the standard, robust and
v1+fast variants:

- **Label maps:** identical (0 differing voxels).
- **Volume and QC tables:** identical text.
- **Posteriors:** differ by at most 1.8e-7.
- **Process resident memory:** 16.0 → 7.6 GB (standard with parcellation) and
  9.1 → 7.6 GB (other variants).

## QC network staging

Staging the QC network lowers the peak of the standard run with parcellation
from 9.03 to 6.62 GB on the M1 Max, and the largest slowdown in any pair was
3.43%. The baseline is `f9e4678` (0.4.0), which reached 9.03 GB at this shape,
22% below the published 11.6 GB. The original scan identifier was unavailable.

The peak occurred in the QC network, which scores a 224³ grid of segmentation
class indices. Each full-resolution, 24-channel float32 activation takes
1.08 GB. The bounded predictor now evaluates the main convolution of the first
QC block before the residual branch, then evaluates the pooled result before
the lower-resolution blocks.

### Peak by stage

Standard run with parcellation. Each interval reset the MLX peak counter in a
separate synchronized run. Postprocessing cleanup and volume reductions execute
in alternating slabs.

| Stage | 0.4.0 peak (GB) | Staged QC peak (GB) |
| :--- | ---: | ---: |
| Segmentation U-Net, maximum across both passes | 6.43 | 6.43 |
| Segmentation softmax and left/right averaging | 3.29 | 3.29 |
| Gaussian smoothing | 3.29 | 3.29 |
| QC crop and network | 9.03 | 6.27 |
| Parcellation U-Net | 6.62 | 6.62 |
| Parcellation softmax | 2.78 | 2.78 |
| Posterior cleanup and topology masks | 3.90 | 3.77 |
| Volume accumulation | 4.04 | 4.04 |

After staging, the parcellation U-Net set the peak;
[level-by-level evaluation](#level-by-level-evaluation) later lowered it.

### Peak and run time by variant

Each row uses three paired runs in fresh processes with
`save_posteriors=False`. Peak is the maximum MLX peak through output writing,
wall time is the median runner time, and the last column is the median of the
percentage changes in the individual pairs.

| Variant | Parcellation | Peak before → after (GB) | Wall time before → after (s) | Median paired change |
| :--- | :--- | ---: | ---: | ---: |
| Standard | Yes | 9.031 → 6.622 | 11.727 → 11.980 | +0.47% |
| Standard | No | 8.978 → 6.379 | 9.163 → 9.265 | +1.04% |
| Robust | Yes | 9.193 → 6.784 | 12.819 → 12.176 | −5.02% |
| Robust | No | 9.140 → 6.383 | 10.591 → 9.919 | −6.06% |
| v1+fast | Yes | 9.763 → 7.354 | 9.711 → 9.598 | −1.74% |
| v1+fast | No | 8.955 → 6.198 | 6.800 → 6.861 | +0.89% |

For all six variant and parcellation combinations, the run with posterior
export had zero differing mask voxels, byte-identical volume and QC CSVs, and
bit-identical float32 posteriors.

### Resampled input

A second profile took every other slice of the acquired MRI to exercise
resampling from 1 × 1 × 2 mm to 1 mm and ran with `crop=(160, 192, 192)`.
Resampling used no MLX memory. Crop restoration and reorientation ran on the
host, with 3.34 GB of MLX allocations still live from earlier stages in both
versions. The restored 192 × 256 × 256 mask and both tables matched exactly.

## Level-by-level evaluation

Evaluating each U-Net level separately lowers the peak by 1.9 to 5.5 GB across
the rows below, and run time changes by at most about 6.4%. The bounded
predictor evaluates each U-Net encoder and decoder level before building the
next, releases each skip tensor once it is concatenated, and turns the last
feature map into label probabilities 16 depth slices at a time. Before this
change only the full-resolution decoder entry was evaluated separately, and
each network's full logits were live beside its full probabilities. The
operations are unchanged.

Rows use `crop=(160, 192, 192)` unless noted and `save_posteriors=True`. Each
row is the larger MLX allocator peak of two runs in one process, and the wall
time of the second run.

| Variant | Precision | Peak before → after (GB) | Wall time before → after (s) |
| :--- | :--- | ---: | ---: |
| Standard, parcellation | `source-fp32` | 6.875 → 4.806 | 5.86 → 5.98 |
| Standard, no parcellation | `source-fp32` | 6.560 → 4.619 | 5.20 → 5.29 |
| Robust, parcellation | `source-fp32` | 7.104 → 5.035 | 5.91 → 6.15 |
| v1+fast, parcellation | `source-fp32` | 7.607 → 5.538 | 6.34 → 6.38 |
| Standard, parcellation | `compensated-fp32` | 14.539 → 9.089 | 23.15 → 24.62 |
| Standard, parcellation | `fast-fp16` | 7.574 → 4.646 | 5.36 → 5.29 |
| Standard, parcellation, uncropped 160 × 256 × 256 | `source-fp32` | 11.575 → 8.261 | 7.47 → 7.73 |

In every row the label map and float32 posteriors were bit-identical and the
volume and QC tables were byte-identical. For the standard run with
parcellation, the 72-channel concatenation entering the full-resolution decoder
now sets the peak.

## Depth slabs at full resolution

Depth slabs lower the uncropped peak on both Macs without changing the output.
The bounded predictor computes the two full-resolution U-Net levels (the first
encoder level and the last decoder level) 16 depth slices at a time, and writes
each network's label probabilities into one array 8 slices at a time.

- **Halo:** a slab is convolved together with the neighboring slices its two
  stacked convolutions read (two on each side for 3 × 3 × 3 kernels, four for
  the 5 × 5 × 5 denoiser), and only the slab's own slices are kept. Every voxel
  receives the same inputs as in the whole-volume convolution.
- **Concatenation:** the 72-channel concatenation entering the last decoder
  level is built one slab at a time, and the probability slabs no longer sit
  beside their concatenated copy.
- **Cost:** each slab recomputes its neighboring slices, a quarter more
  convolution work at the two full-resolution levels.
- **Synchronization:** `mx.slice_update` reuses the output buffer only while
  nothing else refers to it. After `mx.eval` returns, the completion handler of
  the last command buffer can still hold a reference, and an update encoded in
  that window copies the whole array. In a loop writing 8-slice slabs into a
  3.47 GB array, 42 of 240 updates copied it on an M1 Max and 1 of 144 on an
  M5 Max. The predictor calls `mx.synchronize` after each slab; with it, none of
  840 updates on the M1 Max or 504 on the M5 Max copied.

The default run does not crop. Measurements use the uncropped scan in
`source-fp32`. Each row is one call in a fresh process with a Metal trace
attached, and the peak is the MLX allocator peak through output writing.

| Mac | Run | Peak before → after (GB) | Network stage before → after (s) |
| :--- | :--- | ---: | ---: |
| M5 Max | Standard, parcellation | 9.840 → 7.764 | 4.61 → 3.91 |
| M5 Max | Standard, no parcellation | 9.417 → 6.850 | 2.78 → 2.64 |
| M5 Max | Standard, parcellation, `crop=(160, 192, 192)` | 4.806 → 4.672 | 2.08 → 1.93 |
| M1 Max | Standard, parcellation | 19.486 → 7.645 | 10.19 → 10.83 |
| M1 Max | Standard, parcellation, `crop=(160, 192, 192)` | 9.265 → 6.275 | 5.64 → 5.66 |

The M1 Max lacks the M5 convolution kernels and runs the multi-channel
3 × 3 × 3 convolutions through `mx.conv3d`. With parcellation, postprocessing
now sets the peak of the uncropped run on both Macs; the network stage alone
peaked at 7.351 GB on the M5 Max and 7.275 GB on the M1 Max.

Timing without tracing: six alternating fresh-process rounds of the network
stage of the standard run with parcellation on the uncropped scan, with the
process memory footprint above its level after model load.

| Mac | Warm call before → after (s) | Ratio (97% interval) | Footprint before → after (MB) |
| :--- | ---: | ---: | ---: |
| M5 Max | 4.39 → 3.97 | 0.89 to 0.91 | 10,804 → 7,651 |
| M1 Max | 10.23 → 10.84 | 1.06 | 19,017 → 7,299 |

### Equivalence

Segmentation posteriors, parcellation posteriors and QC scores were
bit-identical to the previous predictor in these cases:

- the standard variant on the whole scan in `source-fp32` and `fast-fp16`;
- the standard variant on the 160 × 192 × 192 crop in `source-fp32` and
  `compensated-fp32`;
- the fast, robust and v1 variants on the crop.

On the M5 Max this held with the M5 convolution kernels enabled and disabled.
On the M1 Max the SHA-256 digests of the three outputs matched in all seven
configurations.
