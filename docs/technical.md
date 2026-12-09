# Technical notes

## GPU postprocessing

The runner postprocesses the network outputs on the GPU (`synthseg_mlx.mlx_postprocess`)
and keeps the posteriors on the device until the outputs are written. Volumes are
accumulated in float64 for every variant. `postprocess_arrays` keeps the NumPy/SciPy
path used by the equivalence tests.

Checked on a real 1 mm T1-weighted brain MRI (192 x 256 x 256) with the released
weights, against the previous host postprocessing: label maps were identical
(0 differing voxels), the volume and QC tables were identical text, and posteriors
differed by at most 1.8e-7, for the standard, robust and v1+fast variants. Peak
resident memory of the process fell from 16.0 GB to 7.6 GB (standard with
parcellation) and from 9.1 GB to 7.6 GB (other variants).

## Peak MLX memory on Apple M1 Max

Measured against `f9e4678` (0.4.0) on an Apple M1 Max with 64 GB of unified
memory, macOS 27.2.1 and MLX 0.32.4. The input was a 160 × 192 × 192 crop of an
acquired 1 mm T1 MRI (`sub-01/ses-mri/anat/sub-01_ses-mri_T1w.nii.gz`,
voxel slices `16:176, 32:224, 32:224`). Runs used `source-fp32` and the
released weights at revision `b4fa99020571cd5921f2205834dd5028fa804046`.
[OpenNeuro ds000117](https://openneuro.org/datasets/ds000117)

At this shape, the baseline reached 9.03 GB on the M1 Max, 22% below the
published 11.6 GB. The original scan identifier was unavailable. The peak
occurred in the QC network, which scores a 224³ grid of segmentation class
indices. Each full-resolution, 24-channel float32 activation takes 1.08 GB.
The bounded predictor now evaluates the main convolution of the first QC
block before the residual branch, then evaluates the pooled result before the
lower-resolution blocks.

Stage profiling used separate synchronized intervals on the standard run with
parcellation. Each interval reset the MLX peak counter and evaluated the stage
outputs before reading it. Values are MLX allocator peaks in decimal GB,
including tensors carried into each stage. Postprocessing cleanup and volume
reductions execute in alternating slabs.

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

The parcellation U-Net set the peak after that change;
[level-by-level evaluation](#level-by-level-evaluation) later lowered it. A second profile took
every other slice of the acquired MRI to exercise resampling from 1 × 1 × 2 mm
to 1 mm and ran with `crop=(160, 192, 192)`. Resampling used no MLX memory. Crop
restoration and reorientation ran on the host, with 3.34 GB of MLX allocations
still live from earlier stages in both versions. The restored 192 × 256 × 256
mask and both tables matched exactly.

Each row uses three paired runs of the public `run` path in fresh processes
with `save_posteriors=False`. It reports the maximum MLX peak through output
writing and the median runner wall time. The last column is the median of
the percentage changes in the individual pairs. The largest slowdown in
any pair was 3.43%.

| Variant | Parcellation | Peak before → after (GB) | Wall time before → after (s) | Median paired change |
| :--- | :--- | ---: | ---: | ---: |
| Standard | Yes | 9.031 → 6.622 | 11.727 → 11.980 | +0.47% |
| Standard | No | 8.978 → 6.379 | 9.163 → 9.265 | +1.04% |
| Robust | Yes | 9.193 → 6.784 | 12.819 → 12.176 | −5.02% |
| Robust | No | 9.140 → 6.383 | 10.591 → 9.919 | −6.06% |
| v1+fast | Yes | 9.763 → 7.354 | 9.711 → 9.598 | −1.74% |
| v1+fast | No | 8.955 → 6.198 | 6.800 → 6.861 | +0.89% |

For all six variant and parcellation combinations, the run with posterior
export had zero differing mask voxels, byte-identical volume and QC CSVs,
and bit-identical float32 posteriors.

## Level-by-level evaluation

The bounded predictor evaluates each U-Net encoder and decoder level before
building the next, releases each skip tensor once it is concatenated, and turns
the last feature map into label probabilities 16 depth slices at a time. Before
this change only the full-resolution decoder entry was evaluated separately,
and each network's full logits were live beside its full probabilities. The
operations are unchanged.

Measured on an Apple M5 Max with MLX 0.32.5 on a public T1 MRI
(1 × 1.33 × 1.33 mm, resampled to 1 mm), with `crop=(160, 192, 192)` unless
noted and `save_posteriors=True`. Each row is the larger MLX allocator peak of
two runs of the public `run` path in one process, and the wall time of the
second run.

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

The bounded predictor computes the two full-resolution U-Net levels, the first
encoder level and the last decoder level, 16 depth slices at a time, and writes
each network's label probabilities into one array 8 slices at a time. A slab is
convolved together with the neighboring slices its two stacked convolutions
read (two on each side for 3 × 3 × 3 kernels, four for the 5 × 5 × 5 denoiser),
and only the slab's own slices are kept. Every voxel therefore receives the
same inputs as in the whole-volume convolution. The 72-channel concatenation
entering the last decoder level is built one slab at a time, and the
probability slabs no longer sit beside their concatenated copy.

`mx.slice_update` reuses the output buffer only while nothing else refers to
it. After `mx.eval` returns, the completion handler of the last command buffer
can still hold a reference, and an update encoded in that window copies the
whole array. In a loop writing 8-slice slabs into a 3.47 GB array, 42 of 240
updates copied it on an Apple M1 Max and 1 of 144 on an Apple M5 Max. The
predictor calls `mx.synchronize` after each slab; with it, none of 840 updates
on the M1 Max or 504 on the M5 Max copied.

The default run does not crop. The measurements below use the uncropped
192 × 256 × 256 T1 MRI at 1 mm from
[OpenNeuro ds000117](https://openneuro.org/datasets/ds000117)
(`sub-01_ses-mri_T1w`) in `source-fp32` with MLX 0.32.5. Each row is one call
of the public `run` path in a fresh process with a Metal trace attached. The
peak is the MLX allocator peak through output writing.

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

Six alternating fresh-process rounds without tracing timed the network stage
of the standard run with parcellation on the uncropped scan and recorded the
process memory footprint above its level after model load.

| Mac | Warm call before → after (s) | Ratio (97% interval) | Footprint before → after (MB) |
| :--- | ---: | ---: | ---: |
| M5 Max | 4.39 → 3.97 | 0.89 to 0.91 | 10,804 → 7,651 |
| M1 Max | 10.23 → 10.84 | 1.06 | 19,017 → 7,299 |

Each slab recomputes its neighboring slices, a quarter more convolution work at
the two full-resolution levels.

Segmentation posteriors, parcellation posteriors and QC scores were
bit-identical to the previous predictor for the standard variant on the whole
scan in `source-fp32` and `fast-fp16`, and on the 160 × 192 × 192 crop for the
standard variant in `source-fp32` and `compensated-fp32` and for the fast,
robust and v1 variants. On the M5 Max this held with the M5 convolution kernels
enabled and disabled. On the M1 Max the SHA-256 digests of the three outputs
matched in all seven configurations.
