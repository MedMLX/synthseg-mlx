# Verified Invariants

This package maintains formal SMT-LIB2 proofs (verified with Z3 in
[`tests/proofs/`](../tests/proofs/test_proofs.py)) alongside property-based tests
for geometric, numerical, and boundary contracts.

## Z3 SMT2 Proofs

| Proof | Target | Verified Obligations |
| :--- | :--- | :--- |
| [`split_sum.smt2`](../tests/proofs/split_sum.smt2) | `mlx_postprocess._split_sum_kernel` | For $p \in [0, 1]$, rounding onto $2^{-12}$ and $2^{-24}$ grids gives exact reconstruction $h + m + l = p$, $|m| \le 2^{-13}$, $|l| \le 2^{-25}$, block sums over $B = 4096$ voxels stay within the 24-bit float32 significand ($\le 2^{24}$ steps), and block accumulation rounding error stays below $10^{-7}$. |
| [`qc_crop.smt2`](../tests/proofs/qc_crop.smt2) | `mlx_model.crop_for_qc` | Gathered `mx.take` indices stay strictly in $[0, \text{size} - 1]$; valid coordinates are never clipped; regions fitting within `target` are contained inside the crop window; left/right margins differ by at most 1 voxel; empty volumes with $\text{size} \ge \text{target}$ select $[0, \text{target})$. |
| [`lab2im_pad.smt2`](../tests/proofs/lab2im_pad.smt2) | `processing.preprocess` / `edit_volumes.pad_volume` | Target padded dimensions equal the least multiple of $32$ at least $\max(s, \text{min\_pad})$; left/right pad margins sum to the exact target size and differ by at most 1 voxel; `pad_idx` defines an in-bounds slice recovering exact input length $s$. |

## Property-Based Contracts

Property tests in `tests/test_properties.py` exercise:

- `edit_volumes.resample_volume` exact output shape $\lceil n \cdot f \rceil$ across float64 step-division boundary pairs (such as `(5, 0.45)`, `(8, 0.85)`, `(9, 1.2)`, `(10, 1.3)`).
- `utils.get_dims` honoring explicit `n_dims=3` and 3D padding/cropping when `shape[2]` is in `4..10`.
- `mlx_model._gaussian_weight` rejecting negative/non-finite `sigma`, returning a `1x1x1` kernel for `0`, and ensuring odd normalized kernels of width $\ge 3$ for any `sigma > 0`.
- NIfTI `.nii` and `.nii.gz` subject-name suffix stripping, meter/micron-to-millimeter affine/zoom unit conversion (`read_volume`), crop validation, `parc=False` invariance, `return_posteriors=False` parity, float64 accumulation rules, and `QCNet.score_indices` bounded vs. unbounded consistency.
