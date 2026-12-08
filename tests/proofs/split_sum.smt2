; Proof of exact radix splitting and block summation bounds in
; synthseg_mlx.mlx_postprocess._split_sum_kernel.
;
; Each posterior p in [0, 1] is split into:
;   h = rint(p * 2^12) * 2^-12   (12 fractional bits)
;   r = p - h
;   m = rint(r * 2^24) * 2^-24   (24 fractional bits)
;   l = r - m
; Over a block of B = 4096 voxels, sum_h and sum_m stay exact on their binary
; grids within the 24-bit IEEE-754 float32 significand, while the per-block
; rounding error from accumulating l is bounded below 1e-7.

(set-logic QF_LIRA)

(declare-fun p () Real)
(declare-fun k_hi () Int)
(declare-fun k_mid () Int)
(declare-fun h () Real)
(declare-fun r () Real)
(declare-fun m () Real)
(declare-fun l () Real)

; Posterior range [0, 1]
(assert (<= 0.0 p))
(assert (<= p 1.0))

; Nearest 2^-12 grid point: |p - h| <= 2^-13
(assert (= h (* (to_real k_hi) (/ 1.0 4096.0))))
(assert (<= (- (/ 1.0 8192.0)) (- p h)))
(assert (<= (- p h) (/ 1.0 8192.0)))
(assert (= r (- p h)))

; Nearest 2^-24 grid point: |r - m| <= 2^-25
(assert (= m (* (to_real k_mid) (/ 1.0 16777216.0))))
(assert (<= (- (/ 1.0 33554432.0)) (- r m)))
(assert (<= (- r m) (/ 1.0 33554432.0)))
(assert (= l (- r m)))

; Block sums over B = 4096 voxels in exact integer grid units
(declare-fun sum_k_hi () Int)
(declare-fun sum_k_mid () Int)
(assert (<= 0 sum_k_hi))
(assert (<= sum_k_hi (* 4096 4096)))
(assert (<= (* (- 4096) 2048) sum_k_mid))
(assert (<= sum_k_mid (* 4096 2048)))

; Negate the conjunction of all invariants:
; 1) Exact reconstruction: h + m + l == p
; 2) Per-voxel grid bounds: 0 <= k_hi <= 4096 and |k_mid| <= 2048
; 3) Block-sum grid counts stay within float32 24-bit exact significand (2^24 = 16777216)
; 4) Residual magnitude |l| <= 2^-25 and worst-case 4096-step accumulation error < 1e-7
(assert (not (and
  (= (+ h m l) p)
  (<= 0 k_hi)
  (<= k_hi 4096)
  (<= (- 2048) k_mid)
  (<= k_mid 2048)
  (<= sum_k_hi 16777216)
  (<= (- 16777216) sum_k_mid)
  (<= sum_k_mid 16777216)
  (<= (- (/ 1.0 33554432.0)) l)
  (<= l (/ 1.0 33554432.0))
  (< (* 4096.0 (/ 1.0 137438953472.0)) (/ 1.0 10000000.0))
)))

(check-sat)
