; Proof of padding divisibility, centering, and slice round-trip invariants in
; synthseg_mlx.processing.preprocess and synthseg_mlx._lab2im.edit_volumes.pad_volume.
;
; For spatial extent s >= 1, modulus m = 32 (2^5), and min_p >= 1:
; - ceil_m(x) = x if x mod 32 == 0 else ((x div 32) + 1) * 32
; - pad_s = max(ceil_m(s), ceil_m(min_p))
; - min_margin = (pad_s - s) div 2
; - max_margin = (pad_s - s + 1) div 2
; - pad_lo = min_margin, pad_hi = min_margin + s, out_s = min_margin + s + max_margin

(set-logic QF_LIA)

(declare-fun s () Int)
(declare-fun min_p () Int)

(assert (>= s 1))
(assert (>= min_p 1))

(define-fun ceil32 ((x Int)) Int
  (ite (= (mod x 32) 0) x (* (+ (div x 32) 1) 32))
)

(define-fun p_s () Int (ceil32 s))
(define-fun p_min () Int (ceil32 min_p))
(define-fun pad_s () Int (ite (>= p_s p_min) p_s p_min))
(define-fun min_margin () Int (div (- pad_s s) 2))
(define-fun max_margin () Int (div (+ (- pad_s s) 1) 2))
(define-fun pad_lo () Int min_margin)
(define-fun pad_hi () Int (+ min_margin s))
(define-fun out_s () Int (+ min_margin s max_margin))

; Negate the conjunction of all invariants:
; 1) ceil32(s) is the least multiple of 32 >= s
; 2) pad_s >= s, pad_s >= min_p, and pad_s is divisible by 32
; 3) Padded output dimension equals pad_s exactly
; 4) Centering symmetry: 0 <= max_margin - min_margin <= 1
; 5) Round-trip slice [pad_lo, pad_hi) is in-bounds and recovers exact length s
(assert (not (and
  (>= p_s s)
  (= (mod p_s 32) 0)
  (< (- p_s 32) s)
  (>= pad_s s)
  (>= pad_s min_p)
  (= (mod pad_s 32) 0)
  (= out_s pad_s)
  (<= 0 (- max_margin min_margin))
  (<= (- max_margin min_margin) 1)
  (<= 0 pad_lo)
  (<= pad_hi out_s)
  (= (- pad_hi pad_lo) s)
)))

(check-sat)
