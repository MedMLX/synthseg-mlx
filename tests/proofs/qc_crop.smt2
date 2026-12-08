; Proof of centering, containment, and index-bounds invariants in
; synthseg_mlx.mlx_model.crop_for_qc.
;
; For an axis of length size >= 1 and crop target >= 1:
; - If has_region is true, an occupied bounding box [low, high) satisfies 0 <= low < high <= size.
; - Otherwise, low = 0 and high = min(size, target).
; - delta = target - (high - low)
; - low_out = low - ceil(delta / 2) = low - ((delta + 1) div 2)
; - For any output coordinate k in [0, target), coord = low_out + k,
;   valid <=> 0 <= coord < size, and clipped = clip(coord, 0, size - 1).

(set-logic QF_LIA)

(declare-fun size () Int)
(declare-fun target () Int)
(declare-fun has_region () Bool)
(declare-fun low () Int)
(declare-fun high () Int)
(declare-fun k () Int)

(assert (>= size 1))
(assert (>= target 1))
(assert (ite has_region
  (and (<= 0 low) (< low high) (<= high size))
  (and (= low 0) (= high (ite (< size target) size target)))
))
(assert (<= 0 k))
(assert (< k target))

(define-fun delta () Int (- target (- high low)))
(define-fun low_out () Int (- low (div (+ delta 1) 2)))
(define-fun coord () Int (+ low_out k))
(define-fun valid () Bool (and (<= 0 coord) (< coord size)))
(define-fun clipped () Int (ite (< coord 0) 0 (ite (>= coord size) (- size 1) coord)))
(define-fun left_margin () Int (- low low_out))
(define-fun right_margin () Int (- (+ low_out target) high))

; Negate the conjunction of all invariants:
; 1) Clipped gather index is always strictly in [0, size - 1]
; 2) Valid coordinates are never altered by clipping
; 3) When the region fits (high - low <= target), [low, high) is contained in [low_out, low_out + target)
; 4) Centering symmetry: left_margin - right_margin is 0 or 1
; 5) Empty volume with size >= target selects [0, target) with all coordinates valid
(assert (not (and
  (<= 0 clipped)
  (< clipped size)
  (=> valid (= clipped coord))
  (=> (<= (- high low) target) (and (<= low_out low) (<= high (+ low_out target))))
  (<= 0 (- left_margin right_margin))
  (<= (- left_margin right_margin) 1)
  (=> (and (not has_region) (>= size target)) (and (= low_out 0) valid))
)))

(check-sat)
