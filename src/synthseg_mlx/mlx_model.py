"""Native float32 MLX implementation of standard, robust, fast and v1 graphs.

MLX ``Conv3d`` consumes NDHWC tensors and safetensors weights in
``(C_out, D, H, W, C_in)`` order.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Iterator

    from medmlx_core.compensated import CompensatedFloat32Operators
    from mlx.core import array as NativeArray
    from mlx.nn.layers.base import Module as NativeModule
    from mlx.nn.layers.base import ParameterTree
    from mlx.nn.layers.convolution import Conv3d as NativeConv3d

import mlx.core as _mlxc
import numpy as np
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.nax_conv import (
    NAX_MMA_HEADER,
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
)
from medmlx_core.runtime import CACHE_LIMIT_VARIABLE, import_mlx, supports_pre_nax_simdgroup_conv
from medmlx_core.small_channel_conv import small_channel_conv3d, small_channel_conv3d_eligible
from medmlx_core.typing import ArrayLayer, MetalKernel, MlxRuntime, NeuralRuntime
from medmlx_core.weights import load_tensors

from synthseg_mlx._posterior import posterior_indices
from synthseg_mlx._typing import IndexArray
from synthseg_mlx.variants import Precision, SynthSegVariant, parse_variant

mx = cast(MlxRuntime, _mlxc)


@lru_cache(maxsize=1)
def _require_metal() -> MlxRuntime:
    """Admit Metal execution lazily at first model construction or weight load."""
    return import_mlx()


class _NeuralModules(NeuralRuntime, Protocol):
    """``mlx.nn`` functions plus the layer classes this module subclasses."""

    Module: type[NativeModule]
    Conv3d: type[NativeConv3d]


nn = cast(_NeuralModules, import_module("mlx.nn"))


@lru_cache(maxsize=128)
def _u32(*values: int) -> NativeArray:
    """Cache small uint32 kernel metadata vectors by shape tuple."""
    return mx.array(list(values), dtype=mx.uint32)


@lru_cache(maxsize=64)
def _slice_pos(start: int) -> NativeArray:
    """Cache 1-element slice_update axis offsets by depth start."""
    return mx.array([start])


def _evaluate(value: NativeArray) -> NativeArray:
    """Evaluate ``value`` now, so later graph building starts from stored data."""

    mx.eval(value)
    return value


def _defer(value: NativeArray) -> NativeArray:
    """Leave ``value`` lazy; the unbounded counterpart of ``_evaluate``."""

    return value


# Measured default: with the memory limit as the cache limit, the free-buffer cache passed
# 24 GB on one input; 512 MiB kept the live peak unchanged (see ``predict_bounded``).
# MEDMLX_MLX_CACHE_LIMIT_MB replaces it.
PREDICT_CACHE_LIMIT = 512 << 20


def predict_cache_limit() -> int | None:
    """Return the prediction cache cap in bytes, or None when the environment turns it off."""
    raw = os.environ.get(CACHE_LIMIT_VARIABLE)
    if raw is None or not raw.strip():
        return PREDICT_CACHE_LIMIT
    text = raw.strip().casefold()
    if text in {"off", "unlimited", "none"}:
        return None
    if not (text.isascii() and text.isdigit()):
        raise InvalidInputError(
            f"{CACHE_LIMIT_VARIABLE} must be a non-negative integer (MiB) or "
            f"'unlimited'; got {raw!r}"
        )
    return int(text) << 20


def apply_predict_cache_limit(mx: MlxRuntime) -> int | None:
    """Cap the MLX free-buffer cache, never raising a stricter limit already set.

    Returns the limit to restore with ``mx.set_cache_limit``, or None when the
    environment left the limit alone.
    """
    cap = predict_cache_limit()
    if cap is None:
        return None
    previous = mx.set_cache_limit(cap)
    if previous < cap:
        mx.set_cache_limit(previous)
    return previous
# Depth slices turned into label probabilities per evaluation by the bounded predictor.
_PROBABILITY_SLAB = 8
PROBABILITY_SLAB = _PROBABILITY_SLAB
# Depth slices of a full-resolution U-Net level computed per evaluation by the
# bounded predictor. Even, so slab edges fall on pooling and upsampling pairs.
_LEVEL_SLAB = 16
_BLUR_SLAB = 32


def _depth_slabs(depth: int, halo: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(start, stop, lo, hi)`` for each depth slab of a two-convolution level.

    Slices ``[start, stop)`` of the level's output depend only on input slices
    ``[lo, hi)``: the slab widened by ``halo`` and clipped to the volume, so zero
    padding is applied only at the volume's own ends.
    """

    for start in range(0, depth, _LEVEL_SLAB):
        stop = min(start + _LEVEL_SLAB, depth)
        yield start, stop, max(start - halo, 0), min(stop + halo, depth)


def _with_slab(
    stored: NativeArray | None, part: NativeArray, start: int, depth: int
) -> NativeArray:
    """Return a ``depth``-slice array holding ``stored`` with ``part`` at depth ``start``.

    The result is lazy. Rebind the caller's name to it, then pass it to
    ``_finish_slab``: MLX updates the stored buffer in place only while nothing
    else refers to it, and otherwise copies the whole array for the slab.
    """

    if stored is None:
        stored = mx.zeros((part.shape[0], depth, *part.shape[2:]), dtype=part.dtype)
    return mx.slice_update(stored, part, _slice_pos(start), axes=(1,))


def _finish_slab(*stored: NativeArray) -> None:
    """Evaluate slab updates cleanly without stalling subsequent graph construction."""
    mx.eval(*stored)


def _parameter_shapes(tree: ParameterTree, prefix: str = "") -> dict[str, tuple[int, ...]]:
    """Collect ``name -> shape`` mapping for every tensor in a parameter tree."""
    shapes: dict[str, tuple[int, ...]] = {}
    if isinstance(tree, dict):
        for key, value in tree.items():
            name = f"{prefix}.{key}" if prefix else key
            shapes.update(_parameter_shapes(value, name))
    elif isinstance(tree, list):
        for index, value in enumerate(tree):
            shapes.update(_parameter_shapes(value, f"{prefix}.{index}" if prefix else str(index)))
    else:
        shapes[prefix] = tuple(int(dim) for dim in tree.shape)
    return shapes


def load_safetensors(module: NativeModule, path: str | Path) -> None:
    """Load native parameters and require finite float32 values and matching shapes."""
    _require_metal()
    shapes = _parameter_shapes(module.parameters())
    try:
        weights = load_tensors(
            Path(path),
            model_id="synthseg",
            label="SynthSeg",
            shapes=shapes,
        )
    except AssetNotReadyError as exc:
        raise ModelExecutionError(str(exc)) from exc
    try:
        module.load_weights(list(weights.items()), strict=True)
    except ValueError as exc:
        raise ModelExecutionError(f"Invalid SynthSeg safetensors {path}: {exc}") from exc


class CompensatedConv3d(nn.Conv3d):
    """MLX-layout parameters with compensated Metal channel/spatial reduction."""

    def __init__(
        self, inputs: int, outputs: int, kernel: int, operators: CompensatedFloat32Operators
    ) -> None:
        """Initialize checkpoint-shaped convolution and compensated operators."""
        super().__init__(inputs, outputs, kernel, padding=kernel // 2)
        self._accuracy_ops = operators
        self._accuracy_padding = kernel // 2

    def __call__(self, values: NativeArray) -> NativeArray:
        """Apply compensated convolution while preserving the native channel layout."""
        result = self._accuracy_ops.conv(
            mx.transpose(values, (0, 4, 1, 2, 3)),
            mx.transpose(self.weight, (0, 4, 1, 2, 3)),
            self.bias,
            padding=self._accuracy_padding,
            stride=1,
        )
        return mx.transpose(result, (0, 2, 3, 4, 1))


class FastConv3d(nn.Conv3d):
    """3x3x3 NDHWC convolution using small-channel Metal or M5 NAX kernels."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        kernel: int,
        *,
        packed_cache: PackedWeightCache,
        fp16: bool = False,
    ) -> None:
        """Initialize checkpoint-shaped Conv3d with optional NAX FP16 dispatch."""
        super().__init__(inputs, outputs, kernel, padding=kernel // 2)
        self._packed_cache = packed_cache
        self._fp16 = fp16
        self._fp16_pair: tuple[NativeArray, NativeArray, NativeArray, NativeArray] | None = None
        self._split_cache: (
            tuple[NativeArray, int, NativeArray, NativeArray, NativeArray] | None
        ) = None

    def _fp16_params(self) -> tuple[NativeArray, NativeArray]:
        """Cache FP16 weight and bias casts keyed by current parameter objects."""
        cached = self._fp16_pair
        if cached is not None and cached[0] is self.weight and cached[1] is self.bias:
            return cached[2], cached[3]
        weight_fp16 = self.weight.astype(mx.float16)
        bias_fp16 = self.bias.astype(mx.float16)
        self._fp16_pair = (self.weight, self.bias, weight_fp16, bias_fp16)
        return weight_fp16, bias_fp16

    def _split_weights(self, c_skip: int) -> tuple[NativeArray, NativeArray, NativeArray]:
        """Cache sliced skip/upsample weights and zero bias for fused decoder conv."""
        cached = self._split_cache
        if cached is not None and cached[0] is self.weight and cached[1] == c_skip:
            return cached[2], cached[3], cached[4]
        w_skip = mx.contiguous(self.weight[..., :c_skip]) if c_skip > 0 else self.weight
        w_up = mx.contiguous(self.weight[..., c_skip:]) if c_skip > 0 else self.weight
        zero_bias = mx.zeros(
            (int(self.weight.shape[0]),), dtype=mx.float16 if self._fp16 else mx.float32
        )
        self._split_cache = (self.weight, c_skip, w_skip, w_up, zero_bias)
        return w_skip, w_up, zero_bias

    def release_cache(self) -> None:
        """Drop the cast, split and packed weight copies; the next call rebuilds them."""
        held = [self.weight]
        if self._split_cache is not None:
            held += [self._split_cache[2], self._split_cache[3]]
        self._packed_cache.drop(held)
        self._fp16_pair = None
        self._split_cache = None

    def upsample_concat_call(self, x: NativeArray, skip: NativeArray | None) -> NativeArray:
        """Apply 2x nearest upsampling, skip concatenation, and 3x3x3 conv without repeat."""
        if skip is not None and (
            int(skip.shape[1]) != 2 * int(x.shape[1])
            or int(skip.shape[2]) != 2 * int(x.shape[2])
            or int(skip.shape[3]) != 2 * int(x.shape[3])
        ):
            return self(repeat_upsample(x, skip))
        c_up = int(x.shape[-1])
        c_skip = 0 if skip is None else int(skip.shape[-1])
        c_out = int(self.weight.shape[0])
        full_spatial = (2 * int(x.shape[1]), 2 * int(x.shape[2]), 2 * int(x.shape[3]))
        low_spatial = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        dtype_bits = 16 if self._fp16 else 32
        target_dtype = mx.float16 if self._fp16 else mx.float32
        if not (
            nax_available(mx)
            and (self._fp16 or x.dtype == mx.float32)
            and c_up >= 16
            and c_out >= 16
            and (skip is None or c_skip >= 16)
            and low_spatial[1] * low_spatial[2] >= 16 * 16
            and nax_conv3d_beneficial(full_spatial, c_up, c_out, dtype_bits=dtype_bits)
            and (
                skip is None
                or nax_conv3d_beneficial(full_spatial, c_skip, c_out, dtype_bits=dtype_bits)
            )
        ):
            return self(repeat_upsample(x, skip))

        keep_fp16 = self._fp16 and x.dtype == mx.float16
        x_in = x if x.dtype == target_dtype else x.astype(target_dtype)
        bias_in = self._fp16_params()[1] if self._fp16 else self.bias
        w_skip, w_up, zero_bias = self._split_weights(c_skip)
        packed_up = self._packed_cache.get(
            w_up, layout="ndhwc", upsample=True, dtype=target_dtype, mx=mx
        )
        if skip is None:
            out = nax_conv3d(x_in, packed_up, bias_in, layout="ndhwc", upsample=True, mx=mx)
        else:
            skip_in = skip if skip.dtype == target_dtype else skip.astype(target_dtype)
            packed_skip = self._packed_cache.get(
                w_skip, layout="ndhwc", upsample=False, dtype=target_dtype, mx=mx
            )
            skip_out = nax_conv3d(skip_in, packed_skip, bias_in, layout="ndhwc", mx=mx)
            out = nax_conv3d(
                x_in, packed_up, zero_bias, layout="ndhwc", upsample=True, residual=skip_out, mx=mx
            )
        if self._fp16:
            return out if keep_fp16 else out.astype(mx.float32)
        return out

    def __call__(self, values: NativeArray) -> NativeArray:
        """Apply small-channel, M5 NAX, or fallback Conv3d over NDHWC tensors."""
        spatial = (int(values.shape[1]), int(values.shape[2]), int(values.shape[3]))
        in_channels = int(values.shape[-1])
        out_channels = int(self.weight.shape[0])
        if self._fp16:
            keep_fp16 = values.dtype == mx.float16
            values_fp16 = values if keep_fp16 else values.astype(mx.float16)
            weight_fp16, bias_fp16 = self._fp16_params()
            if nax_available(mx) and nax_conv3d_beneficial(
                spatial, in_channels, out_channels, dtype_bits=16
            ):
                packed = self._packed_cache.get(
                    self.weight, layout="ndhwc", dtype=mx.float16, mx=mx
                )
                out = nax_conv3d(values_fp16, packed, bias_fp16, layout="ndhwc", mx=mx)
            else:
                out = mx.conv3d(values_fp16, weight_fp16, padding=1) + bias_fp16
            return out if keep_fp16 else out.astype(mx.float32)
        if in_channels == 1 and small_channel_conv3d_eligible(
            values, self.weight, layout="ndhwc"
        ):
            return small_channel_conv3d(values, self.weight, self.bias, layout="ndhwc", mx=mx)
        if nax_available(mx) and nax_conv3d_beneficial(
            spatial, in_channels, out_channels, dtype_bits=32
        ):
            packed = self._packed_cache.get(self.weight, layout="ndhwc", mx=mx)
            return nax_conv3d(values, packed, self.bias, layout="ndhwc", mx=mx)
        if in_channels in (2, 3, 4) and small_channel_conv3d_eligible(
            values, self.weight, layout="ndhwc"
        ):
            return small_channel_conv3d(values, self.weight, self.bias, layout="ndhwc", mx=mx)
        return super().__call__(values)


@lru_cache(maxsize=1)
def _direct_conv_kernel() -> MetalKernel:
    return mx.fast.metal_kernel(
            name="synthseg_direct_convolution",
            input_names=["skip", "coarse", "weights", "bias"],
            output_names=["output"],
            header="#include <metal_simdgroup_matrix>\n",
            source=r"""
    const uint first = (thread_position_in_grid.x / 32) * (8 * M);
    if (first >= B * OUT_D * H * W) return;
    const uint lane = thread_index_in_simdgroup;
    const uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
    const uint pair = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int x0 = int(first % W + row);
    // Read the input halo but emit only the requested depth interval.
    const int y0 = int(first / W % H), z0 = int(first / (W * H) % OUT_D) + START;
    const uint batch = first / (W * H * OUT_D);
    const uint fine_channels = CIN < C ? CIN : C;
    // Each SIMD group owns M x (C/8) output fragments. Keep the running
    // products in pairs of registers between 8-channel matrix operations.
    float2 acc[M][C/8];
    #pragma unroll
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < C/8; ++j) acc[i][j] = float2(0.f);

    // Match the MLX 0.32.5 implicit GEMM. A partial input block contains
    // eight real channels followed by eight zero-padded channels.
    for (int block = 0; block < CIN; block += 16) {
        for (int tap = 0; tap < K * K * K; ++tap) {
            int z = z0 + tap / (K * K) - K / 2;
            int y = y0 + tap / K % K - K / 2;
            int left = x0 + tap % K - K / 2;
            bool valid = uint(z) < D && uint(y) < H;
            #pragma unroll
            for (int k = block; k < block + 16; k += 8) {
                if (k >= CIN) continue;
                float2 a[M], w[C/8];
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    int x = left + 8 * i;
                    float2 v(0.f);
                    if (valid && uint(x) < W) {
                        if (k < C) {
                            uint p = ((batch * D + z) * H + y) * W + x;
                            v = *(device const float2*)(skip + p * fine_channels + k + pair);
                        } else {
                            // Decoder inputs follow the skip after a nearest 2x resize.
                            uint p = ((batch * (D/2) + z/2) * (H/2) + y/2) * (W/2) + x/2;
                            v = *(device const float2*)(coarse + p * (2 * C) + k - C + pair);
                        }
                    }
                    a[i] = v;
                }
                #pragma unroll
                for (int j = 0; j < C/8; ++j) {
                    uint index = (tap * CIN + k + row) * C + j * 8 + pair;
                    float2 v = *(device const float2*)(weights + index);
                    w[j] = v;
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    #pragma unroll
                    for (int j = 0; j < C/8; ++j) {
                        simdgroup_float8x8 am, wm, cm;
                        am.thread_elements()[0] = a[i].x;
                        am.thread_elements()[1] = a[i].y;
                        wm.thread_elements()[0] = w[j].x;
                        wm.thread_elements()[1] = w[j].y;
                        cm.thread_elements()[0] = acc[i][j].x;
                        cm.thread_elements()[1] = acc[i][j].y;
                        simdgroup_multiply_accumulate(cm, am, wm, cm);
                        acc[i][j] = float2(cm.thread_elements()[0], cm.thread_elements()[1]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < C/8; ++j) {
            uint c = j * 8 + pair;
            uint p = (first + 8 * i + row) * C + c;
            output[p] = acc[i][j].x + bias[c];
            output[p + 1] = acc[i][j].y + bias[c + 1];
        }
    }
    """,
            compile_options={"math_mode": "safe"},
        )


@lru_cache(maxsize=1)
def _nax5_pack_kernel() -> MetalKernel:
    return mx.fast.metal_kernel(
            name="synthseg_nax5_pack",
            input_names=["x", "dims"],
            output_names=["out"],
            source="""
const uint D0 = dims[0], DF = dims[1], H = dims[2], W = dims[3], Q = dims[4], ROWS = dims[5];
const uint line = threadgroup_position_in_grid.x, c0 = threadgroup_position_in_grid.y * CB;
const uint b = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint d = line / (H + 4), h = line % (H + 4);
const int g = int(D0 + d) - 2;
const bool interior = g >= 0 && g < int(DF) && h >= 2 && h <= H + 1;
constexpr uint XC = 2 * C;
const ulong in_line = (ulong(b * DF + uint(max(g, 0))) * H + (h >= 2 ? h - 2 : 0)) * W * CIN;
const ulong out_line = (ulong(b) * ROWS + line * Q) * XC + c0;
for (uint e = tid; e < Q * (CB / 8); e += TG) {
  const uint j = e / (CB / 8), cv = (e % (CB / 8)) * 8;
  vec<half, 8> v = vec<half, 8>(0), v_lo = vec<half, 8>(0);
  if (interior && j >= 2 && j <= W + 1) {
    const ulong in_pos = in_line + ulong(j - 2) * CIN + c0 + cv;
    for (short k = 0; k < 8; k++) {
      const uint ch = c0 + cv + k;
      float y = (ch < CIN) ? float(x[in_pos + k]) : 0.0f;
      const half hi = half(y);
      v[k] = hi;
      v_lo[k] = half((y - float(hi)) * 2048.0f);
    }
  }
  device half* row = out + out_line + ulong(j) * XC + cv;
  *reinterpret_cast<device vec<half, 8>*>(row) = v;
  *reinterpret_cast<device vec<half, 8>*>(row + C) = v_lo;
}
""",
    )


# A QC class map often yields large constant regions. Compare both packed
# planes bitwise over eight adjacent outputs plus the two-voxel halo.
@lru_cache(maxsize=1)
def _nax5_constant_rows() -> MetalKernel:
    return mx.fast.metal_kernel(
            name="synthseg_nax5_constant_rows",
            input_names=["packed", "dims"],
            output_names=["marks"],
            source="""
const uint lane = thread_index_in_simdgroup;
const uint group = thread_position_in_grid.x / 32, b = threadgroup_position_in_grid.z;
const uint rows = dims[0], q = dims[1], center = dims[2];
const uint across = (q - 4) / 8;
if (group >= (rows / q) * across) return;
constexpr uint stride = 2 * C / 8;
const device uint4* src = reinterpret_cast<const device uint4*>(packed) + ulong(b) * rows * stride;
const device uint4* p = src + (group / across * q + group % across * 8) * stride;
const device uint4* ref = src + center * stride;
bool same = true;
for (uint i = lane; i < 12 * stride; i += 32) {
    same = same && all(p[i] == ref[i % stride]);
}
bool hit = simd_all(same);
if (!lane) marks[(b * (rows / q)) * across + group] = hit;
""",
    )


@lru_cache(maxsize=1)
def _nax5_conv_kernel() -> MetalKernel:
    return mx.fast.metal_kernel(
        name="synthseg_nax5_conv",
        input_names=["x", "w", "bias", "dims", "marks", "reference"],
        output_names=["out"],
        source=_NAX5_CONV_SOURCE,
        header=NAX_MMA_HEADER,
    )


_NAX5_CONV_SOURCE = """
const uint D = dims[0], H = dims[1], W = dims[2], P = dims[3], Q = dims[4], ROWS = dims[5];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint qid = lane >> 2;
const uint fm = (qid & 4) | ((lane >> 1) & 3);
const uint fn = ((qid & 2) | (lane & 1)) * 4;
const uint zb = threadgroup_position_in_grid.z;
const uint b = zb;
const uint row0 = threadgroup_position_in_grid.y * (WM * 32) + (sg / WN) * 32;
const uint col0 = threadgroup_position_in_grid.x * (WN * TN) + (sg % WN) * TN;
const uint S = D * H * W;
constexpr uint XC = 2 * C;
constexpr ulong WLO = ulong(125 * C) * O;
const device half* xb = x + ulong(b) * ROWS * XC;
uint step = 8;
uint first = row0;
if (REUSE) {
    // The final threadgroup can contain whole tiles beyond the slab.
    if (row0 >= S) return;
    // Four rows of eight voxels share a 5 by 8 by 12 input box.
    const uint across = W / 8;
    const uint stripe = row0 / 32 % across;
    const uint line = (row0 / 32 / across) * 4;
    const uint top = (b * (D + 4) + line / H) * (H + 4) + line % H;
    // The 32 lanes check 40 strips, including padding in the packed slab.
    const uint i = lane + 8;
    bool same = marks[(top + (i / 8) * (H + 4) + i % 8) * across + stripe];
    if (lane < 8) same = same && marks[(top + lane) * across + stripe];
    step = W;
    first = line * W + stripe * 8;
    if (simd_all(same)) {
        for (short j = 0; j < TN; j += 16) {
            if (col0 + j + fn >= OUT) continue;
            for (short k = 0; k < 4; ++k) {
                float value = reference[b * OUT + col0 + j + fn + k];
                for (short r = 0; r < 4; ++r) {
                    ulong pos = ulong(b) * S + first + fm + r * step;
                    out[pos * OUT + col0 + j + fn + k] = value;
                }
            }
        }
        return;
    }
}
const device half* a[4];
for (short i = 0; i < 4; i++) {
  const uint v = min(first + fm + i * step, S - 1);
  const uint row = (v / (H * W)) * P + ((v / W) % H) * Q + (v % W);
  a[i] = xb + ulong(row) * XC + fn;
}
const device half *a0 = a[0], *a1 = a[1], *a2 = a[2], *a3 = a[3];
facc c00 = facc(0), c01 = facc(0), c10 = facc(0), c11 = facc(0);
facc l00 = facc(0), l01 = facc(0), l10 = facc(0), l11 = facc(0);
for (uint tap = 0; tap < 125; tap++) {
  const uint offset = ((tap / 25) * P + ((tap / 5) % 5) * Q + (tap % 5)) * XC;
  const device half* bw = w + ulong(tap * C + fm) * O + col0 + fn;
  for (uint k = 0; k < C; k += 16) {
    const hfrag fb0 = load_frag(bw + ulong(k) * O, O);
    const hfrag fb1 = TN == 32 ? load_frag(bw + ulong(k) * O + 16, O) : hfrag(0);
    const half4 v0 = *reinterpret_cast<const device half4*>(a0 + offset + k);
    const half4 v1 = *reinterpret_cast<const device half4*>(a1 + offset + k);
    const half4 v2 = *reinterpret_cast<const device half4*>(a2 + offset + k);
    const half4 v3 = *reinterpret_cast<const device half4*>(a3 + offset + k);
    const hfrag f0 = hfrag(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
    const hfrag f1 = hfrag(v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w);
    if (TN == 32) { mma_16x32x16(c00, c01, f0, fb0, fb1); mma_16x32x16(c10, c11, f1, fb0, fb1); }
    else { mma_32x16x16(c00, c10, f0, f1, fb0); }
    const hfrag lb0 = load_frag(bw + WLO + ulong(k) * O, O);
    const hfrag lb1 = TN == 32 ? load_frag(bw + WLO + ulong(k) * O + 16, O) : hfrag(0);
    const half4 u0 = *reinterpret_cast<const device half4*>(a0 + offset + C + k);
    const half4 u1 = *reinterpret_cast<const device half4*>(a1 + offset + C + k);
    const half4 u2 = *reinterpret_cast<const device half4*>(a2 + offset + C + k);
    const half4 u3 = *reinterpret_cast<const device half4*>(a3 + offset + C + k);
    const hfrag g0 = hfrag(u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w);
    const hfrag g1 = hfrag(u2.x, u2.y, u2.z, u2.w, u3.x, u3.y, u3.z, u3.w);
    if (TN == 32) {
      mma_16x32x16(l00, l01, f0, lb0, lb1); mma_16x32x16(l10, l11, f1, lb0, lb1);
      mma_16x32x16(l00, l01, g0, fb0, fb1); mma_16x32x16(l10, l11, g1, fb0, fb1);
    } else {
      mma_32x16x16(l00, l10, f0, f1, lb0); mma_32x16x16(l00, l10, g0, g1, fb0);
    }
  }
}
for (short i = 0; i < 4; i++) {
  const uint v = first + fm + i * step;
  if (v >= S) continue;
  const thread facc& lo = i < 2 ? c00 : c10;
  const thread facc& hi = i < 2 ? c01 : c11;
  const thread facc& lo_s = i < 2 ? l00 : l10;
  const thread facc& hi_s = i < 2 ? l01 : l11;
  const ulong index = (ulong(b) * S + v) * OUT + col0 + fn;
  for (short j = 0; j < 4; j++) {
    for (short half_index = 0; half_index < TN / 16; half_index++) {
      const uint col = col0 + half_index * 16 + fn + j;
      if (OUT != O && col >= OUT) continue;
      float sum = (half_index == 0 ? lo : hi)[(i % 2) * 4 + j]
                + (half_index == 0 ? lo_s : hi_s)[(i % 2) * 4 + j] * (1.0f / 2048.0f);
      out[index + half_index * 16 + j] = sum + float(bias[col]);
    }
  }
}
"""


def _pack_nax5_weight(weight: NativeArray) -> tuple[NativeArray, int, int]:
    """Pad channels to NAX alignment and split float32 5x5x5 taps into hi/lo float16 planes."""
    torch_w = mx.transpose(weight, (0, 4, 1, 2, 3))
    out_channels, in_channels = int(torch_w.shape[0]), int(torch_w.shape[1])
    out_pad = (
        16 - out_channels
        if out_channels <= 16
        else (0 if out_channels == 48 else -out_channels % 32)
    )
    padded = mx.pad(torch_w, [(0, out_pad), (0, -in_channels % 16), (0, 0), (0, 0), (0, 0)])
    o_pad, c_pad = int(padded.shape[0]), int(padded.shape[1])
    taps = mx.reshape(mx.transpose(padded, (2, 3, 4, 1, 0)), (125 * c_pad, o_pad))
    hi = taps.astype(mx.float16)
    lo = ((taps - hi.astype(mx.float32)) * 2048.0).astype(mx.float16)
    return mx.contiguous(mx.concatenate([hi, lo], axis=-2)), o_pad, c_pad


class NaxConv5x5x5(nn.Conv3d):
    """5x5x5 NDHWC convolution using M5 NAX split-FP16 kernels when beneficial."""

    def __init__(self, inputs: int, outputs: int, kernel: int) -> None:
        super().__init__(inputs, outputs, kernel, padding=kernel // 2)
        self._packed: tuple[NativeArray, NativeArray, int, int] | None = None

    def release_cache(self) -> None:
        """Drop the packed weight copy; the next call rebuilds it."""
        self._packed = None

    def _packed_weight(self) -> tuple[NativeArray, int, int]:
        cached = self._packed
        if cached is not None and cached[0] is self.weight:
            return cached[1], cached[2], cached[3]
        packed, o_pad, c_pad = _pack_nax5_weight(self.weight)
        self._packed = (self.weight, packed, o_pad, c_pad)
        return packed, o_pad, c_pad

    def __call__(self, values: NativeArray) -> NativeArray:
        batch, depth, height, width, in_channels = (int(n) for n in values.shape)
        out_channels = int(self.weight.shape[0])
        if (
            not nax_available(mx)
            or values.dtype != mx.float32
            or in_channels < 16
            or out_channels < 16
            or depth * height * width < 32**3
        ):
            return super().__call__(values)
        packed, o_pad, c_pad = self._packed_weight()
        q, p = width + 4, (height + 4) * (width + 4)
        chunk = 32 if c_pad % 32 == 0 else 16
        tn = 16 if o_pad in (16, 48) else 32
        wm = 8
        slab = min(
            depth,
            max(1, (256 * 1024 * 1024) // ((height + 4) * q * c_pad * 4 * max(1, batch)) - 4),
        )

        def convolve(
            source: NativeArray,
            dimensions: list[int],
            groups: int,
            *,
            mask: NativeArray | None = None,
            reference: NativeArray | None = None,
        ) -> NativeArray:
            """Use the same tap order for a single reference voxel and the full slab."""
            shape = (batch, *dimensions[:3], out_channels)
            tiles = -(-math.prod(dimensions[:3]) // (groups * 32))
            return _nax5_conv_kernel()(
                inputs=[
                    source, packed, self.bias, _u32(*dimensions),
                    self.bias if mask is None else mask,
                    self.bias if reference is None else reference,
                ],
                template=[
                    ("C", c_pad), ("O", o_pad), ("OUT", out_channels),
                    ("WM", groups), ("WN", 1), ("TN", tn), ("REUSE", mask is not None),
                ],
                grid=(32 * groups * o_pad // tn, tiles, batch),
                threadgroup=(32 * groups, 1, 1),
                output_shapes=[shape],
                output_dtypes=[mx.float32],
            )[0]

        def run_part(d0: int, dd: int) -> NativeArray:
            rows = (dd + 4) * p
            flat = _nax5_pack_kernel()(
                inputs=[values, _u32(d0, depth, height, width, q, rows)],
                template=[("C", c_pad), ("CIN", in_channels), ("CB", chunk), ("TG", 256)],
                grid=(256 * (dd + 4) * (height + 4), c_pad // chunk, batch),
                threadgroup=(256, 1, 1),
                output_shapes=[(batch, rows, c_pad * 2)],
                output_dtypes=[mx.float16],
            )[0]
            dimensions = [dd, height, width, p, q, rows]
            # Only the two wide QC grids have enough uniform patches to
            # amortize the comparison. Each tile spans four rows of eight.
            if not (
                in_channels == 24 and out_channels in (24, 48)
                and min(height, width) >= 32 and width % 8 == 0 and height % 4 == 0
            ):
                return convolve(flat, dimensions, wm)

            # Sample one interior feature vector per image near the edge of
            # the QC crop. Its location affects hit rate only. A single bit
            # differing anywhere in the receptive field forces the full MMA.
            center = (dd // 2 + 2) * p + (8 + 2) * q + (8 + 2)
            count = (rows // q) * (width // 8)
            mask = _nax5_constant_rows()(
                inputs=[flat, _u32(rows, q, center)],
                template=[("C", c_pad)],
                grid=(((count + 3) // 4) * 128, 1, batch),
                threadgroup=(128, 1, 1),
                output_shapes=[(batch, count)],
                output_dtypes=[mx.uint32],
            )[0]
            constant = mx.broadcast_to(flat[:, center : center + 1], (batch, 125, 2 * c_pad))
            reference = convolve(constant, [1, 1, 1, 25, 5, 125], 1)
            return convolve(flat, dimensions, wm, mask=mask, reference=reference)

        if depth <= slab:
            return run_part(0, depth)
        output = mx.zeros((batch, depth, height, width, out_channels), dtype=mx.float32)
        for d0 in range(0, depth, slab):
            dd = min(slab, depth - d0)
            part = run_part(d0, dd)
            output = mx.slice_update(output, part, _slice_pos(d0), axes=(1,))
            _finish_slab(output)
        return output


@lru_cache(maxsize=1)
def _elu_kernel() -> MetalKernel:
    return mx.fast.metal_kernel(
        name="synthseg_elu",
        input_names=["x", "dims"],
        output_names=["out"],
        source="""
uint i = thread_position_in_grid.x;
uint N = dims[0];
if (i >= N) return;
float v = float(x[i]);
out[i] = OT(v > 0.0f ? v : (metal::exp(v) - 1.0f));
""",
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _elu_bn_kernel() -> MetalKernel:
    return mx.fast.metal_kernel(
        name="synthseg_elu_bn",
        input_names=["x", "mean", "inv_std_w", "bias", "dims"],
        output_names=["out"],
        source="""
uint i = thread_position_in_grid.x;
uint N = dims[0];
uint C = dims[1];
if (i >= N) return;
uint c = i % C;
float v = float(x[i]);
float e = v > 0.0f ? v : (metal::exp(v) - 1.0f);
out[i] = OT((e - mean[c]) * inv_std_w[c] + bias[c]);
""",
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _elu_bn_split_kernel() -> MetalKernel:
    return mx.fast.metal_kernel(
        name="synthseg_elu_bn_split",
        input_names=["x", "mean", "inv_std_w", "bias", "dims"],
        output_names=["skip", "out"],
        source="""
uint i = thread_position_in_grid.x;
uint N = dims[0];
uint C = dims[1];
if (i >= N) return;
uint c = i % C;
float v = float(x[i]);
float e = v > 0.0f ? v : (metal::exp(v) - 1.0f);
skip[i] = OT(e);
out[i] = OT((e - mean[c]) * inv_std_w[c] + bias[c]);
""",
        compile_options={"math_mode": "safe"},
    )


class FastPointwiseConv3d(nn.Conv3d):
    """1x1x1 NDHWC pointwise convolution lowered to a single GEMM with bias."""

    def __init__(self, inputs: int, outputs: int, kernel: int) -> None:
        super().__init__(inputs, outputs, kernel, padding=0)
        self._weight_cache: tuple[NativeArray, NativeArray] | None = None

    def release_cache(self) -> None:
        """Drop the transposed weight copy; the next call rebuilds it."""
        self._weight_cache = None

    def _matrix(self) -> NativeArray:
        cached = self._weight_cache
        if cached is not None and cached[0] is self.weight:
            return cached[1]
        out_c, in_c = int(self.weight.shape[0]), int(self.weight.shape[-1])
        w_t = mx.contiguous(mx.transpose(mx.reshape(self.weight, (out_c, in_c))))
        self._weight_cache = (self.weight, w_t)
        return w_t

    def __call__(self, values: NativeArray) -> NativeArray:
        return mx.matmul(values, self._matrix()) + self.bias


class CheckpointLayers(nn.Module):
    """MLX layers whose names match the source graph."""

    def __init__(
        self,
        *,
        accuracy_ops: CompensatedFloat32Operators | None = None,
        packed_cache: PackedWeightCache | None = None,
        fp16_conv3d: bool = False,
    ) -> None:
        """Initialize named checkpoint layers and optional arithmetic operators."""
        super().__init__()
        self._accuracy_ops = accuracy_ops
        self._packed_cache = packed_cache if packed_cache is not None else PackedWeightCache()
        self._fp16_conv3d = fp16_conv3d
        self.layer_names: list[str] = []

    def conv(self, name: str, inputs: int, outputs: int, kernel: int) -> None:
        """Add a named native, NAX-accelerated, or compensated 3D convolution."""
        if self._accuracy_ops is not None:
            layer: NativeConv3d = CompensatedConv3d(inputs, outputs, kernel, self._accuracy_ops)
        elif kernel == 1:
            layer = FastPointwiseConv3d(inputs, outputs, kernel)
        elif kernel == 3:
            layer = FastConv3d(
                inputs,
                outputs,
                kernel,
                packed_cache=self._packed_cache,
                fp16=self._fp16_conv3d,
            )
        elif kernel == 5:
            layer = NaxConv5x5x5(inputs, outputs, kernel)
        else:
            layer = nn.Conv3d(inputs, outputs, kernel, padding=kernel // 2)
        setattr(self, name, layer)
        self.layer_names.append(name)

    def norm(self, name: str, channels: int) -> None:
        """Add a named inference batch-normalization layer."""
        setattr(self, name, BatchNorm3d(channels, eps=1e-3, accuracy_ops=self._accuracy_ops))
        self.layer_names.append(name)

    def release_cache(self) -> None:
        """Drop weight copies the named convolutions made on first use."""
        for name in self.layer_names:
            layer = cast(object, getattr(self, name))
            if isinstance(layer, FastConv3d | NaxConv5x5x5 | FastPointwiseConv3d):
                layer.release_cache()

    def layer(self, name: str) -> ArrayLayer:
        """Return a previously registered named checkpoint layer."""
        return cast(ArrayLayer, getattr(self, name))

    def _direct_convolution(
        self, layer: ArrayLayer, x: NativeArray, skip: NativeArray | None = None,
        *, keep: slice = slice(None),
    ) -> NativeArray:
        """Return the requested depth range from a bounded convolution.

        Tile both 24- and 48-channel layers exactly, including the encoder's
        24-to-48 expansion. In the decoder, read coarse features directly
        instead of expanding them and concatenating them with the skip.
        """
        fine = x if skip is None else skip
        batch, depth, height, width, fine_channels = fine.shape
        inputs = fine_channels if skip is None else 3 * fine_channels
        kernel = 5 if isinstance(layer, NaxConv5x5x5) else 3
        if (
            isinstance(layer, (FastConv3d, NaxConv5x5x5))
            and not layer.training
            and not self._fp16_conv3d
            and fine_channels in (24, 48)
            and (channels := layer.weight.shape[0]) in (fine_channels, 48)
            and width % 16 == 0
            and (skip is None or (
                channels == fine_channels
                and x.shape == (batch, depth // 2, height // 2, width // 2, 2 * channels)
                and depth % 2 == height % 2 == 0
            ))
            and batch * depth * height * width * channels < 1 << 32
            and layer.weight.shape == (channels, kernel, kernel, kernel, inputs)
            and fine.dtype == x.dtype == layer.weight.dtype == layer.bias.dtype == mx.float32
            # M1 through M4 use full FP32. A disabled NAX path on newer GPUs
            # does not establish which precision MLX initialized.
            and supports_pre_nax_simdgroup_conv(mx)
        ):
            start, stop, _ = keep.indices(depth)
            out_depth = stop - start
            fragments = 4 if channels == 24 and width % 32 == 0 else 2
            return _direct_conv_kernel()(
                inputs=[fine, x, mx.transpose(layer.weight, (1, 2, 3, 4, 0)), layer.bias],
                template=list(dict(
                    B=batch, D=depth, H=height, W=width, C=channels,
                    CIN=inputs, K=kernel, M=fragments, START=start, OUT_D=out_depth,
                ).items()),
                grid=(batch * out_depth * height * width // (8 * fragments) * 32, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(batch, out_depth, height, width, channels)],
                output_dtypes=[mx.float32],
                stream=mx.gpu,
            )[0]
        if skip is None:
            result = layer(x)
        elif isinstance(layer, FastConv3d):
            result = layer.upsample_concat_call(x, skip)
        else:
            result = layer(repeat_upsample(x, skip))
        return result[:, keep]

    def _convolve(self, name: str, x: NativeArray, *, direct: bool) -> NativeArray:
        """Use the direct kernel at the wide spatial levels of bounded inference."""
        layer = self.layer(name)
        return self._direct_convolution(layer, x) if direct else layer(x)


class BatchNorm3d(nn.Module):
    """Inference-only channels-last batch normalization for five-dimensional tensors.

    MLX's generic ``nn.BatchNorm`` intentionally accepts image/video layouts up
    to four dimensions.  SynthSeg uses NDHWC volumes, so this directly applies
    the frozen moving statistics over the final channel axis.
    """

    def __init__(
        self,
        channels: int,
        *,
        eps: float,
        accuracy_ops: CompensatedFloat32Operators | None = None,
    ) -> None:
        """Initialize frozen per-channel statistics and optional compensated arithmetic."""
        super().__init__()
        self._accuracy_ops = accuracy_ops
        self.eps = eps
        self.weight = mx.ones((channels,), dtype=mx.float32)
        self.bias = mx.zeros((channels,), dtype=mx.float32)
        self.running_mean = mx.zeros((channels,), dtype=mx.float32)
        self.running_var = mx.ones((channels,), dtype=mx.float32)

    def inv_std_weight(self) -> NativeArray:
        """Return ``rsqrt(running_var + eps) * weight`` in float32."""
        return mx.rsqrt(self.running_var + self.eps) * self.weight

    def __call__(self, x: NativeArray) -> NativeArray:
        """Normalize a five-dimensional channels-last tensor using stored statistics."""
        if x.ndim != 5 or x.shape[-1] != self.weight.shape[0]:
            raise ModelExecutionError("SynthSeg MLX batch normalization expects NDHWC tensors")
        if self._accuracy_ops is not None:
            return self._accuracy_ops.batch_norm_ndhwc(
                x, self.running_mean, self.running_var, self.weight, self.bias
            )
        out = (x.astype(mx.float32) - self.running_mean) * self.inv_std_weight() + self.bias
        return out if x.dtype == mx.float32 else out.astype(x.dtype)


def repeat_upsample(x: NativeArray, skip: NativeArray | None) -> NativeArray:
    """Source-equivalent 2x nearest-neighbor upsampling before skip concatenation."""

    batch, depth, height, width, channels = x.shape
    repeated = mx.reshape(
        mx.broadcast_to(
            mx.reshape(x, (batch, depth, 1, height, 1, width, 1, channels)),
            (batch, depth, 2, height, 2, width, 2, channels),
        ),
        (batch, 2 * depth, 2 * height, 2 * width, channels),
    )
    if skip is None:
        return repeated
    if repeated.shape[:4] != skip.shape[:4]:
        raise ModelExecutionError(
            "SynthSeg MLX cannot reproduce a source decoder resize for this input grid"
        )
    return mx.concatenate([skip, repeated], axis=-1)


class UNet(CheckpointLayers):
    """The source five-level, ELU, batch-normalized SynthSeg U-Net.

    Input and output are channels-last: ``(B, D, H, W, channels)`` in, softmax
    probabilities ``(B, D, H, W, labels)`` out. Four 2x poolings mean D, H and W must be
    divisible by 16. Layer names are ``<prefix>_...`` and match the source graph
    (``unet`` segmentation, ``unet_parc`` parcellation, ``l2l`` denoiser, ``unet2``
    robust second stage). ``features`` is the first level's width and doubles per level;
    ``skip_n_concatenations`` omits the skip connection of that many final decoder
    levels (2 for the robust denoiser).
    """

    def __init__(
        self,
        channels: int,
        labels: int,
        prefix: str,
        *,
        features: int = 24,
        kernel_size: int = 3,
        skip_n_concatenations: int = 0,
        accuracy_ops: CompensatedFloat32Operators | None = None,
        packed_cache: PackedWeightCache | None = None,
        fp16_conv3d: bool = False,
    ) -> None:
        """Construct the source five-level encoder and decoder for the requested labels."""
        super().__init__(
            accuracy_ops=accuracy_ops,
            packed_cache=packed_cache,
            fp16_conv3d=fp16_conv3d,
        )
        if features < 1 or kernel_size not in (3, 5) or skip_n_concatenations not in range(5):
            raise ModelExecutionError("Invalid SynthSeg U-Net architecture")
        self.prefix = prefix
        self.skip_n_concatenations = skip_n_concatenations
        # Input slices beyond a depth slab that its two stacked convolutions read.
        self._slab_halo = 2 * (kernel_size // 2)
        for level in range(5):
            width = features * 2**level
            self.conv(f"{prefix}_conv_downarm_{level}_0", channels, width, kernel_size)
            self.conv(f"{prefix}_conv_downarm_{level}_1", width, width, kernel_size)
            self.norm(f"{prefix}_bn_down_{level}", width)
            channels = width
        for level in range(4):
            width = features * 2 ** (3 - level)
            incoming = channels + width if level < 4 - skip_n_concatenations else channels
            self.conv(f"{prefix}_conv_uparm_{level + 5}_0", incoming, width, kernel_size)
            self.conv(f"{prefix}_conv_uparm_{level + 5}_1", width, width, kernel_size)
            self.norm(f"{prefix}_bn_up_{level}", width)
            channels = width
        self.conv(f"{prefix}_likelihood", channels, labels, 1)
        self.pool = nn.MaxPool3d(2, stride=2)

    def probability_slab(self, features: NativeArray, start: int, stop: int) -> NativeArray:
        """Turn decoder ``features[:, start:stop]`` slices into label probabilities."""
        likelihood = self.layer(f"{self.prefix}_likelihood")
        return self._probabilities(likelihood(features[:, start:stop]))

    def __call__(self, x: NativeArray, *, bounded: bool = False) -> NativeArray:
        """Return per-voxel label probabilities.

        ``bounded`` evaluates the network level by level and turns the last
        feature map into probabilities one depth slab at a time, written into
        one output array, so the full logits never sit beside the full
        probabilities; see ``SynthSegModel.predict``.
        """
        if not bounded:
            return self._probabilities(self.logits(x))
        depth = int(x.shape[1])
        probabilities: NativeArray | None = None
        for start, features in self.feature_slabs(x, bounded=True):
            features = _evaluate(features)
            length = int(features.shape[1])
            for lo in range(0, length, _PROBABILITY_SLAB):
                part = self.probability_slab(features, lo, min(lo + _PROBABILITY_SLAB, length))
                probabilities = _with_slab(probabilities, part, start + lo, depth)
                _finish_slab(probabilities)
                del part
            del features
        return cast("NativeArray", probabilities)

    def _probabilities(self, logits: NativeArray) -> NativeArray:
        """Apply the selected standard or compensated softmax over labels."""
        return (
            mx.softmax(logits, axis=-1)
            if self._accuracy_ops is None
            else self._accuracy_ops.softmax_last(logits)
        )

    def _elu(self, values: NativeArray) -> NativeArray:
        """Apply the selected standard or compensated ELU operation."""
        if self._accuracy_ops is not None:
            return self._accuracy_ops.elu(values)
        out_dtype = values.dtype
        return _elu_kernel()(
            inputs=[values, _u32(values.size)],
            template=[("OT", out_dtype)],
            grid=(((values.size + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[values.shape],
            output_dtypes=[out_dtype],
            stream=mx.gpu,
        )[0]

    def _elu_bn(self, values: NativeArray, norm_name: str) -> NativeArray:
        """Apply ELU followed by BatchNorm3d, fused on Metal when non-compensated."""
        norm = cast(BatchNorm3d, self.layer(norm_name))
        if self._accuracy_ops is not None:
            return norm(self._accuracy_ops.elu(values))
        out_dtype = values.dtype
        dims = _u32(values.size, int(values.shape[-1]))
        return _elu_bn_kernel()(
            inputs=[values, norm.running_mean, norm.inv_std_weight(), norm.bias, dims],
            template=[("OT", out_dtype)],
            grid=(((values.size + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[values.shape],
            output_dtypes=[out_dtype],
            stream=mx.gpu,
        )[0]

    def _elu_bn_split(self, values: NativeArray, norm_name: str) -> tuple[NativeArray, NativeArray]:
        """Return ``(elu(values), bn(elu(values)))`` in one Metal pass."""
        norm = cast(BatchNorm3d, self.layer(norm_name))
        if self._accuracy_ops is not None:
            skip = self._accuracy_ops.elu(values)
            return skip, norm(skip)
        out_dtype = values.dtype
        dims = _u32(values.size, int(values.shape[-1]))
        skip, out = _elu_bn_split_kernel()(
            inputs=[values, norm.running_mean, norm.inv_std_weight(), norm.bias, dims],
            template=[("OT", out_dtype)],
            grid=(((values.size + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[values.shape, values.shape],
            output_dtypes=[out_dtype, out_dtype],
            stream=mx.gpu,
        )
        return skip, out

    def logits(self, x: NativeArray, *, bounded: bool = False) -> NativeArray:
        """Return the released likelihood layer before the probability softmax.

        ``bounded`` evaluates each encoder and decoder level before the next is
        built; see ``SynthSegModel.predict``.
        """
        return self.layer(f"{self.prefix}_likelihood")(self.features(x, bounded=bounded))

    def features(self, x: NativeArray, *, bounded: bool = False) -> NativeArray:
        """Return the last decoder level's float32 activations."""
        depth = int(x.shape[1])
        slabs = self.feature_slabs(x, bounded=bounded)
        del x
        if not bounded or depth <= _LEVEL_SLAB:
            return next(slabs)[1]
        features: NativeArray | None = None
        for start, part in slabs:
            features = _with_slab(features, part, start, depth)
            _finish_slab(features)
        return cast("NativeArray", features)

    def feature_slabs(
        self, x: NativeArray, *, bounded: bool,
    ) -> Iterator[tuple[int, NativeArray]]:
        """Yield final decoder activations and their depth offsets."""
        settle = _evaluate if bounded else _defer
        if self._fp16_conv3d and self._accuracy_ops is None:
            x = x.astype(mx.float16)
        skips: list[NativeArray] = []
        # The two full-resolution levels hold the largest tensors, so the bounded
        # predictor computes them one depth slab at a time.
        slabbed = bounded and int(x.shape[1]) > _LEVEL_SLAB
        for level in range(5):
            if slabbed and level == 0:
                x, skip = self._first_level_slabs(x)
                skips.append(skip)
                del skip
                continue
            direct = bounded and level == 1
            x = self._elu(self._convolve(f"{self.prefix}_conv_downarm_{level}_0", x, direct=direct))
            # Finish the two largest unslabbed convolutions separately so
            # their activations do not stay live through skip normalization.
            if slabbed and level == 1:
                mx.eval(x)
            conv1 = self._convolve(f"{self.prefix}_conv_downarm_{level}_1", x, direct=direct)
            if slabbed and level == 1:
                del x
                mx.eval(conv1)
            # The source stores skip tensors before batch normalization.
            if level < 4:
                skip, x = self._elu_bn_split(conv1, f"{self.prefix}_bn_down_{level}")
                skips.append(skip)
                x = self.pool(x)
                if bounded:
                    mx.eval(x, skip)
                del skip
            else:
                x = self._elu_bn(conv1, f"{self.prefix}_bn_down_{level}")
            del conv1
        for level in range(4):
            skip = skips.pop()
            if level >= 4 - self.skip_n_concatenations:
                skip = None
            # A skip of another depth takes the whole-volume path, which rejects it.
            if slabbed and level == 3 and (skip is None or skip.shape[1] == 2 * x.shape[1]):
                yield from self._last_level_slabs(x, skip)
                return
            conv0 = self.layer(f"{self.prefix}_conv_uparm_{level + 5}_0")
            if isinstance(conv0, FastConv3d):
                x = settle(self._elu(
                    self._direct_convolution(conv0, x, skip)
                    if bounded and level == 2 and skip is not None
                    else conv0.upsample_concat_call(x, skip)
                ))
                del skip
            else:
                x = settle(repeat_upsample(x, skip))
                # Release the skip once it is concatenated.
                del skip
                x = self._elu(conv0(x))
            x = settle(
                self._elu_bn(
                    self._convolve(
                        f"{self.prefix}_conv_uparm_{level + 5}_1", x, direct=bounded and level == 2,
                    ),
                    f"{self.prefix}_bn_up_{level}",
                )
            )
        yield 0, x if x.dtype == mx.float32 else x.astype(mx.float32)

    def _first_level_slabs(self, x: NativeArray) -> tuple[NativeArray, NativeArray]:
        """Run encoder level 0 in depth slabs; return ``(pooled, skip)``, evaluated.

        Each slab is convolved with the neighboring slices its two convolutions
        read, and only the slab's own slices are kept, so every voxel sees the
        same inputs as in the whole-volume convolutions.
        """
        conv0 = self.layer(f"{self.prefix}_conv_downarm_0_0")
        conv1 = self.layer(f"{self.prefix}_conv_downarm_0_1")
        depth = int(x.shape[1])
        skip: NativeArray | None = None
        pooled: NativeArray | None = None
        for start, stop, lo, hi in _depth_slabs(depth, self._slab_halo):
            part = self._elu(conv0(x[:, lo:hi]))
            keep = slice(start - lo, stop - lo)
            activated, normalized = self._elu_bn_split(
                self._direct_convolution(conv1, part, keep=keep), f"{self.prefix}_bn_down_0",
            )
            skip = _with_slab(skip, activated, start, depth)
            pooled = _with_slab(pooled, self.pool(normalized), start // 2, depth // 2)
            _finish_slab(skip, pooled)
        return cast("NativeArray", pooled), cast("NativeArray", skip)

    def _last_level_slabs(
        self, x: NativeArray, skip: NativeArray | None,
    ) -> Iterator[tuple[int, NativeArray]]:
        """Run the full-resolution decoder level in depth slabs and yield float32 views.

        The upsampled input and its skip are read directly where possible or
        concatenated one slab at a time.
        """
        conv0 = self.layer(f"{self.prefix}_conv_uparm_8_0")
        conv1 = self.layer(f"{self.prefix}_conv_uparm_8_1")
        depth = 2 * int(x.shape[1])
        for start, stop, lo, hi in _depth_slabs(depth, self._slab_halo):
            x_slab = x[:, lo // 2 : hi // 2]
            skip_slab = None if skip is None else skip[:, lo:hi]
            if skip_slab is not None:
                # The second convolution reads just one kernel radius on each side.
                radius = self._slab_halo // 2
                first = max(lo, start - radius)
                keep = slice(first - lo, stop + radius - lo)
                part = self._elu(self._direct_convolution(conv0, x_slab, skip_slab, keep=keep))
                lo = first
            elif isinstance(conv0, FastConv3d):
                part = self._elu(conv0.upsample_concat_call(x_slab, skip_slab))
            else:
                part = self._elu(conv0(repeat_upsample(x_slab, skip_slab)))
            keep = slice(start - lo, stop - lo)
            part = self._elu_bn(
                self._direct_convolution(conv1, part, keep=keep), f"{self.prefix}_bn_up_3",
            )
            if part.dtype != mx.float32:
                part = part.astype(mx.float32)
            yield start, part


class RobustSegmentation(nn.Module):
    """Upstream S1 -> hard groups -> D -> hard groups plus image -> S2 cascade.

    S1 and the denoiser D work on ``groups`` coarse tissue classes; each transition is an
    argmax followed by one-hot encoding. The output is the final U-Net's probabilities
    ``(B, D, H, W, labels)``.
    """

    def __init__(
        self,
        groups: int,
        labels: int,
        *,
        features: int = 24,
        denoiser_features: int = 16,
        packed_cache: PackedWeightCache | None = None,
        fp16_conv3d: bool = False,
    ) -> None:
        """Construct the coarse, denoiser, and fine segmentation networks."""
        super().__init__()
        self.groups = groups
        self.coarse = UNet(
            1,
            groups,
            "unet",
            features=features,
            packed_cache=packed_cache,
            fp16_conv3d=fp16_conv3d,
        )
        self.denoiser = UNet(
            groups,
            groups,
            "l2l",
            features=denoiser_features,
            kernel_size=5,
            skip_n_concatenations=2,
        )
        channels = 1 + (groups - 1 if groups <= 2 else groups)
        self.fine = UNet(
            channels,
            labels,
            "unet2",
            features=features,
            packed_cache=packed_cache,
            fp16_conv3d=fp16_conv3d,
        )

    def hard_groups(self, probabilities: NativeArray) -> NativeArray:
        """Argmax over the last axis, one-hot encoded back to ``groups`` float32 channels."""

        indices = posterior_indices(probabilities)
        return (indices[..., None] == mx.arange(self.groups)).astype(mx.float32)

    def __call__(self, image: NativeArray, *, bounded: bool = False) -> NativeArray:
        """Run the cascade on an image ``(B, D, H, W, 1)`` and return label probabilities."""
        groups = self.hard_groups(self.coarse(image, bounded=bounded))
        groups = self.hard_groups(self.denoiser(groups, bounded=bounded))
        if self.groups <= 2:
            groups = groups[..., 1:]
        return self.fine(mx.concatenate([image, groups], axis=-1), bounded=bounded)


# QC has one active input class per voxel. Reading indices once per voxel across
# all O output channels avoids O-way redundant global loads.
@lru_cache(maxsize=1)
def _qc_class_convolution() -> MetalKernel:
    return mx.fast.metal_kernel(
        name="synthseg_qc_class_convolution_v2",
        input_names=["indices", "weights", "bias"],
        output_names=["out"],
        source="""
uint w=thread_position_in_grid.x;
if (w>=W) return;
uint row=thread_position_in_grid.y;
uint batch=thread_position_in_grid.z;
int d=row/H,h=row%H;
ulong base=ulong(batch)*D*H*W;
float acc[O];
for (uint co=0;co<O;++co) acc[co]=0.f;
#pragma unroll
for (int kd=0;kd<5;kd++) {
    int zd=d+kd-2;
    if (zd<0||zd>=D) continue;
    #pragma unroll
    for (int kh=0;kh<5;kh++) {
        int yh=h+kh-2;
        if (yh<0||yh>=H) continue;
        #pragma unroll
        for (int kw=0;kw<5;kw++) {
            int xw=w+kw-2;
            if (xw<0||xw>=W) continue;
            int label=indices[base+(ulong(zd)*H+yh)*W+xw];
            if(label>=0&&label<C) {
                const device float* wp=weights+(((kd*5+kh)*5+kw)*C+label)*O;
                for (uint co=0;co<O;++co) acc[co]=fma(1.f,wp[co],acc[co]);
            }
        }
    }
}
ulong out_base=(base+ulong(row)*W+w)*O;
for (uint co=0;co<O;++co) {
    float v=acc[co]+bias[co];
    out[out_base+co]=RELU?(isnan(v)?v:max(v,0.f)):v;
}
""",
        compile_options={"math_mode": "safe"},
    )


# Keep each FP32 normalization rounding step; volatile products prevent FMA
# contraction. Evaluate all eight source pool values, including negative gamma.
@lru_cache(maxsize=1)
def _qc_residual_pool() -> MetalKernel:
    return mx.fast.metal_kernel(
        name="synthseg_qc_residual_norm_pool",
        input_names=["x", "residual", "mean", "scale", "weight", "bias"],
        output_names=["out"],
        source="""
uint wc=thread_position_in_grid.x;
if (wc>=(W/2)*C) return;
uint row=thread_position_in_grid.y;
uint batch=thread_position_in_grid.z;
int d=row/(H/2),h=row%(H/2),w=wc/C;
uint channel=wc%C;
ulong base=ulong(batch)*D*H*W*C;
float pooled=-INFINITY;
#pragma unroll
for(int kd=0;kd<2;kd++) {
    #pragma unroll
    for(int kh=0;kh<2;kh++) {
        #pragma unroll
        for(int kw=0;kw<2;kw++) {
            ulong offset=base+((ulong(2*d+kd)*H+2*h+kh)*W+2*w+kw)*C+channel;
            float value=x[offset]+residual[offset];
            value=isnan(value)?value:max(value,0.f);
            volatile float scaled=(value-mean[channel])*scale[channel];
            volatile float weighted=scaled*weight[channel];
            value=weighted+bias[channel];
            pooled=(isnan(pooled)||isnan(value))?NAN:max(pooled,value);
        }
    }
}
ulong output=(((ulong(batch)*(D/2)+d)*(H/2)+h)*(W/2)+w)*C+channel;
out[output]=pooled;
""",
        compile_options={"math_mode": "safe"},
    )


class QCNet(CheckpointLayers):
    """The source residual QC encoder and global regional-score head.

    Input is a one-hot QC class map ``(B, D, H, W, labels)`` (or, via ``score_indices``,
    its int32 class indices); output is one non-negative score per class ``(B, labels)``,
    the spatial mean of the final activations. ``qc_scores`` later drops the background
    entry and clips to [0, 1].
    """

    def __init__(self, labels: int, *, features: int = 24) -> None:
        """Construct the residual quality-control encoder and scoring layers."""
        super().__init__()
        self._class_weight_cache: dict[str, tuple[NativeArray, NativeArray]] = {}
        channels = labels
        for level in range(4):
            width = features * 2**level
            self.conv(f"qc_conv_downarm_{level}_0", channels, width, 5)
            self.conv(f"qc_conv_downarm_{level}_1", width, width, 5)
            self.conv(f"qc_expand_down_merge_{level}", channels, width, 5)
            self.norm(f"qc_bn_down_{level}", width)
            channels = width
        self.conv("qc_final_conv_0", channels, labels, 5)
        self.conv("qc_final_conv_1", labels, labels, 5)
        self.pool = nn.MaxPool3d(2, stride=2)

    def _norm_pool(self, x: NativeArray, residual: NativeArray, level: int) -> NativeArray:
        # ReLU(x + residual) -> frozen batch norm -> 2x2x2 max pool, fused on Metal when
        # the operands are same-shaped float32 NDHWC tensors.
        """Apply residual addition, activation, normalization, and pooling."""
        norm = cast(BatchNorm3d, self.layer(f"qc_bn_down_{level}"))
        stats = (norm.running_mean, norm.running_var, norm.weight, norm.bias)
        channels = x.shape[-1]
        # The fused kernel requires matching FP32 volumes and channel vectors.
        # Retain native broadcasting and empty-pool behavior for other layer states.
        if (
            x.shape != residual.shape
            or min(x.shape[1:4]) < 2
            or x.dtype != mx.float32
            or residual.dtype != mx.float32
            or any(value.shape != (channels,) or value.dtype != mx.float32 for value in stats)
        ):
            return self.pool(norm(nn.relu(x + residual)))
        batch, depth, height, width, _ = x.shape
        return _qc_residual_pool()(
            inputs=[
                x,
                residual,
                norm.running_mean,
                mx.rsqrt(norm.running_var + norm.eps),
                norm.weight,
                norm.bias,
            ],
            template=list(dict(D=depth, H=height, W=width, C=channels).items()),
            grid=(
                (((width // 2 * channels + 255) // 256) * 256),
                depth // 2 * (height // 2),
                batch,
            ),
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, depth // 2, height // 2, width // 2, channels)],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]

    def _finish_block(
        self, x: NativeArray, residual: NativeArray, level: int, *, bounded: bool = False
    ) -> NativeArray:
        """Finish a QC block with its second convolution and residual pooling."""
        # At full resolution, finish the main convolution before allocating the
        # residual branch, then finish pooling before evaluating lower levels.
        settle = _evaluate if bounded and level == 0 else _defer
        x = settle(self._convolve(f"qc_conv_downarm_{level}_1", x, direct=bounded and level <= 1))
        return settle(self._norm_pool(x, residual, level))

    def _forward(self, x: NativeArray, start: int, *, bounded: bool = False) -> NativeArray:
        """Run remaining QC blocks and average regional scores spatially."""
        for level in range(start, 4):
            direct = bounded and level == 1
            residual = nn.relu(self._convolve(f"qc_expand_down_merge_{level}", x, direct=direct))
            x = nn.relu(self._convolve(f"qc_conv_downarm_{level}_0", x, direct=direct))
            x = self._finish_block(x, residual, level, bounded=bounded)
        x = nn.relu(self.layer("qc_final_conv_0")(x))
        x = nn.relu(self.layer("qc_final_conv_1")(x))
        return x.mean(axis=(1, 2, 3))

    def __call__(self, x: NativeArray) -> NativeArray:
        """Run quality scoring on a channels-last one-hot class map."""
        return self._forward(x, 0)

    def release_cache(self) -> None:
        """Also drop the transposed class-convolution weights."""
        super().release_cache()
        self._class_weight_cache.clear()

    def _class_convolve(
        self, name: str, indices: NativeArray, *, relu: bool = False
    ) -> NativeArray:
        # Same result as convolving the one-hot encoding of ``indices`` (NDHW int32) with
        # layer ``name``; indices outside [0, C) contribute nothing, as an all-zero one-hot.
        """Convolve integer class indices without materializing a one-hot volume."""
        layer = cast("NativeConv3d", self.layer(name))
        batch, depth, height, width = indices.shape
        channels, outputs = int(layer.weight.shape[-1]), int(layer.weight.shape[0])
        cached = self._class_weight_cache.get(name)
        if cached is not None and cached[0] is layer.weight:
            weights = cached[1]
        else:
            weights = mx.contiguous(mx.transpose(layer.weight, (1, 2, 3, 4, 0)))
            self._class_weight_cache[name] = (layer.weight, weights)
        return _qc_class_convolution()(
            inputs=[indices, weights, layer.bias],
            template=list(
                dict(D=depth, H=height, W=width, C=channels, O=outputs, RELU=relu).items()
            ),
            grid=((((width + 255) // 256) * 256), depth * height, batch),
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, depth, height, width, outputs)],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]

    def score_indices(self, indices: NativeArray, *, bounded: bool = False) -> NativeArray:
        """Score an int32 NDHW class map, evaluating the first block early if bounded."""
        if indices.ndim != 4 or indices.dtype != mx.int32:
            raise ModelExecutionError("SynthSeg QC class indices require int32 NDHW tensors")
        channels = cast("NativeConv3d", self.layer("qc_conv_downarm_0_0")).weight.shape[-1]
        # Above 16 classes, conv3d visits channel blocks before spatial taps.
        # Preserve that accumulation order through the existing array interface.
        if channels > 16:
            one_hot = (indices[..., None] == mx.arange(channels, dtype=mx.int32)).astype(mx.float32)
            return self._forward(one_hot, 0, bounded=bounded)
        residual = self._class_convolve("qc_expand_down_merge_0", indices, relu=True)
        # Hand off the first full-size feature map without retaining it
        # through the second convolution and residual pooling.
        pooled = self._finish_block(
            self._class_convolve("qc_conv_downarm_0_0", indices, relu=True),
            residual, 0, bounded=bounded,
        )
        return self._forward(pooled, 1, bounded=bounded)


def crop_for_qc(indices: NativeArray, target: int = 224) -> NativeArray:
    """Replicate the source QC crop while keeping label-map math in MLX.

    ``indices`` is one integer map ``(D, H, W)``. The bounding box of the voxels that
    are neither 0 nor 24 is centered in a ``target``-sided cube; the cube is padded
    with 0 wherever it extends past the volume. With no such voxels, the first
    ``min(size, target)`` voxels of each axis form the box. The value 24 is excluded
    exactly as in the recorded upstream ``MakeShape`` reference.

    Raises:
        ModelExecutionError: If ``indices`` is not three-dimensional.
    """

    if indices.ndim != 3:
        raise ModelExecutionError("SynthSeg QC expects one 3D segmentation-index map")
    mask = (indices != 0) & (indices != 24)
    # Keep the dynamically determined crop bounds as MLX scalars.  ``take``
    # with clamped coordinates and a native validity mask expresses every
    # centered crop (including one extending past an edge) without moving
    # bounds or label-map operations back to the host, or materializing a
    # padded full volume.
    result = indices
    for axis, size in enumerate(indices.shape):
        other_axes = tuple(index for index in range(3) if index != axis)
        occupied = mx.any(mask, axis=other_axes)
        occupied_int = occupied.astype(mx.int32)
        has_region = mx.any(occupied)
        low = mx.where(
            has_region,
            mx.argmax(occupied_int).astype(mx.int32),
            mx.array(0, dtype=mx.int32),
        )
        high = mx.where(
            has_region,
            mx.array(size, dtype=mx.int32) - mx.argmax(mx.flip(occupied_int, axis=0)),
            mx.array(min(size, target), dtype=mx.int32),
        )
        delta = mx.array(target, dtype=mx.int32) - (high - low)
        low = low - mx.ceil(delta.astype(mx.float32) / 2).astype(mx.int32)
        coordinates = low + mx.arange(target, dtype=mx.int32)
        valid = (coordinates >= 0) & (coordinates < size)
        result = mx.take(result, mx.clip(coordinates, 0, size - 1), axis=axis)
        valid_shape = [1, 1, 1]
        valid_shape[axis] = target
        result = mx.where(mx.reshape(valid, valid_shape), result, 0)
    return result


def _gaussian_weight(sigma: float, *, accurate: bool = False) -> NativeArray:
    """Normalized 3-D Gaussian kernel ``(K, K, K)`` with ``K >= 3`` when ``sigma > 0``.

    Uses ``K = max(3, 2 * (ceil(2.5 * sigma) // 2) + 1)``. ``sigma`` is in voxels; 0
    gives a 1x1x1 identity kernel. ``accurate`` builds the coefficients in float64
    and rounds once to float32, for ``compensated-fp32`` precision.
    """
    if not math.isfinite(sigma) or sigma < 0:
        raise ModelExecutionError("SynthSeg Gaussian smoothing sigma must be finite and >= 0")
    if sigma == 0:
        return mx.ones((1, 1, 1), dtype=mx.float32)
    width = max(3, int(math.ceil(2.5 * sigma) / 2) * 2 + 1)
    if accurate:
        # Fixed coefficients use the source's double formula and one FP32 rounding.
        # Learned inference still executes entirely on Metal.
        coordinates = np.arange(width, dtype=np.float64) - (width - 1) / 2
        difference = np.stack(
            np.meshgrid(coordinates, coordinates, coordinates, indexing="ij"), axis=-1
        )
        scale = sigma if sigma else 1.0
        norms = -(difference**2) / (2 * scale**2) - np.log(np.sqrt(2 * np.pi) * scale)
        values = np.exp(norms.sum(axis=-1))
        values /= values.sum()
        return mx.array(values.astype(np.float32))
    coordinates = mx.arange(width, dtype=mx.float32) - (width - 1) / 2
    scale = sigma if sigma else 1.0
    squared = coordinates**2
    log_kernel = -(squared[:, None, None] + squared[None, :, None] + squared[None, None, :]) / (
        2 * scale**2
    )
    kernel = mx.exp(log_kernel)
    return kernel / kernel.sum()


# Visit the same spatial taps as conv3d, omitting its zero cross-channel weights.
# Explicit fma preserves the float32 accumulation order without separable passes.
@lru_cache(maxsize=1)
def _gaussian_blur() -> MetalKernel:
    return mx.fast.metal_kernel(
        name="synthseg_channelwise_gaussian",
        input_names=["x", "weights"],
        output_names=["out"],
        source="""
uint wc = thread_position_in_grid.x;
if (wc >= W * C) return;
uint row = thread_position_in_grid.y;
uint batch = thread_position_in_grid.z;
int d = row / H, h = row % H, w = wc / C;
uint channel = wc % C;
ulong base = ulong(batch) * D * H * W * C;
float value = 0.0f;
#pragma unroll
for (int kd = 0; kd < K; ++kd) {
    int zd = d + kd - K / 2;
    if (zd < 0 || zd >= D) continue;
    #pragma unroll
    for (int kh = 0; kh < K; ++kh) {
        int yh = h + kh - K / 2;
        if (yh < 0 || yh >= H) continue;
        #pragma unroll
        for (int kw = 0; kw < K; ++kw) {
            int xw = w + kw - K / 2;
            if (xw < 0 || xw >= W) continue;
            ulong offset = base + ((ulong(zd) * H + yh) * W + xw) * C + channel;
            value = fma(x[offset], weights[(kd * K + kh) * K + kw], value);
        }
    }
}
out[base + ulong(row) * W * C + wc] = value;
""",
        compile_options={"math_mode": "safe"},
    )


class SynthSegModel(nn.Module):
    """Segmentation, cortical parcellation, and QC in one MLX-native graph.

    Takes a preprocessed float32 volume ``(B, D, H, W, 1)`` in RAS axis order and returns
    ``(segmentation, parcellation, qc)``: label posteriors ``(B, D, H, W, n_seg)``,
    parcellation posteriors ``(B, D, H, W, n_parc)`` and raw QC scores ``(B, n_qc)``.
    ``labels_segmentation`` and ``labels_parcellation`` are sorted unique label values.
    ``labels_qc`` maps each segmentation channel to a QC class index; its unique
    indices must be contiguous starting at zero. ``flip_indices`` (required unless
    fast) maps each segmentation channel to its left/right counterpart. ``sigma`` is
    the Gaussian smoothing (voxels) used in the segmentation path; the robust path
    returns its unsmoothed prediction. ``qc_shape`` is the QC crop size in voxels.
    With ``parc=False``, no parcellation network is constructed or loaded and its
    output is ``None``; segmentation and QC retain the same arithmetic.
    """

    def __init__(
        self,
        labels_segmentation: IndexArray,
        labels_parcellation: IndexArray,
        labels_qc: IndexArray,
        flip_indices: IndexArray | None,
        *,
        sigma: float = 0.5,
        qc_shape: int = 224,
        robust: bool = False,
        fast: bool = False,
        v1: bool = False,
        parc: bool = True,
        labels_denoiser: IndexArray | None = None,
        features: int = 24,
        denoiser_features: int = 16,
        precision: Precision = "source-fp32",
    ) -> None:
        """Construct the selected segmentation, parcellation, and QC graphs."""
        super().__init__()
        _require_metal()
        if not np.array_equal(np.unique(labels_qc), np.arange(len(np.unique(labels_qc)))):
            raise ModelExecutionError("SynthSeg MLX requires contiguous QC class indices")
        self.variant = parse_variant(robust=robust, fast=fast, v1=v1)
        if precision not in {"source-fp32", "compensated-fp32", "fast-fp16"}:
            raise ModelExecutionError(f"Unknown SynthSeg precision {precision!r}")
        if precision == "compensated-fp32" and self.variant is not SynthSegVariant.STANDARD:
            raise ModelExecutionError("Compensated SynthSeg supports the standard 2.0 graph")
        self.precision = precision
        self._accuracy_ops: CompensatedFloat32Operators | None = None
        if precision == "compensated-fp32":
            from medmlx_core.compensated import CompensatedFloat32Operators as AccuracyOperators

            self._accuracy_ops = AccuracyOperators(mx, 1, 1e-3)
        self._packed_cache = PackedWeightCache()
        fp16_conv3d = precision == "fast-fp16"
        if self.variant.robust:
            if labels_denoiser is None or not labels_denoiser.size:
                raise ModelExecutionError("SynthSeg robust requires explicit denoiser labels")
            self.segmentation = RobustSegmentation(
                len(np.unique(labels_denoiser)),
                len(labels_segmentation),
                features=features,
                denoiser_features=denoiser_features,
                packed_cache=self._packed_cache,
                fp16_conv3d=fp16_conv3d,
            )
        else:
            self.segmentation = UNet(
                1,
                len(labels_segmentation),
                "unet",
                features=features,
                accuracy_ops=self._accuracy_ops,
                packed_cache=self._packed_cache,
                fp16_conv3d=fp16_conv3d,
            )
        self.parcellation = (
            UNet(
                3,
                len(labels_parcellation),
                "unet_parc",
                features=features,
                accuracy_ops=self._accuracy_ops,
                packed_cache=self._packed_cache,
                fp16_conv3d=fp16_conv3d,
            )
            if parc
            else None
        )
        self.qc = QCNet(len(np.unique(labels_qc)), features=features)
        if not self.variant.fast and flip_indices is None:
            raise ModelExecutionError("SynthSeg standard/v1 requires left-right flip indices")
        self.flip_indices = (
            None
            if self.variant.fast
            else mx.array(cast(IndexArray, flip_indices).astype(np.int32, copy=False))
        )
        self.cortex_labels = mx.array(
            ((labels_segmentation == 3) | (labels_segmentation == 42)).astype(np.bool_)
        )
        self.qc_labels = mx.array(labels_qc.astype(np.int32, copy=False))
        self.qc_classes = len(np.unique(labels_qc))
        self.sigma = sigma
        self.qc_shape = qc_shape
        self.segmentation_kernel = _gaussian_weight(sigma, accurate=self._accuracy_ops is not None)
        self.parcellation_kernel = _gaussian_weight(0.5, accurate=self._accuracy_ops is not None)
        self.eval()

    @classmethod
    def from_safetensors(
        cls,
        path_segmentation: str | Path,
        labels_segmentation: IndexArray,
        path_parcellation: str | Path | None,
        labels_parcellation: IndexArray,
        path_qc: str | Path,
        labels_qc: IndexArray,
        flip_indices: IndexArray | None,
        *,
        sigma: float = 0.5,
        qc_shape: int = 224,
        robust: bool = False,
        fast: bool = False,
        v1: bool = False,
        parc: bool = True,
        labels_denoiser: IndexArray | None = None,
        features: int = 24,
        denoiser_features: int = 16,
        precision: Precision = "source-fp32",
    ) -> SynthSegModel:
        """Load native safetensors; parcellation is optional when ``parc=False``."""

        model = cls(
            labels_segmentation,
            labels_parcellation,
            labels_qc,
            flip_indices,
            sigma=sigma,
            qc_shape=qc_shape,
            robust=robust,
            fast=fast,
            v1=v1,
            parc=parc,
            labels_denoiser=labels_denoiser,
            features=features,
            denoiser_features=denoiser_features,
            precision=precision,
        )
        model.load_safetensors(path_segmentation, path_parcellation, path_qc)
        return model

    def load_safetensors(
        self,
        path_segmentation: str | Path,
        path_parcellation: str | Path | None,
        path_qc: str | Path,
    ) -> None:
        """Load the enabled native networks from finite float32 safetensors files."""
        load_safetensors(self.segmentation, path_segmentation)
        if self.parcellation is not None:
            if path_parcellation is None:
                raise ModelExecutionError("SynthSeg parcellation requires its checkpoint")
            load_safetensors(self.parcellation, path_parcellation)
        load_safetensors(self.qc, path_qc)
        self.eval()
        mx.eval(self.parameters())

    def blur(self, x: NativeArray, *, parcellation: bool = False) -> NativeArray:
        """Smooth each channel of ``x`` ``(B, D, H, W, C)`` with the 3-D Gaussian kernel.

        Uses the segmentation kernel, or the fixed sigma-0.5 parcellation kernel when
        ``parcellation`` is set. Borders are zero-padded. Returns ``x`` unchanged when the
        segmentation sigma is 0.
        """
        if not parcellation and not self.sigma:
            return x
        kernel = self.parcellation_kernel if parcellation else self.segmentation_kernel
        if self._accuracy_ops is not None:
            return self._accuracy_ops.gaussian_ndhwc(x, kernel)
        batch, depth, height, width, channels = x.shape
        return _gaussian_blur()(
            inputs=[x, kernel],
            template=list(dict(D=depth, H=height, W=width, C=channels, K=kernel.shape[0]).items()),
            grid=(((width * channels + 255) // 256) * 256, depth * height, batch),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]

    def __call__(self, image: NativeArray) -> tuple[NativeArray, NativeArray | None, NativeArray]:
        """Build the lazy segmentation, parcellation and QC graph without evaluating it."""

        return self._forward(image, bounded=False)

    def predict(self, image: NativeArray) -> tuple[NativeArray, NativeArray | None, NativeArray]:
        """Evaluate the same graph one stage at a time and return evaluated outputs.

        Metal can keep an evaluation's temporary buffers until its command buffer
        completes, so evaluating the whole graph at once held every layer's
        temporaries together: over 30 GB on a 256x256x192 brain MR, against
        21 GB with one network per evaluation. Evaluating each U-Net level
        before building the next, and computing the two full-resolution levels
        and the label probabilities one depth slab at a time, keeps the peak
        near a network's probabilities plus one full-resolution feature map.
        Each slab is convolved with the neighboring slices it reads, so results
        are bitwise identical to evaluating ``__call__``.

        MLX's free-buffer cache is capped at 512 MiB (or ``MEDMLX_MLX_CACHE_LIMIT_MB``)
        while predicting, a stricter caller limit is kept, and the caller's
        limit is restored afterwards. Staged evaluation frees buffers of many
        sizes that are rarely reused, and the default limit (the memory limit)
        let the cache grow past the working set: on the same input the cache
        passed 24 GB before the run finished, while a small limit kept the
        live peak unchanged and held less cached memory.
        """

        previous = apply_predict_cache_limit(mx)
        try:
            outputs = self._forward(image, bounded=True)
            mx.eval(*(value for value in outputs if value is not None))
            return outputs
        finally:
            if previous is not None:
                mx.set_cache_limit(previous)

    def _blur_slabbed(self, x: NativeArray, *, parcellation: bool = False) -> NativeArray:
        """Depth-slabbed counterpart of ``blur`` matching border zero-padding bitwise."""
        if (not parcellation and not self.sigma) or self._accuracy_ops is not None:
            return self.blur(x, parcellation=parcellation)
        kernel = self.parcellation_kernel if parcellation else self.segmentation_kernel
        radius = int(kernel.shape[0]) // 2
        batch, depth, height, width, channels = x.shape
        if depth <= _BLUR_SLAB:
            return _evaluate(self.blur(x, parcellation=parcellation))
        k_size = int(kernel.shape[0])
        blurred: NativeArray | None = None
        for start in range(0, depth, _BLUR_SLAB):
            stop = min(start + _BLUR_SLAB, depth)
            lo = max(0, start - radius)
            hi = min(depth, stop + radius)
            slab_d = hi - lo
            part = _gaussian_blur()(
                inputs=[x[:, lo:hi], kernel],
                template=list(dict(D=slab_d, H=height, W=width, C=channels, K=k_size).items()),
                grid=(((width * channels + 255) // 256) * 256, slab_d * height, batch),
                threadgroup=(256, 1, 1),
                output_shapes=[(batch, slab_d, height, width, channels)],
                output_dtypes=[mx.float32],
                stream=mx.gpu,
            )[0][:, start - lo : stop - lo]
            blurred = _with_slab(blurred, part, start, depth)
            _finish_slab(blurred)
        return cast("NativeArray", blurred)

    def release_weight_caches(self) -> None:
        """Drop weight copies that layers pack, cast or transpose on first use.

        The next prediction rebuilds them. A model kept loaded across images calls
        this after each one, so each image peaks as on a freshly loaded model.
        """
        segmentation = self.segmentation
        networks: list[CheckpointLayers] = (
            [segmentation.coarse, segmentation.denoiser, segmentation.fine]
            if isinstance(segmentation, RobustSegmentation)
            else [segmentation]
        )
        if self.parcellation is not None:
            networks.append(self.parcellation)
        networks.append(self.qc)
        for network in networks:
            network.release_cache()

    def qc_indices(self, segmentation: NativeArray) -> NativeArray:
        """Return cropped int32 QC label indices computed from segmentation posteriors."""
        indices = posterior_indices(segmentation)
        cropped = mx.stack([crop_for_qc(item, self.qc_shape) for item in indices])
        return self.qc_labels[cropped]

    def parcellation_input(self, image: NativeArray, cortex_prediction: NativeArray) -> NativeArray:
        """Build the 3-channel parcellation input volume from binary cortex conditioning."""
        cortex = self.cortex_labels[posterior_indices(cortex_prediction)]
        return mx.concatenate(
            [
                image,
                mx.logical_not(cortex)[..., None].astype(mx.float32),
                cortex[..., None].astype(mx.float32),
            ],
            axis=-1,
        )

    def _forward(
        self, image: NativeArray, *, bounded: bool
    ) -> tuple[NativeArray, NativeArray | None, NativeArray]:
        """Compute segmentation, parcellation, and QC outputs for one native volume."""
        if image.ndim != 5 or image.shape[-1] != 1 or image.dtype != mx.float32:
            raise ModelExecutionError("SynthSeg MLX expects a float32 NDHWC single-channel volume")
        settle = _evaluate if bounded else _defer
        segmentation, cortex_prediction = self.segmentation_predictions(image, bounded=bounded)
        segmentation = settle(segmentation)
        if self.parcellation is not None:
            cortex_prediction = settle(cortex_prediction)
        qc = settle(self.qc.score_indices(self.qc_indices(segmentation), bounded=bounded))

        if self.parcellation is None:
            return segmentation, None, qc
        parcellation = settle(
            self.parcellation(self.parcellation_input(image, cortex_prediction), bounded=bounded)
        )
        return segmentation, parcellation, qc

    def segmentation_predictions(
        self, image: NativeArray, *, bounded: bool = False
    ) -> tuple[NativeArray, NativeArray]:
        """Return ``(segmentation, cortex_prediction)`` posteriors.

        ``segmentation`` is what is reported and fed to QC; ``cortex_prediction`` is the
        copy whose argmax picks the cortex voxels that condition the parcellation network.
        They differ only for fast non-robust variants, where the cortex input is the
        smoothed prediction when parcellation is enabled and the reported one is raw.
        Non-fast variants average the image's and its left-right flipped pass.
        """
        settle = _evaluate if bounded else _defer
        segmentation = self.segmentation(image, bounded=bounded)
        if self.variant.robust:
            return segmentation, segmentation
        if self.variant.fast:
            # Upstream retrieves unet_prediction for segmentation/QC, while the
            # cortex input to parcellation comes from the smoothed prediction.
            if self.parcellation is None:
                return segmentation, segmentation
            blurred = self._blur_slabbed(segmentation) if bounded else self.blur(segmentation)
            return segmentation, blurred
        # The first pass is stored before the flipped pass is built.
        segmentation = settle(segmentation)
        if (
            bounded
            and self.variant is SynthSegVariant.STANDARD
            and self._accuracy_ops is None
            and isinstance(self.segmentation, UNet)
        ):
            # Average each flipped decoder slab into its original position.
            # Neither features nor posteriors need a second full volume.
            depth = int(segmentation.shape[1])
            for start, features in self.segmentation.feature_slabs(
                mx.flip(image, axis=1), bounded=True,
            ):
                length = int(features.shape[1])
                part = mx.flip(
                    self.segmentation.probability_slab(features, 0, length), axis=1
                )[..., self.flip_indices]
                dst0 = depth - start - length
                # Complete the read before updating the same posterior buffer.
                avg = _evaluate((segmentation[:, dst0 : dst0 + length] + part) * 0.5)
                segmentation = _with_slab(segmentation, avg, dst0, depth)
                _finish_slab(segmentation)
                del features, part, avg
            blurred = self._blur_slabbed(segmentation)
            del segmentation
            return blurred, blurred
        # Flip augmentation: axis 1 of NDHWC is the first spatial axis, left-right after
        # RAS alignment. flip_indices swaps each label with its contralateral twin.
        flipped = self.segmentation(mx.flip(image, axis=1), bounded=bounded)
        if self.variant is SynthSegVariant.STANDARD and self._accuracy_ops is None:
            # Preserve the extracted default graph's arithmetic and bitwise fixtures.
            flipped = mx.flip(flipped, axis=1)[..., self.flip_indices]
            segmentation = self.blur((segmentation + flipped) * 0.5)
        else:
            # Compensated precision and the v1 variant retain upstream smoothing before the mean.
            segmentation = self._blur_slabbed(segmentation) if bounded else self.blur(segmentation)
            flipped_blurred = self._blur_slabbed(flipped) if bounded else self.blur(flipped)
            flipped = mx.flip(flipped_blurred, axis=1)[..., self.flip_indices]
            segmentation = (segmentation + flipped) * 0.5
        return segmentation, segmentation


__all__ = [
    "CheckpointLayers",
    "FastConv3d",
    "QCNet",
    "SynthSegModel",
    "UNet",
    "crop_for_qc",
]
