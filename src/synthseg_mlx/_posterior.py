"""Select the winning label in each channels-last SynthSeg posterior row."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.runtime import import_mlx
from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    import mlx.core as mx


@lru_cache(maxsize=1)
def _mx() -> MlxRuntime:
    return import_mlx()


@lru_cache(maxsize=1)
def _argmax_kernel() -> MetalKernel:
    return _mx().fast.metal_kernel(
        name="synthseg_posterior_argmax",
        input_names=["scores"],
        output_names=["indices"],
        source="""
        // Each SIMD group reads one voxel's labels in contiguous strips.
        ulong voxel = thread_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        float best = -INFINITY;
        uint index = lane;
        uint first_nan = C;
        for (uint c = lane; c < C; c += 32) {
            float value = scores[voxel * C + c];
            if (isnan(value)) first_nan = min(first_nan, c);
            if (value > best) {
                best = value;
                index = c;
            }
        }
        // MLX chooses the first NaN, otherwise the first maximum across all strips.
        float maximum = simd_max(best);
        uint winner = simd_min(best == maximum ? index : uint(C));
        uint nan_index = simd_min(first_nan);
        if (lane == 0) indices[voxel] = nan_index < C ? nan_index : winner;
        """,
        compile_options={"math_mode": "safe"},
    )


def posterior_indices(scores: mx.array) -> mx.array:
    """Return uint32 channel indices, including MLX's tie and NaN ordering."""
    mlxc = _mx()
    if scores.dtype != mlxc.float32 or not scores.size:
        return mlxc.argmax(scores, axis=-1)
    channels = scores.shape[-1]
    return _argmax_kernel()(
        inputs=[scores],
        template=[("C", channels)],
        output_shapes=[scores.shape[:-1]],
        output_dtypes=[mlxc.uint32],
        grid=(32, scores.size // channels, 1),
        threadgroup=(32, 8, 1),
        stream=mlxc.gpu,
    )[0]
