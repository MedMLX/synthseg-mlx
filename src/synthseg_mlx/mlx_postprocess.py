"""SynthSeg postprocessing on the Metal GPU, mirroring ``processing.postprocess``.

The network posteriors stay in MLX; the int32 label map, the optional posteriors
and the per-label volume sums are copied to the host slab by slab, where pasting
and reorientation use the reference NumPy helpers. Labels and
posteriors follow the NumPy reference; posterior normalization sums channels in
MLX's order, so posteriors can differ from NumPy by float32 rounding. Volume sums
are exact to float64 level and reported in float64 for every variant (see
``_block_sums``); upstream accumulates and reports uncropped non-Standard runs
in float32, which on a 1 mm brain volume moves volumes by up to tens of 0.001 mm^3.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import MetalKernel, MlxRuntime
from numpy.typing import NDArray

from synthseg_mlx import processing
from synthseg_mlx._lab2im import edit_volumes
from synthseg_mlx._posterior import posterior_indices
from synthseg_mlx._typing import (
    BoolArray,
    DoubleArray,
    FloatArray,
    IndexArray,
    LabelArray,
    RealArray,
)
from synthseg_mlx.processing import report_volumes

if TYPE_CHECKING:
    import mlx.core as mx


class _PostprocessMx(MlxRuntime, Protocol):
    def divide(self, a: mx.array, b: mx.array) -> mx.array: ...
    def multiply(self, a: mx.array, b: mx.array) -> mx.array: ...
    def equal(self, a: mx.array, b: object) -> mx.array: ...
    def logical_and(self, a: mx.array, b: mx.array) -> mx.array: ...

# Blocks of 4096 voxels keep the split partial sums exact in float32 (see below).
_BLOCK = 4096
# About 1M voxels per slab: 33 float32 channels make one 135 MB slab copy.
_SLAB_VOXELS = 2**20


@lru_cache(maxsize=1)
def _mx() -> _PostprocessMx:
    return cast(_PostprocessMx, import_mlx())


@lru_cache(maxsize=1)
def _split_sum_kernel() -> MetalKernel:
    # Each posterior p in [0, 1] splits exactly into hi (multiple of 2**-12),
    # mid (multiple of 2**-24, |mid| <= 2**-13) and lo (|lo| <= 2**-25). Over 4096
    # voxels the hi and mid partial sums stay on their grids within 24 bits, so
    # they are exact in any order (fast math cannot change them); lo carries the
    # only rounding, below 1e-7 voxel per block. The host adds the block sums in
    # float64.
    return _mx().fast.metal_kernel(
        name="synthseg_split_sums",
        input_names=["x"],
        output_names=["sums"],
        source="""
        uint c = thread_position_in_grid.x, block = thread_position_in_grid.y;
        if (c >= C || block >= BLOCKS) return;
        float hi = 0.0f, mid = 0.0f, lo = 0.0f;
        ulong stop = metal::min(ulong(block + 1) * B, ulong(V));
        #pragma clang loop unroll_count(2)
        for (ulong v = ulong(block) * B; v < stop; ++v) {
            float value = x[v * (C + 1) + c + 1];
            float h = metal::rint(value * 4096.0f) * 0.000244140625f;
            float r = value - h;
            float m = metal::rint(r * 16777216.0f) * 5.9604644775390625e-8f;
            hi += h; mid += m; lo += r - m;
        }
        ulong base = ulong(block) * 3 * C + c;
        sums[base] = hi; sums[base + C] = mid; sums[base + 2 * C] = lo;
        """,
    )


def _block_sums(posteriors: mx.array) -> mx.array:
    """Sum foreground posteriors in 4096-voxel blocks without copying out channel zero.

    Adding all rows in float64 on the host gives the per-channel totals; block
    sums from separate calls can be added the same way.
    """
    channels = posteriors.shape[-1] - 1
    voxels = posteriors.size // (channels + 1)
    blocks = max(1, -(-voxels // _BLOCK))
    mlxc = _mx()
    (sums,) = _split_sum_kernel()(
        inputs=[posteriors],
        output_shapes=[(blocks * 3, channels)],
        output_dtypes=[mlxc.float32],
        grid=(channels, blocks, 1),
        threadgroup=(min(channels, 32), 8, 1),
        template=[("C", channels), ("V", voxels), ("B", _BLOCK), ("BLOCKS", blocks)],
        stream=mlxc.gpu,
    )
    return sums


def largest_component(mask: mx.array) -> mx.array:
    """Largest connected component of a boolean mask (6-connectivity), all False if empty.

    The 3D mask (one byte per voxel) is labeled on the host with the reference
    SciPy routine, which keeps component numbering and tie-breaking identical.
    """
    mlxc = _mx()
    host = cast(BoolArray, np.asarray(mask))
    return mlxc.array(processing.largest_component(host).view(np.uint8)).astype(mlxc.bool_)


def _normalize(posteriors: mx.array) -> mx.array:
    # 0/0 gives NaN rows, as in NumPy; argmax then returns channel 0 in both.
    mlxc = _mx()
    return mlxc.divide(posteriors, mlxc.sum(posteriors, axis=-1, keepdims=True))


def _slabs(depth: int, rows: int) -> list[tuple[int, int]]:
    return [(z, min(z + rows, depth)) for z in range(0, depth, rows)]


@lru_cache(maxsize=1)
def _topology_kernel() -> MetalKernel:
    """Gather all channels of each topology class in the same bit of a 32-bit word."""
    return _mx().fast.metal_kernel(
        name="synthseg_topology",
        input_names=["seg", "brain", "flags"],
        output_names=["words"],
        source="""
        ulong v = thread_position_in_grid.x;
        uint bits = seg[v * C] > 0.25f ? flags[0] : 0;
        if (brain[v]) {
            for (uint c = 1; c < C; ++c)
                if (seg[v * C + c] > 0.25f) bits |= flags[c];
        }
        words[v] = bits;
        """,
        compile_options={"math_mode": "safe"},
    )


def _retain_components(words: NDArray[np.uint32], count: int) -> NDArray[np.uint32]:
    """Unpack only each class's foreground box, retaining the original SciPy tie order."""
    # Two scans of the packed grid locate every foreground box.
    planes = np.bitwise_or.reduce(words, axis=2)
    occupied = (
        np.bitwise_or.reduce(planes, axis=1),
        np.bitwise_or.reduce(planes, axis=0),
        np.bitwise_or.reduce(words, axis=(0, 1)),
    )
    regions: list[tuple[np.uint32, tuple[slice, ...]]] = []
    for k in range(count):
        bit = np.uint32(1 << k)
        indices = [np.flatnonzero(axis & bit) for axis in occupied]
        if indices[0].size:
            regions.append((bit, tuple(slice(int(i[0]), int(i[-1]) + 1) for i in indices)))

    def largest(region: tuple[np.uint32, tuple[slice, ...]]) -> BoolArray:
        bit, box = region
        return processing.largest_component((words[box] & bit) != 0)

    filtered = np.zeros_like(words)
    if regions:
        with ThreadPoolExecutor(max_workers=min(len(regions), 8)) as pool:
            for (bit, box), keep in zip(regions, pool.map(largest, regions), strict=True):
                np.bitwise_or(filtered[box], bit, out=filtered[box], where=keep)
    return filtered


def _topology_masks(
    seg: mx.array, brain: mx.array, classes: IndexArray
) -> tuple[mx.array, mx.array | None, mx.array]:
    """Return packed cleaned masks, per-channel word indices and per-channel bits."""
    if seg.ndim != 4 or classes.shape != (seg.shape[-1],):
        raise ValueError("expected a 3D posterior grid and one topology class per channel")
    _, index = np.unique(classes, return_inverse=True)
    # The first class is exempt. Its zero flag passes the mask test everywhere.
    position = np.maximum(index - 1, 0).astype(np.uint32)
    word = position // 32
    flags = np.where(index == 0, np.uint32(0), np.uint32(1) << (position % 32))
    count = int(index.max())
    groups = -(-count // 32)
    mlxc = _mx()
    cleaned: list[mx.array] = []
    for group in range(groups):
        active = mlxc.array(np.where(word == group, flags, np.uint32(0)))
        (packed,) = _topology_kernel()(
            inputs=[seg, brain, active],
            template=[("C", seg.shape[-1])],
            output_shapes=[brain.shape],
            output_dtypes=[mlxc.uint32],
            grid=(brain.size, 1, 1),
            threadgroup=(256, 1, 1),
            stream=mlxc.gpu,
        )
        kept = _retain_components(np.asarray(packed, dtype=np.uint32), min(32, count - 32 * group))
        cleaned.append(mlxc.array(kept))
    if not cleaned:
        cleaned.append(mlxc.zeros(seg.shape[:3], dtype=mlxc.uint32))
    masks = mlxc.stack(cleaned, axis=-1)
    return masks, mlxc.array(word) if groups > 1 else None, mlxc.array(flags)


def _empty_mx_arrays() -> list[mx.array]:
    return []


@dataclass
class _SegPostprocessState:
    """Intermediate host/device state between segmentation and parcellation postprocessing."""

    low: tuple[int, int, int]
    size: tuple[int, int, int]
    rows: int
    labels: LabelArray
    cropped: RealArray | None
    seg_sums: list[mx.array]
    parc_sums: list[mx.array] = field(default_factory=_empty_mx_arrays)


@lru_cache(maxsize=1)
def _fast_post_op() -> Callable[[mx.array, mx.array, mx.array], mx.array]:
    mlxc = _mx()

    def _fast_post(post: mx.array, region: mx.array, background: mx.array) -> mx.array:
        """Keep background everywhere and eligible foreground inside the brain."""
        selected = mlxc.logical_or(background, mlxc.logical_and(region, post > 0.2))
        return mlxc.multiply(post, selected)

    return cast("Callable[[mx.array, mx.array, mx.array], mx.array]", mlxc.compile(_fast_post))


@lru_cache(maxsize=1)
def _masked_post_op() -> Callable[[mx.array, mx.array, mx.array, mx.array, mx.array], mx.array]:
    mlxc = _mx()

    def _masked_post(
        post: mx.array, words: mx.array, flags: mx.array, region: mx.array, background: mx.array
    ) -> mx.array:
        """Apply both masks in one pass without expanding packed words to all channels."""
        keep = mlxc.equal(mlxc.bitwise_and(words, flags), flags)
        active = mlxc.logical_and(keep, mlxc.logical_or(region, background))
        return mlxc.multiply(post, active)

    return cast(
        "Callable[[mx.array, mx.array, mx.array, mx.array, mx.array], mx.array]",
        mlxc.compile(_masked_post),
    )


def postprocess_segmentation(
    post_patch_seg: mx.array,
    *,
    shape: Sequence[int],
    pad_idx: IndexArray,
    labels_segmentation: IndexArray,
    topology_classes: IndexArray | None,
    fast: bool,
    return_posteriors: bool = False,
) -> _SegPostprocessState:
    """Run segmentation mask extraction, topology cleanup, and per-slab normalization."""
    del shape  # Reserved for caller symmetry with crop pasting in finalize_postprocess.
    mlxc = _mx()
    seg = mlxc.squeeze(post_patch_seg)
    cleanup = not fast and topology_classes is not None
    low = (int(pad_idx[0]), int(pad_idx[1]), int(pad_idx[2]))
    size = (int(pad_idx[3]) - low[0], int(pad_idx[4]) - low[1], int(pad_idx[5]) - low[2])
    rows = max(1, _SLAB_VOXELS // (seg.shape[1] * seg.shape[2]))
    eval_ = mlxc.eval

    # Masks live on the padded grid with topology cleanup, as upstream labels
    # components before cropping, and on the cropped grid otherwise.
    grid = (
        seg
        if cleanup
        else seg[low[0] : low[0] + size[0], low[1] : low[1] + size[1], low[2] : low[2] + size[2]]
    )
    origin = low if cleanup else (0, 0, 0)

    def foreground(z0: int, z1: int) -> mx.array:
        return mlxc.sum(grid[z0:z1, ..., 1:].astype(mlxc.float32), axis=-1) > 0.25

    # keep biggest connected component
    brain = largest_component(
        mlxc.concatenate([foreground(*s) for s in _slabs(grid.shape[0], rows)])
    )

    topology = (
        _topology_masks(grid, brain, cast(IndexArray, topology_classes)) if cleanup else None
    )
    seg_labels = mlxc.array(labels_segmentation.astype(np.int32))

    background = mlxc.equal(mlxc.arange(seg.shape[-1]), 0)
    labels = np.empty(size, dtype=np.int32)
    cropped = np.empty([*size, seg.shape[-1]], dtype=np.float32) if return_posteriors else None
    seg_sums: list[mx.array] = []
    fast_post = _fast_post_op()
    masked_post = _masked_post_op()
    for z0, z1 in _slabs(size[0], rows):
        window = (
            slice(low[0] + z0, low[0] + z1),
            slice(low[1], low[1] + size[1]),
            slice(low[2], low[2] + size[2]),
        )
        mask_window = (
            slice(origin[0] + z0, origin[0] + z1),
            slice(origin[1], origin[1] + size[1]),
            slice(origin[2], origin[2] + size[2]),
        )
        post = seg[window].astype(mlxc.float32)
        region = brain[mask_window][..., None]
        if topology is not None:
            masks, word, flags = topology
            bits = masks[mask_window]
            if word is not None:
                bits = mlxc.take(bits, word, axis=-1)
            post = masked_post(post, bits, flags, region, background)
        else:
            post = fast_post(post, region, background)
        post = _normalize(post)
        slab = mlxc.take(seg_labels, posterior_indices(post))
        seg_sums.append(_block_sums(post))
        eval_(slab, seg_sums[-1], *([post] if cropped is not None else []))
        labels[z0:z1] = np.asarray(slab)
        if cropped is not None:
            cropped[z0:z1] = np.asarray(post)
    return _SegPostprocessState(
        low=low, size=size, rows=rows, labels=labels, cropped=cropped, seg_sums=seg_sums
    )


def apply_parcellation_slab(
    state: _SegPostprocessState,
    z0: int,
    z1: int,
    parc_slab: mx.array,
    parc_labels: mx.array,
) -> None:
    """Apply cortical parcellation posteriors for cropped depth range ``[z0, z1)``."""
    mlxc = _mx()
    eval_ = mlxc.eval
    if parc_slab.ndim == 5:
        parcels = parc_slab[
            0,
            :,
            state.low[1] : state.low[1] + state.size[1],
            state.low[2] : state.low[2] + state.size[2],
        ].astype(mlxc.float32)
    else:
        parcels = parc_slab.astype(mlxc.float32)
    # Keep both 69-channel buffers in the 512 MiB prediction cache and
    # split on whole volume blocks so all partial sums retain their order.
    labels = state.labels[z0:z1].reshape(-1)
    scores = mlxc.reshape(parcels, (-1, parcels.shape[-1]))
    zero_col = mlxc.array([0])
    for start, stop in _slabs(labels.size, 128 * _BLOCK):
        slab = mlxc.array(labels[start:stop])
        cortex = mlxc.logical_or(mlxc.equal(slab, 3), mlxc.equal(slab, 42))
        background = mlxc.logical_not(cortex)[..., None].astype(mlxc.float32)
        post = _normalize(
            mlxc.slice_update(scores[start:stop], background, zero_col, axes=[1])
        )
        updated = mlxc.where(cortex, mlxc.take(parc_labels, posterior_indices(post)), slab)
        sums = _block_sums(post)
        eval_(updated, sums)
        labels[start:stop] = np.asarray(updated)
        state.parc_sums.append(sums)


def finalize_postprocess(
    state: _SegPostprocessState,
    *,
    shape: Sequence[int],
    crop_idx: IndexArray | None,
    labels_segmentation: IndexArray,
    aff: DoubleArray,
    im_res: RealArray,
    v1: bool,
) -> tuple[LabelArray, RealArray | None, RealArray]:
    """Paste crop indices, align back to reference orientation, and report float64 volumes."""
    labels = state.labels
    posteriors = state.cropped
    if crop_idx is not None:
        crop = tuple(slice(int(crop_idx[a]), int(crop_idx[a + 3])) for a in range(3))
        seg_map = np.zeros(shape=shape, dtype=np.int32)
        seg_map[crop] = labels
        labels = seg_map
        if state.cropped is not None:
            posteriors = np.zeros(shape=[*shape, state.cropped.shape[-1]], dtype=np.float32)
            posteriors[..., 0] = 1
            posteriors[crop] = state.cropped
    label_map = edit_volumes.align_volume_to_ref(
        labels, np.eye(4), aff_ref=aff, n_dims=3, return_copy=False
    )
    if posteriors is not None:
        posteriors = edit_volumes.align_volume_to_ref(
            posteriors, np.eye(4), aff_ref=aff, n_dims=3, return_copy=False
        )

    # Background-only margins contribute no foreground volume, so the cropped,
    # unaligned posteriors give the same sums.
    def total(sums: list[mx.array]) -> RealArray:
        blocks = [cast(FloatArray, np.asarray(block)) for block in sums]
        return np.concatenate(blocks).astype(np.float64).sum(axis=0)

    volumes_parc = total(state.parc_sums) if state.parc_sums else None
    return (
        label_map,
        cast(RealArray | None, posteriors),
        report_volumes(total(state.seg_sums), volumes_parc, labels_segmentation, im_res, v1),
    )


def postprocess_mlx(
    post_patch_seg: mx.array,
    post_patch_parc: mx.array | None,
    shape: Sequence[int],
    pad_idx: IndexArray,
    crop_idx: IndexArray | None,
    labels_segmentation: IndexArray,
    labels_parcellation: IndexArray,
    aff: DoubleArray,
    im_res: RealArray,
    fast: bool,
    topology_classes: IndexArray | None,
    v1: bool,
    return_posteriors: bool = True,
) -> tuple[LabelArray, RealArray | None, RealArray]:
    """GPU ``processing.postprocess``: same arguments (MLX posteriors) and outputs.

    Returns host arrays: the int32 label map, float32 posteriors (when
    ``return_posteriors``) and the rounded mm^3 volume row, computed in float64 for
    every variant, so there is no ``volume_dtype`` option.

    Only the 3D brain and topological-class masks span the whole grid, so
    connectivity matches the reference. Per-channel work runs in slabs of about
    ``_SLAB_VOXELS`` voxels along the first axis, which bounds the device memory
    added to the network outputs to a few slab-sized copies.
    """
    mlxc = _mx()
    state = postprocess_segmentation(
        post_patch_seg,
        shape=shape,
        pad_idx=pad_idx,
        labels_segmentation=labels_segmentation,
        topology_classes=topology_classes,
        fast=fast,
        return_posteriors=return_posteriors,
    )
    parc = None if post_patch_parc is None else mlxc.squeeze(post_patch_parc)
    if parc is not None:
        parc_labels = mlxc.array(labels_parcellation.astype(np.int32))
        for z0, z1 in _slabs(state.size[0], state.rows):
            window = (
                slice(state.low[0] + z0, state.low[0] + z1),
                slice(state.low[1], state.low[1] + state.size[1]),
                slice(state.low[2], state.low[2] + state.size[2]),
            )
            apply_parcellation_slab(state, z0, z1, parc[window], parc_labels)
    return finalize_postprocess(
        state,
        shape=shape,
        crop_idx=crop_idx,
        labels_segmentation=labels_segmentation,
        aff=aff,
        im_res=im_res,
        v1=v1,
    )
