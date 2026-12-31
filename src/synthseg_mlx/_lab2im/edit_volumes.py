"""
This is an extracted subset of the upstream volume helpers. The following
inventory describes the upstream module, not all functions present here.
This file contains functions to edit/preprocess volumes (i.e. not tensors!).
These functions are sorted in five categories:
1- volume editing: this can be applied to any volume (i.e. images or label maps). It contains:
        -mask_volume
        -rescale_volume
        -crop_volume
        -crop_volume_around_region
        -crop_volume_with_idx
        -pad_volume
        -flip_volume
        -resample_volume
        -resample_volume_like
        -get_ras_axes
        -align_volume_to_ref
        -blur_volume
2- label map editing: can be applied to label maps only. It contains:
        -correct_label_map
        -mask_label_map
        -smooth_label_map
        -erode_label_map
        -get_largest_connected_component
        -compute_hard_volumes
        -compute_distance_map
3- editing all volumes in a folder: functions are more or less the same as 1,
but they now apply to all the volumes in a given folder. Thus we provide folder
paths rather than numpy arrays as inputs. It contains:
        -mask_images_in_dir
        -rescale_images_in_dir
        -crop_images_in_dir
        -crop_images_around_region_in_dir
        -pad_images_in_dir
        -flip_images_in_dir
        -align_images_in_dir
        -correct_nans_images_in_dir
        -blur_images_in_dir
        -create_mutlimodal_images
        -convert_images_in_dir_to_nifty
        -mri_convert_images_in_dir
        -samseg_images_in_dir
        -niftyreg_images_in_dir
        -upsample_anisotropic_images
        -simulate_upsampled_anisotropic_images
        -check_images_in_dir
4- label maps in dir: same as 3 but for label map-specific functions. It contains:
        -correct_labels_in_dir
        -mask_labels_in_dir
        -smooth_labels_in_dir
        -erode_labels_in_dir
        -upsample_labels_in_dir
        -compute_hard_volumes_in_dir
        -build_atlas
5- dataset editing: functions for editing datasets (i.e. images with
corresponding label maps). It contains:
        -check_images_and_labels
        -crop_dataset_to_minimum_size
        -subdivide_dataset_to_patches


If you use this code, please cite the first SynthSeg paper:
https://github.com/BBillot/lab2im/blob/master/bibtex.bib

Copyright 2020 Benjamin Billot

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
compliance with the License. You may obtain a copy of the License at
https://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed under the License is
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
implied. See the License for the specific language governing permissions and limitations under the
License.
"""

from __future__ import annotations

from typing import cast

# Extracted subset; imports and package boundaries adapted for synthseg-mlx.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from synthseg_mlx._lab2im import utils
from synthseg_mlx._typing import (
    DoubleArray,
    IndexArray,
    IntArray,
    NumericScalar,
    RealArray,
    Resolution,
    Size,
)


def rescale_volume(
    volume: RealArray,
    new_min: float = 0,
    new_max: float = 255,
    min_percentile: float = 2,
    max_percentile: float = 98,
) -> RealArray:
    """This function linearly rescales a volume between new_min and new_max.
    :param volume: a numpy array
    :param new_min: (optional) minimum value for the rescaled image.
    :param new_max: (optional) maximum value for the rescaled image.
    :param min_percentile: (optional) percentile for estimating robust minimum of
    volume (float in [0,...100]), where 0 = np.min
    :param max_percentile: (optional) percentile for estimating robust maximum of
    volume (float in [0,...100]), where 100 = np.max
    :return: rescaled volume
    """

    intensities = volume.ravel()

    # define min and max intensities in original image for normalisation
    robust_min = cast(
        NumericScalar,
        np.min(intensities) if min_percentile == 0 else np.percentile(intensities, min_percentile),
    )
    robust_max = cast(
        NumericScalar,
        np.max(intensities)
        if max_percentile == 100
        else np.percentile(intensities, max_percentile),
    )

    # trim values outside range
    new_volume = np.clip(volume, robust_min, robust_max)

    # rescale image
    if robust_min != robust_max:
        return cast(
            RealArray,
            new_min + (new_volume - robust_min) / (robust_max - robust_min) * (new_max - new_min),
        )
    else:  # avoid dividing by zero
        return np.zeros_like(new_volume)


def crop_volume(
    volume: RealArray, cropping_shape: list[int],
) -> tuple[RealArray, IndexArray]:
    """Center crop on the three spatial axes and return the half-open bounds."""
    shape = np.asarray(volume.shape[:3])
    lower = np.maximum((shape - cropping_shape) // 2, 0)
    bounds = np.concatenate([lower, np.minimum(lower + cropping_shape, shape)])
    return crop_volume_with_idx(volume, bounds), bounds


def crop_volume_with_idx(volume: RealArray, crop_idx: IndexArray) -> RealArray:
    """Slice three spatial axes, retaining any posterior channels."""
    return volume[
        crop_idx[0] : crop_idx[3], crop_idx[1] : crop_idx[4], crop_idx[2] : crop_idx[5], ...
    ]


def pad_volume(
    volume: RealArray, padding_shape: Size, *, n_dims: int = 3,
) -> tuple[RealArray, IndexArray]:
    """Pad with zeros and return the original bounds, putting any odd voxel last."""
    utils.get_dims(volume.shape, n_dims=n_dims)
    shape = np.asarray(volume.shape[:n_dims])
    padding = np.maximum(np.asarray(utils.spatial_sizes(padding_shape, n_dims)) - shape, 0)
    lower = padding // 2
    widths = [(int(lo), int(hi)) for lo, hi in zip(lower, padding - lower, strict=True)]
    if volume.ndim > n_dims:
        widths.append((0, 0))
    padded = np.pad(volume, widths) if np.any(padding) else volume.copy()
    return padded, np.concatenate([lower, lower + shape])


def resample_volume(
    volume: RealArray,
    aff: DoubleArray,
    new_vox_size: Resolution,
    blur: bool = True,
) -> tuple[RealArray, DoubleArray]:
    """Resize voxels to a provided size and return an adjusted affine.
    :param volume: a numpy array
    :param aff: affine matrix of the volume
    :param new_vox_size: new voxel size (3 - element numpy vector) in mm
    :param blur: (optional) whether to blur before resampling. Upsampled axes use zero
    blur; unchanged and downsampled axes use the source Gaussian rule. Default is True.
    :return: new volume and affine matrix
    """

    volume_in = np.asarray(volume, dtype=np.float64)
    pixdim = np.sqrt(np.sum(aff * aff, axis=0))[:-1]
    new_vox_size = np.array(new_vox_size)
    factor = pixdim / new_vox_size
    sigmas = 0.25 / factor
    sigmas[factor > 1] = 0  # don't blur if upsampling

    volume_filt = gaussian_filter(volume_in, sigmas) if blur else volume_in

    new_shape = np.ceil(volume_filt.shape * factor).astype(int)
    start = -(factor - 1) / (2 * factor)
    step = 1.0 / factor

    xi = cast(DoubleArray, start[0] + step[0] * np.arange(new_shape[0], dtype=np.float64))
    yi = cast(DoubleArray, start[1] + step[1] * np.arange(new_shape[1], dtype=np.float64))
    zi = cast(DoubleArray, start[2] + step[2] * np.arange(new_shape[2], dtype=np.float64))
    xi[xi < 0] = 0
    yi[yi < 0] = 0
    zi[zi < 0] = 0
    xi[xi > (volume_filt.shape[0] - 1)] = volume_filt.shape[0] - 1
    yi[yi > (volume_filt.shape[1] - 1)] = volume_filt.shape[1] - 1
    zi[zi > (volume_filt.shape[2] - 1)] = volume_filt.shape[2] - 1

    xig, yig, zig = np.meshgrid(xi, yi, zi, indexing="ij", sparse=True)
    # Keep the original grid, boundary clamping and float64 interpolation output.
    coordinates = np.array(np.broadcast_arrays(xig, yig, zig))
    volume2 = map_coordinates(
        volume_filt,
        coordinates,
        order=1,
        mode="nearest",
        prefilter=False,
        output=np.result_type(volume_filt.dtype, np.float64),
    )

    aff2 = aff.copy()
    for c in range(3):
        aff2[:-1, c] = aff2[:-1, c] / factor[c]
    aff2[:-1, -1] = aff2[:-1, -1] - np.matmul(aff2[:-1, :-1], 0.5 * (factor - 1))

    return volume2, aff2


def get_ras_axes(aff: DoubleArray, n_dims: int = 3) -> IntArray:
    """Find the RAS axes corresponding to each volume dimension from its affine matrix.
    :param aff: invertible square affine matrix, with at least n_dims rows and columns.
    :param n_dims: number of dimensions (excluding channels) of the volume matching the
    provided affine matrix.
    :return: one numpy 1d array of length n_dims with the axes corresponding to RAS orientations.
    """
    aff_inverted = np.linalg.inv(aff)
    img_ras_axes = np.argmax(np.absolute(aff_inverted[0:n_dims, 0:n_dims]), axis=0)
    for i in range(n_dims):
        if i not in img_ras_axes:
            unique, counts = np.unique(img_ras_axes, return_counts=True)
            incorrect_value = unique[np.argmax(counts)]
            img_ras_axes[np.where(img_ras_axes == incorrect_value)[0][-1]] = i

    return img_ras_axes


def align_volume_to_ref[V: RealArray](
    volume: V, aff: DoubleArray, aff_ref: DoubleArray, n_dims: int = 3,
) -> V:
    """Reorder spatial axes and flip directions to match the reference affine."""
    new_volume = volume
    aff_flo = aff.copy()
    ras_axes_ref = get_ras_axes(aff_ref, n_dims=n_dims)
    ras_axes_flo = get_ras_axes(aff_flo, n_dims=n_dims)

    # align axes
    aff_flo[:, ras_axes_ref] = aff_flo[:, ras_axes_flo]
    for i in range(n_dims):
        if ras_axes_flo[i] != ras_axes_ref[i]:
            new_volume = np.swapaxes(new_volume, ras_axes_flo[i], ras_axes_ref[i])
            swapped_axis_idx = np.where(ras_axes_flo == ras_axes_ref[i])
            # NumPy 2 requires an explicit scalar for this one-element assignment.
            ras_axes_flo[swapped_axis_idx], ras_axes_flo[i] = (
                ras_axes_flo[i],
                ras_axes_flo[swapped_axis_idx].item(),
            )

    # align directions
    dot_products = np.sum(aff_flo[:3, :3] * aff_ref[:3, :3], axis=0)
    for i in range(n_dims):
        if dot_products[i] < 0:
            new_volume = np.flip(new_volume, axis=i)
    return new_volume
