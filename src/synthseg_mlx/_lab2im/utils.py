"""
This is an extracted subset of the upstream utilities. The following inventory
describes the upstream module, not all functions present here.
This file contains all the utilities used in that project. They are classified in 5 categories:
1- loading/saving functions:
    -load_volume
    -save_volume
    -get_volume_info
    -get_list_labels
    -load_array_if_path
    -write_pickle
    -read_pickle
    -write_model_summary
2- reformatting functions
    -reformat_to_list
    -reformat_to_n_channels_array
3- path related functions
    -list_images_in_folder
    -list_files
    -list_subfolders
    -strip_extension
    -strip_suffix
    -mkdir
    -mkcmd
4- shape-related functions
    -get_dims
    -get_resample_shape
    -add_axis
    -get_padding_margin
5- build affine matrices/tensors
    -create_affine_transformation_matrix
    -sample_affine_transform
    -create_rotation_transform
    -create_shearing_transform
6- miscellaneous
    -infer
    -LoopInfo
    -get_mapping_lut
    -build_training_generator
    -find_closest_number_divisible_by_m
    -build_binary_structure
    -draw_value_from_distribution
    -build_exp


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

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import nibabel as nib_runtime
import numpy as np
from medmlx_core.volumes import save_nifti

from synthseg_mlx._typing import ImageHeader, NiftiApi, RealArray, Size

nib = cast(NiftiApi, nib_runtime)


def save_volume(
    volume: RealArray, aff: RealArray, header: ImageHeader, path: str, *, dtype: str,
) -> None:
    """Write a SynthSeg output with the prepared affine, header and requested dtype."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if "int" in dtype:
        volume = np.round(volume)
    nifty = nib.Nifti1Image(volume.astype(dtype=dtype), aff, header)
    nifty.set_data_dtype(dtype)
    save_nifti(nifty, path)


def spatial_sizes(size: Size, length: int) -> list[int]:
    """Expand a single size, or require one value per spatial axis."""
    sizes = [size] if isinstance(size, int) else [int(value) for value in size]
    if len(sizes) == 1:
        return sizes * length
    if len(sizes) != length:
        raise ValueError(f"Expected 1 or {length} spatial sizes, got {sizes}")
    return sizes


def get_dims(
    shape: Sequence[int], max_channels: int = 10, n_dims: int | None = None
) -> tuple[int, int]:
    """Get the number of dimensions and channels from the shape of an array.
    If ``n_dims`` is provided, it is honored directly instead of inferring from
    the final axis size. Otherwise, if the final size is at most ``max_channels``
    (default 10), it is interpreted as a channel count; else all axes are spatial
    and the channel count is one.
    :param shape: shape of an array. Can be a sequence or a 1d numpy array.
    :param max_channels: maximum possible number of channels.
    :param n_dims: optional explicit number of spatial dimensions.
    :return: the number of dimensions and channels associated with the provided shape.
    example 1: get_dims([150, 150, 150], max_channels=10) = (3, 1)
    example 2: get_dims([150, 150, 150, 3], max_channels=10) = (3, 3)
    example 3: get_dims([150, 150, 150, 15], max_channels=10) = (4, 1), because 15 > 10"""
    if n_dims is not None:
        if n_dims < 1 or len(shape) not in (n_dims, n_dims + 1):
            raise ValueError(f"expected {n_dims} or {n_dims + 1} dimensions, got {len(shape)}")
        return n_dims, 1 if len(shape) == n_dims else int(shape[-1])
    if shape[-1] <= max_channels:
        n_dims = len(shape) - 1
        n_channels = shape[-1]
    else:
        n_dims = len(shape)
        n_channels = 1
    return n_dims, n_channels


def round_up(n: int, multiple: int) -> int:
    """Round a spatial size up to a multiple of the network stride."""
    return ((n + multiple - 1) // multiple) * multiple
