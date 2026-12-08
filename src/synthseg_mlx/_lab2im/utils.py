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
from typing import Literal, cast, overload

import nibabel as nib_runtime
import numpy as np
from medmlx_core.volumes import save_nifti

from synthseg_mlx._typing import (
    FormatInput,
    FormatValue,
    HostArray,
    ImageHeader,
    NiftiApi,
    RealArray,
    Resolution,
    Scalar,
)

# Extracted subset; imports and package boundaries adapted for synthseg-mlx.



nib = cast(NiftiApi, nib_runtime)


def save_volume(volume: RealArray, aff: RealArray | None, header: ImageHeader | None, path: str, res: Resolution | None=None, dtype: str | None=None, n_dims: int | None=3) -> None:
    """
    Save a NIfTI volume.
    :param volume: volume to save
    :param aff: affine matrix of the volume to save. If aff is None, the volume is saved with an identity affine matrix.
    :param header: header of the volume to save. If None, the volume is saved with a blank header.
    :param path: path where to save the volume.
    :param res: (optional) update the resolution in the header before saving the volume.
    :param dtype: (optional) numpy dtype for the saved volume.
    :param n_dims: (optional) number of dimensions, to avoid confusion in multi-channel case. Default is 3;
    if None, n_dims is inferred.
    """

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if header is None:
        header = nib.Nifti1Header()
    if aff is None:
        aff = np.eye(4)
    if dtype is not None:
        if 'int' in dtype:
            volume = np.round(volume)
        volume = volume.astype(dtype=dtype)
        nifty = nib.Nifti1Image(volume, aff, header)
        nifty.set_data_dtype(dtype)
    else:
        nifty = nib.Nifti1Image(volume, aff, header)
    if res is not None:
        if n_dims is None:
            n_dims, _ = get_dims(volume.shape)
        res = cast(Resolution, reformat_to_list(res, length=n_dims, dtype=None))
        nifty.header.set_zooms(cast(Sequence[float], res))
    save_nifti(nifty, path)


@overload
def load_array_if_path[T: HostArray](var: T, load_as_numpy: bool = True) -> T: ...
@overload
def load_array_if_path(var: FormatValue, load_as_numpy: bool = True) -> FormatValue: ...

def load_array_if_path(var: FormatValue, load_as_numpy: bool=True) -> FormatValue:
    """If var is a string and load_as_numpy is True, this function loads the array writen at the path indicated by var.
    Otherwise it simply returns var as it is."""
    if (isinstance(var, str)) & load_as_numpy:
        assert Path(cast(str, var)).is_file(), 'No such path: %s' % var
        var = cast(HostArray, np.load(cast(str, var)))
    return var


@overload
def reformat_to_list(var: None, length: int | None = None, load_as_numpy: bool = False, dtype: Literal["int", "float", "bool", "str"] | None = None) -> None: ...
@overload
def reformat_to_list(var: FormatInput, length: int | None = None, load_as_numpy: bool = False, *, dtype: Literal["int"]) -> list[int]: ...
@overload
def reformat_to_list(var: FormatInput, length: int | None = None, load_as_numpy: bool = False, *, dtype: Literal["float"]) -> list[float]: ...
@overload
def reformat_to_list(var: FormatInput, length: int | None = None, load_as_numpy: bool = False, *, dtype: Literal["bool"]) -> list[bool]: ...
@overload
def reformat_to_list(var: FormatInput, length: int | None = None, load_as_numpy: bool = False, *, dtype: Literal["str"]) -> list[str]: ...
@overload
def reformat_to_list(var: FormatInput, length: int | None = None, load_as_numpy: bool = False, dtype: None = None) -> list[Scalar]: ...
@overload
def reformat_to_list(var: FormatValue, length: int | None = None, load_as_numpy: bool = False, dtype: Literal["int", "float", "bool", "str"] | None = None) -> list[Scalar] | list[int] | list[float] | list[bool] | list[str] | None: ...

def reformat_to_list(var: FormatValue, length: int | None=None, load_as_numpy: bool=False, dtype: Literal["int", "float", "bool", "str"] | None=None) -> list[Scalar] | list[int] | list[float] | list[bool] | list[str] | None:
    """This function takes a variable and reformat it into a list of desired
    length and type (int, float, bool, str).
    If variable is a string, and load_as_numpy is True, it will be loaded as a numpy array.
    If variable is None, this function returns None.
    :param var: a str, int, float, list, tuple, or numpy array
    :param length: (optional) if var is a single item, it will be replicated to a list of this length
    :param load_as_numpy: (optional) whether var is the path to a numpy array
    :param dtype: (optional) convert all item to this type. Can be 'int', 'float', 'bool', or 'str'
    :return: reformatted list
    """

    # convert to list
    if var is None:
        return None
    var = load_array_if_path(var, load_as_numpy=load_as_numpy)
    if isinstance(var, cast(tuple[type[object], ...], (int, float, np.int32, np.int64, np.float32, np.float64))):
        var = [cast(Scalar, var)]
    elif isinstance(var, tuple):
        var = list(var)
    elif isinstance(var, np.ndarray):
        if var.shape == (1,):
            var = [var[0]]
        else:
            var = cast(list[Scalar], np.squeeze(var).tolist())
    elif isinstance(var, str):
        var = [cast(Scalar, var)]
    elif isinstance(cast(object, var), bool):
        var = [cast(Scalar, var)]
    if isinstance(var, list):
        if length is not None:
            if len(var) == 1:
                var = var * length
            elif len(var) != length:
                raise ValueError('if var is a list/tuple/numpy array, it should be of length 1 or {0}, '
                                 'had {1}'.format(length, var))
    else:
        raise TypeError('var should be an int, float, tuple, list, numpy array, or path to numpy array')

    # convert items type
    if dtype is not None:
        if dtype == 'int':
            var = [int(v) for v in var]
        elif dtype == 'float':
            var = [float(v) for v in var]
        elif dtype == 'bool':
            var = [bool(v) for v in var]
        elif dtype == 'str':
            var = [str(v) for v in var]
        else:
            raise ValueError("dtype should be 'str', 'float', 'int', or 'bool'; had {}".format(dtype))
    return cast(list[Scalar] | list[int] | list[float] | list[bool] | list[str] | None, var)


@overload
def reformat_to_n_channels_array(var: None, n_dims: int = 3, n_channels: int = 1) -> list[None]: ...
@overload
def reformat_to_n_channels_array(var: FormatInput, n_dims: int = 3, n_channels: int = 1) -> RealArray: ...
@overload
def reformat_to_n_channels_array(var: FormatValue, n_dims: int = 3, n_channels: int = 1) -> RealArray | list[None]: ...

def reformat_to_n_channels_array(var: FormatValue, n_dims: int=3, n_channels: int=1) -> RealArray | list[None]:
    """This function takes an int, float, list or tuple and reformat it to an array of shape (n_channels, n_dims).
    If resolution is a str, it will be assumed to be the path of a numpy array.
    If resolution is a numpy array, it will be checked to have shape (n_channels, n_dims).
    If var is None, it returns a list of n_channels None values."""
    if var is None:
        return [None] * n_channels
    if isinstance(var, str):
        var = cast(HostArray, np.load(var))
    # convert to numpy array
    if isinstance(var, (int, float, list, tuple)):
        var = reformat_to_list(var, n_dims)
        var = np.tile(np.array(var), (n_channels, 1))
    # check shape if numpy array
    elif isinstance(var, np.ndarray):
        if n_channels == 1:
            var = var.reshape((1, n_dims))
        else:
            if np.squeeze(var).shape == (n_dims,):
                var = np.tile(var.reshape((1, n_dims)), (n_channels, 1))
            elif var.shape != (n_channels, n_dims):
                raise ValueError('if array, var should be {0} or {1}'.format((1, n_dims), (n_channels, n_dims)))
    else:
        raise TypeError('var should be int, float, list, tuple or ndarray')
    return np.round(cast(RealArray, var), 3)


def get_dims(shape: Sequence[int], max_channels: int=10, n_dims: int | None=None) -> tuple[int, int]:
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
            raise ValueError(f'expected {n_dims} or {n_dims + 1} dimensions, got {len(shape)}')
        return n_dims, 1 if len(shape) == n_dims else int(shape[-1])
    if shape[-1] <= max_channels:
        n_dims = len(shape) - 1
        n_channels = shape[-1]
    else:
        n_dims = len(shape)
        n_channels = 1
    return n_dims, n_channels


def add_axis(x: RealArray, axis: int | list[int]=0) -> RealArray:
    """Add axis to a numpy array.
    :param x: input array
    :param axis: index of the new axis to add. Can also be a list of indices to add several axes at the same time."""
    axis = cast(list[int], reformat_to_list(axis))
    for ax in axis:
        x = np.expand_dims(x, axis=ax)
    return x


def find_closest_number_divisible_by_m(n: int, m: int, answer_type: str='lower') -> int:
    """Return the closest integer to n that is divisible by m. answer_type can either be 'closer', 'lower' (only returns
    values lower than n), or 'higher' (only returns values higher than m)."""
    if n % m == 0:
        return n
    else:
        q = int(n / m)
        lower = q * m
        higher = (q + 1) * m
        if answer_type == 'lower':
            return lower
        elif answer_type == 'higher':
            return higher
        elif answer_type == 'closer':
            return lower if (n - lower) < (higher - n) else higher
        else:
            raise Exception('answer_type should be lower, higher, or closer, had : %s' % answer_type)
