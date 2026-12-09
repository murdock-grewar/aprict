# Copyright (C) 2026  Murdock Grewar
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# volume.py
"""Classes to represent attenuating volumes."""
# Developer's note: these classes are intended to contain the end-user API
# to the volume data. The user should not have to interact with internal
# classes like texture_tools.Texture, and the like.

import pathlib  # ruff: ignore[typing-only-standard-library-import]
import types
import typing

import cupy as cp
import cupyx
import numexpr as ne
import numpy as np

from ..cuda.structs import FORBILD_volumes as fv
from ..cuda.structs import bbox as ks_bbox
from ..lib import (
    bboxes_FORBILD,
    gpu_tools,
    ne_tools,
    sample_FORBILD,
    texture_tools,
)
from ..lib import process_pha_file as ppf
from ..lib.texture_tools import operations as tops

_ShapeType = tuple[int, int, int]
_DType_base = np.float16 | np.float32 | np.float64
_DType = np.dtype[np.float16 | np.float32 | np.float64]


# TODO fix up the typing of the shape and dtype once astral-sh implements the relevant features into ty  # ruff: ignore[line-contains-todo]


class Volume[
    Shape: _ShapeType,  # Shape will be a subtype, like tuple[Literal[10], Literal[10], Literal[10]]
    DType: _DType,
]:
    """A rectangular prism of voxels. Underpinned by a CUDA surface object."""

    # Used to store the TypeVars which are inferred from the input.
    _shape: _ShapeType
    _dtype: _DType
    _order: typing.Literal["C", "F"]

    # Other fields
    _texture: texture_tools.Texture
    _pos_c: np.ndarray[
        tuple[typing.Literal[3],], np.dtype[np.float32]
    ]  # location of the centre of the volume, in space
    _voxwid: float

    @property
    def voxwid(self) -> float:
        """The width of each voxel, in arbitrary units of distance."""
        return self._voxwid

    @property
    def shape(self) -> _ShapeType:
        """The shape of the volume array."""
        return self._shape

    @property
    def norm(self) -> float:
        """The l2 norm of the volume."""
        return tops.norm(self._texture)

    @property
    def dtype(self) -> _DType:
        """The dtype of the volume array."""
        return self._dtype

    @property
    def texture(self) -> texture_tools.Texture:
        """The underlying Texture object."""
        return self._texture

    @property
    def pos_c(
        self,
    ) -> np.ndarray[tuple[typing.Literal[3],], np.dtype[np.float32]]:
        """The position of the centre of the volume."""
        return self._pos_c.copy()

    def __init__(
        self,
        arr: np.ndarray[
            Shape, DType
        ],  # this typing ensures the correct dimensions (3) and a supported numpy dtype
        *,
        voxwid: float,
        pos_c: np.ndarray[tuple[typing.Literal[3]], np.dtype[np.float32]]
        | tuple[float, float, float] = np.array((0, 0, 0), dtype=np.float32),
        initialize_texture: bool = True,
        order: typing.Literal["C", "F"] = "C",
    ) -> None:
        # Essentially, we are storing the resolved types of the TypeVars
        self._dtype = arr.dtype
        self._shape = arr.shape
        self._order = order
        # Create the texture and load the data
        if initialize_texture:
            self._texture = self._new_texture(
                shape=self._shape,
                dtype=self._dtype,
                order=self._order,
            )
        self._voxwid = voxwid
        self._pos_c = np.array(pos_c)
        self.copy_from(arr)

    def __del__(self) -> None:
        """Object cleanup."""
        gpu_tools.clear_cache()  # Ensure that CuPy cleans up the used memory.

    @property
    def xs_ys_zs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The xs, ys, zs arrays corresponding to the voxel centres of this volume."""
        shape = self._shape
        xs = self._pos_c[0] + self._voxwid * (
            np.arange(shape[0], dtype=self._dtype) - (shape[0] - 1) / 2
        )
        ys = self._pos_c[1] + self._voxwid * (
            np.arange(shape[1], dtype=self._dtype) - (shape[1] - 1) / 2
        )
        zs = self._pos_c[2] + self._voxwid * (
            np.arange(shape[2], dtype=self._dtype) - (shape[2] - 1) / 2
        )
        return xs, ys, zs

    @property
    def minxyz_maxxyz(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Boundary tuple: ((minx,miny,minz),(maxx,maxy,maxz))."""
        xs, ys, zs = self.xs_ys_zs
        return (
            (
                xs.min() - self._voxwid / 2,
                ys.min() - self._voxwid / 2,
                zs.min() - self._voxwid / 2,
            ),
            (
                xs.max() + self._voxwid / 2,
                ys.max() + self._voxwid / 2,
                zs.max() + self._voxwid / 2,
            ),
        )

    def multiply(self, f: float) -> None:
        """Multiply the volume in-place by a value."""
        tops.multiply(self._texture, f)

    def multiply_by_xygrid(self, xygrid: np.ndarray | cp.ndarray) -> None:
        """Multiply the volume in-place by broadcasting an xy-grid over the z coordinate."""
        xygrid_ = xygrid if type(xygrid) is cp.ndarray else cp.array(xygrid)
        if xygrid_.shape != self._shape[:2]:
            msg = "Input array should be 2-dimensional and match the shape[:2] of this volume."
            raise ValueError(msg)
        xygrid_tex3d = texture_tools.Texture(
            xygrid_[:, :, cp.newaxis].copy(order=self._order),
            address_mode=texture_tools.AddressMode.cudaAddressModeBorder,
            filter_mode=texture_tools.FilterMode.cudaFilterModePoint,
            layered=False,
            normalise_coordinates=False,
            include_texture=True,
            include_surface=True,
            order=self._order,
        )
        tops.multiply_textures(
            t1=self._texture,
            t2=xygrid_tex3d,
            tout=self._texture,
        )

    def divide(self, vol: Volume) -> None:
        """Divide the volume by another volume."""
        tops.divide_textures(self._texture, vol._texture, tout=self._texture)

    def divide_softzero(self, vol: Volume, eps: float) -> None:
        """Divide the volume by another volume, using `eps` to soften division by zero."""
        tops.divide_textures_softzero(
            self._texture, vol._texture, tout=self._texture, eps=eps
        )

    def as_numpy(
        self, out: np.ndarray | None = None, allow_indirect_copy: bool = False
    ) -> np.ndarray:
        """Copy this volume's data into a numpy array."""
        # Note: the option 'allow_indirect_copy' allows a fast-but-not-fastest copy when the output array is not C-contiguous.
        if out is not None:
            c_contig, f_contig = (
                out.flags["C_CONTIGUOUS"],
                out.flags["F_CONTIGUOUS"],
            )
            if self._texture.order == "C" and not c_contig:
                # The output volume is not C contiguous. A copy cannot be performed unless
                # allow_indirect_copy=True is supplied.
                if not allow_indirect_copy:
                    msg = "The array supplied to the out=... keyword is not C-contiguous. The data cannot be copied directly, and indirect copying must be explicitly allowed via allow_indirect_copy=True."
                out_ = self.as_numpy(out=None)
                ne_tools.fastcopy(src=out_, dst=out)
                gpu_tools.clear_pinned_cache()
                return out
            if self._texture.order == "F" and not f_contig:
                # The output volume is not F contiguous. A copy cannot be performed unless
                # allow_indirect_copy=True is supplied.
                if not allow_indirect_copy:
                    msg = "The array supplied to the out=... keyword is not F-contiguous. The data cannot be copied directly, and indirect copying must be explicitly allowed via allow_indirect_copy=True."
                    raise ValueError(msg)
                out_ = self.as_numpy(out=None)
                ne_tools.fastcopy(src=out_, dst=out)
                gpu_tools.clear_pinned_cache()
                return out
        x = (
            out
            if out is not None
            else cupyx.empty_pinned(
                self._shape, dtype=self._dtype, order=self._texture.order
            )
        )
        self._texture.copy_to(x)  # Warning: this copies asynchronously!
        cp.cuda.get_current_stream().synchronize()  # This SHOULD NOT BE NECESSARY when on the null stream, but it is. CuPy may be bugged, or I am misunderstanding something.
        return x

    def save(self, path: pathlib.Path) -> None:
        """Save this volume into a numpy array on disk."""
        x = self.as_numpy()
        ne_tools.save(path, x, flush=True)

    def as_cupy(self, out: cp.ndarray | None = None) -> cp.ndarray:
        """Copy this volume's data into a cupy array."""
        x = (
            out
            if out is not None
            else cp.empty(
                self._shape, dtype=self._dtype, order=self._texture.order
            )
        )
        self._texture.copy_to(x)  # Warning: this copies asynchronously!
        cp.cuda.get_current_stream().synchronize()  # This SHOULD NOT BE NECESSARY when on the null stream, but it is. CuPy may be bugged, or I am misunderstanding something.
        return x

    def as_cupy_slice(
        self, axis: int, sl: slice, *, out: cp.ndarray | None = None
    ) -> cp.ndarray:
        """Copy a slice of this volume's data into a cupy array."""
        # Check for supported slice argument
        return tops.slice_nth_axis_to_3d_cupy_array(
            t=self._texture, out=out, axis=axis, sl=sl
        )

    def sum_to_cupy_array(
        self, axis: int, *, out: cp.ndarray | None = None
    ) -> cp.ndarray:
        """Sum the volume along an axis, into a 2D cupy array."""
        return tops.sum_along_nth_axis_to_2d_cupy_array(
            t=self._texture, out=out, axis=axis
        )

    @classmethod
    def _new_texture(
        cls, shape: Shape, dtype: DType, order: typing.Literal["C", "F"]
    ) -> texture_tools.Texture:
        return texture_tools.Texture(
            (dtype, shape),
            address_mode=texture_tools.AddressMode.cudaAddressModeBorder,
            filter_mode=texture_tools.FilterMode.cudaFilterModePoint,
            layered=False,
            normalise_coordinates=False,
            include_texture=True,
            include_surface=True,
            order=order,
        )

    @classmethod
    def zeros(
        cls,
        shape: _ShapeType,
        *,
        voxwid: float,
        dtype: _DType | _DType_base = np.float32,  # ty:ignore[invalid-parameter-default]
        pos_c: np.ndarray[tuple[typing.Literal[3]], np.dtype[np.float32]]
        | tuple[float, float, float] = np.array((0, 0, 0), dtype=np.float32),
        initialize_texture: bool = True,  # provided as a way to create a dummy volume, so we may inspect things like its geometries properties, bounding box, etc, without allocating room on the GPU
        order: typing.Literal["C", "F"] = "C",
    ) -> Volume:
        """Initialise a new volume, filled with zeros. (Supply initialize_texture=False for a dummy volume.)"""  # ruff: ignore[missing-trailing-period]
        if type(shape) is not tuple or len(shape) != 3:
            msg = "Invalid shape provided. It should be a tuple of three positive integers."
            raise ValueError(msg)
        self: Volume = cls.__new__(cls)
        self._voxwid = voxwid
        self._dtype = np.dtype(dtype)
        self._shape = shape
        self._pos_c = np.array(pos_c)
        self._order = order
        if initialize_texture:
            self._texture = self._new_texture(
                shape=self._shape,  # ty: ignore[invalid-argument-type]  # ty might be correct about this being a typing error; I'm not sure.,
                dtype=self._dtype,  # ty: ignore[invalid-argument-type]  # ty might be correct about this being a typing error; I'm not sure.
                order=self._order,
            )
            self.fill(0)
        return self

    def zeroed_copy(self) -> Volume:
        """Return a copy of this volume, but filled with zeros."""
        return Volume.zeros(
            self._shape,
            voxwid=self._voxwid,
            dtype=self._dtype,
            pos_c=self.pos_c,
            order=self._order,
        )

    def fill(self, value: int | float) -> None:
        """Fill the volume with a constant value."""
        tops.fill(self._texture, value)

    def copy_from(
        self,
        arr: np.ndarray[Shape, DType]
        | cp.ndarray[Shape, DType]
        | np.memmap[Shape, DType],
        block: bool = True,
    ) -> None:
        """Copy a numpy/cupy array into this Volume object."""
        self._texture.copy_from(arr)  # Warning: this copies asynchronously!
        if block:
            cp.cuda.get_current_stream().synchronize()  # This SHOULD NOT BE NECESSARY when on the null stream, but it is. CuPy may be bugged, or I am misunderstanding something.

    def copy_to(
        self,
        arr: np.ndarray[Shape, DType]
        | cp.ndarray[Shape, DType]
        | np.memmap[Shape, DType],
        block: bool = True,
    ) -> None:
        """Copy this Volume into a numpy/cupy array."""
        self._texture.copy_to(arr)  # Warning: this copies asynchronously!
        if block:
            cp.cuda.get_current_stream().synchronize()  # This SHOULD NOT BE NECESSARY when on the null stream, but it is. CuPy may be bugged, or I am misunderstanding something.

    def soften_to_xy_cylinder(
        self,
        relrad_start: float,
    ) -> None:
        """Softmask the volume to a cylinder coaxial with the z axis."""
        tops.softmask_to_cylinder_xy(self._texture, relrad_start)


class FBVolume:
    """A volume specified in FORBILD format."""

    shapes: np.ndarray[np.dtype[fv.Shape]]  # ty:ignore[invalid-type-arguments]
    _kernel_point_sampling: cp.RawKernel

    def __init__(self, shapes: np.ndarray[np.dtype[fv.Shape]]) -> None:  # ty:ignore[invalid-type-arguments]
        self.shapes = shapes

    def copy(self) -> FBVolume:
        """Return a copy of this volume."""
        return FBVolume(self.shapes.copy())

    @property
    def FORBILD_str(self) -> str:  # ruff: ignore[invalid-function-name]
        """A string representing this volume in FORBILD format."""
        return "\n".join([self._shape_FORBIRD_str(s) for s in self.shapes])

    @classmethod
    def load(cls, path_to_pha: pathlib.Path) -> FBVolume:
        """Load a *.pha file into an FBVolume type."""
        return cls(ppf.convert_ph_file_to_shapes(path_to_pha))

    def save(self, path_to_pha: pathlib.Path) -> None:
        """Save this phantom to a *.pha file."""
        with open(path_to_pha, mode="w+", encoding="utf-8") as f:
            f.write(self.FORBILD_str)

    def to_cupy(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        *,
        out: cp.ndarray | None = None,
        supersamp_cubic_vox_wid: float | None = None,
        ssx: int | None = None,
        ssy: int | None = None,
        ssz: int | None = None,
        block: bool = True,
    ) -> cp.ndarray[tuple[int, int, int], np.dtype[np.float32]]:
        """Return a raster float32 cupy array by point-sampling. Supports supersampling for an anti-aliased raster."""
        # TODO: chunk the rasterization, so that it doesn't take forever  # ruff: ignore[line-contains-todo]
        # considering every object in every raster region!!
        return sample_FORBILD.sample_FORBILD(
            self.shapes,
            xs,
            ys,
            zs,
            out=out,
            supersamp_cubic_vox_wid=supersamp_cubic_vox_wid,
            ssx=ssx,
            ssy=ssy,
            ssz=ssz,
            block=block,
        )

    def get_bbox(
        self,
    ) -> tuple[
        np.ndarray[tuple[typing.Literal[3]], np.dtype[np.floating]],
        np.ndarray[tuple[typing.Literal[3]], np.dtype[np.floating]],
    ]:
        """Return a bounding box for this volume, like (np.array([minx,miny,minz]),np.array([maxx,maxy,maxz]))."""
        b: np.dtype[ks_bbox] = bboxes_FORBILD.overall_bbox(self.shapes)  # ty:ignore[invalid-type-arguments]
        xyz_min = np.array(
            [
                b["xyz_min"]["x"],
                b["xyz_min"]["y"],
                b["xyz_min"]["z"],
            ],
            dtype=np.float32,
        )
        xyz_max = np.array(
            [
                b["xyz_max"]["x"],
                b["xyz_max"]["y"],
                b["xyz_max"]["z"],
            ],
            dtype=np.float32,
        )
        return xyz_min, xyz_max

    @property
    def minxyz_maxxyz(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Bounding box, like ((minx,miny,minz),(maxx,maxy,maxz))."""
        bbox = self.get_bbox()
        return (tuple(bbox[0].tolist()), tuple(bbox[1].tolist()))  # ty: ignore[invalid-explicit-return]

    def prune_to_bbox(
        self,
        xyz_min: tuple[float, float, float]
        | np.ndarray[tuple[typing.Literal[3]], np.dtype[np.floating]],
        xyz_max: tuple[float, float, float]
        | np.ndarray[tuple[typing.Literal[3]], np.dtype[np.floating]],
    ) -> FBVolume:
        """Return a new FBVolume containing only the shapes relevant to the given bounding box."""
        # Handle float inputs
        xyz_min = np.array(xyz_min, dtype=np.float32)
        xyz_max = np.array(xyz_max, dtype=np.float32)

        accept_mask = np.ones(len(self.shapes), dtype=np.bool)
        bboxes: np.ndarray[tuple[int], np.dtype[ks_bbox]] = (  # ty:ignore[invalid-type-arguments]
            bboxes_FORBILD.bboxes_FORBILD_shapes(self.shapes, block=True).get()
        )
        # Prune away the pieces
        a = np.array(
            [b["xyz_max"]["x"] >= xyz_min[0] for b in bboxes], dtype=np.bool
        )
        accept_mask = np.logical_and(accept_mask, a)
        a = np.array(
            [b["xyz_max"]["y"] >= xyz_min[1] for b in bboxes], dtype=np.bool
        )
        accept_mask = np.logical_and(accept_mask, a)
        a = np.array(
            [b["xyz_max"]["z"] >= xyz_min[2] for b in bboxes], dtype=np.bool
        )
        accept_mask = np.logical_and(accept_mask, a)
        a = np.array(
            [b["xyz_min"]["x"] <= xyz_max[0] for b in bboxes], dtype=np.bool
        )
        accept_mask = np.logical_and(accept_mask, a)
        a = np.array(
            [b["xyz_min"]["y"] <= xyz_max[1] for b in bboxes], dtype=np.bool
        )
        accept_mask = np.logical_and(accept_mask, a)
        a = np.array(
            [b["xyz_min"]["z"] <= xyz_max[2] for b in bboxes], dtype=np.bool
        )
        accept_mask = np.logical_and(accept_mask, a)
        return FBVolume(self.shapes[accept_mask])

    def superimpose_onto(self, vol: FBVolume) -> FBVolume:
        """Superimpose this volume onto another."""
        return FBVolume(
            shapes=np.concatenate((vol.shapes, self.shapes), axis=0)
        )

    def to_numpy(
        self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray
    ) -> np.ndarray[tuple[int, int, int], np.dtype[np.float32]]:
        """Return a raster float32 numpy array by point-sampling. Supports supersampling for an anti-aliased raster."""
        return self.to_cupy(xs, ys, zs).get()

    @classmethod
    def _scale_shape_len(cls, shape, scale: float):  # ruff: ignore[missing-type-function-argument, missing-return-type-class-method]
        if scale == 1:
            return shape.copy()
        s = shape.copy()
        for key in ("cas1", "cas2", "cas3"):
            s[key]["dotprod"] *= scale
        for key in (
            "x",
            "y",
            "z",
            "r",
            "l",
            "dx",
            "dy",
            "dz",
            "r1",
            "r2",
        ):
            s[key] *= scale
        return s

    def scale_len(self, factor: float) -> None:
        """Scale up the lengths in the phantom by the given factor."""
        if factor != 1:
            self.shapes = np.array(
                [
                    FBVolume._scale_shape_len(shape, factor)
                    for shape in self.shapes
                ],
                dtype=fv.Shape,
            )

    @classmethod
    def _flip_shape(cls, shape, axis: int | str):  # ruff: ignore[missing-type-function-argument, missing-return-type-class-method]
        match axis:
            case 0 | "x":
                axis = "x"
                relevant_number_subkeys = ("x",)
            case 1 | "y":
                axis = "y"
                relevant_number_subkeys = ("y",)
            case 2 | "z":
                axis = "z"
                relevant_number_subkeys = ("z",)
            case _:
                msg = f"Unknown axis: {axis}"
                raise ValueError(msg)
        s = shape.copy()
        for key in ("cas1", "cas2", "cas3"):
            s[key]["axis"][axis] *= -1
        for key in relevant_number_subkeys:
            s[key] *= -1
        for key in (
            "axis",
            "a_x",
            "a_y",
            "a_z",
        ):
            s[key][axis] *= -1
        return s

    def flip(self, axis: int | str) -> None:
        """Flip the phantom along one of the three axes."""
        self.shapes = np.array(
            [FBVolume._flip_shape(shape, axis=axis) for shape in self.shapes],
            dtype=fv.Shape,
        )

    @classmethod
    def _translate_shape(cls, shape, axis: int | str, amount: float):  # ruff: ignore[missing-type-function-argument, missing-return-type-class-method]
        if amount == 0:
            return shape.copy()
        match axis:
            case 0 | "x":
                axis = "x"
                relevant_number_subkeys = ("x",)
            case 1 | "y":
                axis = "y"
                relevant_number_subkeys = ("y",)
            case 2 | "z":
                axis = "z"
                relevant_number_subkeys = ("z",)
            case _:
                msg = f"Unknown axis: {axis}"
                raise ValueError(msg)
        s = shape.copy()
        # First, translate the shape center
        for key in relevant_number_subkeys:
            s[key] += amount
        # Second, we need to translate the clipping planes
        for key in ("cas1", "cas2", "cas3"):
            s[key]["dotprod"] += amount * s[key]["axis"][axis]
        return s

    def translate(self, axis: int | str, amount: float) -> None:
        """Translate the phantom along the given axis, by the given amount."""
        if amount != 0:
            self.shapes = np.array(
                [
                    FBVolume._translate_shape(shape, axis=axis, amount=amount)
                    for shape in self.shapes
                ],
                dtype=fv.Shape,
            )

    @classmethod
    def _multiply_attenuation_shape(cls, shape, amount: float):  # ruff: ignore[missing-type-function-argument, missing-return-type-class-method]
        s = shape.copy()
        s["rho"] *= amount
        return s

    def multiply_attenuation(self, amount: float) -> None:
        """Multiply the phantom's attenuation coefficient by this amount."""
        if amount != 1:
            newshapes = self.shapes.copy()
            view = newshapes[:]["rho"]
            ne.evaluate(
                "view * amount",
                out=view,
                local_dict={"view": view, "amount": amount},
            )
            self.shapes = newshapes

    @classmethod
    def _shape_FORBIRD_str(cls, shape) -> str:  # ruff: ignore[missing-type-function-argument, complex-structure, invalid-function-name]
        type_int = shape["type"]
        id_to_str = {v: k for k, v in fv._dict_shape_name_to_type_num.items()}  # ruff: ignore[private-member-access]
        type_str = id_to_str[int(type_int)]
        ns = types.SimpleNamespace(
            {k: v for k, v in zip(shape.dtype.names, shape)}
        )
        cas1 = types.SimpleNamespace(
            {k: v for k, v in zip(ns.cas1.dtype.names, ns.cas1)}
        )
        cas1_axis = types.SimpleNamespace(
            {k: v for k, v in zip(cas1.axis.dtype.names, cas1.axis)}
        )
        cas2 = types.SimpleNamespace(
            {k: v for k, v in zip(ns.cas2.dtype.names, ns.cas2)}
        )
        cas2_axis = types.SimpleNamespace(
            {k: v for k, v in zip(cas2.axis.dtype.names, cas2.axis)}
        )
        cas3 = types.SimpleNamespace(
            {k: v for k, v in zip(ns.cas3.dtype.names, ns.cas3)}
        )
        cas3_axis = types.SimpleNamespace(
            {k: v for k, v in zip(cas3.axis.dtype.names, cas3.axis)}
        )
        cas_str = (
            (
                ""
                if cas1.mode == 0
                else (
                    " r({x},{y},{z})".format(**cas1_axis.__dict__)
                    + ("<" if cas1.mode == 1 else ">")
                    + "{dotprod}".format(**cas1.__dict__)
                )
            )
            + (
                ""
                if cas2.mode == 0
                else (
                    " r({x},{y},{z})".format(**cas2_axis.__dict__)
                    + ("<" if cas2.mode == 1 else ">")
                    + "{dotprod}".format(**cas2.__dict__)
                )
            )
            + (
                ""
                if cas3.mode == 0
                else (
                    " r({x},{y},{z})".format(**cas3_axis.__dict__)
                    + ("<" if cas3.mode == 1 else ">")
                    + "{dotprod}".format(**cas3.__dict__)
                )
            )
        )
        match type_str:
            case "Box":
                out = (
                    "{ [Box: "
                    + "x={x} y={y} z={z} dx={dx} dy={dy} dz={dz}".format(
                        **ns.__dict__
                    )
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cone":
                axis_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.axis.dtype.names, ns.axis)}
                )
                out = (
                    "{ [Cone: "
                    + "x={x} y={y} z={z} l={l} r1={r1} r2={r2}".format(
                        **ns.__dict__
                    )
                    + " axis({x},{y},{z})".format(**axis_ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cone_x":
                out = (
                    "{ [Cone_x: "
                    + "x={x} y={y} z={z} l={l} r1={r1} r2={r2}".format(
                        **ns.__dict__
                    )
                    + cas_str
                    + " ] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cone_y":
                out = (
                    "{ [Cone_y: "
                    + "x={x} y={y} z={z} l={l} r1={r1} r2={r2}".format(
                        **ns.__dict__
                    )
                    + cas_str
                    + " ] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cone_z":
                out = (
                    "{ [Cone_z: "
                    + "x={x} y={y} z={z} l={l} r1={r1} r2={r2}".format(
                        **ns.__dict__
                    )
                    + cas_str
                    + " ] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cylinder":
                axis_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.axis.dtype.names, ns.axis)}
                )
                out = (
                    "{ [Cylinder: "
                    + "x={x} y={y} z={z} l={l} r={r}".format(**ns.__dict__)
                    + " axis({x},{y},{z})".format(**axis_ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cylinder_x":
                out = (
                    "{ [Cylinder_x: "
                    + "x={x} y={y} z={z} l={l} r={r}".format(**ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cylinder_y":
                out = (
                    "{ [Cylinder_y: "
                    + "x={x} y={y} z={z} l={l} r={r}".format(**ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Cylinder_z":
                out = (
                    "{ [Cylinder_z: "
                    + "x={x} y={y} z={z} l={l} r={r}".format(**ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Ellipsoid":
                out = (
                    "{ [Ellipsoid: "
                    + "x={x} y={y} z={z} dx={dx} dy={dy} dz={dz}".format(
                        **ns.__dict__
                    )
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Ellipsoid_free":
                a_x_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.a_x.dtype.names, ns.a_x)}
                )
                a_y_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.a_y.dtype.names, ns.a_y)}
                )
                a_z_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.a_z.dtype.names, ns.a_z)}
                )
                out = (
                    "{ [Ellipsoid_free: "
                    + "x={x} y={y} z={z} dx={dx} dy={dy} dz={dz}".format(
                        **ns.__dict__
                    )
                    + " a_x({x},{y},{z})".format(**a_x_ns.__dict__)
                    + " a_y({x},{y},{z})".format(**a_y_ns.__dict__)
                    + " a_z({x},{y},{z})".format(**a_z_ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Ellipt_Cyl":
                a_x_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.a_x.dtype.names, ns.a_x)}
                )
                a_y_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.a_y.dtype.names, ns.a_y)}
                )
                axis_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.axis.dtype.names, ns.axis)}
                )
                out = (
                    "{ [Ellipt_Cyl: "
                    + "x={x} y={y} z={z} l={l} dx={dx} dy={dy} dz={dz}".format(
                        **ns.__dict__
                    )
                    + " a_x({x},{y},{z})".format(**a_x_ns.__dict__)
                    + " a_y({x},{y},{z})".format(**a_y_ns.__dict__)
                    + " axis({x},{y},{z})".format(**axis_ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Sphere":
                out = (
                    "{ [Sphere: "
                    + "x={x} y={y} z={z} r={r}".format(**ns.__dict__)
                    + cas_str
                    + " ] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Ellipt_Cyl_x":
                axis_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.axis.dtype.names, ns.axis)}
                )
                out = (
                    "{ [Ellipt_Cyl_x: "
                    + "x={x} y={y} z={z} l={l} dy={dy} dz={dz}".format(
                        **ns.__dict__
                    )
                    + " axis({x},{y},{z})".format(**axis_ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Ellipt_Cyl_y":
                axis_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.axis.dtype.names, ns.axis)}
                )
                out = (
                    "{ [Ellipt_Cyl_y: "
                    + "x={x} y={y} z={z} l={l} dx={dx} dz={dz}".format(
                        **ns.__dict__
                    )
                    + " axis({x},{y},{z})".format(**axis_ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case "Ellipt_Cyl_z":
                axis_ns = types.SimpleNamespace(
                    {k: v for k, v in zip(ns.axis.dtype.names, ns.axis)}
                )
                out = (
                    "{ [Ellipt_Cyl_z: "
                    + "x={x} y={y} z={z} l={l} dx={dx} dy={dy}".format(
                        **ns.__dict__
                    )
                    + " axis({x},{y},{z})".format(**axis_ns.__dict__)
                    + cas_str
                    + "] rho={rho}".format(**ns.__dict__)
                    + " }"
                )
            case _:
                raise NotImplementedError()
        return out
