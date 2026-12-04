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
"""Shared tools used by the CLI scripts."""

import dataclasses
import enum
from typing import TYPE_CHECKING

import numpy as np

from .. import phantoms

if TYPE_CHECKING:
    from .. import FBVolume
    from ..cb import flatpanel as cbfp


class PhantomPreset(enum.Enum):
    """Phantom presets."""

    HEAD = 1
    ROCK_CAN = 2
    UNIT_Z_CYL = 3
    TALLY_HALL = 4


def ph_preset_to_phantom(preset: PhantomPreset, seed: int) -> FBVolume:
    """Resolve a phantom preset and a random seed into the generated phantom."""
    match preset:
        case PhantomPreset.HEAD:
            v = phantoms.FORBILD.HeadPhantom()
            v.multiply_attenuation(
                0.0184
            )  # convert from multiples of water to a reasonable attenuation, corresponding to an X-ray energy of ~80 keV.
            return v
        case PhantomPreset.ROCK_CAN:
            return phantoms.FORBILD.RockCanisterAlWithHoles()
        case PhantomPreset.UNIT_Z_CYL:
            return phantoms.FORBILD.UnitCyl_z()
        case PhantomPreset.TALLY_HALL:
            return phantoms.FORBILD.DiscResolutionPhantom(
                4,
                radius=2.95,
                rho=0.20,
                g2=10,
                alternate_with_g2=False,
                randomise_parity=True,
                seed=seed,
            )
        case _:
            raise ValueError()


class OutputDtype(enum.Enum):
    """Convert the output array to this datatype."""

    FP16 = 1
    FP32 = 2
    FP64 = 3


class PlotMode(enum.Enum):
    """Plotting configurations."""

    NONE = 1
    PYQTGRAPH = 2
    NEUROGLANCER = 3


def outdtype_to_dtype(
    outdt: OutputDtype,
) -> type[np.float16 | np.float32 | np.float64]:
    """Resolve an OutputDtype enum object into a numpy dtype."""
    match outdt:
        case OutputDtype.FP16:
            return np.float16
        case OutputDtype.FP32:
            return np.float32
        case OutputDtype.FP64:
            return np.float64
        case _:
            raise ValueError()


def slice_pgs_mms(
    pgs_in: list[cbfp.ProjGeom],
    proj_mms: list[np.memmap],
    *,
    sl: slice[int | None, int | None, None] | None,
) -> tuple[list[cbfp.ProjGeom], list[np.memmap]]:
    """Return sliced copies of the input ProjGeoms, and sliced views of the input memmaps."""
    # Slice the list of ProjGeom objects.
    pgs: list[cbfp.ProjGeom] = []
    data_mm_s: list[np.memmap] = []
    slice_projs = slice(None, None) if sl is None else sl
    start, stop = slice_projs.start, slice_projs.stop
    index_current: int = 0
    for _, (pg, proj_mm) in enumerate(zip(pgs_in, proj_mms)):
        pg_slice = slice(
            0 if start is None else max(0, start - index_current),
            pg.num_projs if stop is None else max(0, stop - index_current),
        )
        pg_sliced = pg.sliced(pg_slice)
        if pg_sliced.num_projs > 0:
            pgs.append(pg_sliced)
            data_mm_s.append(
                proj_mm[
                    pg_slice
                ]  # there is no typing error here, I believe. # ty: ignore[invalid-argument-type]
            )
        index_current += pg.num_projs

    return pgs, data_mm_s


def autorange_pgs(pgs: list[cbfp.ProjGeom]) -> list[cbfp.ProjGeom]:
    """Return an autoranged copy of the input ProjGeom objects."""
    zs_max = float(max(pg.source_pos[:, 2].max() for pg in pgs))
    zs_min = float(min(pg.source_pos[:, 2].min() for pg in pgs))
    return [
        pg.translated(
            x=0,
            y=0,
            z=-(zs_min + zs_max) / 2,
        )
        for pg in pgs
    ]


def flip_pgs(
    pgs: list[cbfp.ProjGeom],
    *,
    flip_x: bool = False,
    flip_y: bool = False,
    flip_z: bool = False,
) -> list[cbfp.ProjGeom]:
    """Return flipped copies of the ProjGeoms."""
    return [
        pg.flipped(flip_x=flip_x, flip_y=flip_y, flip_z=flip_z) for pg in pgs
    ]


def rotate_pgs(
    pgs: list[cbfp.ProjGeom],
    *,
    rotate_xy: float,
) -> list[cbfp.ProjGeom]:
    """Return rotated copies of the ProjGeoms."""
    return [pg.rotated(xy_rads=rotate_xy) for pg in pgs]


def transform_pgs(
    pgs: list[cbfp.ProjGeom],
    *,
    autorange_z: bool,
    flip_x: bool,
    flip_y: bool,
    flip_z: bool,
    rotate_xy: float,
) -> list[cbfp.ProjGeom]:
    """Output a transformed copy of the input ProjGeoms."""
    if autorange_z:
        pgs = autorange_pgs(pgs)
    pgs = flip_pgs(pgs, flip_x=flip_x, flip_y=flip_y, flip_z=flip_z)
    pgs = rotate_pgs(pgs, rotate_xy=rotate_xy)
    return pgs  # ruff: ignore[unnecessary-assign]


@dataclasses.dataclass(kw_only=True)
class CylGeomInfo:
    """A dataclass to encapsulate the geometry of a cylindrical scan."""

    # The basic input geometry and data, preprocessed
    pgs: list[cbfp.ProjGeom]
    data_mm_s: list[np.memmap]

    # Cylinder geometry parameters
    zs_min: float
    zs_max: float
    R: float
    L: float
    vartheta_v: (
        float  # half-angle subtended by left/right-most column of detector
    )
    vartheta_h: float  # half-angle subtended by middle row of detector

    pixwid: float
    pixhei: float
    nu: int
    nv: int

    @classmethod
    def create(
        cls,
        *,
        pgs_in: list[cbfp.ProjGeom],
        proj_mms: list[np.memmap],
        slice_projs: slice[int | None, int | None, None] | None,
        autorange_z: bool,
        flip_x: bool,
        flip_y: bool,
        flip_z: bool,
        rotate_xy: float,
    ) -> CylGeomInfo:
        """Instantiate a CylGeomInfo object from inputs."""
        pgs, data_mm_s = slice_pgs_mms(pgs_in, proj_mms, sl=slice_projs)
        pgs = transform_pgs(
            pgs,
            autorange_z=autorange_z,
            flip_x=flip_x,
            flip_y=flip_y,
            flip_z=flip_z,
            rotate_xy=rotate_xy,
        )

        # Validate input geometries
        # NOTE: this is currently very stringent--- more than it needs to be. I just want to make sure that the projections input to this method are consistent with a standard flat-panel geometry.
        pg0 = pgs[0]
        nu: int = int(pg0.nu[0])
        nv: int = int(pg0.nv[0])
        pixwid: float = float(np.linalg.norm(pg0.det_uvec[0], axis=0))
        pixhei: float = float(np.linalg.norm(pg0.det_vvec[0], axis=0))
        R: float = float(  # ruff: ignore[non-lowercase-variable-in-function]
            np.linalg.norm(pg0.source_pos[0, 0:2])
        )  # TODO: support cylindrical trajectories where the axis of the cylinder is not on the z axis. It could be offset.  # ruff: ignore[line-contains-todo]
        L: float = (  # ruff: ignore[non-lowercase-variable-in-function]
            R + float(np.linalg.norm(pg0.det_pos[0, 0:2]))
        )  # TODO: support cylindrical trajectories where the axis of the cylinder is not on the z axis. It could be offset.  # ruff: ignore[line-contains-todo]
        for pg in pgs:
            if len(pg.projs_list_shape) != 1:
                msg = f"Input projection geometry has a non-flat shape: {pg.projs_list_shape}. This isn't supported by this script."
                raise NotImplementedError(msg)
            if not np.all(pg.nu == nu):
                msg = "Inconsistent horizontal resolution of detector."
                raise NotImplementedError(msg)
            if not np.all(pg.nv == nv):
                msg = "Inconsistent vertical resolution of detector."
                raise NotImplementedError(msg)
            pixwids = np.linalg.norm(pg.det_uvec, axis=1)
            if not np.all(np.isclose(pixwids, pixwid)):
                msg = "Inconsistent pixel widths of detector."
                raise NotImplementedError(msg)
            pixheis = np.linalg.norm(pg.det_vvec, axis=1)
            if not np.all(np.isclose(pixheis, pixhei)):
                msg = "Inconsistent pixel heights of detector."
                raise NotImplementedError(msg)
            Rs = np.linalg.norm(pg.source_pos[:, 0:2], axis=1)  # ruff: ignore[non-lowercase-variable-in-function]
            if not np.all(np.isclose(Rs, R)):
                msg = "Inconsistent source radius."
                raise NotImplementedError(msg)
            Ls = Rs + np.linalg.norm(pg.det_pos[:, 0:2], axis=1)  # ruff: ignore[non-lowercase-variable-in-function]
            if not np.all(np.isclose(Ls, L)):
                msg = "Inconsistent source-to-detector length."
                raise NotImplementedError(msg)

        # Compute vartheta_v and friends
        dethei = nv * pixhei
        detwid = nu * pixwid
        vartheta_v = np.arctan2(
            dethei / 2 - pixhei / 2,
            np.sqrt(np.square(L) + np.square(detwid / 2 - pixwid / 2)),
        )
        vartheta_h = np.arctan2(
            detwid / 2 - pixwid / 2,
            L,
        )

        zs_max = float(max(pg.source_pos[:, 2].max() for pg in pgs))
        zs_min = float(min(pg.source_pos[:, 2].min() for pg in pgs))
        return cls(
            pgs=pgs,
            data_mm_s=data_mm_s,
            zs_min=zs_min,
            zs_max=zs_max,
            R=R,
            L=L,
            vartheta_v=vartheta_v,
            vartheta_h=vartheta_h,
            pixwid=pixwid,
            pixhei=pixhei,
            nu=nu,
            nv=nv,
        )
