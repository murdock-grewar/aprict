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

import enum
from typing import TYPE_CHECKING

import numpy as np

from .. import phantoms

if TYPE_CHECKING:
    from .. import FBVolume


class PhantomPreset(enum.Enum):
    HEAD = 1
    ROCK_CAN = 2
    UNIT_Z_CYL = 3
    TALLY_HALL = 4


def ph_preset_to_phantom(preset: PhantomPreset, seed: int) -> FBVolume:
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
    FP16 = 1
    FP32 = 2
    FP64 = 3


class PlotMode(enum.Enum):
    NONE = 1
    PYQTGRAPH = 2
    NEUROGLANCER = 3


def outdtype_to_dtype(
    outdt: OutputDtype,
) -> type[np.float16 | np.float32 | np.float64]:
    match outdt:
        case OutputDtype.FP16:
            return np.float16
        case OutputDtype.FP32:
            return np.float32
        case OutputDtype.FP64:
            return np.float64
        case _:
            raise ValueError()
