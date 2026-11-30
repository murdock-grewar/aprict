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

"""Partition a projections .npy file into a series of projection .npy files in a new directory."""

import pathlib
import types

import click
import click_extra as ce
import numpy as np

from .. import logtools
from ..lib import ne_tools

_progdesc = "Partition a projections .npy file into a series of projection .npy files in a new directory."


@ce.command(
    params=None,
    help=_progdesc,
    context_settings={
        "show_default": True,
        "show_choices": True,
        "terminal_width": None,
        "max_content_width": 300,
    },
)
@ce.option(
    "--input",
    "-i",
    required=True,
    type=click.Path(
        path_type=pathlib.Path,
        allow_dash=False,
        file_okay=True,
        dir_okay=False,
        writable=False,  # don't need write access
    ),
    metavar="projs.npy",
)
@ce.option(
    "--output",
    "-o",
    required=True,
    # Note that setting file_okay=False and dir_okay=False causes it to only accept uncreated paths
    type=click.Path(
        path_type=pathlib.Path,
        writable=True,
        file_okay=False,
        dir_okay=False,
        allow_dash=False,
    ),
)
@ce.option(
    "--partition-size",
    "--psize",
    "-p",
    required=True,
    type=click.INT,
)
def main(**kwargs) -> None:  # ruff: ignore[missing-type-kwargs]
    """Parse input arguments using click."""
    args = types.SimpleNamespace(**kwargs)
    main_from_args(args)


def validate_args(args: types.SimpleNamespace) -> None:
    """Validate input arguments."""
    if args.partition_size <= 0:
        msg = "--partition-size must be a positive integer."
        raise ce.UsageError(msg)


def main_from_args(args: types.SimpleNamespace) -> None:  # ruff: ignore[undocumented-public-function]
    projs: np.memmap = np.lib.format.open_memmap(args.input, mode="r")
    p: int = args.partition_size
    projs_dir: pathlib.Path = args.output
    projs_dir.mkdir(exist_ok=False)
    nfiles: int = (projs.shape[0] + (p - 1)) // p
    ndigits: int = len(str(nfiles - 1))

    tot_bytes_to_copy: int = projs.size * projs.itemsize

    fn_index: int = 0
    start: int = min(0, projs.shape[0])
    stop: int = min(p, projs.shape[0])
    with logtools.ProgressBar(
        desc="Copying data...",
        maxval=tot_bytes_to_copy,
        unit_is_bytes=True,
        logger=None,
        persist=True,
        show_gpu_usage=False,  # GPU is not used for this
    ) as pbar:
        bytes_copied: int = 0
        while start < projs.shape[0]:
            projs_view: np.memmap = projs[
                slice(start, stop), ...
            ]  # ty is bugged. This is a np.memmap.  # ty: ignore[invalid-assignment]
            fn = f"projs_{fn_index:0{ndigits}d}.npy"
            out: np.memmap = np.lib.format.open_memmap(
                projs_dir.joinpath(fn),
                dtype=projs_view.dtype,
                shape=projs_view.shape,
                mode="w+",
            )
            tot_bytes_in_file: int = projs_view.size * projs_view.itemsize
            for bytes_completed_in_file in ne_tools.fastcopy_arr_yieldprogress(
                src=projs_view, dst=out
            ):
                pbar.update_to(bytes_copied + bytes_completed_in_file)
            start = min(start + p, projs.shape[0])
            stop = min(stop + p, projs.shape[0])
            fn_index += 1
            bytes_copied += tot_bytes_in_file
