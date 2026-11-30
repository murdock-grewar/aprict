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

"""Partition a ProjGeom .json file into a series of ProjGeom .json files in a new directory."""

import pathlib
import types

import click
import click_extra as ce

from ..cb import flatpanel as cbfp

_progdesc = "Partition a ProjGeom .json file into a series of ProjGeom .json files in a new directory."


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
    metavar="projgeom.json",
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
    pg: cbfp.ProjGeom = cbfp.ProjGeom.load(args.input)
    pgs: list[cbfp.ProjGeom] = pg.partitioned(args.partition_size)
    cbfp.ProjGeom.save_list(pgs, new_dir=args.output)
