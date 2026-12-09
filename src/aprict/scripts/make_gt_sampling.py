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

"""Script to rasterize a FORBILD phantom. (The raster must fit in VRAM.)"""  # ruff: ignore[missing-trailing-period]

import logging
import pathlib
import types

import click
import click_extra as ce
import cloup
import numpy as np
import rich.console

from .. import FBVolume, Volume, logtools
from ..lib import click_tools, import_tools
from . import shared

# Try to load some modules
try:
    from .. import liveplot  # ruff: ignore[unused-import]

    _mod_avail_liveplot = True
except ModuleNotFoundError:
    _mod_avail_liveplot = False

try:
    from ..lib import ng_tools

    _mod_avail_neuroglancer = True
except ModuleNotFoundError:
    _mod_avail_neuroglancer = False

from .. import imview, lib

_mod_avail_imview = imview._pyqtgraph_installed  # ruff: ignore[private-member-access]


_progdesc = "Rasterize a FORBILD phantom. (The raster must fit in VRAM.)"


def _preprocess_phantom(v: FBVolume, args: types.SimpleNamespace) -> FBVolume:
    v.scale_len(args.scale_vol_len)
    v.multiply_attenuation(args.multiply_attenuation)
    # Make sure to apply flips first, then volpos afterwards. This keeps
    # _some_ level of consistency between this and the project/recon scripts.
    if args.flip_x:
        v.flip(axis="x")
    if args.flip_y:
        v.flip(axis="y")
    if args.flip_z:
        v.flip(axis="z")
    v.translate(axis="z", amount=args.translate_vol[2])
    return v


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
@ce.option_group(
    "required options",
    ce.option(
        "--voxwid",
        metavar="1.0",
        type=float,
        help="The cubic voxel width, in the same distance units as the projection data is specified in projgeom.json.",
        required=True,
    ),
    ce.option(
        "--volshape",
        metavar="'(nX,nY,nZ)'",
        type=lib.click_tools.IntTupleArgTypeFactory(numints=3),
        help="Dimensions of the voxel grid on which to reconstruct.",
        required=True,
    ),
    ce.option(
        "--ssx",
        type=int,
        default=1,
        help="Sample this many x positions within a voxel. (Multplies to a sample grid that is ssx*ssy*ssz times large.)",
    ),
    ce.option(
        "--ssy",
        type=int,
        default=1,
        help="Sample this many y positions within a voxel. (Multplies to a sample grid that is ssx*ssy*ssz times large.)",
    ),
    ce.option(
        "--ssz",
        type=int,
        default=1,
        help="Sample this many z positions within a voxel. (Multplies to a sample grid that is ssx*ssy*ssz times large.)",
    ),
)
@ce.option_group(
    "phantom specification",
    ce.option(
        "--phantom",
        metavar="vol.pha",
        type=click.Path(path_type=pathlib.Path),
        help="Path to the FORBILD phantom.",
    ),
    ce.option(
        "--phantom-preset",
        type=click.Choice(shared.PhantomPreset),
        help="Choose from among a set of preset phantoms.",
    ),
    constraint=cloup.constraints.RequireExactly(1),
)
@ce.option_group(
    "random seeds",
    ce.option(
        "--seed-vol",
        default=1,
        type=click_tools.MaybeType(click.INT),
        help="Seed to use for generating the volume preset, if applicable.",
    ),
    help="Seeds to use for random number generation. Set an option to None to use a pseudorandom seed.",
)
@ce.option_group(
    "geometry options",
    ce.option(
        "--volpos",
        metavar="'(0.,0.,0.)'",
        type=lib.click_tools.FloatTupleArgTypeFactory(numfloats=3),
        help="Position of the middle of the rasterized volume. This takes place after transforming the input phantom.",
        default=(0.0, 0.0, 0.0),
    ),
)
@ce.option_group(
    "phantom preprocessing",
    ce.option(
        "--multiply-attenuation",
        default=1.0,
        type=click.FLOAT,
        help="Multiplies the phantom's attenuation by this amount.",
    ),
    ce.option(
        "--scale-vol-len",
        type=click.FLOAT,
        default=1.0,
        help="Multiply the length scale used in the volume by this amount. Takes effect BEFORE translations with --translate-vol. E.g. if the volume is recorded with the units of distance as cm, then using --scale-vol-len 10 will change it to mm. The attenuation coefficient will also change, so to preserve the same coefficient, one would also have to supply --multiply-attenuation 0.1.",
    ),
    ce.option(
        "--flip-x",
        type=bool,
        default=False,
        help="Flip the phantom about the yz plane, before translating.",
    ),
    ce.option(
        "--flip-y",
        type=bool,
        default=False,
        help="Flip the phantom about the xz plane, before translating.",
    ),
    ce.option(
        "--flip-z",
        type=bool,
        default=False,
        help="Flip the phantom about the xy plane, before translating.",
    ),
    ce.option(
        "--translate-vol",
        type=click_tools.FloatTupleArgTypeFactory(numfloats=3),
        default=(
            0.0,
            0.0,
            0.0,
        ),
        help="Translate the volume by (x,y,z).",
    ),
    help="Options to preprocess the input phantom. The preprocessed phantom will be saved to the output directory.",
)
@ce.option_group(
    "I/O options",
    ce.option(
        "--output",
        # Note that setting file_okay=False and dir_okay=False causes it to only accept uncreated paths
        type=lib.click_tools.MaybeType(
            click.Path(
                path_type=pathlib.Path,
                writable=True,
                file_okay=False,
                dir_okay=False,
            )
        ),
        default=None,
        help="Path to a new directory to create and place output artefacts and log files.",
    ),
    ce.option(
        "--verbosity",
        type=click.Choice(logtools.LogLevel),
        default=logtools.LogLevel.WARN,
        help="The verbosity of output logging to stderr. Log files will not be affected by this setting.",
    ),
    ce.option(
        "--plotmin",
        "--pmin",
        metavar="0.0",
        type=lib.click_tools.MaybeType(click.FLOAT),
        default="None",
        help="The minimum for the plotting range. Set to None to select minimum value in each plot.",
    ),
    ce.option(
        "--plotmax",
        "--pmax",
        metavar="1.0",
        type=lib.click_tools.MaybeType(click.FLOAT),
        default="None",
        help="The maximum for the plotting range. Set to None to select maximum value in each plot.",
    ),
    ce.option(
        "--plot-mode",
        type=click.Choice(shared.PlotMode),
        default=shared.PlotMode.NONE,
        help="How to plot.",
    ),
    ce.option(
        "--web-port",
        type=click.INT,
        default=8080,
        help="Port to use for serving things via a web interface, if applicable.",
    ),
)
def main(**kwargs) -> None:  # ruff: ignore[missing-type-kwargs]
    """Parse input arguments using click."""
    args = types.SimpleNamespace(**kwargs)
    main_from_args(args)


def validate_args(args: types.SimpleNamespace) -> None:
    """Validate a set of args."""
    # Ensure that the output directory doesn't already exist
    if args.output is not None and args.output.exists():
        msg = f"Output path '{args.output!s}' already exists."
        raise ce.UsageError(msg)

    if not args.output and args.plot_mode is shared.PlotMode.NONE:
        msg = "No output directory specified and no plotting option chosen. There is no point running the recon."
        raise ce.UsageError(msg)

    if args.ssx <= 0 or args.ssy <= 0 or args.ssz <= 0:
        msg = "--ssx, --ssy and --ssz must be positive integers."
        raise ce.UsageError(msg)

    if args.plot_mode is shared.PlotMode.PYQTGRAPH and not _mod_avail_imview:
        msg = "Cannot use --plot-mode PYQTGRAPH because the relevant modules are not installed."
        raise ce.UsageError(msg)

    if (
        args.plot_mode is shared.PlotMode.NEUROGLANCER
        and not _mod_avail_neuroglancer
    ):
        msg = "Cannot use --plot-mode NEUROGLANCER because the relevant modules are not installed."
        raise ce.UsageError(msg)


def main_from_args(args: types.SimpleNamespace) -> None:
    """Run the script."""
    # Validate args
    validate_args(args)

    artefact_path = args.output
    artefact_path and artefact_path.mkdir(exist_ok=False)

    ##########################################################
    ##################### Logging setup ######################
    ##########################################################
    # Purge any existing root logger handlers.
    # This step is necessary as a hotfix to prevent badly-behaved imports from adding
    # their own root logger handlers.
    import_tools.purge_root_loggers()
    # Prevent root logger from squashing child loggers from outputting
    logging.root.setLevel(logging.NOTSET)
    # Create custom logger object
    logger = logtools.make_logger(
        path=artefact_path, stderr_loglevel=args.verbosity
    )
    logger.info(f"Currently executing file: '{__file__}'")
    logger.info("Complete list of arguments passed to this method:")
    keys = sorted(args.__dict__.keys())
    for k in keys:
        v = args.__dict__[k]
        logger.info(f"    '{k:s}' value: '{v!s:s}'")

    # Set up the rich console object
    # Needed for showing spinners , etc.
    rich_console = rich.console.Console(stderr=True)

    ##########################################################
    ################## Prepare the phantom ###################
    ##########################################################
    # Load the phantom
    msg = "Loading the phantom..."
    logger.info(msg)
    if args.phantom_preset is not None:
        v = shared.ph_preset_to_phantom(
            args.phantom_preset, seed=args.seed_vol
        )
    else:
        v = FBVolume.load(args.phantom)
    msg = "Transforming the phantom..."
    logger.info(msg)
    with rich_console.status(msg, spinner="dots"):
        v = _preprocess_phantom(v, args)

    ##########################################################
    ################# Rasterize the phantom ##################
    ##########################################################

    # To avoid code divergence, let's initialise a dummy volume
    # that will decide on the xs, ys, zs.
    dummy_vol: Volume = Volume.zeros(
        args.volshape,
        voxwid=args.voxwid,
        dtype=np.dtype(np.float32),
        pos_c=args.volpos,
        initialize_texture=False,  # just a dummy volume. Don't try to allocate room on the GPU for it.
        order="F",
    )

    # Prune the FBVolume
    msg = "Pruning the FBVolume to the bounding box of the raster region."
    logger.debug(msg)
    v = v.prune_to_bbox(*dummy_vol.minxyz_maxxyz)

    xs, ys, zs = dummy_vol.xs_ys_zs
    msg = "Rasterizing phantom..."
    logger.info(msg)
    with rich_console.status(msg, spinner="dots"):
        v_raster_cp = v.to_cupy(
            xs=xs,
            ys=ys,
            zs=zs,
            supersamp_cubic_vox_wid=args.voxwid,
            ssx=args.ssx,
            ssy=args.ssy,
            ssz=args.ssz,
            block=True,
        )
    # Transfer to RAM
    msg = "Transferring to RAM..."
    logger.debug(msg)
    with rich_console.status(msg, spinner="dots"):
        v_raster_np = v_raster_cp.get()
        del v_raster_cp  # allow VRAM to be freed up, if necessary

    msg = "Done rasterizing."
    logger.info(msg)

    ##########################################################
    ################### Output artefacts #####################
    ##########################################################
    if artefact_path is not None:
        msg = "Saving raster to disk..."
        logger.info(msg)
        with rich_console.status(msg, spinner="dots"):
            x = v_raster_np
            # Save the volume as a .npy file
            raster_path = artefact_path.joinpath("raster.npy")
            lib.ne_tools.save(raster_path, x, flush=True)
            msg = "Full volume now saved to disk."
            logger.debug(msg)
            # Now get rid of the temporary files, if applicable
            # Save slices
            for axis, axis_str in enumerate("xyz"):
                msg = f"Saving '{axis_str}' slice..."
                logger.debug(msg)
                save_path_sl = artefact_path
                arr_slice = imview.save_volslice(
                    save_path_sl.joinpath(
                        "midslice_" + axis_str + "_" + "raster" + ".png"
                    ),
                    x,
                    axis=axis,
                    index_of_slice=x.shape[axis] // 2,
                    pmin=args.plotmin,
                    pmax=args.plotmax,
                )
                imview.save_volslice(
                    save_path_sl.joinpath(
                        "midslice_"
                        + axis_str
                        + "_fullrange_"
                        + "raster"
                        + ".png"
                    ),
                    arr_slice,
                    axis=axis,
                    index_of_slice=0,
                    pmin=arr_slice.min(),
                    pmax=arr_slice.max(),
                )

    ##########################################################
    ################### Interactive plot #####################
    ##########################################################
    match args.plot_mode:
        case shared.PlotMode.NONE:
            pass
        case shared.PlotMode.PYQTGRAPH:
            msg = "Displaying plot..."
            logger.info(msg)
            with rich_console.status(msg, spinner="dots10"):
                imview.plot_volume(
                    v_raster_np,
                    title="Filtered volume",
                    plotmin=args.plotmin,
                    plotmax=args.plotmax,
                )
                imview.plot_volume(
                    v_raster_np.transpose((2, 1, 0)),
                    title="Filtered volume",
                    plotmin=args.plotmin,
                    plotmax=args.plotmax,
                )
        case shared.PlotMode.NEUROGLANCER:
            msg = "Displaying plot..."
            logger.info(msg)
            with ng_tools.ArrayViewer3D(
                v_raster_np,
                plotmin=args.plotmin,
                plotmax=args.plotmax,
                port=args.web_port,
                voxwid=args.voxwid,
                wait_for_input_before_exit_prompt=None,
            ) as av:
                msg = f"Displaying plot at URL: {av.url} ..."
                logger.info(msg)
                with rich_console.status(
                    msg + " press Enter to quit.", spinner="dots10"
                ):
                    input()
