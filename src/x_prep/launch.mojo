# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE OP WORD'S GENERIC LAUNCH ON THE DEVICE, OF ANY FAMILY (out of x_prep/device.mojo, lane w956, 2026-12-27; the device twin of
x_prep/host/stages.mojo): `_launch_kind[K]`, for the single library's dispatch (x_prep/seam_launch.mojo) and for one kernel
compiled alone (tools/ops/metal_isolate.py --prep-op). The stage kernels stand in seven files, one a group of families (audit
w956a, lanes w962 and w969): x_prep/launch_base.mojo, x_prep/launch_ktests.mojo, x_prep/launch_laws.mojo,
x_prep/launch_functions.mojo, x_prep/launch_censored.mojo, x_prep/launch_fits.mojo and x_prep/launch_sums.mojo; the tails of the KS
tests and of the scores, no program's stages, in x_prep/launch_ks_tail.mojo and x_prep/launch_score_tail.mojo.

WHAT IT COSTS TO COMPILE. A kernel is a module of its own that holds a copy of every function it reaches, and the compiler
builds every kernel of a library before it hands the first to the device's tools. Unit prep held them all: about 1,300 kernels
and some 10 GiB of compiler memory on the laptop that builds the Apple library, and more than its 16 GiB once a continuous law
was six kernels (lane w952). A split library compiles them by ranges of op words in stack units of their own
(core/device_launch_ranges.mojo), each of which imports the one of the files that holds its range, never this one. Neither
x_prep/device.mojo nor x_prep/host/program.mojo imports a family's unit file any more: an edit of a family's kernel rebuilds the
units that launch it, not unit prep."""
from max.gpu.host import DeviceContext
from core.law_all import AllLaws
from core.prep_stage_words import SE_BASE, SF_BASE, SH_FIRST, SK_FIRST, SK_ROWS, SU_BASE, SX_PLACE
from x_prep.common import FP, IP
from x_prep.launch_base import base_launch
from x_prep.launch_censored import censored_launch
from x_prep.launch_fits import fits_launch
from x_prep.launch_functions import functions_launch
from x_prep.launch_ktests import ktests_launch
from x_prep.launch_laws import laws_launch
from x_prep.launch_sums import sums_launch


@always_inline
def _launch_kind[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K: its group's launcher, chosen at compile time (one call, as when the kernels were one file)."""
    comptime if K < SK_FIRST:
        base_launch[K](ctx, f, q, total)
    elif K < SK_ROWS:
        ktests_launch[K](ctx, f, q, total)
    elif K < SF_BASE:
        laws_launch[AllLaws, K](ctx, f, q, total)
    elif K >= SX_PLACE:
        censored_launch[AllLaws, K](ctx, f, q, total)
    elif K >= SE_BASE and K < SU_BASE:
        functions_launch[K](ctx, f, q, total)
    elif K < SH_FIRST:
        fits_launch[K](ctx, f, q, total)
    else:
        sums_launch[K](ctx, f, q, total)
