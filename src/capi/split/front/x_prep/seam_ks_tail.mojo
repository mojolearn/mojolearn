# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_ks_tail.mojo IN A SPLIT BUILD (lane w962, 2026-12-27; staged over it by tools/ops/capi_split.py, overlay
"x_prep/seam_ks_tail.mojo", for the front and every unit): the same name over the device launches' table of addresses
(x_prep/seam_launch.mojo, whose split form is staged beside this one): one table lookup, one load and two calls, once a call of the
test. The launch's op word is behind every program's (core/prep_stage_words.mojo KS_TAIL_WORD); unit launchlawslast compiles the
kernel, beside the rows of the law it reads. Imports no kernel and no law."""
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_KS_TAIL
from x_prep.seam_launch import seam_launch_admit, seam_launch_run, seam_launch_scratch, seam_launches


def seam_ks_tail_device(ctx: DeviceContext, tests: Int, f: MutPointer[Float32, MutAnyOrigin],
                        q: MutPointer[Int32, MutAnyOrigin]) raises:
    var table = seam_launches()
    seam_launch_admit(table, DEVICE_LAUNCH_KS_TAIL)
    var scratch = seam_launch_scratch()
    # (hq, the stage's words on the host, is read by a law's row alone: this launch gets the device address in its place)
    seam_launch_run(table, scratch, DEVICE_LAUNCH_KS_TAIL, q, ctx, f, q, tests)
