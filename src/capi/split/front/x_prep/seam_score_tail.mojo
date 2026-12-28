# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_score_tail.mojo IN A SPLIT BUILD (lane w969, 2026-12-27; staged over it by tools/ops/capi_split.py, overlay
"x_prep/seam_score_tail.mojo", for the front and every unit): the same name over the device launches' table of addresses
(x_prep/seam_launch.mojo, whose split form is staged beside this one): one table lookup, one load and two calls, once a call or
stage that has such a p-value. The launches' op words are behind every program's (core/prep_stage_words.mojo GAMMA_TAIL_WORD);
unit launchbase compiles the kernels. Imports no kernel and no tail."""
from max.gpu.host import DeviceContext
from x_prep.seam_launch import seam_launch_admit, seam_launch_run, seam_launch_scratch, seam_launches


def seam_score_tail_device[OP: Int](ctx: DeviceContext, total: Int, f: MutPointer[Float32, MutAnyOrigin],
                                    q: MutPointer[Int32, MutAnyOrigin]) raises:
    var table = seam_launches()
    seam_launch_admit(table, OP)
    var scratch = seam_launch_scratch()
    # (hq, the stage's words on the host, is read by a law's row alone: these launches get the device address in its place)
    seam_launch_run(table, scratch, OP, q, ctx, f, q, total)
