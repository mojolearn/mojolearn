# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linprog's float64 operations on the device, BY THE COST RULE (lane w996, 2026-12-28; docs/plans/OPEN_WORK_0.9.2.md
E3): `optimize_lp64_on_device` is what the family's table calls for operations 3, 7, 8 and 9. THE COST RULE
(optimize/words.mojo `opt_lp_spread`, from the call's sizes alone) chooses, once per call, between a problem whole in
one device thread, the batch's problems side by side (optimize/device.mojo `optimize_lp64_device`), and a problem's
stages on every device thread, the problems one after another (optimize/lp_drive.mojo `lp_drive_buffers`, which this
file gives the operation's uploaded arrays). The words are the same either way (optimize/dual_simplex_body.mojo's
note), so the rule decides where the answer is computed, never what it is.

One upload of the inputs, the launches, one download of each output: no host step between them but the stop words
the driver reads.

UNSAFE MEMORY OPERATIONS: the tolerance words' upload reads the call's own list by its address, as
optimize/device.mojo's does (the list is named past the wait)."""
from core.d64_words import dw
from core.device_lent import answer_words, publish_words
from core.member_dtypes import MEMBER_F64
from core.transfer import transfer_upload_ptr
from optimize.device import (
    _down64, _opt_ctx, _up64, _up_i32, opt_input_count, opt_words32, optimize_lp64_device,
)
from optimize.lp_drive import lp_drive_buffers
from optimize.words import (
    IF_CROSSOVER, LI_LEN, OPT_OP_IPM, OPT_OP_MILP, SW_BATCH, SW_LEN, SW_MAX_ITER, SW_MEQ, SW_MUB, SW_N, SW_SAEQ,
    SW_SAUB, SW_SBEQ, SW_SBUB, SW_SC, SW_SL, SW_SU, WW_DEPTH, WW_LEN, opt_lent_at, opt_lp_spread,
)


def optimize_lp64_spread(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operations 3, 7, 8 and 9 for problems above the cost rule. The uploads, the answers and their downloads are
    `optimize_lp64_device`'s, line for line; the solve between them is the driver's."""
    var n = p[SW_N]
    var mub = p[SW_MUB]
    var meq = p[SW_MEQ]
    var m = mub + meq
    var batch = p[SW_BATCH]
    var ctx = _opt_ctx()
    var base = WW_LEN if op == OPT_OP_MILP else SW_LEN
    var dc = _up64(ctx, a[0], opt_input_count(p[SW_SC], n, batch), opt_lent_at(p, base, 0))
    var daub = _up64(ctx, a[1], opt_input_count(p[SW_SAUB], mub * n, batch), opt_lent_at(p, base, 1))
    var dbub = _up64(ctx, a[2], opt_input_count(p[SW_SBUB], mub, batch), opt_lent_at(p, base, 2))
    var daeq = _up64(ctx, a[3], opt_input_count(p[SW_SAEQ], meq * n, batch), opt_lent_at(p, base, 3))
    var dbeq = _up64(ctx, a[4], opt_input_count(p[SW_SBEQ], meq, batch), opt_lent_at(p, base, 4))
    var dlb = _up64(ctx, a[5], opt_input_count(p[SW_SL], n, batch))
    var dub = _up64(ctx, a[6], opt_input_count(p[SW_SU], n, batch))
    var x_stays = opt_lent_at(p, base, 7)
    var rows_stay = opt_lent_at(p, base, 8)
    var dx = answer_words[DType.uint64](ctx, a[7], batch * n, x_stays)
    var dd = answer_words[DType.uint64](ctx, a[8], 2 * batch * m + 4 * batch * n, rows_stay)
    var dinfo = ctx.enqueue_create_buffer[DType.uint64](batch * LI_LEN)
    var words = opt_words32(p)
    var tolw = List[UInt64](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's tolerances, as their words)
        tolw.append(dw(f[i]))
    var pib = _up_i32(ctx, words)
    var pfb = transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(tolw.unsafe_ptr())), len(tolw),
        len(tolw))
    # operation 9's eleventh input, the integrality words (a one-word stand-in for the other operations: never read)
    var ig_at = 0
    var ig_count = 0
    var depth = 0
    if op == OPT_OP_MILP:
        ig_at = a[10]
        ig_count = n
        depth = p[WW_DEPTH]
    var dig = _up64(ctx, ig_at, ig_count)
    var crossover = op == OPT_OP_IPM and f[IF_CROSSOVER] != 0.0
    lp_drive_buffers(op, ctx, dc, daub, dbub, daeq, dbeq, dlb, dub, dig, dx, dd, dinfo, pib, pfb, n, mub, meq, batch,
                     p[SW_MAX_ITER], depth, crossover)
    if x_stays:
        publish_words(ctx, a[7], batch * n, MEMBER_F64)
    else:
        _down64(ctx, dx, batch * n, a[7])
    if not rows_stay:  # (rows that stay are words the entry packs into its fields and publishes there)
        _down64(ctx, dd, 2 * batch * m + 4 * batch * n, a[8])
    _down64(ctx, dinfo, batch * LI_LEN, a[9])
    _ = dd^
    _ = dc^
    _ = daub^
    _ = dbub^
    _ = daeq^
    _ = dbeq^
    _ = dlb^
    _ = dub^
    _ = dig^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = tolw^


def optimize_lp64_on_device(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operations 3, 7, 8 and 9 on the device (module note): one compare a call."""
    if opt_lp_spread(op, p[SW_N], p[SW_MUB], p[SW_MEQ], p[SW_BATCH]):
        optimize_lp64_spread(op, a, p, f)
    else:
        optimize_lp64_device(op, a, p, f)
