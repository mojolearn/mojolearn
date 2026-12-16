# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `fast` long-series Prophet fit (N >= PROPHET_FAST_MIN_N): every series at once, its likelihood over point
chunks and its L-BFGS on the device (sequence/prophet.mojo op_prophet_lb_*). The statements are the fast block of
`prophet_fit_impl` (sequence/ops_impl.mojo), moved unchanged into one function; `prophet_fit_impl` names it only
inside its `comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL` branch (False in every identical build and in a
fast-rows build, both of which compile the identical kernels), after the uploads both forms share. One call per
fit. Imports only the modules sequence/ops_impl.mojo itself reads these names from, never sequence/ops_impl.mojo."""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from sequence.ops import OP_PROPHET_FG_PART, OP_PROPHET_FG_SUM
from sequence.ops import OP_PROPHET_LB_YMAX, OP_PROPHET_LB_INIT, OP_PROPHET_LB_YDIV, OP_PROPHET_LB_STEP, OP_PROPHET_LB_ACTIVE, OP_PROPHET_LB_OUT
from sequence.ops_args import fptr, ival, fval
from sequence.prophet import LB_MAX_TRIALS, prophet_lb_stride


#: FAST: evaluations enqueued between two reads of the running-series word.
#: Cost reasoning: an L-BFGS iteration takes one evaluation when the unit step
#: is accepted (the common case near the optimum) and a few during the early
#: backtracking, so 8 evaluations cover several iterations per read; a
#: stopped series costs three no-op launches per remaining evaluation of the
#: chunk (at most 7), each a done-word test per thread. Independent of N, B
#: and P.
comptime PROPHET_LB_CHUNK = 8


def prophet_fit_long_fast[E: Exec](
    mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64], B: Int, N: Int, K: Int, S: Int, P: Int,
    X: FP, Y: FP, T: FP, C_: FP, Sg: FP,
) raises -> Int:
    """`prophet_fit_impl`'s fast form over its uploaded buffers (X features, Y series, T times, C_ changepoints,
    Sg prior scales) and its lists; writes params and info, returns B."""
    # FAST (apple2): every series at once, its likelihood over point
    # chunks and its L-BFGS on the device (sequence/prophet.mojo
    # op_prophet_lb_*): nothing per evaluation crosses to the host,
    # one word per PROPHET_LB_CHUNK evaluations does.
    var C = min(4096, (N + 255) // 256)
    var SW = prophet_lb_stride(P)
    var parts = ex.alloc(B * C * (P + 1))
    var W = ex.alloc(B * SW)
    var live = ex.alloc(1)
    var pa = Args()
    pa.p0 = Y
    pa.p1 = T
    pa.p2 = X
    pa.p3 = C_
    pa.p4 = Sg
    pa.p5 = W
    pa.p6 = parts
    pa.i0 = N
    pa.i1 = K
    pa.i2 = S
    pa.i3 = ival(ip, 6)
    pa.i4 = C
    pa.i6 = SW
    pa.f0 = fval(fp, 0)
    ex.launch[OP_PROPHET_LB_YMAX](pa, B * C)
    ex.launch[OP_PROPHET_LB_INIT](pa, B)
    ex.launch[OP_PROPHET_LB_YDIV](pa, B * N)
    var sa = Args()
    sa.p6 = parts
    sa.p7 = W
    sa.i4 = C
    sa.i5 = P + 1
    sa.i6 = SW
    var la = Args()
    la.p0 = W
    la.p4 = Sg
    la.i0 = N
    la.i1 = K
    la.i2 = S
    la.i6 = SW
    la.i7 = ival(ip, 7)
    la.f0 = fval(fp, 0)
    var aa = Args()
    aa.p0 = W
    aa.p1 = live
    aa.i6 = SW
    aa.i8 = B
    # the start's evaluation, then at most LB_MAX_TRIALS per iteration
    var budget = 1 + LB_MAX_TRIALS * max(ival(ip, 7), 0)
    var running = List[Float32](length=1, fill=Float32(1.0))
    var done = 0
    while done < budget:  # driver-loop: over chunks of L-BFGS evaluations (one status word each)
        var chunk = min(PROPHET_LB_CHUNK, budget - done)
        for _ in range(chunk):  # driver-loop: over the evaluations of one chunk (launches only)
            ex.launch[OP_PROPHET_FG_PART](pa, B * C)
            ex.launch[OP_PROPHET_FG_SUM](sa, B * (P + 1))
            ex.launch[OP_PROPHET_LB_STEP](la, B)
        done += chunk
        ex.launch[OP_PROPHET_LB_ACTIVE](aa, 1)
        ex.download_async(FP(unsafe_from_address=Int(running.unsafe_ptr())), live, 1)
        ex.sync()
        if running[0] == Float32(0.0):
            break
    _ = running^
    var Pf = ex.alloc(B * P)
    var If = ex.alloc(B * 4)
    var oa = Args()
    oa.p0 = W
    oa.p1 = Pf
    oa.p2 = If
    oa.i1 = K
    oa.i2 = S
    oa.i6 = SW
    ex.launch[OP_PROPHET_LB_OUT](oa, B * P)
    ex.sync()
    ex.download(fptr(addrs[7], "params"), Pf, B * P)
    ex.download(fptr(addrs[8], "info"), If, B * 4)
    return B
