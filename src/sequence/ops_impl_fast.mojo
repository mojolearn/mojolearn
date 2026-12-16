# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `fast`-only bodies of the sequence entries of sequence/ops_impl.mojo, moved out of it unchanged. That file
names each only inside the branch that gates it; both conditions are False in every identical build:

  prophet_fit_long_fast   the long-series Prophet fit (N >= PROPHET_FAST_MIN_N): every series at once, its likelihood
                          over point chunks and its L-BFGS on the device (sequence/prophet.mojo op_prophet_lb_*). The
                          statements are the fast block of `prophet_fit_impl`, as one function, called after the
                          uploads both forms share; one call per fit. Gate: `GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL`
                          (False too in a fast-rows build, which compiles the identical kernels).
  _var_fit_queued,        `var_fit_impl` on Apple `fast`: one upload, one workspace, the launches queued, one wait.
  _var_gemm_coop          Gate: `TSA2_VAR` (sequence/ops.mojo: `GLOBAL_NUMERIC_MODE == NUMERIC_FAST and
                          TARGET_HAS_APPLE_GPU`).

Imports only the modules sequence/ops_impl.mojo itself reads these names from, never sequence/ops_impl.mojo."""
from std.memory import unsafe_memcpy
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from sequence.ops import OP_GEMM, SEQ_FAST_VAR_ONECOPY, OP_VAR_RESID, OP_VAR_SIGMA
from sequence.ops import OP_VAR_DESIGN, OP_COLSCALE, OP_CHOLSOLVE, OP_ROWSCALE
from sequence.ops import OP_PROPHET_FG_PART, OP_PROPHET_FG_SUM
from sequence.ops import OP_PROPHET_LB_YMAX, OP_PROPHET_LB_INIT, OP_PROPHET_LB_YDIV, OP_PROPHET_LB_STEP, OP_PROPHET_LB_ACTIVE, OP_PROPHET_LB_OUT
from sequence.ops_args import fptr, ival, fval
from sequence.prophet_fast import LB_MAX_TRIALS, prophet_lb_stride
from sequence.recurrent import gemm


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


def _var_gemm_coop[E: Exec](
    mut ex: E, A: FP, B: FP, C: FP, M: Int, N: Int, K: Int,
    sam: Int, sak: Int, sbk: Int, sbn: Int, ldc: Int,
) raises:
    """`gemm` (no accumulate) as one OP_GEMM launch flagged i11 = 1 for the
    coop route (SEQ_FAST_VAR_COOP); op_gemm itself never reads i11."""
    var a = Args()
    a.p0 = A
    a.p1 = B
    a.p2 = C
    a.i0 = M
    a.i1 = N
    a.i2 = K
    a.i3 = sam
    a.i4 = sak
    a.i5 = sbk
    a.i6 = sbn
    a.i7 = 0
    a.i8 = ldc
    a.i11 = 1
    ex.launch[OP_GEMM](a, M * N)


def _var_fit_queued[E: Exec](
    mut ex: E, addrs: List[Int], n: Int, K: Int, p: Int, kt: Int, R: Int, m: Int,
) raises -> Int:
    """`var_fit_impl` under -D MOJOLEARN_TSA2_VAR (FAST + Apple): one upload (no
    zero fill), one workspace (one fill for nine), eight launches queued
    with nothing between them, four downloads sharing ONE wait. Main's fit
    waits after the Cholesky to read the status word before it queues the
    residual products; here the products are queued regardless and the
    status word comes down with the outputs: on a non-positive pivot the
    code is returned and the Python layer raises without reading the
    arrays (which then hold the unsolved products, finite words, not
    main's untouched zeros). The residual and sigma_u products fuse their
    epilogues (`op_var_resid`, `op_var_sigma`: the same chains)."""
    var y = ex.bind(fptr(addrs[0], "y"), n * K)
    var ws = ex.alloc(R * m + R * K + m + m * m + m * K + R * K + K * K + 1)
    var Z = ws
    var Ys = Z + R * m
    var sc = Ys + R * K
    var G = sc + m
    var Bm = G + m * m
    var Rs = Bm + m * K
    var S = Rs + R * K
    var status = S + K * K
    var a = Args()
    a.p0 = y
    a.p1 = Z
    a.p2 = Ys
    a.i0 = K
    a.i1 = p
    a.i2 = kt
    a.i3 = m
    ex.launch[OP_VAR_DESIGN](a, R * m)
    var b = Args()
    b.p0 = Z
    b.p1 = sc
    b.i0 = R
    b.i1 = m
    ex.launch[OP_COLSCALE](b, m)
    # MOJOLEARN_SEQ_FAST_VAR_COOP (sequence/ops.mojo; holds wherever TSA2_VAR,
    # the only build that reaches this function): the two R-long
    # normal-equation products as coop cells (Args.i11 = 1 asks
    # DeviceExec.launch for coop_kernel[OP_GEMM]; the same chain). A K
    # long enough for gemm's FAST split keeps the split.
    # TOMBSTONE: MOJOLEARN_SEQ_FAST_VAR_COOP_OFF (superseded: the coop default) deleted 2026-11-15 by
    # lane/expdel-04-neural; code recoverable at 72b582962f.
    # Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_VAR_COOP_OFF.patch
    if R < 32768:
        _var_gemm_coop(ex, Z, Z, G, m, m, R, 1, m, m, 1, m)
        _var_gemm_coop(ex, Z, Ys, Bm, m, K, R, 1, m, K, 1, K)
    else:
        gemm(ex, Z, Z, G, m, m, R, 1, m, m, 1, False, m)
        gemm(ex, Z, Ys, Bm, m, K, R, 1, m, K, 1, False, K)
    var c = Args()
    c.p0 = G
    c.p1 = Bm
    c.p2 = status
    c.i0 = m
    c.i1 = K
    ex.launch[OP_CHOLSOLVE](c, 1)
    var d = Args()
    d.p0 = Z
    d.p1 = Bm
    d.p2 = Ys
    d.p3 = Rs
    d.i0 = K
    d.i1 = m
    ex.launch[OP_VAR_RESID](d, R * K)
    var e = Args()
    e.p0 = Rs
    e.p1 = S
    e.i0 = K
    e.i1 = R
    e.f0 = Float32(1.0) / Float32(R - m)
    ex.launch[OP_VAR_SIGMA](e, K * K)
    var f = Args()
    f.p0 = Bm
    f.p1 = sc
    f.i1 = K
    ex.launch[OP_ROWSCALE](f, m * K)
    comptime if SEQ_FAST_VAR_ONECOPY:
        # lane/apple-fast-gap-tsa: params | resid | sigma_u | status lie in one
        # span of the workspace: one device-to-host copy replaces four
        var span = m * K + R * K + K * K + 1
        var tmp = List[Float32](length=span, fill=Float32(0.0))
        var tp = FP(unsafe_from_address=Int(tmp.unsafe_ptr()))
        ex.download_async(tp, Bm, span)
        ex.sync()
        unsafe_memcpy(dest=fptr(addrs[1], "params"), src=tp, count=m * K)
        unsafe_memcpy(dest=fptr(addrs[3], "resid"), src=tp + m * K, count=R * K)
        unsafe_memcpy(dest=fptr(addrs[2], "sigma_u"), src=tp + m * K + R * K, count=K * K)
        var code = Int(tp.unsafe_load(m * K + R * K + K * K))
        _ = tmp^
        return code
    var st = List[Float32](length=1, fill=Float32(0.0))
    ex.download_async(FP(unsafe_from_address=Int(st.unsafe_ptr())), status, 1)
    ex.download_async(fptr(addrs[1], "params"), Bm, m * K)
    ex.download_async(fptr(addrs[2], "sigma_u"), S, K * K)
    ex.download_async(fptr(addrs[3], "resid"), Rs, R * K)
    ex.sync()
    return Int(st[0])
