# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LAYERNORM ON RESIDENT TENSORS (lane gap-neural-io, 2026-10-08; plan
plan gaps-2026-10-08 (git history) Section 4; device binding only).

`layer_norm_py` uploads x (and dy) and downloads y (or dx) on every call:
at the board's 67 MB activations a forward + backward fit moved five such
arrays and the host page-faulted fresh `np.zeros` outputs, against torch's
kernel-only clock on device tensors (64x on the L40S board). Here x, y, dy
and dx are resident sequence tensors (`sequence/seq_tensor.mojo`); only the
D-float weight and bias go up and the D-float dweight and dbias come down.
The launches are `layer_norm_fwd_core` / `layer_norm_bwd_core`, the per-call
entry's own, on the same values: no bit moves. The Python entry
(`layer_norm_dev_py`) is `providers/python/sequence_layernorm_dev_pyapi.mojo`'s."""
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from sequence.layernorm_core import layer_norm_bwd_core, layer_norm_fwd_core
from sequence.seq_tensor import seq_tensor_ptr


def _host_fp(a: Int, what: String) raises -> FP:
    if a == 0:
        raise Error("sequence: null float32 buffer for " + what)
    return FP(unsafe_from_address=a)


def layer_norm_dev(handles: List[Int], addrs: List[Int], ip: List[Int],
                   fp: List[Float64]) raises -> Int:
    """handles = [x (M, D), y (M, D) out or 0, dy (M, D) or 0, dx (M, D) out
    or 0, (mean (M), rstd (M))] (seq_tensor handles); addrs = [weight (D) or
    0, bias (D) or 0, dweight (D) out or 0, dbias (D) out or 0] (host
    arrays); ip = [M, D, has_weight, has_bias, backward, (stats)]; fp =
    [eps]. A forward writes y; a backward (dy and dx given) writes dx and,
    when present, dweight / dbias, and y only when a y handle is passed.
    Returns M * D.

    Kept stats (lane layernorm-idn N3, 2026-10-09; every resident LayerNorm
    forward keeps them, the env before arm was deleted 2026-11-23): with six handles and
    ip[5] = 1 the forward stores the row mean and rstd into the two M-float
    tensors, and a backward READS them instead of recomputing the whole
    forward (one OP_LN_FWD launch over M x D plus an M x D scratch y fewer
    per backward). The words are the forward's own stores: no bit moves."""
    if (len(handles) != 4 and len(handles) != 6) or len(addrs) != 4 or (len(ip) != 5 and len(ip) != 6) or len(fp) != 1:
        raise Error("layer_norm_dev: requires 4 or 6 handles, 4 addresses, 5 or 6 integer and 1 float parameters")
    var M = ip[0]
    var D = ip[1]
    var hw = ip[2] != 0
    var hb = ip[3] != 0
    var bwd = ip[4] != 0
    var stats = len(handles) == 6 and len(ip) == 6 and ip[5] != 0
    if M < 1 or D < 1:
        raise Error("layer_norm_dev: M and D must be >= 1")
    var n = M * D
    var X = seq_tensor_ptr(handles[0], n, "x")
    var has_y = handles[1] != 0
    if not bwd and not has_y:
        raise Error("layer_norm_dev: a forward needs a y tensor")
    var ex = DeviceExec()
    # lane fb15-sync-counts (2026-11-18): a weight or bias that is uploaded
    # is not zero filled first (the upload writes all D cells); one that is
    # absent keeps its zero fill. Was two memsets per call ahead of the two
    # uploads. No bit moves.
    var W = ex._alloc(D, not hw)
    var Bb = ex._alloc(D, not hb)
    if hw:
        ex.upload(W, _host_fp(addrs[0], "weight"), D)
    if hb:
        ex.upload(Bb, _host_fp(addrs[1], "bias"), D)
    # OP_LN_FWD stores every y, mean and rstd cell: no fill
    var mean: FP
    var rstd: FP
    if stats:
        mean = seq_tensor_ptr(handles[4], M, "mean")
        rstd = seq_tensor_ptr(handles[5], M, "rstd")
    else:
        mean = ex._alloc(M, False)
        rstd = ex._alloc(M, False)
    # a backward with kept stats and no y handle has nothing to recompute
    if has_y or not (bwd and stats):
        var Y: FP
        if has_y:
            Y = seq_tensor_ptr(handles[1], n, "y")
        else:
            Y = ex._alloc(n, False)
        layer_norm_fwd_core(ex, X, W, Bb, Y, mean, rstd, M, D, hw, hb, Float32(fp[0]))
    if bwd:
        var DY = seq_tensor_ptr(handles[2], n, "dy")
        var DX = seq_tensor_ptr(handles[3], n, "dx")
        var DW = ex.alloc(D)
        var DB = ex.alloc(D)
        layer_norm_bwd_core(ex, X, W, DY, DX, DW, DB, mean, rstd, M, D, hw)
        if hw:
            ex.download_async(_host_fp(addrs[2], "dweight"), DW, D)
        if hb:
            ex.download_async(_host_fp(addrs[3], "dbias"), DB, D)
        # the pending dweight / dbias downloads are copied out by `sync()`
        ex.sync()
    # lane fb15-sync-counts (2026-11-18): a forward waits once, in the
    # executor's destructor (its drain before W, Bb and the upload stages
    # go; y, mean and rstd stay resident). The explicit `ex.sync()` ahead of
    # it was a second cuStreamSynchronize on an empty queue. One launch, one
    # wait per forward. No bit moves.
    return n
