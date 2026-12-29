# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU x_cnn image's operations as typed native runs, and their one
native entry (lane calltable-xcnn, 2026-11-11).

Each run is the body the Python entry `x_cnn_<name>` of
`bindings/_mojolearn_x_cnn.mojo` ran, moved word for word: the same
parameter checks and refusal texts, the same device bodies, residency bits
and launch words. The Python entries now only unpack their arguments into
plain words and call `x_cnn_run`; the CNN layer doors in other extension
modules reach the same runs through `x_cnn_entry_v1`, published in
`core/xcnn_entry_table.mojo` at module init (`publish_x_cnn_entries`), with
no Python in between. No kernel, fold order or route changed.

Argument layout per operation: `core/xcnn_entry_table.mojo`. The runs are
synchronous launches over caller-owned buffers; each kernel parallelizes
inside. The dispatch is a fixed comparison chain on the operation code, no
data work.
"""
from core.hostptr import f32_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_words
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.shared_slot import SharedSlot
from x_cnn.xcnn_entry_table import (
    XcnnEntryKey, xcnn_table_publish, xcnn_entry_vendor, xcnn_op_name, XC_ENTRY_ABI, XC_OP_COUNT,
    XC_RES_ALLOC, XC_RES_ALLOC_NOFILL, XC_RES_FREE, XC_RES_UPLOAD, XC_RES_DOWNLOAD, XC_GEMM, XC_CONV2D_FORWARD,
    XC_CONV2D_BACKWARD, XC_MAXPOOL2D_FORWARD, XC_MAXPOOL2D_BACKWARD, XC_AVGPOOL2D_FORWARD, XC_AVGPOOL2D_BACKWARD,
    XC_RELU_FORWARD, XC_RELU_BACKWARD, XC_ADD, XC_MUL, XC_LINEAR_FORWARD, XC_LINEAR_BACKWARD, XC_BATCHNORM_FORWARD,
    XC_BATCHNORM_BACKWARD, XC_DROPOUT2D, XC_SPMM, XC_GCN_NORM, XC_PAD2D_FORWARD, XC_PAD2D_BACKWARD,
    XC_ADAPTIVE_POOL, XC_GRAPH_OP, XC_CSR_BUILD, XC_CSR_UPLOAD, XC_PERM_GATHER, XC_VALS_T, XC_GCN_LOOPS,
    XC_GCN_BACKWARD_T, XC_SAGE_BACKWARD_T, XC_GEMM_M, XC_CONV2D_FORWARD_M, XC_CONV2D_BACKWARD_M,
    XC_MAXPOOL2D_FORWARD_M, XC_MAXPOOL2D_BACKWARD_M, XC_AVGPOOL2D_FORWARD_M, XC_AVGPOOL2D_BACKWARD_M, XC_MAP2_M,
    XC_LINEAR_FORWARD_M, XC_BATCHNORM_FORWARD_M, XC_BATCHNORM_BACKWARD_M, XC_DROPOUT2D_M, XC_SPMM_M,
    XC_ADAPTIVE_POOL_M, XC_GRAPH_OP_M, XC_GCN_NORM_M, XC_PAD2D_M, XC_CHAN_COPY_M,
)
from x_cnn.ops import CP_N, CP_C, CP_H, CP_W, CP_OC, CP_OH, CP_OW, conv_params
from x_cnn.ops import pool_params
from x_cnn.ops import FP, IP
from x_cnn.entry_args import (  # the request's words, both columns'
    xcnn_addrs as _addrs, xcnn_batchnorm_words as _bn_prm, xcnn_count as _count, xcnn_float_words as _float_words,
    xcnn_linear_words as _lin, xcnn_need as _need, xcnn_adaptive_words as _adaptive_prm,
)
from x_cnn.entry_graph_runs import (  # the operations both columns admit and answer alike, over `_GraphColumn`
    XcnnGraphColumn, adaptive_pool_run, csr_build_run, gcn_backward_t_run, gcn_loops_run, gcn_norm_run, graph_op_run,
    perm_gather_run, sage_backward_t_run, vals_t_run, xcnn_f32 as _fp, xcnn_i32 as _ip, xcnn_lstm_steps,
)
from x_cnn.shape_words import pad_params as _pad_prm, pool_counts as _pool_counts  # lane dedup-core: the one body
from x_cnn.ops import relu_fwd_at, relu_bwd_at, add_at, mul_at, bias_rows_at
from x_cnn.ops import GRAPH_OP_LSTM, graph_op_reads_csr
from x_cnn.device import (
    gemm_into, conv2d_forward_into, maxpool2d_forward_into, maxpool2d_backward_into, avgpool2d_forward_into,
    avgpool2d_backward_into, relu_forward_into, relu_backward_into, add_into, mul_into, linear_forward_into,
    batchnorm_forward_into, batchnorm_backward_into, dropout2d_into, spmm_into, pad2d_forward_into,
    pad2d_backward_into, res_alloc, res_alloc_nofill, res_free, res_upload, res_download, gemm_m,
    conv2d_forward_m, maxpool2d_forward_m, maxpool2d_backward_m, avgpool2d_forward_m, avgpool2d_backward_m, map2_m,
    linear_forward_m, batchnorm_forward_m, batchnorm_backward_m, dropout2d_m, spmm_m,
)
from x_cnn.device import adaptive_pool_device, gcn_norm_device, graph_op_device
from x_cnn.device import csr_build_device, perm_gather_device, vals_t_device, gcn_loops_device
from x_cnn.device import adaptive_pool_m, graph_op_m, gcn_norm_m, pad2d_m, chan_copy_m
from x_cnn.device_entries_impl import csr_checked_device as _csr  # a CSR block validated against [n, F, nnz, mode]
from autograd.kernels.cnn import conv2d_backward_into, linear_backward_into, conv2d_backward_m
from autograd.rules_graph import gcn_backward_autograd, sage_backward_autograd, sage_lstm_forward_m


# ------------------------------------------------------------ word helpers

def _tail(p: List[Int]) -> List[Int]:
    """The parameter words after a `_m` operation's residency word (the
    caller admitted the residency word)."""
    var out = List[Int](capacity=len(p))
    for k in range(1, len(p)):  # small-loop(the caller's int parameter words)
        out.append(p[k])
    return out^


def _dropout_prm(p: List[Int]) raises -> List[Int32]:
    _need(p, 7, "dropout2d")
    if p[0] <= 0 or p[1] <= 0 or p[2] <= 0:
        raise Error("x_cnn dropout2d: positive N, C and H*W required")
    # lane seeds round 2: nine words (the call count's two counter words last); seven given = call 0
    var given = 9 if len(p) >= 9 else 7
    var prm = List[Int32](capacity=9)
    for k in range(given):  # small-loop(the nine dropout parameter words)
        var v = p[k]
        if v < 0:
            raise Error("x_cnn dropout2d: negative parameter")
        prm.append(Int32(Int64(v) - Int64(4294967296)) if v > 2147483647 else Int32(v))
    while len(prm) < 9:  # small-loop(the call words a seven-word caller leaves out)
        prm.append(Int32(0))
    return prm^


def _drop_p(f: List[Float64]) raises -> List[Float32]:
    if len(f) < 1:
        raise Error("x_cnn dropout2d: the drop probability is required")
    var h: List[Float32] = [Float32(f[0])]
    return h^


# _pad_prm: deleted by lane dedup-core (2026-12-10); the one body is x_cnn/shape_words.mojo `pad_params`, imported as
# `_pad_prm`.


struct _GraphColumn(XcnnGraphColumn):
    """This image's bodies of x_cnn/entry_graph_runs.mojo's operations."""

    @staticmethod
    @always_inline
    def csr(addr: Int, n: Int, F: Int, nnz: Int, mode: Int) raises -> Tuple[List[Int32], List[Int32]]:
        return _csr(addr, n, F, nnz, mode)

    @staticmethod
    @always_inline
    def adaptive_pool(x: List[Float32], idx: List[Int32], prm: List[Int32], kind: Int, mut idx_out: List[Int32]) raises -> List[Float32]:
        return adaptive_pool_device(x, idx, prm, kind, idx_out)

    @staticmethod
    @always_inline
    def gcn_norm(w: List[Float32], csr: List[Int32], prm: List[Int32]) raises -> List[Float32]:
        return gcn_norm_device(w, csr, prm)

    @staticmethod
    @always_inline
    def graph_op(a: List[Float32], b: List[Float32], aux: List[Float32], csr: List[Int32], prm: List[Int32], kind: Int) raises -> List[Float32]:
        return graph_op_device(a, b, aux, csr, prm, kind)

    @staticmethod
    @always_inline
    def sage_lstm(a: List[Int], dev: Int, n: Int, d: Int, nnz: Int, steps: Int) raises:
        sage_lstm_forward_m(a, dev, n, d, nnz, steps)

    @staticmethod
    @always_inline
    def csr_build(rows: IP, cols: IP, nnz: Int, n: Int, csr_out: IP, order_out: IP) raises:
        csr_build_device(rows, cols, nnz, n, csr_out, order_out)

    @staticmethod
    @always_inline
    def perm_gather(src: FP, idx: IP, dst: FP, n_src: Int, n: Int) raises:
        perm_gather_device(src, idx, dst, n_src, n)

    @staticmethod
    @always_inline
    def vals_t(vals_f: FP, order_f: IP, order_t: IP, dst: FP, nnz: Int) raises:
        vals_t_device(vals_f, order_f, order_t, dst, nnz)

    @staticmethod
    @always_inline
    def gcn_loops(src: IP, dst: IP, w: FP, nnz: Int, n: Int, fill: Float32, src_out: IP, dst_out: IP, w_out: FP) raises -> Int:
        return gcn_loops_device(src, dst, w, nnz, n, fill, src_out, dst_out, w_out)

    @staticmethod
    @always_inline
    def gcn_backward(a: List[Int], p: List[Int]) raises:
        gcn_backward_autograd(a, p)

    @staticmethod
    @always_inline
    def sage_backward(a: List[Int], p: List[Int]) raises:
        sage_backward_autograd(a, p)


# ------------------------------------------------------------ resident arrays
# DEVIATION 5718: a handle is a device address the caller keeps between calls.

def res_alloc_run(p: List[Int]) raises -> Int:
    _need(p, 1, "res_alloc")
    return res_alloc(p[0])


def res_alloc_nofill_run(p: List[Int]) raises -> Int:
    """lane neural-io-2 (XCNN_RES_NEW_NOZERO, x_cnn/device.mojo): a resident
    array for an output whose every word the op stores, unfilled."""
    _need(p, 1, "res_alloc_nofill")
    return res_alloc_nofill(p[0])


def res_free_run(a: List[Int]) raises -> Int:
    _addrs(a, 1)
    res_free(a[0])
    return 0


def res_upload_run(a: List[Int], p: List[Int]) raises -> Int:
    """n 4-byte words (float32 or int32) from a host array into the resident array."""
    _addrs(a, 2)
    _need(p, 1, "res_upload")
    res_upload(a[0], f32_ptr(a[1]).unsafe_origin_cast[MutAnyOrigin](), p[0])
    return p[0]


def res_download_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 2)
    _need(p, 1, "res_download")
    res_download(a[0], f32_ptr(a[1]).unsafe_origin_cast[MutAnyOrigin](), p[0])
    return p[0]


def csr_upload_run(a: List[Int], p: List[Int]) raises -> Int:
    """A resident copy of a CSR block [rowptr | col | row] (params [n, F,
    nnz, mode]), checked ONCE here as `x_cnn_spmm` checks it on every call;
    its handle (free with `x_cnn_res_free`)."""
    _addrs(a, 1)
    _need(p, 4, "csr_upload")
    var t = _csr(a[0], p[0], p[1], p[2], p[3])
    var csr = t[0].copy()
    var words = len(csr)
    var h = res_alloc(words)
    var src = FP(unsafe_from_address=Int(csr.unsafe_ptr()))
    res_upload(h, src, words)
    _ = csr^
    return h


# ------------------------------------------------------------ host-address entries

def gemm_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 3)
    _need(p, 4, "gemm")
    var m = p[0]; var n = p[1]; var k = p[2]; var op = p[3]
    if m <= 0 or n <= 0 or k <= 0 or op < 0 or op > 2:
        raise Error("x_cnn gemm: positive m, n, k and op in {0, 1, 2} required")
    gemm_into(_fp(a[0]), _fp(a[1]), _fp(a[2]), m, n, k, op)
    return m * n


def conv2d_forward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 4)
    var prm = conv_params(p)
    var total = Int(prm[CP_N]) * Int(prm[CP_OC]) * Int(prm[CP_OH]) * Int(prm[CP_OW])
    conv2d_forward_into(_fp(a[0]), _fp(a[1]), _fp(a[2]), prm, _fp(a[3]))
    return total


def conv2d_backward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 6)
    var prm = conv_params(p)
    var nx = Int(prm[CP_N]) * Int(prm[CP_C]) * Int(prm[CP_H]) * Int(prm[CP_W])
    conv2d_backward_into(_fp(a[0]), _fp(a[1]), _fp(a[2]), prm, _fp(a[3]), _fp(a[4]), _fp(a[5]))
    return nx


def maxpool2d_forward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 3)
    var prm = pool_params(p)
    maxpool2d_forward_into(_fp(a[0]), prm, _fp(a[1]), _ip(a[2]))
    return _pool_counts(prm)[1]


def maxpool2d_backward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 3)
    var prm = pool_params(p)
    maxpool2d_backward_into(_fp(a[0]), _ip(a[1]), prm, _fp(a[2]))
    return _pool_counts(prm)[0]


def avgpool2d_forward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 2)
    var prm = pool_params(p)
    avgpool2d_forward_into(_fp(a[0]), prm, _fp(a[1]))
    return _pool_counts(prm)[1]


def avgpool2d_backward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 2)
    var prm = pool_params(p)
    avgpool2d_backward_into(_fp(a[0]), prm, _fp(a[1]))
    return _pool_counts(prm)[0]


def relu_forward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 2)
    var n = _count(p)
    relu_forward_into(_fp(a[0]), n, _fp(a[1]))
    return n


def relu_backward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 3)
    var n = _count(p)
    relu_backward_into(_fp(a[0]), _fp(a[1]), n, _fp(a[2]))
    return n


def add_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 3)
    var n = _count(p)
    add_into(_fp(a[0]), _fp(a[1]), n, _fp(a[2]))
    return n


def mul_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 3)
    var n = _count(p)
    mul_into(_fp(a[0]), _fp(a[1]), n, _fp(a[2]))
    return n


def linear_forward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 4)
    var s = _lin(p)
    linear_forward_into[False](_fp(a[0]), _fp(a[1]), _fp(a[2]), s[0], s[1], s[2], _fp(a[3]))
    return s[0] * s[2]


def linear_backward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 6)
    var s = _lin(p)
    linear_backward_into[False](_fp(a[0]), _fp(a[1]), _fp(a[2]), s[0], s[1], s[2], _fp(a[3]), _fp(a[4]),
                                _fp(a[5]))
    return s[0]


def batchnorm_forward_run(a: List[Int], p: List[Int]) raises -> Int:
    """a = [x, y, running, aux]; params = [N, C, HW, training]; running (2C)
    and aux (2 + 7C) update in place."""
    _addrs(a, 4)
    var prm = _bn_prm(p)
    var training = p[3] != 0
    var N = Int(prm[0]); var C = Int(prm[1]); var HW = Int(prm[2])
    if training and N * HW < 2:
        raise Error("x_cnn batchnorm: expected more than 1 value per channel when training")
    batchnorm_forward_into(_fp(a[0]), _fp(a[2]), _fp(a[3]), prm, training, _fp(a[1]))
    return N * C * HW


def batchnorm_backward_run(a: List[Int], p: List[Int]) raises -> Int:
    """a = [x, g, dx, aux]; params = [N, C, HW, training]; aux updates in place."""
    _addrs(a, 4)
    var prm = _bn_prm(p)
    var training = p[3] != 0
    batchnorm_backward_into(_fp(a[0]), _fp(a[1]), _fp(a[3]), prm, training, _fp(a[2]))
    return Int(prm[0]) * Int(prm[1]) * Int(prm[2])


def dropout2d_run(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """a = [x, y, mask]; params = [N, C, HW, seed_lo, seed_hi, thresh_hi,
    thresh_lo] (the seed words and the threshold halves as non-negative
    ints); floats = [p]."""
    _addrs(a, 3)
    var prm = _dropout_prm(p)
    var h = _drop_p(f)
    var total = p[0] * p[1] * p[2]
    dropout2d_into(_fp(a[0]), total, prm, h, _fp(a[1]), _fp(a[2]))
    return total


def spmm_run(a: List[Int], p: List[Int]) raises -> Int:
    """a = [vals, h, out, csr]: out (n x F) = the CSR fold of h (n x F); see
    x_cnn/ops.mojo spmm_at."""
    _addrs(a, 4)
    _need(p, 4, "spmm")
    var t = _csr(a[3], p[0], p[1], p[2], p[3])
    var n = Int(t[1][0])
    var F = Int(t[1][1])
    var nnz = Int(t[1][2])
    var vals = _fp(a[0]) if nnz > 0 else _fp(a[1])
    spmm_into(vals, nnz, _fp(a[1]), t[0], t[1], _fp(a[2]))
    return n * F


def pad2d_forward_run(a: List[Int], p: List[Int]) raises -> Int:
    """params = [N, C, H, W, top, bottom, left, right, mode (0 zeros, 1
    reflect, 2 replicate, 3 circular)]."""
    _addrs(a, 2)
    var prm = _pad_prm(p)
    var nc = Int(prm[0]) * Int(prm[1])
    var no = nc * (Int(prm[2]) + Int(prm[4]) + Int(prm[5])) * (Int(prm[3]) + Int(prm[6]) + Int(prm[7]))
    pad2d_forward_into(_fp(a[0]), prm, _fp(a[1]))
    return no


def pad2d_backward_run(a: List[Int], p: List[Int]) raises -> Int:
    _addrs(a, 2)
    var prm = _pad_prm(p)
    var nx = Int(prm[0]) * Int(prm[1]) * Int(prm[2]) * Int(prm[3])
    pad2d_backward_into(_fp(a[0]), prm, _fp(a[1]))
    return nx


# adaptive_pool_run, gcn_norm_run and the graph operations' runs are x_cnn/entry_graph_runs.mojo's, over `_GraphColumn`.


# ------------------------------------------------------------ mixed residency
# lane gap-neural-overhead2 (2026-10-02): bit k of `dev` says a[k] is a
# resident device address (`x_cnn_res_alloc`'s) instead of a host one.

def gemm_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [A, B, C]; params = [m, n, k, op]."""
    _need(p, 4, "gemm")
    var m = p[0]; var n = p[1]; var k = p[2]; var op = p[3]
    if m <= 0 or n <= 0 or k <= 0 or op < 0 or op > 2:
        raise Error("x_cnn gemm: positive m, n, k and op in {0, 1, 2} required")
    _addrs(a, 3)
    gemm_m(a, d, m, n, k, op)
    return m * n


def conv2d_forward_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [x, w, bias, out]."""
    var prm = conv_params(p)
    _addrs(a, 4)
    conv2d_forward_m(a, d, prm)
    return Int(prm[CP_N]) * Int(prm[CP_OC]) * Int(prm[CP_OH]) * Int(prm[CP_OW])


def conv2d_backward_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [x, w, dout, dx, dW, db]."""
    var prm = conv_params(p)
    _addrs(a, 6)
    conv2d_backward_m(a, d, prm)
    return Int(prm[CP_N]) * Int(prm[CP_C]) * Int(prm[CP_H]) * Int(prm[CP_W])


def maxpool2d_forward_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [x, out, idx (int32)]."""
    var prm = pool_params(p)
    _addrs(a, 3)
    maxpool2d_forward_m(a, d, prm)
    return _pool_counts(prm)[1]


def maxpool2d_backward_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [dout, idx (int32), dx]."""
    var prm = pool_params(p)
    _addrs(a, 3)
    maxpool2d_backward_m(a, d, prm)
    return _pool_counts(prm)[0]


def avgpool2d_forward_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [x, out]."""
    var prm = pool_params(p)
    _addrs(a, 2)
    avgpool2d_forward_m(a, d, prm)
    return _pool_counts(prm)[1]


def avgpool2d_backward_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [dout, dx]."""
    var prm = pool_params(p)
    _addrs(a, 2)
    avgpool2d_backward_m(a, d, prm)
    return _pool_counts(prm)[0]


def map2_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [a, b, out]; params = [kind, n] or [4, n, cols]: kind 0 ReLU
    forward (a = x; b unused), 1 ReLU backward (a = x, b = g), 2 add, 3
    multiply, 4 the row bias add (a = y (n = rows * cols), b = bias (cols);
    `bias_rows_at`, the linear forward's)."""
    _need(p, 2, "map2")
    var kind = p[0]
    var n = p[1]
    if n <= 0 or kind < 0 or kind > 4:
        raise Error("x_cnn map2: positive n and kind in 0..4")
    _addrs(a, 3)
    if kind == 4:
        _need(p, 3, "map2")
        var cols = p[2]
        if cols <= 0 or n % cols != 0:
            raise Error("x_cnn map2: the row bias needs cols dividing n")
        var prm: List[Int32] = [Int32(n // cols), Int32(0), Int32(cols)]
        map2_m[bias_rows_at](a, d, n, cols, n, prm)
        return n
    var prm: List[Int32] = [0, 0, 0]
    if kind == 0:
        map2_m[relu_fwd_at](a, d & ~2, n, 0, n, prm)
    elif kind == 1:
        map2_m[relu_bwd_at](a, d, n, n, n, prm)
    elif kind == 2:
        map2_m[add_at](a, d, n, n, n, prm)
    else:
        map2_m[mul_at](a, d, n, n, n, prm)
    return n


def linear_forward_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [x, w, b, y]."""
    var s = _lin(p)
    _addrs(a, 4)
    linear_forward_m(a, d, s[0], s[1], s[2])
    return s[0] * s[2]


def batchnorm_forward_m_run(h: List[Int], d0: Int, p: List[Int]) raises -> Int:
    """h = [x, y, running, aux] (the host entry's order), optionally a fifth
    word: a host aux block uploaded into the resident aux first (lane
    fb15-sync-counts; 0 = none); params = [N, C, HW, training]."""
    var prm = _bn_prm(p)
    var training = p[3] != 0
    if training and Int(prm[0]) * Int(prm[2]) < 2:
        raise Error("x_cnn batchnorm: expected more than 1 value per channel when training")
    var aux_src = 0
    if len(h) == 5:
        aux_src = h[4]
        if aux_src != 0 and ((d0 >> 3) & 1) == 0:
            raise Error("x_cnn batchnorm: a host aux source needs a resident aux")
    else:
        _addrs(h, 4)
    var a: List[Int] = [h[0], h[2], h[3], h[1]]
    # host order bits (x, y, running, aux) to the body's (x, running, aux, y)
    var d = (d0 & 1) | (((d0 >> 2) & 1) << 1) | (((d0 >> 3) & 1) << 2) | (((d0 >> 1) & 1) << 3)
    batchnorm_forward_m(a, d, prm, training, aux_src)
    return Int(prm[0]) * Int(prm[1]) * Int(prm[2])


def batchnorm_backward_m_run(h: List[Int], d0: Int, p: List[Int]) raises -> Int:
    """h = [x, g, dx, aux] (the host entry's order); params = [N, C, HW, training]."""
    var prm = _bn_prm(p)
    var training = p[3] != 0
    _addrs(h, 4)
    var a: List[Int] = [h[0], h[1], h[3], h[2]]
    var d = (d0 & 3) | (((d0 >> 3) & 1) << 2) | (((d0 >> 2) & 1) << 3)
    batchnorm_backward_m(a, d, prm, training)
    return Int(prm[0]) * Int(prm[1]) * Int(prm[2])


def dropout2d_m_run(a: List[Int], d: Int, p: List[Int], f: List[Float64]) raises -> Int:
    """a = [x, y, mask]; params as `x_cnn_dropout2d`'s."""
    var prm = _dropout_prm(p)
    var h = _drop_p(f)
    _addrs(a, 3)
    var total = p[0] * p[1] * p[2]
    dropout2d_m(a, d, total, prm, h)
    return total


def spmm_m_run(a0: List[Int], d0: Int, p: List[Int]) raises -> Int:
    """a = [vals, h, csr, out]; params = [n, F, nnz, mode]. A resident csr
    (bit 2) is a `x_cnn_csr_upload` handle, checked when it was made; a host
    one is checked here as `x_cnn_spmm` checks it."""
    _need(p, 4, "spmm")
    var n = p[0]; var F = p[1]; var nnz = p[2]; var mode = p[3]
    _addrs(a0, 4)
    var a = a0.copy()
    var d = d0
    if (d >> 2) & 1 == 0:
        _ = _csr(a[2], n, F, nnz, mode)
    elif n <= 0 or F <= 0 or nnz < 0 or mode < 0 or mode > 3:
        raise Error("x_cnn spmm: positive n and F, nnz >= 0, mode in {0, 1, 2, 3}")
    var prm: List[Int32] = [Int32(n), Int32(F), Int32(nnz), Int32(mode)]
    if nnz <= 0:
        # the host entry's: no values are read, h stands in for them
        a[0] = a[1]
        d = (d & ~1) | ((d >> 1) & 1)
    spmm_m(a, d, nnz, n + 1 + 2 * nnz, prm)
    return n * F


def adaptive_pool_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [in, out, idx (int32)]; params as `x_cnn_adaptive_pool`'s. The
    average kinds (0, 1) never touch idx."""
    var t = _adaptive_prm(p)
    var kind = t[1]
    var nc = Int(t[0][0]) * Int(t[0][1])
    var nin = nc * Int(t[0][2]) * Int(t[0][3])
    var nout = nc * Int(t[0][4]) * Int(t[0][5])
    _addrs(a, 3)
    adaptive_pool_m(a, d, t[0], kind)
    return nout if kind == 0 or kind == 2 else nin


def graph_op_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [a, b, aux, out, csr]; params = [n, F, nnz, kind] as
    `x_cnn_graph_op`'s. A resident csr (bit 4) is a `x_cnn_csr_upload`
    handle, checked when it was made; a host one is checked here. b is read
    only by the backward kinds (1, 3, 5) and the LSTM (6: its weights), csr
    only by the SAGE kinds (0, 1, 4, 5, 6)."""
    _need(p, 4, "graph op")
    var kind = p[3]
    if kind < 0 or kind > GRAPH_OP_LSTM:
        raise Error("x_cnn graph op: kind in 0..6")
    var n = p[0]; var F = p[1]; var nnz = p[2]
    _addrs(a, 5)
    if graph_op_reads_csr(kind) and (d >> 4) & 1 == 0:
        _ = _csr(a[4], n, F, nnz, 0)
    elif n <= 0 or F <= 0 or nnz < 0:
        raise Error("x_cnn graph op: positive n and F, nnz >= 0")
    if kind == GRAPH_OP_LSTM:
        sage_lstm_forward_m(a, d, n, F, nnz, xcnn_lstm_steps(p))
        return n * F
    var prm: List[Int32] = [Int32(n), Int32(F), Int32(nnz), Int32(0)]
    graph_op_m(a, d, prm, kind)
    return n * F


def gcn_norm_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [w, vals, csr]; params = [n, F, nnz, mode] as `x_cnn_gcn_norm`'s."""
    _need(p, 4, "gcn_norm")
    var n = p[0]; var F = p[1]; var nnz = p[2]; var mode = p[3]
    _addrs(a, 3)
    if (d >> 2) & 1 == 0:
        _ = _csr(a[2], n, F, nnz, mode)
    elif n <= 0 or F <= 0 or nnz < 0 or mode < 0 or mode > 3:
        raise Error("x_cnn spmm: positive n and F, nnz >= 0, mode in {0, 1, 2, 3}")
    if nnz <= 0:
        raise Error("x_cnn gcn_norm: at least one edge (the self loops) is required")
    var prm: List[Int32] = [Int32(n), Int32(F), Int32(nnz), Int32(mode)]
    gcn_norm_m(a, d, prm)
    return nnz


def pad2d_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [in, out]; params = `x_cnn_pad2d_forward`'s nine and a tenth, 0 the
    forward (in x, out padded) or 1 the backward (in the padded gradient, out
    dx)."""
    var prm = _pad_prm(p)
    _need(p, 10, "pad")
    var back = p[9] != 0
    var nc = Int(prm[0]) * Int(prm[1])
    var nx = nc * Int(prm[2]) * Int(prm[3])
    var no = nc * (Int(prm[2]) + Int(prm[4]) + Int(prm[5])) * (Int(prm[3]) + Int(prm[6]) + Int(prm[7]))
    _addrs(a, 2)
    pad2d_m(a, d, prm, back)
    return nx if back else no


def chan_copy_m_run(a: List[Int], d: Int, p: List[Int]) raises -> Int:
    """a = [src, dst]; params = [N, C, HW, cg, c0, place]: place 0 copies
    channels [c0, c0 + cg) of the (N, C, HW) src into the (N, cg, HW) dst;
    place 1 copies the (N, cg, HW) src into those channels of the resident
    (N, C, HW) dst."""
    _need(p, 6, "chan copy")
    var N = p[0]; var C = p[1]; var HW = p[2]; var cg = p[3]; var c0 = p[4]
    var place = p[5] != 0
    if N <= 0 or C <= 0 or HW <= 0 or cg <= 0 or c0 < 0 or c0 + cg > C:
        raise Error("x_cnn chan copy: positive N, C, HW, cg and a group inside [0, C)")
    var prm: List[Int32] = [Int32(N), Int32(C), Int32(HW), Int32(cg), Int32(c0)]
    _addrs(a, 2)
    chan_copy_m(a, d, prm, place)
    return N * cg * HW


# ------------------------------------------------------------ dispatch and entry

def x_cnn_run(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """One operation of this image (the Python entries and `x_cnn_entry_v1`)."""
    if op == XC_RES_ALLOC:
        return res_alloc_run(p)
    if op == XC_RES_ALLOC_NOFILL:
        return res_alloc_nofill_run(p)
    if op == XC_RES_FREE:
        return res_free_run(a)
    if op == XC_RES_UPLOAD:
        return res_upload_run(a, p)
    if op == XC_RES_DOWNLOAD:
        return res_download_run(a, p)
    if op == XC_CSR_UPLOAD:
        return csr_upload_run(a, p)
    if op == XC_GEMM:
        return gemm_run(a, p)
    if op == XC_CONV2D_FORWARD:
        return conv2d_forward_run(a, p)
    if op == XC_CONV2D_BACKWARD:
        return conv2d_backward_run(a, p)
    if op == XC_MAXPOOL2D_FORWARD:
        return maxpool2d_forward_run(a, p)
    if op == XC_MAXPOOL2D_BACKWARD:
        return maxpool2d_backward_run(a, p)
    if op == XC_AVGPOOL2D_FORWARD:
        return avgpool2d_forward_run(a, p)
    if op == XC_AVGPOOL2D_BACKWARD:
        return avgpool2d_backward_run(a, p)
    if op == XC_RELU_FORWARD:
        return relu_forward_run(a, p)
    if op == XC_RELU_BACKWARD:
        return relu_backward_run(a, p)
    if op == XC_ADD:
        return add_run(a, p)
    if op == XC_MUL:
        return mul_run(a, p)
    if op == XC_LINEAR_FORWARD:
        return linear_forward_run(a, p)
    if op == XC_LINEAR_BACKWARD:
        return linear_backward_run(a, p)
    if op == XC_BATCHNORM_FORWARD:
        return batchnorm_forward_run(a, p)
    if op == XC_BATCHNORM_BACKWARD:
        return batchnorm_backward_run(a, p)
    if op == XC_DROPOUT2D:
        return dropout2d_run(a, p, f)
    if op == XC_SPMM:
        return spmm_run(a, p)
    if op == XC_GCN_NORM:
        return gcn_norm_run[_GraphColumn](a, p)
    if op == XC_PAD2D_FORWARD:
        return pad2d_forward_run(a, p)
    if op == XC_PAD2D_BACKWARD:
        return pad2d_backward_run(a, p)
    if op == XC_ADAPTIVE_POOL:
        return adaptive_pool_run[_GraphColumn](a, p)
    if op == XC_GRAPH_OP:
        return graph_op_run[_GraphColumn](a, p)
    if op == XC_CSR_BUILD:
        return csr_build_run[_GraphColumn](a, p)
    if op == XC_PERM_GATHER:
        return perm_gather_run[_GraphColumn](a, p)
    if op == XC_VALS_T:
        return vals_t_run[_GraphColumn](a, p)
    if op == XC_GCN_LOOPS:
        return gcn_loops_run[_GraphColumn](a, p)
    if op == XC_GCN_BACKWARD_T:
        return gcn_backward_t_run[_GraphColumn](a, p)
    if op == XC_SAGE_BACKWARD_T:
        return sage_backward_t_run[_GraphColumn](a, p)
    # perf-audit-3 (pattern 3/9): the operation's name is built only for a
    # refusal, never on the resident path of every `_m` call.
    if len(p) < 1:
        _need(p, 1, xcnn_op_name(op))
    var q = _tail(p)
    var d = p[0]
    if op == XC_GEMM_M:
        return gemm_m_run(a, d, q)
    if op == XC_CONV2D_FORWARD_M:
        return conv2d_forward_m_run(a, d, q)
    if op == XC_CONV2D_BACKWARD_M:
        return conv2d_backward_m_run(a, d, q)
    if op == XC_MAXPOOL2D_FORWARD_M:
        return maxpool2d_forward_m_run(a, d, q)
    if op == XC_MAXPOOL2D_BACKWARD_M:
        return maxpool2d_backward_m_run(a, d, q)
    if op == XC_AVGPOOL2D_FORWARD_M:
        return avgpool2d_forward_m_run(a, d, q)
    if op == XC_AVGPOOL2D_BACKWARD_M:
        return avgpool2d_backward_m_run(a, d, q)
    if op == XC_MAP2_M:
        return map2_m_run(a, d, q)
    if op == XC_LINEAR_FORWARD_M:
        return linear_forward_m_run(a, d, q)
    if op == XC_BATCHNORM_FORWARD_M:
        return batchnorm_forward_m_run(a, d, q)
    if op == XC_BATCHNORM_BACKWARD_M:
        return batchnorm_backward_m_run(a, d, q)
    if op == XC_DROPOUT2D_M:
        return dropout2d_m_run(a, d, q, f)
    if op == XC_SPMM_M:
        return spmm_m_run(a, d, q)
    if op == XC_ADAPTIVE_POOL_M:
        return adaptive_pool_m_run(a, d, q)
    if op == XC_GRAPH_OP_M:
        return graph_op_m_run(a, d, q)
    if op == XC_GCN_NORM_M:
        return gcn_norm_m_run(a, d, q)
    if op == XC_PAD2D_M:
        return pad2d_m_run(a, d, q)
    if op == XC_CHAN_COPY_M:
        return chan_copy_m_run(a, d, q)
    raise Error("AttributeError: the CNN binding has no " + xcnn_op_name(op))


def x_cnn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The x_cnn entry of the convolution table (`XC_ENTRY_ABI`): addresses
    aa[0:na], integers pp[0:np], scalars ff[0:nf]. Writes the run's count to
    result; a refusal goes to sink.

    THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): every run is on
    x_cnn/device.mojo `cnn_ctx`, the one sequence context fixed at device 0; the entry held nothing (a CNN member's
    plain hold, the caller's plan root, was all), so it holds the caller's record and device 0's around the body."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _x_cnn_entry_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _x_cnn_entry_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if operation < 0 or operation >= XC_OP_COUNT:
            raise Error("x_cnn entry: unknown operation " + String(operation))
        if not result:
            raise Error("x_cnn entry: invalid request spans")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = _float_words(ff, nf)
        var value = x_cnn_run(operation, a, p, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct XCnnEntryOwner(Defaultable, Movable):
    """The image-lifetime publisher word of the x_cnn table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _OWNER_NAME = "MojolearnXCnnEntryOwnerV1"
comptime XCNN_ENTRY_OWNER = SharedSlot[XCnnEntryOwner, _OWNER_NAME]


def publish_x_cnn_entries() raises:
    """Publish this image's entry at module init. A build with no GPU vendor
    ("none") publishes nothing: its callers refuse with the table's
    "provider is not published". A repeated init publishes the same pointer;
    a second image with the same key and another pointer refuses
    (core/entry_table.mojo)."""
    var word = xcnn_entry_vendor(COMPILED_VENDOR)
    if word < 0:
        return
    var owner = XCNN_ENTRY_OWNER.get_or_create_ptr()
    var key = XcnnEntryKey(Int(GLOBAL_NUMERIC_MODE), word)
    xcnn_table_publish(key, Int(owner), [String(XC_ENTRY_ABI)], [XC_OP_COUNT], [x_cnn_entry_v1])
