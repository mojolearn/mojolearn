# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A host split moves no bit, and a small one is not made (lane w944). For the splits whose rule or schedule that lane
changed: the answer of a call large enough to split over the cores is, word for word, the answer of calls of one row,
which never split (Gaussian-process kernels, UMAP.transform); two folds over partials give the same words at every
worker ceiling from 1 to 7, set inside the check (lane w944a: the row comparisons cover maps, where a row is one
task's whatever the count; a fold's partials are cut where the task count puts them); a launch of the networks' host executor taken range by
range is its element bodies' words wherever a range starts (sequence/host_ranges.mojo); the tridiagonal eigensolver's
shortened fold is the device's 256-slot fold; and the grain rule keeps the small calls on their thread.

Run it as it is and with MOJOLEARN_CPU_THREADS=1 (the ceiling is read once a process): the digests it prints are the
same. Host only; the element comparisons run over the host cores.
"""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.rankn_bmm_ops import OP_RN_BMM, op_rn_bmm
from autograd.rankn_conv_ops import OP_RNV_CONV_OUT, OP_RNV_IM2COL, op_rnv_conv_out, op_rnv_im2col
from autograd.rules_conv2d import RNG_DCOLS, RNG_DW, RNG_FWD, rn_conv_group_words
from checks.native_tests.testsuite_cases import check_cases, require
from core.host_predict_threads import _HOST_THREAD_POLICY, host_predict_task_count_work, host_predict_workers
from core.sha256 import sha256_hex_addr
from gemm.contract import OP_NN
from gaussian_process.gp_leaf_cells import GP_K_EXPSINE, GP_K_PAIRWISE, GP_K_RATQUAD
from gaussian_process.host.gp_leaf_rows import gp_host_leaf_rows, gp_host_matern_nu_rows
from isolation_forest.impl.rng.xorwow import XORWOW_TABLES, build_xorwow_tables
from kernel_methods.kernel_cells import PK_POLYNOMIAL
from sequence.exec import host_launch_tasks
from sequence.host_ranges import host_bmm_weight, host_range
from sequence.ops import Args, FP
from umap.host.umap_oracle import host_umap_transform
from umap.params import UMAPParams
from x_cnn.host.gemm_host import gemm_host_into
from x_cnn.shape_words import CP_LEN, CP_OC, CP_OH, CP_OW, conv_params
from x_decomp.eigh_tridiag_cells import TD_TPB, tf_add
from x_decomp.eigh_tridiag_host import _td_tree
from x_decomp.pca_oracle import host_gram_splitk

comptime _P = MutPointer[Float32, MutAnyOrigin]


def _at(ref values: List[Float32]) -> _P:
    return _P(unsafe_from_address=Int(values.unsafe_ptr()))


def _fp(ref values: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


def _wave(count: Int, seed: Int) -> List[Float32]:
    """Values in (-2, 2) by a small integer recurrence, a zero and a -0.0 among them."""
    var out = List[Float32](capacity=count)
    var state = UInt32(seed) * UInt32(2654435761) + UInt32(12345)
    for i in range(count):
        state = state * UInt32(1664525) + UInt32(1013904223)
        out.append(Float32(Int(state >> 12)) / Float32(262144.0) - Float32(2.0))
    if count > 5:
        out[3] = Float32(0.0)
        out[5] = Float32(-0.0)
    return out^


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": the lengths differ")
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            raise Error(what + ": word " + String(i) + " is " + String(a[i]) + ", not " + String(b[i]))


def _digest(values: List[Float32], what: String):
    print("GRAIN", what, sha256_hex_addr(Int(values.unsafe_ptr()), 4 * len(values)))
    _ = len(values)


# ================================================================ the rule


def test_a_small_call_stays_on_its_thread() raises:
    # twelve rows of a two-feature kernel are 144 cells of 68 operations, a hundredth of the least split
    require(host_predict_task_count_work(12, 12 * 12 * (2 * 2 + 64)) == 1, "a 12 x 12 kernel is not split")
    # a network's 40,000 copied words are 320,000 operations; 40,000 words of a chain of nine products 880,000
    require(host_launch_tasks(40000, 8, 64) == 1, "a copy of 40,000 words is not split")
    require(host_launch_tasks(40000, 22, 64) == 1, "40,000 depthwise words are not split")
    if host_predict_workers() > 1:
        require(host_predict_task_count_work(600, 600 * 600 * (2 * 3 + 64)) > 1, "a 600 x 600 kernel is split")
        require(host_launch_tasks(400000, 22, 64) > 1, "400,000 depthwise words are split")


# ================================================================ the folds over partials, at every ceiling


def _ceiling(workers: Int) raises -> Int:
    """Set the worker ceiling of this process (the policy a split reads, made once a process) and answer the one it
    had. For this check alone: the task count of a split follows the ceiling, so a fold whose words follow its task
    count gives other words at another ceiling, in one execution of the check, on a machine of any core count."""
    var policy = _HOST_THREAD_POLICY.get_or_create_ptr()
    var before = policy[].workers
    policy[].workers = workers
    return before


def _fold_words(workers: Int) raises -> List[Float32]:
    """Two folds over partials whose task count the grain rule now sets, at a ceiling of `workers`: a Gram matrix over
    its 128 chunk partials (x_decomp/pca_oracle.mojo `host_gram_splitk`, 5.5 million operations) and the identical
    product in its two schedules (x_cnn/host/gemm_host.mojo: 48 rows split by rows, 3 rows of many leaves split by
    leaves where the ceiling gives more tasks than rows; 3.8 million multiply-adds each). Each is work enough for
    seven tasks, so every ceiling from 2 to 7 cuts the partials at other places."""
    var before = _ceiling(workers)
    comptime GM = 24
    comptime GK = 4800
    var x = _wave(GK * GM, 71)
    var mu = _wave(GM, 72)
    var out = host_gram_splitk(x, mu, True, GM, GK)
    comptime M = 48
    comptime N = 40
    comptime K = 2000
    var a = _wave(M * K, 73)
    var b = _wave(K * N, 74)
    var c = List[Float32](length=M * N, fill=Float32(9.0))
    gemm_host_into(_at(a), _at(b), _at(c), OP_NN, M, N, K)
    for i in range(M * N):
        out.append(c[i])
    comptime LM = 3
    comptime LN = 64
    comptime LK = 20000
    var la = _wave(LM * LK, 75)
    var lb = _wave(LK * LN, 76)
    var lc = List[Float32](length=LM * LN, fill=Float32(9.0))
    gemm_host_into(_at(la), _at(lb), _at(lc), OP_NN, LM, LN, LK)
    for i in range(LM * LN):
        out.append(lc[i])
    _ = _ceiling(before)
    # read or written through their addresses above
    _ = len(a)
    _ = len(b)
    _ = len(la)
    _ = len(lb)
    return out^


def test_folds_at_every_ceiling() raises:
    # serial on purpose: the ceiling is the process's. One task, then counts that cut the partials at other places
    var one = _fold_words(1)
    for workers in range(2, 8):
        _same(_fold_words(workers), one, "the folds at a ceiling of " + String(workers))
    _digest(one, "folds")


# ================================================================ the Gaussian-process kernels


def _kernel(which: Int, x: List[Float32], m: Int, y: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    var dst = List[Float32](length=m * n, fill=Float32(0.0))
    if which == 3:
        gp_host_matern_nu_rows(_at(dst), _at(x), m, _at(y), n, d, Float32(1.25))
        return dst^
    var table: List[Float32] = [Float32(1.5), Float32(0.75), Float32(3.0)]
    var kind = GP_K_RATQUAD if which == 0 else (GP_K_EXPSINE if which == 1 else GP_K_PAIRWISE)
    # a PairwiseKernel's parameter is its metric's code; the table's third word its degree, 3
    gp_host_leaf_rows(_at(dst), _at(x), m, _at(y), n, d, kind, Float32(0 if which < 2 else PK_POLYNOMIAL), _at(table))
    _ = len(table)
    return dst^


def _kernel_case(which: Int) raises:
    comptime N = 600
    comptime D = 3
    var x = _wave(N * D, 11 + which)
    var whole = _kernel(which, x, N, x, N, D)  # above the grain: split where there are cores
    var rows = List[Float32](capacity=N * N)
    for i in range(N):
        var one = List[Float32](capacity=D)
        for f in range(D):
            one.append(x[i * D + f])
        var row = _kernel(which, one, 1, x, N, D)  # one row: never split
        for j in range(N):
            rows.append(row[j])
    _same(whole, rows, "kernel " + String(which))
    _digest(whole, "kernel-" + String(which))


def test_kernel_rows() raises:
    # serial on purpose: inside a pool task the inner split would run on one thread
    for which in range(4):
        _kernel_case(which)


# ================================================================ UMAP.transform


def test_umap_transform_rows() raises:
    comptime N = 60
    comptime D = 3
    comptime C = 2
    comptime K = 6
    comptime Q = 256  # 256 rows x 10 epochs x 6 edges x 4,360 operations: above the grain many times
    var training = _wave(N * D, 5)
    var embedding = _wave(N * C, 6)
    var queries = _wave(Q * D, 7)
    var params = UMAPParams(n_neighbors=K, n_components=C, n_epochs=30, random_seed=UInt64(7))
    var whole = host_umap_transform(training, embedding, queries, N, Q, D, params)
    var rows = List[Float32](capacity=Q * C)
    for i in range(Q):
        var one = List[Float32](capacity=D)
        for f in range(D):
            one.append(queries[i * D + f])
        var row = host_umap_transform(training, embedding, one, N, 1, D, params)
        for c in range(C):
            rows.append(row[c])
    _same(whole, rows, "UMAP.transform")
    _digest(whole, "umap-transform")


# ================================================================ the networks' ranges


def _words(values: List[Int]) -> List[Float32]:
    """Descriptor words: int32 bit patterns."""
    var out = List[Float32](capacity=len(values))
    for i in range(len(values)):
        out.append(bitcast[DType.float32](Int32(values[i])))
    return out^


def _conv_words(which: Int) raises -> List[Int]:
    """A 2-D convolution with padding, strides and dilations apart, one with a bias, and a 3-D one."""
    var raw: List[Int] = [2, 3, 7, 6, 4, 3, 2, 2, 1, 1, 2, 1, 2, 0, 0, 0, 0]
    if which == 1:
        raw = [1, 4, 5, 5, 3, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    var block = conv_params(raw)
    var out = List[Int](capacity=CP_LEN + 6)
    for i in range(CP_LEN):
        out.append(Int(block[i]))
    # the depth axis: D, KD, SD, PD, DD, OD (a flat node's, or 4 deep, a window of 2 every step, one row of padding)
    var depth: List[Int] = [1, 1, 1, 0, 1, 1]
    if which == 2:
        depth = [4, 2, 1, 1, 1, 5]
    for i in range(6):
        out.append(depth[i])
    return out^


def _im2col_case(which: Int) raises:
    var words = _conv_words(which)
    var desc = _words(words)
    var N = words[0]
    var C = words[1]
    var D = words[CP_LEN]
    var x = _wave(N * C * D * words[2] * words[3], 20 + which)
    var spatial = words[CP_LEN + 5] * words[CP_OH] * words[CP_OW]
    var count = N * spatial * C * words[CP_LEN + 1] * words[5] * words[6]
    var want = List[Float32](length=count, fill=Float32(9.0))
    var got = List[Float32](length=count, fill=Float32(9.0))
    var a = Args()
    a.p0 = _fp(x)
    a.p11 = _fp(desc)
    a.p1 = _fp(want)
    for t in range(count):
        op_rnv_im2col(t, a)
    a.p1 = _fp(got)
    for step in range(3):  # ranges of 1, 7 and all the elements: they start inside a row and inside a run of taps
        var by = 1 if step == 0 else (7 if step == 1 else count)
        for i in range(count):
            got[i] = Float32(9.0)
        for lo in range(0, count, by):
            host_range[OP_RNV_IM2COL](lo, min(lo + by, count), a)
        _same(got, want, "im2col " + String(which) + " by " + String(by))
    # the output words: [rows, OC] to planes, with the bias where the block asks for one
    var OC = words[CP_OC]
    var y2 = _wave(N * spatial * OC, 30 + which)
    var bias = _wave(OC, 40)
    var outs = N * spatial * OC
    var want_out = List[Float32](length=outs, fill=Float32(9.0))
    var got_out = List[Float32](length=outs, fill=Float32(9.0))
    var o = Args()
    o.p0 = _fp(y2)
    o.p1 = _fp(bias)
    o.p11 = _fp(desc)
    o.p2 = _fp(want_out)
    for t in range(outs):
        op_rnv_conv_out(t, o)
    o.p2 = _fp(got_out)
    for lo in range(0, outs, 5):
        host_range[OP_RNV_CONV_OUT](lo, min(lo + 5, outs), o)
    _same(got_out, want_out, "convolution output " + String(which))
    # read through their addresses above
    _ = len(desc)
    _ = len(x)
    _ = len(y2)
    _ = len(bias)


def test_convolution_ranges() raises:
    check_cases("convolution ranges", 3, _im2col_case)


def _group_case(which: Int) raises:
    """A grouped convolution's three products: 5 rows, 2 groups of 2 inputs and 3 outputs, a window of 3 taps."""
    comptime ROWS = 5
    comptime IN = 4
    comptime OUT = 6
    comptime KK = 3
    var form = RNG_FWD if which == 0 else (RNG_DW if which == 1 else RNG_DCOLS)
    var desc = _words(rn_conv_group_words(form, ROWS, IN, OUT, KK, 2))
    var cols = _wave(ROWS * IN * KK, 50)
    var weight = _wave(OUT * (IN // 2) * KK, 51)
    var grow = _wave(ROWS * OUT, 52)
    var count = ROWS * OUT if which == 0 else (OUT * (IN // 2) * KK if which == 1 else ROWS * IN * KK)
    var want = List[Float32](length=count, fill=Float32(9.0))
    var got = List[Float32](length=count, fill=Float32(9.0))
    var a = Args()
    a.p0 = _fp(cols) if which == 0 else _fp(grow)
    a.p1 = _fp(cols) if which == 1 else _fp(weight)
    a.p11 = _fp(desc)
    a.p2 = _fp(want)
    for t in range(count):
        op_rn_bmm(t, a)
    a.p2 = _fp(got)
    for lo in range(0, count, 4):
        host_range[OP_RN_BMM](lo, min(lo + 4, count), a)
    _same(got, want, "grouped product " + String(which))
    # the chain's terms: a group's 2 x 3 taps, the 5 rows, a group's 3 outputs; two operations each, four beside them
    var terms = 6 if which == 0 else (5 if which == 1 else 3)
    require(host_bmm_weight(a) == 2 * terms + 4, "the weight of grouped product " + String(which))
    _ = len(desc)
    _ = len(cols)
    _ = len(weight)
    _ = len(grow)


def test_grouped_products() raises:
    check_cases("grouped products", 3, _group_case)


def test_grouped_product_by_hand() raises:
    # one row, two groups of one input and one output, a window of two taps: 1 x 10 + 2 x 20 and 3 x 30 + 4 x 40
    var desc = _words(rn_conv_group_words(RNG_FWD, 1, 2, 2, 2, 2))
    var cols: List[Float32] = [Float32(1.0), Float32(2.0), Float32(3.0), Float32(4.0)]
    var weight: List[Float32] = [Float32(10.0), Float32(20.0), Float32(30.0), Float32(40.0)]
    var out = List[Float32](length=2, fill=Float32(0.0))
    var a = Args()
    a.p0 = _fp(cols)
    a.p1 = _fp(weight)
    a.p2 = _fp(out)
    a.p11 = _fp(desc)
    host_range[OP_RN_BMM](0, 2, a)
    require(out[0] == Float32(50.0) and out[1] == Float32(250.0), "the two groups' words are 50 and 250")
    _ = len(desc)
    _ = len(cols)
    _ = len(weight)


# ================================================================ the tridiagonal solver's fold, the forest's tables


def _fold_case(filled: Int) raises:
    """The device's fold of 256 slots, written out, against the host's of `filled`; -0.0 alone included."""
    var values = _wave(max(filled, 1), 60 + filled)
    if filled % 5 == 1:
        for t in range(filled):
            values[t] = Float32(-0.0)
    var whole = Array[Float32, TD_TPB](fill=Float32(0.0))
    var short = Array[Float32, TD_TPB](fill=Float32(7.0))  # what an unwritten slot holds must not matter
    for t in range(filled):
        whole[t] = values[t]
        short[t] = values[t]
    var w = TD_TPB // 2
    while w > 0:
        for t in range(w):
            whole[t] = tf_add(whole[t], whole[t + w])
        w = w // 2
    require(bitcast[DType.uint32](_td_tree(short, filled)) == bitcast[DType.uint32](whole[0]),
            "the fold of " + String(filled) + " slots")


def test_tridiagonal_fold() raises:
    check_cases("tridiagonal fold", TD_TPB + 1, _fold_case)


def test_forest_tables_built_once() raises:
    var first = XORWOW_TABLES.get_or_create_ptr()
    var again = XORWOW_TABLES.get_or_create_ptr()
    require(Int(first[].sequence.unsafe_ptr()) == Int(again[].sequence.unsafe_ptr()), "one copy a process")
    var built = build_xorwow_tables()
    require(len(built.sequence) == len(first[].sequence) and len(built.offset) == len(first[].offset), "the tables' sizes")
    for i in range(len(built.sequence)):
        if built.sequence[i] != first[].sequence[i] or built.offset[i] != first[].offset[i]:
            raise Error("the kept tables differ from the built ones at word " + String(i))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
