# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A host split moves no bit, and a small one is not made (lane w944). For the splits whose rule or schedule that lane
changed: the answer of a call large enough to split over the cores is, word for word, the answer of calls of one row,
which never split (Gaussian-process kernels, UMAP.transform); two folds over partials give the same words at every
worker ceiling from 1 to 7, set inside the check (lane w944a: the row comparisons cover maps, where a row is one
task's whatever the count; a fold's partials are cut where the task count puts them); a launch of the networks' host executor taken range by
range is its element bodies' words wherever a range starts (sequence/host_ranges.mojo); the tridiagonal eigensolver's
shortened fold is the device's 256-slot fold; and the grain rule keeps the small calls on their thread. Lane w963: the
splits priced from their bodies (survival and Cox steps, competing risks, tapers and filter taps, twiddles, corrected
p-values, sparse grouping, ComBat's non-parametric posterior, labels, digests, graph components, text counts, graph
launches, both host products and the byte language model) give the same words at every ceiling from 1 to 7, and the work a
product and a member's fit state, with the fit's own settings (core/member_fit_work.mojo), is the one counted by hand.
Lane w969: so do sampler chains, AutoARIMA's orders, the state-space filters, causal's folds and predictions, a batch source's
reads, the spatial stages and a tokenizer's batch (checks/native_tests/host_grain_stages_suite.mojo), and those whose tasks do not
follow the ceiling are held to one unit alone or to the values known by hand.

Run it as it is and with MOJOLEARN_CPU_THREADS=1 (the ceiling is read once a process): the digests it prints are the
same. Host only; the element comparisons run over the host cores.
"""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.rankn_bmm_ops import OP_RN_BMM, op_rn_bmm
from autograd.rankn_conv_ops import OP_RNV_CONV_OUT, OP_RNV_IM2COL, op_rnv_conv_out, op_rnv_im2col
from autograd.rules_conv2d import RNG_DCOLS, RNG_DW, RNG_FWD, rn_conv_group_words
from checks.native_tests.host_grain_stages_suite import stage_words
from checks.native_tests.testsuite_cases import check_cases, require
from checks.numerics import PIN_DETERMINISM
from combat.combat import combat_fit
from combat.combat_work import CombatSpec
from core.fitted_digest import fitted_digest_hex
from core.host_predict_threads import (
    _HOST_THREAD_POLICY, HOST_MIN_TASK_WORK, host_predict_task_count_work, host_predict_workers,
)
from core.label_encode import LABEL_KIND_I64, host_unique_inverse
from core.labels_score_encode import score_encode_dense
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_LOGISTIC,
    MEMBER_FAMILY_MLP, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_TREE, MEMBER_FAMILY_XLINEAR,
)
from core.member_fit_work import (
    MEMBER_NESTED_AT, MEMBER_NESTED_WORDS, MEMBER_WORK_MOST, MemberNestedWork, member_answer_work, member_fit_work, member_work_times,
    MEMBER_CLONES_CLASSES, MEMBER_CLONES_OUTPUTS, MEMBER_CLONES_PAIRS,
)
from core.native_archive_write import NativeArchiveMember
from core.padjust64 import ADJ_BH, ADJ_HOLM_SIDAK, padjust_set_wide
from core.sha256 import sha256_hex_addr
from core.sparse_coo_csr_impl import sparse_coo_to_csr_summed
from gemm.contract import OP_NN
from gemm.host.gemm_host_rows import GhrPtr, gemm_host_rows_into, ghr_work
from gaussian_process.gp_leaf_cells import GP_K_EXPSINE, GP_K_PAIRWISE, GP_K_RATQUAD
from gaussian_process.host.gp_leaf_rows import gp_host_leaf_rows, gp_host_matern_nu_rows
from isolation_forest.impl.rng.xorwow import XORWOW_TABLES, build_xorwow_tables
from kernel_methods.kernel_cells import PK_POLYNOMIAL
from sequence.exec import host_launch_tasks
from sequence.host_ranges import host_bmm_weight, host_range
from sequence.ops import Args, FP
from signal.design_words import DW
from signal.dpss import DPSS_NORM_SUBSAMPLE
from signal.host.design_host import design_firwin_host
from signal.host.dpss_host import dpss_host
from signal.windows import WIN_HAMMING
from spectral.host.umap_spectral_components_host import _host_components
from spectral.impl.sparse.coo import CooGraph
from survival.common import F64P, I32P
from survival.cox import COX_BRESLOW, COX_EFRON, HostCoxSteps, cox_prepare
from survival.km import KM_CI_LOGLOG, km_fit
from survival.logrank import LR_FLEMING_HARRINGTON, logrank_zv_host
from survx.aj import aj_fit
from tokenizer.text_features import DocTerms, text_csr_from_terms, text_shard, text_vocabulary
from training.byte_lm_config import ByteConfig
from training.byte_lm_host import byte_host_logits_threaded
from umap.host.umap_oracle import host_umap_transform
from umap.params import UMAPParams
from x_cnn.host.gemm_host import GW, gemm_host_into, gemm_work
from x_cnn.shape_words import CP_LEN, CP_OC, CP_OH, CP_OW, conv_params
from x_decomp.eigh_tridiag_cells import TD_TPB, tf_add
from x_decomp.eigh_tridiag_host import _td_tree
from x_decomp.pca_oracle import host_gram_splitk
from x_fft.fft_plan import fft_twiddle_table
from x_neighbors.graph_host import op_louvain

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
    """Two folds over partials at a ceiling of `workers`: a Gram matrix over its 128 chunk partials (x_decomp/
    pca_oracle.mojo `host_gram_splitk`, 5.5 million operations, work enough for seven tasks) and the identical product
    in its two schedules (x_cnn/host/gemm_host.mojo: 48 rows split by rows, 3 rows of many leaves split by leaves), whose
    task count is asked for: the work the product states follows the machine's vector width, and on a wide one these
    are too small to split by themselves. Every count from 2 to 7 cuts the partials at other places."""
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
    gemm_host_into(_at(a), _at(b), _at(c), OP_NN, M, N, K, workers, 0)
    for i in range(M * N):
        out.append(c[i])
    comptime LM = 3
    comptime LN = 64
    comptime LK = 20000
    var la = _wave(LM * LK, 75)
    var lb = _wave(LK * LN, 76)
    var lc = List[Float32](length=LM * LN, fill=Float32(9.0))
    gemm_host_into(_at(la), _at(lb), _at(lc), OP_NN, LM, LN, LK, workers, 1)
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


# ================================================================ the sites priced from their bodies, at every ceiling


def _f64(ref values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _dw(ref values: List[UInt64]) -> DW:
    return DW(unsafe_from_address=Int(values.unsafe_ptr()))


def _take(mut words: List[UInt64], values: List[Float64]):
    for i in range(len(values)):
        words.append(bitcast[DType.uint64](values[i]))


def _survival_words() raises -> List[UInt64]:
    """A weighted Kaplan-Meier curve with its log-log band and a Fleming-Harrington log-rank test of three groups on
    24,000 subjects: every split of survival/km.mojo's fit and of survival/logrank.mojo."""
    comptime N = 24000
    var wave = _wave(3 * N, 81)
    var dur = List[Float64](length=N, fill=0.0)
    var ev = List[Float64](length=N, fill=0.0)
    var wt = List[Float64](length=N, fill=0.0)
    var codes = List[Int32](length=N, fill=Int32(0))
    for i in range(N):
        dur[i] = Float64(wave[i]) + 2.5
        ev[i] = 1.0 if wave[N + i] > Float32(-0.5) else 0.0
        wt[i] = Float64(wave[2 * N + i]) + 2.25
        codes[i] = Int32(i % 3)
    var none = List[Float64](length=1, fill=0.0)
    var words = List[UInt64]()
    var fit = km_fit(_f64(dur), _f64(ev), _f64(wt), _f64(none), N, False, _f64(none), 0, 0.05, KM_CI_LOGLOG)
    _take(words, fit.survival)
    _take(words, fit.variance)
    _take(words, fit.band)
    var z = List[Float64](length=3, fill=0.0)
    var v = List[Float64](length=4, fill=0.0)
    logrank_zv_host(_f64(dur), _f64(ev), _f64(wt), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), N, 3, -1.0,
                    LR_FLEMING_HARRINGTON, 1.0, 0.5, _f64(z), _f64(v))
    _take(words, z)
    _take(words, v)
    # read or written through their addresses above
    _ = len(dur)
    _ = len(ev)
    _ = len(wt)
    _ = len(codes)
    _ = len(none)
    return words^


def _table_words() raises -> List[UInt64]:
    """Four Slepian tapers of 512 points under the 'subsample' norm with their ratios (signal/host/dpss_host.mojo), 50,000
    twiddles (x_fft/fft_plan.mojo), the Benjamini-Hochberg and the Holm-Sidak corrections of 60,000 p-values as one
    wide set (core/padjust64.mojo) and 120,000 entries grouped by row, repeats summed (core/sparse_coo_csr_impl.mojo)."""
    comptime T = 512
    comptime KM = 4
    var words = List[UInt64](length=KM * T, fill=UInt64(0))
    var ratios = List[UInt64](length=KM, fill=UInt64(0))
    dpss_host(T, bitcast[DType.uint64](Float64(2.5)), KM, DPSS_NORM_SUBSAMPLE, True, True, _dw(words), _dw(ratios))
    for i in range(KM):
        words.append(ratios[i])
    var twiddles = fft_twiddle_table(50000)
    for i in range(len(twiddles)):
        words.append(UInt64(bitcast[DType.uint32](twiddles[i])))
    comptime M = 60000
    var wave = _wave(M, 82)
    var p = List[Float64](length=M, fill=0.0)
    for i in range(M):
        p[i] = (Float64(wave[i]) + 2.0) / 4.0
    var q = List[Float64](length=M, fill=0.0)
    var none = List[Float64](length=1, fill=0.0)
    for method in [ADJ_BH, ADJ_HOLM_SIDAK]:
        padjust_set_wide(_f64(p), 1, M, method, 1.0, _f64(q), 1, False, False, _f64(none), 0)
        _take(words, q)
    comptime NNZ = 120000
    comptime ROWS = 700
    comptime COLS = 90
    var rows = List[Int32](length=NNZ, fill=Int32(0))
    var cols = List[Int32](length=NNZ, fill=Int32(0))
    for i in range(NNZ):
        rows[i] = Int32((i * 7919) % ROWS)
        cols[i] = Int32((i * 104729) % COLS)
    var vals = _wave(NNZ, 83)
    var ptr = List[Int32](length=ROWS + 1, fill=Int32(0))
    var idx = List[Int32](length=NNZ, fill=Int32(0))
    var held = List[Float32](length=NNZ, fill=Float32(0.0))
    var count = sparse_coo_to_csr_summed(ROWS, COLS, NNZ, Int(rows.unsafe_ptr()), Int(cols.unsafe_ptr()),
                                         Int(vals.unsafe_ptr()), Int(ptr.unsafe_ptr()), Int(idx.unsafe_ptr()),
                                         Int(held.unsafe_ptr()))
    require(count > 0, "the grouped matrix has entries")
    for i in range(ROWS + 1):
        words.append(UInt64(Int(ptr[i])))
    for i in range(count):
        words.append(UInt64(Int(idx[i])))
        words.append(UInt64(bitcast[DType.uint32](held[i])))
    # read or written through their addresses above
    _ = len(p)
    _ = len(none)
    _ = len(rows)
    _ = len(cols)
    _ = len(vals)
    return words^


def _combat_words() raises -> List[UInt64]:
    """ComBat's non-parametric posterior (combat/combat.mojo): 60 rows of three batches, 90 features, 7 million
    operations in that one split, which has a cut of its own."""
    comptime N = 60
    comptime D = 90
    var table = _wave(N * (D + 1), 84)
    for i in range(N):
        table[i * (D + 1)] = Float32(i % 3)
    var spec = CombatSpec()
    spec.batch_col = 0
    spec.parametric = False
    var model = combat_fit(Int(table.unsafe_ptr()), N, D + 1, spec, True)
    var words = List[UInt64]()
    _take(words, model.gamma_star)
    _take(words, model.delta_star)
    _take(words, model.var_pooled)
    _ = len(table)
    return words^


def _take32(mut words: List[UInt64], values: List[Float32]):
    for i in range(len(values)):
        words.append(UInt64(bitcast[DType.uint32](values[i])))


def _take_ids(mut words: List[UInt64], values: List[Int32]):
    for i in range(len(values)):
        words.append(UInt64(bitcast[DType.uint32](values[i])))


def _event_words() raises -> List[UInt64]:
    """A Cox model's step (survival/cox.mojo: the log-likelihood, its gradient and Hessian under both tie rules) on 20,000
    subjects of three covariates and 300 distinct times, and the Aalen-Johansen estimate of one cause of two
    (survx/aj.mojo) on 24,000."""
    comptime N = 24000
    comptime M = 20000
    comptime C = 3
    var wave = _wave(2 * N, 85)
    var dur = List[Float64](length=N, fill=0.0)
    var tied = List[Float64](length=N, fill=0.0)
    var codes = List[Float64](length=N, fill=0.0)
    var ev = List[Float64](length=N, fill=0.0)
    var wt = List[Float64](length=N, fill=0.0)
    var strata = List[Int32](length=N, fill=Int32(0))
    for i in range(N):
        dur[i] = Float64(wave[i]) + 2.5
        tied[i] = Float64(1 + (i * 7919) % 300)
        codes[i] = Float64(i % 3)
        ev[i] = Float64(i % 2)
        wt[i] = Float64(wave[N + i]) + 2.25
    var none = List[Float64](length=1, fill=0.0)
    var words = List[UInt64]()
    var fit = aj_fit(_f64(dur), _f64(codes), _f64(wt), _f64(none), N, False, 1.0, _f64(none), 0, 0.05)
    _take(words, fit.cif)
    _take(words, fit.variance)
    _take(words, fit.lower)
    _take(words, fit.upper)
    var wide = _wave(M * C, 86)
    var x = List[Float64](length=M * C, fill=0.0)
    for i in range(M * C):
        x[i] = Float64(wide[i])
    var data = cox_prepare(_f64(x), _f64(tied), _f64(ev), _f64(wt), I32P(unsafe_from_address=Int(strata.unsafe_ptr())),
                           False, _f64(none), False, M, C, 1, List[Float64](length=C, fill=0.0),
                           List[Float64](length=C, fill=1.0))
    var steps = HostCoxSteps(data^)
    var beta: List[Float64] = [0.25, -0.5, 0.125]
    for ties in [COX_EFRON, COX_BRESLOW]:
        var step = steps.evaluate(beta, ties)
        words.append(bitcast[DType.uint64](step.loglik))
        _take(words, step.grad)
        _take(words, step.hess)
    # read through their addresses above
    _ = len(dur)
    _ = len(tied)
    _ = len(codes)
    _ = len(ev)
    _ = len(wt)
    _ = len(strata)
    _ = len(none)
    _ = len(x)
    return words^


def _label_words() raises -> List[UInt64]:
    """500,000 integer labels numbered by the radix passes (core/label_encode.mojo) and by the table of values
    (core/labels_score_encode.mojo), four megabytes of a fitted field hashed (core/fitted_digest.mojo), and the
    components of a graph of 300,000 vertices (spectral/host/umap_spectral_components_host.mojo)."""
    comptime N = 500000
    var labels = List[Int64](length=N, fill=Int64(0))
    for i in range(N):
        labels[i] = Int64((i * 7919) % 3001) - Int64(1500)
    var classes = List[UInt64](length=N, fill=UInt64(0))
    var codes = List[Int32](length=N, fill=Int32(0))
    var labels_at = Int(labels.unsafe_ptr())
    var classes_at = Int(classes.unsafe_ptr())
    var codes_at = Int(codes.unsafe_ptr())
    var k = host_unique_inverse(
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=labels_at), N, LABEL_KIND_I64,
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=classes_at),
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_at))
    require(k == 3001, "the labels' classes")
    var words = List[UInt64]()
    for i in range(k):
        words.append(classes[i])
    _take_ids(words, codes)
    for i in range(N):
        codes[i] = Int32(-1)
    require(score_encode_dense(labels_at, 8, N, classes_at, codes_at) == 3001, "the labels' classes by the table")
    for i in range(3001):
        words.append(classes[i])
    _take_ids(words, codes)
    comptime F = 1000000
    var held = _wave(F, 87)
    var shape: List[Int] = [F]
    var strides: List[Int] = [4]
    var members = List[NativeArchiveMember]()
    members.append(NativeArchiveMember(String("coef_"), String("<f4"), shape^, strides^, Int(held.unsafe_ptr()), 4 * F, 4,
                                       List[UInt8]()))
    var digest = fitted_digest_hex(String("Model"), members)
    for byte in digest.as_bytes():
        words.append(UInt64(byte))
    # v joined to v + 500: 500 components of 600 vertices each, numbered by their smallest vertex
    comptime V = 300000
    comptime E = V - 500
    var heads = List[Int32](length=E, fill=Int32(0))
    var tails = List[Int32](length=E, fill=Int32(0))
    for e in range(E):
        heads[e] = Int32(e)
        tails[e] = Int32(e + 500)
    var graph = CooGraph(V, heads^, tails^, List[Float32](length=E, fill=Float32(1.0)))
    var comp = List[Int32]()
    require(_host_components(graph, comp) == 500, "the graph's components")
    require(comp[499] == 499 and comp[500] == 0 and comp[V - 1] == 499, "the components' numbers")
    _take_ids(words, comp)
    # read or written through their addresses above
    _ = len(labels)
    _ = len(classes)
    _ = len(codes)
    _ = len(held)
    return words^


def _text_words() raises -> List[UInt64]:
    """The vocabulary and the count matrix of 2,000 documents of 30 terms (tokenizer/text_features.mojo)."""
    var docs = List[DocTerms]()
    for i in range(2000):
        var doc = DocTerms()
        for j in range(30):
            var key = "w" + String((i * 31 + j * 97) % 4001)
            doc.shards.append(text_shard(key))
            doc.keys.append(key^)
            doc.counts.append(1 + (i + j) % 4)
        docs.append(doc^)
    var vocab = text_vocabulary(docs)
    var words = List[UInt64]()
    for i in range(len(vocab.terms)):
        for byte in vocab.terms[i].as_bytes():
            words.append(UInt64(byte))
        words.append(UInt64(vocab.df[i]))
        words.append(UInt64(vocab.tf[i]))
    var counts = text_csr_from_terms(docs, vocab, False)
    for i in range(len(counts.indptr)):
        words.append(UInt64(Int(counts.indptr[i])))
    _take_ids(words, counts.indices)
    _take(words, counts.data)
    return words^


def _launch_words(workers: Int) raises -> List[UInt64]:
    """Louvain on 1,200 nodes in thirty blocks (x_neighbors/graph_host.mojo: a launch's items in chunks of equal work), a
    low-pass filter of 20,001 taps (signal/host/design_host.mojo), the row-major product in its two forms, 4 rows by
    columns and 160 rows packed (gemm/host/gemm_host_rows.mojo), and the byte language model's logits over at most
    `workers` threads (training/byte_lm_host.mojo: three rows, split by rows and then by tokens)."""
    comptime N = 1200
    var a = List[Float32](length=N * N, fill=Float32(0.0))
    for i in range(N):
        for j in range(i + 1, N):
            if i // 40 == j // 40 or (i * 31 + j * 17) % 211 == 0:
                a[i * N + j] = Float32(1.0)
                a[j * N + i] = Float32(1.0)
    var labels = List[Int32](length=N, fill=Int32(-9))
    var info = List[Float32](length=2, fill=Float32(0.0))
    op_louvain(Int(a.unsafe_ptr()), Int(labels.unsafe_ptr()), Int(info.unsafe_ptr()), N, 0, Float32(1.0), Float32(1e-7))
    var words = List[UInt64]()
    _take_ids(words, labels)
    _take32(words, info)
    comptime TAPS = 20001
    var edges: List[UInt64] = [UInt64(0), bitcast[DType.uint64](Float64(0.25))]
    var taps = List[UInt64](length=TAPS, fill=UInt64(0))
    design_firwin_host(TAPS, _dw(edges), 2, WIN_HAMMING, UInt64(0), UInt64(0), 0, True, True, _dw(taps), True)
    words.extend(taps.copy())
    comptime K = 1500
    comptime WIDE = 4111
    comptime TALL = 160
    var left = _wave(TALL * K, 88)
    var right = _wave(K * WIDE, 89)
    var few = List[Float32](length=4 * WIDE, fill=Float32(9.0))
    var packed = List[Float32](length=TALL * 500, fill=Float32(9.0))
    gemm_host_rows_into(_fp_rows(left), _fp_rows(right), _fp_rows(few), OP_NN, 4, WIDE, K)
    gemm_host_rows_into(_fp_rows(left), _fp_rows(right), _fp_rows(packed), OP_NN, TALL, 500, K)
    _take32(words, few)
    _take32(words, packed)
    comptime if PIN_DETERMINISM:  # the byte model's host forward is the identical mode's alone
        var config = ByteConfig(3, 64, 64, 4, 2, 16, 128, 2, 256)
        var params = _wave(config.n_total(), 90)
        for i in range(len(params)):
            params[i] = params[i] * Float32(0.125)
        var ids = List[Int32](length=3 * 64, fill=Int32(0))
        for i in range(len(ids)):
            ids[i] = Int32((i * 37) % 256)
        _take32(words, byte_host_logits_threaded(params, ids, 3, 64, config, workers))
    # read or written through their addresses above
    _ = len(a)
    _ = len(edges)
    _ = len(left)
    _ = len(right)
    return words^


def _fp_rows(ref values: List[Float32]) -> GhrPtr:
    return GhrPtr(unsafe_from_address=Int(values.unsafe_ptr()))


def _priced_words(workers: Int) raises -> List[UInt64]:
    var before = _ceiling(workers)
    var words = _survival_words()
    words.extend(_table_words())
    words.extend(_combat_words())
    words.extend(_event_words())
    words.extend(_label_words())
    words.extend(_text_words())
    words.extend(_launch_words(workers))
    words.extend(stage_words())
    _ = _ceiling(before)
    return words^


def test_priced_sites_at_every_ceiling() raises:
    # serial on purpose, as the folds above: the ceiling is the process's
    var one = _priced_words(1)
    for workers in range(2, 8):
        var words = _priced_words(workers)
        require(len(words) == len(one), "the priced sites' lengths at a ceiling of " + String(workers))
        for i in range(len(one)):
            if words[i] != one[i]:
                raise Error("the priced sites at a ceiling of " + String(workers) + ": word " + String(i))
    print("GRAIN priced", sha256_hex_addr(Int(one.unsafe_ptr()), 8 * len(one)))
    _ = len(one)


def test_stated_work_by_hand() raises:
    # a product's row takes a step an inner index: two vectors and one cell of a tail, the cell counted twice: 4 units
    require(gemm_work(3, 2 * GW + 1, 5) == 60, "3 rows x 5 inner x (2 vectors + 2 x 1 cell)")
    require(gemm_work(4, 1, 100) == 800, "a matrix and a vector: 4 x 100 scalar steps of 2")
    # a 64 x 64 x 64 product is 262,144 multiply-adds, below the least split however they are counted
    require(host_predict_task_count_work(64, gemm_work(64, 64, 64)) == 1, "a 64 x 64 x 64 product is not split")
    # three columns are walked as one whole panel of four vectors; four rows or fewer take the unpacked form
    require(ghr_work(5, 3, 3) == 60, "5 rows x 3 inner x one panel of 4 vectors")
    require(ghr_work(2, GW + 3, 3) == 48, "2 x (2 rows x 3 inner x (1 vector + 3 cells))")
    # a scaler reads 10 x 3 cells sixteen times over; a least-squares fit forms 3 x 3 products over them, solves, and
    # makes its passes: 2 x 30 x 3 + 8 x 27 + 32 x 30
    var none = List[Float64]()  # a plan that names no setting: the family's usual ones
    require(member_fit_work(MEMBER_FAMILY_SCALER, none, 10, 3) == 480, "a scaler's fit")
    require(member_fit_work(MEMBER_FAMILY_LINEAR, none, 10, 3) == 1356, "a least-squares fit")
    # sixteen rows halve four times: 16 x 32 cells x 4 levels
    require(member_fit_work(MEMBER_FAMILY_TREE, none, 16, 2) == 2048, "a tree's fit")
    require(host_predict_task_count_work(8, 8 * member_fit_work(MEMBER_FAMILY_LINEAR, none, 50, 4)) == 1,
            "eight small linear fits run on their caller")
    if host_predict_workers() > 1:
        require(host_predict_task_count_work(8, 8 * member_fit_work(MEMBER_FAMILY_FOREST, none, 2000, 20)) > 1,
                "eight forests are fitted at once")
        require(host_predict_task_count_work(1024, gemm_work(1024, 1024, 1024)) > 1, "a large product is split")


def _bits(value: Int) -> Float64:
    return bitcast[DType.float64](Int64(value))


def test_a_fits_settings_by_hand() raises:
    # five trees of at most two levels on 16 x 2: 4 x 32 cells x 2 x 5; an answer of 10 rows walks the five: 64 x 10 x 5
    var forest = List[Float64](length=67, fill=0.0)
    forest[22] = _bits(5)
    forest[25] = _bits(2)
    require(member_fit_work(MEMBER_FAMILY_FOREST, forest, 16, 2) == 1280, "a forest's trees and depth")
    require(member_answer_work(MEMBER_FAMILY_FOREST, forest, 10, 2) == 3200, "a forest's answer")
    # ten rounds of three levels on 10 x 3: 4 x 30 x 3 x 10. The words follow the loss name, 'RMSE'
    var boosted: List[Float64] = [1.0, 4.0, 82.0, 77.0, 83.0, 69.0, _bits(10), _bits(128), _bits(3)]
    require(member_fit_work(MEMBER_FAMILY_GBDT, boosted, 10, 3) == 3600, "a boosted model's rounds and depth")
    # a pass over 10 x 3 is 10 x (4 x 3 + 32) = 440: ten iterations are ten passes, the usual bound of a hundred is
    # some fifty, a bound of a thousand ten times those
    var logistic = List[Float64](length=10, fill=0.0)
    logistic[4] = 10.0
    require(member_fit_work(MEMBER_FAMILY_LOGISTIC, logistic, 10, 3) == 4400, "ten iterations")
    logistic[4] = 100.0
    require(member_fit_work(MEMBER_FAMILY_LOGISTIC, logistic, 10, 3) == 22000, "the usual bound")
    logistic[4] = 1000.0
    require(member_fit_work(MEMBER_FAMILY_LOGISTIC, logistic, 10, 3) == 220000, "ten times the usual bound")
    # LassoCV: 3 folds x 10 alphas x 4 sweeps of 440
    var path = List[Float64](length=11, fill=0.0)
    path[0] = 11.0
    path[6] = 3.0
    path[7] = 10.0
    path[9] = 1.0
    require(member_fit_work(MEMBER_FAMILY_XLINEAR, path, 10, 3) == 52800, "folds and alphas")
    # hidden layers of 10 and 4 on 5 features: 5 x 10 + 10 x 4 + 4 = 94 weights, 10 rows, 3 epochs
    var network = List[Float64](length=23, fill=0.0)
    network[15] = 3.0
    network[19] = 2.0
    network[21] = 10.0
    network[22] = 4.0
    require(member_fit_work(MEMBER_FAMILY_MLP, network, 10, 5) == 2820, "a network's epochs and widths")
    require(host_predict_task_count_work(2, 2 * member_fit_work(MEMBER_FAMILY_MLP, network, 50, 4)) == 1,
            "two short fits of a small network run on their caller")
    network[15] = 20000.0
    # no product of sizes and settings wraps: it is held at the most a member states
    require(member_work_times(1 << 40, 1 << 40) == MEMBER_WORK_MOST, "a product past the bound")
    if host_predict_workers() > 1:
        # 4 x 10 + 10 x 4 + 4 = 84 weights x 50 rows x 20,000 epochs: 84 million operations each
        require(host_predict_task_count_work(2, 2 * member_fit_work(MEMBER_FAMILY_MLP, network, 50, 4)) == 2,
                "two long fits of a small network run at once")


def _about(got: Int, want: Int, what: String) raises:
    """Within one part in a thousand: the price is interpolated in its logarithm."""
    require(1000 * abs(got - want) <= want, what + ": " + String(got) + ", not " + String(want))


def test_a_nested_fits_price_by_hand() raises:
    # a composition whose admission wrote no price: a thread's worth, as an answer of some hundred walks
    var none = List[Float64]()
    var bagging: List[Float64] = [6.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    require(member_fit_work(MEMBER_FAMILY_ENSEMBLE, bagging, 10, 3) == HOST_MIN_TASK_WORK, "no price: a thread's worth")
    require(member_answer_work(MEMBER_FAMILY_ENSEMBLE, bagging, 10, 3) == 64000, "no price: a hundred walks a row")
    # ten scalers of 16 operations a cell: 160 a cell at every size, between the four sizes that were priced and past them
    var price = MemberNestedWork()
    price.add(MEMBER_FAMILY_SCALER, none, 10, 10)
    price.put(bagging)
    require(len(bagging) == MEMBER_NESTED_AT + MEMBER_NESTED_WORDS, "seven words behind the composition's own six")
    require(bagging[MEMBER_NESTED_AT + 6] == 0.0, "a bagging clones for no class and no output")
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, bagging, 1000, 20), 3200000, "ten scalers on 1,000 x 20")
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, bagging, 16, 2), 5120, "ten scalers on 16 x 2")
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, bagging, 1000000, 500), 80000000000, "ten scalers on a million x 500")
    require(host_predict_task_count_work(8, 8 * member_fit_work(MEMBER_FAMILY_ENSEMBLE, bagging, 16, 2)) == 1,
            "eight small baggings run on their caller")
    # a scaler's answer is a product a row: 256 x (4 x 4 + 32) = 12,288 on the few rows and columns that were priced, ten of them
    _about(member_answer_work(MEMBER_FAMILY_ENSEMBLE, bagging, 256, 4), 122880, "ten answers")
    # a search of three folds over that bagging: three times its price, by the search's own words
    var search: List[Float64] = [10.0, 2.0, 0.0, 3.0, 0.0, 0.0]
    var outer = MemberNestedWork()
    outer.add(MEMBER_FAMILY_ENSEMBLE, bagging, 3, 1)
    outer.put(search)
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, search, 1000, 20), 9600000, "a composition in a composition")


def test_clones_a_class_and_an_output_by_hand() raises:
    """A scaler's fit is 16 x 1,000 x 20 = 320,000 operations: one of five classes is five of them, of two classes one."""
    var none = List[Float64]()
    var rest: List[Float64] = [4.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    var by_class = MemberNestedWork()
    by_class.rule = MEMBER_CLONES_CLASSES
    by_class.add(MEMBER_FAMILY_SCALER, none, 1, 1)
    by_class.put(rest)
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, rest, 1000, 20), 320000, "one clone, the count not said")
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, rest, 1000, 20, 0, 2), 320000, "two classes, one clone")
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, rest, 1000, 20, 0, 5), 1600000, "five classes")
    _about(member_answer_work(MEMBER_FAMILY_ENSEMBLE, rest, 256, 4, 5), 61440, "five answers of 12,288")
    # ten pairs of five classes: two fifths of the rows each, four fits' worth; ten answers of every row
    var pairs: List[Float64] = [22.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    var by_pair = MemberNestedWork()
    by_pair.rule = MEMBER_CLONES_PAIRS
    by_pair.add(MEMBER_FAMILY_SCALER, none, 1, 1)
    by_pair.put(pairs)
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, pairs, 1000, 20, 0, 5), 1280000, "ten pairs")
    _about(member_answer_work(MEMBER_FAMILY_ENSEMBLE, pairs, 256, 4, 5), 122880, "ten pairs' answers")
    # a bagging of ten of the first: fifty scalers of five classes, wherever the clones are made
    var bagged: List[Float64] = [6.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    var ten = MemberNestedWork()
    ten.add(MEMBER_FAMILY_ENSEMBLE, rest, 10, 10)
    ten.put(bagged)
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, bagged, 1000, 20, 0, 5), 16000000, "ten times five classes")
    # one of the first for each of three outputs, and a search of two folds over that
    var multi: List[Float64] = [12.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    var by_output = MemberNestedWork()
    by_output.rule = MEMBER_CLONES_OUTPUTS
    by_output.add(MEMBER_FAMILY_ENSEMBLE, rest, 1, 1)
    by_output.put(multi)
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, multi, 1000, 20, 0, 5, 3), 4800000, "three outputs of five classes")
    var search: List[Float64] = [10.0, 2.0, 0.0, 2.0, 0.0, 0.0]
    var folds = MemberNestedWork()
    folds.add(MEMBER_FAMILY_ENSEMBLE, multi, 2, 1)
    folds.put(search)
    _about(member_fit_work(MEMBER_FAMILY_ENSEMBLE, search, 1000, 20, 0, 5, 3), 9600000, "two folds of three outputs")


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
