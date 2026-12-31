# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The scorecard entry's operations and request layouts (lane scorecard-1, 2026-11-29): one `NativeDescriptorCall` per
column, x_prep/scorecard_device.mojo on a GPU and x_prep/host/scorecard_host.mojo on the CPU, called with plain values.

Every operation is ONE call: its inputs are uploaded once, its stages run in stream order on the x_prep context, its
results are downloaded once (one synchronize); the CPU column runs the same units over the host cores. Request
layouts (a: addresses, p: Int words, f: Float64 words); x_prep/scorecard.mojo has the output layouts:
  SC_OP_BIN_FIT    a [x (f32 n x d, NaN = missing), y (i32 n, 0 / 1), kinds (i32 d, then the option words SCX_* of
                      x_prep/scorecard.mojo when the method word has SC_MORE added), special (f32 s; 0 when s = 0),
                      outi (i32 d x sc_oi_stride), outf (f32 d x sc_of_stride), cv (f32 d x n, or 1), cb (i32 d x n,
                      or 1)]
                   p [the 19 plan words SCQ_*]  f [the 4 plan floats, SCQF_WORDS: min_event_rate_diff, max_pvalue's critical
                      z squared or 0, 1 for max_pvalue_policy 'all', gamma]
  SC_OP_BIN_APPLY  a [x (f32 rows x d), kinds, special, bi (the fit's outi), bf (outf), cv, cb, points (f32 d x rows of
                      the table; 0 unless the score), out_f (f32 rows x d, or rows for the score; 0 for indices),
                      out_i (i32 rows x d for indices, else 0)]
                   p [rows, d, s, max_n_bins, cstride (cv words per feature), metric, special const, missing const]
                   f [special value, missing value, intercept points]
  SC_OP_POINTS     a [kinds, bi, bf, coef (f32 d), points (f32 d x table rows, out), scale (f32 5, out)]
                   p [d, max_n_bins, method (0 pdo_odds, 1 min_max, 2 none), intercept_based, reverse, rounding]
                   f [intercept, pdo, odds, scorecard_points, min, max]
  SC_OP_PSI        a [expected (f32 ne x d), actual (f32 na x d), edges (f32 k, or 0), outi, outf]
                   p [ne, na, d, n_bins, method, k]   f [eps]
  SC_OP_KS         a [s1 (f32 n1 x d; d x n1 for `lines`), s2 (f32 n2 x d; d x n2) or the codes (i32 n1, labelled),
                      outi (i32 d x SC_KS_OI), outf (f32 d x SC_KS_OF)]
                   p [n1, n2, d, alternative, method, labelled, omit (NaNs left out), lines] (two samples of any
                      rank: `ks_two_sample_plan` and `ks_sample` below)
  SC_OP_KS_LENT    a [s1, s2 (hand-off words of samples on the device, core/fold_x_word.mojo, or host words), then the device
                      addresses of the answers: statistic, p-value, place, sign (d elements each)]
                   p [SC_OP_KS's 8, the answers' size (1 float32 / int32, 2 binary64 / int64), 1 where a NaN is refused, then
                      SC_KS_SAMPLE_WORDS a sample]. A GPU column's alone; answers 1 where a NaN refuses the call
                      (`ks_there` below)
  SC_OP_LABELS_LENT a [labels on the device (float32 or int32, n), the device address of their int32 class codes (n, out), the
                      first two classes' words (u64 2, host, out: int64 values or float64 bits), the function's name (UTF-8)]
                   p [n, the labels' dtype word, the name's bytes]. A GPU column's alone; answers the number of classes
                      (`labels_there` below)
  SC_OP_LOGIT      a [x (f32 n x p), y (i32 n), beta (f32 k: the intercept first), out_vec (f32 6k), out_cov (f32 k^2),
                      out_sc (f32 10), status (i32 1)]
                   p [n, p, fit_intercept, cov_type]   f [l2 strength 1 / C (0 unpenalized), alpha]
  SC_OP_MLOGIT     a [x (f32 n x p), y (i32 n), beta (f32 J x k: a class's contrast with the first a row, the intercept
                      first), weights (f32 J + 1: the classes'), out_vec (f32 6m, m = J k), out_cov (f32 m^2),
                      out_sc (f32 10), status (i32 1)]
                   p [n, p, fit_intercept, cov_type, J]
                   f [l2 on the information's own feature diagonal, l2 between two classes, alpha, llnull, l2 on the
                      intercept's]
                   (x_prep/scorecard_mlogit.mojo)
  SC_OP_IV_SELECT  a [bf (the fit's outf), order (i32 d, out: the kept features' indices at their places), count
                      (i32 1, out)]
                   p [d, max_n_bins, has max_iv, min_iv's float64 bits, max_iv's float64 bits (0 without)]
  SC_OP_PADJUST    a [src (f64, d sets of m), dst (f64, the same layout, out)]
                   p [m, d, set stride si, set offset sc, method, cm's float64 bits]   (x_prep/host/padjust_host.mojo)
  SC_OP_MULTITEST  a [src (f64 m), corrected (f64 m, out), reject (u8 m, out), status (i64 1, out)]
                   p [m, method, maxiter, flags (1 is_sorted, 2 returnsorted), alpha, cm, sidak level, bonferroni
                      level (float64 bits)]
Every call is synchronous; the caller keeps every addressed buffer alive until it returns and calls with the GIL
released. A leaf of the prep family (the floor and axis_plan alone, no launch), so both columns and their callers read the one layout.
"""
from core.device_lent import LentAnswers, is_lent_word
from core.fn_entry_kit import FnArray, FnF32, FnResult, fn_as_f32, fn_strided_f32
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_prep.axis_plan import _Plan, _aligned, _axes_reduced, _broadcast, _count, _desc, _plan_of

comptime SC_OP_BIN_FIT = 0
comptime SC_OP_BIN_APPLY = 1
comptime SC_OP_POINTS = 2
comptime SC_OP_PSI = 3
comptime SC_OP_KS = 4
comptime SC_OP_LOGIT = 5
#: lane gpu-owed (2026-12-02): select_features_by_iv on every image (it was a host step in the door)
comptime SC_OP_IV_SELECT = 6
#: lane gpu-owed (2026-12-02): the multiple-testing corrections on every image (they were host steps in the stats door)
comptime SC_OP_PADJUST = 7
comptime SC_OP_MULTITEST = 8
#: lane w1047 (2026-12-28): the inference of a class-weighted or multinomial logistic fit
comptime SC_OP_MLOGIT = 9
#: lane w1280 (2026-12-31): SC_OP_KS of a call that was lent a sample on the device, whose answers stay there
comptime SC_OP_KS_LENT = 10
#: a target lent on the device: its class codes, made and left there
comptime SC_OP_LABELS_LENT = 11
comptime SC_OPERATION_COUNT = 12
#: a sample's words in SC_OP_KS_LENT's integers: its values, then `_desc`'s rank, extents and steps (rank 0: it stands as it is read)
comptime SC_KS_SAMPLE_WORDS = 18


def sc_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the layout before any word is read."""
    if not result:
        raise Error("scorecard ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("scorecard ops: null or invalid request span")
    var want_a = 0
    var want_p = 0
    var want_f = 0
    if operation == SC_OP_BIN_FIT:
        want_a = 8
        want_p = 19
        want_f = 4
    elif operation == SC_OP_BIN_APPLY:
        want_a = 10
        want_p = 8
        want_f = 3
    elif operation == SC_OP_POINTS:
        want_a = 6
        want_p = 6
        want_f = 6
    elif operation == SC_OP_PSI:
        want_a = 5
        want_p = 6
        want_f = 1
    elif operation == SC_OP_KS:
        want_a = 4
        want_p = 8
        want_f = 0
    elif operation == SC_OP_KS_LENT:
        want_a = 6
        want_p = 10 + 2 * SC_KS_SAMPLE_WORDS
        want_f = 0
    elif operation == SC_OP_LABELS_LENT:
        want_a = 4
        want_p = 3
        want_f = 0
    elif operation == SC_OP_LOGIT:
        want_a = 7
        want_p = 4
        want_f = 2
    elif operation == SC_OP_MLOGIT:
        want_a = 8
        want_p = 5
        want_f = 5
    elif operation == SC_OP_IV_SELECT:
        want_a = 3
        want_p = 5
        want_f = 0
    elif operation == SC_OP_PADJUST:
        want_a = 2
        want_p = 6
        want_f = 0
    elif operation == SC_OP_MULTITEST:
        want_a = 4
        want_p = 8
        want_f = 0
    else:
        raise Error("scorecard ops: unknown operation " + String(operation))
    if na != want_a or np != want_p or nf != want_f:
        raise Error("scorecard ops: operation " + String(operation) + " takes " + String(want_a) + " addresses, "
                    + String(want_p) + " integers and " + String(want_f) + " floats")


struct KsTwoSample(Copyable, Movable):
    """The two-sample Kolmogorov-Smirnov request (lane w731a; any rank: audit w742a). `words`: SC_OP_KS's integers;
    `shape`: the answer's extents (none: a number); `d`: its elements, one a test; `first` / `second`: each sample's
    target, which `ks_sample` lays it out by."""
    var words: List[Int]
    var shape: List[Int]
    var d: Int
    var first: _Plan
    var second: _Plan

    def __init__(out self, var words: List[Int], var shape: List[Int], var first: _Plan, var second: _Plan):
        self.d = words[2]
        self.words = words^
        self.shape = shape^
        self.first = first^
        self.second = second^


def ks_two_sample_plan(dims1: List[Int], dims2: List[Int], axis_none: Bool, axes: List[Int], alternative: Int,
                       method: Int, omit: Bool, keepdims: Bool, who: String) raises -> KsTwoSample:
    """The request of two C-order samples of any rank tested along `axes` as scipy.stats.ks_2samp's decorator does
    (`_axis_nan_policy`): one plan for ks_2samp (survival/scorecard_fn_entry.mojo) and kstest with a second sample
    (x_prep/stats_ktests_entry.mojo). `axis_none` tests all the values of each sample. Else the shapes are aligned at
    their last axis, the samples run along `axes` (each its own lengths there) and broadcast in the others, one test a
    remaining element. Samples whose tested axes come first are read as columns, others as lines (SC_OP_KS's `lines`),
    where they are when they are laid out so. Once per call, over the axes."""
    var rank = max(max(len(dims1), len(dims2)), 1)
    var one: _Plan
    var two: _Plan
    if axis_none:
        var every: List[Bool] = [True]
        var flat1: List[Int] = [_count(dims1)]
        var flat2: List[Int] = [_count(dims2)]
        one = _plan_of(flat1, every, rank)
        two = _plan_of(flat2, every, rank)
    else:
        if len(axes) == 0:
            raise Error("ValueError: " + who + ": axis names no axis")
        var red = _axes_reduced(axes, rank)
        var both: List[List[Int]] = [_aligned(dims1, rank), _aligned(dims2, rank)]
        var tgt1 = _broadcast(both, red, "Array shapes are incompatible for broadcasting.")
        var tgt2 = tgt1.copy()
        for k in range(rank):  # small-loop(the axes)
            if red[k]:
                tgt1[k] = both[0][k]
                tgt2[k] = both[1][k]
        one = _plan_of(tgt1, red, -1)
        two = _plan_of(tgt2, red, -1)
    var columns1 = False
    var columns2 = False
    _ = _desc(dims1, one, False, columns1)
    _ = _desc(dims2, two, False, columns2)
    var words: List[Int] = [one.n, two.n, one.d, alternative, method, 0, 1 if omit else 0,
                            0 if columns1 and columns2 else 1]
    var shape = one.keep_shape.copy() if keepdims else one.shape.copy()
    return KsTwoSample(words^, shape^, one^, two^)


def ks_sample(x: FnArray, target: _Plan, lines: Bool) raises -> FnF32:
    """Sample `x` as SC_OP_KS reads it (n x d, or d x n for `lines`): its own float32 words when they are laid out so,
    else one pass over the host's cores that casts and lays them out (`fn_strided_f32`, a broadcast axis read with step
    0). Once per sample per call."""
    var laid = False
    var desc = _desc(x.dims, target, lines, laid)
    if laid:
        return fn_as_f32(x)
    var dims = List[Int]()
    var steps = List[Int]()
    for k in range(desc[0]):  # small-loop(the axes)
        dims.append(desc[1 + k])
        steps.append(desc[1 + desc[0] + k])
    return fn_strided_f32(x, dims, steps)


struct KsLentSamples(Movable):
    """The two samples of a call of SC_OP_KS_LENT: their address words, their SC_KS_SAMPLE_WORDS integers, the host ones' words."""
    var addresses: List[Int]
    var ints: List[Int]
    var held: List[FnF32]

    def __init__(out self):
        self.addresses = List[Int]()
        self.ints = List[Int]()
        self.held = List[FnF32]()

    def stands(mut self, address: Int, count: Int):
        """A sample of `count` values that lie as SC_OP_KS reads them."""
        self.addresses.append(address)
        self.ints.append(count)
        for _ in range(SC_KS_SAMPLE_WORDS - 1):  # small-loop(no descriptor)
            self.ints.append(0)

    def sample(mut self, x: FnArray, target: _Plan, lines: Bool) raises:
        """Sample `x`: laid out on the device by the operation where it lies there, else on the host, as `ks_sample` always does."""
        if not is_lent_word(x.address):
            self.held.append(ks_sample(x, target, lines))
            self.stands(self.held[len(self.held) - 1].address, target.d * target.n)
            return
        var laid = False
        var desc = _desc(x.dims, target, lines, laid)
        self.stands(x.address, x.count())
        if not laid:
            for k in range(len(desc)):  # small-loop(the descriptor)
                self.ints[len(self.ints) - SC_KS_SAMPLE_WORDS + 1 + k] = desc[k]


def ks_there(table: NativeDescriptorCall, samples: KsLentSamples, plan: KsTwoSample, mut answers: LentAnswers, mut fields: FnResult,
             narrow: Bool, refusal: String) raises:
    """The two-sample test of a call that was lent a sample on the device, in one call of the column's table: `fields` 0 to 3 (the
    statistic, its p-value, where it is attained, its sign) are `answers`' device words, float32 and int32 (`narrow`) or float64 and
    int64. `refusal`: the words that refuse a NaN in a sample (none: it is answered). For stats.ks_2samp (survival/
    scorecard_fn_entry.mojo), stats.kstest and stats.mstats' tests (x_prep/stats_ktests_entry.mojo, stats_masked_entry.mojo)."""
    var addresses = samples.addresses.copy()
    for k in range(4):  # small-loop(the four answers)
        addresses.append(answers.alloc(fields, k, plan.shape))
    if plan.d == 0:
        return
    var ints = plan.words.copy()
    ints.append(1 if narrow else 2)
    ints.append(1 if refusal.byte_length() > 0 else 0)
    ints.extend(samples.ints.copy())
    if native_descriptor_call(table, SC_OP_KS_LENT, addresses, ints, List[Float64]()) != 0:
        raise Error(refusal)
    _ = len(samples.held)  # the host samples, alive past the call


def labels_there(table: NativeDescriptorCall, address: Int, dtype_word: Int, n: Int, name: String, codes_at: Int) raises -> List[UInt64]:
    """The class codes of the n labels at device `address` (`dtype_word`: float32 or int32, its device bit set) into the n int32 at
    device `codes_at`, in one call of the column's table; answers the words of the first two classes, sorted, and a third, 0, where there
    are more than two (which a caller of two classes refuses). For survival/scorecard_fn_entry.mojo's binary targets."""
    var words = List[UInt64](length=2, fill=UInt64(0))
    var said = name.copy()
    var bytes = said.as_bytes()
    var addresses: List[Int] = [address, codes_at, Int(words.unsafe_ptr()), Int(bytes.unsafe_ptr())]
    var ints: List[Int] = [n, dtype_word, len(bytes)]
    var count = native_descriptor_call(table, SC_OP_LABELS_LENT, addresses, ints, List[Float64]())
    _ = said.byte_length()  # the name's bytes, read by the call
    words.resize(min(count, 3), UInt64(0))
    return words^


def sc_call(entry:NativeDescriptorCall, operation: Int, addresses: List[Int], ints: List[Int],
            floats: List[Float64]) raises -> Int:
    """One synchronous call of the entry (the caller holds the GIL released and every buffer alive)."""
    return native_descriptor_call(entry, operation, addresses, ints, floats)
