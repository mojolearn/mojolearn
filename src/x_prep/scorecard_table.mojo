# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The scorecard operations table (lane scorecard-1, 2026-11-29): the x_prep entries of the GPU binding
`_mojolearn_x_prep` (x_prep/scorecard_device.mojo) and of its CPU column `_mojolearn_x_prep_host`
(x_prep/host/scorecard_host.mojo), one `NativeDescriptorCall` per image, as the Scrublet table
(x_prep/scrublet_table.mojo): the same core/entry_table.mojo publication and lookup, its own slot names per tier and
vendor, and the key `(mode, vendor)` an image records as its module attribute `x_prep_scorecard_native_key` when it
publishes (vendor words 0 cpu, 1 metal, 2 cuda, 3 hip). The door (bindings/prep_scorecard_native_door.mojo) calls
these entries with plain values; no existing x_prep entry, program or dispatch is touched.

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
released. Publication and lookup are metadata operations with no independent numerical work to split.
A leaf of the prep family (no device import), so both x_prep bindings and the door read the one layout.
"""
from core.entry_table import entry_table_publish, entry_table_read
from core.fn_entry_kit import FnArray, FnF32, fn_as_f32, fn_strided_f32
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from neighbors.neighbors_entry_table import NeighborsEntryKey
from x_prep.axis_plan import _Plan, _aligned, _axes_reduced, _broadcast, _count, _desc, _plan_of

comptime PREP_SCORECARD_ABI = "mojolearn.preprocessing.scorecard.v1"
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
comptime SC_OPERATION_COUNT = 10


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


def sc_ops_publish(key: NeighborsEntryKey, publisher: Int, entry: NativeDescriptorCall) raises:
    var schemas: List[String] = [String(PREP_SCORECARD_ABI)]
    var operations: List[Int] = [SC_OPERATION_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesPrepScorecardIdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesPrepScorecardFastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesPrepScorecardIdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesPrepScorecardFastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesPrepScorecardIdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesPrepScorecardFastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesPrepScorecardIdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesPrepScorecardFastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("native scorecard ops: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def sc_ops_entry(key: NeighborsEntryKey) raises -> NativeDescriptorCall:
    var schema = String(PREP_SCORECARD_ABI)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesPrepScorecardIdenticalCPUV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesPrepScorecardFastCPUV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesPrepScorecardIdenticalMetalV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesPrepScorecardFastMetalV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesPrepScorecardIdenticalCUDAV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesPrepScorecardFastCUDAV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesPrepScorecardIdenticalHIPV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesPrepScorecardFastHIPV1"](key.mode, key.vendor, 0, schema, SC_OPERATION_COUNT)
    raise Error("native scorecard ops: unsupported execution key")


def sc_call(entry: NativeDescriptorCall, operation: Int, addresses: List[Int], ints: List[Int],
            floats: List[Float64]) raises -> Int:
    """One synchronous call of the table (the caller holds the GIL released and every buffer alive)."""
    return native_descriptor_call(entry, operation, addresses, ints, floats)
