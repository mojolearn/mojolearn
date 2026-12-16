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
  SC_OP_BIN_FIT    a [x (f32 n x d, NaN = missing), y (i32 n, 0 / 1), kinds (i32 d), special (f32 s; 0 when s = 0),
                      outi (i32 d x sc_oi_stride), outf (f32 d x sc_of_stride), cv (f32 d x n, or 1), cb (i32 d x n,
                      or 1)]
                   p [the 17 plan words SCQ_*]   f [min_event_rate_diff]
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
  SC_OP_KS         a [s1 (f32 n1 x d), s2 (f32 n2 x d) or the codes (i32 n1, labelled), outi (i32 d x 4),
                      outf (f32 d x 4)]
                   p [n1, n2, d, alternative, method, labelled]
  SC_OP_LOGIT      a [x (f32 n x p), y (i32 n), beta (f32 k: the intercept first), out_vec (f32 6k), out_cov (f32 k^2),
                      out_sc (f32 10), status (i32 1)]
                   p [n, p, fit_intercept, cov_type]   f [l2 strength 1 / C (0 unpenalized), alpha]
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
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from neighbors.neighbors_entry_table import NeighborsEntryKey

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
comptime SC_OPERATION_COUNT = 9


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
        want_p = 17
        want_f = 1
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
        want_p = 6
        want_f = 0
    elif operation == SC_OP_LOGIT:
        want_a = 7
        want_p = 4
        want_f = 2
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
