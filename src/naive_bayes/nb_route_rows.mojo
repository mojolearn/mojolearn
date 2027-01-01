# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NAIVE BAYES ROUTE WORDS AND ROW PLUMBING (lane untangle3, 2026-12-09: SPLIT out of
naive_bayes/naive_bayes_member.mojo with their statements unchanged; that module imports them back;
untangle2-meta-RESULT OWED O7, stats -> kernel). The route flags of an x_prep image (`naive_bayes_route_image_flags`, a
compile-time word), the typed run plan of a call's route, and the per-call reads of a member call's X and row index
(`_rows`, `_x_source`, `nb_wide_index`, `_copy_out`): the covariance family's x_prep members (covariance/) and the
Discriminant member run the same plumbing, so they name this leaf, not the NaiveBayes member.

A leaf of the kernel family: words and per-call helpers (once per fit / predict; their only loop is the index widening,
in chunks across the host cores, unchanged); imports only the floor, checks/ and x_prep leaves. No state.
"""
from std.memory import unsafe_memcpy
from x_prep.prep_classify_prog_run import ClsRunPlan, ClsBorrowed
from x_prep.fastnb_csr import NB_TEXT_CSR, IDN_NB_CSR
from x_prep.blocked import IDN_NB_ONEPASS, IDN_CLASS_ONEPASS, IDN_NB_CSR_DENSE
from x_prep.proba64 import PROBA64
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64
from core.host_parallel import host_widen_index_i64

comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

comptime NB_ROUTE_OUT = 1
comptime NB_ROUTE_SCRATCH = 2
comptime NB_ROUTE_RANGES = 4
comptime NB_ROUTE_DEV_STORE = 8
comptime NB_ROUTE_TAKE_ROWS = 16
comptime NB_ROUTE_PROBA64 = 32
comptime NB_ROUTE_CLASS_ONEPASS = 64
comptime NB_ROUTE_NB_ONEPASS = 128
# THE CSR ROUTE of MultinomialNB / ComplementNB (lane typed-core-L2, wave 4i;
# the door's `_fit_counts_csr` and `_scores`, moved in, default off: only the
# public door sets NB_X_CSR). NB_ROUTE_CSR: the mode's image exports
# x_prep_nb_csr_fit / x_prep_nb_csr_jll (the door's `_csr_route_ready`);
# NB_ROUTE_CSR_DENSE: its idn_int has IDN_NB_CSR_DENSE (op NB_OP_CSR_DENSE
# builds the dense block from the CSR arrays on the device).
# NB_ROUTE_CSR (256), NB_X_CSR and NB_CSR_DENSIFY (below): core/sparse_member_words.mojo (lane split-seams-b, moved
# unchanged: the shared sparse door reads them), imported back
from core.sparse_member_words import NB_ROUTE_CSR, NB_X_CSR, NB_CSR_DENSIFY
comptime NB_ROUTE_CSR_DENSE = 512


def naive_bayes_route_image_flags[device_column: Bool]() -> Int:
    """THE ROUTE FLAGS OF AN x_prep IMAGE, from the compile-time switches of the binary this member is compiled
    into (lane fam2-b, 2026-12-06; afam1-b need N30): the words the Python door's `_route`
    (bindings/member_naive_bayes_boundary_door.mojo:67-113) reads from the loaded x_prep image's exports, given
    here by the switches that decide those exports (bindings/_mojolearn_x_prep.mojo and _mojolearn_x_prep_host.mojo
    `build__*`), so the C library's NaiveBayes / Discriminant route carries exactly what the Python door's does
    on the same column and mode (BITS: the one-pass and CSR choices change the fold order):

      flag                    the door's source                         device image               host image
      OUT, SCRATCH, RANGES,   x_prep_run_out / _scratch / _ranges,      always exported            never
      DEV_STORE, TAKE_ROWS    x_prep_dev_put + _free, _dev_take_rows
      PROBA64                 x_prep_proba64                            PROBA64                    PROBA64
      CLASS_ONEPASS           x_prep_idn_fam & 2, identical mode only   IDN_CLASS_ONEPASS          IDN_CLASS_ONEPASS
      NB_ONEPASS              x_prep_idn_int & 2, identical mode only   IDN_NB_ONEPASS             IDN_NB_ONEPASS
      CSR (identical)         x_prep_idn_int & 4                        IDN_NB_CSR                 never (no bit 4)
      CSR (fast)              x_prep_nb_csr_fit exported                NB_TEXT_CSR or IDN_NB_CSR  never
      CSR_DENSE               x_prep_idn_int & 8, identical mode only   IDN_NB_CSR_DENSE           never

    (The door's `_bits` answers 0 for the idn words unless the mode is identical, so a fast binary carries
    neither one-pass flag even where CF_IDN_NB_ONEPASS compiles the stage in: the same answer here.)
    `device_column`: the binary is a GPU column (core/member_route_rule.mojo MEMBER_ROUTE_COLUMN_HOST is
    False). A compile-time constant: nothing is read at run time."""
    comptime identical = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    var flags = 0
    comptime if device_column:
        flags |= NB_ROUTE_OUT | NB_ROUTE_SCRATCH | NB_ROUTE_RANGES | NB_ROUTE_DEV_STORE | NB_ROUTE_TAKE_ROWS
    comptime if PROBA64:
        flags |= NB_ROUTE_PROBA64
    comptime if identical and IDN_CLASS_ONEPASS:
        flags |= NB_ROUTE_CLASS_ONEPASS
    comptime if identical and IDN_NB_ONEPASS:
        flags |= NB_ROUTE_NB_ONEPASS
    comptime if device_column and identical and IDN_NB_CSR:
        flags |= NB_ROUTE_CSR
    comptime if device_column and (not identical) and (NB_TEXT_CSR or IDN_NB_CSR):
        flags |= NB_ROUTE_CSR
    comptime if device_column and identical and IDN_NB_CSR_DENSE:
        flags |= NB_ROUTE_CSR_DENSE
    return flags


def _run_plan(call: _Call) -> ClsRunPlan:
    # The image as the typed run reads it, from the route's words.
    var flags = call[].route.flags
    var dev_store = (flags & NB_ROUTE_DEV_STORE) != 0
    return ClsRunPlan(call[].route.entry, (flags & NB_ROUTE_OUT) != 0, (flags & NB_ROUTE_SCRATCH) != 0,
                      (flags & NB_ROUTE_RANGES) != 0, dev_store, dev_store and (flags & NB_ROUTE_TAKE_ROWS) != 0)


def _route_gathers(flags: Int) -> Bool:
    # Every program of this family gathers on such a route: device scratch
    # makes the range runner the route of a program with scratch words too.
    return ((flags & NB_ROUTE_RANGES) != 0 and (flags & NB_ROUTE_DEV_STORE) != 0
            and (flags & NB_ROUTE_TAKE_ROWS) != 0 and (flags & (NB_ROUTE_OUT | NB_ROUTE_SCRATCH)) != 0)



struct _Rows(ImplicitlyCopyable, Movable):
    """X as one operation reads it: `n` rows of `d` float32 words, the whole
    buffer (`base_rows` rows) and, under a row index, the int64 row numbers."""
    var n: Int
    var d: Int
    var base_rows: Int
    var index: Int

    def __init__(out self, n: Int, d: Int, base_rows: Int, index: Int):
        self.n = n
        self.d = d
        self.base_rows = base_rows
        self.index = index


def nb_wide_index(call: _Call, mut wide: List[Int64]) -> Bool:
    """A dense host int32 row index (a meta-estimator's draws, bagging's)
    widened into `wide` as the int64 row numbers every kind reads, the
    call's view pointed at it: one pass in chunks across the host's cores.
    True when the caller must restore `call.row_index` after the operation;
    any other index is left for `_rows` to read or refuse."""
    var index = call[].row_index
    if index.rows <= 0 or index.cols != 1 or not index.dense_host(MEMBER_I32):
        return False
    wide = List[Int64](unsafe_uninit_length=index.rows)
    host_widen_index_i64(index.data, Int(wide.unsafe_ptr()), index.rows)
    call[].row_index = MemberMatrix(Int(wide.unsafe_ptr()), index.rows, 1, MEMBER_I64)
    return True


def _rows(call: _Call, estimator: String) raises -> _Rows:
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads every column (no column index)")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads X as a dense host float32 view")
    var base_rows = call[].x.rows
    var d = call[].x.cols
    if call[].row_index.rows == 0:
        return _Rows(base_rows, d, base_rows, 0)
    if not call[].row_index.dense_host(MEMBER_I64) or call[].row_index.cols != 1:
        raise Error("TypeError: a " + estimator + " member reads its row index as one host int32 or int64 column")
    if not _route_gathers(call[].route.flags):
        raise Error("TypeError: a " + estimator + " member takes a row index only on a device that gathers rows")
    return _Rows(call[].row_index.rows, d, base_rows, call[].row_index.data)


def _x_source(call: _Call, rows: _Rows) -> ClsBorrowed:
    return ClsBorrowed(call[].x.data, rows.base_rows * rows.d, call[].pin, rows.index,
                       rows.n if rows.index != 0 else 0, rows.d)


def _plain(address: Int, words: Int) -> ClsBorrowed:
    return ClsBorrowed(address, words, 0, 0, 0, 0)


def _copy_out(source: _F32P, count: Int) -> List[Float32]:
    var words = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=source, count=count)
    return words^
