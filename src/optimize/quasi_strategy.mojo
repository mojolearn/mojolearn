# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What a BFGS or an SR1 object says of itself to a function that takes one (lane w813, 2026-12-24; scipy.optimize's
minimize(hess=BFGS(...))): its settings as one array of numbers, `strategy`, which every language's object holds and
minimize's hess_strategy reads. Operations 50 bfgs_new and 51 sr1_new of the table "mojolearn.optimize.search.v1", the
objects' constructors: their fields are quasi_newton_start's (nothing begun) and it.

STRATEGY (float64): QY_KIND 1 BFGS, 2 SR1; QY_DAMP 1 for 'damp_update'; QY_CURVED whether min_curvature is given, QY_LEAST it;
QY_DENOMINATOR min_denominator; QY_FORM init_scale's form (0 'auto', 1 a number, QY_SCALE, 2 a matrix); QY_ORDER the matrix's
order m, then its m^2 numbers. Refused here as SciPy's constructors refuse; what needs the variables' number, by minimize.

REQUEST: address 3 init_scale's array (count int 86, columns int 87); ints 84 its form, 88 exception_strategy, 89
min_curvature given; floats 0 the scale, 1 min_curvature, 2 min_denominator. CARE: once per call. No state."""
from core.fn_entry_kit import field_i64
from core.fn_f5_shared import f5_field, f5_fill, f5_lent, f5_mint
from core.fn_words import fn_given
from core.member_dtypes import MEMBER_F64
from core.result_array import ResultArray
from optimize.fn_shared import opt_ran_on_cpu
from optimize.search_request import SearchCall
from optimize.words import KF_DAMP, KF_FORM, KF_LEAST, KF_LEN, KF_SCALE, KF_SR1

comptime QY_KIND = 0
comptime QY_DAMP = 1
comptime QY_CURVED = 2
comptime QY_LEAST = 3
comptime QY_DENOMINATOR = 4
comptime QY_FORM = 5
comptime QY_SCALE = 6
comptime QY_ORDER = 7
comptime QY_HEAD = 8

comptime QUASI_NEW_FIRST = 50
comptime QUASI_NEW_LAST = 51


def strategy_whole(s: List[Float64]) -> Bool:
    """Whether these numbers are a strategy: its head and its matrix, BFGS's or SR1's."""
    if len(s) < QY_HEAD or (s[QY_KIND] != 1.0 and s[QY_KIND] != 2.0):
        return False
    var order = s[QY_ORDER]
    return order >= 0.0 and order < 65536.0 and len(s) == QY_HEAD + Int(order) * Int(order)


def kept_words(s: List[Float64], n: Int, where: String, prefix: String) raises -> List[Float32]:
    """The settings (words.mojo KF_*, then init_scale's matrix) of the matrix over n variables that the strategy `s` keeps.
    `prefix`: what stands before a setting's name in the caller's arguments."""
    var bfgs = s[QY_KIND] == 1.0
    var damp = s[QY_DAMP] != 0.0
    var least = s[QY_DENOMINATOR]
    if bfgs:
        least = s[QY_LEAST] if s[QY_CURVED] != 0.0 else (0.2 if damp else 1e-8)
    if not (least == least) or least < 0.0:
        raise Error("ValueError: " + where + ": " + prefix + "min_curvature and " + prefix
                    + "min_denominator must be nonnegative")
    var form = Int(s[QY_FORM])
    var words = List[Float32](length=KF_LEN, fill=Float32(0))
    words[KF_SR1] = Float32(0 if bfgs else 1)
    words[KF_FORM] = Float32(form)
    words[KF_SCALE] = Float32(s[QY_SCALE])
    words[KF_DAMP] = Float32(1 if damp else 0)
    words[KF_LEAST] = Float32(least)
    if form == 2:
        if Int(s[QY_ORDER]) != n:
            raise Error("ValueError: If init_scale is an array, it must have the dimensions of the hess/inv_hess: ("
                        + String(n) + ", " + String(n) + ").")
        for k in range(n * n):  # admission: the matrix
            words.append(Float32(s[QY_HEAD + k]))
        for i in range(n):  # admission: the matrix's rows
            for j in range(i):  # admission: one row
                if words[KF_LEN + i * n + j] != words[KF_LEN + j * n + i]:
                    raise Error("ValueError: If init_scale is an array, it must be symmetric (passing "
                                + "scipy.linalg.issymmetric) to be an approximation of a hess/inv_hess.")
    return words^


def quasi_strategy_run(operation: Int, call: SearchCall) raises:
    """bfgs_new and sr1_new."""
    var form = call.q[unsafe_offset=84]
    var matrix = List[Float64]()
    var order = 0
    if form == 2:
        order = call.q[unsafe_offset=87]
        matrix = f5_lent[DType.float64](call.a[unsafe_offset=3], call.q[unsafe_offset=86])
        if order < 1 or order * order != len(matrix):
            raise Error("ValueError: If init_scale is an array, it must have the dimensions of the hess/inv_hess: it must be "
                        + "square, got " + String(len(matrix)) + " numbers in rows of " + String(order))
    var s = List[Float64](length=QY_HEAD, fill=0.0)
    s[QY_KIND] = 1.0 if operation == QUASI_NEW_FIRST else 2.0
    s[QY_DAMP] = Float64(call.q[unsafe_offset=88]) if operation == QUASI_NEW_FIRST else 0.0
    # (the flag is written as the float 1.0's bits: a test against 0, never a number read)
    s[QY_CURVED] = 1.0 if operation == QUASI_NEW_FIRST and fn_given(call.q, 89) else 0.0
    s[QY_LEAST] = call.f[unsafe_offset=1]
    s[QY_DENOMINATOR] = call.f[unsafe_offset=2]
    s[QY_FORM] = Float64(form)
    s[QY_SCALE] = call.f[unsafe_offset=0]
    s[QY_ORDER] = Float64(order)
    s.extend(matrix^)
    var fields = List[ResultArray]()
    var none: List[Int] = [0, 0]
    fields.append(f5_field("matrix", MEMBER_F64, none, True))
    # (int64, as quasi_newton_start's: a language holds either as the integer a later call takes; lane w809's rule, here
    # since the merge of lane w813, lane w823)
    fields.append(field_i64("first", 1))
    fields.append(field_i64("approx", 0))
    var strategy = f5_field("strategy", MEMBER_F64, List[Int](length=1, fill=len(s)), False)
    f5_fill(strategy, s)
    fields.append(strategy^)
    opt_ran_on_cpu(fields, "the object's settings are written out, nothing is computed")
    f5_mint(fields^, call.result)
