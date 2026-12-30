# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The coordinate-descent entry's operations, request layouts and typed calls:
one `NativeDescriptorCall` per column (solver/ops_entry_device.mojo,
solver/ops_entry_host.mojo), dispatching on its operation id; the linear
family's route rows (glm/member_route_rows_fam2a.mojo) name it.

Request layouts (a: addresses, p: Int words, f: Float64 words):
  SV_OP_CD_FIT      a [x, y, coef, info (2 words: intercept, dual_gap_), sample_weight (0: none),
                       gram (0: none; lane w732: precompute 3, the n_cols x n_cols float32 matrix; info then holds a
                       third word, 1 when the fit put the matrix aside)]
                    p [n_rows, n_cols, fit_intercept, epochs, shuffle, has_sample_weight, row_major,
                       positive (lane w643: scikit-learn's positive=True, 0 or 1),
                       precompute (lane w643b; lane w643a: 0 False, never a Gram route; 1 True, the Gram
                       sweeps; 2 'auto', the work rule; lane w732: 3, the matrix at `gram`:
                       solver/impl/cd_gram_rule.mojo CD_PRECOMPUTE_*),
                       warm (lane w659: scikit-learn's warm_start=True, 0 or 1: `coef` holds the starting
                       coefficients and is read; 0, the default, starts from zero and never reads it),
                       seed (lane w689: the random_state of shuffle = selection='random', its low 32 bits seed
                       the coordinate draws; unread by a cyclic fit)]
                    f [alpha, l1_ratio, tol]                     -> n_iter
  SV_OP_CD_PREDICT  a [x, coef, out]  p [n_rows, n_cols]  f [intercept]  -> 0
The float words are rounded to Float32 by the entry.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from solver.impl.cd_gram_rule import CD_PRECOMPUTE_AUTO  # a file of constants and one rule, no device import

comptime SV_OP_CD_FIT = 0
comptime SV_OP_CD_PREDICT = 1
comptime SV_OPERATION_COUNT = 2


def sv_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                       ff: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if not result:
        raise Error("solver ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("solver ops: null or invalid request span")
    var want_a: Int
    var want_p: Int
    var want_f: Int
    if operation == SV_OP_CD_FIT:
        want_a = 6  # lane w732: the sixth address is a given Gram matrix
        want_p = 11  # lane w643: the eighth word is positive; lane w643b: the ninth precompute; lane w659: the tenth warm; lane w689: the eleventh the seed
        want_f = 3
    elif operation == SV_OP_CD_PREDICT:
        want_a = 3
        want_p = 2
        want_f = 1
    else:
        raise Error("solver ops: unknown operation " + String(operation))
    if na != want_a or np != want_p or nf != want_f:
        raise Error("solver ops: request spans differ from operation " + String(operation))


def solver_cd_fit_call(entry: NativeDescriptorCall, x: Int, y: Int, coef: Int, info: Int, sample_weight: Int,
                       n_rows: Int, n_cols: Int, fit_intercept: Bool, epochs: Int, shuffle: Bool,
                       row_major: Bool, alpha: Float64, l1_ratio: Float64, tol: Float64,
                       positive: Bool = False, precompute: Int = CD_PRECOMPUTE_AUTO,
                       warm: Bool = False, seed: Int = 0, gram: Int = 0) raises -> Int:
    """`cd_fit` through an operations entry: n_iter. The caller keeps every
    addressed buffer alive until the call returns. `positive`: scikit-learn's positive=True (lane w643);
    `precompute`: the route word (lane w643b; lane w643a: CD_PRECOMPUTE_FALSE / _TRUE / _AUTO); `warm` (lane w659:
    scikit-learn's warm_start=True): the fit starts from the `n_cols` words at `coef` instead of zeros; `seed` (lane
    w689): the random_state of `shuffle` (selection='random'); `gram` (lane w732): the n_cols x n_cols float32 words of a
    given Gram matrix, 0 none (then `info` holds three words)."""
    var addresses: List[Int] = [x, y, coef, info, sample_weight, gram]
    var ints: List[Int] = [n_rows, n_cols, Int(fit_intercept), epochs, Int(shuffle),
                           Int(sample_weight != 0), Int(row_major), Int(positive), precompute, Int(warm), seed]
    var floats: List[Float64] = [alpha, l1_ratio, tol]
    return native_descriptor_call(entry, SV_OP_CD_FIT, addresses, ints, floats)


def solver_cd_predict_call(entry: NativeDescriptorCall, x: Int, coef: Int, dst: Int, n_rows: Int, n_cols: Int,
                           intercept: Float64) raises:
    """`cd_predict` through an operations entry into `dst` (n_rows float32)."""
    var addresses: List[Int] = [x, coef, dst]
    var ints: List[Int] = [n_rows, n_cols]
    var floats: List[Float64] = [intercept]
    _ = native_descriptor_call(entry, SV_OP_CD_PREDICT, addresses, ints, floats)
