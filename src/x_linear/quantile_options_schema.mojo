# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE QuantileRegressor `solver_options` HOOK (lane w706b; spec C16), called by core/member_schema_hooks.mojo
`schema_hooks_dispatch` at the parameter's value stage with the hook signature `(e, at, finals, mut words, validate)`
(`validate` False: pack only, never raise).

scikit-learn 1.9.1 (sklearn/linear_model/_quantile.py:266) hands the dict to scipy.optimize.linprog as its `options`,
whose HiGHS form (scipy/optimize/_linprog_highs.py `_linprog_highs`) names them. The solver here is ADMM
(x_linear/quantile.mojo), so each name sets what it means for it, or is refused:

  maxiter                                                     the most solver iterations: the word of `max_iter`
  primal_feasibility_tolerance, dual_feasibility_tolerance,   ADMM stops on its primal and dual residuals under one
  ipm_optimality_tolerance                                    tolerance: the smallest given, the word of `tol`
  presolve                                                    accepted: it chooses how HiGHS reaches the optimum, not
                                                              which one, and ADMM reduces no program
  disp                                                        False; True is refused (nothing is printed)
  time_limit                                                  refused: an answer that depends on a clock differs from
                                                              device to device; maxiter bounds the work
  any other name                                              refused by name (scipy warns and drops it)

None for a value is that option's default, as in scipy (a DICT value carries it as NaN). Giving `maxiter` beside a
`max_iter` other than its default, or a tolerance beside such a `tol`, is two spellings of one thing: refused. The
values go into the very words `max_iter` and `tol` pack (core/schema/xlinear.json: 2 and 5; `solver_options` is packed
after both), so the fit reads what it always read. Python-free; once per construction and once at the fit's admission,
over a handful of keys (serial by nature); a caller without the dict pays one kind test.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse, schema_repr_text

#: QuantileRegressor's pack words (core/schema/xlinear.json): max_iter, tol
comptime _QR_MAX_ITER_WORD = 2
comptime _QR_TOL_WORD = 5
comptime _QR_WHERE: StaticString = "mojolearn QuantileRegressor: solver_options"


def _own_given(e: SchemaEstimator, finals: List[SchemaValue], name: String) -> Bool:
    """Whether the estimator's own number `name` is not its default."""
    var at = schema_param_index(e, name)
    if at < 0 or at >= len(finals):
        return False
    return finals[at].number != e.params[at].default_value.number


def quantile_solver_options_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                 validate: Bool) raises:
    """QuantileRegressor solver_options (module note)."""
    ref given = finals[at]  # read in place
    if given.kind != SCHEMA_VALUE_DICT:
        return  # None: max_iter's and tol's own words stand
    var count = len(given.keys)
    if count != len(given.numbers):
        _ = schema_hook_refuse(validate, "TypeError: " + String(_QR_WHERE) + " keywords must be strings")
        return
    var max_iter = -1.0  # not given
    var tol = 0.0  # not given
    for k in range(count):  # small-loop(the keys of one solver_options dict)
        ref key = given.keys[k]
        var x = given.numbers[k]
        if key == "maxiter":
            if x != x:
                continue
            if not (x >= 0.0 and x <= 2147483647.0) or Float64(Int(x)) != x:
                _ = schema_hook_refuse(validate, "ValueError: " + String(_QR_WHERE)
                                       + "['maxiter'] must be an int in [0, 2**31 - 1] or None")
                return
            max_iter = x
        elif (key == "primal_feasibility_tolerance" or key == "dual_feasibility_tolerance"
                or key == "ipm_optimality_tolerance"):
            if x != x:
                continue
            if not (x > 0.0 and x - x == 0.0):
                _ = schema_hook_refuse(validate, "ValueError: " + String(_QR_WHERE) + "[" + schema_repr_text(key)
                                       + "] must be a finite float > 0 or None")
                return
            if tol == 0.0 or x < tol:
                tol = x
        elif key == "presolve":
            continue
        elif key == "disp":
            if x == x and x != 0.0:
                _ = schema_hook_refuse(validate, "NotImplementedError: " + String(_QR_WHERE)
                                       + "['disp']=True is refused: the solver prints nothing; read n_iter_ after fit")
                return
        elif key == "time_limit":
            if x == x:
                _ = schema_hook_refuse(validate, "NotImplementedError: " + String(_QR_WHERE)
                                       + "['time_limit'] is refused: an answer that depends on a clock differs from "
                                       + "device to device; bound the work with 'maxiter'")
                return
        else:
            _ = schema_hook_refuse(validate, "NotImplementedError: " + String(_QR_WHERE) + "[" + schema_repr_text(key)
                                   + "] is not an option of this solver: it takes 'maxiter', "
                                   + "'primal_feasibility_tolerance', 'dual_feasibility_tolerance', "
                                   + "'ipm_optimality_tolerance', 'presolve' and 'disp'")
            return
    if max_iter >= 0.0:
        if _own_given(e, finals, String("max_iter")):
            _ = schema_hook_refuse(validate, "ValueError: " + String(_QR_WHERE)
                                   + "['maxiter'] and max_iter set one thing: give one of them")
            return
        schema_word_put(words, _QR_MAX_ITER_WORD, max_iter)
    if tol > 0.0:
        if _own_given(e, finals, String("tol")):
            _ = schema_hook_refuse(validate, "ValueError: " + String(_QR_WHERE)
                                   + "'s tolerances and tol set one thing: give one of them")
            return
        schema_word_put(words, _QR_TOL_WORD, tol)
