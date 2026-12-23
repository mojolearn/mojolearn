# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE QuantileRegressor `solver_options` HOOK (lane w706b; spec C16), called by core/member_schema_hooks.mojo
`schema_hooks_dispatch` at the parameter's value stage with the hook signature `(e, at, finals, mut words, validate)`
(`validate` False: pack only, never raise).

scikit-learn 1.9.1 (sklearn/linear_model/_quantile.py:266) hands the dict to scipy.optimize.linprog as its `options`,
whose HiGHS form (scipy/optimize/_linprog_highs.py `_linprog_highs`) names them.

LANE w747a (2026-12-23): the solver words that name methods of scipy's linprog ('highs', 'highs-ds', 'highs-ipm',
'interior-point', 'revised simplex') run the linear program by that method (x_linear/quantile_lp.mojo), and with
them each name is that method's own option (`_lp_options`): maxiter its pivot or iteration limit, the two
feasibility tolerances its own, ipm_optimality_tolerance the interior-point method's (refused by a simplex method,
which has no such test); they go into four words of their own after the solver's code, and `max_iter` / `tol`,
ADMM's parameters, are refused with such a solver when they are not their defaults.

With solver='admm' (x_linear/quantile.mojo, the solver every word ran before lane w747a) each name sets what it
means for ADMM, or is refused:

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
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_TEXT
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse, schema_repr_text

#: QuantileRegressor's pack words (core/schema/xlinear.json): max_iter, tol
comptime _QR_MAX_ITER_WORD = 2
comptime _QR_TOL_WORD = 5
#: lane w747a: the linear program's words, after the solver's code (word 6): maxiter + 1 (0: not given), then the
#: three tolerances (0: the method's default). Written by this hook for every solver; read by the fit of a solver
#: that runs the linear program (x_linear/xlinear_member.mojo `_plain_fit`)
comptime _QR_LP_MAXITER_WORD = 7
comptime _QR_LP_PRIMAL_WORD = 8
comptime _QR_LP_DUAL_WORD = 9
comptime _QR_LP_GAP_WORD = 10
comptime _QR_WHERE: StaticString = "mojolearn QuantileRegressor: solver_options"


def _own_given(e: SchemaEstimator, finals: List[SchemaValue], name: String) -> Bool:
    """Whether the estimator's own number `name` is not its default."""
    var at = schema_param_index(e, name)
    if at < 0 or at >= len(finals):
        return False
    return finals[at].number != e.params[at].default_value.number


def _lp_words_clear(mut words: List[Float64]):
    """The linear program's four words (maxiter + 1, the three tolerances) at 0: not given, the method's default."""
    schema_word_put(words, _QR_LP_MAXITER_WORD, 0.0)
    schema_word_put(words, _QR_LP_PRIMAL_WORD, 0.0)
    schema_word_put(words, _QR_LP_DUAL_WORD, 0.0)
    schema_word_put(words, _QR_LP_GAP_WORD, 0.0)


def _lp_solver(e: SchemaEstimator, finals: List[SchemaValue]) -> String:
    """The solver word when it names a method of scipy's linprog (lane w747a: every word but 'admm'), else ""."""
    var at = schema_param_index(e, String("solver"))
    if at < 0 or at >= len(finals) or finals[at].kind != SCHEMA_VALUE_TEXT or finals[at].text == "admm":
        return String("")
    return finals[at].text.copy()


def _lp_options(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64], validate: Bool,
                solver: String) raises:
    """solver_options for a solver word that runs the linear program (lane w747a; x_linear/quantile_lp.mojo): the
    names scikit-learn hands to scipy's linprog, each read by the method or refused in words. `max_iter` and `tol`
    are the ADMM solver's own parameters: other than their defaults with this solver, they are refused (never taken
    and left unread). The four words the fit reads (module note of the words) are always written."""
    _lp_words_clear(words)
    if _own_given(e, finals, String("max_iter")) or _own_given(e, finals, String("tol")):
        _ = schema_hook_refuse(validate, "ValueError: mojolearn QuantileRegressor: max_iter and tol are parameters "
                               + "of solver='admm'; solver='" + solver + "' solves a linear program: give "
                               + "solver_options={'maxiter': ...} and its tolerances, or solver='admm'")
        return
    ref given = finals[at]  # read in place
    if given.kind != SCHEMA_VALUE_DICT:
        return
    var count = len(given.keys)
    if count != len(given.numbers):
        _ = schema_hook_refuse(validate, "TypeError: " + String(_QR_WHERE) + " keywords must be strings")
        return
    var interior = solver == "highs-ipm" or solver == "interior-point"
    for k in range(count):  # small-loop(the keys of one solver_options dict)
        ref key = given.keys[k]
        var x = given.numbers[k]
        if key == "maxiter":
            if x != x:
                continue
            if not (x >= 0.0 and x <= 16777216.0) or Float64(Int(x)) != x:
                _ = schema_hook_refuse(validate, "ValueError: " + String(_QR_WHERE)
                                       + "['maxiter'] must be an int in [0, 16777216] or None")
                return
            schema_word_put(words, _QR_LP_MAXITER_WORD, x + 1.0)
        elif (key == "primal_feasibility_tolerance" or key == "dual_feasibility_tolerance"
                or key == "ipm_optimality_tolerance"):
            if x != x:
                continue
            if not (x > 0.0 and x - x == 0.0):
                _ = schema_hook_refuse(validate, "ValueError: " + String(_QR_WHERE) + "[" + schema_repr_text(key)
                                       + "] must be a finite float > 0 or None")
                return
            if key == "primal_feasibility_tolerance":
                schema_word_put(words, _QR_LP_PRIMAL_WORD, x)
            elif key == "dual_feasibility_tolerance":
                schema_word_put(words, _QR_LP_DUAL_WORD, x)
            elif interior:
                schema_word_put(words, _QR_LP_GAP_WORD, x)
            else:
                _ = schema_hook_refuse(validate, "NotImplementedError: " + String(_QR_WHERE)
                                       + "['ipm_optimality_tolerance'] is read by the interior-point method only: "
                                       + "use solver='highs-ipm' (solver='" + solver + "' runs a simplex method)")
                return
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


def quantile_solver_options_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                 validate: Bool) raises:
    """QuantileRegressor solver_options (module note)."""
    var lp = _lp_solver(e, finals)
    if lp.byte_length() > 0:
        _lp_options(e, at, finals, words, validate, lp)
        return
    _lp_words_clear(words)  # the linear program's four words exist for every solver (unread by ADMM)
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
