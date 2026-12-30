# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATES OF A MIXED MODEL THROUGH THE FIT THAT MADE THEM (lane w1120b, 2026-12-30; docs/plans/
SCIENTIFIC_COMPOSITION.md part (f.c); beside the models, answered by covariance/rule_rows_estimators.mojo): the gradient
of GEE's, MixedLM's and MixedGLM's fitted numbers, and of the answers made of them, in the responses the model was
made with (endog, a tensor that requires a gradient, then fit()). By the implicit function theorem at the fit's answer,
never by the fit's iterations.

THE RULE. With y the responses, z the K numbers the fit solved for, F(z, y) = 0 the K equations its answer satisfies
(each class STATES its own, as session operations: rules_fit_gee.mojo, rules_fit_lmm.mojo, rules_fit_glmm.mojo), J = dF /
dz at the answer, A(z, y) the method's or attribute's answer and G its gradient:

    dz / dy = -J^-1 dF / dy
    to y:   (dA / dy)' G  -  (dF / dy)' lambda,      J' lambda = (dA / dz)' G

  J            THE ENGINE'S OWN, a number no gradient passes: GEE's score_jacobian, MixedGLM's objective_hessian,
               minus the inverse of MixedLM's cov_params_default (lane w1116 wrote them for this). The rule takes no
               second derivative in the parameters.
  (dF/dy)' lambda   the deriver's (`rule_pull`) gradient in y of lambda . F, lambda held: one pass over the stated
               equations for GEE; for MixedLM and MixedGLM, whose equations are themselves the deriver's gradient of
               the stated likelihood, the deriver applied to what it wrote (every step of those statements is a form
               it can differentiate again: sums, products, quotients, roots, logarithms, exponentials).
The solve is of J by its own scale (the kit's `series_scaled`), so parameters of different units (a coefficient, a
ratio of variances) do not decide whether float32 can solve it.

THE GUARD refuses in words, before a backward writes a gradient, from the statement itself and the engine's own
numbers, so that a statement that is not what the fit solved refuses and never gives a wrong gradient:
  - THE FIT DID NOT END AT A SOLUTION: the Newton decrement F' J^-1 F of the stated equations at the fitted numbers is
    above a thousandth of the class's unit (GEE: one, its estimating function being stated over the scale, so that
    neither the coefficients' equations nor dep_params' depend on the units of the responses: rules_fit_gee.mojo;
    MixedLM: one unit of log-likelihood; MixedGLM: two, its objective being minus twice one). A fit stopped by its
    iteration cap fails here.
  - THE STATED EQUATIONS ARE NOT THE FIT'S: their values differ from the engine's own (GEE's score_residual, MixedGLM's
    objective_gradient) by more than the same measure; MixedLM's objective_gradient is in other coordinates and is
    judged by its own size (rules_fit_lmm.mojo).
  - J IS SINGULAR to float32, each parameter by its own scale, or holds a value that is not finite.
  - THE STATED ANSWER IS NOT THE ANSWER (apart by more than _LOOSE of its size), or a gradient is not finite.
The guard's own solves are given the identity where J cannot be solved, so its refusal is these words and never a
factorization's error.

REFUSED BY NAME, from the fit's own exact record of which equations it solved (the attribute spec_codes_, a rule
parameter: mixedmodels/mixedmodels_member.mojo `_fit_rows`), never from a tolerance: GEE with weights, a constraint,
a Nested correlation, a stated scale, a time, an offset or an exposure; MixedLM with variance components, a held
parameter or a penalty; a model loaded from a file (its fit's settings are not kept). A parameter that does not move
with the data is the engine's record too: GEE's dep_params_held. A fit given any other keyword, or a model whose exog or
groups require a gradient, is no fit of the responses alone (autograd/ops_api.mojo `_member_take`) and is refused in
words of its own. More than _MOST_ROWS rows are refused from the cost alone: a statement holds two (n, n) values.

predict OF A MODEL FITTED ON DETACHED DATA keeps its own formula in exog, offset and exposure (`_detached`: the inverse
link of exog @ params + offset + log(exposure), for the three classes; it was MixedLM's alone, mixedmodels/
rules_mean.mojo, which this replaces).

IDENTITY: session operations and the library's own solve in one order, float32: the same bits on every column.
THE COST: paid by a recorded read through such a fit and by no other: the stated equations once when the node is
recorded (the guard) and once in the backward, each with two products by an (n, n) matrix a group sum, and reads of
the model's rows (made once per state by the engine). Everything here runs when the rule is bound, once per node and
set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark, RULE_EQ, RULE_GT
from autograd.function_rule_state import RuleStatement, STATED_NO_RULE, rule_pull, stated_close
from autograd.function_rules_build import rule_prune
from autograd.member_rule_kit import member_kept, member_read, member_refuse
from autograd.member_rules_series_kit import SeriesMade, series_clean, series_scaled, series_settled
from autograd.rule_door import RULE_FIT_Y  # (the model was made with its responses alone as a tensor: the node's last input)
from mixedmodels.rules_fit_gee import gee_free, gee_reads, gee_stated
from mixedmodels.rules_fit_glmm import glmm_free, glmm_reads, glmm_stated
from mixedmodels.rules_fit_kit import (
    MixedMade, MixedRows, MIXED_CODES, MIXED_CODES_MARK, MIXED_CODE_COV, MIXED_CODE_DDOF, MIXED_CODE_FAMILY,
    MIXED_CODE_OTHER, MIXED_CODE_REML, MIXED_AR1, MIXED_GAUSSIAN, MIXED_POISSON, mixed_effects, mixed_predicted, mixed_sum,
)
from mixedmodels.rules_fit_lmm import lmm_free, lmm_reads, lmm_stated

#: a Newton step of the stated equations may still be worth this part of the class's unit (module note THE GUARD)
comptime _SHORT = Float32(1.0e-3)
#: the stated answer and the answer may differ by this part of the answer's size
comptime _LOOSE = Float32(0.01)
comptime _FLOOR = Float32(1.0e-6)
#: the most rows of one fit: a statement holds two (n, n) float32 values (which rows are of one group; for AR(1), which
#: row follows which), 128 MiB at this many. From the cost alone
comptime _MOST_ROWS = 4096
#: the most random effects a group and fixed effects: the statements write q^3 and (REML) p^3 small operations
comptime _MOST_EFFECTS = 6
comptime _MOST_COLUMNS = 32

comptime MIXED_FIT_WORDS = "the fit did not end at a solution of its estimating equations to a thousandth of their own unit (it met its iteration cap, or a parameter lies on the edge of its domain), or the Jacobian of those equations is singular there, or the equations the rule states are not the ones this fit solved, or the stated answer is not the one the model gives, or a value left float32's range: the implicit function theorem gives the fitted parameters no derivative"


def mixed_fit_serves(word: String) -> Bool:
    """Whether statement `word` of covariance/rule_rows_estimators.mojo's table is this module's."""
    return word == "gee" or word == "lmm" or word == "glmm"


def mixed_fit_words(name: String) -> String:
    """What the refusal of a backward through a method or attribute of the three classes adds ("" for another class).
    Error path only."""
    var dot = name.find(".")
    var owner = String(name[byte=:dot]) if dot > 0 else name.copy()
    if owner == "GEE":
        return String(". The rule of params, dep_params, scale, fittedvalues, resid and predict gives the gradient in "
                      + "the responses the model was made with (endog a tensor, then fit() without keywords), by the "
                      + "implicit function theorem at the solution of the estimating equations, for the Gaussian, "
                      + "binomial and Poisson families and an Independence, Exchangeable or Autoregressive working "
                      + "correlation. Weights, a constraint, a Nested correlation, a stated scale, a time, an offset "
                      + "and an exposure are refused in words; the standard errors and the covariances have no rule "
                      + "(they are second derivatives of the fit), and exog and groups take no gradient")
    if owner == "MixedLM":
        return String(". The rule of fe_params, params, cov_re, scale, fittedvalues, resid, random_effects and predict "
                      + "gives the gradient in the responses the model was made with (endog a tensor, then fit() "
                      + "without keywords), by the implicit function theorem at the maximum of the profiled "
                      + "likelihood. Variance components (exog_vc), a parameter that free held and a penalty are "
                      + "refused in words; the standard errors and the criteria have no rule, and exog, exog_re and "
                      + "groups take no gradient")
    if owner == "MixedGLM":
        return String(". The rule of fe_params, params, theta_, cov_re, fittedvalues, resid, random_effects and "
                      + "predict gives the gradient in the responses the model was made with (endog a tensor, then "
                      + "fit() without keywords), by the implicit function theorem at the minimum of the Laplace "
                      + "objective; the standard errors and the criteria have no rule, and exog, exog_re and groups "
                      + "take no gradient")
    return String("")


def _plain_words(word: String, other: Int) -> String:
    """Why a fit whose record (spec_codes_) names more than the plain equations is refused: `other`, the record's sum of
    bits (mixedmodels/mixedmodels_member.mojo MM_SPEC_*: 1, 2, 4 .. in the order of the names here), each by its name."""
    var kept = String("settings that are not kept (it was loaded from a file)")
    var names: List[String] = [String("variance components (exog_vc)"), String("a parameter that free held, or a penalty")]
    if word == "gee":
        names = [String("weights"), String("a constraint"), String("a Nested working correlation"),
                 String("a stated scale"), String("a time"), String("an offset"), String("an exposure")]
    var had = String("")
    for k in range(len(names)):  # small-loop(the record's bits)
        if (other >> k) & 1 != 0:
            had += (" and " if had.byte_length() > 0 else "") + names[k]
    if other >= 128:
        had += (" and " if had.byte_length() > 0 else "") + kept
    if word == "gee":
        return "the GEE fit had " + had + ": the rule states the estimating equations of a fit without that"
    return "the MixedLM fit had " + had + ": the rule states the profiled likelihood of a fit without that"


def mixed_fit_rule(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
    """The programs of statement `word` (gee, lmm, glmm) into `r`; False: no rule for this call. `given`: what the state
    was fitted on ("@fit": RULE_FIT_Y for the responses alone); a call that names no "@fit" is of a state that depends
    on no tensor."""
    if state < 0 or call.complex or call.output != 0:
        return False
    var dot = call.name.rfind(".")
    var which = String(call.name[byte=dot + 1:])
    var codes = call.whole_list(String(MIXED_CODES_MARK))
    if len(codes) != MIXED_CODES:
        return False  # (the state told none: no fitted model)
    var gee = word == "gee"
    var p = call.whole("#params", 0) if gee else call.whole("#fe_params", 0)
    var family = codes[MIXED_CODE_FAMILY]
    if p < 1 or family < MIXED_GAUSSIAN or family > MIXED_POISSON:
        return False
    if (word == "lmm") != (family == MIXED_GAUSSIAN) and not gee:
        return False  # (MixedLM is Gaussian; MixedGLM is binomial or Poisson)
    if not call.named("@fit"):
        return _detached(call, r, state, which, String("params") if gee else String("fe_params"), p, family)
    # the fit's own record first: a stated scale, free and a penalty are keywords of fit, so such a fit is no fit() alone
    # (`given`), and theta_ of a model with variance components is no lower triangle (q below)
    if codes[MIXED_CODE_OTHER] != 0:
        member_refuse(r, _plain_words(word, codes[MIXED_CODE_OTHER]))
        return True
    if given != RULE_FIT_Y:
        member_refuse(r, String("the model was fitted with keyword arguments, or made with an array beside endog that "
                                + "requires a gradient: the rule serves a model whose endog alone is a tensor that "
                                + "requires a gradient, fitted by fit() with no argument"))
        return True
    var y_in = len(call.in_shapes) - 1
    var n = call.in_shapes[y_in].count()
    var count = call.out_shape.count()
    if call.in_ids[y_in] or n < 2 or count < 1:
        return False
    var q = 0 if gee else mixed_effects(call.whole("#theta_", 0))
    if q < 0 or (gee and codes[MIXED_CODE_COV] > MIXED_AR1):
        return False
    if n > _MOST_ROWS or q > _MOST_EFFECTS or p > _MOST_COLUMNS:
        member_refuse(r, String("the fit has ") + String(n) + " rows, " + String(p) + " fixed effects and " + String(q)
                      + " random effects a group: the rule's program holds values of rows times rows and writes the "
                      + "small factorizations cell by cell, and serves at most " + String(_MOST_ROWS) + " rows, "
                      + String(_MOST_COLUMNS) + " fixed effects and " + String(_MOST_EFFECTS) + " random effects")
        return True
    var k = p + 1 if gee else p + (q * (q + 1)) // 2
    # the statement's arrays: predict's own, then the responses
    var keys = List[String]()
    var inputs = List[Int]()
    if which == "predict":
        for j in range(len(call.array_keys)):  # small-loop(the call's arrays)
            var i = call.array_inputs[j]
            if i == state or i == y_in:
                continue
            if call.in_ids[i]:
                return False
            keys.append(call.array_keys[j].copy())
            inputs.append(i)
    keys.append(String("@fit_y"))
    inputs.append(y_in)
    var last = len(inputs) - 1
    var names: List[String] = [String("design_"), String("group_codes_")]
    var dims = List[List[Int]]()
    dims.append([n, p])
    dims.append([1, n])
    var base = len(names)
    if gee:
        gee_reads(p, names, dims)
    elif word == "lmm":
        lmm_reads(n, p, q, names, dims)
    else:
        glmm_reads(n, p, q, names, dims)
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, r, side, state, keys, inputs, names, dims)
        var rows = MixedRows()
        rows.n = n
        rows.p = p
        rows.q = q
        rows.family = family
        rows.cov = codes[MIXED_CODE_COV]
        rows.reml = codes[MIXED_CODE_REML] != 0
        rows.ddof = codes[MIXED_CODE_DDOF]
        rows.y = s.p.reshape(s.given[last], [n, 1])
        rows.x = s.others[0]
        rows.codes = s.others[1]
        var down = s.p.transpose(rows.codes)               # (n, 1)
        rows.same = s.p.compare(RULE_EQ, down, rows.codes)  # (n, n): 1.0 where two rows are of one group
        var ones = s.p.full([n, 1], Float32(1))
        rows.sizes = s.p.matmul(rows.same, ones)
        var free = -1
        var made = MixedMade()
        var others = s.others.copy()  # (the statement is handed `s` to write into: its reads as a list of their own)
        if gee:
            free = gee_free(s, others, base)
            made = gee_stated(call, s, rows, free, others, base, which)
        elif word == "lmm":
            rows.z = others[base]
            free = lmm_free(s, others, base)
            made = lmm_stated(call, s, rows, free, others, base, which)
        else:
            rows.z = others[base]
            free = glmm_free(s, others, base)
            made = glmm_stated(call, s, rows, free, others, base, which)
        if made.answer < 0 or made.score < 0 or made.system < 0 or made.unit < 0:
            return False
        if s.p.shapes[made.answer].count() != count:
            return False
        var answer = s.p.reshape(made.answer, [1, count])
        var score = s.p.reshape(made.score, [1, k])
        var flags = List[Int]()
        var root = -1  # the roots of the system's diagonal, (K, 1) (the kit's `series_scaled`)
        var system = made.system
        if side == 1:
            var measure = SeriesMade()
            measure.size = made.unit
            measure.stop = Float32(0)
            system = series_settled(s, system, score, measure, 1, k, k, root, flags)
            if made.told >= 0:
                var differs = _apart(s, system, root, score, made.told, made.unit, k, flags)
                flags.append(differs)
        else:
            system = series_scaled(s, system, k, root)
        var g = s.p.reshape(s.g, [1, count])
        var both = List[Int]()
        for j in range(last):  # small-loop(predict's own arrays)
            both.append(s.given[j])
        both.append(rows.y)
        both.append(free)
        var gave = rule_pull(s, answer, g, both)
        var to_y = gave[last]
        if gave[last + 1] >= 0:
            var column = s.p.reshape(gave[last + 1], [k, 1])
            if side == 1:
                column = series_clean(s, column, flags)
            var measured = s.p.div(column, root)
            var turned = s.p.transpose(system)
            var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
            var solved = s.p.call(String("linalg.solve"), [turned, measured], members, [k, 1])
            var lam = s.p.div(solved, root)
            var still = s.hold(s.p.reshape(lam, [1, k]))
            var weighted = s.p.mul(still, score)
            var along = s.p.sum(weighted, [1])
            var one = s.p.full([1, 1], Float32(1))
            var by_data: List[Int] = [rows.y]
            var mixed = rule_pull(s, along, one, by_data)[0]
            if mixed >= 0:
                var less = s.p.scale(mixed, Float32(-1))
                to_y = less if to_y < 0 else s.p.add(to_y, less)
        if side == 0:
            var back = -1
            if to_y >= 0:
                back = s.p.reshape(to_y, call.in_shapes[y_in].dims())
            swap(s.p, r.backward)
            if back >= 0:
                r.give(y_in, back)
            for j in range(last):  # small-loop(predict's own arrays)
                if gave[j] >= 0:
                    r.give(inputs[j], gave[j])
            r.pruned = True
            r.failed = String("the solve with the Jacobian of the fit's estimating equations failed")
            continue
        if to_y >= 0:
            _ = series_clean(s, to_y, flags)
        for j in range(last):  # small-loop(as above)
            if gave[j] >= 0:
                _ = series_clean(s, gave[j], flags)
        # the stated answer is the answer
        var told = s.p.reshape(s.answer, [1, count])
        var gap = s.p.abs(s.p.sub(answer, told))
        var sizes = s.p.abs(told)
        var wide = s.p.reshape(s.p.worst(sizes), [1, 1])
        var allowed = s.p.scale(s.p.add(sizes, wide), _LOOSE)
        var bound = s.p.add(allowed, s.p.number(allowed, _FLOOR))
        flags.append(s.p.worst(s.p.compare(RULE_GT, gap, bound)))
        for j in range(len(s.flags)):  # small-loop(the statement's own conditions)
            flags.append(s.flags[j])
        swap(s.p, r.guard)
        var bad_answers = r.bad_answer(False)
        flags.append(r.guard.worst(bad_answers))
        var all = r.guard.join(flags, 0)
        var words = String(MIXED_FIT_WORDS)
        if s.words.byte_length() > 0:
            words += String(", or ") + s.words
        r.refuse_if(all, words)
        rule_prune(r.guard.p)
    return True


def _apart(mut s: RuleStatement, system: Int, root: Int, score: Int, told: Int, unit: Int, k: Int,
           mut flags: List[Int]) raises -> Int:
    """One value, 1.0 where the stated equations' values `score` (1, K) are not the engine's own `told`: their
    difference d measured as a Newton decrement is, d' J^-1 d against _SHORT of the class's unit (module note THE
    GUARD). `system`: J by its own scale, or the identity where it cannot be solved (the kit's `series_settled`)."""
    var theirs = s.p.reshape(told, [1, k])
    var gap = s.p.sub(score, theirs)
    var column = s.p.reshape(gap, [k, 1])
    var finite = series_clean(s, column, flags)
    var right = s.p.div(finite, root)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var step = s.p.call(String("linalg.solve"), [system, right], members, [k, 1])
    var drop = s.p.abs(mixed_sum(s, s.p.mul(right, step)))
    var allowed = s.p.scale(s.p.abs(unit), _SHORT)
    return s.p.worst(s.p.compare(RULE_GT, drop, allowed))


def _detached(call: RuleCall, mut r: RuleBuild, state: Int, which: String, slopes: String, p: Int,
              family: Int) raises -> Bool:
    """predict of a model fitted on detached data, in its own arrays (module note): the statement of the method's
    formula with the fitted coefficients (attribute `slopes`) read from the state; without an exog the model's own rows
    (design_), which are constant. False: no rule for this call."""
    if which != "predict":
        return False
    var keys = List[String]()
    var inputs = List[Int]()
    for j in range(len(call.array_keys)):  # small-loop(the call's arrays)
        var i = call.array_inputs[j]
        if i == state:
            continue
        if call.in_ids[i]:
            return False
        keys.append(call.array_keys[j].copy())
        inputs.append(i)
    if len(inputs) == 0:
        return False
    var own = RuleCall(call.name, call.keys, call.values, keys, inputs, call.in_shapes, call.in_ids, call.out_shape, 0,
                       False)
    own.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    var names: List[String] = [slopes.copy()]
    var dims = List[List[Int]]()
    dims.append([1, p])
    var own_rows = call.array("exog") < 0
    if own_rows:
        names.append(String("design_"))
        dims.append([call.out_shape.count(), p])
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, r, side, state, keys, inputs, names, dims)
        var rows = MixedRows()
        rows.p = p
        rows.family = family
        var slopes_value = s.others[0]
        var rows_value = s.others[1] if own_rows else -1
        var y = mixed_predicted(own, s, rows, slopes_value, rows_value)
        if y < 0:
            return False
        try:
            stated_close(own, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    return True


def _opened(call: RuleCall, mut r: RuleBuild, side: Int, state: Int, keys: List[String], inputs: List[Int],
            names: List[String], dims: List[List[Int]]) raises -> RuleStatement:
    """The statement of the backward (`side` 0: its arrays, the answer and the state's attributes are kept, the incoming
    gradient follows) or of the guard (1), whose program it takes from `r` until the frame gives it back. Its arrays are
    `inputs` under the names `keys`; `others` are the state's attributes `names`, each laid out as `dims`."""
    var own = RuleCall(call.name, call.keys, call.values, keys, inputs, call.in_shapes, call.in_ids, call.out_shape, 0,
                       False)
    own.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    var s = RuleStatement(own, side)
    for j in range(len(inputs)):  # small-loop(the statement's arrays)
        s.needs.append(r.wants(inputs[j]))
    if side == 0:
        for j in range(len(inputs)):  # small-loop(as above)
            s.given.append(r.keep_input(inputs[j]))
        s.answer = r.keep_answer()
        for j in range(len(names)):  # small-loop(the attributes: a few)
            var held = member_read(r.forward, call, state, names[j], dims[j])
            s.others.append(member_kept(r, held))
        s.g = r.gradient()
        swap(s.p, r.backward)
        return s^
    for j in range(len(inputs)):  # small-loop(as above)
        s.given.append(inputs[j])
    s.answer = r.n
    for j in range(len(names)):  # small-loop(as above)
        s.others.append(member_read(r.guard, call, state, names[j], dims[j]))
    swap(s.p, r.guard)
    s.g = s.p.full(call.out_shape.dims(), Float32(1))
    return s^
