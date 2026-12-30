# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE NONLINEAR MIXED-EFFECTS FITS (lane w1120b, 2026-12-30: the home; lane w1120c: the rule; AGENTS.md
"Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_nlme(operation, ask, made)`, as autograd/
member_family.mojo asks a family of classes (A LINE: the methods | the form | the fitted attribute | the parameters | the
statement). The family's own range of rule numbers is MEMBER_FIRST + 18 * MEMBER_WIDTH; the door routes
NonlinearMixedEffects here (its member family's unit, `pharma`, beside the drug studies' functions: pharmadev/
rule_rows_pharma.mojo).

THE ESTIMATES THROUGH THE FIT THAT MADE THEM: the gradient of theta_, covariate_theta_, omega_ and sigma_ in the
observations y (DV) the model was fitted on, a tensor that requires a gradient, by the implicit function theorem at the
fit's answer, never by the fit's iterations. With rho the reported estimates (covariance_'s order: THETA, covariate
THETAs, OMEGA's parameters, SIGMA's variances), which solve d OFV / d rho = 0 for the method's own objective (FO, FOCE,
FOCEI or Laplace), A the attribute (a part of rho laid out) and G its gradient:

    d rho / d y = -H^-1 M,       H = d2 OFV / d rho2,       M = d2 OFV / d rho d y
    to y:   -M' H^-1 b,          b = (d A / d rho)' G

  H^-1   THE ENGINE'S OWN: ofv_hessian_inverse_ (lane w1116c), a fixed estimate's row and column NaN: read as 0, held.
  M      THE ENGINE'S OWN: ofv_mixed_derivative_ (lane w1120c; nlme/driver.mojo `nlme_data_derivative`): the gradient
         of the OFV in the observations at given parameters, exact through each method's approximation (FO by the
         envelope of its inner minimum; FOCE and FOCEI by the implicit function theorem on each subject's fitted random
         effects, with the exact Hessian in them the gradient's final stage already solves with; Laplace with its
         determinant's own term: nlme/passes.mojo `pas_stage_data`, nlme/laplace_hd.mojo `lap_stage_data`), then its
         central difference along each free estimate by the covariance step's own step, as that step makes H from the
         exact gradient in the parameters. A fixed estimate's row is NaN: read as 0.
  b      rows of an identity: theta_, covariate_theta_ and sigma_ are their slices of rho; omega_ (q, q) holds rho's
         OMEGA entries, each off-diagonal one at its two places.
No derivative of the structural model is written here, and the rule takes none: both matrices are numbers of the fitted
state that no gradient passes, made at their first read (the data run: 1 + 2 (free estimates) evaluations of the
objective with its gradient over the records the fit kept, on the state's own column).

WHICH TENSOR. fit(X, y, AMT=.., EVID=.., ..) has its dosing columns as keyword arrays, so the session records the fit as
one of "anything else" (autograd/ops_api.mojo `_member_take`: RULE_FIT_OTHER) and hands a rule the tensors that require
a gradient without their names. The rule serves the fit that has exactly ONE such tensor, of one value a record, whose
values ARE the observations the fit read: the guard compares it with the DV row of the fitted state's own record of
its columns (fit_records_, lane w1120c), bit for bit (a NaN on a record that is no observation equals a NaN), and
refuses where another column of that record holds the same values, since the tensor could then have been given as
either. ID, TIME and the dosing columns are records and take no gradient.

THE GUARD refuses in words, before a backward writes a gradient:
  - the tensor is not the fit's observations (above);
  - THE FIT DID NOT END AT A STATIONARY POINT: ofv_newton_decrement_ (the gradient at the estimates measured by H^-1 in
    the fit's own coordinates: twice the objective a Newton step would still gain) is above a hundredth of the OFV's
    unit, or is not a number;
  - a subject's objective was not defined at an estimate the difference moved: a NaN in a free estimate's row of M;
  - a value left float32's range.
REFUSED BY NAME, from the fit's own exact record (the attribute spec_codes_, a rule parameter: nlme/nlme_member.mojo
`_data_codes`), never from a tolerance: a SAEM fit (it minimises no objective of its own), a fit whose covariance step
computed no R matrix (covariance=False, covariance_matrix='S', a failed step), a model loaded from its file (it holds
no records). predict, simulate, pred_ and ipred_ have no line: they depend on the estimates through the dosing engine's
sensitivities per record, which this estimator does not answer (pharmacometrics.simulate has them in the model's
parameters, so a prediction stated with it from theta_ is differentiable to the observations through this rule), and
ipred_ also through each subject's random effects. The standard errors and the covariances are second derivatives of
the fit and have none.

WHICH UNIT COMPILES IT: `pharma`, which holds the member family of the class; the single library calls it from
autograd/rule_rows.mojo.

IDENTITY: session operations in one order, float32: the same bits on every column.
THE COST: paid by a recorded read of one of the four attributes of a state whose fit was given a tensor that requires a
gradient, and by no other: the data run once per fitted state (the engine keeps what it made), two matrix products in
the backward, and the guard's compares over the records. Everything here runs when the rule is bound, once per node and
set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_GT, RULE_NE
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.member_rule_kit import member_kept, member_read, member_refuse, member_setting_refuse
from autograd.rule_door import RuleAsk, RuleMade, RULE_FIT_XY

comptime NLME_LINES: StaticString = """
NonlinearMixedEffects.theta_,NonlinearMixedEffects.covariate_theta_,NonlinearMixedEffects.omega_,NonlinearMixedEffects.sigma_|stated||#whole spec_codes_|nlme
"""

#: the rule parameter that holds the fit's own record, and its nine numbers (nlme/nlme_member.mojo NLME_SPEC_CODES)
comptime NLME_CODES_MARK = "#whole spec_codes_"
comptime NLME_CODES = 9
comptime _CODE_WHY = 0
comptime _CODE_RECORDS = 1
comptime _CODE_P = 2
comptime _CODE_K = 3
comptime _CODE_C = 4
comptime _CODE_Q = 5
comptime _CODE_NOM = 6
comptime _CODE_NSIG = 7
#: `spec_codes_` word 0 (nlme/nlme_member.mojo NLME_DATA_*)
comptime _WHY_SAEM = 1
comptime _WHY_NO_R = 2
comptime _WHY_NO_RECORDS = 4
#: fit_records_' rows (nlme/fit_entry.mojo NLME_KEPT_SHOWN, NLME_KEPT_DV): the columns, and which one is DV
comptime _RECORD_ROWS = 11
comptime _RECORD_DV = 2
#: the Newton decrement a fit may still hold, in the OFV's unit (minus twice a log-likelihood): a Newton step would then
#: lower it by less than half of this
comptime _SHORT = Float32(1.0e-2)

comptime NLME_FIT_WORDS = "the tensor the fit depends on is not the observations y the fit read (or another record column holds the same values, so the rule cannot tell which of them the tensor was given as), or the fit did not end at a stationary point of its objective function value (ofv_newton_decrement_ is above a hundredth: tighten tol or raise max_iter), or a subject's objective was not defined at an estimate the covariance step's difference moved, or a value left float32's range: the implicit function theorem gives the estimates no derivative"


def _clean(mut p: RuleProgram, v: Int) raises -> Int:
    """`v` with 0 where it holds a NaN (a held estimate's row or column)."""
    var same = p.compare(RULE_EQ, v, v)
    var none = p.number(v, Float32(0))
    return p.pick(same, v, none)


def _missing(mut p: RuleProgram, v: Int) raises -> Int:
    """1.0 where `v` holds a NaN, else 0.0."""
    var same = p.compare(RULE_EQ, v, v)
    var one = p.number(v, Float32(1))
    return p.sub(one, same)


def _lost(mut p: RuleProgram, v: Int) raises -> Int:
    """One value: 1.0 where a value of `v` is an infinity or a NaN (x - x is 0 for every finite x)."""
    var none = p.number(v, Float32(0))
    var itself = p.sub(v, v)
    var flag = p.compare(RULE_NE, itself, none)
    return p.worst(flag)


def _estimates_pull(mut p: RuleProgram, g: Int, which: String, codes: List[Int]) raises -> Int:
    """b = (d A / d rho)' G as (P, 1): the gradient `g` of attribute `which` laid out over the reported estimates rho
    (module note); -1 for an attribute the rule does not serve. OMEGA's entries stand in rho as the driver reports them
    (nlme/driver.mojo `_omega_index`): the diagonal, then the strict lower triangle row by row of a full block."""
    var total = codes[_CODE_P]
    var k = codes[_CODE_K]
    var c = codes[_CODE_C]
    var q = codes[_CODE_Q]
    var nom = codes[_CODE_NOM]
    var nsig = codes[_CODE_NSIG]
    if which == "theta_":
        var column = p.reshape(g, [k, 1])
        return p.pad(column, 0, 0, total - k)
    if which == "covariate_theta_":
        var column = p.reshape(g, [c, 1])
        return p.pad(column, 0, k, total - k - c)
    if which == "sigma_":
        var column = p.reshape(g, [nsig, 1])
        return p.pad(column, 0, total - nsig, 0)
    if which != "omega_":
        return -1
    var square = p.reshape(g, [q, q])
    var parts = List[Int]()
    for a in range(q):  # small-loop(the random effects: at most five)
        var row = p.narrow(square, 0, a, 1)
        parts.append(p.narrow(row, 1, a, 1))
    if nom > q:
        for a in range(1, q):  # small-loop(a full block's strict lower triangle: at most ten entries)
            for b in range(a):  # small-loop(as above)
                var row = p.narrow(square, 0, a, 1)
                var low = p.narrow(row, 1, b, 1)
                var other = p.narrow(square, 0, b, 1)
                var high = p.narrow(other, 1, a, 1)
                parts.append(p.add(low, high))
    if len(parts) != nom:
        return -1
    var line = p.join(parts, 0)
    return p.pad(line, 0, k + c, nsig)


def _why_words(why: Int) -> String:
    """Why the fit's own record says the engine answers no mixed derivative."""
    if (why & _WHY_NO_RECORDS) != 0:
        return String("the model was loaded from a file, which holds no records of the fit that made it: the rule reads "
                      + "the fit's records, so fit it again in this session")
    if (why & _WHY_SAEM) != 0:
        return String("a SAEM fit minimises no objective function value of its own, so its estimates solve no equation "
                      + "the rule can differentiate: fit with method 'fo', 'foce', 'focei' or 'laplace'")
    return String("the fit's covariance step computed no R matrix (covariance=False, covariance_matrix='S', or a step "
                  + "that failed), and the rule solves with the inverse of the objective's Hessian: fit with "
                  + "covariance=True and covariance_matrix 'sandwich' or 'R'")


def nlme_fit_rule(call: RuleCall, mut r: RuleBuild, state: Int, given: Int) raises -> Bool:
    """The programs of statement `nlme` into `r` (module note); False: no rule for this call. `given`: what the state
    was fitted on ("@fit"; a fit with keyword arrays is RULE_FIT_OTHER, whose tensors follow the call's own inputs)."""
    if state < 0 or call.complex or call.output != 0 or not call.named("@fit"):
        return False
    var codes = call.whole_list(String(NLME_CODES_MARK))
    if len(codes) != NLME_CODES:
        return False  # (the state told none: no fitted model)
    if member_setting_refuse(call, r):
        return True  # (a constructor value given as a tensor: named in the refusal)
    var n = codes[_CODE_RECORDS]
    var total = codes[_CODE_P]
    var count = call.out_shape.count()
    if total < 1 or count < 1:
        return False
    if codes[_CODE_K] + codes[_CODE_C] + codes[_CODE_NOM] + codes[_CODE_NSIG] != total:
        return False
    if codes[_CODE_WHY] != 0:
        member_refuse(r, _why_words(codes[_CODE_WHY]))
        return True
    # the tensors the fit was given that require a gradient: the node's inputs that are no array of the call's own
    var y_in = -1
    var others = 0
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs: the state and the fit's tensors)
        var own = False
        for j in range(len(call.array_inputs)):  # small-loop(the call's arrays: the state)
            if call.array_inputs[j] == i:
                own = True
        if own:
            continue
        # (a fit the session recorded as rows and a target, RULE_FIT_XY, hands X before y whether or not X requires a
        # gradient: an X that requires none is no tensor of this count; one that does is refused below)
        if given == RULE_FIT_XY and others == 0 and not r.wants(i) and i + 1 < len(call.in_shapes):
            continue
        others += 1
        y_in = i
    if others != 1 or call.in_ids[y_in] or call.in_shapes[y_in].count() != n or n < 1:
        member_refuse(r, String("the fit was given ") + String(others) + " tensor(s) that require a gradient, and the "
                      + "rule serves one alone, the observations y of " + String(n) + " records: ID, TIME and the "
                      + "dosing columns are records and take no gradient, so give them detached")
        return True
    var dot = call.name.rfind(".")
    var which = String(call.name[byte=dot + 1:])
    var sizes: List[Int] = [codes[_CODE_K], codes[_CODE_C], codes[_CODE_Q] * codes[_CODE_Q], codes[_CODE_NSIG]]
    var names: List[String] = [String("theta_"), String("covariate_theta_"), String("omega_"), String("sigma_")]
    var served = False
    for j in range(len(names)):  # small-loop(the four attributes)
        if which == names[j] and count == sizes[j]:
            served = True
    if not served:
        return False
    # ---- the backward: -M' H^-1 b
    var solved_read = member_read(r.forward, call, state, String("ofv_hessian_inverse_"), [total, total])
    var solved_kept = member_kept(r, solved_read)
    var mixed_read = member_read(r.forward, call, state, String("ofv_mixed_derivative_"), [total, n])
    var mixed_kept = member_kept(r, mixed_read)
    var g = r.gradient()
    var b = _estimates_pull(r.backward, g, which, codes)
    if b < 0:
        return False
    var solved = _clean(r.backward, solved_kept)
    var mixed = _clean(r.backward, mixed_kept)
    var lam = r.backward.matmul(solved, b)                 # (P, 1): H^-1 b (H^-1 is symmetric)
    var turned = r.backward.transpose(mixed)               # (n, P)
    var along = r.backward.matmul(turned, lam)             # (n, 1): M' H^-1 b
    var less = r.backward.scale(along, Float32(-1))
    var back = r.backward.reshape(less, call.in_shapes[y_in].dims())
    r.give(y_in, back)
    # ---- the guard
    var flags = List[Int]()
    var records = member_read(r.guard, call, state, String("fit_records_"), [_RECORD_ROWS, n])
    var read_y = r.guard.narrow(records, 0, _RECORD_DV, 1)               # (1, n): the DV the fit read
    var given_y = r.guard.reshape(y_in, [1, n])
    # the tensor IS that DV: equal bit for bit, a NaN equal to a NaN
    var same = r.guard.compare(RULE_EQ, given_y, read_y)
    var gone_given = _missing(r.guard, given_y)
    var gone_read = _missing(r.guard, read_y)
    var both_gone = r.guard.mul(gone_given, gone_read)
    var agree = r.guard.add(same, both_gone)
    var one = r.guard.number(agree, Float32(1))
    var apart = r.guard.sub(one, agree)
    flags.append(r.guard.worst(apart))
    # no other column holds the DV's values (it would then be unknown which of the two the tensor was given as)
    var differ = r.guard.compare(RULE_NE, records, read_y)               # (11, n)
    var somewhere = r.guard.largest(differ, [1])                         # (11, 1): 1.0 where the row differs from DV
    var before = r.guard.narrow(somewhere, 0, 0, _RECORD_DV)
    var after = r.guard.narrow(somewhere, 0, _RECORD_DV + 1, _RECORD_ROWS - _RECORD_DV - 1)
    var rest = r.guard.join([before, after], 0)                          # (10, 1): every column but DV
    var whole = r.guard.number(rest, Float32(1))
    var alike = r.guard.sub(whole, rest)
    flags.append(r.guard.worst(alike))
    # the fit ended at a stationary point of its objective
    var decrement = member_read(r.guard, call, state, String("ofv_newton_decrement_"), [1, 1])
    var size = r.guard.abs(decrement)
    var allowed = r.guard.number(size, _SHORT)
    var above = r.guard.compare(RULE_GT, size, allowed)
    flags.append(r.guard.worst(above))
    flags.append(_lost(r.guard, decrement))
    # a NaN of M in the row of an estimate the fit moved (a held estimate's row is NaN by its record: the diagonal of
    # H^-1 is NaN there), and values that left float32's range
    var guard_solved = member_read(r.guard, call, state, String("ofv_hessian_inverse_"), [total, total])
    var guard_mixed = member_read(r.guard, call, state, String("ofv_mixed_derivative_"), [total, n])
    var gone_solved = _missing(r.guard, guard_solved)                    # (P, P)
    var diagonal = r.guard.pattern(total, RULE_EQ)
    var on_diagonal = r.guard.mul(gone_solved, diagonal)
    var held = r.guard.sum(on_diagonal, [1])                             # (P, 1): 1.0 for a held estimate
    var ones = r.guard.number(held, Float32(1))
    var moved = r.guard.sub(ones, held)
    var gone_mixed = _missing(r.guard, guard_mixed)                      # (P, n)
    var undefined = r.guard.mul(gone_mixed, moved)
    flags.append(r.guard.worst(undefined))
    var clean_solved = _clean(r.guard, guard_solved)
    var clean_mixed = _clean(r.guard, guard_mixed)
    flags.append(_lost(r.guard, clean_solved))
    flags.append(_lost(r.guard, clean_mixed))
    var bad_answers = r.bad_answer(False)
    flags.append(r.guard.worst(bad_answers))
    var all = r.guard.join(flags, 0)
    r.refuse_if(all, String(NLME_FIT_WORDS))
    return True


struct NlmeRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 18 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return NLME_LINES

    @staticmethod
    def through() -> String:
        return String("theta_, covariate_theta_, omega_ and sigma_ of NonlinearMixedEffects in the observations y its "
                      + "fit read (the one tensor that requires a gradient): give ID, TIME and the dosing columns "
                      + "detached")

    @staticmethod
    def states_whole(word: String) -> Bool:
        return word == "nlme"

    @staticmethod
    def stated_whole(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
        return nlme_fit_rule(call, r, state, given)

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("NonlinearMixedEffects."):
            return String("")
        return String(". The rule of theta_, covariate_theta_, omega_ and sigma_ gives the gradient in the "
                      + "observations y the model was fitted on (the one tensor of fit that requires a gradient; ID, "
                      + "TIME and the dosing columns detached), by the implicit function theorem at the minimum of the "
                      + "method's objective function value, for method 'fo', 'foce', 'focei' and 'laplace' fitted "
                      + "with covariance=True and covariance_matrix 'sandwich' or 'R'. predict, simulate, pred_ and "
                      + "ipred_ have no rule: they depend on the estimates through the dosing engine's sensitivities, "
                      + "which pharmacometrics.simulate answers in the model's parameters (state the prediction with "
                      + "it from theta_), and ipred_ also through each subject's random effects; the standard errors "
                      + "and the covariances are second derivatives of the fit and have none")


def rule_rows_nlme(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the nonlinear mixed-effects fits' rows to one question of the rule door (module note)."""
    return member_rows_of[NlmeRules](operation, ask, made)
