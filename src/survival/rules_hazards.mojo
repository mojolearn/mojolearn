# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HAZARD MODELS' CURVES IN THE COVARIATES (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the fitters
since lane w1110e, answered by survival/rule_rows_hazards.mojo): methods whose slope the answer and the fitted numbers tell, statements
of the form `stated` (autograd/member_family.mojo THE STATEMENTS), each in X for a state fitted on detached tensors.

  proportional  CoxPHFitter's hazard H = H0(t) e^(x b), survival S = e^-H and expectation (the trapezoids of S over timeline_),
                FineGrayFitter's incidence 1 - e^-H. With eta = x b: dH = H, dS = S log S, dF = -(1 - F) log(1 - F)
  accelerated   the four accelerated failure time models. w = r (log t - eta), eta = x b + c the location and r = e^a the published
                shape (rho, beta; the log-normal's is 1 / sigma, sigma = e^a). H = e^w (Weibull; exponential r = 1), log(1 + e^w)
                (log-logistic), -log Q(w) (log-normal). a is one number, or a = z g + c' in the ancillary covariates z (X's own
                where the model was fitted with ancillary=True): both parts are differentiated

THE LAYOUT OF AN ACCELERATED MODEL'S PARAMETERS is read from their COUNT (survx/aft_body.mojo `AftLayout`): the d slopes and the
intercept of the location, then the q ancillary slopes and their intercept. With fit_intercept=False and one covariate two layouts
have one count: no rule there.

SINGULAR POINTS. A survival of exactly 0 or 1 has slope 0 (it has left float32's reach); an expectation that is infinite and an answer
that is no number are refused by the guard.

CARE: once per node, set of shapes and of parameters. A recorded call pays the reads of the attributes `hazards_reads` lists (and,
for an expectation, the survival curve it is made of), nothing when no gradient is asked. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import ANSWERS_OF_X


def hazards_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement `word` reads of the state, and the extents; False: no rule for these arguments."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2:
        return False
    var total = call.whole("#params_", 0)
    if total < call.in_shapes[x].d[1]:
        return False
    names.append(String("params_"))
    dims.append([total])
    if call.name.endswith(".predict_expectation") and word == "proportional":
        var times = call.whole("#timeline_", 0)
        if times < 2 or call.array("strata") >= 0 or call.at("strata") >= 0:
            return False
        names.append(String(ANSWERS_OF_X) + "predict_survival_function")
        dims.append([times, call.in_shapes[x].d[0]])
        names.append(String("timeline_"))
        dims.append([times])
    return True


def hazards_state(call: RuleCall, mut s: RuleStatement, word: String, x: Int) raises -> Int:
    """The method's formula, -1 where these arguments have none here."""
    return _proportional(call, s, x) if word == "proportional" else _accelerated(call, s, x)


def _location(mut s: RuleStatement, x: Int, params: Int, first: Int) raises -> Int:
    """x b, one number a row, (n, 1): b the values of `params` from `first` on."""
    var d = s.p.dim(x, 1)
    return s.p.matmul(x, s.p.reshape(s.p.narrow(params, 0, first, d), [d, 1]))


def _proportional(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var eta = s.p.transpose(_location(s, x, s.others[0], 0))  # (1, n): the curves have a row a time
    if call.name.endswith(".predict_expectation"):
        var curve = s.others[1]
        var times = s.p.reshape(s.others[2], [s.p.dim(s.others[2], 0), 1])
        var last = s.p.dim(times, 0) - 1
        var moved = s.along(curve, eta, _survival_slope(s, curve))
        var steps = s.p.sub(s.p.narrow(times, 0, 1, last), s.p.narrow(times, 0, 0, last))
        var both = s.p.add(s.p.narrow(moved, 0, 1, last), s.p.narrow(moved, 0, 0, last))
        return s.p.scale(s.p.sum(s.p.mul(steps, both), [0]), Float32(0.5))
    if call.out_shape.ndim != 2 or call.out_shape.d[1] != s.p.dim(x, 0):
        return -1
    var slope: Int
    if call.name.endswith(".predict_cumulative_hazard"):
        slope = s.answer
    elif call.name.endswith(".predict_survival_function"):
        slope = _survival_slope(s, s.answer)
    else:
        slope = s.formula(String("Q=1-y; where(gt(Q,0),-Q*log(where(gt(Q,0),Q,1)),0)"), [String("y")], [s.answer])
    return s.along(s.answer, eta, slope)


def _survival_slope(mut s: RuleStatement, curve: Int) raises -> Int:
    """dS / d eta = -H S = S log S, 0 where S is 0."""
    return s.formula(String("where(gt(y,0),y*log(where(gt(y,0),y,1)),0)"), [String("y")], [curve])


def _accelerated(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var params = s.others[0]
    var total = s.p.dim(params, 0)
    var intercept = 1 if call.truth("fit_intercept", True) else 0
    var normal = call.name.startswith("LogNormalAFTFitter.")
    var logistic = call.name.startswith("LogLogisticAFTFitter.")
    var one_shape = call.name.startswith("ExponentialAFTFitter.")
    if call.at("ancillary") >= 0:
        return -1  # (given as a list of numbers: the rule reads it as an array)
    var z = s.arg(String("ancillary"))
    # how many ancillary slopes there are (module note)
    var q = 0
    if not one_shape:
        if z >= 0:
            if s.p.rank(z) != 2:
                return -1
            q = s.p.dim(z, 1)
        elif intercept == 1:
            q = total - d - 2
        elif total != d + 1:
            q = total - d
        elif d == 1:
            return -1
        if z < 0 and q != 0:
            if q != d:
                return -1
            z = x
    if total != d + intercept + (0 if one_shape else (q + intercept if q > 0 else 1)):
        return -1
    var eta = _location(s, x, params, 0)
    if intercept == 1:
        eta = s.p.add(eta, s.p.reshape(s.p.narrow(params, 0, d, 1), [1, 1]))
    var a: Int
    if one_shape:
        a = s.p.full([1, 1], Float32(0))
    elif q == 0:
        a = s.p.reshape(s.p.narrow(params, 0, total - 1, 1), [1, 1])
    else:
        a = _location(s, z, params, d + intercept)
        if intercept == 1:
            a = s.p.add(a, s.p.reshape(s.p.narrow(params, 0, total - 1, 1), [1, 1]))
    var names: List[String] = [String("y"), String("a"), String("m")]
    # the slopes of the answer y in the location and in the shape's logarithm a
    var in_location: String
    var in_shape: String
    if call.name.endswith(".predict_survival_function") or call.name.endswith(".predict_cumulative_hazard"):
        if call.out_shape.ndim != 2 or call.out_shape.d[1] != n:
            return -1
        eta = s.p.transpose(eta)
        a = s.p.transpose(a)
        if call.name.endswith(".predict_survival_function"):
            var inner = String("M=gt(y,0)*lt(y,1); P=where(M,y,0.5); ")
            if normal:  # S = Q(w), w = (log t - eta) / sigma
                in_location = inner + "W=ndtri(P); M*0.3989422804014327*exp(-0.5*W*W)*exp(-a)"
                in_shape = inner + "W=ndtri(P); -M*0.3989422804014327*exp(-0.5*W*W)*W"
            elif logistic:  # S = 1 / (1 + e^w)
                in_location = inner + "M*exp(a)*P*(1-P)"
                in_shape = inner + "-M*P*(1-P)*log((1-P)/P)"
            else:  # S = e^-H, H = e^w
                in_location = inner + "-M*exp(a)*P*log(P)"
                in_shape = inner + "L=-log(P); -M*P*L*log(L)"
        else:
            var inner = String("M=gt(y,0); P=where(M,y,1); ")
            if normal:  # the slope of -log Q(w) is the normal law's hazard
                in_location = inner + "W=-ndtri_exp(-P); -M*0.7978845608028654/erfcx(0.7071067811865476*W)*exp(-a)"
                in_shape = inner + "W=-ndtri_exp(-P); -M*0.7978845608028654/erfcx(0.7071067811865476*W)*W"
            elif logistic:  # H = log(1 + e^w)
                in_location = inner + "E=1-exp(-P); -M*exp(a)*E"
                in_shape = inner + "E=1-exp(-P); M*E*(P+log(E))"
            else:
                in_location = inner + "-M*exp(a)*P"
                in_shape = inner + "M*P*log(P)"
    else:
        # one time a row: e^eta times a number of the shape alone
        in_location = String("y")
        if call.name.endswith(".predict_expectation"):
            if normal:
                in_shape = String("y*exp(2*a)")
            elif logistic:
                in_shape = String("G=exp(-a); -y*G*(digamma(1+G)-digamma(1-G))")
            else:
                in_shape = String("G=exp(-a); -y*G*digamma(1+G)")
        else:  # log T = eta + (a quantile) / r
            in_shape = String("y*(log(y)-m)") if normal else String("y*(m-log(y))")
    var y = s.p.reshape(s.answer, call.out_shape.dims() if call.out_shape.ndim == 2 else [n, 1])
    var values: List[Int] = [y, a, eta]
    var moved = s.along(y, eta, s.formula(in_location, names, values))
    if q > 0:
        moved = s.along(moved, a, s.formula(in_shape, names, values))
    return moved
