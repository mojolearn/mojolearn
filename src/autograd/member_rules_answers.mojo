# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ESTIMATORS' METHODS WHOSE SLOPE THE ANSWER AND THE FITTED NUMBERS TELL (lane w1106, 2026-12-29;
docs/plans/SCIENTIFIC_COMPOSITION.md part (f)): statements of the form `stated` (autograd/member_rules_stated.mojo is their frame),
each in X for a state fitted on detached tensors.

  proportional  CoxPHFitter's hazard H = H0(t) e^(x b), survival S = e^-H and expectation (the trapezoids of S over timeline_),
                FineGrayFitter's incidence 1 - e^-H. With eta = x b: dH = H, dS = S log S, dF = -(1 - F) log(1 - F)
  accelerated   the four accelerated failure time models. w = r (log t - eta), eta = x b + c the location and r = e^a the published
                shape (rho, beta; the log-normal's is 1 / sigma, sigma = e^a). H = e^w (Weibull; exponential r = 1), log(1 + e^w)
                (log-logistic), -log Q(w) (log-normal). a is one number, or a = z g + c' in the ancillary covariates z (X's own
                where the model was fitted with ancillary=True): both parts are differentiated
  filtered      CSP, SPoC, Xdawn .transform: Z = F x of each epoch x, or the mean over the times of Z^2, its logarithm or that
                less the mean over the deviation
  sinh          ArcsinhTransformer.inverse_transform: c sinh(x)
  unpowered     PowerTransformer.inverse_transform: one over the slope of the transform at the answer
  named         FunctionTransformer: the function its construction names (one of the special table, or a session's operation)
  spread        BayesianRidge, ARDRegression .predict_std: sqrt(v' S v + 1 / alpha_), v = x - X_offset_
  effects       DRLearner, SLearner, TLearner, XLearner .effect, .predict, .ate with linear models: x b;
                0 (a linear S-learner's effect is one number for every row); x (b1 - b0); g t0 + (1 - g) t1, g the propensity;
                of several treatments T1's less T0's, found among the values categories_ shows (lane w1106g)
  mean          MixedLM.predict: exog b + offset + log(exposure)
  coded         DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder .transform: decomposition/rules_codes.mojo's formula
                of decomposition.sparse_encode by components_
  patches       PatchExtractor: image/rules_patches.mojo's of extract_patches_2d, image after image

THE LAYOUT OF AN ACCELERATED MODEL'S PARAMETERS is read from their COUNT (survx/aft_body.mojo `AftLayout`): the d slopes and the
intercept of the location, then the q ancillary slopes and their intercept. With fit_intercept=False and one covariate two layouts
have one count: no rule there.

SINGULAR POINTS. A survival of exactly 0 or 1 has slope 0 (it has left float32's reach); an expectation that is infinite, a band
power of 0 under the logarithm, and an answer that is no number are refused by the guard.

CARE: once per node, set of shapes and of parameters. A recorded call pays the reads of the attributes `answers_reads` lists (and,
for an expectation, the survival curve it is made of), nothing when no gradient is asked. State: none. Unsafe memory operations:
none."""
from core.member_schema_types import SCHEMA_VALUE_NONE
from autograd.function_rule_kit import RuleCall, RULE_GT
from autograd.function_rule_state import RuleStatement
from decomposition.rules_codes import choices_coded
from image.rules_patches import choices_patches
from autograd.function_rules_expr import rule_array_names, rule_cut, rule_row
from autograd.function_rules_special import SPECIAL_RULES

#: before the name of a read in `answers_reads`: not an attribute but the state's method of that name on X
comptime ANSWERS_OF_X: StaticString = "(X)"


def answers_serves(word: String) -> Bool:
    """Whether statement `word` is one of this module's. Once per binding."""
    return (word == "proportional" or word == "accelerated" or word == "filtered" or word == "sinh" or word == "unpowered"
            or word == "named" or word == "spread" or word == "effects" or word == "mean" or word == "coded"
            or word == "patches")


def answers_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement `word` reads of the state, and the extents; False: no rule for these arguments."""
    var x = call.array("X")
    if word == "mean":
        x = call.array("exog")
        if x < 0:
            return True  # (the model's own rows: constant, and the offset and the exposure move)
        if call.in_shapes[x].ndim != 2:
            return False
        names.append(String("fe_params"))
        dims.append([call.in_shapes[x].d[1]])
        return True
    if x < 0 or call.in_shapes[x].ndim < 1:
        return False
    var d = call.in_shapes[x].d[call.in_shapes[x].ndim - 1]
    if word == "proportional" or word == "accelerated":
        var total = call.whole("#params_", 0)
        if total < d or call.in_shapes[x].ndim != 2:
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
    if word == "filtered":
        var rows = call.whole("#filters_", 0)
        if call.in_shapes[x].ndim != 3 or rows < 1:
            return False
        names.append(String("filters_"))
        dims.append([rows, call.in_shapes[x].d[1]])
        if _standardized(call):
            names.append(String("std_"))
            dims.append([min(rows, call.whole("n_components", 4))])
        return True
    if word == "unpowered":
        names.append(String("lambdas_"))
        dims.append([1, d])
        if call.truth("standardize", True):
            names.append(String("scaler_scale_"))
            dims.append([1, d])
        if call.whole("#anchor_", 0) == d:
            names.append(String("anchor_"))
            dims.append([1, d])
            names.append(String("anchor_kind_"))
            dims.append([1, d])
        return True
    if word == "spread":
        if call.whole("#sigma_", 0) != d:
            return False  # (ARDRegression: the columns it dropped are not named by an attribute of the covariance)
        names.append(String("sigma_"))
        dims.append([d, d])
        names.append(String("X_offset_"))
        dims.append([1, d])
        names.append(String("alpha_"))
        dims.append([1, 1])
        return True
    if word == "coded":
        var atoms = call.whole("#components_", 0)
        if atoms < 1 or call.in_shapes[x].ndim != 2:
            return False
        names.append(String("components_"))
        dims.append([atoms, d])
        return True
    if word == "effects":
        # lane w1106g: of any treatments, T1 over T0 by the values categories_ shows. Models that are not linear show no
        # coefficients: those calls are taken apart (autograd/member_compose.mojo)
        var arms = call.whole("#categories_", 0)
        if call.in_shapes[x].ndim != 2 or arms < 2:
            return False
        names.append(String("categories_"))
        dims.append([1, arms])
        if call.name.startswith("DRLearner."):
            # (of two treatments coef_ is one row, shown as a vector)
            var featurizer = call.at("featurizer")
            if featurizer >= 0 and call.values[featurizer].kind != SCHEMA_VALUE_NONE:
                return False
            if call.whole("#coef_", 0) != (d if arms == 2 else arms - 1):
                return False
            names.append(String("coef_"))
            dims.append([arms - 1, d])
            return True
        var rows = call.whole("#models_coef_", 0)
        if call.name.startswith("SLearner."):
            return rows == 1
        if rows != (arms if call.name.startswith("TLearner.") else 5 * (arms - 1)):
            return False
        names.append(String("models_coef_"))
        dims.append([rows, d + 1])
    return True


def answers_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """The method's formula, -1 where these arguments have none here."""
    if word == "mean":
        return _mean_of(call, s)
    var x = s.arg(String("X"))
    if x < 0:
        return -1
    if word == "proportional":
        return _proportional(call, s, x)
    if word == "accelerated":
        return _accelerated(call, s, x)
    if word == "filtered":
        return _filtered(call, s, x)
    if word == "sinh":
        return s.formula(String("0.5*c*(exp(x)-exp(-x))"), [String("x"), String("c")],
                         [x, s.constant(call.real("cofactor", 5.0))])
    if word == "unpowered":
        return _unpowered(call, s, x)
    if word == "named":
        return _named(call, s, x)
    if word == "spread":
        var apart = s.p.sub(x, s.others[1])
        var square = s.p.sum(s.p.mul(s.p.matmul(apart, s.others[0]), apart), [1])
        return s.p.sqrt(s.p.add(square, s.p.reciprocal(s.others[2])))
    if word == "coded":
        return _coded(call, s, x)
    if word == "patches":
        return choices_patches(call, s, x) if s.p.rank(x) == 3 or s.p.rank(x) == 4 else -1
    return _effects(call, s, x)


def _coded(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var k = s.p.dim(s.others[0], 0)
    var algorithm = call.text("transform_algorithm", String("omp"))
    if not call.truth("split_sign", False):
        return choices_coded(s, x, s.others[0], s.answer, algorithm)
    if call.out_shape.count() != 2 * n * k:
        return -1
    # the codes' positive parts, then their negative parts with the other sign
    var both = s.p.reshape(s.answer, [n, 2 * k])
    var up = s.p.narrow(both, 1, 0, k)
    var down = s.p.narrow(both, 1, k, k)
    var made = choices_coded(s, x, s.others[0], s.p.sub(up, down), algorithm)
    if made < 0:
        return -1
    var none = s.p.number(up, Float32(0))
    var above = s.p.mul(made, s.hold(s.p.compare(RULE_GT, up, none)))
    var below = s.p.mul(made, s.hold(s.p.compare(RULE_GT, down, none)))
    return s.p.join([above, s.p.scale(below, Float32(-1))], 1)


# ================================================================================================ survival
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


# ================================================================================================ spatial filters
def _standardized(call: RuleCall) -> Bool:
    """CSP and SPoC with log=False: the band power less its mean over its deviation."""
    return (not call.name.startswith("Xdawn.") and call.text("transform_into", String("average_power")) == "average_power"
            and call.at("log") >= 0 and not call.truth("log", True))


def _filtered(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var c = s.p.dim(x, 1)
    var t = s.p.dim(x, 2)
    var rows = s.p.dim(s.others[0], 0)
    var xdawn = call.name.startswith("Xdawn.")
    var k = rows if xdawn else min(rows, call.whole("n_components", 4))
    if k < 1:
        return -1
    var filters = s.p.reshape(s.p.narrow(s.others[0], 0, 0, k), [1, k, c])
    var signals = s.p.matmul(filters, x)  # (n, k, t)
    if xdawn or call.text("transform_into", String("average_power")) != "average_power":
        return signals if call.out_shape.count() == n * k * t else -1
    if call.out_shape.count() != n * k:
        return -1
    var power = s.p.reshape(s.mean(s.p.mul(signals, signals), [2]), [n, k])
    if _standardized(call):
        return s.p.div(power, s.p.reshape(s.others[1], [1, k]))  # (less a constant)
    return s.log(power)


# ================================================================================================ elementwise maps
def _unpowered(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """x = T(y) of the transform T has dy/dx = 1 / T'(y): autograd/member_rules_maps.mojo `_power`'s slope at the answer y, turned
    over: its exponent with the other sign, times the deviation."""
    if call.out_shape.count() != s.p.shapes[x].count():
        return -1
    var y = s.p.reshape(s.answer, s.p.dims(x))
    var box = call.text("method", String("yeo-johnson")) == "box-cox"
    var names: List[String] = [String("y"), String("l")]
    var values: List[Int] = [y, s.others[0]]
    var text = String("(1-l)*log(y)") if box else String("(1-l)*sign(y)*log(abs(y)+1)")
    var at = 1
    var spread = -1
    if call.truth("standardize", True):
        spread = s.others[at]
        at += 1
    if len(s.others) > at:  # (a column's anchor, in both of its numbers)
        names.append(String("t"))
        names.append(String("k"))
        values.append(s.others[at])
        values.append(s.others[at + 1])
        text += String("+where(eq(k,0),0,where(gt(k,0),l,2-l)*log(where(eq(k,0),1,abs(t))))") if box else String(
            "+where(eq(k,0),0,where(gt(k,0),l,2-l)*log(where(eq(k,0),1,abs(t)+1)))")
    var slope = s.exp(s.formula(text, names, values))
    if spread >= 0:
        slope = s.p.mul(slope, spread)
    return s.along(y, x, slope)


def _named(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The element function a FunctionTransformer was made with."""
    var key = String("func")
    if call.name.endswith(".inverse_transform"):
        key = String("inverse_func")
    var name = call.text(key, String(""))
    if name.byte_length() == 0:
        return x if call.at(key) < 0 else -1  # (None is the identity)
    var text = String("")
    if name == "relu":
        text = String("where(gt(x,0),x,0)")
    elif name == "sigmoid" or name == "tanh" or name == "exp" or name == "log" or name == "sqrt" or name == "sin" or name == "cos":
        text = name + "(x)"
    elif name == "abs" or name == "absolute":
        text = String("abs(x)")
    elif name == "square":
        text = String("x*x")
    elif name == "reciprocal":
        text = String("1/x")
    elif name == "silu":
        text = String("x*sigmoid(x)")
    if text.byte_length() > 0:
        return s.formula(text, [String("x")], [x])
    var row = String("")
    if rule_row(SPECIAL_RULES, name, row) < 0:
        return -1  # (floor, sign and their kin are constant between their steps; the rest take numbers of their own)
    if len(rule_array_names(rule_cut(row, ord("|"))[1])) != 1:
        return -1
    return s.special(name, [x])


# ================================================================================================ effects and mixed models
def _contrast_of(call: RuleCall, mut s: RuleStatement, categories: Int) raises -> Int:
    """(1, arms): 1 at the treatment T1 is, -1 at the one T0 is, their sum where they are one; .predict: the second over the first."""
    var arms = s.p.dim(categories, 1)
    if call.name.endswith(".predict"):
        var first = s.p.pad(s.p.full([1, 1], Float32(-1)), 1, 0, arms - 1)
        return s.p.add(first, s.p.pad(s.p.full([1, 1], Float32(1)), 1, 1, arms - 2))
    return s.formula(String("eq(c,b)-eq(c,a)"), [String("c"), String("a"), String("b")],
                     [categories, s.constant(call.real("T0", 0.0)), s.constant(call.real("T1", 1.0))])


def _effects(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var d = s.p.dim(x, 1)
    var made: Int
    if call.name.startswith("SLearner."):
        # (the treatment's coefficient, whatever the row: the slope in X is 0, and said)
        made = s.p.scale(s.p.sum(x, [1]), Float32(0))
    else:
        var arms = s.p.dim(s.others[0], 1)
        var n = s.p.dim(x, 0)
        var signs = _contrast_of(call, s, s.others[0])  # (1, arms): 1 at T1, -1 at T0
        var models = s.others[1]
        if call.name.startswith("DRLearner."):
            # a treatment's effect over the control: x b, one row of coef_ each
            var each = s.p.matmul(x, s.p.transpose(models))
            made = s.p.sum(s.p.mul(each, s.p.narrow(signs, 1, 1, arms - 1)), [1])
        else:
            var ones = s.p.full([n, 1], Float32(1))
            var wide = s.p.join([x, ones], 1)
            var each = s.p.matmul(wide, s.p.transpose(models))  # (n, the models): their linear answers
            if call.name.startswith("TLearner."):
                made = s.p.sum(s.p.mul(each, signs), [1])
            else:
                # five models for each treatment but the control: g t0 + (1 - g) t1 of the last three
                var table = s.p.reshape(each, [n, arms - 1, 5])
                var blended = s.formula(String("P=sigmoid(g); P*a+(1-P)*b"), [String("a"), String("b"), String("g")],
                                        [s.p.narrow(table, 2, 2, 1), s.p.narrow(table, 2, 3, 1), s.p.narrow(table, 2, 4, 1)])
                made = s.p.sum(s.p.mul(s.p.reshape(blended, [n, arms - 1]), s.p.narrow(signs, 1, 1, arms - 1)), [1])
    if call.name.endswith(".ate"):
        return s.mean(made, [0])
    return made


def _mean_of(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var n = call.out_shape.count()
    var made = s.p.full([n], Float32(0))
    var x = s.arg(String("exog"))
    if x >= 0:
        if s.p.dim(x, 0) != n:
            return -1
        made = s.p.add(made, s.p.line(_location(s, x, s.others[0], 0)))
    var offset = s.arg(String("offset"))
    if offset >= 0:
        made = s.p.add(made, s.p.line(offset))
    var exposure = s.arg(String("exposure"))
    if exposure >= 0:
        made = s.p.add(made, s.log(s.p.line(exposure)))
    return made
