# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE LINEAR MODELS' AND THE SCALERS' CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo
THE RULE INTERFACE): `rule_rows_models(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the
methods | the form | the fitted attribute | the parameters | the link).

  the maps in X                    lines alone: the forms every family has
  through the fit                  glm/rules_closed_fits.mojo (StandardScaler, Ridge, LinearRegression without weights),
                                   glm/rules_implicit_fit.mojo (the fits by a stationarity condition, coef_ and intercept_)
  predict_std                      sqrt(v' S v + 1 / alpha_), v = x - X_offset_ (statement `spread`)
  IsotonicRegression               x_linear/rules_isotonic.mojo (statement `pieces`), in X and through the fit

WHICH UNIT COMPILES IT: `linear`, which holds the member families of these classes (LINEAR, LOGISTIC, XLINEAR, SGD, CD, LINEAR_SVM,
LINEAR_EXT, SCALER: tools/ops/capi_units.json); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from glm.rules_closed_fits import closed_fit_attribute, closed_fit_rule
from glm.rules_implicit_fit import implicit_fit_params, implicit_fit_rule, implicit_fit_serves
from x_linear.rules_isotonic import isotonic_map_reads, isotonic_map_state

comptime MODEL_LINES: StaticString = """
StandardScaler.transform|over|scale_|with_std,with_mean,#over 0.0 var_|
StandardScaler.inverse_transform|times|scale_|with_std|
StandardScaler.fit_transform|scaled||with_mean,with_std|standard
MinMaxScaler.transform|times|scale_|clip,feature_range|
MinMaxScaler.inverse_transform|over|scale_||
MinMaxScaler.fit_transform|scaled||feature_range|range
LinearRegression.predict|linear|coef_|fit_intercept,positive|identity
Ridge.predict|linear|coef_|alpha,fit_intercept,positive|identity
RidgeCV.predict,Lasso.predict,LassoCV.predict,ElasticNet.predict,ElasticNetCV.predict|linear|coef_||identity
MultiTaskLasso.predict,MultiTaskLassoCV.predict,MultiTaskElasticNet.predict,MultiTaskElasticNetCV.predict|linear|coef_||identity
Lars.predict,LarsCV.predict,LassoLars.predict,LassoLarsCV.predict,LassoLarsIC.predict,OrthogonalMatchingPursuit.predict,OrthogonalMatchingPursuitCV.predict|linear|coef_||identity
BayesianRidge.predict,ARDRegression.predict,HuberRegressor.predict,TheilSenRegressor.predict,QuantileRegressor.predict,QNRegressor.predict|linear|coef_||identity
SGDRegressor.predict,PassiveAggressiveRegressor.predict,LinearSVR.predict|linear|coef_||identity
LogisticRegression.decision_function,LogisticRegressionCV.decision_function,RidgeClassifier.decision_function,RidgeClassifierCV.decision_function|linear|coef_||identity
LinearSVC.decision_function,SGDClassifier.decision_function,Perceptron.decision_function,PassiveAggressiveClassifier.decision_function|linear|coef_||identity
SGDOneClassSVM.decision_function|linear|coef_||identity
LogisticRegression.predict_proba,LogisticRegressionCV.predict_proba|linear|coef_||logistic
LogisticRegression.predict_log_proba,LogisticRegressionCV.predict_log_proba|linear|coef_||log_logistic
PoissonRegressor.predict,GammaRegressor.predict|linear|coef_||exp
TweedieRegressor.predict|linear|coef_|link,power|tweedie
SGDClassifier.predict_proba|linear|coef_|loss|logistic
SGDClassifier.predict_log_proba|linear|coef_|loss|log_logistic
LogisticRegression.coef_,LogisticRegression.intercept_,PoissonRegressor.coef_,PoissonRegressor.intercept_,GammaRegressor.coef_,GammaRegressor.intercept_,TweedieRegressor.coef_,TweedieRegressor.intercept_|fit|||
Ridge.coef_,Ridge.intercept_,LinearRegression.coef_,LinearRegression.intercept_,Lasso.coef_,Lasso.intercept_,ElasticNet.coef_,ElasticNet.intercept_|fit|||
StandardScaler.mean_,StandardScaler.var_,StandardScaler.scale_|fit||with_std,#over 0.0 var_|
LinearRegression.score,Ridge.score,RidgeCV.score,Lasso.score,LassoCV.score,ElasticNet.score,ElasticNetCV.score|score|predict||r2
MultiTaskLasso.score,MultiTaskLassoCV.score,MultiTaskElasticNet.score,MultiTaskElasticNetCV.score|score|predict||r2
Lars.score,LarsCV.score,LassoLars.score,LassoLarsCV.score,LassoLarsIC.score,OrthogonalMatchingPursuit.score,OrthogonalMatchingPursuitCV.score|score|predict||r2
BayesianRidge.score,ARDRegression.score,HuberRegressor.score,TheilSenRegressor.score,QuantileRegressor.score,QNRegressor.score|score|predict||r2
SGDRegressor.score,PassiveAggressiveRegressor.score,LinearSVR.score|score|predict||r2
PoissonRegressor.score|score|predict||poisson
GammaRegressor.score|score|predict||gamma
BayesianRidge.predict_std,ARDRegression.predict_std|stated||#sigma_|spread
IsotonicRegression.predict,IsotonicRegression.transform|stated||y_min,y_max,#X_thresholds_|pieces
"""


struct ModelRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST

    @staticmethod
    def lines() -> StaticString:
        return MODEL_LINES

    @staticmethod
    def composed() -> StaticString:
        return "\nRANSACRegressor|estimator_|inner|predict|\n"

    @staticmethod
    def constants() -> StaticString:
        # (the rows a scaler was fitted on that neither centres nor divides)
        return "\nStandardScaler.transform|@fit\n"

    @staticmethod
    def through() -> String:
        return String("StandardScaler's transform, mean_, var_ and scale_, and predict, coef_ and intercept_ of Ridge and ") + (
            "LinearRegression with any count of targets, fitted by fit(X) or fit(X, y), and, by "
            "the implicit function theorem at the fitted coefficients, the predictions, coef_ and intercept_ of LogisticRegression "
            "(any count of classes, an L1 share with two alone, not solver='liblinear'), PoissonRegressor, GammaRegressor, "
            "TweedieRegressor, Ridge, LinearRegression, Lasso and ElasticNet with one target, fitted by fit(X, y) or "
            "fit(X, y, sample_weight): fit any other on detached tensors. Of settings given as tensors those fits serve the "
            "penalty's C or alpha: detach any other. IsotonicRegression.predict and transform go through fit(X, y) and "
            "fit(X, y, sample_weight) of at most 4096 rows, without y_min or y_max; for fit_transform call fit, then transform")

    @staticmethod
    def fit_keys(name: String) raises -> List[String]:
        return implicit_fit_params(name)

    @staticmethod
    def through_fit(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
        var given = call.whole("@fit", 0)
        if x < 0 and closed_fit_attribute(call, given):  # (several targets: lane w1432)
            return closed_fit_rule(call, r, x, state, given)
        if implicit_fit_serves(call.name, given):
            return implicit_fit_rule(call, r, x, state, given)
        return closed_fit_rule(call, r, x, state, given)

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return word == "pieces"

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "pieces":
            return isotonic_map_reads(call, names, dims)
        var x = call.array("X")
        if x < 0 or call.in_shapes[x].ndim != 2:
            return False
        var d = call.in_shapes[x].d[1]
        if call.whole("#sigma_", 0) != d:
            return False  # (ARDRegression: the columns it dropped are not named by an attribute of the covariance)
        names.append(String("sigma_"))
        dims.append([d, d])
        names.append(String("X_offset_"))
        dims.append([1, d])
        names.append(String("alpha_"))
        dims.append([1, 1])
        return True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if word == "pieces":
            return isotonic_map_state(call, s)
        var x = s.arg(String("X"))
        if x < 0:
            return -1
        var apart = s.p.sub(x, s.others[1])
        var square = s.p.sum(s.p.mul(s.p.matmul(apart, s.others[0]), apart), [1])
        return s.p.sqrt(s.p.add(square, s.p.reciprocal(s.others[2])))


def rule_rows_models(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the linear models' and the scalers' classes to one question of the rule door (module note)."""
    return member_rows_of[ModelRules](operation, ask, made)
