# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT THROUGH A FIT THAT SOLVES A STATIONARITY CONDITION (lane w1100, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (f.c)): the implicit function theorem at the fitted parameters, never the fit's own iterations. Beside
autograd/member_rules_fit.mojo, whose rules are those of the fits with a closed solution, and reached from it
(`member_fit_rule`). Written with autograd/function_rule_kit.mojo: a program of session operations and one node of the
library's own linalg.solve, so the same statements, and the same bits, on every vendor and the host column.

THE FITS. With F the training rows (m, d), F~ = [F, 1] where the class fits an intercept, theta = (w, b) the fitted coef_
and intercept_, eta = F w + b, y the targets, s the sample weights (1 without), each fit below ends where

    g(theta) = kappa F~^T (s * r(eta, y)) + lam P theta + l1 sign(w) = 0        (P: 1 on w, 0 on b; the intercept is not
                                                                                penalised)
  class                      r = d loss / d eta        h = d r / d eta          c = d r / d y   kappa        lam, l1
  LogisticRegression         p - t, p = sigmoid(eta),  p (1 - p)                (labels: none)  1            (1 - rho) / C,
    (two classes; penalty    t = 1 at the larger                                                             rho / C
    None, 'l2', 'l1' or      label
    'elasticnet')
  PoissonRegressor (p = 1),  mu^(2-p) - y mu^(1-p),    (2-p) mu^(2-p)           -mu^(1-p)       1 / sum(s)   alpha, 0
  GammaRegressor (p = 2),    mu = exp(eta)             - (1-p) y mu^(1-p)
  TweedieRegressor, log link (half the unit deviance's slope under the log link, for every power p)
  TweedieRegressor, power 0  eta - y                   1                        -1              1 / sum(s)   alpha, 0
    with the identity link
  Ridge, LinearRegression    eta - y                   1                        -1              1            alpha (0), 0
  Lasso, ElasticNet          eta - y                   1                        -1              1 / sum(s)   alpha (1 - rho),
                                                                                                             alpha rho
scikit-learn's objectives, of which these are the gradients: C sum s loss + |w|^2 / 2 (divided by C here); half the mean
deviance + alpha |w|^2 / 2; sum s (y - eta)^2 + alpha |w|^2 (halved here); (1 / (2 sum s)) sum s (y - eta)^2 + alpha rho
|w|_1 + alpha (1 - rho) |w|^2 / 2.
THEY ARE WHAT OUR FITS MINIMISE, READ IN THE FITS (audit w1100a; a wrong factor here is a silently wrong gradient):
  LogisticRegression  glm/impl/qn/qn.mojo (module note, and `l2 = l2 / n_rows` under the class constant
                      penalty_normalized, glm/logistic_schema.mojo [7]) with glm/impl/qn/glm_base.mojo `getLossAndDZ`:
                      (1 / n) sum_i s_i loss_i + (1 / (C n)) |w|^2 / 2, n the row count with and without weights (the
                      weighted arm multiplies a row's term by its weight and divides by n, never by sum s): n times the
                      line above. The L1 share: l1 = rho / C, l2 = (1 - rho) / C, both over n (glm/logistic_config.mojo
                      `logistic_strength_plan`). The intercept is one more column that the penalty does not cover
                      (glm_base.mojo `GLMDims.n_weights`), but under solver 'liblinear'
  the three GLMs      x_linear/glm.mojo (module note: 1 / n sum loss_i + alpha |w|^2 / 2, the intercept unpenalized;
                      `glm_den`: n, or sum w), the half-Tweedie losses under the log link and, for power 0, the identity link
  Ridge               glm/impl/ridge.mojo and x_linear/ridge.mojo: the rows and targets times sqrt(s), no division
  Lasso, ElasticNet   x_linear/cd.mojo (the note at "sample_weight": the weights are rescaled to sum to the row count,
                      which is 1 / (2 sum s) on the weights as given)

THE RULE. A = dg/dtheta = kappa F~^T diag(s h) F~ + lam P is the fit's own Hessian. For the gradient T of the loss in
theta, ONE linear solve A^T u = T (A is symmetric; the transpose is written by the solve taking A as it is), and with
v = F~ u (m, 1), u_w the part of u on w:

    to F      -kappa [ (s r) u_w^T + (s h v) w^T ]     (a row moves its own residual's term, and its eta through w)
    to y      -kappa s c v
    to s      -kappa (r v - q . u),  q = kappa F~^T (s r), where kappa = 1 / sum(s); else -r v

T itself: for coef_ and intercept_ the incoming gradient; for a method Y = h(X w + b) (predict, decision_function,
predict_proba, predict_log_proba) dZ^T X and sum dZ, dZ the link's pull (autograd/member_rule_kit.mojo `member_link_pull`,
the one body the method's own rule has), and X gets dZ w as without the fit.

THE ACTIVE SET (Lasso, ElasticNet, and a LogisticRegression with an L1 share). The coefficients that are 0 stay 0 under a small change of the data while the
correlation of their column with the residuals is strictly inside the penalty, |kappa F_j^T (s r)| < l1: the theorem then
holds on the coefficients that are not 0 (and the intercept), where sign(w) is constant. The system is A masked to those
rows and columns with a 1 on the diagonal of the others, as the bounds of autograd/function_rules_solvers.mojo are.

MORE THAN TWO CLASSES (audit w1100b; LogisticRegression with K > 2, an L2 penalty or none). Our fit is the softmax
regression with a row of coefficients and an intercept FOR EVERY CLASS, W (K, d) and b (K,), all of W penalised
(glm/impl/qn/glm_softmax.mojo; glm/impl/qn/qn.mojo QN_LOSS_SOFTMAX), from a start of zeros. With P = softmax(F W^T + b), T
the rows' indicators and theta_k = (w_k, b_k):
    g_k = F~^T (s (P_k - T_k)) + P w_k / C = 0,      dg_k / dtheta_l = F~^T diag(s (P_k [k = l] - P_k P_l)) F~ + [k = l] P / C
THE GAUGE. Adding one vector to every theta_k changes no probability, so the Hessian has a zero direction for each column
that is not penalised (the intercept; every column without a penalty). The fit stays in the sum-zero gauge: the g_k of the
loss sum to 0 over the classes, so from zeros the iterates' sum stays 0, and a penalised W has the sum 0 at the solution.
What a change of the data adds to g sums to 0 over the classes too, so its solution is the one of sum 0, and the Hessian
may be given any size on the directions (v, v, .., v): it is given its own largest value there, which leaves it symmetric,
not singular and as well conditioned as it was. The part of the loss's gradient along those directions then meets a dg
that has none, and gives nothing. With U the solve, V = F~ U^T: to F -[(s r) U_w + (s (P V - P (P . V))) W], to s -(r . V),
to C as with two classes.

KERNEL RIDGE (KernelRidge.predict; the kernels linear, rbf, poly and sigmoid, which have a derivative everywhere). The fit
is the closed dual problem (K(F, F) + alpha I) a = y and the answer K(X, F) a. With G the gradient of the answer and
dK = G a^T that of K(X, F): one solve (K + alpha I) u = K(X, F)^T G; y gets u; the fitted rows get the kernel's own pull
(autograd/member_rules_kernels.mojo `pair_kernel_pull`, the one body the method's rule in X has) of K(F, X) at dK^T and of
K(F, F) at S + S^T, S = -u a^T, a fitted row being on both sides of its own kernel matrix. The guard refuses a matrix
that is singular to float32. Sample weights and a penalty a target answer False.

SUPPORT VECTORS (audit w1100b; SVC.decision_function of two classes and SVR.predict, with the kernels above; gamma a number or
'auto'). The dual's solution is f(x) = K(x, S) beta + b over the support rows S. Where the support set stays as it is, a
FREE support vector (0 < |beta_i| < C) keeps f(x_i) = t_i, its side +1 or -1, or y_i less or plus epsilon; one on its
bound keeps beta_i = C or -C; and sum beta = 0. So with F the free ones,
    [ K_FF  1 ] [ dbeta_F ]     [ dt_F - (dK beta)_F ]
    [ 1^T   0 ] [ db      ]  =  [ 0                  ]
and for the gradient G of f(X): one solve of that system for (u, v) from (K(S, X) G on F, sum G). SVR's y_i gets u_i; the
support rows get the kernel's pull of K(S, X) at beta G^T, and of K(S, S) at S' + S'^T, S' = -u beta^T, as kernel ridge's do; a
training row that is no support vector gets 0. THE GUARD: the support set is locally constant only where no other row lies
on the margin (within twice the fit's tol), every free one does (within ten times), none has a coefficient that is 0, and
the bordered system is not singular. Not served: gamma='scale' (a number of the rows' variance), class or sample weights,
C given as a tensor, more classes (the answer counts votes), NuSVC, NuSVR and OneClassSVM (nu holds a second sum).

THE GUARD refuses, in words, before a backward writes a gradient:
  - a fit that is not at its stationary point: |g_j| above LOOSE times the sum of the absolute values of its own terms
    (a fit stopped by max_iter or a loose tol; the theorem is about the solution, not about where the iteration stood);
  - a Hessian that is singular to float32 (its smallest singular value under max(m, D) epsilon times its largest):
    perfectly separated classes, dependent columns without a penalty;
  - a coefficient of a lasso that is 0 with its column's correlation within LOOSE of the penalty: the active set is not
    locally constant there, and the coefficient has a derivative on one side only.

  - a value of the condition or of the Hessian that left float32's range (the exponential of a log link at a large
    eta): found before the factorization, which would raise on it (`_finite`).

REFUSED BY NAME (the rule answers False; the method's standard refusal names what is served): more than two classes
with an L1 share, solver 'liblinear' (which penalises the intercept), class_weight,
positive=True, several targets, a link and power pair other than those above, a fit given anything but X, y and
sample_weight. Ridge.predict and LinearRegression.predict without weights keep their closed rule (member_rules_fit.mojo
`_regression`, which also serves several targets); their weighted fits and their coef_ and intercept_ are here.
THE REGULARISATION (C, alpha) GIVEN AS A TENSOR (audit w1100a; by lane w1097's mechanism "a setting that is a tensor",
autograd/member_node.mojo; MEMBER_FIT_SET below). With s the strength (alpha, or 1 / C for a logistic regression) and
the penalty's term of g written s (c2 P theta + c1 sign(w)), c2 and c1 the L2 and L1 shares, dg/ds is that bracket, so
the gradient of s is -u . (c2 P theta + c1 sign(w)) with the u of the one solve; C takes -s^2 times it. KernelRidge:
alpha's gradient is -sum(u * a), a the dual coefficients. The strength is then read from the tensor inside the
programs (`_Terms.strength`), never from the construction's number, which the binding leaves out. A fit without a
penalty gives the strength an explicit 0. Any other setting given as a tensor (l1_ratio, power, a kernel's gamma)
answers False and is refused by its name. As a NUMBER of the construction ("@new") the strength takes no gradient, as
before.

WHY A DENSE SOLVE AND NOT CONJUGATE GRADIENTS, AT EVERY SIZE (audit w1100a, by cost; no size is named because none
changes the answer). A rule is a program without a loop (autograd/nn_cbw.mojo `_check_program`), so the Hessian-vector
form, whose iteration count the numbers decide, cannot be written in it: a fixed count has no stopping test, and the
right-hand side of the solve exists only in the backward, after the guard has spoken, so an iteration that did not
converge could not be refused in words. What a program can hold is the library's own cg on the FORMED matrix
(sparse.linalg.cg takes a dense one). Forming A costs m D^2 products either way; the factorization adds D^3 / 3 and cg
adds (iterations) D^2, a gain only where D exceeds three times the iterations, that is where D is far above m, and
there the guard's own singular values (D^3) cost more than either. Its answer would carry cg's `info` and not a
refusal. So the matrix is formed once on the device and solved by the library's own factorization at every size, and
its memory is D^2 float32 words, stated here. KernelRidge: its fit factors K + alpha I and keeps the dual
coefficients alone (core/schema/kernel_ridge.json: the blocks X_fit_ and dual_coef_); keeping the factor for a backward
would cost every fit m^2 words, so the rule solves once with the matrix it forms again.

CARE: `implicit_fit_serves` and `implicit_fit_params`: a few string compares and one pass over an eight-line table, once
per recorded call whose state was fitted on a tensor that requires a gradient, and never for any other call.
`implicit_fit_rule`: once per node, output and set of shapes. A recorded call through such a fit pays the guard: one
(D, D) singular value decomposition and four products of the training rows; a call that asks no gradient through a fit
pays nothing. State: none. UNSAFE MEMORY OPERATIONS: none."""
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_NE, RULE_GT, RULE_GE, RULE_LT, RULE_EPS,
)
from autograd.function_rules_expr import rule_cut, rule_row
from autograd.member_rule_kit import (
    member_read, member_keep, member_kept, member_whole, MemberLink, member_link_of, member_link_pull, member_softmax,
    MR_SIGMOID, MR_EXP, MR_CUMSUM,
)
from autograd.member_rules_kernels import PairKernel, pair_kernel_value, pair_kernel_pull
from autograd.member_rules_process import process_fit_rule  # lane w1106d

#: what the fit was given, beside autograd/member_rules_fit.mojo MEMBER_FIT_* (0 anything else, 1 X, 2 X and y): X and a
#: y of integer words, a classifier's labels; X, y and sample_weight; X, labels and sample_weight. The tensors are the
#: node's last inputs, in that order (autograd/ops_api.mojo `_member_take`)
comptime MEMBER_FIT_XL = 3
comptime MEMBER_FIT_XYW = 4
comptime MEMBER_FIT_XLW = 5
comptime _FIT_XY = 2  # autograd/member_rules_fit.mojo MEMBER_FIT_XY, restated: that module imports this one
#: A STATE MADE WITH A SETTING THAT IS A TENSOR AND THEN FITTED (lane w1097's mechanism, autograd/member_node.mojo A
#: SETTING THAT IS A TENSOR; its MEMBER_FIT_SETTINGS, 16, restated): "@fit" is this plus the kind of the fit's data, the
#: tensors behind the node's inputs are the settings that require a gradient and then the fit's data, and each setting is
#: named "@set:<name>" with its place among them. ~/mojolearn-evidence/w1100/for_the_merge.txt says what
#: autograd/ops_api.mojo `_member_take` and `_member_graph` do for it once lane w1097 is merged; until then no call
#: carries the mark and the settings stay numbers
comptime MEMBER_FIT_SET = 16

#: the fits (module note): the class | its loss | the construction parameters the rule reads
comptime IMPLICIT_FITS: StaticString = """
LogisticRegression|logistic|C,l1_ratio,penalty,solver,fit_intercept,class_weight
PoissonRegressor|poisson|alpha,fit_intercept
GammaRegressor|gamma|alpha,fit_intercept
TweedieRegressor|tweedie|alpha,fit_intercept,power,link
Ridge|ridge|alpha,fit_intercept,positive
LinearRegression|least|fit_intercept,positive
Lasso|lasso|alpha,fit_intercept,positive
ElasticNet|elastic|alpha,l1_ratio,fit_intercept,positive
KernelRidge|kernel|alpha
SVC|margin|C,gamma,tol,class_weight
SVR|tube|C,gamma,tol,epsilon
GaussianProcessRegressor|process|alpha,normalize_y,optimizer,#held kernel_
"""

#: a stationary point, and the edge of an active set: the fourth root of float32's spacing, rounded down to one digit
#: (autograd/function_rules_solvers.mojo LOOSE, which derives it: a solver that stops where its value falls by less than
#: a tolerance f ends with a gradient of the size of sqrt(f))
comptime _LOOSE = Float32(0.01)
#: below this a term of the stationarity condition is 0 (a column of zeros has no term to compare with)
comptime _FLOOR = Float32(1.0e-6)
#: past every label (`_indicators`)
comptime _FAR = Float32(3.0e38)

comptime _LOGIT = 0
comptime _LOG = 1
comptime _IDENTITY = 2

comptime _WORDS = "the fit is not at a stationary point of its objective to float32's precision (it stopped early: raise max_iter or lower tol), or its Hessian is singular there (separated classes, or dependent columns without a penalty), or a coefficient that is 0 lies at the edge of the penalty's active set, or a value of the condition left float32's range: the implicit function theorem gives the fitted parameters no derivative"


#: a support vector on its bound: |beta| within this part of C (the square root of float32's spacing, as
#: autograd/function_rules_solvers.mojo ACTIVE is)
comptime _HELD = Float32(3.4526698e-4)

comptime _MARGIN_WORDS = "the machine's support set is not one that stays the same under a small change of its data: a row that is not a free support vector lies on the margin to the fit's tolerance, or a free one lies off it (the fit stopped early: lower tol), or a coefficient is 0 to float32's precision, or the free support vectors do not determine the function (none is free, or two are one row): the implicit function theorem gives the fitted function no derivative"


def _class_of(name: String) raises -> String:
    var dot = name.rfind(".")
    return String(name[byte=:dot]) if dot > 0 else name.copy()


def _member_of(name: String) raises -> String:
    var dot = name.rfind(".")
    return String(name[byte=dot + 1:]) if dot > 0 else String("")


def implicit_fit_params(name: String) raises -> List[String]:
    """The construction parameters a rule through the fit of `name`'s class reads (none for a class without one). Once
    per recorded call whose state was fitted on a tensor that requires a gradient."""
    var row = String("")
    if rule_row(IMPLICIT_FITS, _class_of(name), row) < 0:
        return List[String]()
    var columns = rule_cut(row, ord("|"))
    return rule_cut(columns[2], ord(","))


def implicit_fit_serves(name: String, given: Int) raises -> Bool:
    """Whether the rule through the fit of method or attribute `name` is this module's, for a fit given `given`
    (MEMBER_FIT_*). Once per binding of a node whose state was fitted on a tensor that requires a gradient."""
    # (with MEMBER_FIT_SET: the fit's data behind the settings that are tensors; the kind of the data is the rest)
    var base = given - MEMBER_FIT_SET if given >= MEMBER_FIT_SET else given
    if base != _FIT_XY and base != MEMBER_FIT_XL and base != MEMBER_FIT_XYW and base != MEMBER_FIT_XLW:
        return False
    var row = String("")
    var owner = _class_of(name)
    if rule_row(IMPLICIT_FITS, owner, row) < 0:
        return False
    var member = _member_of(name)
    if owner == "KernelRidge":
        return base == _FIT_XY and member == "predict"
    if owner == "SVC":
        return given == MEMBER_FIT_XL and member == "decision_function"
    if owner == "SVR":
        return given == _FIT_XY and member == "predict"
    if owner == "GaussianProcessRegressor":  # lane w1106d (autograd/member_rules_process.mojo)
        return given == _FIT_XY and member == "predict"
    var attribute = member == "coef_" or member == "intercept_"
    if (owner == "Ridge" or owner == "LinearRegression") and given == _FIT_XY and not attribute:
        return False  # (the closed rule of autograd/member_rules_fit.mojo, which also serves several targets)
    return (attribute or member == "predict" or member == "decision_function" or member == "predict_proba"
            or member == "predict_log_proba")


struct _Kind(Copyable, Movable):
    """One fit's stationarity condition (module note)."""
    var link: Int
    var power: Float32
    var lam: Float32
    var l1: Float32
    var mean_scale: Bool
    var intercept: Bool
    #: THE STRENGTH GIVEN AS A TENSOR (module note THE REGULARISATION): `lam` and `l1` are then the SHARES of the
    #: strength (1 - rho and rho; 1 and 0), and the strength itself is a value of the program (`_Terms.strength`): the
    #: setting, or (`inverse`: a logistic regression's C) its reciprocal
    var by_tensor: Bool
    var inverse: Bool

    def __init__(out self):
        self.link = _IDENTITY
        self.power = Float32(0)
        self.lam = Float32(0)
        self.l1 = Float32(0)
        self.mean_scale = False
        self.intercept = True
        self.by_tensor = False
        self.inverse = False


struct _Terms(Copyable, Movable):
    """The values of one program that the condition is written with; -1: the value is 1 everywhere (or -1, for `c`)."""
    var design: Int   # F~, (m, D)
    var w_col: Int    # w, (d, 1)
    var resid: Int    # r, (m, 1)
    var h: Int        # dr/deta, (m, 1)
    var c: Int        # dr/dy, (m, 1)
    var s: Int        # the sample weights, (m, 1)
    var sr: Int       # s r
    var sh: Int       # s h
    var kappa: Int    # 1 / sum(s) as a value (1, 1); -1: the number `kappa_number`
    var kappa_number: Float32
    var active: Int   # (D, 1): 1 on the coefficients that are not 0 and on the intercept; -1: every one
    var strength: Int  # the penalty's strength given as a tensor, (1, 1): alpha, or 1 / C; -1: a number (`_Kind.lam`)

    def __init__(out self):
        self.strength = -1
        self.design = -1
        self.w_col = -1
        self.resid = -1
        self.h = -1
        self.c = -1
        self.s = -1
        self.sr = -1
        self.sh = -1
        self.kappa = -1
        self.kappa_number = Float32(1)
        self.active = -1


def _kind_of(call: RuleCall, loss: String, labels: Bool, mut kind: _Kind) raises -> Bool:
    """The condition of the class whose loss is `loss`, from the state's construction parameters; False: no rule for
    these settings (module note REFUSED BY NAME)."""
    kind.intercept = call.truth("fit_intercept", True)
    if call.truth("positive", False):
        return False
    if loss == "logistic":
        if call.at("class_weight") >= 0:
            return False
        if call.text("solver", String("lbfgs")) == "liblinear":
            return False
        # the penalty as the fit itself derives it (core/logistic_penalty_rule.mojo `logistic_schema_penalty`,
        # glm/logistic_config.mojo `logistic_strength_plan`): an L1 share rho of the strength 1 / C, the rest L2. The
        # default word 'deprecated' takes rho from l1_ratio (None is 0), 'l2' is 0 and 'l1' is 1 whatever l1_ratio says
        var penalised = True
        var rho = 0.0
        if call.named("penalty") and call.at("penalty") < 0:
            penalised = False  # penalty=None
        else:
            var word = call.text("penalty", String("deprecated"))
            if word == "deprecated" or word == "elasticnet":
                rho = call.real("l1_ratio", 0.0)
            elif word == "l1":
                rho = 1.0
            elif word != "l2":
                return False
        if not (rho >= 0.0 and rho <= 1.0):
            return False
        var strength = 1.0 if kind.by_tensor else call.real("C", 1.0)  # (a tensor: the shares alone; 1 / C in the program)
        if not (strength > 0.0):
            return False
        kind.link = _LOGIT
        kind.inverse = True
        if penalised:
            kind.lam = Float32((1.0 - rho) / strength)
            kind.l1 = Float32(rho / strength)
        return True
    if labels:
        return False  # (a regression's y holds real values)
    var alpha = 1.0 if kind.by_tensor else call.real("alpha", 1.0)  # (a tensor: the shares alone)
    if not (alpha >= 0.0):
        return False
    if loss == "poisson" or loss == "gamma" or loss == "tweedie":
        kind.mean_scale = True
        kind.lam = Float32(alpha)
        kind.link = _LOG
        kind.power = Float32(1) if loss == "poisson" else Float32(2)
        if loss == "tweedie":
            var power = call.real("power", 0.0)
            var word = call.text("link", String("auto"))
            var logs = word == "log" or (word == "auto" and power > 0.0)
            if not logs and word != "identity" and word != "auto":
                return False
            if not logs and power != 0.0:
                return False  # (the identity link's slope under another power divides by eta^power)
            kind.link = _LOG if logs else _IDENTITY
            kind.power = Float32(power)
        return True
    if loss == "ridge":
        var at = call.at("alpha")
        if at >= 0 and len(call.values[at].numbers) > 0:
            return False  # (a penalty a target)
        kind.lam = Float32(alpha)
        return True
    if loss == "least":
        return True
    if loss == "lasso" or loss == "elastic":
        var rho = call.real("l1_ratio", 0.5) if loss == "elastic" else 1.0
        if not (rho >= 0.0 and rho <= 1.0):
            return False
        kind.mean_scale = True
        kind.lam = Float32(alpha * (1.0 - rho))
        kind.l1 = Float32(alpha * rho)
        return True
    return False


def _by_kappa(mut p: RuleProgram, t: _Terms, v: Int) raises -> Int:
    """v times kappa."""
    if t.kappa >= 0:
        return p.mul(v, t.kappa)
    return p.scale(v, t.kappa_number)


def _terms(mut p: RuleProgram, kind: _Kind, weights: Int, level: Int, data: Int, goal: Int, goal_ids: Bool,
           sample: Int, m: Int, setting: Int) raises -> _Terms:
    """The condition's values in program `p`: `weights` coef_ (1, d), `level` intercept_ (1, 1) or -1, `data` the fit's
    X, `goal` its y (integer words where `goal_ids`), `sample` its sample_weight or -1, `setting` the penalty's C or
    alpha where it is a tensor, or -1. One body for the backward and for the guard."""
    var t = _Terms()
    if setting >= 0:
        var one_value = p.reshape(setting, [1, 1])
        t.strength = p.reciprocal(one_value) if kind.inverse else one_value
    t.w_col = p.transpose(weights)
    var eta = p.matmul(data, t.w_col)
    if level >= 0:
        eta = p.add(eta, level)
    var numbers = p.values(goal, goal_ids)
    var target = p.reshape(numbers, [m, 1])
    if kind.link == _LOGIT:
        var top = p.largest(target, [0])
        var hit = p.compare(RULE_EQ, target, top)  # 1 at the larger of the two labels, classes_[1]
        var chance = p._unary(MR_SIGMOID, eta)
        t.resid = p.sub(chance, hit)
        var one = p.number(chance, Float32(1))
        var rest = p.sub(one, chance)
        t.h = p.mul(chance, rest)
    elif kind.link == _LOG:
        var upper = p.scale(eta, Float32(2) - kind.power)
        var lower = p.scale(eta, Float32(1) - kind.power)
        var a = p._unary(MR_EXP, upper)    # mu^(2 - p)
        var b = p._unary(MR_EXP, lower)    # mu^(1 - p)
        var yb = p.mul(target, b)
        t.resid = p.sub(a, yb)
        var first = p.scale(a, Float32(2) - kind.power)
        var second = p.scale(yb, Float32(1) - kind.power)
        t.h = p.sub(first, second)
        t.c = p.scale(b, Float32(-1))
    else:
        t.resid = p.sub(eta, target)
    t.sr = t.resid
    t.sh = t.h
    if sample >= 0:
        t.s = p.reshape(sample, [m, 1])
        t.sr = p.mul(t.s, t.resid)
        t.sh = t.s if t.h < 0 else p.mul(t.s, t.h)
    if kind.mean_scale:
        if sample >= 0:
            var total = p.sum(t.s, [0])
            t.kappa = p.reciprocal(total)
        else:
            t.kappa_number = Float32(1) / Float32(m)
    t.design = data
    if kind.intercept:
        var ones = p.full([m, 1], Float32(1))
        t.design = p.join([data, ones], 1)
    if kind.l1 > Float32(0):
        var none = p.number(t.w_col, Float32(0))
        t.active = p.compare(RULE_NE, t.w_col, none)
        if kind.intercept:
            var always = p.full([1, 1], Float32(1))
            t.active = p.join([t.active, always], 0)
    return t^


def _system(mut p: RuleProgram, kind: _Kind, t: _Terms, size: Int) raises -> Int:
    """A = kappa F~^T diag(s h) F~ + lam P, (size, size); with an active set, A on it and the identity off it."""
    var weighted = t.design
    if t.sh >= 0:
        weighted = p.mul(t.design, t.sh)
    var turned = p.transpose(t.design)
    var product = p.matmul(turned, weighted)
    var a = _by_kappa(p, t, product)
    if kind.lam != Float32(0):
        var eye = p.pattern(size, RULE_EQ)
        if kind.intercept:
            eye = p.ends(eye, 0, Float32(1), Float32(1), Float32(0))  # the intercept's row: not penalised
        var ridge = p.scale(eye, kind.lam)
        if t.strength >= 0:
            ridge = p.mul(ridge, t.strength)
        a = p.add(a, ridge)
    if t.active >= 0:
        var across = p.transpose(t.active)
        var both = p.matmul(t.active, across)
        a = p.mul(a, both)
        var one = p.number(t.active, Float32(1))
        var off = p.sub(one, t.active)
        var unit = p.pattern(size, RULE_EQ)
        var held = p.mul(unit, off)
        a = p.add(a, held)
    return a


def _penalty(mut p: RuleProgram, kind: _Kind, t: _Terms, whole: Bool) raises -> Int:
    """lam P theta + l1 sign(w), (D, 1); -1 where the fit has no penalty. With the strength a tensor: `whole` that sum,
    else its slope in the strength, the shares' sum alone (the gradient of the strength reads it)."""
    var pen = -1
    if kind.lam != Float32(0):
        pen = p.scale(t.w_col, kind.lam)
    if kind.l1 > Float32(0):
        var side = p.sign(t.w_col)
        var edge = p.scale(side, kind.l1)
        pen = edge if pen < 0 else p.add(pen, edge)
    if pen >= 0 and whole and t.strength >= 0:
        pen = p.mul(pen, t.strength)
    if pen >= 0 and kind.intercept:
        var none = p.full([1, 1], Float32(0))
        pen = p.join([pen, none], 0)
    return pen


def _finite(mut p: RuleProgram, v: Int, mut lost: Int) raises -> Int:
    """Value `v` with 0 where it holds an infinity or a NaN, and into `lost` the flag of those places (1.0 there): what a
    guard hands a factorization that raises on such a value, so that the refusal is the guard's words and never that
    error (audit w1100a). x - x is 0 for every finite x and a NaN for the others."""
    var none = p.number(v, Float32(0))
    var itself = p.sub(v, v)
    lost = p.compare(RULE_NE, itself, none)
    return p.pick(lost, none, v)


def _guard(call: RuleCall, mut r: RuleBuild, kind: _Kind, state: Int, first: Int, labels: Bool, weighted: Bool, m: Int,
           d: Int, set_at: Int) raises:
    """The rule's condition on the numbers (module note THE GUARD), over the node's own inputs and the state's coef_ and
    intercept_, read once more by the guard's program. `set_at`: the input that is the penalty's strength, or -1."""
    var size = d + (1 if kind.intercept else 0)
    var weights = member_read(r.guard, call, state, String("coef_"), [1, d])
    var level = -1
    if kind.intercept:
        level = member_read(r.guard, call, state, String("intercept_"), [1, 1])
    ref q = r.guard
    var t = _terms(q, kind, weights, level, first, first + 1, labels, first + 2 if weighted else -1, m, set_at)
    var turned = q.transpose(t.design)
    var pull = q.matmul(turned, t.sr)
    var slope = _by_kappa(q, t, pull)                       # kappa F~^T (s r), (D, 1)
    var design_size = q.abs(t.design)
    var size_turned = q.transpose(design_size)
    var pull_size = q.abs(t.sr)
    var most = q.matmul(size_turned, pull_size)
    var terms = _by_kappa(q, t, most)                       # the sum of its terms' absolute values
    var whole = slope
    var pen = _penalty(q, kind, t, True)
    if pen >= 0:
        whole = q.add(slope, pen)
        var pen_size = q.abs(pen)
        terms = q.add(terms, pen_size)
    var allowed = q.scale(terms, _LOOSE)
    var least_term = q.number(allowed, _FLOOR)
    var bound = q.add(allowed, least_term)
    var left = q.abs(whole)
    var unsettled = q.compare(RULE_GT, left, bound)
    if t.active >= 0:
        unsettled = q.mul(unsettled, t.active)
        var one = q.number(t.active, Float32(1))
        var off = q.sub(one, t.active)
        var pressed = q.abs(slope)
        var edge = q.number(pressed, kind.l1 * (Float32(1) - _LOOSE))
        if t.strength >= 0:
            edge = q.mul(edge, t.strength)
        var near = q.compare(RULE_GE, pressed, edge)
        var at_edge = q.mul(near, off)
        unsettled = q.add(unsettled, at_edge)
    var a = _system(q, kind, t, size)
    _refuse_unsettled(r, unsettled, whole, a, size, m)


def _refuse_unsettled(mut r: RuleBuild, unsettled: Int, whole: Int, a: Int, size: Int, m: Int) raises:
    """The guard's one value and its words, for every fit of this module, from values of the guard's program: `unsettled`
    (1.0 where the condition does not hold), the condition itself `whole`, and the Hessian `a`, (size, size)."""
    ref q = r.guard
    # (audit w1100a) a value that left float32's range (exp of a large eta in a log link's slope) makes the Hessian or the
    # condition an infinity or a NaN: no comparison above holds for a NaN, and the library's svdvals raises on one. Such a
    # fit is refused in the guard's words: the places are found, and the factorization is given zeros there
    var lost_system = 0
    var held = _finite(q, a, lost_system)
    var lost_point = 0
    _ = _finite(q, whole, lost_point)
    var values = q.call(String("linalg.svdvals"), [held], rule_mark(String("a"), 0), [size])
    var largest = q.largest(values, [0])
    var least = q.scale(largest, RULE_EPS * Float32(max(m, size)))
    var singular = q.compare(RULE_LT, values, least)
    var none = q.number(values, Float32(0))
    var empty = q.compare(RULE_EQ, values, none)            # (a matrix of zeros: its largest value is 0 too)
    var worst_point = q.worst(unsettled)
    var worst_system = q.worst(singular)
    var worst_empty = q.worst(empty)
    var worst_lost = q.worst(lost_system)
    var worst_left = q.worst(lost_point)
    var partly = q.add(worst_point, worst_system)
    var mostly = q.add(partly, worst_empty)
    var nearly = q.add(mostly, worst_lost)
    var flagged = q.add(nearly, worst_left)
    r.refuse_if(flagged, String(_WORDS))


# ---------------------------------------------------------------- more than two classes (audit w1100b)


struct _Classes(Copyable, Movable):
    """The values of one program that the condition of a K-class logistic regression is written with (module note MORE THAN
    TWO CLASSES)."""
    var design: Int    # F~, (m, D)
    var w: Int         # coef_, (K, d)
    var chance: Int    # P = softmax(F W^T + b), (m, K)
    var s: Int         # the sample weights, (m, 1); -1: none
    var sr: Int        # s (P - T), (m, K)
    var resid: Int     # P - T
    var strength: Int  # `_Terms.strength`

    def __init__(out self):
        self.design = -1
        self.w = -1
        self.chance = -1
        self.s = -1
        self.sr = -1
        self.resid = -1
        self.strength = -1


def _indicators(mut p: RuleProgram, target: Int, classes: Int) raises -> Int:
    """T, (m, K): 1.0 where a row's label `target` (m, 1) is the k-th smallest of its values, which is classes_[k] (the
    fit sorts the labels it was given, and each of its classes has a row)."""
    var far = p.number(target, _FAR)
    var above = target
    var columns = List[Int]()
    for k in range(classes):  # small-loop(the classes, once per binding)
        if k > 0:
            # what is left: the labels past the last class found
            var past = p.compare(RULE_EQ, above, far)
            var hit = columns[k - 1]
            var gone = p.add(past, hit)
            above = p.pick(gone, far, above)
        var turned = p.scale(above, Float32(-1))
        var top = p.largest(turned, [0])
        var least = p.scale(top, Float32(-1))
        var column = p.compare(RULE_EQ, target, least)
        columns.append(column)
    return p.join(columns, 1)


def _class_terms(mut p: RuleProgram, kind: _Kind, weights: Int, level: Int, data: Int, goal: Int, goal_ids: Bool,
                 sample: Int, m: Int, classes: Int, setting: Int) raises -> _Classes:
    """The condition's values in program `p`, as `_terms`: `weights` coef_ (K, d), `level` intercept_ (1, K) or -1. One
    body for the backward and for the guard."""
    var t = _Classes()
    if setting >= 0:
        var one_value = p.reshape(setting, [1, 1])
        t.strength = p.reciprocal(one_value) if kind.inverse else one_value
    t.w = weights
    var turned = p.transpose(weights)
    var eta = p.matmul(data, turned)
    if level >= 0:
        eta = p.add(eta, level)
    t.chance = member_softmax(p, eta)
    var numbers = p.values(goal, goal_ids)
    var target = p.reshape(numbers, [m, 1])
    var hits = _indicators(p, target, classes)
    t.resid = p.sub(t.chance, hits)
    t.sr = t.resid
    if sample >= 0:
        t.s = p.reshape(sample, [m, 1])
        t.sr = p.mul(t.s, t.resid)
    t.design = data
    if kind.intercept:
        var ones = p.full([m, 1], Float32(1))
        t.design = p.join([data, ones], 1)
    return t^


def _class_system(mut p: RuleProgram, kind: _Kind, t: _Classes, m: Int, classes: Int, width: Int) raises -> Int:
    """The Hessian over theta laid out class by class, (K D, K D), with the gauge held (module note MORE THAN TWO CLASSES).
    Three products of matrices whatever K is."""
    var size = classes * width
    # sum_i s_i p_ik f_i f_i^T on the diagonal blocks
    var share = t.chance
    if t.s >= 0:
        share = p.mul(t.chance, t.s)
    var share_turned = p.transpose(share)
    var by_class = p.reshape(share_turned, [classes, m, 1])
    var rows = p.reshape(t.design, [1, m, width])
    var weighted = p.mul(by_class, rows)
    var turned = p.transpose(t.design)
    var columns = p.reshape(turned, [1, width, m])
    var blocks = p.matmul(columns, weighted)
    var spread = p.reshape(blocks, [classes, width, 1, width])
    var same_class = p.pattern(classes, RULE_EQ)
    var on_block = p.reshape(same_class, [classes, 1, classes, 1])
    var placed = p.mul(spread, on_block)
    var first = p.reshape(placed, [size, size])
    # less sum_i s_i (p_i x f_i)(p_i x f_i)^T
    var chances = p.reshape(t.chance, [m, classes, 1])
    var each_row = p.reshape(t.design, [m, 1, width])
    var outer = p.mul(chances, each_row)
    var flat = p.reshape(outer, [m, size])
    var scaled = flat
    if t.s >= 0:
        scaled = p.mul(flat, t.s)
    var flat_turned = p.transpose(flat)
    var second = p.matmul(flat_turned, scaled)
    var a = p.sub(first, second)
    if kind.lam != Float32(0):
        var eye = p.pattern(size, RULE_EQ)
        if kind.intercept:
            var penalised = p.full([classes, width - 1], Float32(1))
            var free = p.full([classes, 1], Float32(0))
            var marks = p.join([penalised, free], 1)
            var column = p.reshape(marks, [size, 1])
            eye = p.mul(eye, column)
        var ridge = p.scale(eye, kind.lam)
        if t.strength >= 0:
            ridge = p.mul(ridge, t.strength)
        a = p.add(a, ridge)
    # the gauge: (1 1^T / K) x I of the Hessian's own size, on the directions that move every class alike
    var sizes = p.abs(a)
    var worst = p.worst(sizes)
    var top = p.reshape(worst, [1, 1])
    var alike = p.full([classes, 1, classes, 1], Float32(1) / Float32(classes))
    var unit = p.pattern(width, RULE_EQ)
    var on_column = p.reshape(unit, [1, width, 1, width])
    var shared = p.mul(alike, on_column)
    var gauge = p.reshape(shared, [size, size])
    var held = p.mul(gauge, top)
    return p.add(a, held)


def _class_guard(call: RuleCall, mut r: RuleBuild, kind: _Kind, state: Int, first: Int, labels: Bool, weighted: Bool,
                 m: Int, d: Int, classes: Int, set_at: Int) raises:
    """`_guard` for more than two classes: the stationarity of every class's coefficients, and the Hessian."""
    var width = d + (1 if kind.intercept else 0)
    var weights = member_read(r.guard, call, state, String("coef_"), [classes, d])
    var level = -1
    if kind.intercept:
        level = member_read(r.guard, call, state, String("intercept_"), [1, classes])
    ref q = r.guard
    var t = _class_terms(q, kind, weights, level, first, first + 1, labels, first + 2 if weighted else -1, m, classes,
                         set_at)
    var sr_turned = q.transpose(t.sr)
    var whole = q.matmul(sr_turned, t.design)                 # (K, D)
    var sr_size = q.abs(sr_turned)
    var design_size = q.abs(t.design)
    var terms = q.matmul(sr_size, design_size)                # the sum of its terms' absolute values
    if kind.lam != Float32(0):
        var pen = q.scale(t.w, kind.lam)
        if t.strength >= 0:
            pen = q.mul(pen, t.strength)
        if kind.intercept:
            var none = q.full([classes, 1], Float32(0))
            pen = q.join([pen, none], 1)
        whole = q.add(whole, pen)
        var pen_size = q.abs(pen)
        terms = q.add(terms, pen_size)
    var allowed = q.scale(terms, _LOOSE)
    var least_term = q.number(allowed, _FLOOR)
    var bound = q.add(allowed, least_term)
    var left = q.abs(whole)
    var unsettled = q.compare(RULE_GT, left, bound)
    var a = _class_system(q, kind, t, m, classes, width)
    _refuse_unsettled(r, unsettled, whole, a, classes * width, m)


def _class_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, first: Int, labels: Bool, weighted: Bool, m: Int,
                d: Int, classes: Int, kind: _Kind, member: String, set_at: Int) raises -> Bool:
    """A LogisticRegression of `classes` > 2 classes through its fit (module note MORE THAN TWO CLASSES), the admission of
    `implicit_fit_rule` behind it; False: none for these settings."""
    if kind.l1 != Float32(0):
        return False  # (an L1 share: which coefficients are 0 is not told by the sum over the classes)
    var width = d + (1 if kind.intercept else 0)
    var size = classes * width
    var form = MemberLink()
    var n = 0
    if x >= 0:
        var link = String("identity")
        if member == "predict_proba":
            link = String("logistic")
        elif member == "predict_log_proba":
            link = String("log_logistic")
        elif member != "decision_function":
            return False
        if call.in_ids[x] or call.in_shapes[x].ndim != 2 or call.in_shapes[x].d[1] != d:
            return False
        n = call.in_shapes[x].d[0]
        form = member_link_of(call, link)
        if not form.served or form.targets != classes or call.out_shape.count() != n * classes:
            return False
    elif member == "coef_":
        if call.out_shape.count() != classes * d:
            return False
    elif member != "intercept_" or call.out_shape.count() != classes or not kind.intercept:
        return False
    # FORWARD: what the backward reads
    var weights = member_keep(r, call, state, String("coef_"), [classes, d])
    var level = -1
    if kind.intercept:
        level = member_keep(r, call, state, String("intercept_"), [1, classes])
    var data = r.keep_input(first)
    var goal = r.keep_input(first + 1)
    var sample = -1
    if weighted:
        sample = r.keep_input(first + 2)
    var setting = -1
    if set_at >= 0:
        setting = r.keep_input(set_at)
    var asked = -1
    var answer = -1
    if x >= 0:
        asked = r.keep_input(x)
        if form.reads_answer():
            answer = r.keep_answer()
    var g = r.gradient()
    var own = -1          # to a method's X
    var data_bar = -1     # to the fit's X
    var sample_bar = -1   # to the fit's sample_weight
    var set_bar = -1      # to C given as a tensor
    ref p = r.backward
    # the gradient of the loss in theta, (K, D)
    var w_bar = -1
    var b_bar = -1
    if x >= 0:
        var dz = member_link_pull(p, call, form, g, answer)
        var rows = p.reshape(dz, [n, classes])
        own = p.matmul(rows, weights)
        var rows_turned = p.transpose(rows)
        w_bar = p.matmul(rows_turned, asked)
        b_bar = p.sum(rows_turned, [1])
    elif member == "coef_":
        w_bar = p.reshape(g, [classes, d])
        b_bar = p.full([classes, 1], Float32(0))
    else:
        w_bar = p.full([classes, d], Float32(0))
        b_bar = p.reshape(g, [classes, 1])
    var theta_bar = w_bar
    if kind.intercept:
        theta_bar = p.join([w_bar, b_bar], 1)
    var t = _class_terms(p, kind, weights, level, data, goal, labels, sample, m, classes, setting)
    var a = _class_system(p, kind, t, m, classes, width)
    # ONE solve with the fit's own Hessian
    var column = p.reshape(theta_bar, [size, 1])
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var solved = p.call(String("linalg.solve"), [a, column], members, [size, 1])
    var u = p.reshape(solved, [classes, width])
    var u_w = p.narrow(u, 1, 0, d)
    var u_turned = p.transpose(u)
    var v = p.matmul(t.design, u_turned)                      # (m, K): how each row's scores enter
    # to the fit's X: -[ (s r) u_w + (s H v) W ], H v = p (v - p . v) a row
    var by_residual = p.matmul(t.sr, u_w)
    var leaned = p.mul(t.chance, v)
    var along = p.sum(leaned, [1])
    var common = p.mul(t.chance, along)
    var curved = p.sub(leaned, common)
    if t.s >= 0:
        curved = p.mul(curved, t.s)
    var by_eta = p.matmul(curved, weights)
    var moved = p.add(by_residual, by_eta)
    data_bar = p.scale(moved, Float32(-1))
    # to the sample weights: -r . v a row
    if weighted:
        var products = p.mul(t.resid, v)
        var each = p.sum(products, [1])
        var negated = p.scale(each, Float32(-1))
        sample_bar = p.reshape(negated, call.in_shapes[first + 2].dims())
    # to C: the condition's slope in s = 1 / C is the share times W, and dC takes -s^2 of the gradient of s
    if set_at >= 0 and kind.lam != Float32(0):
        var lean = p.scale(weights, kind.lam)
        var pressed = p.mul(u_w, lean)
        var by_row = p.sum(pressed, [1])
        var total = p.sum(by_row, [0])
        var squared = p.mul(t.strength, t.strength)
        var c_bar = p.mul(total, squared)
        set_bar = p.reshape(c_bar, call.in_shapes[set_at].dims())
    if x >= 0:
        r.give(x, own)
    r.give(first, data_bar)
    if not labels:
        r.give_zero(first + 1)  # (which class a row has does not move with a label's real value)
    if weighted:
        r.give(first + 2, sample_bar)
    if set_bar >= 0:
        r.give(set_at, set_bar)
    elif set_at >= 0:
        r.give_zero(set_at)  # (a fit without a penalty: no strength enters it)
    _class_guard(call, r, kind, state, first, labels, weighted, m, d, classes, set_at)
    return True


def _kernel_ridge(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, set_at: Int) raises -> Bool:
    """KernelRidge.predict through its fit (module note KERNEL RIDGE), for the kernels that have a derivative everywhere:
    linear, rbf, poly, sigmoid. The node's inputs: the state, X, (`set_at` >= 0: alpha given as a tensor,) then the fit's
    X and y. False: no rule for these settings (sample weights, a penalty a target, another kernel)."""
    var first = len(call.in_shapes) - 2
    if x < 0 or state < 0 or first != (3 if set_at >= 0 else 2) or call.output != 0 or call.complex:
        return False
    if call.in_ids[x] or call.in_ids[first] or call.in_ids[first + 1]:
        return False
    if call.in_shapes[x].ndim != 2 or call.in_shapes[first].ndim != 2:
        return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var m = call.in_shapes[first].d[0]
    if m < 1 or call.in_shapes[first].d[1] != d:
        return False
    var targets = call.in_shapes[first + 1].count() // m
    if targets < 1 or targets * m != call.in_shapes[first + 1].count() or call.out_shape.count() != n * targets:
        return False
    var at = call.at("alpha")
    if at >= 0 and len(call.values[at].numbers) > 0:
        return False  # (a penalty a target)
    var alpha = 1.0 if set_at >= 0 else call.real("alpha", 1.0)  # (a tensor: its value is the program's, `strength`)
    if not (alpha >= 0.0) or call.is_text("gamma") or (call.at("kernel") >= 0 and not call.is_text("kernel")):
        return False
    # (the kernel's numbers as the method's own rule reads them: autograd/member_rules_maps.mojo `_kernel`, link ridge)
    var kernel = PairKernel(call.text("kernel", String("linear")), call.real("gamma", 1.0 / Float64(d)),
                            call.real("coef0", 1.0), 3)
    if kernel.kind == "polynomial":
        kernel.kind = String("poly")
    var degree = call.real("degree", 3.0)
    if kernel.kind == "poly" and (degree < 1.0 or degree != Float64(Int(degree))):
        return False
    kernel.degree = Int(degree)
    if kernel.kind != "linear" and kernel.kind != "rbf" and kernel.kind != "poly" and kernel.kind != "sigmoid":
        return False
    var weights = member_keep(r, call, state, String("dual_coef_"), [m, targets])
    var data = r.keep_input(first)
    var asked = r.keep_input(x)
    var setting = -1
    if set_at >= 0:
        setting = r.keep_input(set_at)
    var g = r.gradient()
    var own = -1
    var data_bar = -1
    var goal_bar = -1
    var set_bar = -1
    ref p = r.backward
    var strength = -1
    if setting >= 0:
        strength = p.reshape(setting, [1, 1])
    var dz = p.reshape(g, [n, targets])
    var weights_turned = p.transpose(weights)
    var dk = p.matmul(dz, weights_turned)                    # the gradient of K(X, F), (n, m)
    var k_xf = pair_kernel_value(p, kernel, asked, data)
    own = pair_kernel_pull(p, kernel, dk, asked, data, k_xf)
    var k_fx = p.transpose(k_xf)
    var dual_bar = p.matmul(k_fx, dz)                        # the gradient of the dual coefficients, (m, targets)
    var k_ff = pair_kernel_value(p, kernel, data, data)
    var system = k_ff
    if alpha != 0.0:
        var eye = p.pattern(m, RULE_EQ)
        var ridge = p.scale(eye, Float32(alpha))
        if strength >= 0:
            ridge = p.mul(ridge, strength)
        system = p.add(k_ff, ridge)
    # ONE solve with the fit's own matrix K + alpha I (symmetric)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var u = p.call(String("linalg.solve"), [system, dual_bar], members, [m, targets])
    goal_bar = p.reshape(u, call.in_shapes[first + 1].dims())
    # to the fitted rows: through K(X, F), whose transpose is K(F, X), and through K(F, F), whose gradient is -u a^T, at
    # that gradient plus its transpose (a row of F is on both sides)
    var dk_turned = p.transpose(dk)
    var through_rows = pair_kernel_pull(p, kernel, dk_turned, data, asked, k_fx)
    var outer = p.matmul(u, weights_turned)
    var gram_bar = p.scale(outer, Float32(-1))
    var gram_turned = p.transpose(gram_bar)
    var both_sides = p.add(gram_bar, gram_turned)
    var through_gram = pair_kernel_pull(p, kernel, both_sides, data, data, k_ff)
    data_bar = p.add(through_rows, through_gram)
    if strength >= 0:
        # (K + alpha I) a = y: da = -(K + alpha I)^-1 a dalpha, so alpha's gradient is -sum(u * a)
        var shared = p.mul(u, weights)
        var over_rows = p.sum(shared, [0])
        var over_all = p.sum(over_rows, [1])
        var negated = p.scale(over_all, Float32(-1))
        set_bar = p.reshape(negated, call.in_shapes[set_at].dims())
    r.give(x, own)
    r.give(first, data_bar)
    r.give(first + 1, goal_bar)
    if set_bar >= 0:
        r.give(set_at, set_bar)
    # the guard: K + alpha I singular to float32 (repeated rows without a penalty)
    ref q = r.guard
    var q_gram = pair_kernel_value(q, kernel, first, first)
    var q_system = q_gram
    if alpha != 0.0:
        var q_eye = q.pattern(m, RULE_EQ)
        var q_ridge = q.scale(q_eye, Float32(alpha))
        if set_at >= 0:
            var q_strength = q.reshape(set_at, [1, 1])
            q_ridge = q.mul(q_ridge, q_strength)
        q_system = q.add(q_gram, q_ridge)
    var lost = 0  # (audit w1100a: a kernel value past float32's range is refused in the guard's words, `_finite`)
    var q_held = _finite(q, q_system, lost)
    var values = q.call(String("linalg.svdvals"), [q_held], rule_mark(String("a"), 0), [m])
    var largest = q.largest(values, [0])
    var least = q.scale(largest, RULE_EPS * Float32(m))
    var singular = q.compare(RULE_LT, values, least)
    var none = q.number(values, Float32(0))
    var empty = q.compare(RULE_EQ, values, none)
    var either = q.add(singular, empty)
    var worst_system = q.worst(either)
    var worst_lost = q.worst(lost)
    var flag = q.add(worst_system, worst_lost)
    r.refuse_if(flag, String("the fitted rows' kernel matrix with its penalty is singular to float32's precision (repeated ")
                + "rows without a penalty) or holds a value past float32's range, where the dual coefficients are not "
                + "determined")
    return True


# ---------------------------------------------------------------- support vector machines (audit w1100b)


struct _Machine(Copyable, Movable):
    """What the rule and its guard both read of a fitted machine: values of one program (module note SUPPORT VECTORS)."""
    var rows: Int      # S, the support rows, scaled as the kernel takes its first argument, (s, d)
    var marks: Int     # and as it takes its second
    var beta: Int      # dual_coef_, (1, s)
    var free: Int      # 1.0 where 0 < |beta| < C, (s, 1)
    var gram: Int      # K(S, S)
    var system: Int    # the bordered system, (s + 1, s + 1)
    var picked: Int    # 1.0 where a training row (a row) is a support row (a column), (m, s)

    def __init__(out self):
        self.rows = -1
        self.marks = -1
        self.beta = -1
        self.free = -1
        self.gram = -1
        self.system = -1
        self.picked = -1


def _machine_of(mut p: RuleProgram, kernel: PairKernel, support: Int, beta: Int, places: Int, by: Int, cost: Float32,
                s: Int, m: Int) raises -> _Machine:
    """The bordered system of the free support vectors from values of program `p`: support_vectors_ (s, d), dual_coef_
    (1, s), support_ as numbers (1, s) and the factor of gamma (-1: the linear kernel). One body for the backward and for
    the guard."""
    var t = _Machine()
    t.beta = beta
    t.rows = support if by < 0 else p.mul(support, by)
    t.marks = t.rows if kernel.kind == "rbf" else support
    var size = p.abs(beta)
    var most = p.number(size, cost * (Float32(1) - _HELD))
    var inside = p.compare(RULE_LT, size, most)
    t.free = p.reshape(inside, [s, 1])
    t.gram = pair_kernel_value(p, kernel, t.rows, t.marks)
    var free_row = p.transpose(t.free)
    var both = p.matmul(t.free, free_row)
    var block = p.mul(t.gram, both)
    var one = p.number(t.free, Float32(1))
    var held = p.sub(one, t.free)
    var unit = p.pattern(s, RULE_EQ)
    var kept = p.mul(unit, held)
    var a = p.add(block, kept)
    var top = p.join([a, t.free], 1)
    var corner = p.full([1, 1], Float32(0))
    var bottom = p.join([free_row, corner], 1)
    t.system = p.join([top, bottom], 0)
    # row i of the training data is support row j where support_[j] = i: the places counted from 1
    var ones = p.full([m, 1], Float32(1))
    var shape = p.shapes[ones]
    var counted = p.node(MR_CUMSUM, [ones], [0, 0, 0], List[Float32](), shape)
    var first = p.number(places, Float32(1))
    var from_one = p.add(places, first)
    t.picked = p.compare(RULE_EQ, counted, from_one)
    return t^


def _machine_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, regression: Bool) raises -> Bool:
    """SVC.decision_function (two classes) and SVR.predict through their fit (module note SUPPORT VECTORS). The node's
    inputs: the state, X, then the fit's X and its labels or targets. False: no rule for these settings."""
    var first = len(call.in_shapes) - 2
    var s = call.whole("#support_vectors_", 0)
    if x < 0 or state < 0 or first != 2 or call.output != 0 or call.complex or s < 1:
        return False
    if call.in_ids[x] or call.in_ids[first] or call.in_ids[first + 1] == regression:
        return False
    if call.in_shapes[x].ndim != 2 or call.in_shapes[first].ndim != 2:
        return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var m = call.in_shapes[first].d[0]
    if call.in_shapes[first].d[1] != d or call.in_shapes[first + 1].count() != m or call.out_shape.count() != n:
        return False
    if call.at("class_weight") >= 0 or (call.at("kernel") >= 0 and not call.is_text("kernel")):
        return False
    var kernel = PairKernel(call.text("kernel", String("rbf")), 1.0, call.real("coef0", 0.0), 3)
    if kernel.kind == "polynomial":
        kernel.kind = String("poly")
    var degree = call.real("degree", 3.0)
    if kernel.kind == "poly" and (degree < 1.0 or degree != Float64(Int(degree))):
        return False
    kernel.degree = Int(degree)
    if kernel.kind != "linear" and kernel.kind != "rbf" and kernel.kind != "poly" and kernel.kind != "sigmoid":
        return False
    var scaled = kernel.kind != "linear"
    if scaled and (call.at("gamma") < 0 or (call.is_text("gamma") and call.text("gamma", String("scale")) != "auto")):
        return False  # (gamma='scale' is a number of the fitted rows' variance: the kernel itself moves with them)
    var cost = Float32(call.real("C", 1.0))
    if not (cost > Float32(0)):
        return False
    # FORWARD: what the backward reads
    var support = member_keep(r, call, state, String("support_vectors_"), [s, d])
    var beta = member_keep(r, call, state, String("dual_coef_"), [1, s])
    var places_read = member_whole(r.forward, call, state, String("support_"), [1, s])
    var places = member_kept(r, places_read)
    var by = -1
    if scaled:
        # (autograd/member_rules_maps.mojo `_kernel`: K(x, s; g) is K at g = 1 of x sqrt(g) and s sqrt(g), or of x g and s)
        var gamma = member_read(r.forward, call, state, String("_gamma"), [1, 1])
        var factor = r.forward.sqrt(gamma) if kernel.kind == "rbf" else gamma
        by = member_kept(r, factor)
    var asked = r.keep_input(x)
    var g = r.gradient()
    var own = -1
    var data_bar = -1
    var goal_bar = -1
    ref p = r.backward
    var t = _machine_of(p, kernel, support, beta, places, by, cost, s, m)
    var dz = p.reshape(g, [n, 1])
    var dk = p.matmul(dz, beta)                              # the gradient of K(X, S), (n, s)
    var points = asked if by < 0 else p.mul(asked, by)
    var own_pull = pair_kernel_pull(p, kernel, dk, points, t.marks, -1)
    own = own_pull if by < 0 else p.mul(own_pull, by)
    var asked_marks = points if kernel.kind == "rbf" else asked
    var k_sx = pair_kernel_value(p, kernel, t.rows, asked_marks)
    var beta_bar = p.matmul(k_sx, dz)                        # the gradient of the dual coefficients, (s, 1)
    var free_bar = p.mul(beta_bar, t.free)
    var level_bar = p.sum(dz, [0])                           # and of the intercept
    var right = p.join([free_bar, level_bar], 0)
    # ONE solve with the bordered system (symmetric)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var solved = p.call(String("linalg.solve"), [t.system, right], members, [s + 1, 1])
    var u = p.narrow(solved, 0, 0, s)                        # 0 at a support vector on its bound
    var dk_turned = p.transpose(dk)
    var through_rows = pair_kernel_pull(p, kernel, dk_turned, t.rows, asked_marks, k_sx)
    var outer = p.matmul(u, beta)
    var gram_bar = p.scale(outer, Float32(-1))
    var gram_turned = p.transpose(gram_bar)
    var both_sides = p.add(gram_bar, gram_turned)
    var through_gram = pair_kernel_pull(p, kernel, both_sides, t.rows, t.marks, t.gram)
    var support_bar = p.add(through_rows, through_gram)
    if by >= 0:
        support_bar = p.mul(support_bar, by)
    data_bar = p.matmul(t.picked, support_bar)
    if regression:
        var each = p.matmul(t.picked, u)
        goal_bar = p.reshape(each, call.in_shapes[first + 1].dims())
    r.give(x, own)
    r.give(first, data_bar)
    if goal_bar >= 0:
        r.give(first + 1, goal_bar)
    _machine_guard(call, r, kernel, state, first, regression, cost, s, m, d)
    return True


def _machine_guard(call: RuleCall, mut r: RuleBuild, kernel: PairKernel, state: Int, first: Int, regression: Bool,
                   cost: Float32, s: Int, m: Int, d: Int) raises:
    """The rule's condition on the numbers (module note SUPPORT VECTORS): every free support vector on its margin, clear of 0
    and of C, no other row on it, and the bordered system not singular."""
    var support = member_read(r.guard, call, state, String("support_vectors_"), [s, d])
    var beta = member_read(r.guard, call, state, String("dual_coef_"), [1, s])
    var places = member_whole(r.guard, call, state, String("support_"), [1, s])
    var level = member_read(r.guard, call, state, String("intercept_"), [1, 1])
    var by = -1
    if kernel.kind != "linear":
        var gamma = member_read(r.guard, call, state, String("_gamma"), [1, 1])
        by = r.guard.sqrt(gamma) if kernel.kind == "rbf" else gamma
    ref q = r.guard
    var t = _machine_of(q, kernel, support, beta, places, by, cost, s, m)
    var rows = first if by < 0 else q.mul(first, by)
    var k_rows = pair_kernel_value(q, kernel, rows, t.marks)
    var beta_column = q.transpose(beta)
    var expansion = q.matmul(k_rows, beta_column)
    var scores = q.add(expansion, level)                     # f at the training rows, (m, 1)
    var gap = -1                                             # how far each row lies from its margin
    if regression:
        var target = q.reshape(first + 1, [m, 1])
        var left = q.sub(scores, target)
        var length = q.abs(left)
        var tube = q.number(length, Float32(call.real("epsilon", 0.1)))
        var beside = q.sub(length, tube)
        gap = q.abs(beside)
    else:
        var numbers = q.values(first + 1, True)
        var target = q.reshape(numbers, [m, 1])
        var top = q.largest(target, [0])
        var hit = q.compare(RULE_EQ, target, top)            # 1 at classes_[1], whose side is the positive one
        var twice = q.scale(hit, Float32(2))
        var one = q.number(twice, Float32(1))
        var side = q.sub(twice, one)
        var left = q.sub(scores, side)
        gap = q.abs(left)
    var on_margin = q.matmul(t.picked, t.free)               # 1 at a free support vector's row
    var one = q.number(on_margin, Float32(1))
    var others = q.sub(one, on_margin)
    var tolerance = Float32(call.real("tol", 1.0e-3))
    var far = q.number(gap, tolerance * Float32(10))
    var near = q.number(gap, tolerance * Float32(2))
    var astray = q.compare(RULE_GT, gap, far)
    var off_margin = q.mul(astray, on_margin)
    var close = q.compare(RULE_LT, gap, near)
    var at_edge = q.mul(close, others)
    var unsettled = q.add(off_margin, at_edge)
    var size = q.abs(beta)
    var least = q.number(size, cost * _HELD)
    var faint = q.compare(RULE_LT, size, least)              # a support vector whose coefficient is 0 to the last digits
    var worst_faint = q.worst(faint)
    var flags = q.add(unsettled, worst_faint)
    _refuse_unsettled(r, flags, scores, t.system, s + 1, s + 1)
    r.guard_text = String(_MARGIN_WORDS)


def implicit_fit_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, given: Int) raises -> Bool:
    """The rule of method or attribute `call.name` through its state's fit (module note); False: none for these
    settings. `x` < 0: an attribute. The node's inputs: the state, a method's X, then the fit's X, y and (`given`
    MEMBER_FIT_XYW, MEMBER_FIT_XLW) sample_weight."""
    var row = String("")
    if rule_row(IMPLICIT_FITS, _class_of(call.name), row) < 0:
        return False
    var columns = rule_cut(row, ord("|"))
    var loss = columns[1].copy()
    if loss == "margin" or loss == "tube":  # (audit w1100b; C given as a tensor has no rule: `implicit_fit_serves`)
        return _machine_rule(call, r, x, state, loss == "tube")
    if loss == "process":  # lane w1106d: the kernel's fitted numbers move with the data (member_rules_process.mojo)
        return process_fit_rule(call, r, x, state)
    # THE STRENGTH GIVEN AS A TENSOR (module note THE REGULARISATION): the one setting this rule reads, C or alpha, by
    # its mark "@set:<name>", whose number is its place among the tensors behind the node's own inputs
    var base = given
    var set_at = -1
    if given >= MEMBER_FIT_SET:
        base = given - MEMBER_FIT_SET
        var marks = 0
        for j in range(len(call.keys)):  # small-loop(the node's named values)
            if call.keys[j].startswith("@set:"):
                marks += 1
        var mark = call.at("@set:C") if loss == "logistic" else call.at("@set:alpha")
        if marks != 1 or mark < 0:
            return False  # (another setting given as a tensor: no rule reads it, and its refusal names it)
        set_at = (2 if x >= 0 else 1) + Int(call.values[mark].number)
        if set_at >= len(call.in_shapes) or call.in_ids[set_at] or call.in_shapes[set_at].count() != 1:
            return False
    var behind = 1 if set_at >= 0 else 0
    if loss == "kernel":
        return _kernel_ridge(call, r, x, state, set_at)
    var member = _member_of(call.name)
    var labels = base == MEMBER_FIT_XL or base == MEMBER_FIT_XLW
    var weighted = base == MEMBER_FIT_XYW or base == MEMBER_FIT_XLW
    var first = len(call.in_shapes) - (3 if weighted else 2)
    if first != (2 if x >= 0 else 1) + behind or state < 0 or call.output != 0 or call.complex:
        return False
    if call.in_ids[first] or call.in_shapes[first].ndim != 2 or call.in_ids[first + 1] != labels:
        return False
    var m = call.in_shapes[first].d[0]
    var d = call.in_shapes[first].d[1]
    if m < 1 or d < 1 or call.in_shapes[first + 1].count() != m:
        return False  # (several targets: a matrix of coefficients, whose system this rule does not write)
    if weighted and (call.in_ids[first + 2] or call.in_shapes[first + 2].count() != m):
        return False
    var kind = _Kind()
    kind.by_tensor = set_at >= 0
    if not _kind_of(call, loss, labels, kind):
        return False
    if loss == "logistic":
        # (audit w1100b) the classes, read off the answer's shape: a row a class of coef_, a value a class of intercept_, a
        # column a class of a method's answer; two classes have one row and one score
        var classes = 0
        if member == "intercept_":
            classes = call.out_shape.count()
        elif call.out_shape.ndim == 2:
            classes = call.out_shape.d[0] if member == "coef_" else call.out_shape.d[1]
        if classes > 2:
            return _class_rule(call, r, x, state, first, labels, weighted, m, d, classes, kind, member, set_at)
    var size = d + (1 if kind.intercept else 0)
    # what the node answers: a method's link, or the attribute itself
    var of_coef = member == "coef_"
    var of_level = member == "intercept_"
    var form = MemberLink()
    var n = 0
    if x >= 0:
        var link = String("identity")
        if member == "predict_proba":
            link = String("logistic")
        elif member == "predict_log_proba":
            link = String("log_logistic")
        elif member == "predict" and (loss == "poisson" or loss == "gamma"):
            link = String("exp")
        elif member == "predict" and loss == "tweedie":
            link = String("tweedie")
        if (link == "logistic" or link == "log_logistic" or member == "decision_function") != (loss == "logistic"):
            return False  # (a classifier's methods on a classifier, a regression's predict on a regression)
        if call.in_ids[x] or call.in_shapes[x].ndim != 2 or call.in_shapes[x].d[1] != d:
            return False
        n = call.in_shapes[x].d[0]
        form = member_link_of(call, link)
        if not form.served or form.targets != 1 or call.out_shape.count() != n * form.k:
            return False
    elif of_coef:
        if call.out_shape.count() != d:
            return False
    elif of_level:
        if call.out_shape.count() != 1 or not kind.intercept:
            return False
    else:
        return False
    # FORWARD: what the backward reads
    var weights = member_keep(r, call, state, String("coef_"), [1, d])
    var level = -1
    if kind.intercept:
        level = member_keep(r, call, state, String("intercept_"), [1, 1])
    var data = r.keep_input(first)
    var goal = r.keep_input(first + 1)
    var sample = -1
    if weighted:
        sample = r.keep_input(first + 2)
    var setting = -1
    if set_at >= 0:
        setting = r.keep_input(set_at)
    var asked = -1
    var answer = -1
    if x >= 0:
        asked = r.keep_input(x)
        if form.reads_answer():
            answer = r.keep_answer()
    var g = r.gradient()
    # (every value below is made through `p`; the gradients are handed to `r` after its last use)
    var own = -1          # to a method's X
    var data_bar = -1     # to the fit's X
    var goal_bar = -1     # to the fit's y
    var sample_bar = -1   # to the fit's sample_weight
    var set_bar = -1      # to the penalty's strength given as a tensor
    ref p = r.backward
    # T, the gradient of the loss in theta, (D, 1)
    var w_bar = -1
    var b_bar = -1
    if x >= 0:
        var dz = member_link_pull(p, call, form, g, answer)
        var rows = p.reshape(dz, [n, 1])
        own = p.matmul(rows, weights)
        var asked_turned = p.transpose(asked)
        w_bar = p.matmul(asked_turned, rows)
        b_bar = p.sum(rows, [0])
    elif of_coef:
        w_bar = p.reshape(g, [d, 1])
        b_bar = p.full([1, 1], Float32(0))
    else:
        w_bar = p.full([d, 1], Float32(0))
        b_bar = p.reshape(g, [1, 1])
    var theta_bar = w_bar
    if kind.intercept:
        theta_bar = p.join([w_bar, b_bar], 0)
    var t = _terms(p, kind, weights, level, data, goal, labels, sample, m, setting)
    if t.active >= 0:
        theta_bar = p.mul(theta_bar, t.active)
    var a = _system(p, kind, t, size)
    # ONE solve with the fit's own Hessian (symmetric: its transpose is itself)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var u = p.call(String("linalg.solve"), [a, theta_bar], members, [size, 1])
    var u_w = p.narrow(u, 0, 0, d)
    var v = p.matmul(t.design, u)
    # to the fit's X: -kappa [(s r) u_w^T + (s h v) w^T]
    var u_row = p.transpose(u_w)
    var by_residual = p.matmul(t.sr, u_row)
    var curved = v
    if t.sh >= 0:
        curved = p.mul(t.sh, v)
    var by_eta = p.matmul(curved, weights)
    var moved = p.add(by_residual, by_eta)
    var scaled = _by_kappa(p, t, moved)
    data_bar = p.scale(scaled, Float32(-1))
    # to y: -kappa s c v (labels: integer words, no gradient; the two real values of a classifier's y: constant)
    if not labels and kind.link != _LOGIT:
        var through = v
        if t.c >= 0:
            var by_c = p.mul(t.c, v)
            through = p.scale(by_c, Float32(-1))
        if t.s >= 0:
            through = p.mul(t.s, through)
        var goal_part = _by_kappa(p, t, through)
        goal_bar = p.reshape(goal_part, call.in_shapes[first + 1].dims())
    # to the sample weights: -kappa (r v - q . u)
    if weighted:
        var each = p.mul(t.resid, v)
        if kind.mean_scale:
            var turned = p.transpose(t.design)
            var pull = p.matmul(turned, t.sr)
            var slope = _by_kappa(p, t, pull)
            var slope_row = p.transpose(slope)
            var shared = p.matmul(slope_row, u)
            each = p.sub(each, shared)
        var sample_part = _by_kappa(p, t, each)
        var negated = p.scale(sample_part, Float32(-1))
        sample_bar = p.reshape(negated, call.in_shapes[first + 2].dims())
    # to the strength s (alpha, or 1 / C): dg/ds = (the shares' sum) P theta + ... sign(w), so its gradient is -u . that;
    # for C, s = 1 / C and dC takes -s^2 of it. u is 0 off the active set, where sign(w) is 0 too
    if set_at >= 0:
        var slope_in = _penalty(p, kind, t, False)
        if slope_in >= 0:
            var u_all = p.transpose(u)
            var pressed = p.matmul(u_all, slope_in)
            var strength_bar = p.scale(pressed, Float32(-1))
            if kind.inverse:
                var squared = p.mul(t.strength, t.strength)
                var through = p.mul(strength_bar, squared)
                strength_bar = p.scale(through, Float32(-1))
            set_bar = p.reshape(strength_bar, call.in_shapes[set_at].dims())
    if x >= 0:
        r.give(x, own)
    r.give(first, data_bar)
    if goal_bar >= 0:
        r.give(first + 1, goal_bar)
    elif not labels:
        r.give_zero(first + 1)  # (a classifier's y given as real values: which class a row has does not move with them)
    if weighted:
        r.give(first + 2, sample_bar)
    if set_bar >= 0:
        r.give(set_at, set_bar)
    elif set_at >= 0:
        r.give_zero(set_at)  # (a fit without a penalty: no strength enters it)
    _guard(call, r, kind, state, first, labels, weighted, m, d, set_at)
    return True
