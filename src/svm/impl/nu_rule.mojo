# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What the nu problems (NU_SVC, NU_SVR) change in the one SMO body, for the device solver and the host column alike
(lane w732).

Reference: scikit-learn 1.9.1's libsvm (`sklearn/svm/src/libsvm/svm.cpp`): `solve_nu_svc`, `solve_nu_svr`,
`Solver_NU::select_working_set`, `Solver_NU::calculate_rho`, `check_parameter` (cuML has no NU arm).

The dual gains one equality, e'alpha = constant, beside y'alpha = 0, so a step moves two rows of the SAME sign of y:

  * the start holds the constant: `nu_svc_start` / `nu_svr_start`, libsvm's running total along the rows;
  * the working pair is chosen per sign of y, the wider of the two gaps stops the solve
    (`smoblocksolve.mojo` NU, `workingset.mojo` / `fast_ws_select.mojo` NU; host: `smo_oracle.mojo`);
  * two levels, one per sign, replace the one intercept (`Results.nu_level`, `nu_margin`, `nu_bias`): their half sum is
    -b, and their half difference is the margin NU_SVC divides its coefficients and b by (NU_SVR's is minus its tube).

`f` is this solver's y_i * grad_i: libsvm's G is f for y = +1 and -f for y = -1, so its r1 is the level of the +1
rows and its r2 minus the level of the -1 rows.
"""
from std.math import isfinite

from checks.numerics import ftz

#: scikit-learn 1.9.1 BaseLibSVM.fit's words for a libsvm result with an infinite or NaN coefficient or intercept.
comptime NU_NOT_FINITE = "ValueError: The dual coefficients or intercepts are not finite. The input data may contain large values and need to be preprocessed."
#: libsvm check_parameter's words.
comptime NU_INFEASIBLE = "ValueError: specified nu is infeasible"
comptime NU_NO_WEIGHT = "ValueError: Invalid input - all samples have zero or negative weights."


def nu_fold_undefined(refusal: String) -> Bool:
    """Whether a solve's refusal is one libsvm does not test for inside Platt's folds (`svm_binary_svc_probability`
    trains them without `check_parameter`): a class of the fold too small for nu, or levels without a finite margin.
    libsvm's machine then has an infinite r, zero coefficients and a NaN rho, so every held-out decision is NaN."""
    return NU_INFEASIBLE in refusal or NU_NOT_FINITE in refusal


struct NuStart(Copyable, Movable):
    """The start of a nu problem: `alpha`, one word per row (NU_SVR reads it for both halves), and NU_SVC's nonzero
    signed words y_i * alpha_i (`delta`) with their rows (`rows`, ascending), whose kernel fold is the start's
    gradient (NU_SVR's two halves cancel: both lists stay empty)."""
    var alpha: List[Float32]
    var rows: List[Int32]
    var delta: List[Float32]

    def __init__(out self):
        self.alpha = List[Float32]()
        self.rows = List[Int32]()
        self.delta = List[Float32]()


def nu_svc_start(labels: List[Float32], positive: Float32, bounds: List[Float32], nu: Float64) raises -> NuStart:
    """`solve_nu_svc`'s start after `check_parameter`'s test: the constant of each class is nu * (sum of the bounds)
    / 2, given to the class's rows in row order, each up to its bound (`bounds`: the sample weights; empty is 1 each).
    A pair whose smaller class cannot hold it is refused.

    Serial by nature (a running total along the rows), once per solve over the host labels and bounds the entry
    already holds; the totals are float64 and take away the float32 word stored."""
    var n = len(labels)
    var weighted = len(bounds) != 0
    var total_pos = 0.0
    var total_neg = 0.0
    for i in range(n):  # serial by nature: the class totals the running totals below start from
        var w = Float64(bounds[i]) if weighted else 1.0
        if labels[i] == positive:
            total_pos += w
        else:
            total_neg += w
    if total_pos + total_neg == 0.0:
        raise Error(NU_NO_WEIGHT)
    var half = nu * (total_pos + total_neg) / 2.0
    if half > min(total_pos, total_neg):
        raise Error(NU_INFEASIBLE)
    var start = NuStart()
    start.alpha = List[Float32](length=n, fill=Float32(0.0))
    var left_pos = half
    var left_neg = half
    for i in range(n):  # serial by nature: a running total per class
        var up = labels[i] == positive
        var word = _start_word(Float32(1.0) if not weighted else bounds[i], left_pos if up else left_neg)
        if word > Float32(0.0):
            start.alpha[i] = word
            start.rows.append(Int32(i))
            if up:
                left_pos -= Float64(word)
                start.delta.append(word)
            else:
                left_neg -= Float64(word)
                start.delta.append(-word)
    return start^


def nu_svr_start(n: Int, c: Float32, bounds: List[Float32], nu: Float64) raises -> NuStart:
    """`solve_nu_svr`'s start: nu * (sum of the bounds) / 2 given to the rows in row order, each up to its bound, the
    same word in both halves (`bounds`: C * sample_weight; empty is C each). Serial by nature, as `nu_svc_start`."""
    var weighted = len(bounds) != 0
    var total = Float64(c) * Float64(n)
    if weighted:
        total = 0.0
        for i in range(n):  # serial by nature: the total the running total below starts from
            total += Float64(bounds[i])
    if total == 0.0:
        raise Error(NU_NO_WEIGHT)
    var left = nu * total / 2.0
    var start = NuStart()
    start.alpha = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # serial by nature: a running total
        var word = _start_word(bounds[i] if weighted else c, left)
        if word > Float32(0.0):
            start.alpha[i] = word
            left -= Float64(word)
    return start^


@always_inline
def _start_word(bound: Float32, left: Float64) -> Float32:
    """min(bound, left) in float32; a subnormal or negative rest is 0."""
    if Float64(bound) <= left:
        return bound
    return ftz(Float32(left)) if left > 0.0 else Float32(0.0)


@always_inline
def nu_in_class(y: Float32, positive: Bool) -> Bool:
    """Whether a row's sign of y is the one a selection reads. The one body of the device kernels and the host."""
    return y > Float32(0.0) if positive else y < Float32(0.0)


def nu_bias(level_pos: Float32, level_neg: Float32) -> Float32:
    """-rho = -(r1 - r2) / 2: minus the mean of the two levels."""
    return ftz(-ftz(level_pos + level_neg) / Float32(2.0))


def nu_scaled_bias(bias: Float32, margin: Float32) raises -> Float32:
    """`si->rho /= r` of `solve_nu_svc`, refused when it leaves float32."""
    var scaled = ftz(bias / margin)
    if not isfinite(scaled):
        raise Error(NU_NOT_FINITE)
    return scaled


def nu_margin(level_pos: Float32, level_neg: Float32) raises -> Float32:
    """`si->r` = (r1 + r2) / 2: half the distance of the two levels, the divisor of NU_SVC's coefficients and
    intercept. Zero (the two classes coincide) or not finite (a class with every row at its bound has no upper
    level) is refused in scikit-learn's words for the coefficients libsvm's division gives there."""
    var r = ftz(ftz(level_pos - level_neg) / Float32(2.0))
    if r == Float32(0.0) or not isfinite(r):
        raise Error(NU_NOT_FINITE)
    return r
