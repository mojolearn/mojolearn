# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What every model of the mixed-models family shares (lane nf-mixed, 2026-12-01): the group layout, the fixed
fold over groups, the pinned arithmetic, the mean and variance bodies of the three families and the small dense
linear algebra.

ARITHMETIC. Float64 on the host column (the family has no device implementation; its door refuses `device="gpu"`
by name). Every product that feeds a sum is `identical_mul64` (never fused into the add), exponentials and
logarithms are the portable `identical_exp64` / `identical_log64` (one arithmetic of IEEE operations, not the
platform's libm), divisions and square roots are IEEE (correctly rounded). A NaN that reaches an output is the one
quiet NaN word (`mm_canon_nan`).

THE ORDER (the hazards table's rows of this family).
  * Rows: a group's rows are taken in the order (group code, time, input row) when a time is given, else (group
    code, input row): `mm_layout` is a stable placement over the codes in that order, integer work only.
  * Inside a group every sum runs over the group's rows in that order, and over coefficients in ascending index.
  * Across groups: groups are cut into leaves of MM_LEAF_GROUPS consecutive groups (a constant, never the core
    count); each leaf folds its groups in ascending order into its own partial (one task owns whole leaves), then
    the leaf partials are folded by the fixed pairwise tree `mm_tree_fold` (stride 1, 2, 4, ...). The words do not
    depend on the core count or on which task ran a leaf.
  * Sums over rows that do not go through groups (the Poisson log-factorial constant) use leaves of MM_ROW_CHUNK
    rows and the same tree.

No Python, no module state.
"""
from std.math import sqrt
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_sort64 import host_sort_ids64
from checks.numerics import identical_mul64, identical_exp64, identical_log64
from core.tails64 import normal_sf2, log_gamma
from bindings.normal_dist_helpers_run import normal_inv_cdf64

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime IP = MutPointer[Int, MutUntrackedOrigin]
comptime I32P = MutPointer[Int32, MutUntrackedOrigin]

#: the distribution families (canonical links only: identity, logit, log)
comptime MM_FAMILY_GAUSSIAN = 0
comptime MM_FAMILY_BINOMIAL = 1
comptime MM_FAMILY_POISSON = 2

#: groups per fold leaf, and rows per leaf of a row sum: constants, so the rounding is one order on every machine
comptime MM_LEAF_GROUPS = 32
comptime MM_ROW_CHUNK = 4096

#: PINNED: the binomial linear predictor is clamped to [-MM_ETA_CAP, MM_ETA_CAP] before the inverse logit (the
#: variance mu (1 - mu) stays a positive word, about 9e-14 at the cap), and the Poisson one to at most
#: MM_POISSON_ETA_CAP before exp (the mean stays finite). A clamped row is a pinned decision made on its own word.
comptime MM_ETA_CAP = 30.0
comptime MM_POISSON_ETA_CAP = 700.0

comptime MM_LOG_2PI = 1.8378770664093454836
comptime MM_TWO_PI = 6.283185307179586477
comptime MM_NAN_WORD = UInt64(0x7FF8000000000000)
comptime MM_INF_WORD = UInt64(0x7FF0000000000000)


@always_inline
def mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


@always_inline
def expd(x: Float64) -> Float64:
    return identical_exp64(x)


@always_inline
def logd(x: Float64) -> Float64:
    return identical_log64(x)


@always_inline
def mm_nan() -> Float64:
    return bitcast[DType.float64](MM_NAN_WORD)


@always_inline
def mm_inf() -> Float64:
    return bitcast[DType.float64](MM_INF_WORD)


@always_inline
def mm_canon_nan(x: Float64) -> Float64:
    """x, or the one quiet NaN word when x is NaN (the hardware's NaN of an invalid operation differs by machine)."""
    if x != x:
        return mm_nan()
    return x


@always_inline
def sqrtd(x: Float64) -> Float64:
    """The IEEE square root; a negative or NaN x gives the one NaN word."""
    if not (x >= 0.0):
        return mm_nan()
    return sqrt(x)


@always_inline
def mm_tasks(units: Int, work: Int) -> Int:
    """The task count of a split of `units` independent units (each unit's words are its own: the count moves no
    bit)."""
    var t = host_predict_task_count_work(units, work)
    return t if t > 1 else 1


@always_inline
def mm_ptr(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def mm_iptr(values: List[Int]) -> IP:
    return IP(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def mm_dot(a: F64P, aat: Int, b: F64P, bat: Int, n: Int) -> Float64:
    """sum_k a[aat + k] b[bat + k], k ascending."""
    var s = 0.0
    for k in range(n):  # small-loop(coefficients)
        s += mul(a[aat + k], b[bat + k])
    return s


# ---------------------------------------------------------------- the three families (one body each)


@always_inline
def mm_mean_body(family: Int, eta: Float64) -> Float64:
    """The inverse canonical link: identity, logistic, exp (clamped as MM_ETA_CAP / MM_POISSON_ETA_CAP state)."""
    if family == MM_FAMILY_BINOMIAL:
        var e = eta
        if e > MM_ETA_CAP:
            e = MM_ETA_CAP
        if e < -MM_ETA_CAP:
            e = -MM_ETA_CAP
        return 1.0 / (1.0 + expd(-e))
    if family == MM_FAMILY_POISSON:
        var e = eta
        if e > MM_POISSON_ETA_CAP:
            e = MM_POISSON_ETA_CAP
        return expd(e)
    return eta


@always_inline
def mm_variance_body(family: Int, mu: Float64) -> Float64:
    """The variance function: 1, mu (1 - mu), mu (with the canonical link it is also d mu / d eta)."""
    if family == MM_FAMILY_BINOMIAL:
        return mul(mu, 1.0 - mu)
    if family == MM_FAMILY_POISSON:
        return mu
    return 1.0


@always_inline
def mm_negll_body(family: Int, y: Float64, eta: Float64) -> Float64:
    """Minus the log density of y at the linear predictor eta, without the terms free of eta (binomial: softplus(eta)
    - y eta, the softplus on the side that does not overflow; Poisson: exp(eta) - y eta, the log y! constant kept
    apart; Gaussian: (y - eta)^2 / 2)."""
    if family == MM_FAMILY_BINOMIAL:
        var soft = 0.0
        if eta > 0.0:
            soft = eta + logd(1.0 + expd(-eta))
        else:
            soft = logd(1.0 + expd(eta))
        return soft - mul(y, eta)
    if family == MM_FAMILY_POISSON:
        var e = eta
        if e > MM_POISSON_ETA_CAP:
            e = MM_POISSON_ETA_CAP
        return expd(e) - mul(y, eta)
    var r = y - eta
    return mul(0.5, mul(r, r))


# ---------------------------------------------------------------- the group layout


struct MmLayout(Movable):
    """The rows in group order: `order[k]` is the input row at sorted position k; group g holds the positions
    [starts[g], starts[g + 1]); `max_size` is the largest group."""
    var n: Int
    var groups: Int
    var order: List[Int]
    var starts: List[Int]
    var max_size: Int

    def __init__(out self):
        self.n = 0
        self.groups = 0
        self.order = List[Int]()
        self.starts = List[Int]()
        self.max_size = 0


def mm_layout(codes: I32P, n: Int, groups: Int, time: F64P, has_time: Bool) -> MmLayout:
    """The stable placement of the n rows by their group code (0 .. groups - 1, the door's label codes), visiting the
    rows in (time, input row) order when `has_time` (core/host_sort64.mojo, the one parallel stable sort), else in
    input order. SERIAL BY NATURE: a stable placement writes each row after every earlier row of its group; it is
    one integer increment and one store per row, once per fit."""
    var out = MmLayout()
    out.n = n
    out.groups = groups
    var visit = List[Int]()
    if has_time:
        visit = host_sort_ids64(time, n)
    var counts = List[Int](length=groups + 1, fill=0)
    for k in range(n):  # serial by nature (the stable placement's counts, integer only)
        var row = visit[k] if has_time else k
        counts[Int(codes[row]) + 1] += 1
    var largest = 0
    for g in range(groups):  # small-loop(groups: an inclusive prefix, integer only)
        if counts[g + 1] > largest:
            largest = counts[g + 1]
        counts[g + 1] += counts[g]
    out.starts = counts.copy()
    var cursor = counts^
    out.order = List[Int](length=n, fill=0)
    for k in range(n):  # serial by nature (the stable placement)
        var row = visit[k] if has_time else k
        var g = Int(codes[row])
        out.order[cursor[g]] = row
        cursor[g] += 1
    out.max_size = largest
    _ = len(visit)
    return out^


def mm_gather(src: F64P, cols: Int, order: List[Int]) -> List[Float64]:
    """The rows of the row-major n x cols block `src` in the layout's order (row-independent: across the cores)."""
    var n = len(order)
    var dst = List[Float64](length=n * cols if n * cols > 0 else 1, fill=0.0)
    var dp = mm_ptr(dst)
    var op = mm_iptr(order)
    var units = mm_tasks(n, n * cols)
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm cols, imm src, imm dp, imm op}:
        for k in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var r = op[k]
            for c in range(cols):  # small-loop(columns)
                dp[k * cols + c] = src[r * cols + c]

    host_parallelize(task, units)
    _ = len(order)
    return dst^


@always_inline
def mm_leaf_count(groups: Int) -> Int:
    """The fold leaves of `groups` groups (at least one)."""
    return max(1, (groups + MM_LEAF_GROUPS - 1) // MM_LEAF_GROUPS)


def mm_tree_fold(parts: F64P, leaves: Int, width: Int):
    """Fold the `leaves` partials of `width` words (leaf l at parts[l * width]) into leaf 0 by the fixed pairwise
    tree: at stride s = 1, 2, 4, ..., leaf i (i a multiple of 2 s) adds leaf i + s. The shape depends on `leaves`
    only."""
    var stride = 1
    while stride < leaves:  # driver-loop: over the levels of the fixed tree
        var i = 0
        while i + stride < leaves:  # small-loop(the pairs of this level)
            var a = i * width
            var b = (i + stride) * width
            for j in range(width):  # small-loop(the partial's words)
                parts[a + j] = parts[a + j] + parts[b + j]
            i += 2 * stride
        stride *= 2


def mm_row_sum(values: List[Float64]) -> Float64:
    """sum of the words: leaves of MM_ROW_CHUNK words fold ascending (across the cores), then the fixed tree."""
    var n = len(values)
    if n < 1:
        return 0.0
    var leaves = (n + MM_ROW_CHUNK - 1) // MM_ROW_CHUNK
    var parts = List[Float64](length=leaves, fill=0.0)
    var pp = mm_ptr(parts)
    var vp = mm_ptr(values)
    var units = mm_tasks(leaves, n)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm n, imm pp, imm vp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            var s = 0.0
            for k in range(leaf * MM_ROW_CHUNK, min((leaf + 1) * MM_ROW_CHUNK, n)):  # the leaf's words, ascending
                s += vp[k]
            pp[leaf] = s

    host_parallelize(task, units)
    mm_tree_fold(pp, leaves, 1)
    var total = parts[0]
    _ = len(values)
    return total


def mm_means(x: F64P, off: F64P, n: Int, p: Int, beta: List[Float64], family: Int) -> List[Float64]:
    """mu_i = g^-1(x_i . beta + off_i) of every input row (row-independent: across the cores)."""
    var out = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var dp = mm_ptr(out)
    var bp = mm_ptr(beta)
    var units = mm_tasks(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm p, imm x, imm off, imm bp, imm dp, imm family}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dp[i] = mm_mean_body(family, mm_dot(x, i * p, bp, 0, p) + off[i])

    host_parallelize(task, units)
    _ = len(beta)
    return out^


# ---------------------------------------------------------------- small dense linear algebra (row-major)


def mm_chol(a: F64P, at: Int, n: Int) -> Bool:
    """The lower Cholesky factor of the n x n matrix at a[at] in place (its lower triangle is read; the upper
    triangle is set to zero). False when a pivot is not > 0 (PINNED: the test is on the pivot word, `not (s > 0)`,
    so a NaN pivot also fails)."""
    for j in range(n):  # small-loop(columns of the factor)
        var s = a[at + j * n + j]
        for k in range(j):  # small-loop
            s -= mul(a[at + j * n + k], a[at + j * n + k])
        if not (s > 0.0):
            return False
        var root = sqrt(s)
        a[at + j * n + j] = root
        for i in range(j + 1, n):  # small-loop
            var v = a[at + i * n + j]
            for k in range(j):  # small-loop
                v -= mul(a[at + i * n + k], a[at + j * n + k])
            a[at + i * n + j] = v / root
        for i in range(j):  # small-loop(the upper triangle of column j)
            a[at + i * n + j] = 0.0
    return True


def mm_lsolve(l: F64P, lat: Int, n: Int, b: F64P, bat: Int):
    """b <- L^-1 b (forward substitution, ascending)."""
    for i in range(n):  # small-loop
        var v = b[bat + i]
        for k in range(i):  # small-loop
            v -= mul(l[lat + i * n + k], b[bat + k])
        b[bat + i] = v / l[lat + i * n + i]


def mm_ltsolve(l: F64P, lat: Int, n: Int, b: F64P, bat: Int):
    """b <- L^-T b (back substitution, descending)."""
    for ii in range(n):  # small-loop
        var i = n - 1 - ii
        var v = b[bat + i]
        for k in range(i + 1, n):  # small-loop
            v -= mul(l[lat + k * n + i], b[bat + k])
        b[bat + i] = v / l[lat + i * n + i]


def mm_lsolve_cols(l: F64P, lat: Int, n: Int, b: F64P, bat: Int, cols: Int):
    """B <- L^-1 B for the n x cols row-major block at b[bat], column by column (each column ascending)."""
    for c in range(cols):  # small-loop(columns)
        for i in range(n):  # small-loop
            var v = b[bat + i * cols + c]
            for k in range(i):  # small-loop
                v -= mul(l[lat + i * n + k], b[bat + k * cols + c])
            b[bat + i * cols + c] = v / l[lat + i * n + i]


def mm_chol_logdet(l: F64P, lat: Int, n: Int) -> Float64:
    """log |L L^T| = 2 sum_i log L_ii (ascending)."""
    var s = 0.0
    for i in range(n):  # small-loop
        s += logd(l[lat + i * n + i])
    return mul(2.0, s)


def mm_spd_inverse(a: List[Float64], n: Int, who: String) raises -> List[Float64]:
    """The inverse of the symmetric positive definite n x n matrix `a` (lower triangle read): its Cholesky factor,
    then one solve per unit vector; the result is symmetric by construction (entry (i, j) for i >= j is computed,
    then copied). Once per fit (p x p)."""
    var factor = a.copy()
    var fp = mm_ptr(factor)
    if not mm_chol(fp, 0, n):
        raise Error("ValueError: " + who + ": the information matrix is singular (are the columns of exog "
                    + "linearly dependent?)")
    var inv = List[Float64](length=n * n if n > 0 else 1, fill=0.0)
    var col = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var cp = mm_ptr(col)
    for j in range(n):  # small-loop(columns of the inverse)
        for i in range(n):  # small-loop
            col[i] = 1.0 if i == j else 0.0
        mm_lsolve(fp, 0, n, cp, 0)
        mm_ltsolve(fp, 0, n, cp, 0)
        for i in range(j, n):  # small-loop(the lower triangle of column j)
            inv[i * n + j] = col[i]
    for i in range(n):  # small-loop(mirror)
        for j in range(i + 1, n):  # small-loop
            inv[i * n + j] = inv[j * n + i]
    _ = len(factor)
    return inv^


def mm_spd_solve(a: List[Float64], b: List[Float64], n: Int, who: String) raises -> List[Float64]:
    """x with A x = b, A symmetric positive definite (lower triangle read)."""
    var factor = a.copy()
    var fp = mm_ptr(factor)
    if not mm_chol(fp, 0, n):
        raise Error("ValueError: " + who + ": the information matrix is singular (are the columns of exog "
                    + "linearly dependent?)")
    var x = b.copy()
    var xp = mm_ptr(x)
    mm_lsolve(fp, 0, n, xp, 0)
    mm_ltsolve(fp, 0, n, xp, 0)
    _ = len(factor)
    return x^


# ---------------------------------------------------------------- the relative covariance factor


@always_inline
def mm_theta_count(q: Int) -> Int:
    """Free words of a q x q lower-triangular factor (row-wise: (0,0), (1,0), (1,1), (2,0), ...)."""
    return (q * (q + 1)) // 2


def mm_theta_lower(theta: F64P, tat: Int, q: Int, dst: F64P, dat: Int):
    """The q x q lower-triangular factor L (row-major, upper triangle zero) of the row-wise words theta."""
    var t = 0
    for i in range(q):  # small-loop
        for j in range(q):  # small-loop
            if j <= i:
                dst[dat + i * q + j] = theta[tat + t]
                t += 1
            else:
                dst[dat + i * q + j] = 0.0


def mm_theta_identity(q: Int) -> List[Float64]:
    """The words of L = I (the start of every optimizer run of this family)."""
    var out = List[Float64](length=mm_theta_count(q), fill=0.0)
    var t = 0
    for i in range(q):  # small-loop
        for j in range(i + 1):  # small-loop
            if j == i:
                out[t] = 1.0
            t += 1
    return out^


def mm_llt(lw: List[Float64], q: Int, scale: Float64) -> List[Float64]:
    """scale * L L^T (q x q, entry (i, j) = scale * sum_k L_ik L_jk, k ascending; symmetric by construction)."""
    var out = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    for i in range(q):  # small-loop
        for j in range(i + 1):  # small-loop
            var s = 0.0
            for k in range(q):  # small-loop
                s += mul(lw[i * q + k], lw[j * q + k])
            out[i * q + j] = mul(scale, s)
            out[j * q + i] = out[i * q + j]
    return out^


# ---------------------------------------------------------------- the normal tails


def mm_two_sided(z: Float64) -> Float64:
    """P(|N(0, 1)| > |z|), float64 (core/tails64.mojo)."""
    if z != z:
        return mm_nan()
    return normal_sf2(z)


def mm_normal_quantile(p: Float64) -> Float64:
    """The standard normal quantile of p in (0, 1)."""
    return normal_inv_cdf64(p)


def mm_log_factorial(y: Float64) -> Float64:
    """log y! = log Gamma(y + 1) for an integer y >= 0 (0 for y <= 1)."""
    if y <= 1.0:
        return 0.0
    return log_gamma(y + 1.0)


# ---------------------------------------------------------------- admission scans (row-independent, across the cores)


def mm_offset(offset: F64P, has_offset: Bool, exposure: F64P, has_exposure: Bool, n: Int) -> List[Float64]:
    """The linear predictor's fixed part of every row: offset + log(exposure) (statsmodels GEE), each term present
    only when given; a non-positive exposure gives the NaN word (the door refuses it by the finite scan)."""
    var out = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var dp = mm_ptr(out)
    var units = mm_tasks(n, n)
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm offset, imm has_offset, imm exposure, imm has_exposure, imm dp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var v = 0.0
            if has_offset:
                v = offset[i]
            if has_exposure:
                var e = exposure[i]
                v = v + (logd(e) if e > 0.0 else mm_nan())
            dp[i] = v

    host_parallelize(task, units)
    return out^


def mm_endog_bad(y: F64P, n: Int, family: Int, binary: Bool) -> Bool:
    """Whether a response word is outside its family: binomial in [0, 1] (exactly 0 or 1 when `binary`), Poisson a
    non-negative integer when `binary` (the mixed GLM's likelihood) else non-negative; one flag per task."""
    if family != MM_FAMILY_BINOMIAL and family != MM_FAMILY_POISSON:
        return False
    var units = mm_tasks(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = mm_iptr(flags)

    def scan(unit: Int) {imm chunk, imm n, imm y, imm family, imm binary, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var v = y[i]
            var bad = False
            if family == MM_FAMILY_BINOMIAL:
                bad = (v != 0.0 and v != 1.0) if binary else not (v >= 0.0 and v <= 1.0)
            else:
                bad = not (v >= 0.0) or (binary and Float64(Int(v)) != v)
            if bad:
                fp[unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            found = True
    return found


def mm_resid(y: F64P, fitted: List[Float64], n: Int) -> List[Float64]:
    """y_i - fitted_i of every row (row-independent: across the cores)."""
    var out = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var dp = mm_ptr(out)
    var fp = mm_ptr(fitted)
    var units = mm_tasks(n, n)
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm y, imm fp, imm dp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dp[i] = y[i] - fp[i]

    host_parallelize(task, units)
    _ = len(fitted)
    return out^
