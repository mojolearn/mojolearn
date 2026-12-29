# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What the nu problems (NU_SVC, NU_SVR) change in the one SMO body, for the device solver and the host column alike
(lane w732).

Reference: scikit-learn 1.9.1's libsvm (`sklearn/svm/src/libsvm/svm.cpp`): `solve_nu_svc`, `solve_nu_svr`,
`Solver_NU::select_working_set`, `Solver_NU::calculate_rho`, `check_parameter` (cuML has no NU arm).

The dual gains one equality, e'alpha = constant, beside y'alpha = 0, so a step moves two rows of the SAME sign of y:

  * the start holds the constant: `nu_svc_start` / `nu_svr_start`, libsvm's running total along the rows, taken a chunk of
    NU_CHUNK rows at a time (THE START BY CHUNKS below), so a fit whose labels and weights lie on the device makes it there
    (`nu_start_device.mojo`);
  * the working pair is chosen per sign of y, the wider of the two gaps stops the solve
    (`smoblocksolve.mojo` NU, `workingset.mojo` / `fast_ws_select.mojo` NU; host: `smo_oracle.mojo`);
  * two levels, one per sign, replace the one intercept (`Results.nu_level`, `nu_margin`, `nu_bias`): their half sum is
    -b, and their half difference is the margin NU_SVC divides its coefficients and b by (NU_SVR's is minus its tube).

`f` is this solver's y_i * grad_i: libsvm's G is f for y = +1 and -f for y = -1, so its r1 is the level of the +1
rows and its r2 minus the level of the -1 rows.
"""
from std.math import isfinite

from checks.numerics import ftz
from core.host_parallel import host_parallelize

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


# THE START BY CHUNKS (lane w1090f). libsvm gives the constant to the rows of a group (a class of NU_SVC, every row of
# NU_SVR) in row order, each up to its bound, by one running total. Here the rows are taken NU_CHUNK at a time: a chunk's
# bounds of a group are added by a halving tree in float64 (`nu_tree_sum`; the device's kernel the same pairs in the same
# order, integer arithmetic), and
#   * while a chunk's total fits in what is left, every row of it gets its whole bound and the total is taken away;
#   * from the first chunk that does not fit, the running total goes row by row, in chunks, until nothing is left
#     (`nu_allot`): one chunk nearly always, whose rows' bounds are the one small table a device fit brings home.
# One definition for the host column and the device, whatever side y lies on: the same words. Where the float64 sums are
# exact (bounds within 2^29 of their total) they are the words of the row-by-row total; elsewhere the chunks' rounding,
# at most 8 halvings and a sum a chunk deep, stands for a rounding a row.
#: the rows of a chunk (svm/impl/svc_rows.mojo FOLD_TPB, the block width of the device's sums)
comptime NU_CHUNK = 256
#: the groups a start runs over: NU_SVC's rows of the +1 class, its others; NU_SVR's rows, all
comptime NU_GROUP_UP = 0
comptime NU_GROUP_DOWN = 1
comptime NU_GROUP_ALL = 2


@always_inline
def nu_chunks(n: Int) -> Int:
    return (n + NU_CHUNK - 1) // NU_CHUNK


@always_inline
def nu_in_group(up: Bool, group: Int) -> Bool:
    """Whether a row of the +1 class (`up`), or of the other, is one of `group`'s."""
    return group == NU_GROUP_ALL or up == (group == NU_GROUP_UP)


trait NuChunkRows:
    def bounds_of(mut self, chunk: Int, group: Int, mut bounds: List[Float32]) raises:
        """The bound of each row of a chunk, 0 for a row of another group, into `bounds`."""
        ...


def nu_sum(totals: List[Float64]) -> Float64:
    """A group's chunk totals added in chunk order (a small table: one word a chunk; serial by nature)."""
    var total = 0.0
    for c in range(len(totals)):  # small-loop(the chunks' totals: a word every NU_CHUNK rows, once a solve)
        total += totals[c]
    return total


def nu_svc_half(up: List[Float64], down: List[Float64], nu: Float64) raises -> Float64:
    """The constant of each class of NU_SVC, after `check_parameter`'s test: nu * (sum of the bounds) / 2, refused where
    the smaller class cannot hold it."""
    var total_pos = nu_sum(up)
    var total_neg = nu_sum(down)
    if total_pos + total_neg == 0.0:
        raise Error(NU_NO_WEIGHT)
    var half = nu * (total_pos + total_neg) / 2.0
    if half > min(total_pos, total_neg):
        raise Error(NU_INFEASIBLE)
    return half


def nu_svr_half(totals: List[Float64], nu: Float64) raises -> Float64:
    """The constant of each half of NU_SVR: nu * (sum of the bounds) / 2."""
    var total = nu_sum(totals)
    if total == 0.0:
        raise Error(NU_NO_WEIGHT)
    return nu * total / 2.0


def nu_allot[R: NuChunkRows](totals: List[Float64], half: Float64, mut source: R, group: Int, mut rows: List[Int32],
                             mut words: List[Float32]) raises -> Int:
    """`half` given to a group's rows in row order (THE START BY CHUNKS). Answers how many chunks give every row of the
    group its whole bound; the rows after them that get a word, and it, are appended to `rows` and `words`."""
    var left = half
    var full = 0
    while full < len(totals) and totals[full] <= left:  # small-loop(the chunks' totals)
        left -= totals[full]
        full += 1
    var bounds = List[Float32]()
    for c in range(full, len(totals)):  # small-loop(the chunks from the first that does not fit: it ends the total)
        if not (left > 0.0 and ftz(Float32(left)) > Float32(0.0)):
            break
        if totals[c] == 0.0:
            continue  # no row of the group: nothing is read
        source.bounds_of(c, group, bounds)
        for t in range(len(bounds)):  # serial by nature: a running total, one chunk's rows
            var word = _start_word(bounds[t], left)
            if word > Float32(0.0):
                rows.append(Int32(c * NU_CHUNK + t))
                words.append(word)
                left -= Float64(word)
    return full


@always_inline
def nu_tree_sum(mut s: Array[Float64, NU_CHUNK]) -> Float64:
    """One chunk's halving tree: s[t] + s[t + step] for step 128, 64, .. 1 (svm/impl/nu_start_device.mojo
    `nu_totals_kernel`, on the same words)."""
    var step = NU_CHUNK // 2
    while step > 0:
        for t in range(step):
            s[t] = s[t] + s[t + step]
        step //= 2
    return s[0]


struct NuHostRows(NuChunkRows, Movable):
    """The rows of a start on host words: the labels at `labels` (0: none, NU_SVR), the bounds at `bounds` (0: `each` a
    row). The lists the addresses are of outlive it."""
    var labels: Int
    var positive: Float32
    var bounds: Int
    var each: Float32
    var n: Int

    def __init__(out self, labels: Int, positive: Float32, bounds: Int, each: Float32, n: Int):
        self.labels = labels
        self.positive = positive
        self.bounds = bounds
        self.each = each
        self.n = n

    # (HOST CODE, both readers: the names are no kernel's word. `nu_in_group`, which a kernel calls, has a parameter `up`, and
    # tools/ops/check_metal_pointers.py follows a kernel's words by name: a pointer made from an address reads zeros on Metal)
    @always_inline
    def row_is_up(self, i: Int) -> Bool:
        return self.labels != 0 and (
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.labels)[unsafe_offset=i] == self.positive)

    @always_inline
    def row_bound(self, i: Int) -> Float32:
        if self.bounds == 0:
            return self.each
        return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.bounds)[unsafe_offset=i]

    def bounds_of(mut self, chunk: Int, group: Int, mut bounds: List[Float32]) raises:
        var first = chunk * NU_CHUNK
        var count = min(NU_CHUNK, self.n - first)
        bounds = List[Float32](length=count, fill=Float32(0.0))
        for t in range(count):  # one chunk's rows
            if nu_in_group(self.row_is_up(first + t), group):
                bounds[t] = self.row_bound(first + t)

    def totals(self, group: Int) -> List[Float64]:
        """The group's chunk totals, a task a chunk across the host's cores."""
        var chunks = nu_chunks(self.n)
        var made = List[Float64](length=chunks, fill=0.0)
        var dst = Int(made.unsafe_ptr())
        var rows = NuHostRows(self.labels, self.positive, self.bounds, self.each, self.n)

        def _chunk(c: Int) {imm rows, imm dst, imm group}:
            var s = Array[Float64, NU_CHUNK](fill=0.0)
            var first = c * NU_CHUNK
            for t in range(min(NU_CHUNK, rows.n - first)):  # one chunk's rows
                if nu_in_group(rows.row_is_up(first + t), group):
                    s[t] = Float64(rows.row_bound(first + t))
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=c] = nu_tree_sum(s)

        host_parallelize(_chunk, chunks, 2 * self.n)
        return made^


def nu_svc_start(labels: List[Float32], positive: Float32, bounds: List[Float32], nu: Float64) raises -> NuStart:
    """`solve_nu_svc`'s start after `check_parameter`'s test: the constant of each class is nu * (sum of the bounds)
    / 2, given to the class's rows in row order, each up to its bound (`bounds`: the sample weights; empty is 1 each;
    THE START BY CHUNKS). A pair whose smaller class cannot hold it is refused. Once per solve, over the host labels and
    bounds the entry already holds."""
    var n = len(labels)
    var source = NuHostRows(Int(labels.unsafe_ptr()), positive, Int(bounds.unsafe_ptr()) if len(bounds) != 0 else 0,
                            Float32(1.0), n)
    var up = source.totals(NU_GROUP_UP)
    var down = source.totals(NU_GROUP_DOWN)
    var half = nu_svc_half(up, down, nu)
    var rows = List[Int32]()
    var words = List[Float32]()
    var full_up = nu_allot(up, half, source, NU_GROUP_UP, rows, words)
    var full_down = nu_allot(down, half, source, NU_GROUP_DOWN, rows, words)
    var start = NuStart()
    start.alpha = _start_alpha(source, full_up, full_down, rows, words)
    for i in range(n):  # serial by nature: the nonzero rows listed in row order
        var word = start.alpha[i]
        if word > Float32(0.0):
            start.rows.append(Int32(i))
            start.delta.append(word if source.row_is_up(i) else -word)
    _ = len(labels) + len(bounds)  # read through their addresses above
    return start^


def nu_svr_start(n: Int, c: Float32, bounds: List[Float32], nu: Float64) raises -> NuStart:
    """`solve_nu_svr`'s start: nu * (sum of the bounds) / 2 given to the rows in row order, each up to its bound, the
    same word in both halves (`bounds`: C * sample_weight; empty is C each; THE START BY CHUNKS)."""
    var source = NuHostRows(0, Float32(0.0), Int(bounds.unsafe_ptr()) if len(bounds) != 0 else 0, c, n)
    var totals = source.totals(NU_GROUP_ALL)
    var half = nu_svr_half(totals, nu)
    var rows = List[Int32]()
    var words = List[Float32]()
    var full = nu_allot(totals, half, source, NU_GROUP_ALL, rows, words)
    var start = NuStart()
    start.alpha = _start_alpha(source, full, full, rows, words)
    _ = len(bounds)  # read through its address above
    return start^


def _start_alpha(source: NuHostRows, full_up: Int, full_down: Int, rows: List[Int32],
                 words: List[Float32]) -> List[Float32]:
    """Every row's start: its whole bound in its group's first full chunks, its own word where `nu_allot` listed it, else
    0 (`nu_start_device.mojo` `nu_whole_kernel` and `nu_put_kernel`)."""
    var alpha = List[Float32](length=source.n, fill=Float32(0.0))
    for i in range(source.n):  # one compare and one copy a row, once a solve
        if i // NU_CHUNK < (full_up if source.row_is_up(i) else full_down):
            alpha[i] = source.row_bound(i)
    for j in range(len(rows)):  # small-loop(a chunk's rows)
        alpha[Int(rows[j])] = words[j]
    return alpha^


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
