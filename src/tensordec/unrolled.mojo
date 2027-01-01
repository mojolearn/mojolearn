# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A FIT THAT ENDS AT NO EQUATION OF ITS TENSOR (lane w1432, 2027-01-01): randomised_parafac, whose sweeps each fit other drawn rows, and
robust_pca, whose weight grows until it ends. Their answers are compositions of steps, and this is the derivative of those steps, one after another
from the last to the first, with what was drawn, the number of the steps and each step's weight held: the derivative of what is answered, and
not of a minimum it may be near.

  cp_sampled_back   One step finds A = (Y' Z) (V + mu I)^-1 (and mu times the factor as it stood), Z the product of the other factors' drawn rows,
                    Y the drawn columns of the unfolding, V = Z' Z, and then A's columns have their lengths l taken out. With G the gradient of
                    the unit columns U and g that of l,
                        dA = (G - U (U.G)) / l + U g,    B = dA (V + mu I)^-1,
                        dY = Z B',   dZ = Y B - Z (A'B + B'A),
                    and dZ goes to every other factor's drawn rows, each times the others'. mu is a number beside them. A row drawn twice gets both parts
  rpca_back         One iteration is sums and two thresholdings. The soft one passes a gradient where it does not answer 0. The singular value one,
                    f(W) = U h(S) V', h(s) = max(s - c, 0), is the slope of a convex function, so its derivative is its own adjoint; with
                    M = U' G V, the sum of three parts:
                        U (P o (M + M') / 2 + Q o (M - M') / 2) V',   P_ij = (h_i - h_j) / (s_i - s_j),  Q_ij = (h_i + h_j) / (s_i + s_j),
                        (G V - U M) diag(h / s) V',   U diag(h / s) (U' G - M V').
                    P is 1 for two values above c and 0 for two below, equal or not: no two values are too near for it

THE WAY BACK. The fit is made again and keeps the state each of its looks began with (8 steps); a look's steps are then made once more on a kit of its own,
which holds what their adjoints read, and gone back along. So 8 steps are held at a time, and the cost is that of two fits and their adjoints.

CARE: the loops are over steps and modes. The sums over equal places are made in the order the places were drawn, on every column. No state."""
from decomposition.planar_kit import KitPair, MxIntPtr
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import ip_columns
from interpolative.norm_estimate import _seen
from tensordec.cp import (
    CP_EPS, CP_SVD, CpAsk, CpPath, CpSweep, _Drawn, cp_descending, cp_fit, cp_fitted_on_rows, cp_kept, cp_lent,
)
from tensordec.leading_back import tn_right_back
from tensordec.steps import (
    TnArray, tn_column_lengths, tn_count, tn_first, tn_folded, tn_laid, tn_over, tn_permuted, tn_repeated, tn_room, tn_solved, tn_unfolded,
)
from tensordec.train import RpAsk, RpPath, rpca_fit, rpca_iterated
from checks.numerics import identical_exp, identical_log
from x_decomp.cells import OP_FMA, OP_GTS, OP_SOFT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_ADD, OP_ADDS, OP_AXPY, OP_DIV, OP_MUL, OP_SCALE, OP_SUB


# ---------------------------------------------------------------- the sampled fit


struct _Step(Movable):
    """One factor found: every factor and the lengths before it, and its unit columns and their lengths after it."""
    var before: List[Int]
    var lengths: Int
    var unit: Int
    var long: Int

    def __init__(out self, var before: List[Int], lengths: Int, unit: Int, long: Int):
        self.before = before^
        self.lengths = lengths
        self.unit = unit
        self.long = long


struct _Places(Movable):
    """The rows a look's sweeps drew, as `_Drawn` laid them out, on the host."""
    var words: List[Int32]
    var modes: Int
    var samples: Int

    def __init__(out self, mut kit: LinKit, drawn: _Drawn) raises:
        """Before a sweep reads them: then they still lie on the host."""
        self.modes = drawn.modes
        self.samples = drawn.samples
        var count = kit.n(drawn.index)
        self.words = List[Int32](capacity=count)
        var p = kit.ptr(drawn.index)
        for i in range(count):  # small-loop(the samples asked for, of 8 sweeps)
            self.words.append(Int32(Int(p[unsafe_offset=i])))

    def first(self, sweep: Int, mode: Int, which: Int) -> Int:
        return ((sweep * self.modes + mode) * (self.modes + 1) + which) * self.samples

    def added(self, mut kit: LinKit, m: Int, wide: Int, sweep: Int, mode: Int, which: Int) raises -> Int:
        """(wide, R): row i of m (samples, R) added at the row that `which` of the sweep and mode names for sample i."""
        var marks = kit.zeros(self.samples, wide)
        var p = kit.ptr(marks)
        var at = self.first(sweep, mode, which)
        for i in range(self.samples):  # small-loop(the samples asked for)
            p[unsafe_offset=i * wide + Int(self.words[at + i])] = Float32(1.0)
        return kit.mm(marks, m, ta=True)


def _unfolding_added(mut kit: LinKit, parts: List[Int], places: _Places, mode: Int, sweeps: Int, others: Int, wide: Int) raises -> Int:
    """(others, wide): the rows of every sweep's part (samples, wide) added at the columns of the unfolding they were drawn from. `parts`: the last sweep's
    first. As many gathers as one column was drawn most often, each of a row that a column names, or of a row of zeros."""
    var samples = places.samples
    var all = sweeps * samples
    var room = tn_room(kit, (all + 1) * wide)
    for t in range(sweeps):  # driver-loop: over the sweeps
        tn_laid(kit, room, parts[sweeps - 1 - t], t * samples * wide)
    var nothing = kit.zeros(1, wide)
    tn_laid(kit, room, nothing, all * wide)
    var rows = kit.reshape(room, all + 1, wide)
    var times = List[Int32](length=others, fill=Int32(0))
    var turns = List[Int]()  # an index row each: for every column its next row of `rows`
    for t in range(sweeps):  # driver-loop: over the sweeps
        var at = places.first(t, mode, places.modes)
        for i in range(samples):  # small-loop(the samples asked for)
            var c = Int(places.words[at + i])
            var turn = Int(times[c])
            times[c] += Int32(1)
            if turn == len(turns):
                turns.append(kit.constant(Float32(all), 1, others))
            kit.ptr(turns[turn])[unsafe_offset=c] = Float32(t * samples + i)
    var total = -1
    for d in range(len(turns)):  # driver-loop: over the times a column was drawn
        var some = kit.take_rows(rows, turns[d])
        total = some if total < 0 else kit.ew(OP_ADD, total, some)
    return total


def _fitted_back(mut kit: LinKit, drawn: _Drawn, places: _Places, turned: Int, step: _Step, dims: List[Int], sweep: Int, mode: Int,
                 mut bars: List[Int], mut pulled: List[List[Int]]) raises:
    """The adjoint of `cp_fitted_on_rows` (module note). `bars`: the gradients of the factors, then of the lengths."""
    var n = len(dims)
    var rank = kit.c(step.unit)
    var parts = List[Int]()
    var z = -1
    for k in range(n):  # driver-loop: over the modes
        var some = -1
        if k != mode:
            some = drawn.rows(kit, step.before[k], sweep, mode, k)
            z = some if z < 0 else kit.ew(OP_MUL, z, some)
        parts.append(some)
    var seen = drawn.rows(kit, turned, sweep, mode, n)
    var v = kit.mm(z, z, ta=True)
    var one = kit.eye(rank, rank)
    var diagonal = kit.ew(OP_MUL, v, one)
    var top = kit.max_of(diagonal)
    var mu = kit.ew(OP_SCALE, top, scalar=CP_EPS)
    var system = kit.ew(OP_FMA, one, mu, v)
    # through the lengths
    var each = kit.ew(OP_MUL, step.unit, bars[mode])
    var inside = kit._sum(each, True)
    var along = kit.ew(OP_MUL, step.unit, inside)
    var across = kit.ew(OP_SUB, bars[mode], along)
    var shared = tn_over(kit, across, step.long)
    var goal = kit.ew(OP_FMA, step.unit, bars[n], shared)
    # through the solve
    var right = kit.transpose(goal)
    var solved = tn_solved(kit, system, right)
    var b = kit.transpose(solved)
    var made = kit.ew(OP_MUL, step.unit, step.long)
    var one_side = kit.mm(made, b, ta=True)
    var other_side = kit.transpose(one_side)
    var both = kit.ew(OP_ADD, one_side, other_side)
    var by_gram = kit.mm(z, both)
    var by_columns = kit.mm(seen, b)
    var z_bar = kit.ew(OP_SUB, by_columns, by_gram)
    pulled[mode].append(kit.mm(z, b, tb=True))
    # the factor as it stood, which the solve holds on to with mu
    var hold = kit.ew(OP_MUL, b, mu)
    bars[mode] = kit.ew(OP_MUL, hold, step.lengths)
    var by_length = kit.ew(OP_MUL, hold, step.before[mode])
    bars[n] = kit._sum(by_length, True)
    for k in range(n):  # driver-loop: over the modes
        if k == mode:
            continue
        var part = z_bar
        for j in range(n):  # driver-loop: over the modes
            if j != mode and j != k:
                part = kit.ew(OP_MUL, part, parts[j])
        var laid = places.added(kit, part, dims[k], sweep, mode, k)
        bars[k] = kit.ew(OP_ADD, bars[k], laid)


def _arranged_back(mut kit: LinKit, kept: List[Planar], lengths: Planar, ask: CpAsk, weights: TnArray, factors: List[TnArray], dims: List[Int],
                   mut bars: List[Planar]) raises:
    """The adjoint of cp.mojo `cp_arranged`, the answer's order, signs and sizes: into `bars` the gradient of every factor's unit columns, and that of
    their lengths, in the order the sweeps hold them. The order and the signs are constants."""
    var n = len(kept)
    var rank = ask.rank
    var units = List[Int]()
    var sizes = cp_lent(kit, lengths)
    for k in range(n):  # driver-loop: over the modes
        var held = cp_lent(kit, kept[k])
        var long = tn_column_lengths(kit, held)
        units.append(tn_over(kit, held, long))
        sizes = kit.ew(OP_MUL, sizes, long)
    var p = kit.ptr(sizes)
    var words = List[Float32](capacity=rank)
    for r in range(rank):  # small-loop(the components)
        words.append(p[unsafe_offset=r])
    var order = cp_descending(words)
    var back = List[Int32](length=rank, fill=Int32(0))
    var spread = kit.zeros(1, rank)  # the share of a component's size in each factor
    var steep = kit.zeros(1, rank)   # and that share's slope in the size
    var to_spread = kit.ptr(spread)
    var to_steep = kit.ptr(steep)
    for r in range(rank):  # small-loop(the components)
        back[Int(order[r])] = Int32(r)
        var w = words[Int(order[r])]
        if w > Float32(0.0):
            var share = identical_exp(identical_log(w) / Float32(n))
            to_spread[unsafe_offset=r] = share
            to_steep[unsafe_offset=r] = share / (Float32(n) * w)
    var left = kit.constant(Float32(1.0), 1, rank)
    var size_bar = weights.on(kit, 1, rank) if ask.normalize else kit.zeros(1, rank)
    var made = List[Int](length=n, fill=-1)
    for turn in range(n):  # driver-loop: over the modes, the first one last
        var k = n - 1 - turn
        var some = ip_columns(kit, KitPair(units[k], -1), order, 0, rank).re
        var signs = left
        if k > 0:
            signs = kit.absmax_signs(some, True)
            left = kit.ew(OP_MUL, left, signs)
        var g = factors[k].on(kit, dims[k], rank)
        var turned = kit.ew(OP_MUL, g, signs)
        var each = kit.ew(OP_MUL, turned, some)
        var inside = kit._sum(each, True)
        var along = kit.ew(OP_MUL, some, inside)
        var across = kit.ew(OP_SUB, turned, along)
        if not ask.normalize:
            across = kit.ew(OP_MUL, across, spread)
            var part = kit.ew(OP_MUL, inside, steep)
            size_bar = kit.ew(OP_ADD, size_bar, part)
        made[k] = ip_columns(kit, KitPair(across, -1), back, 0, rank).re
    for k in range(n):  # driver-loop: over the modes
        bars.append(cp_kept(kit, made[k]))
    var in_place = ip_columns(kit, KitPair(size_bar, -1), back, 0, rank).re
    bars.append(cp_kept(kit, in_place))


def cp_sampled_back(a: MxIntPtr, x: TnArray, ask: CpAsk, weights: TnArray, factors: List[TnArray]) raises -> Planar:
    """The gradient of randomised_parafac's tensor, (I_1, the others), for the gradients `weights` and `factors` of its answer, and through a start by
    the tensor's singular vectors (leading_back.mojo)."""
    var made = Planar(0, 0, False)
    var dims = x.dims.copy()
    var n = len(dims)
    var all = tn_count(dims)
    var path = CpPath(True)
    _ = cp_fit(a, x, List[TnArray](), ask, path)
    var looks = len(path.sweeps)
    var bars = List[Planar]()  # the factors', the lengths', the tensor's
    var home = _kit(a)
    try:
        var whole = x.on(home, dims[0], all // dims[0])
        var turned = List[Int]()
        var orders = List[List[Int]]()
        for k in range(n):  # driver-loop: over the modes
            var order = List[Int]()
            for j in range(n):  # small-loop(the modes)
                if j != k:
                    order.append(j)
            order.append(k)
            turned.append(tn_permuted(home, whole, dims, order, all // dims[k], dims[k]))
            orders.append(order^)
        _arranged_back(home, path.factors[looks], path.lengths[looks], ask, weights, factors, dims, bars)
        var none = home.zeros(dims[0], all // dims[0])
        bars.append(cp_kept(home, none))
        for since in range(looks):  # driver-loop: over the looks, the last one first
            var look = looks - 1 - since
            var sweeps = path.sweeps[look]
            var kit = _kit(a)
            try:
                var here = List[Int]()
                var now = List[Int]()
                var pulled = List[List[Int]]()
                for k in range(n):  # driver-loop: over the modes
                    here.append(_seen(home, kit, turned[k]))
                    now.append(cp_lent(kit, bars[k]))
                    pulled.append(List[Int]())
                now.append(cp_lent(kit, bars[n]))
                var total = cp_lent(kit, bars[n + 1])
                var held = CpSweep(kit, path.factors[look], path.lengths[look], ask.rank)
                var drawn = _Drawn(kit, dims, ask, sweeps, look)
                var places = _Places(kit, drawn)
                var steps = List[_Step]()
                for block in range(sweeps * n):  # driver-loop: over the sweeps and the modes
                    var mode = block % n
                    var before = held.factors.copy()
                    var lengths = held.lengths
                    cp_fitted_on_rows(kit, held, drawn, here, mode, block // n)
                    steps.append(_Step(before^, lengths, held.factors[mode], held.lengths))
                for gone in range(sweeps * n):  # driver-loop: over the same, the last one first
                    var block = sweeps * n - 1 - gone
                    _fitted_back(kit, drawn, places, here[block % n], steps[block], dims, block // n, block % n, now, pulled)
                for k in range(n):  # driver-loop: over the modes
                    var wide = dims[k]
                    var some = _unfolding_added(kit, pulled[k], places, k, sweeps, all // wide, wide)
                    var folded = _in_order(kit, some, dims, orders[k])
                    total = kit.ew(OP_ADD, total, folded)
                now.append(total)
                var next = List[Planar]()
                for k in range(n + 2):  # driver-loop: over the gradients
                    next.append(cp_kept(kit, now[k]))
                swap(bars, next)  # (the words lent above live to the kit's end)
                _ = len(next)
            finally:
                kit.close()
        if ask.start == CP_SVD and len(ask.given) == 0:
            # the start's own vectors: unit columns, so that their lengths, and the sizes made of them, stand; the columns past their number are drawn
            var total = cp_lent(home, bars[n + 1])
            for k in range(n):  # driver-loop: over the modes
                var wide = dims[k]
                var g = cp_lent(home, bars[k])
                var of_vectors = tn_first(home, g, min(ask.rank, min(all // wide, wide)))
                var some = tn_right_back(home, turned[k], of_vectors, ask.svd, ask.seed, k, ask.who)
                var folded = _in_order(home, some, dims, orders[k])
                total = home.ew(OP_ADD, total, folded)
            bars.append(cp_kept(home, total))
    finally:
        home.close()
    _ = len(path.lengths)  # lent to the kits above
    swap(made, bars[len(bars) - 1])
    _ = len(bars)  # lent to `home` above
    return made^


def _in_order(mut kit: LinKit, m: Int, dims: List[Int], order: List[Int]) raises -> Int:
    """m, whose words lie with the tensor's axes in `order`, as the tensor's own (I_1, the others)."""
    var n = len(dims)
    var extents = List[Int]()
    var inverse = List[Int](length=n, fill=0)
    for j in range(n):  # small-loop(the modes)
        extents.append(dims[order[j]])
        inverse[order[j]] = j
    return tn_permuted(kit, m, extents, inverse, dims[0], tn_count(dims) // dims[0])


# ---------------------------------------------------------------- the low rank and the sparse part


def _values_back(mut kit: LinKit, g: Int, u: Int, s: Int, vt: Int, by: Float64) raises -> Int:
    """The adjoint of the singular value thresholding at U, S, V' (module note), at the gradient g."""
    var rank = kit.n(s)
    var line = kit.reshape(s, 1, rank)
    var cut = kit.ew(OP_SOFT, line, scalar=by)
    var on = kit.ew(OP_GTS, cut, scalar=0.0)
    var share = kit.ew(OP_DIV, cut, line)  # (the kit's x / 0 is 0)
    var wide = kit.mm(g, vt, tb=True)      # G V
    var tall = kit.mm(u, g, ta=True)       # U' G
    var m = kit.mm(u, wide, ta=True)
    var turned = kit.transpose(m)
    var half = kit.ew(OP_ADD, m, turned)
    var even = kit.ew(OP_SCALE, half, scalar=0.5)
    var rest = kit.ew(OP_SUB, m, turned)
    var odd = kit.ew(OP_SCALE, rest, scalar=0.5)
    # by the places (i, j): the values, what is left of them, and whether they are above the cut
    var s_i = tn_repeated(kit, line, rank)
    var s_j = kit.transpose(s_i)
    var h_i = tn_repeated(kit, cut, rank)
    var h_j = kit.transpose(h_i)
    var on_i = tn_repeated(kit, on, rank)
    var on_j = kit.transpose(on_i)
    var both = kit.ew(OP_MUL, on_i, on_j)
    var apart = kit.ew(OP_SUB, on_i, on_j)
    var one_alone = kit.ew(OP_MUL, apart, apart)
    var rise = kit.ew(OP_SUB, h_i, h_j)
    var run = kit.ew(OP_SUB, s_i, s_j)
    var slope = kit.ew(OP_DIV, rise, run)
    var crossed = kit.ew(OP_MUL, slope, one_alone)
    var p = kit.ew(OP_ADD, both, crossed)
    var together = kit.ew(OP_ADD, h_i, h_j)
    var span = kit.ew(OP_ADD, s_i, s_j)
    var q = kit.ew(OP_DIV, together, span)
    var first = kit.ew(OP_MUL, even, p)
    var second = kit.ew(OP_MUL, odd, q)
    var middle = kit.ew(OP_ADD, first, second)
    # the part of G across U, and the part across V
    var seen = kit.mm(u, m)
    var off_u = kit.ew(OP_SUB, wide, seen)
    var off_u_cut = kit.ew(OP_MUL, off_u, share)
    var inside = kit.mm(u, middle)
    var left = kit.ew(OP_ADD, inside, off_u_cut)
    var main = kit.mm(left, vt)
    var back = kit.mm(m, vt)
    var off_v = kit.ew(OP_SUB, tall, back)
    var by_share = kit.ew(OP_MUL, u, share)
    var last = kit.mm(by_share, off_v)
    return kit.ew(OP_ADD, main, last)


def _iterated_back(mut kit: LinKit, known: Int, unknown: Int, dims: List[Int], ask: RpAsk, mu: Float64, trace: List[Int],
                   mut bars: List[Int]) raises:
    """The adjoint of train.mojo `rpca_iterated`. `bars`: the gradients of its state (D, E, the multiplier of X = D + E, one a mode), then of X."""
    var n = len(dims)
    var over = 1.0 / mu
    var raw = trace[3 * n]
    # E = soft(raw), the multiplier moves by mu (left - E), left = X - D
    var pushed = kit.ew(OP_SCALE, bars[2], scalar=mu)
    var few = kit.ew(OP_SUB, bars[1], pushed)
    var shrunk = kit.ew(OP_SOFT, raw, scalar=ask.reg_e * over)
    var size = kit.ew(OP_ABS, shrunk)
    var on = kit.ew(OP_GTS, size, scalar=0.0)
    var passed = kit.ew(OP_MUL, few, on)
    if known >= 0:
        var theirs = kit.ew(OP_MUL, few, unknown)
        passed = kit.ew(OP_FMA, passed, known, theirs)
    var left = kit.ew(OP_ADD, pushed, passed)
    var hold = kit.ew(OP_AXPY, bars[2], passed, scalar=over)
    # D = sum / (n + 1), and each mode's multiplier moves by mu (J - D)
    var whole = kit.ew(OP_SUB, bars[0], left)
    for k in range(n):  # driver-loop: over the modes
        whole = kit.ew(OP_AXPY, whole, bars[3 + k], scalar=-mu)
    var sum = kit.ew(OP_SCALE, whole, scalar=1.0 / Float64(n + 1))
    var given = kit.ew(OP_ADD, left, sum)
    bars[3 + n] = kit.ew(OP_ADD, bars[3 + n], given)
    bars[1] = kit.ew(OP_SCALE, sum, scalar=-1.0)
    bars[2] = kit.ew(OP_AXPY, hold, sum, scalar=over)
    var d = -1
    for k in range(n):  # driver-loop: over the modes
        var j = kit.ew(OP_AXPY, sum, bars[3 + k], scalar=mu)
        var wide = tn_unfolded(kit, j, dims, k)
        var pulled = _values_back(kit, wide, trace[3 * k], trace[3 * k + 1], trace[3 * k + 2], ask.reg_j * over)
        var aim = tn_folded(kit, pulled, dims, k)
        var some = kit.ew(OP_AXPY, bars[3 + k], sum, scalar=over)
        bars[3 + k] = kit.ew(OP_AXPY, some, aim, scalar=-over)
        d = aim if d < 0 else kit.ew(OP_ADD, d, aim)
    bars[0] = d


def rpca_back(a: MxIntPtr, x: TnArray, mask: List[TnArray], ask: RpAsk, low: TnArray, sparse: TnArray, who: String) raises -> Planar:
    """The gradient of robust_pca's X, (1, all), for the gradients `low` and `sparse` of its two parts."""
    var dims = x.dims.copy()
    var n = len(dims)
    var all = tn_count(dims)
    var path = RpPath(True)
    _ = rpca_fit(a, x, mask, ask, who, path)
    var looks = len(path.turns)
    var bars = List[Planar]()
    var home = _kit(a)
    try:
        var given = x.on(home, 1, all)
        var known = -1
        var unknown = -1
        if len(mask) > 0:
            known = mask[0].on(home, 1, all)
            var less = home.ew(OP_SCALE, known, scalar=-1.0)
            unknown = home.ew(OP_ADDS, less, scalar=1.0)
        var of_low = low.on(home, 1, all)
        bars.append(cp_kept(home, of_low))
        var of_sparse = sparse.on(home, 1, all)
        bars.append(cp_kept(home, of_sparse))
        var none = home.zeros(1, all)
        for _ in range(2 + n):  # driver-loop: over the multipliers, and X
            bars.append(cp_kept(home, none))
        for since in range(looks):  # driver-loop: over the looks, the last one first
            var look = looks - 1 - since
            var kit = _kit(a)
            try:
                var xk = _seen(home, kit, given)
                var seen = _seen(home, kit, known) if known >= 0 else -1
                var unseen = _seen(home, kit, unknown) if unknown >= 0 else -1
                var state = List[Int]()
                var now = List[Int]()
                for k in range(3 + n):  # driver-loop: over the parts and their multipliers
                    state.append(cp_lent(kit, path.states[look][k]))
                for k in range(4 + n):  # driver-loop: over the gradients
                    now.append(cp_lent(kit, bars[k]))
                var traces = List[List[Int]]()
                var weights = List[Float64]()
                var mu = path.weights[look]
                for _ in range(path.turns[look]):  # driver-loop: over the iterations
                    var trace = List[Int]()
                    _ = rpca_iterated[True](kit, xk, seen, unseen, dims, ask, mu, state, trace)
                    traces.append(trace^)
                    weights.append(mu)
                    mu = min(mu * ask.rate, ask.mu_most)
                for gone in range(len(traces)):  # driver-loop: over the same, the last one first
                    var t = len(traces) - 1 - gone
                    _iterated_back(kit, seen, unseen, dims, ask, weights[t], traces[t], now)
                var next = List[Planar]()
                for k in range(4 + n):  # driver-loop: over the gradients
                    next.append(cp_kept(kit, now[k]))
                swap(bars, next)  # (the words lent above live to the kit's end)
                _ = len(next)
            finally:
                kit.close()
    finally:
        home.close()
    _ = len(path.states)  # lent to the kits above
    return bars.pop()
