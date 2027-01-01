# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CANONICAL POLYADIC DECOMPOSITION (lane w1362, 2026-12-31): X ~ sum_r w_r a_r o b_r o c_r .., R components (Hitchcock 1927; Carroll
and Chang 1970; Harshman 1970; the review of Kolda and Bader 2009). One loop of sweeps over the modes; what a family member differs in is how
one factor is found with the others held, from M = X_(n) Z and V = Z' Z, Z the Khatri-Rao product of the others (V is the element by element
product of their Gram matrices):

  CP_ALS      A = M V^-1, least squares. Solved as A (V + mu I) = M + mu A_before with mu four float32 spacings of V's largest diagonal
              word: the same fixed points, and a solution where two components are parallel. With l2_reg, (V + l2 I)
  CP_MU       A = A o M / (A V), the multiplicative update (Lee and Seung 2001, as Welling and Weber 2001 take it to tensors)
  CP_HALS     nonnegative least squares a row at a time by coordinate descent (x_decomp/cells.mojo lasso_row with no penalty: NMF's),
              `passes` of them from the factor as it stands
  CP_SAMPLED  CP_ALS on n_samples drawn rows of Z and the same columns of X_(n) (Battaglino, Ballard and Kolda 2018)

BETWEEN UPDATES every column has length 1 and the lengths stand in one row, so V's diagonal is ones. (Not with l2_reg, whose minimum
depends on how a component's size is shared.)

THE START. 'svd': the leading left singular vectors of every unfolding, uniform numbers of the seed's stream in the columns past their
number, all of them without their signs for a nonnegative fit; 'random': uniform numbers; or the caller's factors. THE END: every CP_LOOK
sweeps the host reads the errors of the last two; it ends where they differ by less than tol.

THE ANSWER'S ORDER AND SIGNS are fixed: the components by descending weight (equal ones as they stand), in every factor but the first the
largest entry of a column positive, and the first takes what signs are left. Without normalize_factors the weights are ones and every factor
has the N-th part of a component's size. With fixed modes nothing is moved: the last free factor holds the sizes.

MISSING VALUES (mask) are filled from the model at the start of each sweep. CARE: between two looks a kit of its own, given back at its end;
the loops are over sweeps and modes; the products that serve a whole fit are made once. No state."""
from checks.numerics import identical_exp, identical_log
from decomposition.factor_fn_run import fx_qr
from decomposition.planar_kit import KitPair, MxIntPtr, mx_beside, mx_keep, mx_lend
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import IP_NORMAL, IP_UNIFORM, ip_columns, ip_draws
from tensordec.steps import (
    TnArray, tn_apart, tn_column_lengths, tn_count, tn_cp_whole, tn_first, tn_leading, tn_length, tn_line, tn_mttkrp, tn_over, tn_refused,
    tn_signed, tn_unfolded,
)
from x_decomp.cells import OP_MAXS, OP_MUZ
from x_decomp.descriptor_schema import XD_DEV_CODE_ROWS, XD_LASSO_ROWS
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_ADD, OP_MUL, OP_SCALE, OP_SUB
from x_decomp.resident_flags import IDN_CODE_RESIDENT

comptime CP_ALS = 0
comptime CP_MU = 1
comptime CP_HALS = 2
comptime CP_SAMPLED = 3
#: the starts
comptime CP_SVD = 0
comptime CP_RANDOM = 1
#: cvg_criterion: the change of the error, without its sign or with it
comptime CP_ABS_REC = 0
comptime CP_REC = 1
#: the sweeps between two looks at the error
comptime CP_LOOK = 8
#: four of float32's spacings at 1
comptime CP_EPS = Float64(4.76837158203125e-07)
#: the streams of the random starts (a mode each) and of the drawn rows (a look each)
comptime CP_START_STREAM = 130
comptime CP_SAMPLE_STREAM = 140


struct CpAsk(Movable):
    """One call's settings, as the entry read them."""
    var who: String
    var form: Int
    var rank: Int
    var most: Int
    var start: Int
    var tol: Float64
    var seed: UInt64
    var normalize: Bool
    var orthogonalise: Int  # the sweeps that begin with orthonormal factors
    var l2: Float64
    var criterion: Int
    var want_errors: Bool
    var passes: Int
    var samples: Int
    var stagnation: Int  # the looks' sweeps without a better error that end a sampled fit; 0: not looked at
    var fixed: List[Bool]
    var given: List[TnArray]

    def __init__(out self, who: String, form: Int, rank: Int):
        self.who = who.copy()
        self.form = form
        self.rank = rank
        self.most = 100
        self.start = CP_SVD
        self.tol = 1e-8
        self.seed = UInt64(0)
        self.normalize = False
        self.orthogonalise = 0
        self.l2 = 0.0
        self.criterion = CP_ABS_REC
        self.want_errors = False
        self.passes = 10
        self.samples = 0
        self.stagnation = 0
        self.fixed = List[Bool]()
        self.given = List[TnArray]()


struct CpMade(Movable):
    """The factors (I_n, R) and the weights (1, R), where the fit left them, and the error of every sweep asked for."""
    var factors: List[Planar]
    var weights: Planar
    var errors: List[Float32]

    def __init__(out self, var factors: List[Planar], var weights: Planar, var errors: List[Float32]):
        self.factors = factors^
        self.weights = weights^
        self.errors = errors^


def cp_lent(mut kit: LinKit, p: Planar) raises -> Int:
    """A real matrix kept between two kits, on this one. The caller names p after the kit's last read."""
    return mx_lend(kit, p, keep_im=False).re


def cp_kept(mut kit: LinKit, m: Int) raises -> Planar:
    return mx_keep(kit, KitPair(m, -1))


# ---------------------------------------------------------------- the start


def _start(mut kit: LinKit, x: Int, dims: List[Int], mode: Int, ask: CpAsk) raises -> Int:
    """Factor `mode` before the first sweep, (I, R)."""
    if len(ask.given) > 0:
        return ask.given[mode].on(kit, dims[mode], ask.rank)
    if ask.start == CP_RANDOM:
        return ip_draws(kit, dims[mode], ask.rank, ask.seed, CP_START_STREAM + mode, IP_UNIFORM)
    var made = tn_leading(kit, x, dims, mode, ask.rank)
    var have = kit.c(made)
    if have < ask.rank:
        var more = ip_draws(kit, dims[mode], ask.rank - have, ask.seed, CP_START_STREAM + mode, IP_UNIFORM)
        made = mx_beside(kit, KitPair(made, -1), KitPair(more, -1)).re
    if ask.form == CP_MU or ask.form == CP_HALS:
        made = kit.ew(OP_ABS, made)
    return made


# ---------------------------------------------------------------- one factor


struct _Sweep(Movable):
    """The factors of one kit: unit columns (or, with l2_reg, as they are), their lengths, their Gram matrices and their `tn_line`s."""
    var factors: List[Int]
    var grams: List[Int]
    var lines: List[Int]
    var lengths: Int

    def __init__(out self, mut kit: LinKit, kept: List[Planar], lengths: Planar) raises:
        self.factors = List[Int]()
        self.grams = List[Int]()
        self.lines = List[Int]()
        self.lengths = cp_lent(kit, lengths)
        for k in range(len(kept)):  # driver-loop: over the modes
            var a = cp_lent(kit, kept[k])
            self.factors.append(a)
            self.grams.append(kit.mm(a, a, ta=True))
            self.lines.append(tn_line(kit, a))

    def put(mut self, mut kit: LinKit, mode: Int, a: Int, unit: Bool) raises:
        """Factor `mode` is a, whose lengths are taken out (unit)."""
        var held = a
        if unit:
            self.lengths = tn_column_lengths(kit, a)
            held = tn_over(kit, a, self.lengths)
        self.factors[mode] = held
        self.grams[mode] = kit.mm(held, held, ta=True)
        self.lines[mode] = tn_line(kit, held)

    def gram(self, mut kit: LinKit, mode: Int) raises -> Int:
        """V: the product of the other factors' Gram matrices."""
        var v = -1
        for k in range(len(self.grams)):  # driver-loop: over the modes
            if k != mode:
                v = self.grams[k] if v < 0 else kit.ew(OP_MUL, v, self.grams[k])
        return v


def _least(mut kit: LinKit, m: Int, v: Int, now: Int, l2: Float64, who: String) raises -> Int:
    """A with A (V + mu I) = M + mu A_now (module note)."""
    var rank = kit.r(v)
    var diagonal = kit.strided(v, rank, rank + 1)
    var top = kit.max_of(diagonal)
    var mu = kit.ew(OP_SCALE, top, scalar=CP_EPS)
    var one = kit.eye(rank, rank)
    var ridge = kit.ew(OP_MUL, one, mu)
    var lifted = kit.ew(OP_ADD, v, ridge)
    if l2 > 0.0:
        var more = kit.ew(OP_SCALE, one, scalar=l2)
        lifted = kit.ew(OP_ADD, lifted, more)
    var pulled = kit.ew(OP_MUL, now, mu)
    var right = kit.ew(OP_ADD, m, pulled)
    var turned = kit.transpose(right)
    var singular = False
    var made = kit.gesv(lifted, turned, singular)
    if singular:
        raise tn_refused(who, "a component of every other factor is zero: ask for a smaller rank")
    return kit.transpose(made)


def _rows_by_descent(mut kit: LinKit, m: Int, v: Int, now: Int, passes: Int) raises -> Int:
    """min |.| over A >= 0, from `now`, which is written (module note CP_HALS)."""
    var rows = kit.r(m)
    var rank = kit.c(m)
    var w = kit.ew(OP_MAXS, now, scalar=0.0)
    comptime if IDN_CODE_RESIDENT:
        if kit.resident:
            var dv = kit.device(v)
            var dm = kit.device(m)
            var dw = kit.device(w)
            _ = kit.call(XD_DEV_CODE_ROWS, List[Int](), [dv, dm, dw, 0, rows, rank, passes, 1], [0.0, 0.0])
            return w
    var sweeps = kit.zeros(rows, 1)
    var at_v = kit.addr(v)
    var at_m = kit.addr(m)
    var at_w = kit.addr(w)
    var at_sweeps = kit.addr(sweeps)
    _ = kit.call(XD_LASSO_ROWS, [at_v, at_m, at_w, at_sweeps], [rows, rank, passes, 1], [0.0, 0.0])
    return w


def cp_found(mut kit: LinKit, form: Int, m: Int, v: Int, now: Int, l2: Float64, passes: Int, who: String) raises -> Int:
    """The factor from M, V and itself as it stands."""
    if form == CP_MU:
        var above = kit.ew(OP_MAXS, m, scalar=0.0)
        var below = kit.mm(now, v)
        return kit.ew(OP_MUZ, now, above, below, scalar=1.0)
    if form == CP_HALS:
        return _rows_by_descent(kit, m, v, now, passes)
    return _least(kit, m, v, now, l2, who)


# ---------------------------------------------------------------- drawn rows


struct _Drawn(Movable):
    """Which rows of each factor the sweeps between two looks read: row (sweep, mode, sample) of factor k."""
    var words: List[Float32]
    var modes: Int
    var samples: Int

    def __init__(out self, mut kit: LinKit, dims: List[Int], ask: CpAsk, sweeps: Int, look: Int) raises:
        self.modes = len(dims)
        self.samples = ask.samples
        var n = self.modes
        var draws = ip_draws(kit, sweeps * n * n, ask.samples, ask.seed, CP_SAMPLE_STREAM + look, IP_UNIFORM)
        var p = kit.ptr(draws)
        self.words = List[Float32](capacity=sweeps * n * n * ask.samples)
        for line in range(sweeps * n * n):  # small-loop(the sweeps and the modes: n_samples draws each)
            var wide = dims[line % n]
            for s in range(ask.samples):  # small-loop(the samples asked for)
                var u = Float64(p[unsafe_offset=line * ask.samples + s])
                self.words.append(Float32(min(Int(u * Float64(wide)), wide - 1)))

    def row(self, mut kit: LinKit, sweep: Int, mode: Int, k: Int) raises -> Int:
        """The drawn rows of factor k, as the kit's index row."""
        var made = kit.zeros(1, self.samples)
        var to = kit.ptr(made)
        var first = ((sweep * self.modes + mode) * self.modes + k) * self.samples
        for s in range(self.samples):  # small-loop(the samples asked for)
            to[unsafe_offset=s] = self.words[first + s]
        return made

    def columns(self, mut kit: LinKit, dims: List[Int], sweep: Int, mode: Int) raises -> Int:
        """The columns of mode `mode`'s unfolding that those rows name together."""
        var made = kit.zeros(1, self.samples)
        var to = kit.ptr(made)
        for s in range(self.samples):  # small-loop(the samples asked for)
            var at = 0
            for k in range(self.modes):  # small-loop(the modes)
                if k != mode:
                    at = at * dims[k] + Int(self.words[((sweep * self.modes + mode) * self.modes + k) * self.samples + s])
            to[unsafe_offset=s] = Float32(at)
        return made


def _sampled(mut kit: LinKit, drawn: _Drawn, held: _Sweep, unfolded: Int, dims: List[Int], sweep: Int, mode: Int, now: Int,
             who: String) raises -> Int:
    """Least squares on the drawn rows of Z."""
    var z = -1
    for k in range(len(dims)):  # driver-loop: over the modes
        if k != mode:
            var row = drawn.row(kit, sweep, mode, k)
            var some = kit.take_rows(held.factors[k], row)
            z = some if z < 0 else kit.ew(OP_MUL, z, some)
    var places = drawn.columns(kit, dims, sweep, mode)
    var seen = kit.take_cols_m(unfolded, places, drawn.samples)
    var m = kit.mm(seen, z)
    var v = kit.mm(z, z, ta=True)
    return _least(kit, m, v, now, 0.0, who)


# ---------------------------------------------------------------- the fit


def cp_fit(a: MxIntPtr, x: TnArray, mask: List[TnArray], ask: CpAsk) raises -> CpMade:
    """The decomposition of x, of two axes or more; `mask` one array of x's shape, 1 where a value is known, or none."""
    var dims = x.dims.copy()
    var n = len(dims)
    var all = tn_count(dims)
    var rest = all // dims[0]
    var unit = ask.l2 == 0.0
    var last_free = -1
    for k in range(n):  # small-loop(the modes)
        if not ask.fixed[k]:
            last_free = k
    var kept = List[Planar]()
    var lengths = Planar(0, 0, False)
    var size = Float32(0.0)
    var home = _kit(a)
    try:
        var xk = x.on(home, dims[0], rest)
        if len(mask) > 0:
            var known = mask[0].on(home, dims[0], rest)
            xk = home.ew(OP_MUL, xk, known)
        var whole = tn_length(home, xk)
        size = home.word(whole)
        if size == Float32(0.0):
            raise tn_refused(ask.who, "the tensor is zero: it has no components")
        var sizes = home.constant(Float32(1.0), 1, ask.rank)
        for k in range(n):  # driver-loop: over the modes
            var first = _start(home, xk, dims, k, ask)
            if unit and not ask.fixed[k]:
                var long = tn_column_lengths(home, first)
                first = tn_over(home, first, long)
                sizes = home.ew(OP_MUL, sizes, long)
            kept.append(cp_kept(home, first))
        lengths = cp_kept(home, sizes)
    finally:
        home.close()
    var errors = List[Float32]()
    var step = 0
    var look = 0
    var best = Float32(0.0)
    var idle = 0
    while step < ask.most and last_free >= 0:  # driver-loop: over the looks, CP_LOOK sweeps each
        var sweeps = min(CP_LOOK, ask.most - step)
        var kit = _kit(a)
        try:
            var given = x.on(kit, dims[0], rest)
            var known = -1
            var unknown = -1
            if len(mask) > 0:
                known = mask[0].on(kit, dims[0], rest)
                var ones = kit.constant(Float32(1.0))
                var less = kit.ew(OP_SCALE, known, scalar=-1.0)
                unknown = kit.ew(OP_ADD, less, ones)
                given = kit.ew(OP_MUL, given, known)
            var held = _Sweep(kit, kept, lengths)
            var unfolded = List[Int]()
            var drawn = List[_Drawn]()
            if ask.form == CP_SAMPLED:
                for k in range(n):  # driver-loop: over the modes
                    unfolded.append(tn_unfolded(kit, given, dims, k))
                drawn.append(_Drawn(kit, dims, ask, sweeps, look))
            var gaps = List[Int]()
            for t in range(sweeps):  # driver-loop: over the sweeps
                var xk = given
                if known >= 0:
                    var model = tn_cp_whole(kit, held.factors, held.lengths, ask.who)
                    var filled = kit.ew(OP_MUL, model, unknown)
                    xk = kit.ew(OP_ADD, given, filled)
                if step + t < ask.orthogonalise:
                    for k in range(n):  # driver-loop: over the modes
                        if dims[k] >= ask.rank and not ask.fixed[k]:
                            var r = 0
                            var q = fx_qr(kit, held.factors[k], ask.rank, ask.rank, r)
                            held.put(kit, k, q, False)
                for k in range(n):  # driver-loop: over the modes
                    if ask.fixed[k]:
                        continue
                    var now = held.factors[k]
                    if unit:
                        now = kit.ew(OP_MUL, now, held.lengths)
                    var made: Int
                    if ask.form == CP_SAMPLED:
                        made = _sampled(kit, drawn[0], held, unfolded[k], dims, t, k, now, ask.who)
                    else:
                        var m = tn_mttkrp(kit, xk, dims, held.factors, held.lines, k)
                        var v = held.gram(kit, k)
                        made = cp_found(kit, ask.form, m, v, now, ask.l2, ask.passes, ask.who)
                    held.put(kit, k, made, unit)
                # the error of this sweep, where somebody reads it
                if ask.want_errors or t >= sweeps - 2:
                    var model = tn_cp_whole(kit, held.factors, held.lengths, ask.who)
                    if known >= 0:
                        model = kit.ew(OP_MUL, model, known)
                    gaps.append(tn_apart(kit, given, model))
            var words = kit.words_of(gaps)
            for t in range(len(words)):  # small-loop(a number a sweep)
                words[t] = words[t] / size
                if not (words[t] < Float32(3.0e38)):
                    raise tn_refused(ask.who, "the factors left float32: scale the tensor")
                if ask.want_errors:
                    errors.append(words[t])
            step += sweeps
            look += 1
            var ended = False
            if len(words) > 1:
                var gone = Float64(words[len(words) - 2]) - Float64(words[len(words) - 1])
                if ask.criterion == CP_ABS_REC and gone < 0.0:
                    gone = -gone
                ended = gone < ask.tol
            if ask.stagnation > 0:
                # (a sampled fit's error goes up and down: it ends where no look has found a better one for that long)
                var least = words[len(words) - 1]
                if look == 1 or least < best:
                    best = least
                    idle = 0
                else:
                    idle += sweeps
                ended = idle >= ask.stagnation or Float64(least) < ask.tol
            if ended:
                step = ask.most
            var next = List[Planar]()
            for k in range(n):  # driver-loop: over the modes
                next.append(cp_kept(kit, held.factors[k]))
            var next_lengths = cp_kept(kit, held.lengths)
            swap(kept, next)  # (the words lent above live to the kit's end)
            swap(lengths, next_lengths)
            _ = len(next)
            _ = next_lengths^
        finally:
            kit.close()
    return _arranged(a, kept^, lengths^, errors^, ask, last_free)


def _arranged(a: MxIntPtr, var kept: List[Planar], var lengths: Planar, var errors: List[Float32], ask: CpAsk, last_free: Int) raises -> CpMade:
    """The answer's order, signs and sizes (module note)."""
    var n = len(kept)
    var rank = ask.rank
    var held_still = last_free < 0
    for k in range(n):  # small-loop(the modes)
        held_still = held_still or ask.fixed[k]
    var kit = _kit(a)
    try:
        var factors = List[Int]()
        for k in range(n):  # driver-loop: over the modes
            factors.append(cp_lent(kit, kept[k]))
        var sizes = cp_lent(kit, lengths)
        var weights = kit.constant(Float32(1.0), 1, rank)
        if held_still:
            if last_free >= 0:
                factors[last_free] = kit.ew(OP_MUL, factors[last_free], sizes)
        else:
            for k in range(n):  # driver-loop: over the modes
                var long = tn_column_lengths(kit, factors[k])
                factors[k] = tn_over(kit, factors[k], long)
                sizes = kit.ew(OP_MUL, sizes, long)
            var view = kit.reshape(sizes, 1, rank)
            var p = kit.ptr(view)
            var words = List[Float32](capacity=rank)
            for r in range(rank):  # small-loop(the components)
                words.append(p[unsafe_offset=r])
            var order = cp_descending(words)
            var spread = kit.zeros(1, rank)  # the weights, or the N-th roots of them
            var to = kit.ptr(spread)
            for r in range(rank):  # small-loop(the components)
                var w = words[Int(order[r])]
                if not ask.normalize and w > Float32(0.0):
                    w = identical_exp(identical_log(w) / Float32(n))
                to[unsafe_offset=r] = w
            var left = kit.constant(Float32(1.0), 1, rank)  # the signs the first factor takes
            for back in range(n):  # driver-loop: over the modes, the first one last
                var k = n - 1 - back
                var some = ip_columns(kit, KitPair(factors[k], -1), order, 0, rank).re
                if ask.form == CP_ALS or ask.form == CP_SAMPLED:
                    if k > 0:
                        var signs = kit.absmax_signs(some, True)
                        some = kit.ew(OP_MUL, some, signs)
                        left = kit.ew(OP_MUL, left, signs)
                    else:
                        some = kit.ew(OP_MUL, some, left)
                if not ask.normalize:
                    some = kit.ew(OP_MUL, some, spread)
                factors[k] = some
            if ask.normalize:
                weights = spread
        var made = List[Planar]()
        for k in range(n):  # driver-loop: over the modes
            made.append(cp_kept(kit, factors[k]))
        var weighed = cp_kept(kit, weights)
        _ = len(kept)  # lent to the kit above
        _ = lengths.rows
        return CpMade(made^, weighed^, errors^)
    finally:
        kit.close()


def cp_descending(words: List[Float32]) -> List[Int32]:
    """The places of the words from the largest to the smallest, equal ones as they stand."""
    var order = List[Int32](capacity=len(words))
    for i in range(len(words)):  # small-loop(the components, an insertion each)
        var at = i
        order.append(Int32(i))
        while at > 0 and words[i] > words[Int(order[at - 1])]:
            order[at] = order[at - 1]
            at -= 1
        order[at] = Int32(i)
    return order^


# ---------------------------------------------------------------- a symmetric tensor


def cp_symmetric(a: MxIntPtr, x: TnArray, rank: Int, repeats: Int, iterations: Int, seed: UInt64, who: String) raises -> CpMade:
    """X ~ sum_r w_r v_r o v_r o .., one component after another by the power method (Anandkumar et al. 2014): v <- X(I, v, .., v) over its
    length from `repeats` normal starts at once (one MTTKRP serves them all), the start with the largest X(v, .., v) is iterated again and
    its component taken away. Weights (1, R) in the order found; one factor (I, R)."""
    var dims = x.dims.copy()
    var n = len(dims)
    var wide = dims[0]
    var rest = tn_count(dims) // wide
    var kit = _kit(a)
    try:
        var left = x.on(kit, wide, rest)
        var found = -1
        var sizes = List[Float32]()
        for r in range(rank):  # driver-loop: over the components
            var v = ip_draws(kit, wide, repeats, seed, CP_START_STREAM + r, IP_NORMAL)
            var long = tn_column_lengths(kit, v)
            v = tn_over(kit, v, long)
            for t in range(2 * iterations):  # driver-loop: over the steps, those of every start and then those of the best
                if t == iterations:
                    var scores = _form(kit, left, dims, v)
                    var view = kit.reshape(scores, 1, kit.c(scores))
                    var p = kit.ptr(view)
                    var words = List[Float32](capacity=repeats)
                    for s in range(repeats):  # small-loop(the starts)
                        words.append(p[unsafe_offset=s])
                    var order = cp_descending(words)
                    v = ip_columns(kit, KitPair(v, -1), order, 0, 1).re
                var moved = _applied(kit, left, dims, v)
                var size = tn_column_lengths(kit, moved)
                v = tn_over(kit, moved, size)
            if n % 2 == 0:
                v = tn_signed(kit, v)  # (of an even order v and -v are one component)
            var weight = _form(kit, left, dims, v)
            var shown = kit.reshape(weight, 1, 1)
            sizes.append(kit.word(shown))
            found = v if found < 0 else mx_beside(kit, KitPair(found, -1), KitPair(v, -1)).re
            var same = List[Int](length=n, fill=v)
            var part = tn_cp_whole(kit, same, weight, who)
            left = kit.ew(OP_SUB, left, part)
        var weights = kit.zeros(1, rank)
        var to = kit.ptr(weights)
        for r in range(rank):  # small-loop(the components)
            to[unsafe_offset=r] = sizes[r]
        var made = List[Planar]()
        made.append(cp_kept(kit, found))
        var weighed = cp_kept(kit, weights)
        return CpMade(made^, weighed^, List[Float32]())
    finally:
        kit.close()


def _applied(mut kit: LinKit, x: Int, dims: List[Int], v: Int) raises -> Int:
    """X(I, v, .., v) for every column v."""
    var n = len(dims)
    var same = List[Int](length=n, fill=v)
    var line = tn_line(kit, v)
    var lines = List[Int](length=n, fill=line)
    return tn_mttkrp(kit, x, dims, same, lines, 0)


def _form(mut kit: LinKit, x: Int, dims: List[Int], v: Int) raises -> Int:
    """X(v, .., v) for every column v, a row."""
    var moved = _applied(kit, x, dims, v)
    var each = kit.ew(OP_MUL, moved, v)
    return kit._sum(each, True)
