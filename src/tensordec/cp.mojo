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
              at most `passes` of them from the factor as it stands (a row that no longer moves ends); a mode's penalty is the weight of
              the sum of its factor's entries, the sizes of the components in them and the other factors' columns of length 1
  CP_SAMPLED  CP_ALS on n_samples drawn rows of Z and the same columns of X_(n) (Battaglino, Ballard and Kolda 2018)

BETWEEN UPDATES every column has length 1 and the lengths stand in one row, so V's diagonal is ones. (Not with l2_reg, whose minimum
depends on how a component's size is shared.)

THE LINE SEARCH (`line`; Bro 1998, as Rajih, Comon and Harshman 2008 state it): after sweep t, every second one from CP_LINE_FROM on, the
factors and the lengths go on along the way that the sweep took them, t^(1/3) times as far, and stay there where the tensor they make is
nearer. Which it is is decided where the two errors lie: no word comes home for it.

THE START. 'svd': the leading left singular vectors of every unfolding, uniform numbers of the seed's stream in the columns past their
number, all of them without their signs for a factor that is nowhere negative, found as `svd` says (steps.mojo `tn_right`); 'random':
uniform numbers; or the caller's factors. THE END: every CP_LOOK sweeps the host reads the errors of the last two and the smallest diagonal word its solves met, in one copy; it ends where the errors
differ by less than tol.

THE ANSWER'S ORDER AND SIGNS are fixed: the components by descending weight (equal ones as they stand), in every factor but the first the
largest entry of a column positive, and the first takes what signs are left. Without normalize_factors the weights are ones and every factor
has the N-th part of a component's size. With fixed modes nothing is moved: the last free factor holds the sizes.

A SPARSE PART (`spikes` numbers; the tensor is then the model and the part together): what the tensor has beside the model, where that is largest,
and 0 elsewhere. Each sweep but the first fits the tensor less that part of the model before it, so neither step makes the distance larger.

MISSING VALUES (mask) are filled from the model at the start of each sweep. CARE: what no sweep changes (the tensor, the mask, a sampled
fit's unfoldings) goes to the column once and is read there by every look's kit; between two looks a kit of its own, given back at its end;
the drawn rows of a look go up in one copy; a solve does not wait (steps.mojo `tn_solved`). The loops are over sweeps and modes. No state."""
from checks.numerics import identical_exp, identical_log
from decomposition.factor_fn_run import fx_qr
from decomposition.planar_kit import KitPair, MxIntPtr, mx_beside, mx_keep, mx_lend
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import IP_NORMAL, IP_UNIFORM, ip_columns, ip_draws
from interpolative.norm_estimate import _seen
from tensordec.steps import (
    TN_TRUNCATED, TnArray, tn_apart, tn_column_lengths, tn_count, tn_cp_whole, tn_largest, tn_leading, tn_length, tn_line, tn_mttkrp, tn_over, tn_permuted,
    tn_refused, tn_rows, tn_signed, tn_solved,
)
from x_decomp.cells import OP_FMA, OP_GTS, OP_MAXS, OP_MIN, OP_MUZ
from x_decomp.descriptor_schema import XD_DEV_CODE_ROWS, XD_LASSO_ROWS
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_ADD, OP_ADDS, OP_AXPY, OP_MUL, OP_SCALE, OP_SUB
from x_decomp.resident_flags import IDN_CODE_RESIDENT

comptime CP_ALS = 0
comptime CP_MU = 1
comptime CP_HALS = 2
comptime CP_SAMPLED = 3
#: the starts
comptime CP_SVD = 0
comptime CP_RANDOM = 1
#: the rounds of coordinate descent a row takes at most in a sweep, and with `exact`
comptime CP_PASSES = 10
comptime CP_PASSES_EXACT = 5000
#: cvg_criterion: the change of the error, without its sign or with it
comptime CP_ABS_REC = 0
comptime CP_REC = 1
#: the sweeps between two looks at the error
comptime CP_LOOK = 8
#: the first sweep that a line search follows
comptime CP_LINE_FROM = 6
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
    var svd: Int            # steps.mojo TN_TRUNCATED, TN_SYMEIG, TN_RANDOMIZED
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
    var line: Bool
    var fixed: List[Bool]
    var given: List[TnArray]
    var signless: List[Bool]    # the modes whose factor is nowhere negative; none: as the form has it
    var penalties: List[Float64]  # of CP_HALS, a mode each: the weight of a factor's sum; none: 0
    var spikes: Int             # the numbers of the sparse part beside the model; -1: there is none

    def __init__(out self, who: String, form: Int, rank: Int):
        self.who = who.copy()
        self.form = form
        self.rank = rank
        self.most = 100
        self.start = CP_SVD
        self.svd = TN_TRUNCATED
        self.tol = 1e-8
        self.seed = UInt64(0)
        self.normalize = False
        self.orthogonalise = 0
        self.l2 = 0.0
        self.criterion = CP_ABS_REC
        self.want_errors = False
        self.passes = CP_PASSES
        self.samples = 0
        self.stagnation = 0
        self.line = False
        self.fixed = List[Bool]()
        self.given = List[TnArray]()
        self.signless = List[Bool]()
        self.penalties = List[Float64]()
        self.spikes = -1

    def signed_mode(self) -> Int:
        """The first mode whose factor may be negative, which takes the signs the others leave; -1: none may."""
        for k in range(len(self.fixed)):  # small-loop(the modes)
            if not self.nonnegative(k):
                return k
        return -1

    def nonnegative(self, mode: Int) -> Bool:
        """Whether the mode's factor is nowhere negative."""
        if len(self.signless) > 0:
            return self.signless[mode]
        return self.form == CP_MU or self.form == CP_HALS


struct CpMade(Movable):
    """The factors (I_n, R) and the weights (1, R), where the fit left them, the error of every sweep asked for, and the sparse part (I_1, the
    others) of a fit that has one."""
    var factors: List[Planar]
    var weights: Planar
    var errors: List[Float32]
    var sparse: Planar

    def __init__(out self, var factors: List[Planar], var weights: Planar, var errors: List[Float32]):
        self.sparse = Planar(0, 0, False)
        self.factors = factors^
        self.weights = weights^
        self.errors = errors^


def cp_lent(mut kit: LinKit, p: Planar) raises -> Int:
    """A real matrix kept between two kits, on this one. The caller names p after the kit's last read."""
    return mx_lend(kit, p, keep_im=False).re


def cp_kept(mut kit: LinKit, m: Int) raises -> Planar:
    return mx_keep(kit, KitPair(m, -1))


# ---------------------------------------------------------------- what no sweep changes


struct CpData(Movable):
    """The tensor, 0 where a value is missing, the mask and 1 less the mask (-1: none), on the kit of the whole fit; a look's kit reads
    them where they lie."""
    var x: Int
    var known: Int
    var unknown: Int
    var spikes: Int  # CpAsk.spikes

    def __init__(out self, mut home: LinKit, x: TnArray, mask: List[TnArray], rows: Int, cols: Int, spikes: Int) raises:
        self.spikes = spikes
        self.x = x.on(home, rows, cols)
        self.known = -1
        self.unknown = -1
        if len(mask) > 0:
            self.known = mask[0].on(home, rows, cols)
            self.x = home.ew(OP_MUL, self.x, self.known)
            var less = home.ew(OP_SCALE, self.known, scalar=-1.0)
            self.unknown = home.ew(OP_ADDS, less, scalar=1.0)

    def __init__(out self, mut home: LinKit, mut kit: LinKit, at_home: CpData) raises:
        """`at_home`, read by `kit`: no copy."""
        self.spikes = at_home.spikes
        self.x = _seen(home, kit, at_home.x)
        self.known = _seen(home, kit, at_home.known) if at_home.known >= 0 else -1
        self.unknown = _seen(home, kit, at_home.unknown) if at_home.unknown >= 0 else -1

    def filled(self, mut kit: LinKit, model: Int) raises -> Int:
        """The tensor with the model's values where its own are missing."""
        var theirs = kit.ew(OP_MUL, model, self.unknown)
        return kit.ew(OP_ADD, self.x, theirs)

    def beside(self, mut kit: LinKit, model: Int) raises -> Int:
        """What the known values are beside the model's, 0 where none is known."""
        var some = model if self.known < 0 else kit.ew(OP_MUL, model, self.known)
        return kit.ew(OP_SUB, self.x, some)

    def gap(self, mut kit: LinKit, model: Int) raises -> Int:
        """How far the known values are from the model's, and from the sparse part's beside it, 1 x 1."""
        if self.spikes >= 0:
            var left = self.beside(kit, model)
            var sparse = tn_largest(kit, left, self.spikes)
            return tn_apart(kit, left, sparse)
        if self.known < 0:
            return tn_apart(kit, self.x, model)
        var some = kit.ew(OP_MUL, model, self.known)
        return tn_apart(kit, self.x, some)


# ---------------------------------------------------------------- the start


def _start(mut kit: LinKit, x: Int, dims: List[Int], mode: Int, ask: CpAsk) raises -> Int:
    """Factor `mode` before the first sweep, (I, R)."""
    if len(ask.given) > 0:
        return ask.given[mode].on(kit, dims[mode], ask.rank)
    if ask.start == CP_RANDOM:
        return ip_draws(kit, dims[mode], ask.rank, ask.seed, CP_START_STREAM + mode, IP_UNIFORM)
    var made = tn_leading(kit, x, dims, mode, ask.rank, ask.svd, ask.seed)
    made = cp_filled_up(kit, made, mode, ask)
    if ask.nonnegative(mode):
        made = kit.ew(OP_ABS, made)
    return made


def _turned_start(mut kit: LinKit, x: Int, dims: List[Int], ask: CpAsk, mut starts: List[Int]) raises:
    """Of a fit that holds some factors nonnegative and not others: each component's sign, in the first factor that may be negative, as the tensor
    has it. Against the other sign the best nonnegative factor is 0, from which no sweep comes back."""
    var mode = ask.signed_mode()
    if mode < 0:
        return
    var lines = List[Int]()
    for k in range(len(dims)):  # driver-loop: over the modes
        lines.append(tn_line(kit, starts[k]))
    var m = tn_mttkrp(kit, x, dims, starts, lines, mode)
    var each = kit.ew(OP_MUL, m, starts[mode])
    var sums = kit._sum(each, True)
    var turned = kit.ew(OP_SCALE, sums, scalar=-1.0)
    var wrong = kit.ew(OP_GTS, turned, scalar=0.0)
    var twice = kit.ew(OP_SCALE, wrong, scalar=-2.0)
    var signs = kit.ew(OP_ADDS, twice, scalar=1.0)
    starts[mode] = kit.ew(OP_MUL, starts[mode], signs)


def cp_filled_up(mut kit: LinKit, made: Int, mode: Int, ask: CpAsk) raises -> Int:
    """`made` with uniform numbers of the mode's stream in the columns it lacks to the rank."""
    var have = kit.c(made)
    if have >= ask.rank:
        return made
    var more = ip_draws(kit, kit.r(made), ask.rank - have, ask.seed, CP_START_STREAM + mode, IP_UNIFORM)
    return mx_beside(kit, KitPair(made, -1), KitPair(more, -1)).re


# ---------------------------------------------------------------- one factor


struct CpSweep(Movable):
    """The factors of one kit: unit columns (or, with l2_reg, as they are), their lengths, their Gram matrices and their `tn_line`s."""
    var factors: List[Int]
    var grams: List[Int]
    var lines: List[Int]
    var lengths: Int
    var one: Int    # the identity of the kit's least squares
    var least: Int  # the smallest of the largest diagonal words they met, 1 x 1; -1: none was made

    def __init__(out self, mut kit: LinKit, kept: List[Planar], lengths: Planar, rank: Int) raises:
        self.factors = List[Int]()
        self.grams = List[Int]()
        self.lines = List[Int]()
        self.lengths = cp_lent(kit, lengths)
        self.one = kit.eye(rank, rank)
        self.least = -1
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


def _least(mut kit: LinKit, mut held: CpSweep, m: Int, v: Int, now: Int, l2: Float64) raises -> Int:
    """A with A (V + mu I) = M + mu A_now (module note). V is a product of Gram matrices, so the matrix has no zero pivot unless V is
    all zeros: V's largest diagonal word says so, and the look reads the smallest of them."""
    var diagonal = kit.ew(OP_MUL, v, held.one)
    var top = kit.max_of(diagonal)
    held.least = top if held.least < 0 else kit.ew(OP_MIN, top, held.least)  # (a top that is no number leaves it)
    var mu = kit.ew(OP_SCALE, top, scalar=CP_EPS)
    var lifted = kit.ew(OP_FMA, held.one, mu, v)
    if l2 > 0.0:
        var more = kit.ew(OP_SCALE, held.one, scalar=l2)
        lifted = kit.ew(OP_ADD, lifted, more)
    var right = kit.ew(OP_FMA, now, mu, m)
    var turned = kit.transpose(right)
    var made = tn_solved(kit, lifted, turned)
    return kit.transpose(made)


def _rows_by_descent(mut kit: LinKit, m: Int, v: Int, now: Int, passes: Int, penalty: Float64) raises -> Int:
    """min |.|^2 / 2 + penalty sum A over A >= 0, from `now`, which is written (module note CP_HALS)."""
    var rows = kit.r(m)
    var rank = kit.c(m)
    var w = kit.ew(OP_MAXS, now, scalar=0.0)
    comptime if IDN_CODE_RESIDENT:
        if kit.resident:
            var dv = kit.device(v)
            var dm = kit.device(m)
            var dw = kit.device(w)
            _ = kit.call(XD_DEV_CODE_ROWS, List[Int](), [dv, dm, dw, 0, rows, rank, passes, 1], [penalty, 0.0])
            return w
    var sweeps = kit.zeros(rows, 1)
    var at_v = kit.addr(v)
    var at_m = kit.addr(m)
    var at_w = kit.addr(w)
    var at_sweeps = kit.addr(sweeps)
    _ = kit.call(XD_LASSO_ROWS, [at_v, at_m, at_w, at_sweeps], [rows, rank, passes, 1], [penalty, 0.0])
    return w


def cp_found(mut kit: LinKit, mut held: CpSweep, ask: CpAsk, mode: Int, m: Int, v: Int, now: Int) raises -> Int:
    """Factor `mode` from M, V and itself as it stands."""
    if ask.form == CP_MU:
        var above = kit.ew(OP_MAXS, m, scalar=0.0)
        var below = kit.mm(now, v)
        return kit.ew(OP_MUZ, now, above, below, scalar=1.0)
    if ask.nonnegative(mode):
        return _rows_by_descent(kit, m, v, now, ask.passes, ask.penalties[mode] if len(ask.penalties) > 0 else 0.0)
    return _least(kit, held, m, v, now, ask.l2)


def cp_swept(mut kit: LinKit, mut held: CpSweep, x: Int, dims: List[Int], ask: CpAsk) raises:
    """One sweep: every free factor from the others, one mode after another."""
    var unit = ask.l2 == 0.0
    for k in range(len(dims)):  # driver-loop: over the modes
        if ask.fixed[k]:
            continue
        var now = held.factors[k]
        if unit:
            now = kit.ew(OP_MUL, now, held.lengths)
        var m = tn_mttkrp(kit, x, dims, held.factors, held.lines, k)
        var v = held.gram(kit, k)
        var made = cp_found(kit, held, ask, k, m, v, now)
        held.put(kit, k, made, unit)


# ---------------------------------------------------------------- drawn rows


struct _Drawn(Movable):
    """Which rows of each factor the sweeps between two looks read, and which columns of the unfolding those name together: one index row
    of the kit, for every sweep and mode a run of n_samples words a factor and one more for the columns."""
    var index: Int
    var modes: Int
    var samples: Int

    def __init__(out self, mut kit: LinKit, dims: List[Int], ask: CpAsk, sweeps: Int, look: Int) raises:
        self.modes = len(dims)
        self.samples = ask.samples
        var n = self.modes
        var s = ask.samples
        var draws = ip_draws(kit, sweeps * n * n, s, ask.seed, CP_SAMPLE_STREAM + look, IP_UNIFORM)
        self.index = kit.zeros(1, sweeps * n * (n + 1) * s)
        var p = kit.ptr(draws)
        var to = kit.ptr(self.index)
        for block in range(sweeps * n):  # small-loop(the sweeps and the modes)
            var mode = block % n
            for i in range(s):  # small-loop(the samples asked for)
                var at = 0
                for k in range(n):  # small-loop(the modes)
                    var u = Float64(p[unsafe_offset=(block * n + k) * s + i])
                    var row = min(Int(u * Float64(dims[k])), dims[k] - 1)
                    to[unsafe_offset=(block * (n + 1) + k) * s + i] = Float32(row)
                    if k != mode:
                        at = at * dims[k] + row
                to[unsafe_offset=(block * (n + 1) + n) * s + i] = Float32(at)

    def rows(self, mut kit: LinKit, m: Int, sweep: Int, mode: Int, which: Int) raises -> Int:
        """The rows of m that run `which` of the sweep and mode names (which: a factor's number, or the modes' count)."""
        var first = ((sweep * self.modes + mode) * (self.modes + 1) + which) * self.samples
        return tn_rows(kit, m, self.index, first, self.samples)


def cp_fitted_on_rows(mut kit: LinKit, mut held: CpSweep, drawn: _Drawn, turned: List[Int], mode: Int, sweep: Int) raises:
    """Factor `mode` by least squares on the drawn rows of Z; `turned`: every unfolding's transpose."""
    var z = -1
    for k in range(len(turned)):  # driver-loop: over the modes
        if k != mode:
            var some = drawn.rows(kit, held.factors[k], sweep, mode, k)
            z = some if z < 0 else kit.ew(OP_MUL, z, some)
    var seen = drawn.rows(kit, turned[mode], sweep, mode, len(turned))
    var m = kit.mm(seen, z, ta=True)
    var v = kit.mm(z, z, ta=True)
    var now = kit.ew(OP_MUL, held.factors[mode], held.lengths)
    var made = _least(kit, held, m, v, now, 0.0)
    held.put(kit, mode, made, True)


def _swept_on_rows(mut kit: LinKit, mut held: CpSweep, drawn: _Drawn, turned: List[Int], dims: List[Int], sweep: Int, ask: CpAsk) raises:
    """`cp_swept` on drawn rows."""
    for mode in range(len(dims)):  # driver-loop: over the modes
        if not ask.fixed[mode]:
            cp_fitted_on_rows(kit, held, drawn, turned, mode, sweep)


# ---------------------------------------------------------------- the line search


struct CpAhead(Movable):
    """The factors and the lengths sweep^(1/3) times as far from where the sweep began (module note), a length and a factor that is nowhere
    negative to 0 at most, and the steps from here to there."""
    var factors: List[Int]
    var lengths: Int
    var steps: List[Int]
    var longer: Int

    def __init__(out self, mut kit: LinKit, held: CpSweep, before: List[Int], before_lengths: Int, sweep: Int, ask: CpAsk) raises:
        var by = Float64(identical_exp(identical_log(Float32(sweep)) / Float32(3.0))) - 1.0
        var steps = List[Int]()
        var there = List[Int]()
        for k in range(len(before)):  # driver-loop: over the modes
            var way = kit.ew(OP_SUB, held.factors[k], before[k])
            var at = kit.ew(OP_AXPY, held.factors[k], way, scalar=by)
            if ask.nonnegative(k):
                at = kit.ew(OP_MAXS, at, scalar=0.0)
            steps.append(kit.ew(OP_SUB, at, held.factors[k]))
            there.append(at)
        var longer = kit.ew(OP_SUB, held.lengths, before_lengths)
        var there_lengths = kit.ew(OP_AXPY, held.lengths, longer, scalar=by)
        there_lengths = kit.ew(OP_MAXS, there_lengths, scalar=0.0)  # (a length ends at 0)
        longer = kit.ew(OP_SUB, there_lengths, held.lengths)
        self.factors = there^
        self.lengths = there_lengths
        self.steps = steps^
        self.longer = longer

    def taken(self, mut kit: LinKit, mut held: CpSweep, here: Int, there: Int) raises -> Int:
        """1, and `held` goes there, where the error `there` is below the error `here`; else 0, and it stays."""
        var nearer = kit.ew(OP_SUB, here, there)
        var yes = kit.ew(OP_GTS, nearer, scalar=0.0)  # (0 too where the numbers there are none)
        for k in range(len(self.steps)):  # driver-loop: over the modes
            var moved = kit.ew(OP_FMA, self.steps[k], yes, held.factors[k])
            held.put(kit, k, moved, False)
        held.lengths = kit.ew(OP_FMA, self.longer, yes, held.lengths)
        return yes


def _ahead(mut kit: LinKit, mut held: CpSweep, before: List[Int], before_lengths: Int, data: CpData, sweep: Int, ask: CpAsk) raises:
    """`held` goes on along its way if the tensor made there is nearer."""
    var ahead = CpAhead(kit, held, before, before_lengths, sweep, ask)
    var here_model = tn_cp_whole(kit, held.factors, held.lengths, ask.who)
    var here = data.gap(kit, here_model)
    var there_model = tn_cp_whole(kit, ahead.factors, ahead.lengths, ask.who)
    var there = data.gap(kit, there_model)
    _ = ahead.taken(kit, held, here, there)


# ---------------------------------------------------------------- the fit


def cp_words(mut kit: LinKit, gaps: List[Int], held: CpSweep, size: Float32, who: String) raises -> List[Float32]:
    """The errors `gaps` over the tensor's size, and the look's refusals: one copy home."""
    var asked = gaps.copy()
    if held.least >= 0:
        asked.append(held.least)
    var words = kit.words_of(asked)
    if held.least >= 0:
        var least = words.pop()
        if least == Float32(0.0):
            raise tn_refused(who, "a component of every other factor is zero: ask for a smaller rank")
    for t in range(len(words)):  # small-loop(a number a sweep)
        words[t] = words[t] / size
        if not (words[t] < Float32(3.0e38)):
            raise tn_refused(who, "the factors left float32: scale the tensor")
    return words^


struct CpPath(Movable):
    """What the gradient of a sampled fit goes back along (lane w1432; tensordec/unrolled.mojo), kept where `keeps`: the factors and the lengths
    each look began with, then the last ones, and the sweeps of each."""
    var keeps: Bool
    var factors: List[List[Planar]]
    var lengths: List[Planar]
    var sweeps: List[Int]

    def __init__(out self, keeps: Bool):
        self.keeps = keeps
        self.factors = List[List[Planar]]()
        self.lengths = List[Planar]()
        self.sweeps = List[Int]()


def cp_fit(a: MxIntPtr, x: TnArray, mask: List[TnArray], ask: CpAsk, mut path: CpPath) raises -> CpMade:
    """The decomposition of x, of two axes or more; `mask` one array of x's shape, 1 where a value is known, or none. `path`: what is kept of the
    way; of a fit that keeps it nothing but the errors is answered."""
    var dims = x.dims.copy()
    var n = len(dims)
    var rest = tn_count(dims) // dims[0]
    var unit = ask.l2 == 0.0
    var last_free = -1
    for k in range(n):  # small-loop(the modes)
        if not ask.fixed[k]:
            last_free = k
    var kept = List[Planar]()
    var lengths = Planar(0, 0, False)
    var errors = List[Float32]()
    var sparse = Planar(0, 0, False)
    var home = _kit(a)
    try:
        var whole = CpData(home, x, mask, dims[0], rest, ask.spikes)
        var long = tn_length(home, whole.x)
        var size = home.word(long)
        if size == Float32(0.0):
            raise tn_refused(ask.who, "the tensor is zero: it has no components")
        var sizes = home.constant(Float32(1.0), 1, ask.rank)
        var turned = List[Int]()
        var starts = List[Int]()
        for k in range(n):  # driver-loop: over the modes
            starts.append(_start(home, whole.x, dims, k, ask))
        if ask.form == CP_HALS and len(ask.given) == 0:
            _turned_start(home, whole.x, dims, ask, starts)
        for k in range(n):  # driver-loop: over the modes
            var first = starts[k]
            if unit and not ask.fixed[k]:
                var columns = tn_column_lengths(home, first)
                first = tn_over(home, first, columns)
                sizes = home.ew(OP_MUL, sizes, columns)
            kept.append(cp_kept(home, first))
            if ask.form == CP_SAMPLED:
                var order = List[Int]()
                for j in range(n):  # small-loop(the modes)
                    if j != k:
                        order.append(j)
                order.append(k)
                turned.append(tn_permuted(home, whole.x, dims, order, home.n(whole.x) // dims[k], dims[k]))
        lengths = cp_kept(home, sizes)
        var step = 0
        var look = 0
        var best = Float32(0.0)
        var idle = 0
        while step < ask.most and last_free >= 0:  # driver-loop: over the looks, CP_LOOK sweeps each
            var sweeps = min(CP_LOOK, ask.most - step)
            var kit = _kit(a)
            try:
                var data = CpData(home, kit, whole)
                var held = CpSweep(kit, kept, lengths, ask.rank)
                if path.keeps:
                    var began = List[Planar]()
                    for k in range(n):  # driver-loop: over the modes
                        began.append(cp_kept(kit, held.factors[k]))
                    path.factors.append(began^)
                    path.lengths.append(cp_kept(kit, held.lengths))
                    path.sweeps.append(sweeps)
                var here = List[Int]()
                var drawn = List[_Drawn]()
                if ask.form == CP_SAMPLED:
                    for k in range(n):  # driver-loop: over the modes
                        here.append(_seen(home, kit, turned[k]))
                    drawn.append(_Drawn(kit, dims, ask, sweeps, look))
                var gaps = List[Int]()
                for t in range(sweeps):  # driver-loop: over the sweeps
                    var xk = data.x
                    if data.known >= 0:
                        var model = tn_cp_whole(kit, held.factors, held.lengths, ask.who)
                        xk = data.filled(kit, model)
                    if data.spikes >= 0 and step + t > 0:  # (the start has no sizes yet: the first sweep is of the whole tensor)
                        var model = tn_cp_whole(kit, held.factors, held.lengths, ask.who)
                        var left = data.beside(kit, model)
                        var part = tn_largest(kit, left, data.spikes)
                        xk = kit.ew(OP_SUB, xk, part)
                    if step + t < ask.orthogonalise:
                        for k in range(n):  # driver-loop: over the modes
                            if dims[k] >= ask.rank and not ask.fixed[k]:
                                var r = 0
                                var q = fx_qr(kit, held.factors[k], ask.rank, ask.rank, r)
                                held.put(kit, k, q, False)
                    var before = held.factors.copy()
                    var before_lengths = held.lengths
                    if ask.form == CP_SAMPLED:
                        _swept_on_rows(kit, held, drawn[0], here, dims, t, ask)
                    else:
                        cp_swept(kit, held, xk, dims, ask)
                    var sweep = step + t + 1
                    if ask.line and sweep >= CP_LINE_FROM and sweep % 2 == 0:
                        _ahead(kit, held, before, before_lengths, data, sweep, ask)
                    # the error of this sweep, where somebody reads it
                    if ask.want_errors or t >= sweeps - 2:
                        var model = tn_cp_whole(kit, held.factors, held.lengths, ask.who)
                        gaps.append(data.gap(kit, model))
                var words = cp_words(kit, gaps, held, size, ask.who)
                if ask.want_errors:
                    errors.extend(Span(words))
                step += sweeps
                look += 1
                var ended = cp_ended(words, ask)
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
                cp_keep(kit, held, kept, lengths)
            finally:
                kit.close()
        if ask.spikes >= 0:
            var last = List[Int]()
            for k in range(n):  # driver-loop: over the modes
                last.append(cp_lent(home, kept[k]))
            var by = cp_lent(home, lengths)
            var model = tn_cp_whole(home, last, by, ask.who)
            var left = whole.beside(home, model)
            var found = tn_largest(home, left, ask.spikes)
            sparse = cp_kept(home, found)
    finally:
        home.close()
    if path.keeps:
        path.factors.append(kept^)
        path.lengths.append(lengths^)
        return CpMade(List[Planar](), Planar(0, 0, False), errors^)
    var made = cp_arranged(a, kept^, lengths^, errors^, ask, last_free)
    swap(made.sparse, sparse)
    return made^


def cp_ended(words: List[Float32], ask: CpAsk) -> Bool:
    """Whether the last two errors differ by less than tol."""
    if len(words) < 2:
        return False
    var gone = Float64(words[len(words) - 2]) - Float64(words[len(words) - 1])
    if ask.criterion == CP_ABS_REC and gone < 0.0:
        gone = -gone
    return gone < ask.tol


def cp_keep(mut kit: LinKit, held: CpSweep, mut kept: List[Planar], mut lengths: Planar) raises:
    """The factors and their lengths for the next kit, in the place of those this one began with."""
    var next = List[Planar]()
    for k in range(len(held.factors)):  # driver-loop: over the modes
        next.append(cp_kept(kit, held.factors[k]))
    var next_lengths = cp_kept(kit, held.lengths)
    swap(kept, next)  # (this kit's last read of the words lent to it was above)
    swap(lengths, next_lengths)
    _ = len(next)
    _ = next_lengths.rows


def cp_arranged(a: MxIntPtr, var kept: List[Planar], var lengths: Planar, var errors: List[Float32], ask: CpAsk, last_free: Int) raises -> CpMade:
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
            var left = kit.constant(Float32(1.0), 1, rank)  # the signs the first factor that may be negative takes
            var takes = 0 if ask.form == CP_ALS or ask.form == CP_SAMPLED else ask.signed_mode()
            for back in range(n):  # driver-loop: over the modes, the first one last
                var k = n - 1 - back
                var some = ip_columns(kit, KitPair(factors[k], -1), order, 0, rank).re
                if k == takes:
                    some = kit.ew(OP_MUL, some, left)
                elif takes >= 0 and not ask.nonnegative(k):
                    var signs = kit.absmax_signs(some, True)
                    some = kit.ew(OP_MUL, some, signs)
                    left = kit.ew(OP_MUL, left, signs)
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
        var sizes = List[Int]()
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
            sizes.append(kit.reshape(weight, 1, 1))
            found = v if found < 0 else mx_beside(kit, KitPair(found, -1), KitPair(v, -1)).re
            var same = List[Int](length=n, fill=v)
            var part = tn_cp_whole(kit, same, weight, who)
            left = kit.ew(OP_SUB, left, part)
        var words = kit.words_of(sizes)
        var weights = kit.zeros(1, rank)
        var to = kit.ptr(weights)
        for r in range(rank):  # small-loop(the components)
            to[unsafe_offset=r] = words[r]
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
