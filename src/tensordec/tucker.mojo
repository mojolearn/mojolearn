# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TUCKER'S DECOMPOSITION (lane w1362, 2026-12-31): X ~ G x_1 U_1 x_2 U_2 .., a smaller core and a factor for every mode asked for.

  HOSVD      U_n the leading left singular vectors of X's mode n unfolding, G = X x U' (De Lathauwer, De Moor and Vandewalle 2000)
  HOOI       from there, or from orthonormal random factors, one mode after another: U_n the leading left singular vectors of X times
             the other factors' transposes (the same authors' higher-order orthogonal iteration), until the error's change is below tol
  nonnegative  the multiplicative updates of Kim and Choi (2007) for every factor and then the core, from the sizes of the HOSVD's
             entries

Every singular vector has its largest entry positive. The error is |X - G x U| / |X|, made of the difference itself: float32 cannot
tell |X|^2 from |G|^2 where the fit is good.
CARE: the tensor and the mask go to the column once, and every look's kit reads them there (cp.mojo `CpData`). TK_LOOK sweeps have a kit
of their own, given back at its end; the error is made for the last two of them alone, unless every sweep's is asked for, and comes home
in one copy at their end, beside what the singular value decompositions decide by. No state."""
from decomposition.factor_fn_run import fx_qr
from decomposition.planar_kit import MxIntPtr
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import IP_UNIFORM, ip_draws
from tensordec.cp import CP_RANDOM, CP_START_STREAM, CpData, cp_kept, cp_lent
from tensordec.steps import (
    TN_TRUNCATED, TnArray, tn_column_lengths, tn_count, tn_leading, tn_length, tn_mode, tn_over, tn_refused, tn_unfolded,
)
from x_decomp.cells import OP_MUZ
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_MUL

#: the sweeps between two looks at the error
comptime TK_LOOK = 4


struct TkAsk(Movable):
    """One call's settings. modes[k] is the mode of factor k, ranks[k] its columns."""
    var who: String
    var modes: List[Int]
    var ranks: List[Int]
    var most: Int
    var start: Int
    var svd: Int  # steps.mojo TN_TRUNCATED, TN_SYMEIG, TN_RANDOMIZED: of the start and of every sweep
    var tol: Float64
    var seed: UInt64
    var fixed: List[Bool]
    var given: List[TnArray]
    var nonnegative: Bool
    var normalize: Bool
    var want_errors: Bool

    def __init__(out self, who: String, var modes: List[Int], var ranks: List[Int]):
        self.who = who.copy()
        self.fixed = List[Bool](length=len(modes), fill=False)
        self.modes = modes^
        self.ranks = ranks^
        self.most = 100
        self.start = 0
        self.svd = TN_TRUNCATED
        self.tol = 1e-4
        self.seed = UInt64(0)
        self.given = List[TnArray]()
        self.nonnegative = False
        self.normalize = False
        self.want_errors = False


struct TkMade(Movable):
    """The core (its first axis by the others), its extents, the factors, and the error after every sweep, where they were asked for."""
    var core: Planar
    var dims: List[Int]
    var factors: List[Planar]
    var errors: List[Float32]

    def __init__(out self, var core: Planar, var dims: List[Int], var factors: List[Planar], var errors: List[Float32]):
        self.core = core^
        self.dims = dims^
        self.factors = factors^
        self.errors = errors^


def tk_times(mut kit: LinKit, x: Int, mut dims: List[Int], factors: List[Int], modes: List[Int], skip: Int, turned: Bool) raises -> Int:
    """x times every factor (turned: its transpose) along its mode, but factor `skip`; `dims` becomes the answer's."""
    var t = x
    for k in range(len(factors)):  # driver-loop: over the modes
        if k != skip:
            t = tn_mode(kit, t, dims, modes[k], factors[k], turned)
    return t


def _model(mut kit: LinKit, g: Int, core_dims: List[Int], factors: List[Int], modes: List[Int], rows: Int, cols: Int) raises -> Int:
    """The tensor of the core and the factors."""
    var at = core_dims.copy()
    var made = tk_times(kit, g, at, factors, modes, -1, False)
    return kit.reshape(made, rows, cols)


def _start(mut kit: LinKit, x: Int, dims: List[Int], k: Int, ask: TkAsk) raises -> Int:
    var mode = ask.modes[k]
    if len(ask.given) > 0:
        return ask.given[k].on(kit, dims[mode], ask.ranks[k])
    if ask.start == CP_RANDOM:
        var draws = ip_draws(kit, dims[mode], ask.ranks[k], ask.seed, CP_START_STREAM + mode, IP_UNIFORM)
        if ask.nonnegative:
            return draws
        var r = 0
        return fx_qr(kit, draws, ask.ranks[k], ask.ranks[k], r)
    var made = tn_leading(kit, x, dims, mode, ask.ranks[k], ask.svd, ask.seed)
    if kit.c(made) < ask.ranks[k]:
        raise tn_refused(ask.who, "mode " + String(mode) + "'s unfolding has " + String(kit.c(made)) + " singular vectors, fewer than the rank "
            + String(ask.ranks[k]))
    return made


def tk_fit(a: MxIntPtr, x: TnArray, mask: List[TnArray], ask: TkAsk) raises -> TkMade:
    """The decomposition of x (module note); `mask` one array of x's shape, 1 where a value is known, or none."""
    var dims = x.dims.copy()
    var n = len(ask.modes)
    var rows = dims[0]
    var rest = tn_count(dims) // rows
    var kept = List[Planar]()
    var core = Planar(0, 0, False)
    var core_dims = dims.copy()
    var errors = List[Float32]()
    var free = False
    for k in range(n):  # small-loop(the modes)
        free = free or not ask.fixed[k]
    var home = _kit(a)
    try:
        var whole = CpData(home, x, mask, rows, rest, -1)
        var long = tn_length(home, whole.x)
        var size = home.word(long)
        if size == Float32(0.0):
            raise tn_refused(ask.who, "the tensor is zero: it has no factors")
        var first = List[Int]()
        for k in range(n):  # driver-loop: over the modes
            first.append(_start(home, whole.x, dims, k, ask))
        var g0 = tk_times(home, whole.x, core_dims, first, ask.modes, -1, True)
        if ask.nonnegative:
            g0 = home.ew(OP_ABS, g0)
            for k in range(n):  # driver-loop: over the modes
                first[k] = home.ew(OP_ABS, first[k])
        var flat0 = home.reshape(g0, core_dims[0], home.n(g0) // core_dims[0])
        core = cp_kept(home, flat0)
        for k in range(n):  # driver-loop: over the modes
            kept.append(cp_kept(home, first[k]))
        var step = 0
        while step < ask.most and free:  # driver-loop: over the looks, TK_LOOK sweeps each
            var sweeps = min(TK_LOOK, ask.most - step)
            var kit = _kit(a)
            try:
                var data = CpData(home, kit, whole)
                var factors = List[Int]()
                for k in range(n):  # driver-loop: over the modes
                    factors.append(cp_lent(kit, kept[k]))
                var g = cp_lent(kit, core)
                var gaps = List[Int]()
                for t in range(sweeps):  # driver-loop: over the sweeps
                    var xk = data.x
                    if data.known >= 0:
                        var model = _model(kit, g, core_dims, factors, ask.modes, rows, rest)
                        xk = data.filled(kit, model)
                    for k in range(n):  # driver-loop: over the modes
                        if ask.fixed[k]:
                            continue
                        var at = dims.copy()
                        var small = tk_times(kit, xk, at, factors, ask.modes, k, True)
                        if ask.nonnegative:
                            factors[k] = _factor_up(kit, small, at, g, core_dims, factors, ask.modes, k)
                        else:
                            factors[k] = tn_leading(kit, small, at, ask.modes[k], ask.ranks[k], ask.svd, ask.seed)
                            if kit.c(factors[k]) < ask.ranks[k]:
                                raise tn_refused(ask.who, "the rank of one mode is larger than the product of the others'")
                    if ask.nonnegative:
                        g = _core_up(kit, xk, dims, g, core_dims, factors, ask.modes)
                    else:
                        var at = dims.copy()
                        g = tk_times(kit, xk, at, factors, ask.modes, -1, True)
                    if ask.want_errors or t >= sweeps - 2:
                        var model = _model(kit, g, core_dims, factors, ask.modes, rows, rest)
                        gaps.append(data.gap(kit, model))
                var words = kit.words_of(gaps)
                for t in range(len(words)):  # small-loop(a number a sweep)
                    words[t] = words[t] / size
                    if not (words[t] < Float32(3.0e38)):
                        raise tn_refused(ask.who, "the factors left float32: scale the tensor")
                if ask.want_errors:
                    errors.extend(Span(words))
                step += sweeps
                if len(words) > 1:
                    var gone = Float64(words[len(words) - 2]) - Float64(words[len(words) - 1])
                    if (gone if gone >= 0.0 else -gone) < ask.tol:
                        step = ask.most
                var flat = kit.reshape(g, core_dims[0], kit.n(g) // core_dims[0])
                var next_core = cp_kept(kit, flat)
                var next = List[Planar]()
                for k in range(n):  # driver-loop: over the modes
                    next.append(cp_kept(kit, factors[k]))
                swap(core, next_core)  # (the words lent above live to the kit's end)
                swap(kept, next)
                _ = next_core.rows
                _ = len(next)
            finally:
                kit.close()
    finally:
        home.close()
    if ask.normalize:
        _sized(a, core, core_dims, kept, ask)
    return TkMade(core^, core_dims^, kept^, errors^)


# ---------------------------------------------------------------- the multiplicative updates


def _factor_up(mut kit: LinKit, small: Int, at: List[Int], g: Int, core_dims: List[Int], factors: List[Int], modes: List[Int],
               k: Int) raises -> Int:
    """U o (W_(n) G_(n)') / (U B_(n) G_(n)'): W (`small`, extents `at`) is X times the other factors' transposes, B the core times their
    Gram matrices."""
    var mode = modes[k]
    var w = tn_unfolded(kit, small, at, mode)
    var gn = tn_unfolded(kit, g, core_dims, mode)
    var above = kit.mm(w, gn, tb=True)
    var b = _grammed(kit, g, core_dims, factors, modes, k)
    var bn = tn_unfolded(kit, b, core_dims, mode)
    var square = kit.mm(bn, gn, tb=True)
    var below = kit.mm(factors[k], square)
    return kit.ew(OP_MUZ, factors[k], above, below, scalar=1.0)


def _core_up(mut kit: LinKit, x: Int, dims: List[Int], g: Int, core_dims: List[Int], factors: List[Int], modes: List[Int]) raises -> Int:
    """G o (X x U') / (G x U'U)."""
    var at = dims.copy()
    var top = tk_times(kit, x, at, factors, modes, -1, True)
    var low = _grammed(kit, g, core_dims, factors, modes, -1)
    var above = kit.reshape(top, kit.r(g), kit.c(g))
    var below = kit.reshape(low, kit.r(g), kit.c(g))
    return kit.ew(OP_MUZ, g, above, below, scalar=1.0)


def _grammed(mut kit: LinKit, g: Int, core_dims: List[Int], factors: List[Int], modes: List[Int], skip: Int) raises -> Int:
    """The core times U'U along every mode but factor `skip`'s."""
    var t = g
    var at = core_dims.copy()
    for k in range(len(factors)):  # driver-loop: over the modes
        if k != skip:
            var gram = kit.mm(factors[k], factors[k], ta=True)
            t = tn_mode(kit, t, at, modes[k], gram, False)
    return t


def _sized(a: MxIntPtr, mut core: Planar, core_dims: List[Int], mut kept: List[Planar], ask: TkAsk) raises:
    """Every factor's columns of length 1, their lengths in the core."""
    var kit = _kit(a)
    try:
        var g = cp_lent(kit, core)
        var next = List[Planar]()
        for k in range(len(kept)):  # driver-loop: over the modes
            var u = cp_lent(kit, kept[k])
            var long = tn_column_lengths(kit, u)
            var flat = tn_over(kit, u, long)
            next.append(cp_kept(kit, flat))
            var one = kit.eye(ask.ranks[k], ask.ranks[k])
            var by = kit.ew(OP_MUL, one, long)
            var at = core_dims.copy()
            g = tn_mode(kit, g, at, ask.modes[k], by, False)
        var flat = kit.reshape(g, core_dims[0], kit.n(g) // core_dims[0])
        var next_core = cp_kept(kit, flat)
        swap(core, next_core)
        swap(kept, next)
        _ = next_core.rows  # (the words lent above live to the kit's end)
        _ = len(next)
    finally:
        kit.close()
