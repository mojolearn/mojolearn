# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FIT INSIDE BOUNDS OF THE STATISTICS ENTRY (lane w810, 2026-12-24): SciPy 1.18's `scipy.stats.fit(dist, data, bounds, guess,
method, optimizer)` and its result's `nllf`, operations 7 and 8 of x_prep/stats_nulls_entry.mojo's table, whose request it reads:
addresses 0 the data (float32), 1 the bounds (parameters, 2) or nllf's parameters (float64), 4 the guess; ints 0 .. 8 the data's rank and
extents, 9 .. 17 the second array's, 26 .. 34 the third's, 22 the method (0 'mle', 1 'mse'), 23 the distribution, 37 and 38 the seed.

WHY NOTHING EXISTING TOOK THE NAME (AGENTS.md "No duplicates"). stats.<distribution>.fit searches from a start, without bounds, a
continuous law's likelihood; `fit` takes bounds, whole-number laws and parameters, and the spacings' objective.

THE SEARCH is the product's differential evolution (x_prep/stats_fit_bounds.mojo), SciPy's default optimizer, with its defaults: 15 members a
free parameter, best1bin, the mutation drawn from [0.5, 1) each generation, recombination 0.7, a Latin hypercube, tol 0.01, at most
1,000 generations, a whole generation at a time ('deferred'). Its best member is polished by the fits' own search
(x_prep/stats_fit_search.mojo `searched_row`, Nelder and Mead's; SciPy polishes by L-BFGS-B with numerical slopes) over the
parameters that are not whole numbers; the polished point is taken where it is better and inside the bounds.

THE GPU PATH: one x_prep program every _GENERATIONS generations, whose stages are the members' sums over the sample; the host reads
between two programs whether the search has ended, and its state (a population) where the call was lent nothing: a call whose data lies on
the device leaves it there for the next program (x_prep/stats_lent.mojo `run_between`). Once per call. No state."""
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, deq, dgt, dlt, dv, dw
from core.discrete_d64 import (
    DISC_BERNOULLI, DISC_BETABINOM, DISC_BETANBINOM, DISC_BINOM, DISC_BOLTZMANN, DISC_DLAPLACE, DISC_GEOM, DISC_HYPERGEOM, DISC_LOGSER,
    DISC_NBINOM, DISC_NHYPERGEOM, DISC_PLANCK, DISC_POISSON, DISC_RANDINT, DISC_SKELLAM, DISC_YULESIMON, DISC_ZIPF, DISC_ZIPFIAN,
    disc_shape_count,
)
from core.contin_d64 import CONT_TRIANG
from core.law_codes import (
    LAW_ERLANG, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO, LAW_LEVY_STABLE, LAW_SKEWCAUCHY, LAW_TRAPEZOID, LAW_WRAPCAUCHY, ST_DISC_LAST,
    ST_MORE,
)
from core.law_kinds import disc_row, dist_discrete, dist_fourth, law_row
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnIntPtr, FnResult, FN_F64, FN_U8, fn_array, fn_numbers
from core.fn_f5_shared import f5_text_field
from core.result_store import ResultArray
from core.resample_index_map import key_hi, key_lo
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.special_tails_entry import cont_shape_count
from optimize.evolve_body import (
    DE_CHUNKS, DF_LEN, DQ_E, DQ_LATIN, DQ_LEN, DQ_LIMITS, DQ_MEMBERS, DQ_N, DQ_SEED_HI, DQ_SEED_LO, DQ_X, DS_DONE, DS_LEN,
)
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_fit import SF_MAP, SFM_SHIFT
from x_prep.stats_fit_bounds import (
    FB_FOLD, FB_JUDGE, FB_MEAN, FB_MOVE, FB_PLACE, FB_ROW, FB_SPREAD, FB_SUM, FB_TAKE, FB_TRIAL, FBR_BEST, FBR_FIRST, FBR_TRIAL,
    fb_scratch,
)
from x_prep.stats_fit_names import _shape_names
from x_prep.stats_fit_search import searched_row
from x_prep.stats_graphcorr_entry import _checked, _int_at
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_ELSE, FI_TAKE
from x_prep.stats_ktests_entry import _fill
from x_prep.stats_ktests import SK_AD_REC, SK_BLOCK, SK_DIST, SK_DIST_NLL, SK_DIST_SPACING
from x_prep.stats_lent import StatsLent
from x_prep.stats_measures_entry import _copy_words, _mint, _read_d, _w32, _words
from x_prep.stats_nulls import SN_BOUNDED
from x_prep.stats_nulls_run import sorted_lines64

comptime _Q_METHOD = 22
comptime _Q_DIST = 23
comptime _Q_THIRD_RANK = 26
comptime _Q_SEED = 37
comptime _Q_SEED_GIVEN = 38
comptime _A_GUESS = 4

#: SciPy's defaults: members a free parameter, generations
comptime _POPSIZE = 15
comptime _MOST_GENERATIONS = 1000
#: generations of one program (a converged search's later ones return at once)
comptime _GENERATIONS = 32
comptime _MOST_VALUES = 1 << 24
#: the whole numbers a float32 place tells apart
comptime _MOST_WHOLE = 8388608.0


struct _Law(Copyable, Movable):
    """The distribution's parameters: names, domains (the ends that may be taken), which are whole numbers, and the word of a parameter
    row each is."""
    var d: Int
    var discrete: Bool
    var shapes: Int
    var names: List[String]
    var low: List[Float64]
    var high: List[Float64]
    var whole: List[Bool]
    var places: List[Int]

    def __init__(out self, d: Int):
        self.d = d
        self.discrete = dist_discrete(d)
        self.names = List[String]()
        self.low = List[Float64]()
        self.high = List[Float64]()
        self.whole = List[Bool]()
        self.places = List[Int]()
        if self.discrete:
            self.shapes = disc_shape_count(disc_row(d))
            for part in String(_count_names(disc_row(d))).split(" "):  # small-loop(at most three names)
                self.names.append(String(part))
        else:
            self.shapes = cont_shape_count(d)
            self.names = _shape_names(d)
        var none = dv(D64_INF)
        for k in range(self.shapes):  # small-loop(the shape parameters)
            self.low.append(-none)
            self.high.append(none)
            self.whole.append(False)
            self.places.append(k if k < 2 else k + 2)
        self._domains()
        self.names.append(String("loc"))
        self.low.append(-none)
        self.high.append(none)
        self.whole.append(self.discrete)
        self.places.append(2)
        if not self.discrete:
            self.names.append(String("scale"))
            self.low.append(5e-324)
            self.high.append(none)
            self.whole.append(False)
            self.places.append(3)

    def _domains(mut self):
        """The bounded domains and the whole-number parameters (SciPy's `_shape_info`); a value outside any other domain has no finite
        objective, so the search leaves it."""
        if self.discrete:
            var r = disc_row(self.d)
            if r == DISC_BERNOULLI or r == DISC_GEOM or r == DISC_LOGSER:
                self._between(0, 0.0, 1.0)
            elif r == DISC_BINOM or r == DISC_NBINOM:
                self._counts(0, 0.0)
                self._between(1, 0.0, 1.0)
            elif r == DISC_HYPERGEOM or r == DISC_NHYPERGEOM:
                for k in range(3):  # small-loop(the three counts)
                    self._counts(k, 0.0)
            elif r == DISC_BETABINOM or r == DISC_BETANBINOM:
                self._counts(0, 0.0)
            elif r == DISC_BOLTZMANN or r == DISC_ZIPFIAN:
                self._counts(1, 1.0)
            elif r == DISC_RANDINT:
                self._counts(0, -dv(D64_INF))
                self._counts(1, -dv(D64_INF))
            return
        if self.d < ST_MORE:
            return
        var r = law_row(self.d)
        if r == LAW_ERLANG or r == LAW_KSONE or r == LAW_KSTWO or r == LAW_IRWINHALL:
            self._counts(0, 1.0)
        elif r == CONT_TRIANG:
            self._between(0, 0.0, 1.0)
        elif r == LAW_TRAPEZOID:
            self._between(0, 0.0, 1.0)
            self._between(1, 0.0, 1.0)
        elif r == LAW_WRAPCAUCHY:
            self._between(0, 5e-324, 0.9999999999999999)
        elif r == LAW_SKEWCAUCHY:
            self._between(0, -0.9999999999999999, 0.9999999999999999)
        elif r == LAW_LEVY_STABLE:
            self._between(0, 5e-324, 2.0)
            self._between(1, -1.0, 1.0)

    def _between(mut self, k: Int, low: Float64, high: Float64):
        self.low[k] = low
        self.high[k] = high

    def _counts(mut self, k: Int, low: Float64):
        self.low[k] = low
        self.whole[k] = True


def _count_names(r: Int) -> String:
    """The shape parameters' names of a row of core/discrete_d64.mojo, SciPy's, in its order."""
    if r == DISC_BINOM or r == DISC_NBINOM:
        return "n p"
    if r == DISC_BERNOULLI or r == DISC_GEOM or r == DISC_LOGSER:
        return "p"
    if r == DISC_POISSON:
        return "mu"
    if r == DISC_HYPERGEOM:
        return "M n N"
    if r == DISC_NHYPERGEOM:
        return "M n r"
    if r == DISC_RANDINT:
        return "low high"
    if r == DISC_BETABINOM or r == DISC_BETANBINOM:
        return "n a b"
    if r == DISC_BOLTZMANN:
        return "lambda_ N"
    if r == DISC_PLANCK:
        return "lambda_"
    if r == DISC_SKELLAM:
        return "mu1 mu2"
    if r == DISC_YULESIMON:
        return "alpha"
    if r == DISC_ZIPFIAN:
        return "a n"
    return "a"  # dlaplace, zipf


def _joined(names: List[String], count: Int) -> String:
    var text = String("")
    for k in range(count):  # small-loop(the parameters' names)
        text += (", " if k > 0 else "") + names[k]
    return text


def _up(x: Float64) -> Float64:
    """x rounded up to a whole number (|x| < 2^53; larger ones are whole)."""
    if not (x > -9007199254740992.0 and x < 9007199254740992.0):
        return x
    var r = Float64(Int(x))
    return r + 1.0 if r < x else r


def _bounded(a: FnIntPtr, q: FnIntPtr, law: _Law) raises -> List[Float64]:
    """The search's box: the lower ends, then the upper ones: the bounds given (loc 0 and scale 1 where they are not) inside each parameter's
    domain (SciPy's `_combine_bounds`)."""
    var count = len(law.names)
    var low = law.low.copy()
    var high = law.high.copy()
    low[law.shapes] = 0.0
    high[law.shapes] = 0.0
    if not law.discrete:
        low[law.shapes + 1] = 1.0
        high[law.shapes + 1] = 1.0
    var ba = fn_array(a, q, 1, 9, -1)
    if ba.given():
        if len(ba.dims) != 2 or ba.dims[1] != 2:
            raise Error("ValueError: Each element of `bounds` must be a tuple specifying the lower and upper bounds of a shape parameter")
        if ba.dims[0] < law.shapes:
            raise Error("ValueError: A `bounds` sequence must contain at least " + String(law.shapes)
                        + " elements: tuples specifying the lower and upper bounds of all shape parameters " + _joined(law.names, law.shapes) + ".")
        if ba.dims[0] > count:
            raise Error("ValueError: A `bounds` sequence may not contain more than " + String(count)
                        + " elements: tuples specifying the lower and upper bounds of distribution parameters " + _joined(law.names, count) + ".")
        var given = fn_numbers(ba.address, ba.count())
        for k in range(ba.dims[0]):  # small-loop(the parameters)
            low[k] = given[2 * k]
            high[k] = given[2 * k + 1]
            if low[k] > high[k]:
                raise Error("ValueError: There are no values for `" + law.names[k] + "` on the interval [" + String(low[k]) + ", "
                            + String(high[k]) + "].")
    var box = List[Float64](length=2 * count, fill=0.0)
    for k in range(count):  # small-loop(the parameters)
        var lo = max(low[k], law.low[k])
        var hi = min(high[k], law.high[k])
        if law.whole[k] and _up(lo) > -_up(-hi):
            raise Error("ValueError: There are no integer values for `" + law.names[k]
                        + "` on the interval defined by the user-provided bounds and the domain of the distribution.")
        if not law.whole[k] and lo > hi:
            raise Error("ValueError: There are no values for `" + law.names[k]
                        + "` on the interval defined by the user-provided bounds and the domain of the distribution.")
        if not (lo - lo == 0.0 and hi - hi == 0.0):
            raise Error("ValueError: The intersection of user-provided bounds for `" + law.names[k]
                        + "` and the domain of the distribution is not finite. Please provide finite bounds for shape `" + law.names[k]
                        + "` in `bounds`.")
        if law.whole[k]:
            lo = _up(lo)
            hi = -_up(-hi)
            if max(abs(lo), abs(hi)) > _MOST_WHOLE:
                raise Error("ValueError: fit: the whole-number parameter `" + law.names[k] + "` is searched between -8388608 and 8388608")
        box[k] = lo
        box[count + k] = hi
    return box^


def _guessed(a: FnIntPtr, q: FnIntPtr, law: _Law, box: List[Float64]) raises -> List[Float64]:
    """The guess as places in the unit cube of the search (none given: empty): the parameters not given at the middle of their bounds, whole
    ones rounded, all moved inside (SciPy's rules)."""
    var ga = fn_array(a, q, _A_GUESS, _Q_THIRD_RANK, -1)
    var places = List[Float64]()
    if not ga.given():
        return places^
    var count = len(law.names)
    if len(ga.dims) != 1:
        raise Error("ValueError: Each element of `guess` must be a scalar guess for a distribution parameter.")
    if ga.dims[0] < law.shapes:
        raise Error("ValueError: A `guess` sequence must contain at least " + String(law.shapes)
                    + " elements: scalar guesses for the distribution shape parameters " + _joined(law.names, law.shapes) + ".")
    if ga.dims[0] > count:
        raise Error("ValueError: A `guess` sequence may not contain more than " + String(count)
                    + " elements: scalar guesses for the distribution parameters " + _joined(law.names, count) + ".")
    var given = fn_numbers(ga.address, ga.count())
    for k in range(count):  # small-loop(the parameters)
        var lo = box[k]
        var hi = box[count + k]
        var x = given[k] if k < len(given) else lo + (hi - lo) / 2.0
        if x != x:
            raise Error("ValueError: fit: `guess` must hold numbers")
        x = min(max(x, lo), hi)
        if law.whole[k]:
            x = min(_up(x - 0.5), hi)
            places.append((x - lo + 0.5) / (hi - lo + 1.0))
        else:
            places.append((x - lo) / (hi - lo) if hi > lo else 0.0)
    return places^


def _sample(mut prog: EncProgram, x: Int, n: Int, kind: Int) -> Int:
    """The data at the input words x widened, sorted for the spacings."""
    var plain: List[D64] = [D64_ZERO, D64_ONE]
    var placed = _words(prog, plain)
    var v = prog.work(2 * n)
    prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, (n + SK_BLOCK - 1) // SK_BLOCK, x, n, v, placed)
    return sorted_lines64(prog, v, n, 1) if kind == SK_DIST_SPACING else v


def _objective(mut prog: EncProgram, law: _Law, n: Int, at: Int, count: Int, wide: Int, kind: Int) -> Int:
    """The stages of `_values_at` for `count` parameter rows of `wide` binary64 words at arena `at`, over the n values of owner 0: two
    host binary64 words a row."""
    var x = enc_input(prog, n, 0)
    var v = _sample(prog, x, n, kind)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var rec = prog.work(2 * SK_AD_REC * nb * count)
    prep_program_stage(prog.program, SK_DIST + law.d, nb * count, v, n, 0, nb, at, rec, kind)
    var o = prog.alloc(4 * count)
    prep_program_stage(prog.program, SN_BOUNDED + FB_SUM, count, rec, nb, at, wide, n if kind == SK_DIST_NLL else 0, o)
    return o


def _values_at(law: _Law, data: Int, n: Int, rows: List[List[D64]], kind: Int) raises -> List[D64]:
    """Of each parameter row the objective and how many values had no term."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [data]
    var words = List[D64]()
    for row in rows:  # small-loop(at most two rows)
        for w in row:  # small-loop(a row's words)
            words.append(w)
    var count = len(rows)
    var o = _objective(prog, law, n, _words(prog, words), count, len(rows[0]), kind)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var found = List[D64]()
    for k in range(2 * count):  # small-loop(two numbers a row)
        found.append(_read_d(ran.address(), o + 2 * k))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return found^


def _evolved(mut lent: StatsLent, law: _Law, data: Int,n: Int, box: List[Float64], guess: List[Float64], kind: Int, seed: UInt64, free: Int,
             mut done: Bool) raises -> List[D64]:
    """The best member of the search as a parameter row; `done`: whether the population converged."""
    var count = len(law.names)
    var wide = 6 if dist_fourth(law.d) and not law.discrete else 5
    var members = max(5, _POPSIZE * free)
    var numbers: List[Float64] = [0.5, 0.5, 0.7, 0.01, 0.0]  # the mutation's low end and span, recombination, tol, atol
    var limits = List[D64]()
    for v in box:  # small-loop(the bounds)
        numbers.append(v)
        limits.append(dw(v))
    for k in range(count):  # small-loop(the parameters)
        numbers.append(1.0 if law.whole[k] else 0.0)
    var ints = List[Int](length=DQ_LEN, fill=0)
    ints[DQ_N] = count
    ints[DQ_MEMBERS] = members
    ints[DQ_LIMITS] = DF_LEN
    ints[DQ_SEED_LO] = Int(key_lo(seed))
    ints[DQ_SEED_HI] = Int(key_hi(seed))
    ints[DQ_X] = DS_LEN
    ints[DQ_E] = DS_LEN + 2 * members * count
    ints[DQ_LATIN] = 1
    var words = DS_LEN + 2 * members * count + 3 * members
    var state = List[Float32](length=words, fill=Float32(0))
    var best = List[D64](length=wide, fill=D64_ZERO)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var first = 0
    done = False
    var held = Int(state.unsafe_ptr())  # the state's owner word for the next program
    while first < _MOST_GENERATIONS and not done:  # driver-loop: over the programs (each _GENERATIONS generations)
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [data, held]
        var x = enc_input(prog, n, 0)
        var before = enc_input(prog, words, 1)
        var v = _sample(prog, x, n, kind)
        var bad = _checked(prog, v, n) if first == 0 else -1  # (the sample is the same in every program: looked through once)
        var qw = prog.put_ints(ints)
        var aw = prog.put_floats(numbers)
        var limitw = _words(prog, limits)
        var places = prog.put_ints(law.places)
        var guessw = prog.put_floats(guess)
        var s = prog.alloc(words)
        prep_program_stage(prog.program, SN_BOUNDED + FB_MOVE, words, before, s)
        var ws = prog.work(members * fb_scratch(count))
        var rows = prog.work(2 * members * wide)
        var rec = prog.work(2 * SK_AD_REC * nb * members)
        var scaled = n if kind == SK_DIST_NLL else 0
        var from_ = 0 if first == 0 else 1
        for g in range(from_, _GENERATIONS + 1):  # driver-loop: over the generations (0: the first population)
            if g == 0:
                prep_program_stage(prog.program, SN_BOUNDED + FB_PLACE, members * count, qw, aw, s, guessw, 1 if len(guess) > 0 else 0)
            else:
                prep_program_stage(prog.program, SN_BOUNDED + FB_TRIAL, members, qw, aw, s, ws)
            prep_program_stage(prog.program, SN_BOUNDED + FB_ROW, members, qw, aw, s, ws, limitw, places, wide,
                               FBR_FIRST if g == 0 else FBR_TRIAL, rows)
            prep_program_stage(prog.program, SK_DIST + law.d, nb * members, v, n, 0, nb, rows, rec, kind)
            prep_program_stage(prog.program, SN_BOUNDED + FB_TAKE, members, qw, s, ws, rec, nb, rows, wide, scaled, 1 if g == 0 else 0)
            prep_program_stage(prog.program, SN_BOUNDED + FB_FOLD, DE_CHUNKS, qw, aw, s)
            prep_program_stage(prog.program, SN_BOUNDED + FB_MEAN, 1, qw, aw, s)
            if g > 0:
                prep_program_stage(prog.program, SN_BOUNDED + FB_SPREAD, DE_CHUNKS, qw, aw, s)
            prep_program_stage(prog.program, SN_BOUNDED + FB_JUDGE, 1, qw, aw, s)
        var o = prog.alloc(2 * wide)
        prep_program_stage(prog.program, SN_BOUNDED + FB_ROW, 1, qw, aw, s, ws, limitw, places, wide, FBR_BEST, o)
        var ended = -1
        if lent.lends():  # (the state stays on the device; the one word of it that the host reads comes home beside it)
            ended = prog.alloc(1)
            prep_program_stage(prog.program, SN_BOUNDED + FB_MOVE, 1, s + DS_DONE, ended)
        var regions: List[Int] = [s]
        var sizes: List[Int] = [words]
        var there = List[Int]()
        var ran = lent.run_between(prog, owners, regions, sizes, there)
        if bad >= 0 and _int_at(ran.address(), bad) != 0:
            raise Error("ValueError: All elements of `data` must be finite numbers.")
        for k in range(wide):  # small-loop(a row's words)
            best[k] = _read_d(ran.address(), o + 2 * k)
        if ended >= 0:
            done = _w32(ran.address(), ended) != Float32(0)
            held = there[0]
        else:
            _copy_words(Int(state.unsafe_ptr()), ran.address(), s, words)
            done = state[DS_DONE] != Float32(0)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        first += _GENERATIONS
    _ = len(state)  # read through `held` by the first program
    return best^


def _polished(law: _Law, a: FnIntPtr, n: Int, box: List[Float64], kind: Int, mut row: List[D64]) raises:
    """The row moved to where Nelder and Mead's search from it ends, over the parameters that are neither whole numbers nor held, where that
    is better and inside the bounds."""
    var count = len(law.names)
    var free = List[Int]()
    for k in range(count):  # small-loop(the parameters)
        if not law.whole[k] and box[k] < box[count + k]:
            free.append(law.places[k])
    if len(free) == 0:
        return
    var other = row.copy()
    if not searched_row(law.d, a, n, other, free, kind):
        return
    for k in range(count):  # small-loop(the parameters)
        var v = dv(other[law.places[k]])
        if not (v >= box[k] and v <= box[count + k]):
            return
    var both = List[List[D64]]()
    both.append(row.copy())
    both.append(other.copy())
    var values = _values_at(law, a[unsafe_offset=0], n, both, kind)
    if dlt(values[2], values[0]):
        row = other^


def _law_of(q: FnIntPtr) raises -> _Law:
    var d = q[unsafe_offset=_Q_DIST]
    if d < 0 or (dist_discrete(d) and d >= ST_DISC_LAST):
        raise Error("RuntimeError: stats nulls entry: distribution code " + String(d))
    return _Law(d)


def _data_of(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var xa = fn_array(a, q, 0, 0, -1)
    if len(xa.dims) != 1:
        raise Error("ValueError: `data` must be exactly one-dimensional.")
    var n = xa.dims[0]
    if n < 1 or n > _MOST_VALUES:
        raise Error("ValueError: fit: `data` must hold 1 to " + String(_MOST_VALUES) + " values, got " + String(n))
    return n


def fit_bounds_fn(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.fit(dist, data, bounds, guess=None, method='mle')."""
    var law = _law_of(q)
    var n = _data_of(a, q)
    var kind = SK_DIST_SPACING if q[unsafe_offset=_Q_METHOD] == 1 else SK_DIST_NLL
    var count = len(law.names)
    var box = _bounded(a, q, law)
    var guess = _guessed(a, q, law, box)
    var free = 0
    for k in range(count):  # small-loop(the parameters)
        free += 1 if box[k] < box[count + k] else 0
    var row = List[D64](length=6 if dist_fourth(law.d) and not law.discrete else 5, fill=D64_ZERO)
    row[3] = D64_ONE
    for k in range(count):  # small-loop(the parameters)
        row[law.places[k]] = dw(box[k])
    var done = True
    if free > 0:
        var seed = UInt64(q[unsafe_offset=_Q_SEED]) if q[unsafe_offset=_Q_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, "fit")
        row = _evolved(lent, law, a[unsafe_offset=0], n, box, guess, kind, seed, free, done)
        _polished(law, a, n, box, kind, row)
    var alone = List[List[D64]]()
    alone.append(row.copy())
    var at = _values_at(law, a[unsafe_offset=0], n, alone, SK_DIST_NLL)
    var text = String("Optimization terminated successfully.") if done else String("Maximum number of iterations has been exceeded.")
    if done and dgt(at[1], D64_ZERO):  # (its likelihood is 0)
        done = False
        text = "Optimization converged to parameter values that are inconsistent with the data."
    var names: List[String] = [String("params"), String("data")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var line: List[Int] = [count]
    var params = fields.alloc(0, line)
    for k in range(count):  # small-loop(the parameters)
        _fill(params + 8 * k, 1, dv(row[law.places[k]]))
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, n, 0)
    var v = _sample(prog, x, n, SK_DIST_NLL)
    var kept = prog.alloc(2 * n)
    prep_program_stage(prog.program, SN_BOUNDED + FB_MOVE, 2 * n, v, kept)
    var values: List[Int] = [n]
    lent.put(fields, 1, values, kept)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    fields.fields.append(ResultArray(String("success"), FN_U8, 0, 1, 0, List[UInt8](length=1, fill=UInt8(1 if done else 0))))
    var texts: List[String] = [text^]
    fields.fields.append(f5_text_field(String("message"), texts, 0))
    _mint(result, fields)


def fit_nllf_fn(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """FitResult.nllf(params, data): the negative log likelihood, inf where a value has none. A call that was lent an array places the
    parameters in the law's row and decides the answer by stages of the one program; one that was not does both on the host."""
    var law = _law_of(q)
    var n = _data_of(a, q)
    var pa = fn_array(a, q, 1, 9, -1)
    var count = len(law.names)
    if pa.count() != count:
        raise Error("ValueError: nllf: params holds the distribution's " + String(count) + " parameters " + _joined(law.names, count)
                    + "; got " + String(pa.count()) + " values")
    var row = List[D64](length=6 if dist_fourth(law.d) and not law.discrete else 5, fill=D64_ZERO)
    row[3] = D64_ONE
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    if not lent.lends():
        var given = fn_numbers(pa.address, count)
        for k in range(count):  # small-loop(the parameters)
            row[law.places[k]] = dw(given[k])
        var alone = List[List[D64]]()
        alone.append(row^)
        var at = _values_at(law, a[unsafe_offset=0], n, alone, SK_DIST_NLL)
        _fill(fields.alloc(0, scalar), 1, dv(at[0] if deq(at[1], D64_ZERO) else D64_INF))
        _mint(result, fields)
        return
    var wide = len(row)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], pa.address]
    var params = enc_input(prog, 2 * count, 1)
    var placed = prog.work(2 * wide)
    prep_program_stage(prog.program, SN_BOUNDED + FB_MOVE, 2 * wide, _words(prog, row), placed)
    for k in range(count):  # driver-loop: over the law's parameters (at most six)
        prep_program_stage(prog.program, FI_BASE + FI_TAKE, 1, params + 2 * k, 2, placed + 2 * law.places[k], -1, 0)
    var at = _objective(prog, law, n, placed, 1, wide, SK_DIST_NLL)
    var infinite: List[D64] = [D64_INF]
    var o = prog.alloc(2)
    prep_program_stage(prog.program, FI_BASE + FI_ELSE, 1, at, at + 2, _words(prog, infinite), o)
    lent.put(fields, 0, scalar, o)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)
