# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""sobol_indices OF A FUNCTION, AND ITS RESULT'S BOOTSTRAP (lane w816, 2026-12-24; SciPy 1.18.1
stats/_sensitivity_analysis.py), two parts of the table x_prep/stats_kde_entry.mojo answers (mojolearn.stats.kde.v1, operations 13 and
16; its module note gives THE REQUEST).

A FUNCTION is a mojolearn.optimize.UserObjective's saved program, or one of the two named test functions of x_prep/stats_sensitivity.mojo.
Its points are SciPy's: n points of a scrambled Sobol' sequence of 2 d variables with 64 bits, the first d A's and the others B's, each
taken through its variable's distribution. The pieces are the ones the library has: the sequence and the program's evaluation are the
optimizers' and generators' (optimize/seam_program_points.mojo), a quantile is a distribution object's (core/dist_law_run.mojo
`law_quantile` on the column's companion, what stats.distribution_icdf calls), and the points are arranged by one program.

THE BOOTSTRAP is one program: the replicates' sums, the indices, the jackknife, the sort and the BCa ends.

CARE: everything here runs once per call; the quantiles of all variables are one run of the companion. The host reads no value of the
function but to hand the arrays on. No state."""
from core.d64_words import D64, D64_INF, D64_NEG_INF, disnan, dw
from core.dist_law_entry import _law_at
from core.dist_law_run import GIVEN_LOWER, LawRun, Spread, law_quantile
from core.env_switches import xprep_r3
from core.fn_entry_kit import FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_lent
from core.fn_f5_shared import f5_companion
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA
from core.native_descriptor_abi import NativeDescriptorCall
from core.resample_index_map import RESAMPLE_KIND_BOOTSTRAP, resample_key
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from optimize.seam_program_points import seam_program_values, seam_sobol_points
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_WITHIN
from x_prep.stats_kde import KD_BLOCK, KD_FOLD, KD_INDEX, KD_INDEX_SUM, KD_TAKE, KDI_MEAN
from x_prep.stats_lent import StatsLent
from x_prep.stats_measures_entry import _copy_words, _fsum_tree, _list_count, _list_item, _mint, _read_d, _w32, _words
from x_prep.stats_nulls import SN_KDE, SN_QUANTILE, SN_SENSITIVITY, SN_VALID, SNQ_LINEAR
from x_prep.stats_nulls_run import line_sums, seed_words, sorted_lines64
from x_prep.stats_pairs_entry import _fields_of
from x_prep.stats_sensitivity import (
    SI_BLOCK, SI_BOOT_INDEX, SI_BOOT_SUM, SI_ERROR, SI_GAPS, SI_ISHIGAMI, SI_JOIN, SI_LEAVE, SI_LEVELS, SI_POINTS, SI_SOBOL_G,
)

#: the request's words beside x_prep/stats_kde_entry.mojo's own
comptime SA_DISTS = 7
comptime SA_LAW_COMPUTE = 8
comptime SQ_SEED = 56
comptime SQ_SEED_GIVEN = 57
comptime SQ_SIZE = 58
comptime SQ_FUNC = 61
comptime SQ_NAMED = 62

#: func's names (the schema's spellings; -1: none)
comptime NAMED_ISHIGAMI = 0
comptime NAMED_SOBOL_G = 1

comptime _WHERE = "mojolearn.stats.sobol_indices"
comptime _MOST_WORDS = 1 << 31
comptime _NOT_FITTING = "ValueError: When 'func' is a dictionary, it must contain the following keys: 'f_A', 'f_B' and 'f_AB'.'f_A' and 'f_B' should have a shape ``(s, n)`` and 'f_AB' should have a shape ``(d, s, n)``."


# ---------------------------------------------------------------- the values' shapes and sums (moved from x_prep/stats_kde_entry.mojo)


@fieldwise_init
struct ValueShape(ImplicitlyCopyable, Movable):
    """The outputs s and the variables d of a function's values at n points."""
    var s: Int
    var d: Int


def value_shape(aa: FnArray, ba: FnArray, ca: FnArray, n: Int) raises -> ValueShape:
    """The shapes of f_A, f_B and f_AB, refused in SciPy's words."""
    var rank = len(aa.dims)
    var s = aa.dims[0] if rank == 2 else 1
    var fits = rank == 1 or rank == 2
    fits = fits and aa.count() == s * n and ba.count() == s * n and len(ba.dims) == rank
    fits = fits and (rank == 1 or ba.dims[0] == s) and len(ca.dims) >= 2 and ca.count() > 0
    var d = 0
    if fits:
        d = ca.dims[0]
        var last = ca.dims[len(ca.dims) - 1]
        fits = last == n and ca.count() == d * s * n and (len(ca.dims) == 3 or s == 1) and len(ca.dims) <= 3
        fits = fits and (len(ca.dims) == 2 or ca.dims[1] == s)
    if not fits:
        raise Error(String(_NOT_FITTING))
    return ValueShape(s, d)


def index_shape(s: Int, d: Int) -> List[Int]:
    """The shape of the indices: (s, d) without its axes of length 1."""
    var shape = List[Int]()
    if s > 1:
        shape.append(s)
    if d > 1:
        shape.append(d)
    return shape^


def index_sums(mut prog: EncProgram, fa: Int, fb: Int, fab: Int, mean: Int, s: Int, n: Int, lines: Int, what: Int) -> Int:
    """KD_INDEX_SUM's sums, one a line."""
    var nb = (n + KD_BLOCK - 1) // KD_BLOCK
    var rec = prog.work(2 * lines * nb)
    prep_program_stage(prog.program, SN_KDE + KD_INDEX_SUM, lines * nb, fa, fb, fab, mean, s, n, nb, rec, what)
    var o = prog.work(2 * lines)
    prep_program_stage(prog.program, SN_KDE + KD_FOLD, lines, rec, nb, o)
    return o


def output_means(mut prog: EncProgram, fa: Int, fb: Int, fab: Int, s: Int, n: Int, d: Int) -> Int:
    """The mean of each output over A and B together."""
    var sums = index_sums(prog, fa, fb, fab, fa, s, n, s, KDI_MEAN)
    var mean = prog.work(2 * s)
    prep_program_stage(prog.program, SN_KDE + KD_INDEX, s, sums, sums, s, d, n, KDI_MEAN, mean)
    return mean


# ---------------------------------------------------------------- a function's values


struct Sampled(Movable):
    """A function's values at A, at B and at each page, one block after another: (d + 2, s, n)."""
    var values: List[Float64]
    var s: Int
    var d: Int

    def __init__(out self, d: Int):
        self.values = List[Float64]()
        self.s = 1
        self.d = d

    def block(mut self, k: Int, n: Int) -> Int:
        """The address of block k; the caller holds this past its use."""
        return Int(MutPointer(to=self.values[k * self.s * n]))

    def array(mut self, k: Int, n: Int) -> FnArray:
        """f_A (k = 0), f_B (1) or f_AB (2) as the call lends its own arrays."""
        var dims = List[Int]()
        if k == 2:
            dims.append(self.d)
        if self.s > 1:
            dims.append(self.s)
        dims.append(n)
        return FnArray(self.block(k, n), FN_F64, dims^)


def _columns(mut points: List[Float64], n: Int, d: Int, compute: NativeDescriptorCall, dists: Int) raises -> List[Float64]:
    """The points by variables (x_prep/stats_sensitivity.mojo THE POINTS), each through its distribution's quantile function."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [Int(MutPointer(to=points[0]))]
    var uo = enc_input(prog, 4 * n * d, 0)
    var desc: List[Int] = [4, d, 2, n, 2, 2, 2 * d, 4 * d, 1]
    var dw_ = prog.put_ints(desc)
    var turned = prog.alloc(4 * n * d)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 4 * n * d, uo, dw_, turned)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var x = List[Float64](length=2 * n * d, fill=0.0)
    # one run for every variable: the points go up and the numbers come home once, and the variables' steps, one after another,
    # work in the same words of the room
    var run = LawRun()
    var at = run.array(ran.address() + 4 * turned, 2 * n * d)
    var numbers = run.hold(2 * n * d)
    var mark = run.room
    var most = mark
    for i in range(d):  # driver-loop: over the variables
        var dims = List[Int]()
        var given = _list_item(dists, i, FN_F64, dims)
        var law = _law_at(String(_WHERE), given, dims^)
        if len(law.shape) != 0:
            raise Error("ValueError: " + String(_WHERE) + ": each distribution in dists has numbers for its parameters, not arrays")
        var words = List[UInt64](capacity=law.words)
        for word in fn_lent[DType.uint64](given, law.words):  # small-loop(the law's words)
            words.append(word)
        law.place = run.put(words)
        run.room = mark
        var size = List[Int](length=1, fill=2 * n)
        var y = law_quantile(run, law, Spread(1, size^), at + 2 * n * i, GIVEN_LOWER)
        run.copy_to(y, numbers + 2 * n * i, 2 * n)
        most = max(most, run.room)
    run.room = most
    run.answer_into(numbers, x)
    run.run(compute)
    _ = ran^  # read above
    _ = len(owners) + len(points)  # alive past the run
    return x^


def sampled_function(a: FnIntPtr, q: FnIntPtr, n: Int) raises -> Sampled:
    """The values of func at SciPy's points for the distributions given."""
    var d = _list_count(a[unsafe_offset=SA_DISTS])
    if d == 0:
        raise Error("ValueError: 'dists' must be defined when 'func' is a callable.")
    if a[unsafe_offset=0] != 0 or a[unsafe_offset=1] != 0 or a[unsafe_offset=2] != 0:
        raise Error("ValueError: " + String(_WHERE) + ": give func, or the function's values f_A, f_B and f_AB, not both")
    var named = q[unsafe_offset=SQ_NAMED]
    if named == NAMED_ISHIGAMI and d != 3:
        raise Error("ValueError: " + String(_WHERE) + ": 'ishigami' is a function of 3 variables, and dists holds " + String(d))
    var rows = (d + 2) * n
    if 2 * rows * d >= _MOST_WORDS:
        raise Error("ValueError: " + String(_WHERE) + ": " + String(rows) + " points of " + String(d)
                    + " variables are too many for one call")
    var seed = UInt64(q[unsafe_offset=SQ_SEED]) if q[unsafe_offset=SQ_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, "sobol_indices")
    var points = List[Float64](length=2 * n * d, fill=0.0)
    seam_sobol_points(Int(MutPointer(to=points[0])), n, 2 * d, seed)
    var compute = f5_companion(a[unsafe_offset=SA_LAW_COMPUTE])
    var x = _columns(points, n, d, compute, a[unsafe_offset=SA_DISTS])
    var made = Sampled(d)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [Int(MutPointer(to=x[0]))]
    var xo = enc_input(prog, 4 * n * d, 0)
    if named >= 0:
        var o = prog.alloc(2 * rows)
        if named == NAMED_ISHIGAMI:
            prep_program_stage(prog.program, SN_SENSITIVITY + SI_ISHIGAMI, rows, xo, n, o)
        else:
            prep_program_stage(prog.program, SN_SENSITIVITY + SI_SOBOL_G, rows, xo, n, o, d)
        var ran = fn_prog_run(fn_select_plan().route, prog, owners)
        made.values = List[Float64](length=rows, fill=0.0)
        _copy_words(Int(MutPointer(to=made.values[0])), ran.address(), o, 2 * rows)
        _ = ran^  # read above
        _ = len(owners) + len(x)  # the points, alive past the run
        return made^
    var o = prog.alloc(2 * rows * d)
    prep_program_stage(prog.program, SN_SENSITIVITY + SI_POINTS, rows * d, xo, n, d, o)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var values = List[Float64]()
    var s = seam_program_values(q[unsafe_offset=SQ_FUNC], ran.address() + 4 * o, rows, d, String(_WHERE), values)
    _ = ran^  # read above
    _ = len(owners) + len(x)  # the points, alive past the run
    made.s = s
    if s == 1:
        made.values = values^
        return made^
    # a point's s answers stand together: an output's n values side by side
    var turn = EncProgram(xprep_r3("work"))
    var lent: List[Int] = [Int(MutPointer(to=values[0]))]
    var vo = enc_input(turn, 2 * rows * s, 0)
    var desc: List[Int] = [4, d + 2, s, n, 2, 2 * n * s, 2, 2 * s, 1]
    var dw_ = turn.put_ints(desc)
    var to = turn.alloc(2 * rows * s)
    prep_program_stage(turn.program, SP_ORDER_GATHER, 2 * rows * s, vo, dw_, to)
    var turned = fn_prog_run(fn_select_plan().route, turn, lent)
    made.values = List[Float64](length=rows * s, fill=0.0)
    _copy_words(Int(MutPointer(to=made.values[0])), turned.address(), to, 2 * rows * s)
    _ = turned^  # read above
    _ = len(lent) + len(values)  # the program's answers, alive past the run
    return made^


# ---------------------------------------------------------------- the result's bootstrap


def sobol_bootstrap(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """SobolResult.bootstrap(confidence_level=0.95, n_resamples=999) as sobol_indices_bootstrap(f_A, f_B, f_AB, ..): of each index the
    BCa interval, the replicates' values and their standard deviation. first_order_drawn and total_order_drawn, the distributions of the
    earlier calls (SciPy's `_bootstrap_result`): this call's draws follow them, in the stream and in the distribution, so two calls end
    where one of as many draws does."""
    var aa = fn_array(a, q, 0, 0, -1)
    var ba = fn_array(a, q, 1, 9, -1)
    var ca = fn_array(a, q, 2, 18, -1)
    var n = aa.dims[len(aa.dims) - 1] if len(aa.dims) > 0 else 0
    var shape = value_shape(aa, ba, ca, n)
    var s = shape.s
    var d = shape.d
    if n < 2:
        raise Error("ValueError: each sample in `data` must contain two or more observations along `axis`.")
    var r = q[unsafe_offset=SQ_SIZE]
    if r < 0:
        raise Error("ValueError: `n_resamples` must be a non-negative integer.")
    var one = index_shape(s, d)
    var first = fn_array(a, q, 3, 27, -1)
    var total = fn_array(a, q, 4, 36, -1)
    var m = 0  # the draws of earlier calls
    if first.given() or total.given():
        var fits = len(first.dims) == len(one) + 1 and len(total.dims) == len(one) + 1
        if fits:
            for k in range(len(one) + 1):  # small-loop(the axes)
                fits = fits and first.dims[k] == total.dims[k] and (k == len(one) or first.dims[k] == one[k])
            m = first.dims[len(one)]
        if not fits:
            raise Error("ValueError: mojolearn.stats.sobol_indices_bootstrap: first_order_drawn and total_order_drawn are the two "
                        + "distributions of one earlier call, the indices' shape with the draws along a last axis")
    if m + r == 0:
        raise Error("ValueError: Either `bootstrap_result.bootstrap_distribution.size` or `n_resamples` must be positive.")
    var seed = UInt64(q[unsafe_offset=SQ_SEED]) if q[unsafe_offset=SQ_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, "sobol_indices_bootstrap")
    var each = s * (d + 1)  # one line an output, and one a variable of each output
    var lines = (r + 1) * each  # (the last replicate is the sample itself)
    var nb = (n + SI_BLOCK - 1) // SI_BLOCK
    var v = 2 * s * d  # the indices
    if 4 * lines * (nb + 1) + 8 * v * (m + r + n) >= _MOST_WORDS:
        raise Error("ValueError: mojolearn.stats.sobol_indices_bootstrap: " + String(m + r) + " resamples of " + String(v)
                    + " indices are too many for one call")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [aa.address, ba.address, ca.address]
    var fa = enc_input(prog, 2 * s * n, 0)
    var fb = enc_input(prog, 2 * s * n, 1)
    var fab = enc_input(prog, 2 * d * s * n, 2)
    var mean = output_means(prog, fa, fb, fab, s, n, d)
    var key = seed_words(prog, resample_key(seed, RESAMPLE_KIND_BOOTSTRAP))
    var rec = prog.work(4 * lines * nb)
    prep_program_stage(prog.program, SN_SENSITIVITY + SI_BOOT_SUM, lines * nb, fa, fb, fab, mean, s, d, n, nb, key, r, rec, m)
    var sums = prog.work(4 * lines)
    prep_program_stage(prog.program, SN_KDE + KD_FOLD, 2 * lines, rec, nb, sums)
    var drawn = m + r  # every draw the answer is of
    var dist = prog.alloc(2 * v * drawn)
    var fresh = dist if m == 0 else prog.work(2 * v * max(r, 1))
    if r > 0:
        prep_program_stage(prog.program, SN_SENSITIVITY + SI_BOOT_INDEX, v * r, sums, s, d, n, 0, r, fresh)
    if m > 0:
        owners.append(first.address)
        owners.append(total.address)
        var before = enc_input(prog, 2 * s * d * m, 3)
        var before_total = enc_input(prog, 2 * s * d * m, 4)
        prep_program_stage(prog.program, SN_SENSITIVITY + SI_JOIN, v * drawn, before, before_total, m, fresh, r, s * d, dist)
    var hat = prog.work(2 * v)
    prep_program_stage(prog.program, SN_SENSITIVITY + SI_BOOT_INDEX, v, sums, s, d, n, r, 1, hat)
    # the jackknife's second and third moments
    var leave = prog.work(2 * v * n)
    prep_program_stage(prog.program, SN_SENSITIVITY + SI_LEAVE, v * n, fa, fb, fab, mean, sums + 4 * r * each, s, d, n, leave)
    var middle = line_sums(prog, leave, -1, -1, -1, n, v, True, -1)
    var gaps = prog.work(4 * v * n)
    prep_program_stage(prog.program, SN_SENSITIVITY + SI_GAPS, v * n, leave, middle, n, v, gaps)
    var moments = line_sums(prog, gaps, -1, -1, -1, n, 2 * v, False, -1)
    # the ends: the replicates' linear quantiles at BCa's two probabilities (stats.quantile's own units)
    var ordered = sorted_lines64(prog, dist, drawn, v)
    var tail: List[D64] = [dw((1.0 - f[unsafe_offset=0]) / 2.0)]
    var alpha = _words(prog, tail)
    var levels = prog.work(4 * v)
    prep_program_stage(prog.program, SN_SENSITIVITY + SI_LEVELS, v, ordered, drawn, hat, moments, v, n, alpha, levels)
    var valid = prog.work(2 * v)
    prep_program_stage(prog.program, SN_VALID, v, ordered, drawn, 0, valid, -1)
    var pairs = prog.work(4 * v)
    prep_program_stage(prog.program, SN_QUANTILE, 2 * v, ordered, drawn, valid, levels, 2, SNQ_LINEAR, -1, pairs)
    var ends = prog.alloc(4 * v)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, 2 * v, pairs, v, 1, 2, ends)
    var centre = line_sums(prog, dist, -1, -1, -1, drawn, v, True, -1)
    var squares = line_sums(prog, dist, dist, centre, centre, drawn, v, False, -1)
    var error = prog.alloc(2 * v)
    prep_program_stage(prog.program, SN_SENSITIVITY + SI_ERROR, v, squares, drawn, error)
    var unformed = -1  # the host word above 0 where an end is NaN, for a call whose ends stay on the device
    if lent.lends():
        var limits: List[D64] = [D64_NEG_INF, D64_INF]
        var flags = prog.work(2 * v)
        prep_program_stage(prog.program, FI_BASE + FI_WITHIN, 2 * v, ends, _words(prog, limits), prog.work(4 * v), flags)
        unformed = _fsum_tree(prog, flags, 2 * v)
    var names: List[String] = [
        String("first_order_low"), String("first_order_high"), String("first_order_distribution"), String("first_order_error"),
        String("total_order_low"), String("total_order_high"), String("total_order_distribution"), String("total_order_error")]
    var fields = _fields_of(names^)
    var many = one.copy()
    many.append(drawn)
    var half = s * d
    for which in range(2):  # small-loop(the two orders)
        lent.put(fields, 4 * which, one, ends + 2 * which * half)
        lent.put(fields, 4 * which + 1, one, ends + 2 * (v + which * half))
        lent.put(fields, 4 * which + 2, many, dist + 2 * which * half * drawn)
        lent.put(fields, 4 * which + 3, one, error + 2 * which * half)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    var undefined = unformed >= 0 and _w32(arena, unformed) > Float32(0)
    if unformed < 0:
        for k in range(2 * v):  # small-loop(two ends an index)
            undefined = undefined or disnan(_read_d(arena, ends + 2 * k))
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    if undefined:
        fields.notice(MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA, String("The BCa confidence interval cannot be calculated. This problem is known to occur when the distribution is degenerate or the statistic is np.min."))
    _mint(result, fields)
