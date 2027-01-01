# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTION OBJECTS' ENTRY (lane w805, 2026-12-23): `mojolearn.stats.objects.v2`, one `NativeDescriptorCall` for the
functions behind scipy.stats' classes of SciPy 1.18 (core/schema/functions/stats_objects.json): Normal, Uniform, Logistic,
Binomial, Mixture, make_distribution, truncate, order_statistic, abs, exp, log and the arithmetic of a distribution, and the
tables rv_histogram and rv_discrete(values=). An object holds a law, one float64 array (core/dist_law_words.mojo); a
constructor answers one, a method takes it.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). The distributions' own functions (stats.norm.cdf ..) take a
distribution by name and its parameters; none takes a distribution that is itself made of another. Their bodies are used here
as they are: every density, tail, quantile and summary of a base law is core/special_tails_eval.mojo's and
core/stats_dist_eval.mojo's.

THE OPERATIONS: LO_* below.
THE REQUEST (borrowed until return):
  addresses (LAW_FN_ADDRESSES): 0 the law, 1 .. 3 the call's own arrays (float64), 4 loc, 5 scale, 6 a list of laws, a text or
            a size (float64 lengths; 0: None), 7 the column's companion (the route row's)
  ints (LAW_FN_INTS): 9 k and 9 k + 1 .. 9 k + 8 the rank and the extents of array k (0 .. 5), 54 the text's bytes or the size's
            length, 55 a choice (a moment's kind, kurtosis' convention, expect's function, a histogram's density), 56 the seed, 57
            1 when it is given, 58 expect's conditional, 1 when a histogram's density is given, or the word `method` of a
            method that takes one (LW_*, 0: None), 59 + k the dtype word of array k where the schema packs it (read for
            core/device_write.mojo DEVICE_ARRAY_BIT alone, float64 as they all are), 65 whether a method's caller keeps its
            answers on the device
  floats    0 a number (a moment's order, a power, a base)
THE RESULT: a RESULT this entry mints: `law`, `result`, or the names of the answered arrays.

THE REFERENCE: SciPy 1.18's scipy/stats/_distribution_infrastructure.py. Every array argument broadcasts with the law's shape;
float64 answers. sample and rvs draw from this library's counter-based stream (None: the fixed seed of core/seed_none.mojo).
The logarithm of a probability that is negative (logcdf(x, y) with y < x, a negative entropy's) is complex in SciPy and NaN here.

Care: once per public call: the structure of the law, the shapes, one list of steps and one call of the companion (two for a
sum over a discrete law's numbers, whose range is read first). No value of an array is read but the parameters a refusal
names. No state, no global. WHAT LIES ON THE DEVICE (core/lent_operand.mojo): the law, the points, the probabilities, expect's
bounds, loc and scale, the parameters a law is made of and the samples of censored data are read there (float32 ones widened
there) and the answer, a law too, is left there; what a refusal is told by is counted there (`_Call.watch`). WHICH distribution a
law is, its words at the first parameters, is read on the host: of a law on the device those words come home once a call, by one
more run (`_Call._head_home`, counted), whatever the number of its parameters. The tables (Mixture, rv_histogram,
rv_discrete(values=)) are made on the host, which checks their numbers."""
from core.contin_d64 import CONT_LOGISTIC, CONT_UNIFORM, CONT_VONMISES
from core.d64_words import D64_HALF, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dlog, dv, dw
from core.dist_law_cell_words import (
    DLC_ATOM, DLC_BETWEEN, DLC_EXP, DLC_FORTH, DLC_HIST_BUILD, DLC_HIST_EXPECT, DLC_INSIDE, DLC_LOG, DLC_LOG_BETWEEN,
    DLC_LOG_PAIR, DLC_NO_MASS, DLC_PAIR, DLC_PLUS, DLC_POINTS_EXPECT, DLC_POINTS_PLACE, DLC_POINTS_SUM, DLC_POWERS, DLC_ROOT,
    DLC_SIGNED, DLC_STANDARD, DLC_ROW, DLC_CHOOSE, DLC_WORDS, BREAKS_FAR, BREAKS_INFINITE, BREAKS_NAN, BREAKS_NEGATIVE,
    BREAKS_OUTSIDE, BREAKS_POSITIVE, BREAKS_ROW_CENSORED, BREAKS_ROW_INFINITE, BREAKS_ROW_NAN, BREAKS_ROW_TURNED, ROW_ABOVE, ROW_BELOW, ROW_COUNT, ROW_ENDS, ROW_FLAG_ABOVE, ROW_FLAG_BELOW, ROW_ITSELF,
    ROW_KNOWN,
)
from core.dist_law_make import base_law, law_words_of, mapped, ordered, scaled_law, shifted, truncated
from core.dist_law_run import (
    law_density, law_density_itself, law_draws, law_ends, law_mode, law_mode_closed, law_quantile, law_quantile_closed,
    law_tails, law_window, LawMeans, LawRun, Pair, Spread,
    GIVEN_LOG_LOWER, GIVEN_LOG_UPPER, GIVEN_LOWER, GIVEN_UPPER,
)
from core.dist_law_words import (
    Law, law_parse, CW_FIXED, CW_WEIGHT, DL_ABS_MAX, DL_HEAD, DL_HIST, DL_MAGIC, DL_POINTS, DL_TABLE_MAX, DLO_ABS, DLO_EXP,
    DLO_LOG, DLO_POWER, DLO_RECIP, DLO_TRUNC_FAR, DLR_HOME,
)
from core.censored_rows import check_flagged, check_rows, one_dimension, rows_censored, rows_put, _shape_text
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FnResult, fn_lent, fn_numbers, fn_text, FN_F64, FN_I64
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_rank_shape
from core.device_lent import LentAnswers, lent_home_counted
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.same_ints import same_ints
from core.special_tails_entry import _dist_name, _shape_count, _shape_in_scale, _third_shape
from core.tails_operands import _broadcast, _np_shape
from core.law_codes import (
    ST_BINOM, ST_DIST_COUNT, ST_HYPERGEOM, ST_LEVY_STABLE, ST_MORE, ST_NCH_FISHER, ST_NCH_WALLENIUS, ST_NORM, ST_POISSON_BINOM,
)
from core.law_kinds import dist_fourth
from core.tails_ops import ST_DIST_BASE
from core.tails_plan import TAILS_RANK_MAX

comptime LAW_FN_ABI = "mojolearn.stats.objects.v2"
comptime LAW_FN_ADDRESSES = 8
comptime LAW_FN_INTS = 66
comptime LAW_FN_FLOATS = 1

comptime LO_PDF = 0
comptime LO_LOGPDF = 1
comptime LO_PMF = 2
comptime LO_LOGPMF = 3
comptime LO_CDF = 4
comptime LO_LOGCDF = 5
comptime LO_CCDF = 6
comptime LO_LOGCCDF = 7
comptime LO_ICDF = 8
comptime LO_ILOGCDF = 9
comptime LO_ICCDF = 10
comptime LO_ILOGCCDF = 11
comptime LO_MODE = 16
comptime LO_MEDIAN = 17
comptime LO_MEAN = 18
comptime LO_VARIANCE = 19
comptime LO_DEVIATION = 20
comptime LO_SKEWNESS = 21
comptime LO_KURTOSIS = 22
comptime LO_MOMENT = 23
comptime LO_ENTROPY = 24
comptime LO_LOGENTROPY = 25
comptime LO_SUPPORT = 26
comptime LO_SAMPLE = 27
comptime LO_STATS = 28
comptime LO_INTERVAL = 29
comptime LO_EXPECT = 30
comptime LO_RVS = 31
comptime LO_NORMAL = 32
comptime LO_UNIFORM = 33
comptime LO_LOGISTIC = 34
comptime LO_BINOMIAL = 35
comptime LO_MAKE = 36
comptime LO_MIXTURE = 37
comptime LO_HISTOGRAM = 38
comptime LO_POINTS = 39
comptime LO_CENSORED = 40
comptime LO_RIGHT_CENSORED = 41
comptime LO_LEFT_CENSORED = 42
comptime LO_INTERVAL_CENSORED = 43
comptime LO_NUM_CENSORED = 44
comptime LO_TRUNCATE = 48
comptime LO_ORDER = 49
comptime LO_ABS = 50
comptime LO_EXP = 51
comptime LO_LOG = 52
comptime LO_ADD = 53
comptime LO_SUBTRACT = 54
comptime LO_SUBTRACT_FROM = 55
comptime LO_MULTIPLY = 56
comptime LO_DIVIDE = 57
comptime LO_DIVIDE_INTO = 58
comptime LO_NEGATIVE = 59
comptime LO_POWER = 60
comptime LO_POWER_OF = 61
#: one past the largest operation code
comptime LAW_FN_OPERATION_COUNT = 62
#: The operation list a tool reads (code, public name, the float word's parameter).
comptime LAW_FN_OPERATIONS = "0 distribution_pdf -;1 distribution_logpdf -;2 distribution_pmf -;3 distribution_logpmf -;4 distribution_cdf -;5 distribution_logcdf -;6 distribution_ccdf -;7 distribution_logccdf -;8 distribution_icdf -;9 distribution_ilogcdf -;10 distribution_iccdf -;11 distribution_ilogccdf -;16 distribution_mode -;17 distribution_median -;18 distribution_mean -;19 distribution_variance -;20 distribution_standard_deviation -;21 distribution_skewness -;22 distribution_kurtosis -;23 distribution_moment order;24 distribution_entropy -;25 distribution_logentropy -;26 distribution_support -;27 distribution_sample -;28 distribution_stats -;29 distribution_interval -;30 distribution_expect -;31 distribution_rvs -;32 normal_distribution -;33 uniform_distribution -;34 logistic_distribution -;35 binomial_distribution -;36 make_distribution -;37 mixture_distribution -;38 histogram_distribution -;39 discrete_distribution -;40 censored_data -;41 right_censored -;42 left_censored -;43 interval_censored -;44 num_censored -;48 truncate -;49 order_statistic -;50 abs -;51 exp -;52 log -;53 distribution_add -;54 distribution_subtract -;55 distribution_subtract_from -;56 distribution_multiply -;57 distribution_divide -;58 distribution_divide_into -;59 distribution_negative -;60 distribution_power power;61 distribution_power_of base"

comptime _A_FIRST = 1
#: (lane w815) make_distribution's fourth shape parameter, in the slot of the law the call does not have
comptime _A_FOURTH = 0
comptime _A_LOC = 4
comptime _A_SCALE = 5
comptime _A_EXTRA = 6
comptime _A_COMPUTE = 7
comptime _Q_EXTRA_COUNT = 54
comptime _Q_CHOICE = 55
comptime _Q_SEED = 56
comptime _Q_SEED_GIVEN = 57
comptime _Q_CONDITIONAL = 58
#: (lane w820) SciPy's `method`: the way a quantity is computed, in the word expect and the histogram read otherwise
comptime _Q_METHOD = 58
#: (lane w889) the dtype words of the arrays 0 .. 5
comptime _Q_DTYPE = 59
#: 1: a method's caller keeps answers on the device, though it lent no array there (the schema's "device_answers")
comptime _Q_KEEPS = 65

#: The words of `method` (core/schema/functions/stats_objects.json packs them; those no body here runs are refused there). Each
#: names the way its quantity is computed, as scipy/stats/_distribution_infrastructure.py names its own; None (0) is this
#: library's choice. A word whose way a law does not have is refused by the entry (`_no_way`).
comptime LW_NONE = 0
#: the quantity's own closed form
comptime LW_FORMULA = 1
#: the logarithm's (the number's) exponential (logarithm)
comptime LW_LOGEXP = 2
#: one less the other tail
comptime LW_COMPLEMENT = 3
#: the integral over the law's probabilities (a sum over a discrete law's numbers)
comptime LW_QUADRATURE = 4
#: between two numbers: the difference, or the sum, of the tails at each
comptime LW_SUBTRACTION = 5
comptime LW_ADDITION = 6
#: the search for the number whose probability is reached
comptime LW_INVERSION = 7
#: the quantile of 1/2
comptime LW_ICDF = 8
#: the search for the densest number
comptime LW_OPTIMIZATION = 9
#: a uniform draw through the quantile
comptime LW_INVERSE_TRANSFORM = 10
#: a moment that is the same number for every law
comptime LW_GENERAL = 11
#: a central moment over the standard deviation to its order
comptime LW_NORMALIZE = 12

#: the most axes of an answer: a method puts one more in front of them (its runs)
comptime _RANK_MAX = TAILS_RANK_MAX - 1
#: the most refusals one call waits for: two of each of censored_data's three samples, three of its rows
comptime _WATCHES = 9
comptime _ORDER_MAX = 10000
#: the most whole numbers a sum over a discrete law takes a parameter, and in all
comptime _WINDOW_MAX = 1 << 22
comptime _WINDOW_ALL = 1 << 26
comptime _CONTINUOUS_ONLY = "NotImplementedError: Transformations are currently only supported for continuous RVs."
#: the words of one item of a lent list of arrays (core/function_call.mojo): its address, its element count, its dtype and the
#: address of its rank and extents
comptime _LIST_WORDS = 4


def _public_name(op: Int) -> String:
    """The operation's public name (refusals only)."""
    var text = String(LAW_FN_OPERATIONS)
    var code = String(op) + " "
    for row in text.split(";"):  # small-loop(the operation list, once per refusal)
        if row.startswith(code):
            var fields = row.split(" ")
            return "mojolearn.stats." + String(fields[1])
    return "mojolearn.stats"


def _shape_of(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, 9 * k, 9 * k + 1)


def _law_batch(where: String, address: Int, shape: List[Int]) raises -> List[Int]:
    """The shape of the parameters of the law at `address`, an array of `shape`."""
    if address == 0 or len(shape) == 0 or f5_count(shape) == 0:
        raise Error("ValueError: " + where + ": the array is no distribution of mojolearn.stats")
    var batch = List[Int]()
    for d in range(1, len(shape)):  # small-loop(the parameters' axes)
        batch.append(shape[d])
    if len(batch) > _RANK_MAX:
        raise Error("ValueError: " + where + ": the parameters of a distribution have at most " + String(_RANK_MAX) + " axes")
    return batch^


def _first_words(address: Int, words: Int, count: Int) -> List[UInt64]:
    """A law's words at the first of its `count` parameters, which say its structure, from host memory."""
    var values = fn_lent[DType.uint64](address, words * count)
    var first = List[UInt64](capacity=words)
    for word in range(words):  # small-loop(the law's words)
        first.append(values[word * count])
    return first^


def _joined(where: String, var shapes: List[List[Int]]) raises -> List[Int]:
    """The arrays' and the law's broadcast shape."""
    var shape = _broadcast(shapes)
    if len(shape) > _RANK_MAX:
        raise Error("ValueError: " + where + ": the result has " + String(len(shape)) + " axes; at most " + String(_RANK_MAX)
                    + " are supported")
    return shape^


struct _Call(Movable):
    """One call's request, its run and its answers."""

    var op: Int
    var where: String
    var a: F5IntPtr
    var q: F5IntPtr
    var number: Float64
    var compute: NativeDescriptorCall
    var run: LawRun
    var fields: FnResult
    #: the word `method` (LW_*); 0 of an operation that takes none
    var way: Int
    #: whether a method's caller keeps answers on the device (`_Q_KEEPS`)
    var keeps: Bool
    #: the answers made on the device, for a call one of whose arrays lies there: their words, names and shapes
    var made: LentAnswers
    var made_names: List[String]
    var made_shapes: List[List[Int]]
    var made_dtypes: List[Int]
    #: the refusals a call told by numbers on the device waits for (`watch`): their words, and how many numbers each one is of
    var watched: List[String]
    var found: List[Float64]
    #: the place of those counts, WATCHES of them
    var founds: Int
    #: the law's words at the first of its parameters, once `lent` has read them: its structure, and a mixture's weights
    var head: List[UInt64]
    #: of a law on the device that is divided into a number: how many of its supports begin below 0, and how many end above it
    var sides: List[Float64]

    def __init__(out self, op: Int, a: F5IntPtr, q: F5IntPtr, number: Float64, compute: NativeDescriptorCall):
        self.head = List[UInt64]()
        self.sides = List[Float64]()
        self.made_dtypes = List[Int]()
        self.watched = List[String]()
        self.found = List[Float64]()
        self.founds = -1
        self.keeps = op <= LO_RVS and q[unsafe_offset=_Q_KEEPS] != 0
        self.made = LentAnswers(True)
        self.made_names = List[String]()
        self.made_shapes = List[List[Int]]()
        self.way = q[unsafe_offset=_Q_METHOD] if op < LO_SUPPORT else 0
        self.op = op
        self.where = _public_name(op)
        self.a = a
        self.q = q
        self.number = number
        self.compute = compute
        self.run = LawRun()
        self.fields = FnResult(List[String](), List[Int]())

    def shape(self, k: Int) raises -> List[Int]:
        return _shape_of(self.q, k)

    def given(self, k: Int) -> Bool:
        return self.a[unsafe_offset=k] != 0

    def shape_if_given(self, k: Int) raises -> List[Int]:
        """Array k's shape, or none for an optional array left out (its rank word is -1, no array's)."""
        if not self.given(k):
            return List[Int]()
        return self.shape(k)

    def input(mut self, k: Int, to: List[Int]) raises -> Int:
        """Array k of the call, broadcast."""
        if self.a[unsafe_offset=k] == 0:
            raise Error("RuntimeError: " + self.where + ": a required argument is not lent")
        return self.run.broadcast(self.a[unsafe_offset=k], _shape_of(self.q, k), to, self.q[unsafe_offset=_Q_DTYPE + k])

    def there(self, k: Int) -> Bool:
        """Whether array k is given and lies on the device."""
        return self.given(k) and on_device(self.q[unsafe_offset=_Q_DTYPE + k])

    def watch(mut self, place: Int, count: Int, rule: Int, var text: String):
        """The call is refused with `text` where one of `count` numbers (or rows) at `place` of the room breaks `rule` (core/
        dist_law_cells.mojo BREAKS_*): counted by the run, told by `finish`. At most _WATCHES a call."""
        if count == 0:
            return
        if self.founds < 0:
            self.founds = self.run.hold(_WATCHES)
        self.run.breaks(place, count, rule, self.run.constant(D64_ZERO, 1), self.founds + len(self.watched))
        self.watched.append(text^)

    def _head_home(mut self, words: Int, count: Int) raises -> List[UInt64]:
        """`_first_words` of a law on the device: a run of its own gathers them there, and they come home with its one wait, as
        float64 words whatever width the law has there. A call that divides by the law is told by the same run on which side of
        0 its supports lie (`sides`: the two ends are the words behind a component's fixed ones, whatever the law)."""
        var r = LawRun()
        var law = r.array(self.a[unsafe_offset=0], words * count, self.q[unsafe_offset=_Q_DTYPE])
        var numbers = List[UInt64](capacity=words)
        for word in range(words):  # small-loop(the law's words)
            numbers.append(dw(Float64(word)))
        var which = r.put(numbers)
        var one = List[Int]()
        var first = r.hold(words)
        r.cell(DLC_WORDS, words, r.plan(Spread(1, one.copy()), one), which, which, law, count, 1, first)
        var home = List[UInt64](length=words, fill=D64_ZERO)
        r.answer_into(first, home)
        var sides = List[Float64](length=2, fill=0.0)
        var corner = DL_HEAD + CW_FIXED
        if self.op == LO_DIVIDE_INTO and words > corner + 1:
            var found = r.hold(2)
            var zero = r.constant(D64_ZERO, 1)
            r.breaks(law + corner * count, count, BREAKS_NEGATIVE, zero, found)
            r.breaks(law + (corner + 1) * count, count, BREAKS_POSITIVE, zero, found + 1)
            r.answer_into(found, sides)
        r.run(self.compute)
        lent_home_counted()
        _ = len(home)  # (written by the run through their addresses: named again past it)
        _ = len(sides)
        self.sides = sides^
        return home^

    def lent(mut self) raises -> Law:
        """The call's law with its words in the room, under the call's own loc and scale where they are given. Its structure is
        read once a call, however often this is asked."""
        var given = _shape_of(self.q, 0)
        var batch = _law_batch(self.where, self.a[unsafe_offset=0], given)
        var held = f5_count(batch)
        if len(self.head) == 0:
            if self.there(0):
                var home = self._head_home(given[0], held)
                self.head = home^
            else:
                self.head = _first_words(self.a[unsafe_offset=0], given[0], held)
        var law = law_parse(self.where, self.head, batch^, held)
        law.place = self.run.array(self.a[unsafe_offset=0], law.words * law.count, self.q[unsafe_offset=_Q_DTYPE])
        if not self.given(_A_LOC) and not self.given(_A_SCALE):
            return law^
        var shapes: List[List[Int]] = [law.shape.copy()]
        for k in range(_A_LOC, _A_SCALE + 1):  # small-loop(loc and scale)
            if self.given(k):
                shapes.append(self.shape(k))
        var to = _joined(self.where, shapes^)
        var count = f5_count(to)
        var loc = self.input(_A_LOC, to) if self.given(_A_LOC) else self.run.constant(D64_ZERO, count)
        var scale = self.input(_A_SCALE, to) if self.given(_A_SCALE) else self.run.constant(D64_ONE, count)
        return shifted(self.run, law, to, loc, scale, True)

    def out(mut self, var name: String, shape: List[Int], at: Int, dtype: Int = FN_F64) raises:
        """The words at `at` as the answer `name`: a host field, or, of a call one of whose arrays lies on the device or whose caller
        keeps its answers there, device words `finish` makes a field of (core/device_lent.mojo LentAnswers)."""
        var count = f5_count(shape)
        if (self.run.lent != 0 or self.keeps) and count > 0:
            self.run.out_word = dtype | DEVICE_ARRAY_BIT
            self.run.answer(at, self.made.alloc(8 * count), count)
            self.made_names.append(name^)
            self.made_shapes.append(shape.copy())
            self.made_dtypes.append(dtype)
            return
        var which = self.fields.named(name^, dtype)
        var address = self.fields.alloc(which, shape)
        self.run.answer(at, address, count)

    def finish(mut self) raises -> Int:
        var compute = self.compute
        if len(self.watched) > 0:
            self.found = List[Float64](length=len(self.watched), fill=0.0)
            self.run.out_word |= 1 << (DLR_HOME + len(self.run.answers))
            self.run.answer(self.founds, Int(self.found.unsafe_ptr()), len(self.found))
        if len(self.run.answers) > 0:
            self.run.run(compute)
        for k in range(len(self.watched)):  # small-loop(the refusals the call waited for)
            if self.found[k] > 0.0:
                raise Error(self.watched[k].copy())
        for k in range(len(self.made_names)):  # small-loop(the answers on the device: none, or at most four)
            var answer = self.made.field(k, self.made_names[k].copy(), self.made_dtypes[k], self.made_shapes[k])
            self.fields.fields.append(answer^)
        return self.fields.mint()

    def out_law(mut self, law: Law) raises:
        """The law as the answer, its words first."""
        var shape: List[Int] = [law.words]
        shape.extend(law.shape.copy())
        self.out(String("law"), shape, law.place)


# ================================================================ the word `method`


def _no_way(c: _Call, why: String) raises:
    """The refusal of a word whose way this distribution does not have (NotImplementedError, as SciPy's)."""
    raise Error("NotImplementedError: " + c.where + ": this `method` is not available here: " + why)


def _plain_base(law: Law) -> Bool:
    """One base law, at most shifted and scaled, that is no table: what has closed forms of its own."""
    return len(law.parts) == 1 and law.parts[0].plain() and not law.parts[0].is_table()


def _logs_of_tails(law: Law) -> Bool:
    """A component whose tails' logarithms are taken of the tails (core/dist_law_run.mojo `_base_tails`)."""
    for part in law.parts:  # small-loop(the components)
        if part.is_table() or part.is_discrete():
            return True
    return False


def _check_tail_way(c: _Call, law: Law, two: Bool, log: Bool, upper: Bool) raises:
    """The words a distribution function takes, against its arguments and its law (once per call that names one)."""
    var way = c.way
    if two:
        if way == LW_LOGEXP and log and not upper:
            if law.far():
                _no_way(c, "the mass of this truncation is no float64 number, only its logarithm; use 'subtraction'")
            return
        if way != LW_SUBTRACTION and way != LW_ADDITION:
            _no_way(c, "between two numbers it is " + (String("'addition'") if upper else String("'subtraction'")))
        return
    if way == LW_SUBTRACTION or way == LW_ADDITION:
        _no_way(c, "it is of two arguments, x and y")
    if way == LW_FORMULA and log and _logs_of_tails(law):
        _no_way(c, "the logarithm is taken of the probability; use 'logexp'")
    if law.far() and way == (LW_LOGEXP if log else LW_FORMULA):
        _no_way(c, "the mass of this truncation is no float64 number, only its logarithm; use "
                + (String("'formula'") if log else String("'logexp'")))


# ================================================================ the methods of points and probabilities


def _elements(mut c: _Call) raises -> Int:
    var law = c.lent()
    var shapes: List[List[Int]] = [law.shape.copy(), c.shape(_A_FIRST)]
    var two = c.given(_A_FIRST + 1)
    if two:
        shapes.append(c.shape(_A_FIRST + 1))
    var shape = _joined(c.where, shapes^)
    var at = Spread(1, shape.copy())
    var n = at.count()
    if n == 0:
        var which = c.fields.named(String("result"), FN_F64)
        _ = c.fields.alloc(which, shape)
        return c.fields.mint()
    var x = c.input(_A_FIRST, shape)
    var answer: Int
    if c.op >= LO_ICDF:
        var kind = GIVEN_LOWER
        if c.op == LO_ILOGCDF:
            kind = GIVEN_LOG_LOWER
        elif c.op == LO_ICCDF:
            kind = GIVEN_UPPER
        elif c.op == LO_ILOGCCDF:
            kind = GIVEN_LOG_UPPER
        if c.way == LW_FORMULA and not law_quantile_closed(law, kind):
            _no_way(c, "this quantile has no closed form; use 'inversion'")
        if c.way == LW_COMPLEMENT:
            # the other tail's quantile of one less the probability (GIVEN_*: an even code and the next one are the two tails)
            var given = Pair(c.run.hold(n), c.run.hold(n))
            c.run.cell(DLC_LOG_PAIR if kind >= GIVEN_LOG_LOWER else DLC_PAIR, n, x, given.low, given.high, 0)
            answer = law_quantile(c.run, law, at, given.high, kind + 1 if kind % 2 == 0 else kind - 1)
        else:
            answer = law_quantile(c.run, law, at, x, kind, c.way == LW_INVERSION)
    elif c.op >= LO_CDF:
        var log = c.op == LO_LOGCDF or c.op == LO_LOGCCDF
        var by_logs = log or law.far()
        var upper = c.op == LO_CCDF or c.op == LO_LOGCCDF
        if c.way != LW_NONE:
            _check_tail_way(c, law, two, log, upper)
            if c.way == LW_LOGEXP:
                by_logs = not log
        var t: Pair
        if two:
            if law.discrete():
                raise Error("NotImplementedError: Two argument cdf functions are currently only supported for "
                            + "continuous distributions.")
            var y = c.input(_A_FIRST + 1, shape)
            var both = c.run.hold(2 * n)
            c.run.copy_to(x, both, n)
            c.run.copy_to(y, both + n, n)
            var ends = law_tails(c.run, law, Spread(2, shape.copy()), both, by_logs)
            t = Pair(c.run.hold(n), c.run.hold(n))
            c.run.cell(DLC_LOG_BETWEEN if by_logs else DLC_BETWEEN, n, ends.low, ends.high, ends.low + n, ends.high + n, t.low,
                       t.high)
        else:
            t = law_tails(c.run, law, at, x, by_logs)
        var turned = c.way == LW_COMPLEMENT
        answer = c.run.copy_of(t.high if upper != turned else t.low, n)
        if by_logs and not log:
            c.run.cell(DLC_EXP, n, answer, answer)
        elif log and not by_logs:
            c.run.cell(DLC_LOG, n, answer)
        if turned:
            var less = Pair(c.run.hold(n), c.run.hold(n))
            c.run.cell(DLC_LOG_PAIR if log else DLC_PAIR, n, answer, less.low, less.high, 0)
            answer = less.high
    else:
        var mass = c.op == LO_PMF or c.op == LO_LOGPMF
        var log = c.op == LO_LOGPDF or c.op == LO_LOGPMF
        var itself = c.way == LW_FORMULA and not log
        if itself and not _plain_base(law):
            _no_way(c, "the density is the exponential of its logarithm; use 'logexp'")
        itself = itself and mass == law.discrete()
        var d = law_density_itself(c.run, law, at, x) if itself else law_density(c.run, law, at, x)
        answer = c.run.copy_of(d, n)
        if mass == law.discrete():
            if not log and not itself:
                c.run.cell(DLC_EXP, n, d, answer)
            elif log and c.way == LW_LOGEXP:
                c.run.cell(DLC_EXP, n, d, answer)
                c.run.cell(DLC_LOG, n, answer)
        elif mass:
            c.run.cell(DLC_NO_MASS, n, d, answer, 1 if log else 0)
        else:
            c.run.cell(DLC_ATOM, n, d, answer, 1 if log else 0)
    c.out(String("result"), shape, answer)
    return c.finish()


# ================================================================ the methods of the law alone


def _window(mut c: _Call, law_shape: List[Int], count: Int, centre_order: Int, central: Bool) raises -> Int:
    """A sum over a discrete law's numbers, for what has no closed form: the range that holds all but about 2^-53 of its mass is
    asked for first. centre_order < 0: the entropy."""
    var low = List[Float64](length=count, fill=0.0)
    var high = List[Float64](length=count, fill=0.0)
    var ask = _Call(c.op, c.a, c.q, c.number, c.compute)
    ask.head = c.head.copy()  # (the structure is known: a law on the device gives it once a call)
    var asked = ask.lent()
    var small = ask.run.constant(dw(Float64(8.673617379884035e-19)), count)  # 2^-60
    var large = ask.run.constant(dw(Float64(0.9999999999999999)), count)  # 1 - 2^-53
    var one = Spread(1, law_shape.copy())
    var from_low = law_quantile(ask.run, asked, one, small, GIVEN_LOWER)
    var to_high = law_quantile(ask.run, asked, one, large, GIVEN_LOWER)
    ask.run.answer_into(from_low, low)
    ask.run.answer_into(to_high, high)
    ask.run.run(c.compute)
    var numbers = 1
    for b in range(count):  # small-loop(the law's parameters: the longest range of whole numbers)
        var span = high[b] - low[b]
        if span != span:
            continue
        if not (span < Float64(_WINDOW_MAX)):
            raise Error("ValueError: " + c.where + ": the sum over this distribution's whole numbers is longer than "
                        + String(_WINDOW_MAX) + " of them")
        numbers = max(numbers, Int(span) + 1)
    if numbers * count > _WINDOW_ALL:
        raise Error("ValueError: " + c.where + ": the sums over this distribution's whole numbers hold more than "
                    + String(_WINDOW_ALL) + " of them; ask for fewer parameters at a time")
    var law = c.lent()
    var first = c.run.array_of(low)
    var centre = c.run.constant(D64_ZERO, count)
    if central:
        var means = LawMeans(c.run, law.alone(0, len(law.parts[0].ops)))
        centre = means.mean(c.run)
    var dst = law_window(c.run, law, first, numbers, centre, centre_order)
    if centre_order >= 0 and c.op == LO_MOMENT and c.q[unsafe_offset=_Q_CHOICE] == 2:
        var means = LawMeans(c.run, law.alone(0, len(law.parts[0].ops)))
        var spread = means.about(c.run, centre, 2)
        c.run.cell(DLC_STANDARD, count, dst, spread, centre_order)
    if c.op == LO_LOGENTROPY:
        c.run.cell(DLC_LOG, count, dst)
    elif c.op == LO_DEVIATION:
        c.run.cell(DLC_ROOT, count, dst)
    c.out(String("result"), law_shape, dst)
    var handle = c.finish()
    _ = len(low)  # (read by the run through its address: named again past it)
    _ = len(high)
    return handle


def _standardized(mut c: _Call, mut means: LawMeans, n: Int) -> Int:
    """E ((y - mean) / deviation)^n, a row."""
    var count = means.law.count
    if n <= 2 and c.way != LW_NORMALIZE:
        return c.run.constant(D64_ZERO if n == 1 else D64_ONE, count)
    var mean = means.mean(c.run)
    var spread = means.about(c.run, mean, 2)
    var moment = c.run.copy_of(means.about(c.run, mean, n), count)
    c.run.cell(DLC_STANDARD, count, moment, spread, n)
    return moment


def _formed_closed(law: Law) -> Bool:
    """Every component's moments are closed forms: base laws, at most shifted and scaled, and bins (a table of points has its
    sum)."""
    for part in law.parts:  # small-loop(the components)
        if not part.plain() or part.base == DL_POINTS:
            return False
    return True


def _check_summary_way(c: _Call, law: Law, summed: Bool, n: Int, kind: Int) raises:
    """The words a summary of the law takes, against the law and a moment's order and kind (once per call that names one)."""
    var way = c.way
    if c.op == LO_MODE:
        if way == LW_FORMULA and not law_mode_closed(law):
            _no_way(c, "this distribution's mode has no closed form; use 'optimization'")
        return
    var standard = c.op == LO_MOMENT and kind == 2
    if way == LW_GENERAL:
        if n > kind:
            _no_way(c, "only the moment of order 0, the central one of order 1 and the standardized ones of order 1 and 2 are "
                    + "the same for every distribution")
    elif way == LW_NORMALIZE:
        if c.op == LO_MOMENT and not standard:
            _no_way(c, "it makes a standardized moment of a central one")
    elif way == LW_QUADRATURE:
        if standard:
            _no_way(c, "a standardized moment is made of the central one; use 'normalize'")
    elif way == LW_FORMULA:
        if c.op == LO_SKEWNESS or c.op == LO_KURTOSIS or standard:
            if not _plain_base(law) or (standard and n != 3 and n != 4):
                _no_way(c, "it has no closed form of its own; use 'normalize'")
        elif not _formed_closed(law) or (c.op == LO_ENTROPY and (summed or len(law.parts) > 1)) or (summed and n > 4):
            _no_way(c, "it has no closed form; use 'quadrature'")


def _order(c: _Call) raises -> Int:
    var v = c.number
    if not (v >= 0.0 and v < 9.0e15) or Float64(Int(v)) != v:
        raise Error("ValueError: Argument `order` of `" + c.where + "` must be a finite integer greater than or equal to 0.")
    if v > Float64(_ORDER_MAX):
        raise Error("ValueError: " + c.where + ": order must be at most " + String(_ORDER_MAX))
    return Int(v)


def _summary(mut c: _Call) raises -> Int:
    var law = c.lent()
    var shape = law.shape.copy()
    var count = law.count
    var summed = law.discrete() and not law.parts[0].is_table()
    var n = _order(c) if c.op == LO_MOMENT else 0
    var kind = c.q[unsafe_offset=_Q_CHOICE]
    if c.way != LW_NONE:
        _check_summary_way(c, law, summed, n, kind)
    if c.op == LO_MODE:
        var mode = law_mode(c.run, law, c.way == LW_OPTIMIZATION)
        c.out(String("result"), shape, mode)
        return c.finish()
    if c.op == LO_MEDIAN:
        var half = c.run.constant(D64_HALF, count)
        var median = law_quantile(c.run, law, Spread(1, shape.copy()), half, GIVEN_LOWER)
        c.out(String("result"), shape, median)
        return c.finish()
    if c.op == LO_SUPPORT:
        var ends = law_ends(c.run, law)
        c.out(String("low"), shape, ends.low)
        c.out(String("high"), shape, ends.high)
        return c.finish()
    if summed and (c.op == LO_ENTROPY or c.op == LO_LOGENTROPY):
        c.run = LawRun()
        return _window(c, shape, count, -1, False)
    var by_nodes = c.way == LW_QUADRATURE
    if summed and (n > 4 or by_nodes):
        var order = n if c.op == LO_MOMENT else (1 if c.op == LO_MEAN else 2)
        c.run = LawRun()
        return _window(c, shape, count, order, c.op != LO_MEAN and (c.op != LO_MOMENT or kind != 0))
    var means = LawMeans(c.run, law^, by_nodes)
    var answer: Int
    if c.op == LO_ENTROPY or c.op == LO_LOGENTROPY:
        answer = means.entropy(c.run)
        if c.op == LO_LOGENTROPY:
            answer = c.run.copy_of(answer, count)
            c.run.cell(DLC_LOG, count, answer)
    elif c.op == LO_MEAN:
        answer = means.mean(c.run)
    elif c.op == LO_VARIANCE or c.op == LO_DEVIATION:
        var mean = means.mean(c.run)
        answer = c.run.copy_of(means.about(c.run, mean, 2), count)
        if c.op == LO_DEVIATION:
            c.run.cell(DLC_ROOT, count, answer)
    elif c.way == LW_FORMULA and (c.op != LO_MOMENT or kind == 2):
        # the skewness or the kurtosis itself, not a central moment over the deviation
        var third = c.op == LO_SKEWNESS or (c.op == LO_MOMENT and n == 3)
        answer = means.shape_of(c.run, 2 if third else 3)
        if not third and not (c.op == LO_KURTOSIS and kind == 1):
            c.run.cell(DLC_PLUS, count, answer, 3)
    elif c.op == LO_SKEWNESS:
        answer = _standardized(c, means, 3)
    elif c.op == LO_KURTOSIS:
        answer = _standardized(c, means, 4)
        if kind == 1:
            c.run.cell(DLC_PLUS, count, answer, -3)
    elif by_nodes:
        var centre = means.zero if kind == 0 else means.mean(c.run)
        answer = means.about(c.run, centre, n)
    elif kind == 0:
        answer = means.raw(c.run, n) if n > 0 else c.run.constant(D64_ONE, count)
    elif kind == 1:
        if n <= 1:
            answer = c.run.constant(D64_ONE if n == 0 else D64_ZERO, count)
        else:
            var mean = means.mean(c.run)
            answer = means.about(c.run, mean, n)
    else:
        answer = _standardized(c, means, n)
    if n <= 2 and c.op == LO_MOMENT:
        answer = _inside(c, means, answer)
    c.out(String("result"), shape, answer)
    return c.finish()


def _inside(mut c: _Call, means: LawMeans, row: Int) -> Int:
    """A constant's row, NaN where the parameters are outside their domain (whose support has NaN ends)."""
    var count = means.law.count
    var dst = c.run.hold(count)
    c.run.cell(DLC_INSIDE, count, row, means.ends.low, dst)
    return dst


def _table_law(c: _Call, law: Law) raises:
    if not law.parts[0].is_table() or not law.parts[0].plain():
        raise Error("ValueError: " + c.where + ": the distribution is a table: rv_histogram or rv_discrete(values=)")


def _confidence_text(where: String) -> String:
    """interval's refusal, made where it is raised or waited for (lane w1410: it was made in every call of it)."""
    return "ValueError: " + where + ": confidence must be between 0 and 1 inclusive"


def _table_summary(mut c: _Call) raises -> Int:
    """stats, interval and expect of rv_histogram and rv_discrete(values=): the classic forms."""
    var law = c.lent()
    _table_law(c, law)
    if c.op == LO_INTERVAL:
        var shapes: List[List[Int]] = [law.shape.copy(), c.shape(_A_FIRST)]
        var shape = _joined(c.where, shapes^)
        var n = f5_count(shape)
        var at = Spread(1, shape.copy())
        if not c.there(_A_FIRST):
            var values = fn_lent[DType.float64](c.a[unsafe_offset=_A_FIRST], f5_count(c.shape(_A_FIRST)))
            for k in range(len(values)):  # small-loop(the confidences asked for)
                if values[k] < 0.0 or values[k] > 1.0:
                    raise Error(_confidence_text(c.where))
        # (1 - confidence) / 2 on each side
        var one = c.run.constant(D64_ONE, 1)
        var confidence = c.input(_A_FIRST, shape)
        if c.there(_A_FIRST):
            c.watch(confidence, n, BREAKS_OUTSIDE, _confidence_text(c.where))
        var side = c.run.hold(n)
        var none = List[Int]()
        c.run.cell(DLC_POWERS, n, c.run.plan(at, none), one, confidence, side, 1)
        c.run.cell(DLC_SIGNED, n, c.run.constant(dw(-0.5), n), side, 1)
        var low = law_quantile(c.run, law, at, side, GIVEN_LOWER)
        var high = law_quantile(c.run, law, at, side, GIVEN_UPPER)
        c.out(String("low"), shape, low)
        c.out(String("high"), shape, high)
        return c.finish()
    var shape = law.shape.copy()
    var count = law.count
    if c.op == LO_EXPECT:
        var shapes: List[List[Int]] = [law.shape.copy()]
        for k in range(_A_FIRST, _A_FIRST + 2):  # small-loop(lb and ub)
            if c.given(k):
                shapes.append(c.shape(k))
        var to = _joined(c.where, shapes^)
        if not same_ints(to, shape):
            raise Error("ValueError: " + c.where + ": lb and ub must broadcast to the shape of loc and scale, "
                        + _np_shape(shape))
        var lb = c.input(_A_FIRST, shape) if c.given(_A_FIRST) else c.run.constant(D64_NEG_INF, count)
        var ub = c.input(_A_FIRST + 1, shape) if c.given(_A_FIRST + 1) else c.run.constant(D64_INF, count)
        var row = law.row(law.parts[0].op_word(0)) if len(law.parts[0].ops) > 0 else -1
        var loc = row + count if row >= 0 else c.run.constant(D64_ZERO, count)
        var scale = row + 2 * count if row >= 0 else c.run.constant(D64_ONE, count)
        var hist = law.parts[0].base == DL_HIST
        var rows = (law.parts[0].load - 3) // 4 if hist else law.parts[0].load // 4
        var dst = c.run.hold(count)
        c.run.cell(DLC_HIST_EXPECT if hist else DLC_POINTS_EXPECT, count, law.row(law.parts[0].load_word()), count, rows, loc,
                   scale, lb, ub, c.q[unsafe_offset=_Q_CHOICE], 1 if c.q[unsafe_offset=_Q_CONDITIONAL] != 0 else 0, dst)
        c.out(String("result"), shape, dst)
        return c.finish()
    var letters = fn_text(c.a[unsafe_offset=_A_EXTRA], c.q[unsafe_offset=_Q_EXTRA_COUNT]) if c.a[unsafe_offset=_A_EXTRA] != 0 else String("mv")
    for k in range(letters.byte_length()):  # small-loop(the letters of one short text, by byte: m v s k)
        var letter = Int(letters.as_bytes()[k])
        if letter != 109 and letter != 118 and letter != 115 and letter != 107:
            raise Error("ValueError: " + c.where + ": moments is made of the letters 'mvsk', got '" + letters + "'")
    if letters.byte_length() == 0:
        raise Error("ValueError: " + c.where + ": moments must name at least one of 'm', 'v', 's', 'k'")
    var means = LawMeans(c.run, law^)
    if "m" in letters:
        var mean = means.mean(c.run)
        c.out(String("mean"), shape, mean)
    if "v" in letters:
        var mean = means.mean(c.run)
        var spread = means.about(c.run, mean, 2)
        c.out(String("variance"), shape, spread)
    if "s" in letters:
        var skew = _standardized(c, means, 3)
        c.out(String("skewness"), shape, skew)
    if "k" in letters:
        var kurt = _standardized(c, means, 4)
        c.run.cell(DLC_PLUS, count, kurt, -3)
        c.out(String("kurtosis"), shape, kurt)
    return c.finish()


def _draws(mut c: _Call) raises -> Int:
    """sample: a law of shape s and a sample shape t give t + s draws. rvs, the classic form: `size` is the whole shape."""
    var law = c.lent()
    var shape = List[Int]()
    var sized = c.a[unsafe_offset=_A_EXTRA] != 0
    if sized:
        var lengths = fn_lent[DType.float64](c.a[unsafe_offset=_A_EXTRA], c.q[unsafe_offset=_Q_EXTRA_COUNT])
        for k in range(len(lengths)):  # small-loop(the shape's axes)
            if lengths[k] < 0.0:
                raise Error("ValueError: negative dimensions are not allowed")
            shape.append(Int(lengths[k]))
    if c.op == LO_SAMPLE or not sized:
        shape.extend(law.shape.copy())
    else:
        var shapes: List[List[Int]] = [shape.copy(), law.shape.copy()]
        if not same_ints(_joined(c.where, shapes^), shape):
            raise Error("ValueError: " + c.where + ": size does not match the broadcast shape of the parameters. "
                        + _np_shape(shape) + ", " + _np_shape(law.shape))
    if len(shape) > _RANK_MAX:
        raise Error("ValueError: " + c.where + ": the draws have " + String(len(shape)) + " axes; at most "
                    + String(_RANK_MAX) + " are supported")
    var seed = UInt64(c.q[unsafe_offset=_Q_SEED]) if c.q[unsafe_offset=_Q_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, c.where)
    if f5_count(shape) == 0:
        var which = c.fields.named(String("result"), FN_F64)
        _ = c.fields.alloc(which, shape)
        return c.fields.mint()
    # the bounds of the uniforms that choose a component (one parameter: a mixture has no other shape)
    var cumulative: List[UInt64] = [D64_ZERO]
    var total = 0.0
    if len(law.parts) > 1:
        for k in range(len(law.parts)):  # small-loop(the components)
            total += dv(c.head[law.parts[k].at + CW_WEIGHT])
            cumulative.append(dw(total) if k < len(law.parts) - 1 else dw(2.0))
    var x = law_draws(c.run, law, Spread(1, shape.copy()), seed, cumulative)
    c.out(String("result"), shape, x)
    return c.finish()


# ================================================================ the constructors


@always_inline
def _shape_slot(k: Int) -> Int:
    """The request's slot of a constructor's k-th shape parameter: 1 .. 3, and (lane w815) the law's own slot 0 for a fourth,
    which a call that makes a law from a name does not lend."""
    return _A_FIRST + k if k < 3 else _A_FOURTH


def _parameters(mut c: _Call, count: Int, mut to: List[Int]) raises -> List[Int]:
    """The call's first `count` own arrays over their broadcast shape, which is written to `to` (Normal's mu and sigma are 0 and
    1 where they are not given)."""
    var shapes = List[List[Int]]()
    for k in range(count):  # small-loop(the parameters)
        if c.given(_shape_slot(k)):
            shapes.append(c.shape(_shape_slot(k)))
        elif c.op != LO_NORMAL:
            raise Error("TypeError: " + c.where + ": the distribution takes " + String(count) + " parameters")
    to = _joined(c.where, shapes^)
    if f5_count(to) == 0:
        raise Error("ValueError: " + c.where + ": the parameters hold no number")
    var places = List[Int]()
    for k in range(count):  # driver-loop: over the parameters
        if c.given(_shape_slot(k)):
            places.append(c.input(_shape_slot(k), to))
        else:
            places.append(c.run.constant(D64_ZERO if k == 0 else D64_ONE, f5_count(to)))
    return places^


def _constructor(mut c: _Call) raises -> Int:
    var to = List[Int]()
    var dist = ST_NORM
    var count = 0
    if c.op == LO_NORMAL or c.op == LO_UNIFORM:
        count = 2
        if c.op == LO_UNIFORM:
            dist = ST_MORE + CONT_UNIFORM
    elif c.op == LO_LOGISTIC:
        dist = ST_MORE + CONT_LOGISTIC
    elif c.op == LO_BINOMIAL:
        dist = ST_BINOM
        count = 2
    else:
        var name = fn_text(c.a[unsafe_offset=_A_EXTRA], c.q[unsafe_offset=_Q_EXTRA_COUNT])
        dist = -1
        for d in range(ST_DIST_COUNT):  # small-loop(the distributions' names, once per call)
            if _dist_name(d) == name:
                dist = d
        if dist < 0:
            raise Error("ValueError: " + c.where + ": dist must name a distribution of mojolearn.stats, got '" + name + "'")
        # (SciPy's make_distribution refuses these six in these words: scipy/stats/_distribution_infrastructure.py; the last
        # four are laws of lanes w808 and w810)
        if (dist == ST_MORE + CONT_VONMISES or dist == ST_HYPERGEOM or dist == ST_LEVY_STABLE or dist == ST_NCH_FISHER
                or dist == ST_NCH_WALLENIUS or dist == ST_POISSON_BINOM):
            raise Error("NotImplementedError: `" + name + "` is not supported.")
        var op = ST_DIST_BASE + 8 * dist
        count = _shape_count(op) + (1 if _shape_in_scale(op) or _third_shape(op) else 0) + (1 if dist_fourth(dist) else 0)
        for k in range(count, 4):  # small-loop(the parameters it does not have)
            if c.given(_shape_slot(k)):
                raise Error("TypeError: " + c.where + ": `" + name + "` takes " + String(count) + " parameters")
    var places = _parameters(c, count, to)
    var held = f5_count(to)
    var law: Law
    if c.op == LO_NORMAL or c.op == LO_UNIFORM:
        var scale = places[1]
        if c.op == LO_UNIFORM:
            scale = c.run.hold(held)
            c.run.cell(DLC_POWERS, held, c.run.plan(Spread(1, to.copy()), to), places[0], places[1], scale, 1)
        var none = List[Int]()
        var standard = base_law(c.run, dist, none, none)
        law = scaled_law(c.run, standard, to, places[0], scale)
    else:
        law = base_law(c.run, dist, places, to)
        if c.op == LO_MAKE and (c.given(_A_LOC) or c.given(_A_SCALE)):
            # a frozen distribution's own shift and scale (stats.gamma(2, loc=1, scale=3)): NaN where the scale is not positive
            var shapes: List[List[Int]] = [to.copy()]
            for k in range(_A_LOC, _A_SCALE + 1):  # small-loop(the two)
                if c.given(k):
                    shapes.append(c.shape(k))
            var wide = _joined(c.where, shapes^)
            var n = f5_count(wide)
            if n == 0:
                raise Error("ValueError: " + c.where + ": the parameters hold no number")
            var shift = c.input(_A_LOC, wide) if c.given(_A_LOC) else c.run.constant(D64_ZERO, n)
            var scale = c.input(_A_SCALE, wide) if c.given(_A_SCALE) else c.run.constant(D64_ONE, n)
            law = scaled_law(c.run, law, wide, shift, scale)
    c.out_law(law)
    return c.finish()


def _put_law(mut c: _Call, words: List[UInt64]) raises -> Int:
    """A law whose words the host has: a table's, or a mixture's components one after another."""
    var shape: List[Int] = [len(words)]
    var which = c.fields.named(String("law"), FN_F64)
    var dst = fn_lent[DType.uint64](c.fields.alloc(which, shape), len(words))
    for k in range(len(words)):  # small-loop(the law's words)
        dst[k] = words[k]
    return c.fields.mint()


def _mixture(mut c: _Call) raises -> Int:
    var table = c.a[unsafe_offset=_A_EXTRA]
    var head = fn_lent[DType.int64](table, 1)
    var m = Int(head[0]) if len(head) > 0 else 0
    var items = fn_lent[DType.int64](table, 1 + m * _LIST_WORDS)
    if m == 0:
        raise Error("ValueError: `components` must contain at least one random variable.")
    var words: List[UInt64] = [dw(Float64(DL_MAGIC)), dw(Float64(m))]
    var starts = List[Int]()
    for j in range(m):  # driver-loop: over the components
        var at = Int(items[1 + j * _LIST_WORDS])
        var ranked = Int(items[1 + j * _LIST_WORDS + 3])
        var rank = Int(fn_lent[DType.int64](ranked, 1)[0])
        var axes = fn_lent[DType.int64](ranked, 1 + rank)
        var shape = List[Int]()
        for d in range(rank):  # small-loop(the array's axes)
            shape.append(Int(axes[1 + d]))
        var batch = _law_batch(c.where, at, shape)
        var count = f5_count(batch)
        var first = _first_words(at, shape[0], count)
        var law = law_parse(c.where, first, batch^, count)
        if len(law.parts) != 1 or law.discrete():
            raise Error("ValueError: Each element of `components` must be an instance of `ContinuousDistribution`.")
        if len(law.shape) != 0:
            raise Error("ValueError: All elements of `components` must have scalar shapes.")
        starts.append(len(words) + CW_WEIGHT)
        var given = fn_lent[DType.uint64](at, law.words)
        for word in range(DL_HEAD, law.words):  # small-loop(the component's words)
            words.append(given[word])
    var weights = List[Float64](length=m, fill=1.0 / Float64(m))
    if c.given(_A_FIRST):
        var shape = c.shape(_A_FIRST)
        if len(shape) != 1 or shape[0] != m:
            raise Error("ValueError: `components` and `weights` must have the same length.")
        var given = fn_lent[DType.float64](c.a[unsafe_offset=_A_FIRST], m)
        var total = 0.0
        var negative = False
        for j in range(m):  # small-loop(the weights)
            weights[j] = given[j]
            total += given[j]
            negative = negative or not (given[j] >= 0.0)
        if not (abs(total - 1.0) <= 1.0e-8 + 1.0e-5):
            raise Error("ValueError: `weights` must sum to 1.0.")
        if negative:
            raise Error("ValueError: All `weights` must be non-negative.")
    for j in range(m):  # small-loop(the weights)
        words[starts[j]] = dw(weights[j])
    return _put_law(c, words)


def _flat(c: _Call, k: Int) raises -> List[Float64]:
    """Array k of the call, read whole (a table's columns, at most DL_TABLE_MAX + 1 numbers)."""
    var n = f5_count(c.shape(k)) if c.given(k) else 0
    if n > DL_TABLE_MAX + 1:
        raise Error("ValueError: " + c.where + ": a table holds at most " + String(DL_TABLE_MAX) + " bins or points")
    return fn_numbers(c.a[unsafe_offset=k], n)


def _histogram(mut c: _Call) raises -> Int:
    """rv_histogram's table: the bins' edges, densities and tails."""
    var counts = _flat(c, _A_FIRST)
    var edges = _flat(c, _A_FIRST + 1)
    var n = len(counts)
    if n + 1 != len(edges) or n == 0:
        raise Error("ValueError: Number of elements in histogram content and histogram boundaries do not match, expected n "
                    + "and n+1.")
    var vary = False
    for k in range(n):  # small-loop(the bins)
        var width = edges[k + 1] - edges[k]
        if not (width > 0.0):
            raise Error("ValueError: " + c.where + ": the bin edges must increase")
        if not (abs(width - (edges[1] - edges[0])) <= 1.0e-8 + 1.0e-5 * (edges[1] - edges[0])):
            vary = True
    # 0 None, 1 True, 2 False (the word beside the value says whether one is given)
    var density = 0 if c.q[unsafe_offset=_Q_CONDITIONAL] == 0 else (1 if c.q[unsafe_offset=_Q_CHOICE] != 0 else 2)
    if density == 0 and vary:
        c.fields.notice(2, String("Bin widths are not constant. Assuming `density=True`.Specify `density` explicitly to "
                                  + "silence this warning."))
    var row = List[Int](length=1, fill=n)
    var past = List[Int](length=1, fill=n + 1)
    var x = c.input(_A_FIRST, row)
    var e = c.input(_A_FIRST + 1, past)
    var load = 4 * n + 3
    var table = c.run.hold(load)
    c.run.cell(DLC_HIST_BUILD, load, x, e, n, 1 if density == 1 or (density == 0 and vary) else 0, table)
    var made = List[UInt64](length=load, fill=D64_ZERO)
    c.run.answer_into(table, made)
    c.run.run(c.compute)
    # the corners of its density are its edges: the two ends, then the inner ones
    var words = law_words_of(DL_HIST, n + 1, load)
    var corner = DL_HEAD + 8
    words[corner] = made[0]
    words[corner + 1] = made[n]
    for k in range(1, n):  # small-loop(the inner edges)
        words[corner + 1 + k] = made[k]
    for k in range(load):  # small-loop(the table's words)
        words[corner + n + 1 + k] = made[k]
    return _put_law(c, words)


def _points(mut c: _Call) raises -> Int:
    """rv_discrete(values=(xk, pk))'s table: the points rising, their masses and tails."""
    if not c.given(_A_FIRST) or not c.given(_A_FIRST + 1) or not same_ints(c.shape(_A_FIRST), c.shape(_A_FIRST + 1)):
        raise Error("ValueError: xk and pk must have the same shape.")
    var masses = _flat(c, _A_FIRST + 1)
    var n = len(masses)
    var total = 0.0
    for k in range(n):  # small-loop(the points)
        if masses[k] < 0.0:
            raise Error("ValueError: All elements of pk must be non-negative.")
        total += masses[k]
    if n == 0 or n > DL_TABLE_MAX or not (abs(total - 1.0) <= 1.0e-8 + 1.0e-5):
        raise Error("ValueError: The sum of provided pk is not 1.")
    var load = 4 * n
    var table = c.run.hold(load)
    var x = c.run.array(c.a[unsafe_offset=_A_FIRST], n)
    var p = c.run.array(c.a[unsafe_offset=_A_FIRST + 1], n)
    c.run.cell(DLC_POINTS_PLACE, n, x, p, n, table)
    c.run.cell(DLC_POINTS_SUM, 2 * n, table, 0, n)
    var made = List[UInt64](length=load, fill=D64_ZERO)
    c.run.answer_into(table, made)
    c.run.run(c.compute)
    for k in range(1, n):  # small-loop(the points, rising)
        if not (dv(made[k]) > dv(made[k - 1])):
            raise Error("ValueError: xk may not contain duplicate values.")
    var words = law_words_of(DL_POINTS, 2, load)
    var corner = DL_HEAD + 8
    words[corner] = made[0]
    words[corner + 1] = made[n - 1]
    for k in range(load):  # small-loop(the table's words)
        words[corner + 2 + k] = made[k]
    return _put_law(c, words)


# ================================================================ censored data


def _sample_there(mut c: _Call, k: Int, name: String, finite: Bool) raises -> Pair:
    """core/censored_rows.mojo `one_dimension` of array k in the room of a call whose arrays lie on the device: its place, its length."""
    if not c.given(k):
        return Pair(0, 0)
    var shape = c.shape(k)
    if len(shape) != 1:
        raise Error("ValueError: `" + name + "` must be a one-dimensional sequence.")
    if shape[0] == 0:
        return Pair(0, 0)
    var place = c.input(k, shape)
    c.watch(place, shape[0], BREAKS_NAN, "ValueError: `" + name + "` must not contain nan.")
    if finite:
        c.watch(place, shape[0], BREAKS_INFINITE, "ValueError: `" + name + "` must contain only finite values.")
    return Pair(place, shape[0])


def _rows_there(mut c: _Call, k: Int) raises -> Pair:
    """core/censored_rows.mojo `check_rows` of array k, likewise: its place and how many rows it has."""
    var shape = c.shape_if_given(k)
    if not c.given(k) or (len(shape) == 1 and shape[0] == 0):
        return Pair(0, 0)
    if len(shape) != 2 or shape[1] != 2:
        raise Error("ValueError: `interval` must be a two-dimensional array with shape (m, 2), where m is the number of "
                    + "interval-censored values, but got shape " + _shape_text(shape))
    if shape[0] == 0:
        return Pair(0, 0)
    var place = c.input(k, shape)
    _watch_rows(c, place, shape[0])
    return Pair(place, shape[0])


def _watch_rows(mut c: _Call, place: Int, count: Int):
    """SciPy's refusals of rows (low, high)."""
    c.watch(place, count, BREAKS_ROW_NAN, "ValueError: `interval` must not contain nan.")
    c.watch(place, count, BREAKS_ROW_INFINITE, "ValueError: In each row in `interval`, both values must not be infinite.")
    c.watch(place, count, BREAKS_ROW_TURNED, "ValueError: In each row of `interval`, the left value must not exceed the right value.")


def _censored_there(mut c: _Call) raises -> Int:
    """`_censored` of a call one of whose arrays lies on the device: the same checks and rows, by the companion's cells, and the
    answer stays there."""
    if c.op == LO_NUM_CENSORED:
        var rows = _rows_there(c, 0)
        var number = c.run.constant(D64_ZERO, 1)
        if rows.high > 0:
            var counted = c.run.hold(1)
            c.run.breaks(rows.low, rows.high, BREAKS_ROW_CENSORED, number, counted)
            number = c.run.hold(1)
            c.run.cell(DLC_ROW, 1, counted, 0, number, ROW_COUNT)
        else:
            number = c.run.copy_of(number, 1)
        c.out(String("result"), List[Int](), number, FN_I64)
        return c.finish()
    var parts = List[Pair]()
    var kinds = List[Int]()
    var beside = 0
    if c.op == LO_CENSORED:
        parts.append(_sample_there(c, _A_FIRST, "uncensored", True))
        parts.append(_sample_there(c, _A_FIRST + 1, "left", True))
        parts.append(_sample_there(c, _A_FIRST + 2, "right", True))
        parts.append(_rows_there(c, _A_LOC))
        kinds = [ROW_KNOWN, ROW_BELOW, ROW_ABOVE, ROW_ITSELF]
    elif c.op == LO_INTERVAL_CENSORED:
        parts.append(_sample_there(c, _A_FIRST, "low", False))
        var ends = _sample_there(c, _A_FIRST + 1, "high", False)
        if ends.high != parts[0].high:
            raise Error("ValueError: `low` and `high` must have the same length.")
        beside = ends.low
        kinds = [ROW_ENDS]
    else:
        var shape = c.shape(_A_FIRST)
        var flags = c.shape(_A_FIRST + 1)
        if len(shape) != 1:
            raise Error("ValueError: `x` must be one-dimensional.")
        if len(flags) != 1:
            raise Error("ValueError: `censored` must be one-dimensional.")
        if flags[0] != shape[0]:
            raise Error("ValueError: `x` and `censored` must have the same length.")
        if shape[0] > 0:
            parts.append(Pair(c.input(_A_FIRST, shape), shape[0]))
            beside = c.input(_A_FIRST + 1, flags)
            c.watch(parts[0].low, shape[0], BREAKS_INFINITE, "ValueError: `x` must not contain nan or inf.")
        kinds = [ROW_FLAG_ABOVE if c.op == LO_RIGHT_CENSORED else ROW_FLAG_BELOW]
    var total = 0
    for part in parts:  # small-loop(the samples)
        total += part.high
    var rows = c.run.hold(2 * total)
    var first = 0
    for k in range(len(parts)):  # driver-loop: over the samples
        if parts[k].high > 0:
            c.run.cell(DLC_ROW, parts[k].high, parts[k].low, beside, rows + 2 * first, kinds[k])
        first += parts[k].high
    if c.op == LO_INTERVAL_CENSORED:
        _watch_rows(c, rows, total)
    var shape: List[Int] = [total, 2]
    c.out(String("interval"), shape, rows)
    return c.finish()


def _censored(mut c: _Call) raises -> Int:
    """scipy.stats.CensoredData and its class methods: the rows (low, high) of core/censored_rows.mojo."""
    for k in range(_A_LOC + 1):  # small-loop(the call's arrays)
        if c.there(k):
            return _censored_there(c)
    if c.op == LO_NUM_CENSORED:
        var which = c.fields.named(String("result"), FN_I64)
        var numbers: List[Int] = [rows_censored(c.a[unsafe_offset=0], c.shape(0))]
        c.fields.alloc_ints(which, List[Int](), numbers)
        return c.fields.mint()
    var counts = List[Int](length=4, fill=0)
    if c.op == LO_CENSORED:
        counts[0] = one_dimension("uncensored", c.a[unsafe_offset=_A_FIRST], c.shape_if_given(_A_FIRST), False)
        counts[1] = one_dimension("left", c.a[unsafe_offset=_A_FIRST + 1], c.shape_if_given(_A_FIRST + 1), False)
        counts[2] = one_dimension("right", c.a[unsafe_offset=_A_FIRST + 2], c.shape_if_given(_A_FIRST + 2), False)
        counts[3] = check_rows(c.a[unsafe_offset=_A_LOC], c.shape_if_given(_A_LOC))
    elif c.op == LO_INTERVAL_CENSORED:
        counts[0] = one_dimension("low", c.a[unsafe_offset=_A_FIRST], c.shape(_A_FIRST), True)
        if one_dimension("high", c.a[unsafe_offset=_A_FIRST + 1], c.shape(_A_FIRST + 1), True) != counts[0]:
            raise Error("ValueError: `low` and `high` must have the same length.")
    else:
        counts[0] = check_flagged(c.a[unsafe_offset=_A_FIRST], c.shape(_A_FIRST), c.shape(_A_FIRST + 1))
    var total = counts[0] + counts[1] + counts[2] + counts[3]
    var shape: List[Int] = [total, 2]
    var which = c.fields.named(String("interval"), FN_F64)
    var dst = c.fields.alloc(which, shape)
    if c.op == LO_CENSORED:
        rows_put[ROW_KNOWN](c.a[unsafe_offset=_A_FIRST], 0, counts[0], dst, 0)
        rows_put[ROW_BELOW](c.a[unsafe_offset=_A_FIRST + 1], 0, counts[1], dst, counts[0])
        rows_put[ROW_ABOVE](c.a[unsafe_offset=_A_FIRST + 2], 0, counts[2], dst, counts[0] + counts[1])
        rows_put[ROW_ITSELF](c.a[unsafe_offset=_A_LOC], 0, counts[3], dst, counts[0] + counts[1] + counts[2])
    elif c.op == LO_RIGHT_CENSORED:
        rows_put[ROW_FLAG_ABOVE](c.a[unsafe_offset=_A_FIRST], c.a[unsafe_offset=_A_FIRST + 1], total, dst, 0)
    elif c.op == LO_LEFT_CENSORED:
        rows_put[ROW_FLAG_BELOW](c.a[unsafe_offset=_A_FIRST], c.a[unsafe_offset=_A_FIRST + 1], total, dst, 0)
    else:
        rows_put[ROW_ENDS](c.a[unsafe_offset=_A_FIRST], c.a[unsafe_offset=_A_FIRST + 1], total, dst, 0)
        _ = check_rows(dst, shape)  # (SciPy's checks of the pairs)
    return c.fields.mint()


# ================================================================ the transformations


def _ends_of(c: _Call, law: Law, k: Int) -> List[Float64]:
    """The lower (k 0) or upper (1) ends of the given law's support, one a parameter."""
    var words = fn_lent[DType.uint64](c.a[unsafe_offset=0], law.words * law.count)
    var made = List[Float64](capacity=law.count)
    var at = (law.parts[0].corner_word() + k) * law.count
    for b in range(law.count):  # small-loop(the law's parameters)
        made.append(dv(words[at + b]))
    return made^


def _side(c: _Call, law: Law) raises -> Float64:
    """1 where the support is not negative, -1 where it is not positive; refused where it is neither."""
    var above = True
    var below = True
    if c.there(0):  # (counted on the device, by the run that read its structure)
        above = c.sides[0] == 0.0
        below = c.sides[1] == 0.0
    else:
        var low = _ends_of(c, law, 0)
        var high = _ends_of(c, law, 1)
        for b in range(law.count):  # small-loop(the law's parameters)
            above = above and not (low[b] < 0.0)
            below = below and not (high[b] > 0.0)
    if not above and not below:
        raise Error("NotImplementedError: Division by a random variable is only implemented when the support is either "
                    + "non-negative or non-positive.")
    return 1.0 if above else -1.0


def _log_text() -> String:
    """log's refusal, raised or waited for."""
    return "NotImplementedError: The logarithm of a random variable is only implemented when the support is non-negative."


def _transformed(mut c: _Call) raises -> Int:
    var law = c.lent()
    if law.discrete() or len(law.parts) > 1:
        raise Error(_CONTINUOUS_ONLY)
    var folds = 0
    for op in law.parts[0].ops:  # small-loop(the transformations)
        folds += 1 if op == DLO_ABS else 0
    var power = 0
    if c.op == LO_POWER:
        if not (c.number > 0.0 and c.number <= 1.0e9) or Float64(Int(c.number)) != c.number:
            raise Error("NotImplementedError: Raising a random variable to the power of an argument is only implemented when "
                        + "the argument is a positive integer.")
        power = Int(c.number)
    if (c.op == LO_ABS or (power > 0 and power % 2 == 0)) and folds >= DL_ABS_MAX:
        raise Error("ValueError: " + c.where + ": at most " + String(DL_ABS_MAX) + " absolute values, one within another")
    var shapes: List[List[Int]] = [law.shape.copy()]
    for k in range(_A_FIRST, _A_FIRST + 2):  # small-loop(the transformation's own parameters)
        if c.given(k):
            shapes.append(c.shape(k))
    var to = _joined(c.where, shapes^)
    var count = f5_count(to)
    if count == 0:
        raise Error("ValueError: " + c.where + ": the parameters hold no number")
    var made: Law
    if c.op == LO_TRUNCATE:
        var lb = c.input(_A_FIRST, to) if c.given(_A_FIRST) else c.run.constant(D64_NEG_INF, count)
        var ub = c.input(_A_FIRST + 1, to) if c.given(_A_FIRST + 1) else c.run.constant(D64_INF, count)
        made = truncated(c.run, law, to, lb, ub)
        _mark_far(c, made)
    elif c.op == LO_ORDER:
        var rank = c.input(_A_FIRST, to)
        var size = c.input(_A_FIRST + 1, to)
        made = ordered(c.run, law, to, rank, size)
    elif c.op == LO_ABS:
        made = mapped(c.run, law, DLO_ABS, 0.0)
    elif c.op == LO_EXP:
        made = mapped(c.run, law, DLO_EXP, 0.0)
    elif c.op == LO_LOG:
        if c.there(0):
            c.watch(law.row(law.parts[0].corner_word()), law.count, BREAKS_NEGATIVE, _log_text())
        else:
            var low = _ends_of(c, law, 0)
            for b in range(law.count):  # small-loop(the law's parameters)
                if low[b] < 0.0:
                    raise Error(_log_text())
        made = mapped(c.run, law, DLO_LOG, 0.0)
    elif c.op == LO_POWER:
        if power % 2 == 0:
            var folded = mapped(c.run, law, DLO_ABS, 0.0)
            made = mapped(c.run, folded, DLO_POWER, c.number)
        elif power == 1:
            made = law^
        else:
            made = mapped(c.run, law, DLO_POWER, c.number)
    elif c.op == LO_POWER_OF:
        var base = c.number
        if not (base > 0.0 and base < 1.7976931348623157e308) or base == 1.0:
            raise Error("NotImplementedError: Raising an argument to the power of a random variable is only implemented when "
                        + "the argument is a positive scalar other than 1.")
        # c^X is e^(X log c)
        var zero = c.run.constant(D64_ZERO, count)
        var rate = c.run.constant(dlog(dw(base)), count)
        var scaled = shifted(c.run, law, to, zero, rate, False)
        made = mapped(c.run, scaled, DLO_EXP, 0.0)
    elif c.op == LO_DIVIDE_INTO:
        var side = _side(c, law)
        var turned_law = mapped(c.run, law, DLO_RECIP, side)
        var zero = c.run.constant(D64_ZERO, count)
        var scale = c.input(_A_FIRST, to)
        made = shifted(c.run, turned_law, to, zero, scale, False)
    else:
        made = _moved(c, law, to, count)
    c.out_law(made)
    return c.finish()


def _moved(mut c: _Call, law: Law, to: List[Int], count: Int) raises -> Law:
    """X + a, X - a, a - X, a X, X / a and -X."""
    var loc = c.run.constant(D64_ZERO, count)
    var scale = c.run.constant(D64_ONE, count)
    var minus = c.run.constant(dw(-1.0), count)
    if c.op == LO_NEGATIVE:
        scale = minus
    else:
        var given = c.run.copy_of(c.input(_A_FIRST, to), count)
        if c.op == LO_SUBTRACT:
            c.run.cell(DLC_SIGNED, count, minus, given, 1)
        elif c.op == LO_DIVIDE:
            # 1 / a, by the cell of the transformation 1 / x (its row: the side of 0 a zero is taken on)
            var row = c.run.constant(D64_ONE, 4 * count)
            c.run.cell(DLC_FORTH + DLO_RECIP, count, c.run.plan(Spread(1, to.copy()), to), row, count, given)
        if c.op == LO_MULTIPLY or c.op == LO_DIVIDE:
            scale = given
        else:
            loc = given
            if c.op == LO_SUBTRACT_FROM:
                scale = minus
    return shifted(c.run, law, to, loc, scale, False)


def _mark_far(mut c: _Call, law: Law):
    """A truncation whose mass is about to leave the float64 range is one of logarithms, for the whole law: its masses are counted
    and its code is written by the run that makes them, wherever the law then lies (no value comes to the host for it)."""
    var row = law.row(law.parts[0].op_word(len(law.parts[0].ops) - 1))
    var zero = c.run.constant(D64_ZERO, 1)
    var found = c.run.hold(1)
    c.run.breaks(row + 7 * law.count, law.count, BREAKS_FAR, zero, found)
    # (the other code where 1/2 lies from 0 up to their number: where there is one)
    var half = c.run.constant(D64_HALF, law.count)
    var code = c.run.constant(dw(Float64(DLO_TRUNC_FAR)), law.count)
    c.run.cell(DLC_CHOOSE, law.count, half, code, 0, row, zero, found, 0)


def _run(op: Int, a: F5IntPtr, q: F5IntPtr, number: Float64, compute: NativeDescriptorCall) raises -> Int:
    var c = _Call(op, a, q, number, compute)
    if op <= LO_ILOGCCDF:
        return _elements(c)
    if op == LO_SAMPLE or op == LO_RVS:
        return _draws(c)
    if op >= LO_STATS and op <= LO_EXPECT:
        return _table_summary(c)
    if op <= LO_SUPPORT:
        return _summary(c)
    if op == LO_MIXTURE:
        return _mixture(c)
    if op == LO_HISTOGRAM:
        return _histogram(c)
    if op == LO_POINTS:
        return _points(c)
    if op >= LO_CENSORED and op <= LO_NUM_CENSORED:
        return _censored(c)
    if op <= LO_MAKE:
        return _constructor(c)
    return _transformed(c)


def law_op_known(op: Int) -> Bool:
    """An operation code of the table (once per call)."""
    return ((op >= LO_PDF and op <= LO_ILOGCCDF) or (op >= LO_MODE and op <= LO_NUM_CENSORED)
            or (op >= LO_TRUNCATE and op <= LO_POWER_OF))


def dist_law_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != LAW_FN_ADDRESSES or np != LAW_FN_INTS or nf != LAW_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.stats distribution objects entry: the request layout differs")
        if not law_op_known(operation):
            raise Error("RuntimeError: mojolearn.stats distribution objects entry: unknown operation " + String(operation))
        var a = F5IntPtr(unsafe_from_address=aa)
        if not a[unsafe_offset=_A_COMPUTE]:
            raise Error("RuntimeError: mojolearn.stats distribution objects entry: no compute entry on this column")
        var compute = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_COMPUTE])[unsafe_offset=0]
        F5IntPtr(unsafe_from_address=result)[] = _run(operation, a, F5IntPtr(unsafe_from_address=pp),
                                                      F5FloatPtr(unsafe_from_address=ff)[unsafe_offset=0], compute)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
