# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SENSITIVITY CALL ADMITS: the request (sensitivity/entry.mojo THE REQUEST) read and checked, and a problem as a value: the table of
sensitivity/words.mojo, made once from the caller's bounds, words of distributions and names of groups.

The problem's table is a few numbers a variable, which the host reads once a call: how many groups there are and which distributions
decide the shapes of the answers and the launches made. Every loop here is over a problem's variables. No state."""
from core.d64_words import D64, D64_NAN, dlog, dsub, dw
from core.device_lent import on_device_array
from core.fn_entry_kit import FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, field_text, fn_array, fn_lent, fn_numbers, fn_shape_text
from core.resample_index_map import RESAMPLE_KIND_BOOTSTRAP, resample_key
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.special_d64 import sd_ndtri
from sensitivity.words import (
    SD_KINDS, SD_LOGNORM, SD_LOGUNIF, SD_NORM, SD_TRIANG, SD_TRUNCNORM, SD_UNIF, SP_DIST, SP_GROUP, SP_WIDTH,
)
from std.math import isfinite

# ---- the request
comptime SA_X = 0
comptime SA_Y = 1
comptime SA_PROBLEM = 2
comptime SA_GRAD = 3
comptime SA_NAMES = 4
comptime SA_DISTS = 5
comptime SA_GROUPS = 6
comptime SQ_N = 40
comptime SQ_SEED = 41
comptime SQ_SEED_GIVEN = 42
comptime SQ_SECOND = 43
comptime SQ_SCRAMBLE = 44
comptime SQ_SKIP = 45
comptime SQ_LEVELS = 46
comptime SQ_OPTIMAL = 47
comptime SQ_LOCAL = 48
comptime SQ_RESAMPLES = 49
comptime SQ_KEEP = 50
comptime SQ_FUNC = 51
comptime SQ_GRADIENT = 52
comptime SQ_METHOD = 53
comptime SQ_VARS = 54
comptime SQ_THERE = 55
#: (the words of one method that others have no use for: morris' `scaled` stands where scramble does; hdmr's maxorder at the second order's
#: place, m at num_levels', K at num_resamples' and R at N's, 0 for None, and its lambdax where delta does)
comptime SQ_SCALED = 44
comptime SQ_NAMES = 56
comptime SQ_DISTS = 58
comptime SQ_GROUPS = 60
comptime SF_LEVEL = 0
comptime SF_DELTA = 1

#: the most numbers an array of a call holds
comptime SENS_MOST = 2147483647


def sens_refused(who: String, text: String) -> Error:
    return Error("ValueError: mojolearn.sensitivity." + who + ": " + text)


struct SensGiven(Movable):
    """An array of the request: float64 words."""
    var x: FnArray
    var there: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int) raises:
        var x = fn_array(a, q, k, 10 * k, 10 * k + 9)
        var there = on_device_array(x)
        self.x = x^
        self.there = there

    def count(self) -> Int:
        return self.x.count() if self.x.given() else 0


struct SensProblem(Movable):
    """A problem's table on the host: d variables, their groups counted."""
    var table: List[Float64]
    var d: Int
    var groups: Int

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, who: String) raises:
        var given = SensGiven(a, q, SA_PROBLEM)
        if given.x.rank() != 2 or given.x.dims[1] != SP_WIDTH or given.x.dims[0] < 1:
            raise sens_refused(who, "problem is what mojolearn.sensitivity.problem answers, a table of " + String(SP_WIDTH)
                + " numbers for each variable; got shape " + fn_shape_text(given.x.dims))
        self.d = given.x.dims[0]
        self.table = fn_numbers(given.x.address, given.count())
        self.groups = 0
        for j in range(self.d):  # admission: the variables
            var kind = self.table[SP_WIDTH * j + SP_DIST]
            var group = self.table[SP_WIDTH * j + SP_GROUP]
            if not (kind >= 0.0 and kind < Float64(SD_KINDS) and kind == Float64(Int(kind))
                    and group >= 0.0 and group <= Float64(self.groups) and group == Float64(Int(group))):
                raise sens_refused(who, "row " + String(j) + " of problem is none that mojolearn.sensitivity.problem answers")
            self.groups = max(self.groups, Int(group) + 1)

    def widened(mut self, count: Int):
        """Dummy variables on [0, 1] after the problem's own, until there are `count`, each a group of its own."""
        for _ in range(self.d, count):  # admission: the dummy variables of sample.ff, fewer than the problem's own
            var row: List[Float64] = [0.0, 1.0, 0.0, 0.0, Float64(SD_UNIF), Float64(self.groups)]
            self.table.extend(row^)
            self.d += 1
            self.groups += 1

    def words(self) -> List[UInt64]:
        """The table as the steps read it: float64 words, the last two of a variable whole numbers."""
        var made = List[UInt64](capacity=len(self.table))
        for k in range(len(self.table)):  # admission: the table
            made.append(UInt64(Int(self.table[k])) if k % SP_WIDTH >= SP_DIST else dw(self.table[k]))
        for j in range(self.d):  # admission: the variables (logunif: its two other words, sensitivity/words.mojo)
            if self.kind(j) == SD_LOGUNIF:
                var low = dlog(dw(self.table[SP_WIDTH * j]))
                made[SP_WIDTH * j + 2] = low
                made[SP_WIDTH * j + 3] = dsub(dlog(dw(self.table[SP_WIDTH * j + 1])), low)
        return made^

    def kind(self, j: Int) -> Int:
        return Int(self.table[SP_WIDTH * j + SP_DIST])

    def has(self, kind: Int) -> Bool:
        for j in range(self.d):  # admission: the variables
            if self.kind(j) == kind:
                return True
        return False

    def grouped(self) -> Bool:
        return self.groups < self.d

    def bounded(self, who: String, why: String) raises:
        """The refusal of a variable without ends."""
        if self.has(SD_NORM) or self.has(SD_LOGNORM):
            raise sens_refused(who, why + ", where a 'norm' or 'lognorm' variable is infinite; give 'truncnorm' or another distribution with ends")

    def ungrouped(self, who: String) raises:
        if self.grouped():
            raise sens_refused(who, "the variables of this problem are in groups, which this method does not have: sobol and morris do")


def sens_whole(q: FnIntPtr, slot: Int, least: Int, name: String, who: String) raises -> Int:
    """A whole number of the request, at least `least`."""
    var value = q[unsafe_offset=slot]
    if value < least:
        raise sens_refused(who, name + " must be at least " + String(least) + ", got " + String(value))
    return value


def sens_seed(q: FnIntPtr, who: String) raises -> UInt64:
    """The caller's seed, or this library's fixed one."""
    if q[unsafe_offset=SQ_SEED_GIVEN] == 0:
        return seed_of_none(SEED_NONE_SAMPLER, String("mojolearn.sensitivity.") + who)
    return UInt64(q[unsafe_offset=SQ_SEED])


def sens_key(seed: UInt64, use: Int) -> UInt64:
    """The key of one use of a call's seed: 0 a bootstrap's draws, the others the parts of a sample."""
    return resample_key(seed, RESAMPLE_KIND_BOOTSTRAP + UInt64(use) * UInt64(0x100000000))


struct SensDraws(ImplicitlyCopyable, Movable):
    """A bootstrap: how many replicates, their stream's key and the normal quantile of the intervals."""
    var count: Int
    var key: UInt64
    var quantile: D64

    def __init__(out self, q: FnIntPtr, f: FnF64Ptr, who: String) raises:
        self.count = sens_whole(q, SQ_RESAMPLES, 0, String("num_resamples"), who)
        var level = f[unsafe_offset=SF_LEVEL]
        if not (level > 0.0 and level < 1.0):
            raise sens_refused(who, "conf_level must be between 0 and 1, got " + String(level))
        self.key = sens_key(sens_seed(q, who), 0)
        self.quantile = sd_ndtri(dw(0.5 + level / 2.0))

    def __init__(out self, q: FnIntPtr, who: String) raises:
        """Of a gradient, which has no interval: the forward's replicates alone (a seed of None is the one fixed seed of both)."""
        self.count = sens_whole(q, SQ_RESAMPLES, 0, String("num_resamples"), who)
        self.key = sens_key(sens_seed(q, who), 0)
        self.quantile = D64_NAN


def sens_values(a: FnIntPtr, q: FnIntPtr, rows: Int, who: String) raises -> SensGiven:
    """Y, one number a row of the sample; `rows` 0: any count."""
    var y = SensGiven(a, q, SA_Y)
    var single = y.x.rank() == 1 or (y.x.rank() == 2 and y.x.dims[1] == 1)
    if not single or y.count() < 1:
        raise sens_refused(who, "Y holds one value of the model for each row of the sample, got shape " + fn_shape_text(y.x.dims)
            + ": analyze each output of a model by itself")
    if rows > 0 and y.count() != rows:
        raise sens_refused(who, "X has " + String(rows) + " rows and Y " + String(y.count()) + " values")
    return y^


def sens_design_width(d: Int) -> Int:
    """The columns of the two-level design of d variables, its dummy ones among them: the first power of 2 that is at least d."""
    var made = 1
    while made < d:  # small-loop(the bits of the count)
        made *= 2
    return made


def sens_points(a: FnIntPtr, q: FnIntPtr, slot: Int, d: Int, name: String, who: String) raises -> SensGiven:
    """An array of one row a point and one column a variable."""
    var x = SensGiven(a, q, slot)
    if x.x.rank() != 2 or x.x.dims[1] != d or x.x.dims[0] < 1:
        raise sens_refused(who, name + " has a row for each point and a column for each of the " + String(d) + " variables, got shape "
            + fn_shape_text(x.x.dims))
    return x^


# ---------------------------------------------------------------- the problem as a value


def _texts(address: Int, count: Int, bytes: Int) raises -> List[String]:
    """The `count` NUL-ended texts of an array the call lends."""
    var found = List[String](capacity=max(count, 0))
    var whole = fn_lent[DType.uint8](address, bytes)
    var one = List[UInt8]()
    for k in range(len(whole)):  # admission: a name or a word a variable
        if whole[k] != UInt8(0):
            one.append(whole[k])
        elif len(found) < count:
            found.append(String(from_utf8=Span(one)))
            one.clear()
    return found^


def _kind_of(word: String) -> Int:
    var known: List[String] = [
        String("unif"), String("logunif"), String("triang"), String("norm"), String("truncnorm"), String("lognorm")]
    for k in range(len(known)):  # small-loop(the distributions)
        if known[k] == word:
            return k
    return -1


def _checked(kind: Int, bounds: List[Float64], at: Int, width: Int, j: Int, name: String) raises:
    """The refusal of a variable whose numbers are none of its distribution's."""
    var who = String("problem")
    var own = String("variable ") + String(j) + " ('" + name + "'): "
    var wanted = 4 if kind == SD_TRUNCNORM else (3 if kind == SD_TRIANG else 2)
    if width < wanted:
        raise sens_refused(who, own + "its distribution takes " + String(wanted) + " numbers, and bounds has " + String(width) + " columns")
    for k in range(wanted):  # small-loop(a variable's numbers)
        if not isfinite(bounds[at + k]):
            raise sens_refused(who, own + "its bounds are not finite")
    var first = bounds[at]
    var second = bounds[at + 1]
    if kind == SD_NORM or kind == SD_LOGNORM:
        if not (second > 0.0):
            raise sens_refused(who, own + "its bounds are a mean and a standard deviation above 0, got " + String(second))
        return
    if not (first < second):
        raise sens_refused(who, own + "its lower bound " + String(first) + " is not below its upper bound " + String(second))
    if kind == SD_LOGUNIF and not (first > 0.0):
        raise sens_refused(who, own + "the bounds of 'logunif' are above 0")
    if kind == SD_TRIANG and not (bounds[at + 2] >= 0.0 and bounds[at + 2] <= 1.0):
        raise sens_refused(who, own + "the third number of 'triang' is where its peak stands, a share of the way from the lower bound to the "
            + "upper one, from 0 to 1")
    if kind == SD_TRUNCNORM and not (bounds[at + 3] > 0.0):
        raise sens_refused(who, own + "the fourth number of 'truncnorm' is a standard deviation above 0")


def sens_problem(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """problem(bounds, names, dists, groups, num_vars): the table, and the names as given or x1, x2, .."""
    var who = String("problem")
    var given = SensGiven(a, q, SA_X)
    if given.x.rank() != 2 or given.x.dims[0] < 1 or given.x.dims[1] < 2 or given.x.dims[1] > 4:
        raise sens_refused(who, "bounds has a row for each variable of its lower and upper bound, or of the two to four numbers of its "
            + "distribution; got shape " + fn_shape_text(given.x.dims))
    var d = given.x.dims[0]
    var width = given.x.dims[1]
    var asked = q[unsafe_offset=SQ_VARS]
    if asked != -1 and asked != d:
        raise sens_refused(who, "num_vars is " + String(asked) + " and bounds has " + String(d) + " rows")
    var bounds = fn_numbers(given.x.address, given.count())
    var names = _texts(a[unsafe_offset=SA_NAMES], q[unsafe_offset=SQ_NAMES], q[unsafe_offset=SQ_NAMES + 1])
    var dists = _texts(a[unsafe_offset=SA_DISTS], q[unsafe_offset=SQ_DISTS], q[unsafe_offset=SQ_DISTS + 1])
    var groups = _texts(a[unsafe_offset=SA_GROUPS], q[unsafe_offset=SQ_GROUPS], q[unsafe_offset=SQ_GROUPS + 1])
    if a[unsafe_offset=SA_NAMES] == 0:
        for j in range(d):  # admission: the variables
            names.append(String("x") + String(j + 1))
    if len(names) != d or (a[unsafe_offset=SA_DISTS] != 0 and len(dists) != d) or (a[unsafe_offset=SA_GROUPS] != 0 and len(groups) != d):
        raise sens_refused(who, "names, dists and groups hold one text for each of the " + String(d) + " variables")
    var fields = FnResult([String("problem")], [FN_F64])
    var dst = FnF64Ptr(unsafe_from_address=fields.alloc(0, [d, SP_WIDTH]))
    var seen = List[String]()
    for j in range(d):  # admission: the variables
        for k in range(j):  # admission: the names before
            if names[k] == names[j]:
                raise sens_refused(who, "two variables have the name '" + names[j] + "'")
        var kind = SD_UNIF
        if len(dists) > 0:
            kind = _kind_of(dists[j])
            if kind < 0:
                raise sens_refused(who, "dists holds '" + dists[j] + "'; the distributions are 'unif', 'logunif', 'triang', 'norm', "
                    + "'truncnorm' and 'lognorm'")
        _checked(kind, bounds, j * width, width, j, names[j])
        for k in range(SP_DIST):  # small-loop(a variable's numbers)
            dst[unsafe_offset=SP_WIDTH * j + k] = bounds[j * width + k] if k < width else 0.0
        var group = j
        if len(groups) > 0:
            group = 0
            while group < len(seen) and seen[group] != groups[j]:  # admission: the groups so far
                group += 1
            if group == len(seen):
                seen.append(groups[j].copy())
        dst[unsafe_offset=SP_WIDTH * j + SP_DIST] = Float64(kind)
        dst[unsafe_offset=SP_WIDTH * j + SP_GROUP] = Float64(group)
    fields.fields.append(field_text(String("names"), names))
    return fields^
