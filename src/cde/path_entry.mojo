# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The control paths and the log-signatures behind the C interface (cde/request.mojo has the request): the coefficients of a series, their
transpose, a path held and evaluated, log-signatures over windows and theirs. The arithmetic is cde/path_cells.mojo's and
cde/logsig_cells.mojo's. The knots and the times are numbers of the call, read on the host: they decide which piece a time lies in.
Each is float32, or with dtype='float64' of binary64 (cde/request.mojo THE WORD W).

Once a call each; no state."""
from std.math import ceil
from cde.column import CdeArgs, CdeColumn, WordCell, Words, word_singles
from cde.logsig_cells import (
    PS_C, PS_DEPTH, PS_L, PS_LEN, PS_LONGEST, PS_SEGMENTS, PS_TENSOR, PS_WINDOWS, PS_WORDS, PointsBack, WindowLogs, WindowLogsBack, WindowSums,
    WindowSumsBack, logsig_scratch, logsig_tensor, logsig_words,
)
from cde.path_cells import (
    FIT_HERMITE, FIT_LINEAR, FIT_NATURAL, FIT_RECTILINEAR, PATH_SCRATCH, PP_ASKED, PP_C, PP_L, PP_LEN, PP_LINEAR, PP_NU, PP_TIME, PathBegins,
    PathFit, PathFitBack, PathValue, PathValueBack,
)
from cde.request import (
    A_GIVEN, A_GRID, A_TIMES, A_X, Answers, F_WINDOW, Given, I_DEPTH, I_KIND, I_LINEAR, I_NU, I_RECT, I_RECT_GIVEN, KnotGrid, PathShape,
    asks_wide, given_there, joined, lead_of, same_shape,
)
from cde.run import copy_words
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_shape_text, f5_words32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from optimize.fn_shared import opt_shape
from optimize.words import opt_range
from pkpd.width_steps import oword

#: the most numbers of a truncated tensor: one window's scratch is a few of them
comptime _MOST_TENSOR = 1 << 20
#: a time this part of the series' length from a knot is on it, in float32 (`_nearness`)
comptime _NEAR = 1e-7
comptime _MOST_WINDOWS = 1 << 20  # (a window is then longer than that nearness)


struct _Series(Copyable, Movable):
    """A series as an array: (..., knots, channels)."""

    var lead: List[Int]
    var count: Int
    var knots: Int
    var channels: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        self.lead = List[Int]()
        self.count = 0
        self.knots = 0
        self.channels = 0
        if a[unsafe_offset=A_X] == 0:
            raise Error("TypeError: " + where + ": x is required")
        var shape = opt_shape(q, A_X)
        if len(shape) < 2 or shape[len(shape) - 2] < 2 or f5_count(shape) < 1:
            raise Error("ValueError: " + where + ": x must be a series of two rows or more, (..., length, channels), got shape " + f5_shape_text(shape))
        self.lead = lead_of(shape, 2)
        self.count = f5_count(self.lead)
        self.knots = shape[len(shape) - 2]
        self.channels = shape[len(shape) - 1]


def _in_ranges[E: CdeColumn, F: WordCell](mut col: E, args: CdeArgs, items: Int, scratch: Int, work: Int) raises:
    """`items` items, `scratch` 32-bit words each of their own (args.g), as many a launch as fit."""
    var most = opt_range(scratch, items) if scratch > 0 else items
    var given = args
    if scratch > 0:
        given.g = col.rent(most * scratch)
    var first = 0
    while first < items:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, items - first)
        col.word_cells[F](count, first, 0, given, count * work)
        first += count


def _fit_kind(q: F5IntPtr, kind: Int, channels: Int, timed: Bool, where: String) raises -> Int:
    """FIT_RECTILINEAR where a channel of times is named, else `kind`."""
    if q[unsafe_offset=I_RECT_GIVEN] == 0:
        return kind
    if kind != FIT_LINEAR:
        raise Error("ValueError: " + where + ": rectilinear belongs to the linear interpolation")
    if timed:
        raise Error("ValueError: " + where + ": a rectilinear path has its times in the channel rectilinear names and its own knots at 0, 1, 2, ..: "
                    + "t is not taken with it")
    if q[unsafe_offset=I_RECT] < -channels or q[unsafe_offset=I_RECT] >= channels:
        raise Error("ValueError: " + where + ": rectilinear must name one of the " + String(channels) + " channels of x, got " + String(q[unsafe_offset=I_RECT]))
    return FIT_RECTILINEAR


def _coefficient_shape(series: _Series, kind: Int) -> List[Int]:
    var rows = series.knots
    var wide = series.channels
    if kind == FIT_RECTILINEAR:
        rows = 2 * rows - 1
    elif kind != FIT_LINEAR:
        rows -= 1
        wide *= 4
    return joined(series.lead, [rows, wide])


def path_fit[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, fit: Int, where: String, result: Int) raises:
    """A series' coefficients (FIT_*)."""
    if asks_wide(q):
        _fit[E, DType.uint64](col, a, q, fit, where, result)
    else:
        _fit[E, DType.float32](col, a, q, fit, where, result)


def _fit[E: CdeColumn, W: DType](mut col: E, a: F5IntPtr, q: F5IntPtr, fit: Int, where: String, result: Int) raises:
    var series = _Series(a, q, where)
    var kind = _fit_kind(q, fit, series.channels, a[unsafe_offset=A_GRID] != 0, where)
    var grid = KnotGrid[W](a, q, series.knots, where)
    var shape = _coefficient_shape(series, kind)
    var there = given_there(a, q, A_X)
    var answers = Answers(there)
    var at = answers.place[W]("coeffs", shape)
    var args = CdeArgs()
    var given = Given[W](a, q, A_X)
    args.a = given.lent(col)
    args.b = col.put_words(grid.since)
    args.h = col.answer(at, f5_count(shape) * word_singles[W](), there)
    args.h.wide = W == DType.uint64
    args.p = col.put_ints(_path_ints(q, series.knots, series.channels, False, 0, 0))
    var items = series.count * series.channels
    var scratch = PATH_SCRATCH * series.knots * word_singles[W]()
    var work = 40 * series.knots
    var begins = False
    if kind == FIT_LINEAR:
        _in_ranges[E, PathFit[FIT_LINEAR, W]](col, args, items, 0, work)
    elif kind == FIT_RECTILINEAR:
        _in_ranges[E, PathFit[FIT_RECTILINEAR, W]](col, args, items, 0, work)
        # torchcde's warning (lane w1343): of this path alone, which is made to be causal; one whole number read on a GPU
        args.q = col.put_ints([0])
        col.word_cells[PathBegins[W]](items, 0, 0, args, items)
        begins = f5_words32(col.home_ints(args.q))[unsafe_offset=0] != 0
    elif kind == FIT_HERMITE:
        _in_ranges[E, PathFit[FIT_HERMITE, W]](col, args, items, scratch, work)
    else:
        _in_ranges[E, PathFit[FIT_NATURAL, W]](col, args, items, scratch, 2 * work)
    col.land(args.h, at, there)
    col.finish()
    _ = given^  # (what the launches read)
    if begins:
        var texts: List[String] = [where + ": x begins with a missing value in some channel, which has the first value observed after it: before that "
                                   + "observation the rectilinear path is not causal"]
        result_notices_append(answers.fields, texts, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))
    answers.mint(result)


def path_fit_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, where: String, result: Int) raises:
    """The gradient in a series from that in its coefficients."""
    if asks_wide(q):
        _fit_back[E, DType.uint64](col, a, q, where, result)
    else:
        _fit_back[E, DType.float32](col, a, q, where, result)


def _fit_back[E: CdeColumn, W: DType](mut col: E, a: F5IntPtr, q: F5IntPtr, where: String, result: Int) raises:
    var series = _Series(a, q, where)
    var kind = _fit_kind(q, q[unsafe_offset=I_KIND], series.channels, a[unsafe_offset=A_GRID] != 0, where)
    var grid = KnotGrid[W](a, q, series.knots, where)
    var shape = _coefficient_shape(series, kind)
    var given = opt_shape(q, A_GIVEN)
    if a[unsafe_offset=A_GIVEN] == 0 or not same_shape(given, shape):
        raise Error("ValueError: " + where + ": grad_coeffs has the shape of the coefficients, " + f5_shape_text(shape) + ", got " + f5_shape_text(given))
    var there = given_there(a, q, A_X) or given_there(a, q, A_GIVEN)
    var words = series.count * series.knots * series.channels * word_singles[W]()
    var answers = Answers(there)
    var at = answers.place[W]("grad_x", opt_shape(q, A_X))
    var args = CdeArgs()
    var in_x = Given[W](a, q, A_X)
    var in_bars = Given[W](a, q, A_GIVEN)
    args.a = in_x.lent(col)
    args.b = col.put_words(grid.since)
    args.c = in_bars.lent(col)
    args.h = col.answer(at, words, there)
    args.h.wide = W == DType.uint64
    args.p = col.put_ints(_path_ints(q, series.knots, series.channels, False, 0, 0))
    var items = series.count * series.channels
    var scratch = PATH_SCRATCH * series.knots * word_singles[W]()
    var work = 60 * series.knots
    if kind == FIT_LINEAR:
        _in_ranges[E, PathFitBack[FIT_LINEAR, W]](col, args, items, 0, work)
    elif kind == FIT_RECTILINEAR:
        _in_ranges[E, PathFitBack[FIT_RECTILINEAR, W]](col, args, items, 0, work)
    elif kind == FIT_HERMITE:
        _in_ranges[E, PathFitBack[FIT_HERMITE, W]](col, args, items, scratch, work)
    else:
        _in_ranges[E, PathFitBack[FIT_NATURAL, W]](col, args, items, scratch, 2 * work)
    col.land(args.h, at, there)
    col.finish()
    _ = in_x^  # (what the launches read)
    _ = in_bars^
    answers.mint(result)


def _path_ints(q: F5IntPtr, knots: Int, channels: Int, linear: Bool, asked: Int, nu: Int) -> List[Int]:
    var p = List[Int](length=PP_LEN, fill=0)
    p[PP_L] = knots
    p[PP_C] = channels
    p[PP_LINEAR] = 1 if linear else 0
    p[PP_TIME] = q[unsafe_offset=I_RECT]
    if p[PP_TIME] < 0:
        p[PP_TIME] += channels
    p[PP_ASKED] = asked
    p[PP_NU] = nu
    return p^


def _path(a: F5IntPtr, q: F5IntPtr, linear: Bool, name: String, where: String) raises -> PathShape:
    if a[unsafe_offset=A_X] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")
    return PathShape(opt_shape(q, A_X), linear, name, where)


def path_held[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, linear: Bool, result: Int) raises:
    """A path's coefficients and knots, checked: what a path object holds."""
    if asks_wide(q):
        _held[E, DType.uint64](col, a, q, linear, result)
    else:
        _held[E, DType.float32](col, a, q, linear, result)


def _held[E: CdeColumn, W: DType](mut col: E, a: F5IntPtr, q: F5IntPtr, linear: Bool, result: Int) raises:
    var where = String("mojolearn.cde.linear_path") if linear else String("mojolearn.cde.cubic_path")
    var path = _path(a, q, linear, "coeffs", where)
    var grid = KnotGrid[W](a, q, path.knots, where)
    var there = given_there(a, q, A_X)
    var count = f5_count(path.lead) * path.words * word_singles[W]()
    var answers = Answers(there)
    var at = answers.place[W]("X", opt_shape(q, A_X))
    answers.times("grid_points", grid.times)
    var given = Given[W](a, q, A_X)
    var held = col.answer(at, count, there)
    held.wide = W == DType.uint64
    var words = given.lent(col)
    copy_words[E, W](col, words, held)
    col.land(held, at, there)
    col.finish()
    _ = given^  # (what the launch reads)
    answers.mint(result)


struct _Asked[W: DType](Movable):
    """The times asked of a path: each one's piece behind the ints PP_*, and how far into it."""

    var p: List[Int]
    var since: List[Scalar[Self.W]]
    var shape: List[Int]  # () or (times,)

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, path: PathShape, grid: KnotGrid[Self.W], where: String) raises:
        if a[unsafe_offset=A_TIMES] == 0:
            raise Error("TypeError: " + where + ": times is required")
        self.shape = opt_shape(q, A_TIMES)
        if len(self.shape) > 1:
            raise Error("ValueError: " + where + ": times must be a number or one-dimensional, got shape " + f5_shape_text(self.shape))
        var nu = q[unsafe_offset=I_NU]
        if nu != 0 and nu != 1:
            raise Error("ValueError: " + where + ": nu must be 0, the path's value, or 1, its derivative, got " + String(nu))
        var count = f5_count(self.shape)
        self.p = _path_ints(q, path.knots, path.channels, path.linear, count, nu)
        self.since = List[Scalar[Self.W]](capacity=count)
        var src = f5_floats(a[unsafe_offset=A_TIMES])
        for k in range(count):  # admission: the times
            var t = src[unsafe_offset=k]
            if not (abs(t) < (1.7e308 if Self.W == DType.uint64 else 3.4e38)):
                raise Error("ValueError: " + where + ": the times must be finite")
            var piece = grid.piece(t)
            self.p.append(piece)
            self.since.append(oword[Self.W](t - grid.times[piece]))


def path_evaluate[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, back: Bool, result: Int) raises:
    """A path, or its derivative, at the times asked for; `back`: the gradient in its coefficients from that in those values."""
    if asks_wide(q):
        _evaluate[E, DType.uint64](col, a, q, back, result)
    else:
        _evaluate[E, DType.float32](col, a, q, back, result)


def _evaluate[E: CdeColumn, W: DType](mut col: E, a: F5IntPtr, q: F5IntPtr, back: Bool, result: Int) raises:
    var where = String("mojolearn.cde.path_evaluate_vjp") if back else String("mojolearn.cde.path_evaluate")
    var path = _path(a, q, q[unsafe_offset=I_LINEAR] != 0, "X", where)
    var grid = KnotGrid[W](a, q, path.knots, where)
    var asked = _Asked[W](a, q, path, grid, where)
    var shape = joined(joined(path.lead, asked.shape), [path.channels])
    var series = f5_count(path.lead)
    var there = given_there(a, q, A_X)
    var args = CdeArgs()
    args.b = col.put_words(grid.widths)
    args.d = col.put_words(asked.since)
    args.p = col.put_ints(asked.p)
    if not back:
        var answers = Answers(there)
        var at = answers.place[W]("values", shape)
        var path_words = Given[W](a, q, A_X)
        args.a = path_words.lent(col)
        args.h = col.answer(at, f5_count(shape) * word_singles[W](), there)
        args.h.wide = W == DType.uint64
        col.word_cells[PathValue[W]](f5_count(shape), 0, 0, args, 20 * f5_count(shape))
        col.land(args.h, at, there)
        col.finish()
        _ = path_words^  # (what the launch reads)
        answers.mint(result)
        return
    var given = opt_shape(q, A_GIVEN)
    if a[unsafe_offset=A_GIVEN] == 0 or not same_shape(given, shape):
        raise Error("ValueError: " + where + ": grad_values has the shape of path_evaluate's answer, " + f5_shape_text(shape) + ", got "
                    + f5_shape_text(given))
    there = there or given_there(a, q, A_GIVEN)
    var answers = Answers(there)
    var at = answers.place[W]("grad_X", opt_shape(q, A_X))
    var in_bars = Given[W](a, q, A_GIVEN)
    args.c = in_bars.lent(col)
    args.h = col.answer(at, series * path.words * word_singles[W](), there)
    args.h.wide = W == DType.uint64
    col.word_cells[PathValueBack[W]](series * path.channels, 0, 0, args, 20 * f5_count(shape) + series * path.words)
    col.land(args.h, at, there)
    col.finish()
    _ = in_bars^  # (what the launch reads)
    answers.mint(result)


# ---------------------------------------------------------------- log-signatures
def _nearness[W: DType](times: List[Float64]) -> Float64:
    """Which part of the series' length a time may be from a knot and be on it: what the times themselves are known to, eight spacings of the
    larger end, and in float32 `_NEAR` at least."""
    var first = times[0]
    var last = times[len(times) - 1]
    var known = 1.7763568394002505e-15 * max(max(abs(first), abs(last)) / (last - first), Float64(1.0))
    return known if W == DType.uint64 else max(known, Float64(_NEAR))


struct _Windows[W: DType](Movable):
    """The windows of a series laid out (cde/logsig_cells.mojo THE INTS)."""

    var p: List[Int]
    var parts: List[Scalar[Self.W]]
    var windows: Int
    var segments: Int
    var words: Int
    var tensor: Int
    var longest: Int

    def __init__(out self, series: _Series, grid: KnotGrid[Self.W], depth: Int, length: Float64, where: String) raises:
        if depth < 1:
            raise Error("ValueError: " + where + ": depth must be at least 1, got " + String(depth))
        self.tensor = logsig_tensor(series.channels, depth, _MOST_TENSOR)
        if self.tensor > _MOST_TENSOR:
            raise Error("ValueError: " + where + ": the words of at most " + String(depth) + " letters out of " + String(series.channels)
                        + " channels are more than 1048576: a smaller depth, or fewer channels")
        if not (length > 0.0) or not (length < (1.7e308 if Self.W == DType.uint64 else 3.4e38)):
            raise Error("ValueError: " + where + ": window_length must be a positive finite number, got " + String(length))
        var last = len(grid.times) - 1
        var span = grid.times[last] - grid.times[0]
        var near = _nearness[Self.W](grid.times)
        # (a last window that would be shorter than two points' nearness is none: a decimal's rounding adds no window, and no
        # window begins on the last knot)
        var fits = span / length
        if not (fits <= Float64(_MOST_WINDOWS)):
            raise Error("ValueError: " + where + ": window_length makes more than 1048576 windows")
        if fits * near > 0.25:  # (of float32 with times near 0 never: 2^20 windows of `_NEAR`. A window would begin on the last knot, and read past it)
            raise Error("ValueError: " + where + ": window_length " + String(length) + " is shorter than the times of t resolve, which begin at "
                        + String(grid.times[0]) + ": give t from a start nearer 0")
        self.windows = max(Int(ceil(fits * (1.0 - 2.0 * near))), 1)
        self.parts = List[Scalar[Self.W]]()
        var points = List[Int]()
        var firsts: List[Int] = [0]
        self.longest = 0
        var knot = 0       # the last point: this knot, or `off` of the way to the next
        var off = 0.0
        for w in range(self.windows):  # admission: the windows
            var end = grid.times[last] if w == self.windows - 1 else min(grid.times[0] + Float64(w + 1) * length, grid.times[last])
            var made = 0
            while True:  # admission: the knots inside a window
                var next = knot + 1
                # (the last window ends on the last knot, however near the one before it is)
                var ends = next == last if w == self.windows - 1 else grid.times[next] >= end - near * span
                points.append(knot)
                self.parts.append(oword[Self.W](off))
                if ends and grid.times[next] > end + near * span:
                    off = (end - grid.times[knot]) / (grid.times[next] - grid.times[knot])
                    points.append(knot)
                    self.parts.append(oword[Self.W](off))
                else:
                    knot = next
                    off = 0.0
                    points.append(knot)
                    self.parts.append(Scalar[Self.W](0))
                made += 1
                if ends:
                    break
            self.longest = max(self.longest, made)
            firsts.append(firsts[w] + made)
        self.segments = firsts[self.windows]
        var places = logsig_words(series.channels, depth)
        self.words = len(places)
        self.p = List[Int](length=PS_LEN, fill=0)
        self.p[PS_L] = series.knots
        self.p[PS_C] = series.channels
        self.p[PS_DEPTH] = depth
        self.p[PS_WINDOWS] = self.windows
        self.p[PS_SEGMENTS] = self.segments
        self.p[PS_WORDS] = self.words
        self.p[PS_TENSOR] = self.tensor
        self.p[PS_LONGEST] = self.longest
        self.p.extend(points^)
        self.p.extend(firsts^)
        self.p.extend(places^)


def logsig_windows[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, back: Bool, result: Int) raises:
    """The log-signatures of a series over windows; `back`: the gradient in the series from that in them."""
    if asks_wide(q):
        _logsig[E, DType.uint64](col, a, q, f, back, result)
    else:
        _logsig[E, DType.float32](col, a, q, f, back, result)


def _logsig[E: CdeColumn, W: DType](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, back: Bool, result: Int) raises:
    comptime SINGLES = word_singles[W]()  # (a column counts 32-bit words)
    var where = String("mojolearn.cde.logsig_windows_vjp") if back else String("mojolearn.cde.logsig_windows")
    var series = _Series(a, q, where)
    var grid = KnotGrid[W](a, q, series.knots, where)
    var laid = _Windows[W](series, grid, q[unsafe_offset=I_DEPTH], f[unsafe_offset=F_WINDOW], where)
    var shape = joined(series.lead, [laid.windows + 1, laid.words])
    var x_words = series.count * series.knots * series.channels
    var there = given_there(a, q, A_X)
    var fill = CdeArgs()
    var in_x = Given[W](a, q, A_X)
    fill.a = in_x.lent(col)
    fill.b = col.put_words(grid.since)
    fill.h = col.rent(SINGLES * x_words)
    fill.p = col.put_ints(_path_ints(q, series.knots, series.channels, False, 0, 0))
    var channels = series.count * series.channels
    col.word_cells[PathFit[FIT_LINEAR, W]](channels, 0, 0, fill, 40 * x_words)
    var args = CdeArgs()
    args.a = fill.h
    args.b = col.put_words(laid.parts)
    args.p = col.put_ints(laid.p)
    var rows = series.count * laid.windows
    var depth = laid.p[PS_DEPTH]
    var work = 2 * (laid.longest + depth) * (depth + 1) * laid.tensor
    if not back:
        var answers = Answers(there)
        var at = answers.place[W]("logsignatures", shape)
        args.h = col.rent(SINGLES * rows * laid.words)
        _in_ranges[E, WindowLogs[W]](col, args, rows, SINGLES * logsig_scratch(laid.tensor, depth, 0, False), work)
        args.c = args.h
        args.h = col.answer(at, SINGLES * f5_count(shape), there)
        args.h.wide = W == DType.uint64
        col.word_cells[WindowSums[W]](series.count * laid.words, 0, 0, args, 2 * f5_count(shape))
        col.land(args.h, at, there)
        col.finish()
        _ = in_x^  # (what the launches read)
        answers.mint(result)
        return
    var given = opt_shape(q, A_GIVEN)
    if a[unsafe_offset=A_GIVEN] == 0 or not same_shape(given, shape):
        raise Error("ValueError: " + where + ": grad_logsignatures has the shape of logsig_windows' answer, " + f5_shape_text(shape) + ", got "
                    + f5_shape_text(given))
    there = there or given_there(a, q, A_GIVEN)
    var answers = Answers(there)
    var at = answers.place[W]("grad_x", opt_shape(q, A_X))
    var in_bars = Given[W](a, q, A_GIVEN)
    args.c = in_bars.lent(col)
    args.f = col.rent(SINGLES * series.count * laid.words)
    args.h = col.rent(SINGLES * rows * laid.words)
    col.word_cells[WindowSumsBack[W]](series.count * laid.words, 0, 0, args, 2 * f5_count(shape))
    var ends = args.f
    args.f = Words()
    args.c = args.h
    args.h = col.rent(SINGLES * series.count * laid.segments * series.channels)
    _in_ranges[E, WindowLogsBack[W]](col, args, rows, SINGLES * logsig_scratch(laid.tensor, depth, laid.longest, True), 3 * work)
    args.c = args.h
    args.f = ends
    args.h = col.rent(SINGLES * x_words)
    col.word_cells[PointsBack[W]](channels, 0, 0, args, 4 * channels * laid.segments)
    fill.c = args.h
    fill.h = col.answer(at, SINGLES * x_words, there)
    fill.h.wide = W == DType.uint64
    col.word_cells[PathFitBack[FIT_LINEAR, W]](channels, 0, 0, fill, 60 * x_words)
    col.land(fill.h, at, there)
    col.finish()
    _ = in_x^  # (what the launches read)
    _ = in_bars^
    answers.mint(result)
