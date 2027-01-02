# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A STOCHASTIC OR A DELAY EQUATION CUT INTO SEGMENTS, for a fit that an optimizer makes (sindy/universal.mojo; E. M. Turan and J. Jaeschke, Multiple
shooting for training neural differential equations on time series, 2021). integrate.multiple_shooting's least squares takes ordinary equations;
here the same idea is a loss: every segment starts from states of its own, which are trained with the numbers, and the end of each is held to
the start of the next by continuity_weight times the squared gap. All segments are ONE call of ONE solver, and its adjoint is the gradient.

A STOCHASTIC EQUATION. What joins two segments is a PATH, not a mean: each of the n_paths paths has a start of its own in every segment, and its
gap is its own. The segments' rows draw from the one seed, a stream each, the same at every step of the fit; increments over stretches that do
not overlap are independent, so a path put together of its segments is a path of the equation. Every row's time begins at 0; where a program
reads the time, the segment's start goes along as one more state, whose drift and noise are 0 (`shifted_record`).

A DELAY EQUATION. The state at a boundary is a function, the solution over the longest delay before it, and no finite vector. It need not be
one (R. Bellman, 1961): cut at multiples of the delays' common measure D, the delayed state of segment k at u since its start is the state of
segment k - r at the same u, r = delay / D, and before the first time it is the history. So the segments side by side,
      dy_k/du = f(b_k + u, y_k, y_(k - r_1), .., p),   0 <= u <= D,
are ONE ordinary equation of K n states (`delay_record`), exact, and the history is carried across every boundary by the neighbour that is
integrated beside it. The solution's kinks lie on the boundaries. integrate.solve_ivp solves it. What it asks: delays that are whole
multiples of a common measure, no more than _MOST_PARTS parts of the smallest.

Host, once a fit, over a program's nodes, the segments and the times; the observations are read for the first guess of the starts alone
(optimize/shooting_cells.mojo `shoot_guess`, the one body). No state. Unsafe memory operations: the addresses of four lists that cell reads,
each named again after the last read."""
from optimize.lsq_cells import lsq_at, lsq_ints_at
from optimize.record_slopes import ProgramRecord
from optimize.shooting_cells import SH_M, SH_N, SH_Q, SH_S, SH_SEEN, SH_WORDS, shoot_guess
from sindy.equation import Equation, KIND_DDE, PART_ALL, PART_DIFFUSION, _inlined, part_record, record_answers, record_inputs
from sindy.program import _ADD, _MATMUL, _RESHAPE, _RESHAPE_N
from usermodel.lower import UmRecord
from usermodel.record_writer import RecordWriter as _Record
#: the parts of the smallest delay that are tried for the delays' common measure
comptime _MOST_PARTS = 64
#: the states of a delay equation's segments together: a program of them holds K matrices of (K n) n numbers
comptime _MOST_STATES = 1024
#: the segments of a stochastic equation where the call names none (integrate.multiple_shooting's)
comptime _SEGMENTS = 8


struct Segments(Movable):
    """Where a trajectory is cut, the times its segments are asked at, all at the same times since their own starts, and the programs."""

    var count: Int
    var bounds: List[Float64]   # each segment's start
    var grid: List[Float64]     # the times since a start, rising, 0 the first
    var of_time: List[Int]      # the segment of each time of the data, and its place in the grid
    var place: List[Int]
    var ends: List[Int]         # the place of each segment's end
    var clocked: Bool           # the segment's start is one more state
    var right: List[UmRecord]   # one
    var noise: List[UmRecord]   # one, of a stochastic equation

    def __init__(out self):
        self.count = 0
        self.bounds = List[Float64]()
        self.grid = List[Float64]()
        self.of_time = List[Int]()
        self.place = List[Int]()
        self.ends = List[Int]()
        self.clocked = False
        self.right = List[UmRecord]()
        self.noise = List[UmRecord]()

    def places(self) -> List[Int]:
        """The data's times among the segments' rows one behind another."""
        var made = List[Int](capacity=len(self.place))
        for j in range(len(self.place)):  # admission: the times
            made.append(self.of_time[j] * len(self.grid) + self.place[j])
        return made^

    def joints(self) -> List[Int]:
        """The ends that another segment follows, likewise."""
        var made = List[Int]()
        for k in range(self.count - 1):  # small-loop(the segments)
            made.append(k * len(self.grid) + self.ends[k])
        return made^


def _wrong(where: String, words: String) -> Error:
    return Error("ValueError: " + where + ": " + words)


def _near(grid: List[Float64], value: Float64, near: Float64) -> Int:
    """The place of `value` in the rising `grid`; -1 - the place it would take where none is as near as `near`."""
    var low = 0
    var high = len(grid)
    while low < high:  # the halves of the grid
        var middle = (low + high) // 2
        if grid[middle] < value - near:
            low = middle + 1
        else:
            high = middle
    return low if low < len(grid) and grid[low] <= value + near else -1 - low


def _laid(mut made: Segments, times: List[Float64], lengths: List[Float64]):
    """The grid that holds every segment's times and its end, and the places of them. Two times nearer than 1e-7 of the longest segment, one
    float32 number, are one."""
    var longest = 0.0
    for k in range(made.count):  # small-loop(the segments)
        longest = max(longest, lengths[k])
    var near = 1.0e-7 * longest
    made.grid.append(0.0)
    var since = List[Float64](capacity=len(times))
    var k = 0
    for j in range(len(times)):  # admission: the times
        while k + 1 < made.count and times[j] >= made.bounds[k + 1] - near:
            k += 1
        made.of_time.append(k)
        since.append(max(times[j] - made.bounds[k], 0.0))
        var at = _near(made.grid, since[j], near)
        if at < 0:
            made.grid.insert(-1 - at, since[j])
    for s in range(made.count):  # small-loop(the segments)
        var at = _near(made.grid, lengths[s], near)
        if at < 0:
            made.grid.insert(-1 - at, lengths[s])
    for j in range(len(times)):  # admission: the times
        made.place.append(_near(made.grid, since[j], near))
    for s in range(made.count):  # small-loop(the segments)
        made.ends.append(_near(made.grid, lengths[s], near))


def _reads_time(record: UmRecord) raises -> Bool:
    """Whether a node of the program reads its first input."""
    var p = ProgramRecord(record.ints)
    for k in range(len(p.nodes)):  # driver-loop: over a program's nodes
        for j in range(len(p.nodes[k].refs)):  # small-loop(a node's operands)
            if p.nodes[k].refs[j] == 0:
                return True
    return False


def _cut(rows: Int, cols: Int, first: Int) -> List[Float32]:
    """(rows, cols) of 0 with the identity from row `first` on."""
    var made = List[Float32](length=rows * cols, fill=Float32(0))
    for i in range(cols):  # small-loop(the states)
        made[(first + i) * cols + i] = Float32(1)
    return made^


def _spread(rows: Int, cols: Int, first: Int) -> List[Float32]:
    """(rows, cols) of 0 with the identity from column `first` on."""
    var made = List[Float32](length=rows * cols, fill=Float32(0))
    for i in range(rows):  # small-loop(the states)
        made[i * cols + first + i] = Float32(1)
    return made^


def shifted_record(record: UmRecord, n: Int) raises -> UmRecord:
    """A program of (t, y, numbers) as one of (u, [y | c], numbers) at the time c + u; behind what it answers, a row a state, a row of 0 for c."""
    var counts = record_inputs(record)
    var answers = record_answers(record)
    var none = List[Int]()
    var w = _Record()
    w.inputs.append(1)
    w.inputs.append(n + 1)
    for k in range(2, len(counts)):  # small-loop(its numbers' inputs)
        w.inputs.append(counts[k])
    var cut = w.constant(n + 1, n, _cut(n + 1, n, 0))
    var last = w.constant(n + 1, 1, _cut(n + 1, 1, n))
    var line = w.node(_RESHAPE, [1], [1, n + 1])
    var state = w.node(_MATMUL, [line, cut], none)
    var start = w.node(_MATMUL, [line, last], none)
    var clock = w.node(_RESHAPE, [0], [1, 1])
    var time = w.node(_ADD, [clock, start], none)
    var sources: List[Int] = [w.node(_RESHAPE_N, [time], [0, 1]), w.node(_RESHAPE_N, [state], [0, n])]
    for k in range(2, len(counts)):  # small-loop(as above)
        sources.append(k)
    var own = _inlined(w, record, sources)
    var table = w.node(_RESHAPE, [own], [n, answers // n])
    var lay = w.constant(n + 1, n, _cut(n + 1, n, 0))
    var wider = w.node(_MATMUL, [lay, table], none)
    var many = (n + 1) * (answers // n)
    var answer = w.node(_RESHAPE_N, [wider], [0, many])
    return w.finished(answer, many, record.what.copy())


def noise_cut(eq: Equation, times: List[Float64], asked: Int, where: String) raises -> Segments:
    """A stochastic equation's segments, `asked` of them (-1: _SEGMENTS, or one an interval where there are fewer), each beginning at a time of
    the data, as integrate.multiple_shooting cuts them."""
    var m = len(times)
    if asked == 0 or asked > m - 1:
        raise _wrong(where, "n_segments must be at least 1 and below the number of times, " + String(m) + "; got " + String(asked))
    var made = Segments()
    made.count = asked if asked > 0 else min(_SEGMENTS, m - 1)
    var lengths = List[Float64]()
    for k in range(made.count):  # small-loop(the segments)
        made.bounds.append(times[(k * (m - 1)) // made.count])
        lengths.append(times[((k + 1) * (m - 1)) // made.count] - made.bounds[k])
    _laid(made, times, lengths)
    var right = part_record(eq, PART_ALL, where)
    var noise = part_record(eq, PART_DIFFUSION, where)
    made.clocked = _reads_time(right) or _reads_time(noise)
    if made.clocked:
        right = shifted_record(right, eq.states)
        noise = shifted_record(noise, eq.states)
    made.right.append(right^)
    made.noise.append(noise^)
    return made^


def _measure(lags: List[Float64], where: String) raises -> Float64:
    """The largest part D of the smallest delay that every delay is a whole multiple of, to 1e-9 of it."""
    var least = lags[0]
    for j in range(len(lags)):  # small-loop(the delays)
        least = min(least, lags[j])
    for parts in range(1, _MOST_PARTS + 1):  # small-loop(the parts tried)
        var whole = True
        for j in range(len(lags)):  # small-loop(the delays)
            var times = lags[j] * Float64(parts) / least
            whole = whole and abs(times - Float64(Int(times + 0.5))) <= 1.0e-9 * times
        if whole:
            return least / Float64(parts)
    raise Error("NotImplementedError: " + where + ": training='multiple_shooting' cuts a delay equation at multiples of a common measure of its "
                + "delays, and these have none of " + String(_MOST_PARTS) + " parts of the smallest or fewer: round them, or use 'adjoint'")


def delay_record(eq: Equation, bounds: List[Float64], shifts: List[Int], where: String) raises -> UmRecord:
    """The segments of a delay equation side by side, one ordinary equation (module note); `shifts`: each delay in segments."""
    var one = part_record(eq, PART_ALL, where)
    var counts = record_inputs(one)
    var n = eq.states
    var K = len(bounds)
    var every = K * n
    var behind = 2 + len(eq.lag_inputs)  # the numbers' first input
    var none = List[Int]()
    var w = _Record()
    w.inputs.append(1)
    w.inputs.append(every)
    for k in range(behind, len(counts)):  # small-loop(the numbers' inputs)
        w.inputs.append(counts[k])
    var line = w.node(_RESHAPE, [1], [1, every])
    var clock = w.node(_RESHAPE, [0], [1, 1])
    var states = List[Int]()
    for k in range(K):  # driver-loop: over the segments (program building, once a fit)
        var cut = w.constant(every, n, _cut(every, n, k * n))
        var row = w.node(_MATMUL, [line, cut], none)
        states.append(w.node(_RESHAPE_N, [row], [0, n]))
    var total = -1
    for k in range(K):  # driver-loop: over the segments (program building, once a fit)
        var start = w.constant(1, 1, [Float32(bounds[k])])
        var time = w.node(_ADD, [clock, start], none)
        var sources: List[Int] = [w.node(_RESHAPE_N, [time], [0, 1]), states[k]]
        var late = List[Int]()
        for j in range(len(shifts)):  # small-loop(the delays)
            if k >= shifts[j]:
                late.append(states[k - shifts[j]])
                continue
            var before = w.constant(1, 1, [Float32(bounds[k] - eq.lags[j])])
            var then = w.node(_ADD, [clock, before], none)
            var old = _inlined(w, eq.history[0], [w.node(_RESHAPE_N, [then], [0, 1])])
            late.append(w.node(_RESHAPE_N, [old], [0, n]))
        if len(eq.lag_inputs) == len(shifts):
            sources.extend(late^)
        else:  # (one input of all the delayed states)
            var all = -1
            for j in range(len(shifts)):  # small-loop(the delays)
                var lay = w.constant(n, n * len(shifts), _spread(n, n * len(shifts), j * n))
                var own = w.node(_RESHAPE, [late[j]], [1, n])
                var part = w.node(_MATMUL, [own, lay], none)
                all = part if all < 0 else w.node(_ADD, [all, part], none)
            sources.append(w.node(_RESHAPE_N, [all], [0, n * len(shifts)]))
        for e in range(behind, len(counts)):  # small-loop(the numbers' inputs)
            sources.append(2 + e - behind)
        var moved = _inlined(w, one, sources)
        var flat = w.node(_RESHAPE, [moved], [1, n])
        var wide = w.constant(n, every, _spread(n, every, k * n))
        var placed = w.node(_MATMUL, [flat, wide], none)
        total = placed if total < 0 else w.node(_ADD, [total, placed], none)
    var answer = w.node(_RESHAPE_N, [total], [0, every])
    return w.finished(answer, every, where + ": the equation's segments")


def delay_cut(eq: Equation, times: List[Float64], asked: Int, where: String) raises -> Segments:
    """A delay equation's segments: as many as the common measure of its delays fits into the time, the last one to its end. `asked`: -1, or that
    very count."""
    var measure = _measure(eq.lags, where)
    var whole = (times[len(times) - 1] - times[0]) / measure
    if not (whole * Float64(eq.states) <= Float64(_MOST_STATES)):
        raise Error("NotImplementedError: " + where + ": training='multiple_shooting' integrates a delay equation's segments side by side, each as long as "
                    + "the common measure of the delays, " + String(measure) + ": their states together are more than " + String(_MOST_STATES)
                    + "; use 'adjoint'")
    var made = Segments()
    made.count = Int(whole)
    if whole - Float64(made.count) > 1.0e-9 * whole or made.count == 0:
        made.count += 1
    if asked >= 0 and asked != made.count:
        raise _wrong(where, "a delay equation is cut where its delays say, here into " + String(made.count) + " segments: leave n_segments None, got "
                     + String(asked))
    for k in range(made.count):  # small-loop(the segments)
        made.bounds.append(times[0] + Float64(k) * measure)
    _laid(made, times, List[Float64](length=made.count, fill=measure))
    var shifts = List[Int]()
    for j in range(len(eq.lags)):  # small-loop(the delays)
        shifts.append(Int(eq.lags[j] / measure + 0.5))
    made.right.append(delay_record(eq, made.bounds, shifts, where))
    return made^


def segments_cut(eq: Equation, times: List[Float64], asked: Int, where: String) raises -> Segments:
    return delay_cut(eq, times, asked, where) if eq.kind == KIND_DDE else noise_cut(eq, times, asked, where)


def starts_guessed(cut: Segments, n: Int, observed: Int, through: Bool, trajectories: Int, y0: List[Float32], y: List[Float32],
                   times: List[Float64]) -> List[Float32]:
    """Where the segments behind a trajectory's first begin, (trajectories, count - 1, n): on the observations, as integrate.multiple_shooting's;
    `through` a program of what is observed, at y0."""
    var m = len(times)
    var h = List[Int32](length=SH_WORDS + 2 * m + 3 * cut.count + 1, fill=Int32(0))
    h[SH_N] = Int32(n)
    h[SH_M] = Int32(m)
    h[SH_Q] = Int32(observed)
    h[SH_S] = Int32(cut.count)
    h[SH_SEEN] = Int32(1 if through else 0)
    var since = List[Float32](capacity=m + cut.count)
    for j in range(m):  # admission: the times
        since.append(Float32(times[j] - times[0]))
    var behind = 0
    for k in range(cut.count):  # small-loop(the segments)
        since.append(Float32(cut.bounds[k] - times[0]))
        while behind < m and times[behind] <= cut.bounds[k]:  # over the times
            behind += 1
        h[SH_WORDS + 2 * m + 2 * cut.count + 1 + k] = Int32(behind)
    var h_at = Int(h.unsafe_ptr())
    var start_at = Int(y0.unsafe_ptr())
    var seen_at = Int(y.unsafe_ptr())
    var since_at = Int(since.unsafe_ptr())
    var made = List[Float32](capacity=trajectories * (cut.count - 1) * n)
    for b in range(trajectories):  # admission: the starts
        for k in range(1, cut.count):  # admission: a trajectory's segments
            for i in range(n):  # small-loop(the states)
                made.append(shoot_guess(lsq_ints_at(h_at), lsq_at(start_at), lsq_at(seen_at), lsq_at(since_at), b * cut.count + k, i))
    _ = len(h)  # read through their addresses above
    _ = len(y0)
    _ = len(y)
    _ = len(since)
    return made^
