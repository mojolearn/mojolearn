# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WINDOWS OF A COUPLED INTEGRATION, FORWARD AND BACK, and the answers of coupling.solve_coupled and coupling.solve_coupled_vjp. The one body of both
columns.

FORWARD. The reads at a window's end are found by passes (coupling/window.mojo): one, handed the reads of its start, in an explicit scheme and in a splitting;
in an implicit one as many as settle every member. What the last pass made is what the next window starts from.

BACK. Each window is passed once more at its own reads, then its passes are turned round. Implicit: the reads r solve r = H(r), so with lam the gradients in the
states and the reads at the window's end the gradient mu in H's own answer solves mu = (dH/dr)^T mu + (dy/dr)^T lam_y + lam_r, the transposed fixed point, by the
same iteration; no pass of the forward's is replayed. Explicit: one turn.

CARE: driver loops over the windows and the passes alone; in an explicit scheme the host reads nothing until the answer. State: none: what a run rents goes
with its column, which waits first."""
from core.device_lent import LentAnswers, publish_words
from core.fn_f5_shared import f5_addr, f5_field, f5_flags, f5_words32
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray
from coupling.ask import CoupledAsk, Lent
from coupling.cells import ColumnAdded, MembersAdded, PartMoved
from coupling.window import Pass, Rounds
from stiff.cells import Added, Copied, RowsOut
from stiff.column import StiffArgs, StiffColumn, StiffWords


struct CoupledSlopes(Movable):
    """What the gradient is taken of: the gradients in the answer's y and interface, addresses of the call (0: none), and whether on the device."""

    var y: Int
    var y_there: Bool
    var interface: Int
    var interface_there: Bool

    def __init__(out self):
        self.y = 0
        self.y_there = False
        self.interface = 0
        self.interface_there = False

    def there(self) -> Bool:
        return self.y_there or self.interface_there


struct _Path[DEVICE: Bool](Movable):
    """A run's arrays on the column: the states and the reads at every time, a time after a time."""

    var states: Int
    var reads: Int
    var given: Int
    var made: Int
    var flags: Int  # two numbers a member, a window after a window
    var y_words: Int
    var read_words: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], ask: CoupledAsk) raises:
        var times = len(ask.times)
        self.y_words = ask.members * ask.n
        self.read_words = ask.members * ask.reads
        self.states = col.rent(times * self.y_words)
        self.reads = col.rent(times * self.read_words, True)
        self.given = col.rent(self.read_words)
        self.made = col.rent(self.read_words)
        self.flags = col.rent(2 * ask.members * times, True)

    def y(self, k: Int) -> Int:
        return self.states + 4 * k * self.y_words

    def read(self, k: Int) -> Int:
        return self.reads + 4 * k * self.read_words


def _each[DEVICE: Bool](mut col: StiffColumn[DEVICE], given: Lent, members: Int, count: Int, to: Int) raises:
    """An array of the call at `to`, a row a member."""
    if given.each or members == 1:
        col.take(given.address, given.there, members * count, to)
        return
    var one = col.rent(count)
    col.take(given.address, given.there, count, one)
    col.cells[PartMoved[False]](members * count, 1, StiffArgs(n=count, i0=count), StiffWords(a=to, b=one))


def _started[DEVICE: Bool, SOLVED: Bool](mut col: StiffColumn[DEVICE], ask: CoupledAsk, pass_: Pass[DEVICE, SOLVED], path: _Path[DEVICE]) raises:
    """The states and the reads at the first time: read0, or what a participant that writes its state writes there, else 0."""
    _each(col, ask.y0, ask.members, ask.n, path.y(0))
    if ask.reads < 1:
        return
    if ask.read0.address != 0:
        _each(col, ask.read0, ask.members, ask.reads, path.read(0))
        return
    for k in range(2):  # small-loop(the two participants, each the other's source)
        if ask.people[k].writes == 0:
            pass_.carried[1 - k].carry[False](col, ask.members, path.y(0) + 4 * (ask.people[0].n if k == 1 else 0), ask.n, path.read(0), ask.reads,
                                              pass_.split if k == 0 else 0)


def _args_laid[DEVICE: Bool](mut col: StiffColumn[DEVICE], ask: CoupledAsk) raises -> Int:
    if ask.args_count < 1:
        return 0
    var count = ask.args_count * (ask.members if ask.args.each else 1)
    var to = col.rent(count)
    col.take(ask.args.address, ask.args.there, count, to)
    return to


def _forward[DEVICE: Bool, SOLVED: Bool](mut col: StiffColumn[DEVICE], ask: CoupledAsk, mut pass_: Pass[DEVICE, SOLVED], rounds: List[Rounds[DEVICE]],
                                         path: _Path[DEVICE]) raises:
    """Every window (module note FORWARD)."""
    var copy = StiffArgs(s0=Float32(1))
    for k in range(len(ask.times) - 1):  # driver-loop: over the windows
        var t = ask.times[k]
        var width = ask.times[k + 1] - t
        pass_.open(col, path.y(k))
        var given = path.read(k)
        if len(rounds) > 0:
            given = path.given
            col.cells[Copied](path.read_words, 1, copy, StiffWords(a=given, b=path.read(k)))
            var flags = path.flags + 4 * 2 * ask.members * k
            for round in range(ask.most):  # driver-loop: over the passes until the reads settle
                pass_.forward(col, t, width, path.read(k), given, path.made)
                if rounds[0].judged(col, round, given, path.made, flags, ask.rtol, ask.atol, ask.relaxation) or round == ask.most - 1:
                    break
                rounds[0].moved(col, round, given, flags)
        else:
            pass_.forward(col, t, width, path.read(k), given, path.made)
        pass_.states(col, path.y(k + 1))
        col.cells[Copied](path.read_words, 1, copy, StiffWords(a=path.read(k + 1), b=path.made))


# ---------------------------------------------------------------- the answers


struct _Fields(Movable):
    """The RESULT's fields in their order: float32 numbers on the column, on the device where the call was lent its arrays there."""

    var fields: List[ResultArray]
    var lent: LentAnswers
    var there: Bool

    def __init__(out self, there: Bool):
        self.fields = List[ResultArray]()
        self.lent = LentAnswers(there)
        self.there = there

    def put[DEVICE: Bool](mut self, mut col: StiffColumn[DEVICE], name: String, shape: List[Int], count: Int, source: Int) raises:
        """`count` numbers of the column as one more field."""
        comptime if DEVICE:
            if self.there and count > 0:
                var at = self.lent.make(name.copy(), MEMBER_F32, shape, 4 * count, len(self.fields))
                col.cells[Copied](count, 1, StiffArgs(s0=Float32(1)), StiffWords(a=at, b=source))
                publish_words(col.ctx[0], at, count, MEMBER_F32)
                col.wait()
                return
        var field = f5_field(name.copy(), MEMBER_F32, shape, False)
        col.home_into(source, count, f5_addr(field))
        self.fields.append(field^)

    def taken(mut self) raises -> List[ResultArray]:
        self.lent.give_into(self.fields)
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        return fields^


def _by_times[DEVICE: Bool](mut col: StiffColumn[DEVICE], source: Int, words: Int, times: Int) raises -> Int:
    """Rows of `words` numbers, a time each, as columns: a number's times together."""
    var to = col.rent(words * times)
    col.cells[RowsOut](words * times, 1, StiffArgs(i2=times, i3=words), StiffWords(a=to, b=source))
    return to


def _shape(ask: CoupledAsk, count: Int, times: Int) -> List[Int]:
    var shape = List[Int]()
    if ask.is_batch:
        shape.append(ask.members)
    shape.append(count)
    if times > 0:
        shape.append(times)
    return shape^


def _told(ask: CoupledAsk, flags: List[Float32], windows: Int, what: String, mut fields: List[ResultArray]) raises:
    """The warning of the windows whose reads did not settle."""
    var left = 0
    for e in range(windows * ask.members):  # PACK: a flag a window and a member
        if flags[2 * e] != Float32(1):
            left += 1
    if left > 0:
        var texts: List[String] = [ask.where + ": " + what + " did not settle in " + String(left) + " of " + String(windows * ask.members) + " windows within "
                                   + String(ask.most) + " passes, or were not finite; the last pass is taken: more passes, shorter windows or a smaller relaxation"]
        result_notices_append(fields, texts, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))


def coupled_solve[DEVICE: Bool, SOLVED: Bool](ask: CoupledAsk) raises -> List[ResultArray]:
    """solve_coupled's answer. SOLVED: `ask.solved()`."""
    var col = StiffColumn[DEVICE]()
    var args = _args_laid(col, ask)
    var pass_ = Pass[DEVICE, SOLVED](col, ask, args, False)
    var rounds = List[Rounds[DEVICE]]()
    if ask.iterates():
        rounds.append(Rounds[DEVICE](col, ask))
    var path = _Path[DEVICE](col, ask)
    _started(col, ask, pass_, path)
    _forward(col, ask, pass_, rounds, path)
    var times = len(ask.times)
    var made = _Fields(ask.y0.there or ask.args.there)
    var y_columns = _by_times(col, path.states, path.y_words, times)
    made.put(col, String("y"), _shape(ask, ask.n, times), path.y_words * times, y_columns)
    var read_columns = _by_times(col, path.reads, path.read_words, times)
    made.put(col, String("interface"), _shape(ask, ask.reads, times), path.read_words * times, read_columns)
    var fields = made.taken()
    # the passes and the verdicts, a number a window
    var windows = times - 1
    var flags = List[Float32]()
    if len(rounds) > 0:
        flags = col.home(path.flags, 2 * ask.members * windows)
    var shape = List[Int]()
    if ask.is_batch:
        shape.append(ask.members)
    shape.append(windows)
    var passes = f5_field("iterations", MEMBER_I32, shape, False)
    var settled = f5_field("converged", MEMBER_U8, shape, False)
    var to = f5_words32(f5_addr(passes))
    var marks = f5_flags(f5_addr(settled))
    for v in range(ask.members):  # PACK: a member's windows
        for k in range(windows):  # PACK: as above
            var e = 2 * (k * ask.members + v)
            to[unsafe_offset=v * windows + k] = Int32(Int(flags[e + 1])) if len(flags) > 0 else Int32(1)
            marks[unsafe_offset=v * windows + k] = UInt8(1 if len(flags) == 0 or flags[e] == Float32(1) else 0)
    fields.append(passes^)
    fields.append(settled^)
    if len(rounds) > 0:
        _told(ask, flags, windows, "the reads", fields)
    col.close()
    return fields^


# ---------------------------------------------------------------- the gradient


def _given_slope[DEVICE: Bool](mut col: StiffColumn[DEVICE], address: Int, there: Bool, count: Int) raises -> Int:
    if address == 0 or count < 1:
        return 0
    var to = col.rent(count)
    col.take(address, there, count, to)
    return to


def _gained[DEVICE: Bool](mut col: StiffColumn[DEVICE], to: Int, source: Int, words: Int, times: Int, k: Int) raises:
    """Time k of a given gradient, whose numbers have their times together, added."""
    if source != 0:
        col.cells[ColumnAdded](words, 1, StiffArgs(i0=times, i1=k), StiffWords(a=to, b=source))


def _as_given[DEVICE: Bool](mut col: StiffColumn[DEVICE], mut made: _Fields, name: String, given: Lent, ask: CoupledAsk, count: Int, source: Int) raises:
    """A row a member as the gradient in an argument: as it is where each has its own, else the rows' sum."""
    var shape = List[Int]()
    if given.each:
        shape.append(ask.members)
        shape.append(count)
        made.put(col, name, shape, ask.members * count, source)
        return
    shape.append(count)
    if ask.members == 1:
        made.put(col, name, shape, count, source)
        return
    var total = col.rent(count, True)
    col.cells[MembersAdded](count, 4 * ask.members, StiffArgs(n=count, i0=ask.members), StiffWords(a=total, b=source))
    made.put(col, name, shape, count, total)


def coupled_gradient[DEVICE: Bool, SOLVED: Bool](ask: CoupledAsk, slopes: CoupledSlopes) raises -> List[ResultArray]:
    """solve_coupled_vjp's answer (module note BACK). SOLVED: `ask.solved()`."""
    var col = StiffColumn[DEVICE]()
    var args = _args_laid(col, ask)
    var pass_ = Pass[DEVICE, SOLVED](col, ask, args, True)
    var rounds = List[Rounds[DEVICE]]()
    if ask.iterates():
        rounds.append(Rounds[DEVICE](col, ask))
    var path = _Path[DEVICE](col, ask)
    _started(col, ask, pass_, path)
    _forward(col, ask, pass_, rounds, path)
    var times = len(ask.times)
    var windows = times - 1
    var copy = StiffArgs(s0=Float32(1))
    var in_y = _given_slope(col, slopes.y, slopes.y_there, path.y_words * times)
    var in_reads = _given_slope(col, slopes.interface, slopes.interface_there, path.read_words * times)
    var args_words = ask.members * ask.args_count
    # the gradients in the states and the reads at a window's end, then at its start
    var lam_y = col.rent(path.y_words, True)
    var lam_r = col.rent(path.read_words, True)
    var y_slope = col.rent(path.y_words)
    var start_slope = col.rent(path.read_words)
    var given_slope = col.rent(path.read_words)
    var args_slope = col.rent(args_words)
    var args_total = col.rent(args_words, True)
    var mu = col.rent(path.read_words)
    var next = col.rent(path.read_words)
    var flags = col.rent(2 * ask.members * times, True)
    var to_first = 0
    var to_second = 0
    if ask.transfer_gradients:
        to_first = col.rent(len(ask.to_first.val), True)
        to_second = col.rent(len(ask.to_second.val), True)
    for back in range(windows):  # driver-loop: over the windows, the last first
        var k = windows - 1 - back
        var t = ask.times[k]
        var width = ask.times[k + 1] - t
        _gained(col, lam_y, in_y, path.y_words, times, k + 1)
        _gained(col, lam_r, in_reads, path.read_words, times, k + 1)
        pass_.open(col, path.y(k))
        var given = path.read(k + 1) if len(rounds) > 0 else path.read(k)
        pass_.forward(col, t, width, path.read(k), given, path.made)
        col.cells[Copied](path.read_words, 1, copy, StiffWords(a=mu, b=lam_r))
        if len(rounds) > 0:
            var own = flags + 4 * 2 * ask.members * k
            for round in range(ask.most):  # driver-loop: over the passes until the gradient in the reads settles
                pass_.backward(col, t, width, path.read(k), given, path.made, lam_y, mu, y_slope, start_slope, given_slope, args_slope, ask.args_count)
                col.cells[Added](path.read_words, 1, StiffArgs(), StiffWords(a=next, b=given_slope, c=lam_r))
                if rounds[0].judged(col, round, mu, next, own, ask.rtol, Float32(0), ask.relaxation) or round == ask.most - 1:
                    break
                rounds[0].moved(col, round, mu, own)
        else:
            pass_.backward(col, t, width, path.read(k), given, path.made, lam_y, mu, y_slope, start_slope, given_slope, args_slope, ask.args_count)
        if ask.transfer_gradients:
            pass_.transfers_pulled(col, to_first, to_second)
        comptime if SOLVED:
            pass_.matrices_gathered(col)
        col.cells[Copied](path.y_words, 1, copy, StiffWords(a=lam_y, b=y_slope))
        if len(rounds) > 0:
            col.cells[Copied](path.read_words, 1, copy, StiffWords(a=lam_r, b=start_slope))
        else:  # (the pass was handed the start's reads)
            col.cells[Added](path.read_words, 1, StiffArgs(), StiffWords(a=lam_r, b=start_slope, c=given_slope))
        col.cells[Added](args_words, 1, StiffArgs(), StiffWords(a=args_total, b=args_total, c=args_slope))
    _gained(col, lam_y, in_y, path.y_words, times, 0)
    _gained(col, lam_r, in_reads, path.read_words, times, 0)
    if ask.read0.address == 0 and ask.reads > 0:
        # (the first reads were made of y0: `_started`)
        for k in range(2):  # small-loop(the two participants)
            if ask.people[k].writes != 0:
                continue
            var behind = 4 * (ask.people[0].n if k == 1 else 0)
            var from_ = pass_.split if k == 0 else 0
            pass_.carried[1 - k].returned[True](col, ask.members, lam_r, ask.reads, from_, lam_y + behind, ask.n)
            if ask.transfer_gradients:
                pass_.carried[1 - k].pulled(col, ask.members, lam_r, ask.reads, from_, path.y(0) + behind, ask.n, to_second if k == 0 else to_first)
    var made = _Fields(ask.y0.there or ask.args.there or slopes.there())
    _as_given(col, made, String("grad_y0"), ask.y0, ask, ask.n, lam_y)
    if ask.args_count > 0:
        _as_given(col, made, String("grad_args"), ask.args, ask, ask.args_count, args_total)
    if ask.read0.address != 0:
        _as_given(col, made, String("grad_read0"), ask.read0, ask, ask.reads, lam_r)
    if ask.transfer_gradients:
        if ask.to_first.given:
            made.put(col, String("grad_to_first"), List[Int](length=1, fill=len(ask.to_first.val)), len(ask.to_first.val), to_first)
        if ask.to_second.given:
            made.put(col, String("grad_to_second"), List[Int](length=1, fill=len(ask.to_second.val)), len(ask.to_second.val), to_second)
    if ask.matrix_gradients:
        for k in range(2):  # small-loop(the two participants)
            if len(pass_.actors[k].solves) == 0:
                continue
            ref solved = pass_.actors[k].solves[0]
            var of = String("grad_") + ask.people[k].name
            if ask.linears[k].given:
                made.put(col, of + "_linear", List[Int](length=1, fill=solved.of_linear.count), solved.of_linear.count, solved.of_linear.total)
            if ask.masses[k].given:
                made.put(col, of + "_mass", List[Int](length=1, fill=solved.of_mass.count), solved.of_mass.count, solved.of_mass.total)
    var fields = made.taken()
    if len(rounds) > 0:
        var settled = col.home(path.flags, 2 * ask.members * windows)
        _told(ask, settled, windows, "the reads", fields)
        settled = col.home(flags, 2 * ask.members * windows)
        _told(ask, settled, windows, "the gradients in the reads", fields)
    col.close()
    return fields^
