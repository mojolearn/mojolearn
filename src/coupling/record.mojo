# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PARTICIPANT'S SUBSTEP AS ONE PROGRAM, AND TWO PARTICIPANTS AS ONE RIGHT-HAND SIDE. Host, once a call, over the programs' nodes; no state.

A PARTICIPANT is a caller's saved program over its state u (n numbers), what it reads r (m) and args:
  'rate'  f(t, u, r, args) = [du/dt | w]        'step'  g(t, h, u, r, args) = [u at t + h | w]
  'linearly-implicit'  f(t, u, r, args) = [M du/dt - L u | w]
w, `writes` numbers, is what the other reads; a program that answers n numbers writes its state.

THE SUBSTEP (`participant_step`) is the program of (t, h, u, r at the substep's start, r at its end, args) that answers u at t + h and, `full`, w there
behind it. A rate is stepped by 'euler', 'midpoint' or 'rk4', r at a stage's time on the line between its two ends; a caller's own step takes r at the end. Its
constants stand in it once, however many stages read them.

WITH MATRICES, kind 'linearly-implicit', the program is f of M u' = L u + f(t, u, r, args) and a substep is (M - h L) u+ = M u + h f(t + h, u, r at its
end, args), whose matrices and solve are coupling/implicit.mojo's: the record answers h f alone, and the `full` one w alone, at the state it is given,
which is u+ then.

THE JOINED RIGHT-HAND SIDE (`joined_program`) is the program of (t, y = [u1 | u2], args) with r1 = T1 w2 and r2 = T2 w1 put in. One of the two must
write something that does not follow from what it reads at that time, which is read off the program's nodes (`_Parts`).

THE JOINED FORM (`joined_form`) is the weak form of two fields u1 and u2 of one mesh, as the programs of fem.solve state one (docs/families/fem.md FORMS GIVEN AS
PROGRAMS). Each participant is a form of its own field that reads the other's value and gradient there:
  f_i(x, u_i, grad u_i, [u_j | grad u_j], args) = a row a component, [f0 | f1], or f0 alone
and the joined program f(x, [u1 | u2], [grad u1 | grad u2], args) answers both's rows: one block system. Its block diagonal is the same with 0 for every read."""
from core.d64_words import D64, D64_ZERO, dfrom_f32
from mol.record import MolGiven, MolRecord, mol_pieces
from optimize.record_slopes import ProgramRecord, record_count
from usermodel.lower import UmRecord, UmShape, _AdjNode, _Adjoint, _Words, _adj_nodes, _adj_params
from coupling.words import KIND_IMPLICIT, KIND_RATE, KIND_STEP, METHOD_EULER, METHOD_MIDPOINT


struct Participant(Copyable, Movable):
    """One of the two programs, its sizes settled."""

    var given: MolGiven
    var name: String
    var where: String
    var kind: Int
    var n: Int
    var reads: Int
    var writes: Int  # numbers answered behind the state's; 0: the state is what it writes. Of a form all it answers
    var args: Int  # the numbers of args it takes: all of them or none

    def __init__(out self, var given: MolGiven, var name: String, var where: String, kind: Int):
        self.given = given^
        self.name = name^
        self.where = where^
        self.kind = kind
        self.n = 0
        self.reads = 0
        self.writes = 0
        self.args = 0

    def written(self) -> Int:
        """How many numbers it writes."""
        return self.writes if self.writes > 0 else self.n

    def fixed(self) -> Int:
        """The inputs before the state: the time, and a step's length."""
        return 2 if self.kind == KIND_STEP else 1


def participant_numbers(p: Participant, mut answered: Int) raises -> Int:
    """The numbers the program takes behind its time (and its step's length); in `answered` those it answers."""
    var source = ProgramRecord(p.given.ints)
    var fixed = p.fixed()
    if len(source.inputs) <= fixed:
        raise Error("ValueError: " + p.where + ": " + p.name + " takes the time" + (", the length of the step" if fixed == 2 else "")
                    + ", its state, what it reads and then args, got a program of " + String(len(source.inputs)) + " inputs")
    for k in range(fixed):  # small-loop(at most two)
        if record_count(source.inputs[k]) != 1:
            raise Error("ValueError: " + p.where + ": " + p.name + "'s input " + String(k) + " is one number, "
                        + ("the time" if k == 0 else "the length of the step"))
    var taken = 0
    for k in range(fixed, len(source.inputs)):  # small-loop(the program's inputs)
        taken += record_count(source.inputs[k])
    answered = record_count(source.answer_dims)
    return taken


struct _Inside(Movable):
    """A participant's program set, perhaps several times, inside the record being written."""

    var source: ProgramRecord
    var held_at: Int

    def __init__(out self, p: Participant, mut w: MolRecord) raises:
        self.source = ProgramRecord(p.given.ints)
        self.held_at = w.constants_of(p.given, self.source)

    def fed(self, p: Participant, mut w: MolRecord, t: Int, h: Int, u: Int, r: Int, args: Int) raises -> List[Int]:
        """The program's inputs as values here: t and h one number each, u, r and args columns, cut where the program takes one in several
        inputs."""
        var values = List[Int]()
        values.append(w.shaped(t, self.source.inputs[0]))
        if p.kind == KIND_STEP:
            values.append(w.shaped(h, self.source.inputs[1]))
        self.cut(p, w, values, [u, r, args], [p.n, p.reads, p.args],
                 "its state of " + String(p.n) + " numbers, the " + String(p.reads) + " it reads and the " + String(p.args) + " of args")
        return values^

    def cut(self, p: Participant, mut w: MolRecord, mut values: List[Int], columns: List[Int], counts: List[Int], of: String) raises:
        """The columns, of `counts` numbers each, as the program's inputs behind those `values` holds."""
        var k = len(values)
        for g in range(len(columns)):  # small-loop(the state, the reads, args; of a form five)
            var at = 0
            while at < counts[g]:  # small-loop(the inputs that share one of them)
                var c = record_count(self.source.inputs[k]) if k < len(self.source.inputs) else 0
                if c < 1 or at + c > counts[g]:
                    raise Error("ValueError: " + p.where + ": " + p.name + "'s inputs do not fall together with " + of + ", in this order")
                var piece = columns[g] if c == counts[g] else w.rows_of(columns[g], at, c)
                values.append(w.shaped(piece, self.source.inputs[k]))
                at += c
                k += 1

    def answer(self, p: Participant, mut w: MolRecord, values: List[Int]) raises -> Int:
        """All it answers, a column."""
        var asked: List[Int] = [self.source.answer]
        var found = w.inlined(p.given, self.source, values, asked, self.held_at)
        return w.laid(found[0], p.n + p.writes, 1)

    def some(self, p: Participant, mut w: MolRecord, values: List[Int], refs: List[Int], counts: List[Int]) raises -> Int:
        """The values `refs` of it alone, joined in a column."""
        var found = w.inlined(p.given, self.source, values, refs, self.held_at)
        var parts = List[Int]()
        for k in range(len(found)):  # small-loop(the joined values)
            parts.append(w.laid(found[k], counts[k], 1))
        return parts[0] if len(parts) == 1 else w.stacked(parts^)


struct _Stage(Copyable, Movable):
    """The inputs of the written substep."""

    var t: Int
    var h: Int
    var u: Int
    var start: Int  # the reads at the substep's two ends (-1: it reads nothing)
    var end: Int
    var args: Int

    def __init__(out self, p: Participant, mut w: MolRecord):
        w.r.give_input([1])
        w.r.give_input([1])
        w.r.give_input([p.n, 1])
        self.t = 0
        self.h = 1
        self.u = 2
        self.start = -1
        self.end = -1
        self.args = -1
        var count = 3
        if p.reads > 0:
            w.r.give_input([p.reads, 1])
            w.r.give_input([p.reads, 1])
            self.start = 3
            self.end = 4
            count = 5
        if p.args > 0:
            w.r.give_input([p.args, 1])
            self.args = count


def participant_step(p: Participant, method: Int, full: Bool) raises -> UmRecord:
    """The substep (module note)."""
    var w = MolRecord()
    var s = _Stage(p, w)
    var inside = _Inside(p, w)
    var what = p.where + ": a substep of " + p.name
    if p.kind == KIND_STEP:
        var values = inside.fed(p, w, s.t, s.h, s.u, s.end, s.args)
        var made = inside.answer(p, w, values)
        if full or p.writes == 0:
            return w.finished(made, p.n + p.writes, what^)
        return w.finished(w.rows_of(made, 0, p.n), p.n, what^)
    if p.kind == KIND_IMPLICIT:
        if full:
            return w.finished(_write_at_end(p, w, inside, s, s.u), p.writes, what^)
        var late = w.plus(s.t, s.h)
        return w.finished(w.times(_slope(p, w, inside, s, late, s.u, s.end), s.h), p.n, what^)
    var k1 = _slope(p, w, inside, s, s.t, s.u, s.start)
    var moved: Int
    if method == METHOD_EULER:
        moved = w.times(k1, s.h)
    else:
        var half = w.scaled(s.h, 0.5)
        var middle = w.plus(s.t, half)
        var between = s.start
        if p.reads > 0:
            between = w.scaled(w.plus(s.start, s.end), 0.5)
        var at_half = w.plus(s.u, w.times(k1, half))
        var k2 = _slope(p, w, inside, s, middle, at_half, between)
        if method == METHOD_MIDPOINT:
            moved = w.times(k2, s.h)
        else:
            var again = w.plus(s.u, w.times(k2, half))
            var k3 = _slope(p, w, inside, s, middle, again, between)
            var whole = w.plus(s.u, w.times(k3, s.h))
            var late = w.plus(s.t, s.h)
            var k4 = _slope(p, w, inside, s, late, whole, s.end)
            var ends = w.plus(k1, k4)
            var inner = w.scaled(w.plus(k2, k3), 2.0)
            moved = w.times(w.scaled(w.plus(ends, inner), 1.0 / 6.0), s.h)
    var next = w.plus(s.u, moved)
    if not full or p.writes == 0:
        return w.finished(next, p.n, what^)
    var write = _write_at_end(p, w, inside, s, next)
    return w.finished(w.stacked([next, write]), p.n + p.writes, what^)


def _write_at_end(p: Participant, mut w: MolRecord, inside: _Inside, s: _Stage, u: Int) raises -> Int:
    """What it writes at the substep's end, where its state is u: its program there, the part behind the slopes."""
    var late = w.plus(s.t, s.h)
    var values = inside.fed(p, w, late, s.h, u, s.end, s.args)
    var parts = _Parts(p)
    if parts.apart:
        return inside.some(p, w, values, parts.writes, parts.write_counts)
    return w.rows_of(inside.answer(p, w, values), p.n, p.writes)


def _slope(p: Participant, mut w: MolRecord, inside: _Inside, s: _Stage, t: Int, u: Int, r: Int) raises -> Int:
    """du/dt at one place, a column."""
    var values = inside.fed(p, w, t, s.h, u, r, s.args)
    var made = inside.answer(p, w, values)
    return made if p.writes == 0 else w.rows_of(made, 0, p.n)


# ---------------------------------------------------------------- what an answer is joined of


def _shapes(given: MolGiven) raises -> List[UmShape]:
    """The shape of every value of a program, its inputs first (usermodel/lower.mojo's own reading of a record)."""
    ref xi = given.ints
    ref what = given.what
    var r = _Words()
    var version = r.take(xi, what)
    var n_in = r.take(xi, what)
    var b = _Adjoint(n_in)
    for k in range(n_in):  # small-loop(the program's inputs)
        b.shapes.append(r.shape(xi, what, "input " + String(k)))
    if version != 1:
        for _ in range(n_in):  # small-loop(the inputs' kinds, read past)
            _ = r.take(xi, what)
    var params = given.params.copy()
    var counts = _adj_params(xi, r, version, b, params, what)
    var own = List[_AdjNode]()
    _ = _adj_nodes(xi, r, b, own, given.floats, n_in, counts[0], False, -1, -1, 0, what)
    return b.shapes.copy()


struct _Parts(Movable):
    """The references of a participant's answer on both sides of the end of its state, where it is joined there (`apart`)."""

    var apart: Bool
    var writes: List[Int]
    var write_counts: List[Int]
    var states: List[Int]
    var state_counts: List[Int]
    var from_reads: Bool  # whether what it writes follows from what it reads

    def __init__(out self, p: Participant) raises:
        self.apart = False
        self.writes = List[Int]()
        self.write_counts = List[Int]()
        self.states = List[Int]()
        self.state_counts = List[Int]()
        self.from_reads = False
        if p.writes == 0:
            return
        var source = ProgramRecord(p.given.ints)
        var shapes = _shapes(p.given)
        var pieces = mol_pieces(source)
        var at = 0
        for k in range(len(pieces)):  # small-loop(the joined values)
            var c = shapes[pieces[k]].count() if pieces[k] >= 0 else record_count(source.params[-pieces[k] - 1])
            if at < p.n:
                self.states.append(pieces[k])
                self.state_counts.append(c)
            else:
                self.writes.append(pieces[k])
                self.write_counts.append(c)
            at += c
            if at == p.n:
                self.apart = True
        var asked = self.writes.copy()
        if not self.apart:
            asked = [source.answer]
        # the inputs it reads
        var inputs = len(source.inputs)
        var is_read = List[Bool](length=inputs, fill=False)
        var behind = 0
        for k in range(p.fixed(), inputs):  # small-loop(the program's inputs)
            is_read[k] = behind >= p.n and behind < p.n + p.reads
            behind += record_count(source.inputs[k])
        var seen = List[Bool](length=len(source.nodes), fill=False)
        while len(asked) > 0:  # driver-loop: over the program's nodes, each once
            var rf = asked.pop()
            if rf < 0:
                continue
            if rf < inputs:
                self.from_reads = self.from_reads or is_read[rf]
                continue
            if seen[rf - inputs]:
                continue
            seen[rf - inputs] = True
            asked.extend(source.nodes[rf - inputs].refs.copy())


# ---------------------------------------------------------------- the joined right-hand side


struct Exchange(Copyable, Movable):
    """A transfer as a matrix of `rows` by `cols` numbers row by row; no number: what is read is what is written."""

    var rows: Int
    var cols: Int
    var values: List[Float32]

    def __init__(out self, rows: Int, cols: Int, var values: List[Float32]):
        self.rows = rows
        self.cols = cols
        self.values = values^

    def put(self, mut w: MolRecord, v: Int) -> Int:
        """This times the column v."""
        if len(self.values) == 0:
            return v
        var wide = List[D64](capacity=len(self.values))
        for k in range(len(self.values)):  # admission: the matrix' numbers, once a call
            wide.append(dfrom_f32(self.values[k]))
        return w.product(w.constant(self.rows, self.cols, wide), v)


def joined_program(first: Participant, second: Participant, to_first: Exchange, to_second: Exchange, args: Int) raises -> UmRecord:
    """The right-hand side of both (module note)."""
    var where = first.where.copy()
    if first.kind != KIND_RATE or second.kind != KIND_RATE:
        raise Error("ValueError: " + where + ": a joined right-hand side is made of two rates; a participant of its own steps is coupled by solve_coupled")
    var w = MolRecord()
    var n = first.n + second.n
    w.r.give_input([1])
    w.r.give_input([n])
    if args > 0:
        w.r.give_input([args])
    var y = w.laid(1, n, 1)
    var given = w.laid(2, args, 1) if args > 0 else -1
    var u1 = w.rows_of(y, 0, first.n)
    var u2 = w.rows_of(y, first.n, second.n)
    var in1 = _Inside(first, w)
    var in2 = _Inside(second, w)
    var parts1 = _Parts(first)
    var parts2 = _Parts(second)
    if parts1.from_reads and parts2.from_reads:
        raise Error("ValueError: " + where + ": each of the two programs writes what follows at once from what it reads, so the exchange is an equation of "
                    + "its own at every time: solve_coupled with an implicit scheme solves it")
    # the one whose write does not follow from its reads is asked for it first
    var r1 = -1
    var r2 = -1
    if parts2.from_reads:
        if second.reads > 0:
            r2 = to_second.put(w, _written(first, w, in1, parts1, u1, -1, given))
        if first.reads > 0:
            r1 = to_first.put(w, _written(second, w, in2, parts2, u2, r2, given))
    else:
        if first.reads > 0:
            r1 = to_first.put(w, _written(second, w, in2, parts2, u2, -1, given))
        if second.reads > 0:
            r2 = to_second.put(w, _written(first, w, in1, parts1, u1, r1, given))
    var d1 = _rate_of(first, w, in1, parts1, u1, r1, given)
    var d2 = _rate_of(second, w, in2, parts2, u2, r2, given)
    return w.finished(w.stacked([d1, d2]), n, where + ": the joined program")


# ---------------------------------------------------------------- the joined form


def form_numbers(p: Participant, mut answered: Int) raises -> Int:
    """The numbers a form's program takes at a point; in `answered` those it answers."""
    var source = ProgramRecord(p.given.ints)
    var taken = 0
    for k in range(len(source.inputs)):  # small-loop(the program's inputs)
        taken += record_count(source.inputs[k])
    answered = record_count(source.answer_dims)
    return taken


def joined_form(first: Participant, second: Participant, gdim: Int, diagonal: Bool, args: Int) raises -> UmRecord:
    """The weak form of both (module note), or its block diagonal."""
    var w = MolRecord()
    var n = first.n + second.n
    w.r.give_input([gdim])
    w.r.give_input([n])
    w.r.give_input([n, gdim])
    if args > 0:
        w.r.give_input([args])
    var given = w.laid(3, args, 1) if args > 0 else -1
    var rows1 = _form_rows(first, w, n, gdim, 0, first.n, second.n, diagonal, given)
    var rows2 = _form_rows(second, w, n, gdim, first.n, 0, first.n, diagonal, given)
    return w.finished(w.stacked([rows1, rows2]), n * (1 + gdim), first.where + ": the joined form")


def _form_rows(p: Participant, mut w: MolRecord, n: Int, gdim: Int, at: Int, beside: Int, others: Int, diagonal: Bool, args: Int) raises -> Int:
    """p's answer, (its components, 1 + gdim), in the joined form of n components, its own from `at` on and the other's `others` from `beside` on."""
    var inside = _Inside(p, w)
    var x = w.laid(0, gdim, 1)
    var u = w.laid(1, n, 1)
    var slopes = w.laid(2, n * gdim, 1)
    var own = w.rows_of(u, at, p.n)
    var own_slopes = w.rows_of(slopes, at * gdim, p.n * gdim)
    var r = -1
    if p.reads > 0 and diagonal:
        r = w.filled(p.reads, 1, 0.0)
    elif p.reads > 0:
        var value = w.rows_of(u, beside, others)
        var slope = w.rows_of(slopes, beside * gdim, others * gdim)
        r = w.stacked([value, slope])
    var values = List[Int]()
    inside.cut(p, w, values, [x, own, own_slopes, r, args], [gdim, p.n, p.n * gdim, p.reads, p.args],
               "the point's " + String(gdim) + " numbers, its " + String(p.n) + " components, their gradients, the " + String(p.reads)
               + " numbers it reads and the " + String(p.args) + " of args")
    var asked: List[Int] = [inside.source.answer]
    var found = w.inlined(p.given, inside.source, values, asked, inside.held_at)
    if p.writes != p.n:
        return w.laid(found[0], p.n, 1 + gdim)
    # f0 alone: nothing stands at the test function's gradient
    var alone = w.laid(found[0], 1, p.n)
    var none = w.filled(gdim, p.n, 0.0)
    var both = w.stacked([alone, none])
    return w.turned(both)


def _written(p: Participant, mut w: MolRecord, inside: _Inside, parts: _Parts, u: Int, r: Int, args: Int) raises -> Int:
    """What p writes at state u, a column; r -1: what it writes does not follow from it, and zeros stand for it."""
    if p.writes == 0:
        return u
    var reads = r
    if r < 0 and p.reads > 0:
        reads = w.filled(p.reads, 1, 0.0)
    var values = inside.fed(p, w, 0, 0, u, reads, args)
    if parts.apart:
        return inside.some(p, w, values, parts.writes, parts.write_counts)
    return w.rows_of(inside.answer(p, w, values), p.n, p.writes)


def _rate_of(p: Participant, mut w: MolRecord, inside: _Inside, parts: _Parts, u: Int, r: Int, args: Int) raises -> Int:
    """du/dt of p, a column."""
    var values = inside.fed(p, w, 0, 0, u, r, args)
    if parts.apart:
        return inside.some(p, w, values, parts.states, parts.state_counts)
    var made = inside.answer(p, w, values)
    return made if p.writes == 0 else w.rows_of(made, 0, p.n)
