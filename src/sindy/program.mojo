# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN IDENTIFIED MODEL AS A SAVED PROGRAM: the record (usermodel/lower.mojo THE RECORD) of f(t, y[, u][, coefficients]) = the library's features at
(y, u) times the coefficients, which every solver, optimizer and session takes as it takes a program a session captured. Host, once a
call, over a library's features; no state.

  inputs   t (1,); y (states,); with controls either u (controls,) or, u linear in time, its value, its slope and the time of that
           value (controls,), (controls,), (1,); and the coefficients (targets features,), a target after another, unless they are numbers of
           the program
  answer   (targets,)

The features are made side by side, not one by one: with z the row (1, inputs), the k-th factor of every feature is z times a matrix of 0
and 1 (a feature without one gets a 1), through its function where it has one, and the features are the products of these rows. So a
polynomial of degree 3 is three products of matrices whatever the count of its features."""
from autograd.program_literals import ProgramLiterals
from core.native_json_value import json_float_text
from sindy.library import SindyFeature, SindyLibrary, SindyProgram
from sindy.words import FA_POWER, FA_PROGRAM, FA_UNARY
from training.checkpoint import CKPT_SECTION_PROGRAM, Checkpoint, save_checkpoint
from usermodel.lower import UmRecord
from usermodel.words import (
    UO_ABS, UO_COS, UO_ERF, UO_EXP, UO_LOG, UO_RECIP, UO_RELU, UO_SIGMOID, UO_SIN, UO_SOFTPLUS, UO_SQRT, UO_TANH,
)

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _TRANSPOSE = 13
comptime _RESHAPE = 14
comptime _RESHAPE_N = 33

#: how a program takes the controls
comptime CONTROL_NONE = 0
comptime CONTROL_HELD = 1
comptime CONTROL_LINEAR = 2


def _operation(unary: Int) raises -> Int:
    """The record's code of a unary operation of an evaluation."""
    var ours: List[Int] = [UO_EXP, UO_LOG, UO_SQRT, UO_SIGMOID, UO_TANH, UO_SOFTPLUS, UO_ABS, UO_SIN, UO_COS, UO_RECIP, UO_RELU, UO_ERF]
    var record: List[Int] = [9, 10, 11, 7, 8, 50, 57, 61, 62, 64, 6, 48]
    for k in range(len(ours)):  # small-loop(the few operations)
        if ours[k] == unary:
            return record[k]
    raise Error("RuntimeError: mojolearn.sindy: a damaged library")


struct _Record(Movable):
    """A record being written. A reference r >= 0 names input r or node r - inputs, r < 0 constant -r - 1."""

    var inputs: List[Int]      # the inputs' counts, a line each
    var shapes: List[Int64]    # the constants' shapes
    var constants: Int
    var numbers: List[Float32]
    var nodes: List[Int64]
    var floats: List[Float32]
    var count: Int

    def __init__(out self):
        self.inputs = List[Int]()
        self.shapes = List[Int64]()
        self.constants = 0
        self.numbers = List[Float32]()
        self.nodes = List[Int64]()
        self.floats = List[Float32]()
        self.count = 0

    def node(mut self, code: Int, refs: List[Int], ints: List[Int]) -> Int:
        """One more operation; its reference. (Every input is named before the first.)"""
        self.nodes.append(Int64(code))
        self.nodes.append(Int64(len(refs)))
        for k in range(len(refs)):  # small-loop(a node's operands)
            self.nodes.append(Int64(refs[k]))
        self.nodes.append(Int64(len(ints)))
        for k in range(len(ints)):  # small-loop(its whole numbers)
            self.nodes.append(Int64(ints[k]))
        self.nodes.append(Int64(0))
        self.count += 1
        return len(self.inputs) + self.count - 1

    def constant(mut self, rows: Int, cols: Int, var values: List[Float32]) -> Int:
        """A matrix of numbers, row by row; its reference."""
        self.shapes.append(Int64(2))
        self.shapes.append(Int64(rows))
        self.shapes.append(Int64(cols))
        self.numbers.extend(values^)
        self.constants += 1
        return -self.constants

    def finished(self, answer: Int, count: Int, var what: String) -> UmRecord:
        """The record, whose one answer is `count` numbers."""
        var ints: List[Int64] = [Int64(1), Int64(len(self.inputs))]
        for k in range(len(self.inputs)):  # small-loop(the inputs)
            ints.append(Int64(1))
            ints.append(Int64(self.inputs[k]))
        ints.append(Int64(self.constants))
        ints.extend(self.shapes.copy())
        ints.append(Int64(self.count))
        ints.extend(self.nodes.copy())
        ints.append(Int64(1))
        ints.append(Int64(answer))
        ints.append(Int64(1))
        ints.append(Int64(count))
        return UmRecord(ints^, self.floats.copy(), self.numbers.copy(), ProgramLiterals(), what^)


struct _Reader(Movable):
    """A program's whole numbers, read in order (they were lowered when the library was made, so they are whole)."""

    var at: Int

    def __init__(out self):
        self.at = 0

    def take(mut self, ints: List[Int64]) raises -> Int:
        if self.at >= len(ints):
            raise Error("RuntimeError: mojolearn.sindy: a damaged library")
        self.at += 1
        return Int(ints[self.at - 1])

    def shape(mut self, ints: List[Int64]) raises -> List[Int]:
        var rank = self.take(ints)
        var dims = List[Int](capacity=rank)
        for _ in range(rank):  # small-loop(at most two axes)
            dims.append(self.take(ints))
        return dims^


def _product_of(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(at most two axes)
        n *= dims[k]
    return n


def _within(mut w: _Record, one: SindyProgram, z: Int, columns: Int) raises -> Int:
    """A library's program inside the record: its nodes over the chosen inputs of the row z (1, columns); its answer as a row."""
    ref ints = one.record.ints
    var r = _Reader()
    var version = r.take(ints)
    var inputs = r.take(ints)
    var given = List[Int]()  # what stands for its inputs, then for its nodes
    var placed = 0
    for _ in range(inputs):  # small-loop(its inputs)
        var dims = r.shape(ints)
        var many = _product_of(dims)
        var cut = List[Float32](length=columns * many, fill=Float32(0))
        for e in range(many):  # small-loop(an input's numbers)
            cut[one.inputs[placed + e] * many + e] = Float32(1)
        placed += many
        var lay = w.constant(columns, many, cut^)
        var row = w.node(_MATMUL, [z, lay], List[Int]())
        if len(dims) == 2:
            given.append(w.node(_RESHAPE, [row], [dims[0], dims[1]]))
        else:
            given.append(w.node(_RESHAPE_N, [row], [0, many]))
    var answered = _copied(w, one.record, r, version, inputs, given)
    return w.node(_RESHAPE, [answered], [1, one.count])


def _copied(mut w: _Record, record: UmRecord, mut r: _Reader, version: Int, inputs: Int, mut given: List[Int]) raises -> Int:
    """A program's constants and nodes written into the record behind what stands there: `given` names what stands for each of its inputs, and its
    nodes come behind them; `r` has read its inputs. The reference of its one answer."""
    ref ints = record.ints
    if version != 1:
        for _ in range(inputs):  # small-loop(their kinds)
            _ = r.take(ints)
    var constants = r.take(ints)
    var before = w.constants
    var total = 0
    for _ in range(constants):  # small-loop(its numbers)
        var dims = r.shape(ints)
        w.shapes.append(Int64(len(dims)))
        for e in range(len(dims)):  # small-loop(at most two axes)
            w.shapes.append(Int64(dims[e]))
        total += _product_of(dims)
    w.constants += constants
    for k in range(total):  # admission: the program's numbers
        w.numbers.append(record.params[k])
    if version == 3:
        for _ in range(constants):  # small-loop(their kinds)
            _ = r.take(ints)
    var nodes = r.take(ints)
    var float_at = 0
    for _ in range(nodes):  # driver-loop: over the program's nodes
        w.nodes.append(Int64(r.take(ints)))
        var many = r.take(ints)
        w.nodes.append(Int64(many))
        for _ in range(many):  # small-loop(a node's operands)
            var one_ref = r.take(ints)
            w.nodes.append(Int64(given[one_ref] if one_ref >= 0 else one_ref - before))
        many = r.take(ints)
        w.nodes.append(Int64(many))
        for _ in range(many):  # small-loop(its whole numbers)
            w.nodes.append(Int64(r.take(ints)))
        many = r.take(ints)
        w.nodes.append(Int64(many))
        for e in range(many):  # small-loop(its float arguments)
            w.floats.append(record.floats[float_at + e])
        float_at += many
        w.count += 1
        given.append(len(w.inputs) + w.count - 1)
    _ = r.take(ints)  # (one answer)
    var answer = r.take(ints)
    return given[answer] if answer >= 0 else answer - before


def _kinds(lib: SindyLibrary, k: Int, mut factors: List[Int], mut inputs: List[Int], mut numbers: List[Float64]) raises -> List[Int]:
    """The k-th factor of every feature, a power e counting as e factors: what makes it (0 the input itself, a function's FA_UNARY + operation, a
    program's -1 - its number, or -999 for none), its input or its place in the program's answer, its number. Answers the kinds met, each once."""
    var met = List[Int]()
    factors.clear()
    inputs.clear()
    numbers.clear()
    for f in range(len(lib.features)):  # driver-loop: over the features
        var left = k
        var kind = -999
        var which = 0
        var number = 1.0
        for e in range(len(lib.features[f].factors)):  # small-loop(a feature's factors)
            var one = lib.features[f].factors[e]
            var many = one.whole if one.code == FA_POWER else 1
            if left >= many:
                left -= many
                continue
            which = one.input
            if one.code == FA_POWER:
                kind = 0
            elif one.code == FA_PROGRAM:
                for s in range(len(lib.programs)):  # small-loop(the programs)
                    if one.whole >= lib.programs[s].first and one.whole < lib.programs[s].first + lib.programs[s].count:
                        kind = -1 - s
                        which = one.whole - lib.programs[s].first
            else:
                kind = one.code
                number = one.number
            break
        factors.append(kind)
        inputs.append(which)
        numbers.append(number)
        var known = kind == -999
        for e in range(len(met)):  # small-loop(the kinds)
            known = known or met[e] == kind
        if not known:
            met.append(kind)
    return met^


def model_record(lib: SindyLibrary, coefficients: List[Float32], targets: Int, control: Int) raises -> UmRecord:
    """The record of the model (module note). `coefficients`: targets rows of numbers of the program, or none, an input then."""
    var p = len(lib.features)
    var states = lib.states
    var controls = lib.controls
    var columns = states + controls
    var none = List[Int]()
    var w = _Record()
    w.inputs.append(1)
    w.inputs.append(states)
    if control != CONTROL_NONE:
        w.inputs.append(controls)
        if control == CONTROL_LINEAR:
            w.inputs.append(controls)
            w.inputs.append(1)
    var given_at = len(w.inputs)
    if len(coefficients) == 0:
        w.inputs.append(targets * p)
    var z = w.node(_RESHAPE, [1], [1, states])
    if control != CONTROL_NONE:
        var cut = List[Float32](length=states * columns, fill=Float32(0))
        for j in range(states):  # small-loop(the state)
            cut[j * columns + j] = Float32(1)
        var behind = List[Float32](length=controls * columns, fill=Float32(0))
        for j in range(controls):  # small-loop(the controls)
            behind[j * columns + states + j] = Float32(1)
        var held = w.node(_RESHAPE, [2], [1, controls])
        if control == CONTROL_LINEAR:
            var since = w.node(_SUB, [0, 4], none)
            var slope = w.node(_RESHAPE, [3], [1, controls])
            var along = w.node(_MUL, [slope, since], none)
            held = w.node(_ADD, [held, along], none)
        var state_lay = w.constant(states, columns, cut^)
        var control_lay = w.constant(controls, columns, behind^)
        var first = w.node(_MATMUL, [z, state_lay], none)
        var second = w.node(_MATMUL, [held, control_lay], none)
        z = w.node(_ADD, [first, second], none)
    var made = List[Int]()  # each program's answer, a row, made where first asked
    for _ in range(len(lib.programs)):  # small-loop(the programs)
        made.append(-1)
    var asked = List[Bool](length=len(lib.programs), fill=False)
    var row = 0
    var some = False
    var factors = List[Int]()
    var inputs = List[Int]()
    var numbers = List[Float64]()
    var k = 0
    while True:  # driver-loop: over the places of a factor
        var met = _kinds(lib, k, factors, inputs, numbers)
        if len(met) == 0:
            break
        for e in range(len(met)):  # small-loop(what makes a factor)
            var kind = met[e]
            var source = z
            var width = columns
            if kind < 0:
                var s = -1 - kind
                if not asked[s]:
                    made[s] = _within(w, lib.programs[s], z, columns)
                    asked[s] = True
                source = made[s]
                width = lib.programs[s].count
            var cut = List[Float32](length=width * p, fill=Float32(0))
            var ones = List[Float32](length=p, fill=Float32(1))
            var mask = List[Float32](length=p, fill=Float32(0))
            var whole = True
            for f in range(p):  # driver-loop: over the features
                if factors[f] == kind:
                    cut[inputs[f] * p + f] = Float32(numbers[f])
                    ones[f] = Float32(0)
                    mask[f] = Float32(1)
                else:
                    whole = False
            var lay = w.constant(width, p, cut^)
            var part = w.node(_MATMUL, [source, lay], none)
            var rest = 0
            if not whole:  # (a feature without such a factor: its number is 1, before the function too, where every one is finite)
                rest = w.constant(1, p, ones^)
                part = w.node(_ADD, [part, rest], none)
            if kind > 0:
                part = w.node(_operation(kind - FA_UNARY), [part], none)
                if not whole:
                    var held = w.constant(1, p, mask^)
                    var masked = w.node(_MUL, [part, held], none)
                    part = w.node(_ADD, [masked, rest], none)
            row = w.node(_MUL, [row, part], none) if some else part
            some = True
        k += 1
    if not some:  # (every feature is 1)
        row = w.constant(1, p, List[Float32](length=p, fill=Float32(1)))
    var turned: Int
    if len(coefficients) == 0:
        var laid = w.node(_RESHAPE, [given_at], [targets, p])
        turned = w.node(_TRANSPOSE, [laid], none)
    else:
        var values = List[Float32](capacity=targets * p)
        for f in range(p):  # driver-loop: over the features
            for j in range(targets):  # small-loop(the targets)
                values.append(coefficients[j * p + f])
        turned = w.constant(p, targets, values^)
    var product = w.node(_MATMUL, [row, turned], none)
    var answer = w.node(_RESHAPE_N, [product], [0, targets])
    return w.finished(answer, targets, "mojolearn.sindy: the model's program")


def without_zeros(mut lib: SindyLibrary, coefficients: List[Float32], targets: Int) -> List[Float32]:
    """`lib` with the features alone that some equation has (at least one), and their coefficients."""
    var p = len(lib.features)
    var kept = List[Int]()
    for f in range(p):  # driver-loop: over the features
        var some = False
        for j in range(targets):  # small-loop(the targets)
            some = some or coefficients[j * p + f] != 0.0
        if some or (f == p - 1 and len(kept) == 0):
            kept.append(f)
    var features = List[SindyFeature]()
    for e in range(len(kept)):  # driver-loop: over those left
        features.append(lib.features[kept[e]].copy())
    var values = List[Float32](capacity=targets * len(kept))
    for j in range(targets):  # small-loop(the targets)
        for e in range(len(kept)):  # driver-loop: over those left
            values.append(coefficients[j * p + kept[e]])
    lib.features = features^
    return values^


def save_record(path: String, record: UmRecord) raises:
    """The program as the file Program.save writes and Session.load_program reads (autograd/model_checkpoint.mojo): its constants the
    tensors p0, p1, .."""
    var ck = Checkpoint()
    ck.section_kind = CKPT_SECTION_PROGRAM
    ck.offsets.append(0)
    var r = _Reader()
    _ = r.take(record.ints)
    for _ in range(r.take(record.ints)):  # small-loop(the inputs)
        _ = r.shape(record.ints)
    var constants = r.take(record.ints)
    var total = 0
    for k in range(constants):  # small-loop(the constants)
        total += _product_of(r.shape(record.ints))
        ck.offsets.append(total)
        ck.names.append(String("p") + String(k))
        ck.buf_initialized.append(False)
    ck.param = record.params.copy()
    ck.m_state = List[Float32](length=total, fill=Float32(0))
    ck.v_state = List[Float32](length=total, fill=Float32(0))
    ck.ext_ints = record.ints.copy()
    ck.ext_floats = record.floats.copy()
    _ = save_checkpoint(path, ck)


def record_text(record: UmRecord) -> String:
    """The JSON of the three lists, as a node of a session holds a program by its words (optimize/rule_arguments.mojo)."""
    var text = String("[[")
    for k in range(len(record.ints)):  # driver-loop: over a small program's words
        text += (", " if k > 0 else "") + String(Int(record.ints[k]))
    text += "], ["
    for k in range(len(record.floats)):  # as above
        text += (", " if k > 0 else "") + json_float_text(Float64(record.floats[k]))
    text += "], ["
    for k in range(len(record.params)):  # as above
        text += (", " if k > 0 else "") + json_float_text(Float64(record.params[k]))
    return text + "]]"
