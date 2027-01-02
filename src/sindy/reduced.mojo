# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A REDUCED MODEL AS A SAVED PROGRAM (lane S20, 2027-01-01): dmd.reduced_program, the record (usermodel/lower.mojo THE RECORD) of

    dz/dt = c + A z + H (z^2) + B u + P f(t, mean + V z)

which every solver, optimizer and session takes as it takes a program a session captured. In this family because its writer of records is
(sindy/program.mojo); the operators are made in dmd/reduced.mojo, whose order of the products z_i z_j, i >= j, is read here.

  inputs   t (1,); z (r,); with B, u (p,); with the operators as arguments, each that is given, c (r,), A (r r,), H (r r (r + 1) / 2,) and
           B (r p,), by rows; then f's own inputs behind its state
  answer   (r,)

f IS SET INSIDE, over the state mean + V z at all its m places, or, where it takes as many numbers as there are indices, at those places
alone: then no step of the model costs what the full one does. P takes f's numbers at the indices (without indices: at every place).

THE REQUEST: of array k its address at address k, its dtype word at int 10 k, its rank at 10 k + 1 and its extents from 10 k + 2 on (_A_*);
the path's address and its length. Host, once a call: a program is a structure, which its lowering reads there. No state."""
from autograd.program_literals import ProgramLiterals, program_literals_read
from core.device_lent import lent_home
from core.fn_f5_shared import F5IntPtr, f5_count, f5_ints, f5_lent, f5_lent_text, f5_shape_text
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from optimize.fn_shared import opt_objective_record
from sindy.admit import shape_of, there
from sindy.program import _ADD, _MATMUL, _MUL, _RESHAPE, _RESHAPE_N, _Reader, _Record, _TRANSPOSE, _copied, shaped_as
from usermodel.lower import UmRecord, um_record_asked
from usermodel.record_save import um_record_answer

comptime SINDY_REDUCED_ABI = "mojolearn.sindy.reduced.v1"
comptime SINDY_REDUCED_PROGRAM = 0
comptime SINDY_REDUCED_OPERATION_COUNT = 1
comptime SINDY_REDUCED_OPERATIONS = "0 reduced_program -"
comptime SINDY_REDUCED_ADDRESSES = 9
comptime SINDY_REDUCED_INTS = 83
comptime SINDY_REDUCED_FLOATS = 1

comptime _A_C = 0
comptime _A_A = 1
comptime _A_H = 2
comptime _A_B = 3
comptime _A_BASIS = 4
comptime _A_MEAN = 5
comptime _A_INDICES = 6
comptime _A_PROJECTOR = 7
comptime _T_PATH = 8
comptime _I_PATH = 80
comptime _I_PROGRAM = 81
comptime _I_AS_ARGS = 82

comptime _WHERE = "mojolearn.dmd.reduced_program"

# the record's operations that sindy/program.mojo does not write (usermodel/lower.mojo _OPS_*)
comptime _CONCAT = 39
comptime _NARROW = 40


def _refused(words: String) -> Error:
    return Error("ValueError: " + String(_WHERE) + ": " + words)


def _numbers(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[Float32]:
    """Array k on the host."""
    var count = f5_count(shape_of(q, k))
    if there(a, q, k):
        return lent_home(a[unsafe_offset=k], count)
    return f5_lent[DType.float32](a[unsafe_offset=k], count)


def _turned(values: List[Float32], rows: Int, cols: Int) -> List[Float32]:
    """A rows x cols matrix turned, by rows."""
    var made = List[Float32](capacity=rows * cols)
    for j in range(cols):  # admission: a model's numbers, once a call
        for i in range(rows):  # as above
            made.append(values[i * cols + j])
    return made^


struct _Model(Movable):
    """The operators of a call: of each, whether it is given and its columns; the modes."""
    var given: List[Bool]
    var width: List[Int]
    var r: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr) raises:
        var names: List[String] = ["c", "A", "H", "B", "basis"]
        self.given = List[Bool]()
        self.width = List[Int]()
        self.r = -1
        for k in range(len(names)):  # small-loop(the operators and the basis)
            var some = a[unsafe_offset=k] != 0
            if k < 4:
                self.given.append(some)
                self.width.append(0)
            if not some:
                continue
            var shape = shape_of(q, k)
            if (len(shape) != (1 if k == 0 else 2)) or f5_count(shape) < 1:
                raise _refused(names[k] + " has shape " + f5_shape_text(shape) + ": "
                               + (String("it is a number a mode, (r,)") if k == 0 else String("it is a matrix")))
            var modes = shape[1] if k == _A_BASIS else shape[0]
            if self.r >= 0 and modes != self.r:
                raise _refused(names[k] + " has shape " + f5_shape_text(shape) + ", which is not of a model of " + String(self.r) + " modes")
            self.r = modes
            if k < 4:
                self.width[k] = 1 if k == 0 else shape[1]
        if self.r < 0:
            raise _refused("give an operator, c, A, H or B, or program and basis")
        if self.given[_A_A] and self.width[_A_A] != self.r:
            raise _refused("A is a square matrix, got " + String(self.width[_A_A]) + " columns for " + String(self.r) + " modes")
        if self.given[_A_H] and self.width[_A_H] != self.pairs():
            raise _refused("H has a column for each product z_i z_j with i >= j, " + String(self.pairs()) + " for " + String(self.r)
                           + " modes, got " + String(self.width[_A_H]))

    def pairs(self) -> Int:
        return self.r * (self.r + 1) // 2


def _plus(mut w: _Record, total: Int, some: Bool, part: Int) -> Int:
    return w.node(_ADD, [total, part], List[Int]()) if some else part


def _products(mut w: _Record, z: Int, r: Int) -> Int:
    """The row of the products z_i z_j, i >= j, of the row z: of each mode i the numbers 0 .. i times number i, one behind another. A slice of a
    row is the row's own words, so an evaluation does these products, each once, and no other arithmetic."""
    var rows = List[Int](capacity=r)
    for i in range(r):  # small-loop(the modes)
        var before = w.node(_NARROW, [z], [1, 0, 2, 0, i + 1, 1])
        var own = w.node(_NARROW, [z], [1, 0, 2, i, 1, 1])
        rows.append(w.node(_MUL, [before, own], List[Int]()))
    return rows[0] if r == 1 else w.node(_CONCAT, rows, [1])


struct _Sampled(Movable):
    """The caller's program in the model: its record's words, its state's places, and what its answer is multiplied by."""
    var shapes: List[List[Int]]
    var reader: _Reader
    var version: Int
    var state: List[Float32]     # V turned (r, n), n the numbers of f's state
    var mean: List[Float32]      # (n,); none: 0
    var onto: List[Float32]      # (f's numbers, r): P turned
    var n: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, record: UmRecord, r: Int) raises:
        var asked = um_record_asked(record.ints, record.what)
        if asked.asks:
            raise Error("NotImplementedError: " + String(_WHERE) + ": program calls a function of the library, which a reduced model is not "
                        + "written around: write it from the operations of mojolearn.ops")
        if a[unsafe_offset=_A_BASIS] == 0:
            raise _refused("program is given, so basis is needed: the program's state is mean + basis z")
        self.shapes = List[List[Int]]()
        self.reader = _Reader()
        self.version = self.reader.take(record.ints)
        var inputs = self.reader.take(record.ints)
        for _ in range(inputs):  # small-loop(the program's inputs)
            self.shapes.append(self.reader.shape(record.ints))
        if inputs < 2 or asked.inputs[0] != 1:
            raise _refused("program takes the time, one number, and then the state")
        self.n = asked.inputs[1]
        var m = shape_of(q, _A_BASIS)[0]
        var places = List[Int]()
        if a[unsafe_offset=_A_INDICES] != 0:
            var shape = shape_of(q, _A_INDICES)
            if len(shape) != 1 or shape[0] < 1:
                raise _refused("indices is (points,), as deim answers them, got shape " + f5_shape_text(shape))
            var given = f5_lent[DType.int64](a[unsafe_offset=_A_INDICES], shape[0])
            for k in range(len(given)):  # small-loop(the points, one a mode of the nonlinear term)
                if given[k] < 0 or Int(given[k]) >= m:
                    raise Error("IndexError: " + String(_WHERE) + ": indices holds numbers from 0 to " + String(m - 1))
                places.append(Int(given[k]))
        var some = len(places)
        var sampled = some > 0 and self.n == some and some != m
        if not sampled and self.n != m:
            raise _refused("program's state has " + String(self.n) + " numbers: it has basis' " + String(m) + " rows"
                           + (String(", or the ") + String(some) + " of indices" if some > 0 else String("")))
        if asked.outputs != self.n:
            raise _refused("program answers " + String(asked.outputs) + " numbers for a state of " + String(self.n))
        # the state's rows of V and of the mean
        var basis = _numbers(a, q, _A_BASIS)
        self.state = List[Float32](length=r * self.n, fill=Float32(0))
        for i in range(self.n):  # admission: a model's numbers, once a call
            var row = places[i] if sampled else i
            for j in range(r):  # small-loop(the modes)
                self.state[j * self.n + i] = basis[row * r + j]
        self.mean = List[Float32]()
        if a[unsafe_offset=_A_MEAN] != 0:
            var shape = shape_of(q, _A_MEAN)
            if len(shape) != 1 or shape[0] != m:
                raise _refused("mean has shape " + f5_shape_text(shape) + ": it is one state, (" + String(m) + ",)")
            var whole = _numbers(a, q, _A_MEAN)
            for i in range(self.n):  # admission: as above
                self.mean.append(whole[places[i] if sampled else i])
        # P, a row a mode; without one the basis turned, Galerkin's own
        var columns = some if some > 0 else m
        var onto: List[Float32]
        if a[unsafe_offset=_A_PROJECTOR] != 0:
            var shape = shape_of(q, _A_PROJECTOR)
            if len(shape) != 2 or shape[0] != r or shape[1] != columns:
                raise _refused("projector has shape " + f5_shape_text(shape) + ": it is (" + String(r) + ", " + String(columns) + ")")
            onto = _turned(_numbers(a, q, _A_PROJECTOR), r, columns)
        elif some > 0:
            raise _refused("indices are given, so projector is needed: pod_project(interpolator, basis) of deim's answer")
        else:
            onto = basis^
        if some == 0 or sampled:
            self.onto = onto^
            return
        self.onto = List[Float32](length=self.n * r, fill=Float32(0))
        for k in range(some):  # small-loop(the points)
            for j in range(r):  # small-loop(the modes)
                self.onto[places[k] * r + j] += onto[k * r + j]

    def set_in(mut self, mut w: _Record, record: UmRecord, z: Int, r: Int, first: Int) raises -> Int:
        """P f(t, mean + V z) as a row; f's inputs behind its state are the record's from `first` on."""
        var none = List[Int]()
        var turned = w.constant(r, self.n, self.state.copy())
        var state = w.node(_MATMUL, [z, turned], none)
        if len(self.mean) > 0:
            var still = w.constant(1, self.n, self.mean.copy())
            state = w.node(_ADD, [state, still], none)
        var given = List[Int]()
        given.append(shaped_as(w, 0, self.shapes[0]))
        given.append(shaped_as(w, state, self.shapes[1]))
        for k in range(2, len(self.shapes)):  # small-loop(the program's other inputs)
            given.append(shaped_as(w, first + k - 2, self.shapes[k]))
        var answered = _copied(w, record, self.reader, self.version, len(self.shapes), given)
        var row = w.node(_RESHAPE, [answered], [1, self.n])
        var onto = w.constant(self.n, r, self.onto.copy())
        return w.node(_MATMUL, [row, onto], none)


def _written(a: F5IntPtr, q: F5IntPtr) raises -> UmRecord:
    """The record of a call (module note)."""
    var at = _Model(a, q)
    var r = at.r
    var as_args = q[unsafe_offset=_I_AS_ARGS] != 0
    var none = List[Int]()
    var given = List[UmRecord]()
    var sampled = List[_Sampled]()
    var handle = q[unsafe_offset=_I_PROGRAM]
    if handle != 0:
        given.append(opt_objective_record(handle, String(_WHERE), "program must be a mojolearn.optimize.UserObjective"))
        sampled.append(_Sampled(a, q, given[0], r))
    elif a[unsafe_offset=_A_BASIS] != 0 or a[unsafe_offset=_A_MEAN] != 0 or a[unsafe_offset=_A_INDICES] != 0 or a[unsafe_offset=_A_PROJECTOR] != 0:
        raise _refused("basis, mean, indices and projector are what program's term is made with, and no program is given")
    var w = _Record()
    w.inputs.append(1)
    w.inputs.append(r)
    var u_at = len(w.inputs)
    if at.given[_A_B]:
        w.inputs.append(at.width[_A_B])
    var args_at = List[Int](length=4, fill=-1)
    if as_args:
        for k in range(4):  # small-loop(the operators)
            if at.given[k]:
                args_at[k] = len(w.inputs)
                w.inputs.append(r * at.width[k])
    var others_at = len(w.inputs)
    if handle != 0:
        for k in range(2, len(sampled[0].shapes)):  # small-loop(the program's other inputs)
            w.inputs.append(f5_count(sampled[0].shapes[k]))
    # every input is named: the nodes
    var z = w.node(_RESHAPE, [1], [1, r])
    var total = 0
    var some = False
    for k in range(4):  # small-loop(the operators)
        if not at.given[k]:
            continue
        var width = at.width[k]
        var turned: Int  # the operator turned, (width, r)
        if as_args:
            if k == _A_C:
                turned = w.node(_RESHAPE, [args_at[k]], [1, r])
            else:
                var laid = w.node(_RESHAPE, [args_at[k]], [r, width])
                turned = w.node(_TRANSPOSE, [laid], none)
        else:
            turned = w.constant(width, r, _turned(_numbers(a, q, k), r, width))
        var part = turned
        if k == _A_A:
            part = w.node(_MATMUL, [z, turned], none)
        elif k == _A_H:
            var products = _products(w, z, r)
            part = w.node(_MATMUL, [products, turned], none)
        elif k == _A_B:
            var row = w.node(_RESHAPE, [u_at], [1, width])
            part = w.node(_MATMUL, [row, turned], none)
        total = _plus(w, total, some, part)
        some = True
    if handle != 0:
        var part = sampled[0].set_in(w, given[0], z, r, others_at)
        total = _plus(w, total, some, part)
    var answer = w.node(_RESHAPE_N, [total], [0, r])
    var record = w.finished(answer, r, "mojolearn.dmd: the reduced model's program")
    if handle != 0:
        # the numbers of f that float32 rounded (its floats are the record's only ones, in their own order)
        _ = sampled[0].reader.shape(given[0].ints)
        # (f's constants stand behind this record's own: theirs are left out)
        var numbers = program_literals_read(given[0].ints, sampled[0].reader.at, given[0].floats, len(given[0].params),
                                            "ValueError: " + given[0].what).of_floats()
        if len(numbers.at) == 0:
            numbers = given[0].given.of_floats()
        numbers.put(record.ints)
    return record^


def sindy_reduced_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                           sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sindy.reduced.v1" (module note)."""
    try:
        if na != SINDY_REDUCED_ADDRESSES or np != SINDY_REDUCED_INTS or nf != SINDY_REDUCED_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn sindy reduced entry: the request layout differs")
        if operation != SINDY_REDUCED_PROGRAM:
            raise Error("RuntimeError: mojolearn sindy reduced entry: unknown operation " + String(operation))
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var record = _written(a, q)
        var wide = ProgramLiterals()
        _ = record.lowered(List[Int](), wide)  # (refused here, where it is made, in the lowering's words)
        um_record_answer(f5_lent_text(a[unsafe_offset=_T_PATH], q[unsafe_offset=_I_PATH]), record, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
