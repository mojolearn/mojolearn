# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC OF STATE-SPACE SYSTEMS (lane w813, 2026-12-24; scipy.signal 1.18.1, _ltisys.py StateSpace.__mul__,
__add__, __neg__, __sub__ and __truediv__), operations 13 .. 17 of the table "mojolearn.signal.systems.v1"
(signal/systems_fn_entry.mojo):

  13 system_series    H1 H2: first H2, then H1: A = [[A1, B1 C2], [0, A2]], B = [B1 D2; B2], C = [C1, D1 C2], D = D1 D2
  14 system_parallel  H1 + H2, or H1 - H2: A = diag(A1, A2), B = [B1; B2], C = [C1, +-C2], D = D1 +- D2
  15 system_scale     H K (B K, D K), K H (K C, K D) or H / k
  16 system_offset    H + K, H - K or K - H, K of D's shape
  17 system_negated   -H: -C, -D

REQUEST: the system at the table's A, B, C, D, dt (addresses 5 .. 9); the other one's at 0 .. 4, or K at 0; word 119 which
form. The matrices' products, sums and scalings are the steps of signal/system_cells.mojo over one run of float64 words, on the
host's cores with the other changes of form or, of arrays that lie on the device (THERE, lane w1281), there, where the answers
stay; every product pinned. CARE: once per call. No state."""
from core.d64_words import dw
from core.fn_entry_kit import FN_F64, FnArray, FnIntPtr, FnResult, fn_array
from core.fn_words import fn_word_int
from core.matrix_shape_text import matrix_shape_text as _shape
from signal.design_cells import StepArgs
from signal.filter_forms import matrix_shaped, states_shaped
from signal.form_cells import FORM_HEAD
from signal.form_run import FORM_WORDS, FormRun
from signal.system_cells import SC_BLOCK, SC_BY
from signal.system_run import copied, line_given, one_number, plus, scaled, times

comptime SA_SERIES = 13
comptime SA_PARALLEL = 14
comptime SA_SCALE = 15
comptime SA_OFFSET = 16
comptime SA_NEGATED = 17
comptime SA_LAST = 17
comptime _FORM = 119


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, 99 + k)


@fieldwise_init
struct _States(ImplicitlyCopyable, Movable):
    """A system's sizes, and its four matrices' place in the run, one after another."""
    var n: Int
    var inputs: Int
    var outputs: Int
    var at: Int

    def words(self) -> Int:
        return (self.n + self.outputs) * (self.n + self.inputs)

    def b(self) -> Int:
        return self.at + self.n * self.n

    def c(self) -> Int:
        return self.b() + self.n * self.inputs

    def d(self) -> Int:
        return self.c() + self.outputs * self.n


def _sized(a: FnIntPtr, q: FnIntPtr, first: Int, at: Int) raises -> _States:
    """The system whose A is array `first`, to lie at the word `at`."""
    if a[unsafe_offset=first] == 0:
        raise Error("TypeError: mojolearn.signal: no system: give A, B, C and D" + (" of both" if first == 0 else ""))
    var n = 0
    var inputs = 0
    var outputs = 0
    states_shaped(_array(a, q, first), _array(a, q, first + 1), _array(a, q, first + 2), _array(a, q, first + 3), n, inputs,
                  outputs)
    return _States(n, inputs, outputs, at)


def _laid[THERE: Bool](mut t: FormRun[THERE], s: _States, a: FnIntPtr, q: FnIntPtr, first: Int) raises:
    var places: List[Int] = [s.at, s.b(), s.c(), s.d()]
    for k in range(4):  # small-loop(the four matrices)
        t.numbers(places[k], _array(a, q, first + k))


def _step(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> Float64:
    """dt: 0 for a continuous system."""
    var x = _array(a, q, k)
    return one_number(x) if line_given(x, String("dt")) > 0 else 0.0


def _place[THERE: Bool](mut t: FormRun[THERE], dst: Int, width: Int, row: Int, col: Int, block: Int, rows: Int, cols: Int,
                        sign: Float64) raises:
    """The matrix at `block` (rows x cols), or its negative, into the one of `width` columns at `dst`, from (row, col) on."""
    t.run.run[SC_BLOCK](rows * cols, rows * cols, StepArgs(block, cols, dst + row * width + col, width, d0=dw(sign)))


def _answered[THERE: Bool](mut t: FormRun[THERE], s: _States) raises -> FnResult:
    var names: List[String] = ["A", "B", "C", "D"]
    var made = FnResult(names^, List[Int](length=4, fill=FN_F64))
    t.answer(made, 0, s.at, [s.n, s.n], FORM_WORDS)
    t.answer(made, 1, s.b(), [s.n, s.inputs], FORM_WORDS)
    t.answer(made, 2, s.c(), [s.outputs, s.n], FORM_WORDS)
    t.answer(made, 3, s.d(), [s.outputs, s.inputs], FORM_WORDS)
    t.give(made)
    return made^


def _joined[THERE: Bool](a: FnIntPtr, q: FnIntPtr, series: Bool, sign: Float64) raises -> FnResult:
    """13 and 14: the system s and the other one, t, in one."""
    var s = _sized(a, q, 5, FORM_HEAD)
    var t = _sized(a, q, 0, FORM_HEAD + s.words())
    if _step(a, q, 9) != _step(a, q, 4):
        raise Error("TypeError: Cannot " + ("multiply" if series else "add") + " systems with different `dt`.")
    if series and s.inputs != t.outputs:
        raise Error("ValueError: shapes " + _shape(s.n, s.inputs) + " and " + _shape(t.outputs, t.n) + " not aligned: "
                    + String(s.inputs) + " (dim 1) != " + String(t.outputs) + " (dim 0)")
    if not series and (s.inputs != t.inputs or s.outputs != t.outputs):
        raise Error("ValueError: Cannot add systems with incompatible dimensions (" + _shape(s.outputs, s.inputs) + " and "
                    + _shape(t.outputs, t.inputs) + ")")
    var n = s.n + t.n
    var made = _States(n, t.inputs, s.outputs, t.at + t.words())
    var product = made.at + made.words()  # (one of the two systems' matrices at a time)
    var run = FormRun[THERE](product + (s.n + s.outputs) * (t.n + t.inputs), 1)
    _laid(run, s, a, q, 5)
    _laid(run, t, a, q, 0)
    run.run.clear(made.at, made.words())
    _place(run, made.at, n, 0, 0, s.at, s.n, s.n, 1.0)
    _place(run, made.at, n, s.n, s.n, t.at, t.n, t.n, 1.0)
    _place(run, made.b(), t.inputs, s.n, 0, t.b(), t.n, t.inputs, 1.0)
    _place(run, made.c(), n, 0, 0, s.c(), s.outputs, s.n, 1.0)
    if series:
        times(run, s.b(), t.c(), product, s.n, s.inputs, t.n)
        _place(run, made.at, n, 0, s.n, product, s.n, t.n, 1.0)
        times(run, s.b(), t.d(), product, s.n, s.inputs, t.inputs)
        _place(run, made.b(), t.inputs, 0, 0, product, s.n, t.inputs, 1.0)
        times(run, s.d(), t.c(), product, s.outputs, s.inputs, t.n)
        _place(run, made.c(), n, 0, s.n, product, s.outputs, t.n, 1.0)
        times(run, s.d(), t.d(), made.d(), s.outputs, s.inputs, t.inputs)
        return _answered(run, made)
    _place(run, made.b(), t.inputs, 0, 0, s.b(), s.n, s.inputs, 1.0)
    _place(run, made.c(), n, 0, s.n, t.c(), t.outputs, t.n, sign)
    plus(run, s.d(), t.d(), made.d(), s.outputs * s.inputs, sign)
    return _answered(run, made)


def _weighed[THERE: Bool](a: FnIntPtr, q: FnIntPtr, form: Int) raises -> FnResult:
    """15: s K (form 0), K s (1) or s / k (2)."""
    var s = _sized(a, q, 5, FORM_HEAD)
    var x = _array(a, q, 0)
    var rows = 0
    var cols = 0
    matrix_shaped(x, String("K"), rows, cols)
    if x.rank() < 2 and rows * cols == 1:  # a number, or the array of one that stands for it in a language without 0-d ones
        var at_k = s.at + s.words()
        var run = FormRun[THERE](at_k + 1, 1)
        _laid(run, s, a, q, 5)
        run.numbers(at_k, x)
        var over = 1 if form == 2 else 0
        var one = s.c() if form == 1 else s.b()
        var count = s.outputs * s.n if form == 1 else s.n * s.inputs
        run.run.run[SC_BY](count, count, StepArgs(one, one, at_k, over))
        run.run.run[SC_BY](s.outputs * s.inputs, s.outputs * s.inputs, StepArgs(s.d(), s.d(), at_k, over))
        return _answered(run, s)
    if form == 2:
        raise Error("ValueError: Cannot divide StateSpace by non-scalar numpy arrays")
    if x.rank() != 2 or (rows != s.inputs if form == 0 else cols != s.outputs):
        raise Error("ValueError: mojolearn.signal.StateSpace: a matrix " + ("on the right must have a row for each of the "
                    + String(s.inputs) + " inputs" if form == 0 else "on the left must have a column for each of the "
                    + String(s.outputs) + " outputs") + ", got shape " + (_shape(rows, cols) if x.rank() == 2 else "("
                    + String(cols) + ",)"))
    var at_k = s.at + s.words()
    var made = _States(s.n, cols if form == 0 else s.inputs, s.outputs if form == 0 else rows, at_k + rows * cols)
    var run = FormRun[THERE](made.at + made.words(), 1)
    _laid(run, s, a, q, 5)
    run.numbers(at_k, x)
    copied(run, s.at, made.at, s.n * s.n)
    if form == 0:
        times(run, s.b(), at_k, made.b(), s.n, s.inputs, cols)
        copied(run, s.c(), made.c(), s.outputs * s.n)
        times(run, s.d(), at_k, made.d(), s.outputs, s.inputs, cols)
    else:
        copied(run, s.b(), made.b(), s.n * s.inputs)
        times(run, at_k, s.c(), made.c(), rows, s.outputs, s.n)
        times(run, at_k, s.d(), made.d(), rows, s.outputs, s.inputs)
    return _answered(run, made)


def _moved[THERE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, form: Int) raises -> FnResult:
    """16 and 17: a gain added to D, and the output's sign changed."""
    var s = _sized(a, q, 5, FORM_HEAD)
    var rows = 0
    var cols = 0
    var x = _array(a, q, 0)
    if operation == SA_OFFSET:
        matrix_shaped(x, String("K"), rows, cols)
        if rows != s.outputs or cols != s.inputs:
            raise Error("ValueError: Cannot add systems with incompatible dimensions (" + _shape(s.outputs, s.inputs)
                        + " and " + _shape(rows, cols) + ")")
    var at_k = s.at + s.words()
    var run = FormRun[THERE](at_k + rows * cols, 1)
    _laid(run, s, a, q, 5)
    if operation == SA_NEGATED or form == 2:
        scaled(run, s.c(), s.c(), s.outputs * (s.n + s.inputs), -1.0)
    if operation == SA_OFFSET:
        run.numbers(at_k, x)
        plus(run, s.d(), at_k, s.d(), rows * cols, -1.0 if form == 1 else 1.0)
    return _answered(run, s)


def system_sum[THERE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Operations SA_SERIES .. SA_LAST (module note): A, B, C, D."""
    var form = fn_word_int(q, _FORM)
    if operation <= SA_PARALLEL:
        return _joined[THERE](a, q, operation == SA_SERIES, -1.0 if form == 1 else 1.0)
    if operation == SA_SCALE:
        return _weighed[THERE](a, q, form)
    return _moved[THERE](operation, a, q, form)
