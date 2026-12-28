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
form. A system's own few numbers, float64 on the host with the other changes of form, every product pinned. CARE: once per
call. No state."""
from core.fn_entry_kit import FN_F64, FnArray, FnIntPtr, FnResult, fn_array
from core.fn_words import fn_word_int
from signal.filter_forms import StateForm, matrix_given, states_given
from signal.more_request import mo_numbers
from signal.result_put import put_f64
from signal.sig_math import m64

comptime SA_SERIES = 13
comptime SA_PARALLEL = 14
comptime SA_SCALE = 15
comptime SA_OFFSET = 16
comptime SA_NEGATED = 17
comptime SA_LAST = 17
comptime _FORM = 119


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, 99 + k)


def _states(a: FnIntPtr, q: FnIntPtr, first: Int) raises -> StateForm:
    """The system whose A is array `first`."""
    if a[unsafe_offset=first] == 0:
        raise Error("TypeError: mojolearn.signal: no system: give A, B, C and D" + (" of both" if first == 0 else ""))
    return states_given(_array(a, q, first), _array(a, q, first + 1), _array(a, q, first + 2), _array(a, q, first + 3))


def _step(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> Float64:
    """dt: 0 for a continuous system."""
    var given = mo_numbers(_array(a, q, k), String("dt"))
    return given[0] if len(given) > 0 else 0.0


def _shape(rows: Int, cols: Int) -> String:
    return "(" + String(rows) + ", " + String(cols) + ")"


def _times(x: List[Float64], y: List[Float64], rows: Int, inner: Int, cols: Int) -> List[Float64]:
    """x (rows x inner) times y (inner x cols)."""
    var made = List[Float64](length=rows * cols, fill=0.0)
    for i in range(rows):  # small-loop(a system's matrices)
        for j in range(cols):  # small-loop(likewise)
            var sum = Float64(0)
            for k in range(inner):  # small-loop(likewise)
                sum += m64(x[i * inner + k], y[k * cols + j])
            made[i * cols + j] = sum
    return made^


def _place(mut dst: List[Float64], width: Int, row: Int, col: Int, block: List[Float64], rows: Int, cols: Int, sign: Float64):
    """`block` (rows x cols), or its negative, into the matrix `dst` of `width` columns at (row, col)."""
    for i in range(rows):  # small-loop(a system's matrices)
        for j in range(cols):  # small-loop(likewise)
            dst[(row + i) * width + col + j] = sign * block[i * cols + j]


def _joined(s: StateForm, t: StateForm, series: Bool, sign: Float64) raises -> StateForm:
    """13 and 14: s and t in one."""
    if series and s.inputs != t.outputs:
        raise Error("ValueError: shapes " + _shape(s.n, s.inputs) + " and " + _shape(t.outputs, t.n) + " not aligned: "
                    + String(s.inputs) + " (dim 1) != " + String(t.outputs) + " (dim 0)")
    if not series and (s.inputs != t.inputs or s.outputs != t.outputs):
        raise Error("ValueError: Cannot add systems with incompatible dimensions (" + _shape(s.outputs, s.inputs) + " and "
                    + _shape(t.outputs, t.inputs) + ")")
    var n = s.n + t.n
    var made = StateForm(n, t.inputs, s.outputs)
    _place(made.a, n, 0, 0, s.a, s.n, s.n, 1.0)
    _place(made.a, n, s.n, s.n, t.a, t.n, t.n, 1.0)
    _place(made.b, t.inputs, s.n, 0, t.b, t.n, t.inputs, 1.0)
    _place(made.c, n, 0, 0, s.c, s.outputs, s.n, 1.0)
    if series:
        _place(made.a, n, 0, s.n, _times(s.b, t.c, s.n, s.inputs, t.n), s.n, t.n, 1.0)
        _place(made.b, t.inputs, 0, 0, _times(s.b, t.d, s.n, s.inputs, t.inputs), s.n, t.inputs, 1.0)
        _place(made.c, n, 0, s.n, _times(s.d, t.c, s.outputs, s.inputs, t.n), s.outputs, t.n, 1.0)
        made.d = _times(s.d, t.d, s.outputs, s.inputs, t.inputs)
        return made^
    _place(made.b, t.inputs, 0, 0, s.b, s.n, s.inputs, 1.0)
    _place(made.c, n, 0, s.n, t.c, t.outputs, t.n, sign)
    for i in range(len(made.d)):  # small-loop(a system's matrices)
        made.d[i] = s.d[i] + sign * t.d[i]
    return made^


def _by(values: List[Float64], k: Float64) -> List[Float64]:
    var made = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a system's matrices)
        made.append(m64(values[i], k))
    return made^


def _weighed(var s: StateForm, x: FnArray, form: Int) raises -> StateForm:
    """15: s K (form 0), K s (1) or s / k (2)."""
    var rows = 0
    var cols = 0
    var k = matrix_given(x, String("K"), rows, cols)
    if x.rank() < 2 and len(k) == 1:  # a number, or the array of one that stands for it in a language without 0-d ones
        var by = 1.0 / k[0] if form == 2 else k[0]
        if form == 1:
            s.c = _by(s.c, by)
        else:
            s.b = _by(s.b, by)
        s.d = _by(s.d, by)
        return s^
    if form == 2:
        raise Error("ValueError: Cannot divide StateSpace by non-scalar numpy arrays")
    if x.rank() != 2 or (rows != s.inputs if form == 0 else cols != s.outputs):
        raise Error("ValueError: mojolearn.signal.StateSpace: a matrix " + ("on the right must have a row for each of the "
                    + String(s.inputs) + " inputs" if form == 0 else "on the left must have a column for each of the "
                    + String(s.outputs) + " outputs") + ", got shape " + (_shape(rows, cols) if x.rank() == 2 else "("
                    + String(cols) + ",)"))
    if form == 0:
        s.b = _times(s.b, k, s.n, s.inputs, cols)
        s.d = _times(s.d, k, s.outputs, s.inputs, cols)
        s.inputs = cols
    else:
        s.c = _times(k, s.c, rows, s.outputs, s.n)
        s.d = _times(k, s.d, rows, s.outputs, s.inputs)
        s.outputs = rows
    return s^


def system_sum(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Operations SA_SERIES .. SA_LAST (module note): A, B, C, D."""
    var s = _states(a, q, 5)
    var form = fn_word_int(q, _FORM)
    if operation <= SA_PARALLEL:
        var t = _states(a, q, 0)
        if _step(a, q, 9) != _step(a, q, 4):
            raise Error("TypeError: Cannot " + ("multiply" if operation == SA_SERIES else "add")
                        + " systems with different `dt`.")
        var joined = _joined(s, t, operation == SA_SERIES, -1.0 if form == 1 else 1.0)
        swap(s, joined)
    elif operation == SA_SCALE:
        s = _weighed(s^, _array(a, q, 0), form)
    else:
        if operation == SA_NEGATED or form == 2:
            s.c = _by(s.c, -1.0)
            s.d = _by(s.d, -1.0)
        if operation == SA_OFFSET:
            var rows = 0
            var cols = 0
            var k = matrix_given(_array(a, q, 0), String("K"), rows, cols)
            if rows != s.outputs or cols != s.inputs:
                raise Error("ValueError: Cannot add systems with incompatible dimensions (" + _shape(s.outputs, s.inputs)
                            + " and " + _shape(rows, cols) + ")")
            for i in range(len(k)):  # small-loop(a system's matrices)
                s.d[i] += -k[i] if form == 1 else k[i]
    var names: List[String] = ["A", "B", "C", "D"]
    var made = FnResult(names^, List[Int](length=4, fill=FN_F64))
    put_f64(made, 0, s.a, [s.n, s.n])
    put_f64(made, 1, s.b, [s.n, s.inputs])
    put_f64(made, 2, s.c, [s.outputs, s.n])
    put_f64(made, 3, s.d, [s.outputs, s.inputs])
    return made^
