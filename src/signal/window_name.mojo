# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW A CALLER NAMES (lane w783, 2026-12-23): the one reader of scipy.signal.get_window's first argument, for every
function that takes a `window` (get_window, firwin, firwin2, resample, resample_poly, welch and its family, stft, istft,
check_COLA, check_NOLA). `window_named` takes the name, or the (name, *parameters) text, with SciPy 1.18.1's names, aliases,
suffixes, parameter counts and refusals; `window_made` makes its points on the call's column.

A window is one of two forms: a point formula of at most two parameters (signal/windows.mojo's codes; 'dpss', the first
Slepian taper, is made by core/tridiag64.mojo's eigensolver through signal/dpss.mojo), or a window that takes a table
(signal/table_windows.mojo: general_cosine, taylor, chebwin, kaiser_bessel_derived).

CARE: once per call. No state."""
from core.member_schema_text import schema_parse_float
from signal.table_windows import TW_COSINE, TW_TAYLOR, point_window, table_window, table_window_kind
from signal.windows import (
    WIN_BOXCAR, WIN_DPSS, WIN_EXPONENTIAL, WinSpec, window_base_name, window_code, window_params_allowed,
    window_params_required, window_suffix,
)


struct WindowName(Movable):
    """A window by its name: `table` 0 and the point formula `spec`, or `table` TW_* and its parameters `given`. The symmetry
    a '_periodic' / '_symmetric' name fixes is `spec`'s in both."""
    var table: Int
    var spec: WinSpec
    var given: List[Float64]

    def __init__(out self, table: Int, spec: WinSpec, var given: List[Float64]):
        self.table = table
        self.spec = spec
        self.given = given^


def window_named(text: String, fname: String) raises -> WindowName:
    """The window of a TEXT: a str is its name alone; a (name, *params) tuple is a TEXT LIST, which the core hands over as its
    items joined by "\x1f": the name, then each parameter's text ("None" is exponential's center given as None; a sequence,
    general_cosine's, may be one item in brackets or its numbers one by one). Two windows (firwin_2d's pair, joined by
    "\x1e") are no one window."""
    if text.find("\x1e") >= 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": one window is taken here, got a tuple of windows")
    var parts = text.split("\x1f")
    var given_name = String(parts[0])
    # SciPy 1.18's '_symmetric' / '_periodic' suffix fixes the symmetry and is stripped before the name is looked up
    # (scipy/signal/windows/_windows.py get_window)
    var sym_force = window_suffix(given_name)
    var name = window_base_name(given_name, sym_force)
    var table = table_window_kind(name)
    var code = window_code(name)
    var count = len(parts) - 1
    if code == -1 and table == 0:
        raise Error("ValueError: Invalid window name '" + name + "' in parameter window=" + _repr(text) + "!")
    var need: Int
    var allowed: Int
    if table != 0:
        need = 0 if table == TW_TAYLOR else 1
        allowed = 3 if table == TW_TAYLOR else (count if table == TW_COSINE else 1)
    else:
        need = window_params_required(code)
        allowed = window_params_allowed(code)
    if count == 0 and need > 0:
        raise Error("ValueError: '" + name + "' must have parameters, but window=" + _repr(text) + "!")
    if count > 0 and allowed == 0:
        raise Error("ValueError: '" + name + "' does not allow parameters, but window=" + _repr(text) + "!")
    if code == WIN_DPSS and count != 1:
        raise Error("ValueError: Window " + name + " must have one parameter but window=" + _repr(text))
    if count < need:
        # SciPy calls the window with too few parameters (a Python TypeError there): refused in words naming them
        raise Error("TypeError: mojolearn.signal." + fname + ": the '" + name + "' window takes " + String(need)
                    + " parameters, got " + String(count))
    if count > allowed:
        raise Error("TypeError: mojolearn.signal." + fname + ": the '" + name + "' window takes at most "
                    + String(allowed) + " parameter(s), got " + String(count))
    if table != 0:
        var given = List[Float64]()
        for i in range(1, len(parts)):  # small-loop(the window's parameters)
            var item = String(parts[i])
            if table == TW_COSINE and ((item.startswith("[") and item.endswith("]"))
                                       or (item.startswith("(") and item.endswith(")"))):
                _sequence(item, fname, given)
            elif table == TW_TAYLOR and i == 3 and (item == "True" or item == "False"):
                given.append(Float64(1) if item == "True" else Float64(0))
            else:
                given.append(_number(item, fname))
        if table == TW_TAYLOR:
            # SciPy's defaults: nbar 4, sll 30, norm True
            if len(given) == 0:
                given.append(4.0)
            if len(given) == 1:
                given.append(30.0)
            if len(given) == 2:
                given.append(1.0)
        return WindowName(table, WinSpec(WIN_BOXCAR, Float64(0), Float64(0), 0, False, sym_force), given^)
    var p0 = Float64(0)
    var p1 = Float64(0)
    var center_none = False
    if count >= 1:
        var t0 = String(parts[1])
        if code == WIN_EXPONENTIAL and t0 == "None":
            center_none = True
        else:
            p0 = _number(t0, fname)
    if count >= 2:
        p1 = _number(String(parts[2]), fname)
    return WindowName(0, WinSpec(code, p0, p1, count, center_none, sym_force), List[Float64]())


def window_made[DEVICE: Bool](w: WindowName, length: Int, call_sym: Bool) raises -> List[Float64]:
    """The window's `length` points, made on the column; `call_sym` the symmetry of a name without a suffix (SciPy's
    fftbins=False)."""
    if w.table != 0:
        return table_window[DEVICE](w.table, length, w.spec.sym_for(call_sym), w.given)
    return point_window[DEVICE](w.spec, length, call_sym)


def _number(text: String, fname: String) raises -> Float64:
    """One window parameter: Python's float() of its text (float() strips the surrounding whitespace itself)."""
    var parsed = schema_parse_float(String(text.strip()))
    if not parsed.ok:
        raise Error("TypeError: mojolearn.signal." + fname + ": the window parameter must be a real number, got '"
                    + text + "'")
    return parsed.number


def _sequence(item: String, fname: String, mut given: List[Float64]) raises:
    """The numbers of a bracketed sequence's text."""
    var inner = String(item[byte=1:item.byte_length() - 1])
    var numbers = inner.split(",")
    for i in range(len(numbers)):  # small-loop(the sequence's numbers)
        var one = String(String(numbers[i]).strip())
        if one.byte_length() == 0 and i == len(numbers) - 1:
            continue  # (a tuple of one number ends in a comma)
        given.append(_number(one, fname))


def _repr(text: String) raises -> String:
    """Python's repr of the window a caller gave, as SciPy's f"{window=}" prints it: a name 'hann'; a (name, *params) TEXT
    LIST ('kaiser', 8.6), each parameter as its text (None as None). A one-item tuple reaches the core as its name
    alone, so it prints as the name. Refusal path only."""
    var parts = text.split("\x1f")
    if len(parts) == 1:
        return "'" + String(parts[0]) + "'"
    var r = "('" + String(parts[0]) + "'"
    for i in range(1, len(parts)):  # small-loop(the window's parameters)
        r += ", " + String(parts[i])
    return r + ")"
