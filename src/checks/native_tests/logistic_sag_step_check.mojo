# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LogisticRegression's 'sag' and 'saga' (glm/impl/qn/sag_steps.mojo) step by step. Verify's fits see where the steps end and
how many passes they take, which another method could reach too; here 20 steps are held against the two papers' own updates
in float64, which keep each row's whole gradient and add the kept ones up afresh at every step."""
from std.math import exp
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from glm.impl.qn.sag_steps import sag_team_host, sag_words
from glm.impl.ridge_steps import STEP_EPOCHS, STEP_HEAD, STEP_SEEN
from solver.impl.cd_selection import cd_random_coordinate
from x_decomp.ops import FP
from x_linear.team import TEAM_SLOTS, solo

comptime _ROWS = 5
comptime _COLS = 2
comptime _STEPS = 20
comptime _SEED = 3
comptime _STEP = 0.25
comptime _LAM = 0.125


def _at(mut words: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(words.unsafe_ptr()))


def _slopes(scores: List[Float64], label: Float64) -> List[Float64]:
    """The loss's gradient in a row's scores: p - y of one score, the softmax's less 1 at the label of several."""
    var g = List[Float64]()
    if len(scores) == 1:
        g.append(1.0 / (1.0 + exp(-scores[0])) - label)
        return g^
    var whole = 0.0
    for c in range(len(scores)):  # small-loop(the classes)
        whole += exp(scores[c])
    for c in range(len(scores)):  # small-loop(the classes)
        g.append(exp(scores[c]) / whole - (1.0 if Float64(c) == label else 0.0))
    return g^


def _walk(x: List[Float32], y: List[Float32], classes: Int, intercept: Bool, saga: Bool, l1: Float64) -> List[Float64]:
    """The coefficients (word c + C j, the intercepts at j = _COLS) after _STEPS updates from 0. sag: the mean over the rows
    seen of the kept gradients. saga: that mean before the row's own is replaced, over the same count, plus what it
    changed by; then the soft threshold."""
    var width = _COLS + Int(intercept)
    var total = classes * width
    var w = List[Float64](length=total, fill=0.0)
    var table = List[Float64](length=_ROWS * total, fill=0.0)
    var seen = List[Bool](length=_ROWS, fill=False)
    for s in range(_STEPS):  # small-loop(the steps)
        var i = cd_random_coordinate(_SEED, 0, s // _ROWS, s % _ROWS, _ROWS)
        seen[i] = True
        var count = 0
        for r in range(_ROWS):  # small-loop(the rows)
            count += Int(seen[r])
        var row = List[Float64]()
        for j in range(_COLS):  # small-loop(the features)
            row.append(Float64(x[i * _COLS + j]))
        if intercept:
            row.append(1.0)
        var scores = List[Float64](length=classes, fill=0.0)
        for c in range(classes):  # small-loop(the classes)
            for j in range(width):
                scores[c] += row[j] * w[c + classes * j]
        var g = _slopes(scores, Float64(y[i]))
        for q in range(total):  # small-loop(the coefficients)
            var j = q // classes
            var new = g[q - j * classes] * row[j]
            var old = table[i * total + q]
            var kept = 0.0
            if not saga:
                table[i * total + q] = new
            for r in range(_ROWS):
                kept += table[r * total + q]
            table[i * total + q] = new
            var direction = kept / Float64(count) + ((new - old) if saga else 0.0)
            if j < _COLS:
                direction += _LAM * w[q]
            w[q] -= _STEP * direction
            if saga and j < _COLS:
                var cut = _STEP * l1
                w[q] = w[q] - cut if w[q] > cut else (w[q] + cut if w[q] < -cut else 0.0)
    return w^


def _held_to(classes: Int, intercept: Bool, saga: Bool, l1: Float64) raises:
    var x: List[Float32] = [1.0, 0.5, -1.0, 0.25, 0.5, -1.5, -0.5, -0.75, 1.5, 1.0]
    var y: List[Float32] = [1.0, 0.0, 1.0, 0.0, 1.0]
    if classes > 1:
        y[2] = 2.0
        y[3] = 2.0
    var total = classes * (_COLS + Int(intercept))
    var words = List[Float32](length=sag_words(_ROWS, _COLS, classes, intercept, False), fill=Float32(0.0))
    var state = List[Int32](length=STEP_HEAD + _ROWS, fill=Int32(0))
    var slots = List[Float32](length=TEAM_SLOTS, fill=Float32(0.0))
    var si = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(state.unsafe_ptr()))
    sag_team_host(solo(_at(slots), 0, 0, 0), False, _at(x), si, si, _at(y), _at(y), _at(words), si, _ROWS, _COLS, classes,
                  intercept, False, saga, Float32(_STEP), Float32(_LAM), Float32(l1), Float32(0.0), 100, _SEED, 0, _STEPS)
    var told = String("saga" if saga else "sag") + " of " + String(classes) + " scores, intercept " + String(Int(intercept))
    require(state[STEP_EPOCHS] == Int32(_STEPS // _ROWS), told + ": every epoch has run")
    require(state[STEP_SEEN] > Int32(1), told + ": more rows than one were drawn")
    var want = _walk(x, y, classes, intercept, saga, l1)
    for q in range(total):  # small-loop(the coefficients)
        require(abs(Float64(words[q]) - want[q]) < 1e-5,
                told + ": word " + String(q) + " is " + String(words[q]) + ", the update gives " + String(want[q]))
    _ = len(x) + len(y) + len(slots) + len(state)  # read through their addresses above


def test_sag_steps() raises:
    _held_to(1, False, False, 0.0)
    _held_to(1, True, False, 0.0)
    _held_to(3, True, False, 0.0)


def test_saga_steps() raises:
    _held_to(1, False, True, 0.0)
    _held_to(1, True, True, 0.0625)
    _held_to(3, True, True, 0.0625)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
