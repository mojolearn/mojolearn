# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The memory plan with the values' extents (lane w1390; autograd/program_extent.mojo, autograd/program_optimize.mojo
`in_place_operands`): which free storage a value takes, the in-place form of a map, the lifetimes the plan must keep,
and the words a program that the device cannot hold is refused with. Every list below is worked by hand; nothing is run
on an executor but the eager operations that a capture needs.

A. BY EXTENT. x of (1, 4), 4 words. Operations: 0 A = x x (4 words); 1 S = sum(x) (1); 2 c = A S (4); 3 d = x c (4);
   4 e = sum(d) (1), the output. Values 0 x, 1 A, 2 S, 3 c, 4 d, 5 e. LAST READERS: x 3, A 2, S 2, c 3, d 4.
   As `program_placement` lists them: after 2: A, S; after 3: x, c; after 4: d. So S's slot of 1 word is handed back
   last and d, of 4 words, takes it and grows it to 4, and e, of 1 word, takes c's slot of 4: the four slots end at
   4, 4, 4, 4 words (64 bytes). BY EXTENT: d fits A's slot (4) and e fits S's (1), so A is handed back after operation
   2, alone, and S after operation 3, last: after 2: A; after 3: x, c, S; after 4: d. The slots stay 4, 4, 1, 4 (52).
B. IN PLACE. x of (1, 2). 0 a = 2 x; 1 b = relu(a); 2 t = sum(b); 3 u = sum(x); 4 y = t u. Values 0 x, 1 a, 2 b,
   3 t, 4 u, 5 y; every value 8 bytes but t, u, y, 4. a is a map's value read by relu alone: relu takes its storage, so
   a is handed back after operation 0 (before relu). The lists: after 0: a; after 2: b; after 3: x; after 4: t, u.
   THE MOST HELD: x and a, 16; then x and b, 16 (b is where a was); then x, b and t, 20, at operation 2; b goes, 12;
   x, t, u, 16; x goes; t, u, y, 12. So 20 at operation 2 (a kept beside b: x, a, b, 24, at operation 1).
   NOT IN PLACE: c = a + b after b = relu(a): a has a second reader, and no operation takes its storage.
C. LIFETIMES. In every plan here each value that is no output is handed back once, at its last reader or later; the
   one value handed back sooner is the operand of the in-place form, one node sooner.
D. REFUSED. Program B holds 20 bytes: on a device of 19 it is refused in words that give the 20, the 19 and the largest
   value (x, 8 bytes); not on one of 20, nor where the device names no size (0).
E. A STEP. autograd/program_memory.mojo's three layers (its check: m = h w, h = relu(m), three times, y the sum): the
   forward holds x, h1, h2, m3 and h3, 40 bytes, at operation 5; the three parameters' gradients are 24 and the
   parameters 24: a step holds AT LEAST 88. On a device of 87 the fit is refused with that figure; not on one of 88.
F. A STEP'S ORDER. x of (1, 4), w of (1, 4) trained. 0 A = x x; 1 S = sum(x); 2 c = A S; 3 d = c w; 4 y = sum(d).
   No gradient flows through A, S or c, and no backward reads A or S: both die at operation 2, listed A then S (d, which
   the sum's backward does not read, dies at operation 4: operations 0, 1, 3). The next operation's value, d, has A's
   extent (4 words): by extent A is handed back LAST: 1, 0, 3."""
from std.testing import TestSuite
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram
from autograd.program_extent import fit_refusal, placement_by_extent, planned_shapes, run_refusal, step_order_by_extent
from autograd.program_inference_metadata import SlotPlacement
from autograd.program_memory import run_peak, step_floor
from autograd.program_optimize import _last_readers, in_place_operands, program_placement, step_placement_of, step_record
from autograd.rankn import ShapeN
from checks.native_tests.core_ops_common import dims2
from checks.native_tests.ops_higher_common import op1, op2, scale, tensor, total
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec

comptime _ADD = 2
comptime _MUL = 4
comptime _RELU = 6


def _text(values: List[Int]) -> String:
    var text = String("[")
    for i in range(len(values)):  # small-loop(a handful of numbers)
        if i > 0:
            text += ", "
        text += String(values[i])
    return text + "]"


def _same(got: List[Int], want: List[Int], what: String) raises:
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(a handful of numbers)
            if got[i] != want[i]:
                same = False
    require(same, what + ": " + _text(got) + "; expected " + _text(want))


def _lifetimes_kept(p: OpsProgram, plan: SlotPlacement, what: String) raises:
    """C of the module note, for `plan` of `p`."""
    var n = p.n_nodes()
    var last = _last_readers(p, List[Bool]())
    var over = in_place_operands(p, last)
    var times = List[Int](length=p.n_values(), fill=0)
    require(len(plan.dies_at) == n + 1, what + ": the plan is not of this program")
    for node in range(n):  # small-loop(the check's operations)
        for i in range(plan.dies_at[node], plan.dies_at[node + 1]):  # small-loop(the values handed back there)
            var v = plan.dies[i]
            times[v] += 1
            var soonest = last[v]
            if node + 1 < n and over[node + 1] == v:
                soonest = last[v] - 1
            require(node >= soonest, what + ": value " + String(v) + " is handed back after operation " + String(node)
                    + ", and operation " + String(last[v]) + " reads it")
    for v in range(p.n_values()):  # small-loop(the check's values)
        require(times[v] == (1 if last[v] < n else 0), what + ": value " + String(v) + " is handed back "
                + String(times[v]) + " times")


def _check_extent[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    """A of the module note."""
    var data: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var x = tensor(s, data, dims2(1, 4))
    var big = op2(s, _MUL, x, x)
    var small = total(s, x)
    var c = op2(s, _MUL, big, small)
    var d = op2(s, _MUL, x, c)
    var e = total(s, d)
    var ins: List[Int] = [x]
    var outs: List[Int] = [e]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    var shapes = List[ShapeN]()
    var known = List[Bool]()
    planned_shapes(p, shapes, known)
    for v in range(p.n_values()):  # small-loop(the check's values)
        require(known[v], "by extent: the shape of value " + String(v) + " is not known")
    var words: List[Int] = [4, 4, 1, 4, 4, 1]
    for v in range(p.n_values()):  # small-loop(the check's values)
        require(shapes[v].count() == words[v], "by extent: value " + String(v) + " has " + String(shapes[v].count())
                + " words; expected " + String(words[v]))
    var plain = program_placement(p)
    var plain_at: List[Int] = [0, 0, 0, 2, 4, 5]
    var plain_dies: List[Int] = [1, 2, 0, 3, 4]
    _same(plain.dies_at, plain_at, "the placement's starts")
    _same(plain.dies, plain_dies, "the placement's values")
    _lifetimes_kept(p, plain, "the placement")
    var sized = placement_by_extent(p, shapes, known)
    var sized_at: List[Int] = [0, 0, 0, 1, 4, 5]
    var sized_dies: List[Int] = [1, 0, 3, 2, 4]
    _same(sized.dies_at, sized_at, "by extent: the starts")
    _same(sized.dies, sized_dies, "by extent: the values")
    _lifetimes_kept(p, sized, "by extent")
    # a shape that is not known: the placement as it was
    known[3] = False
    var unsized = placement_by_extent(p, shapes, known)
    _same(unsized.dies, plain_dies, "a value of unknown shape: the values")


def _check_in_place[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    """B and D of the module note."""
    var data: List[Float32] = [1.0, -2.0]
    var x = tensor(s, data, dims2(1, 2))
    var a = scale(s, x, Float32(2.0))
    var b = op1(s, _RELU, a)
    var t = total(s, b)
    var u = total(s, x)
    var y = op2(s, _MUL, t, u)
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    var over = in_place_operands(p, _last_readers(p, List[Bool]()))
    var over_want: List[Int] = [-1, 1, -1, -1, -1]
    _same(over, over_want, "in place: the operand each operation takes the storage of")
    var plan = program_placement(p)
    var plan_at: List[Int] = [0, 1, 1, 2, 3, 5]
    var plan_dies: List[Int] = [1, 2, 0, 3, 4]
    _same(plan.dies_at, plan_at, "in place: the starts")
    _same(plan.dies, plan_dies, "in place: the values")
    _lifetimes_kept(p, plan, "in place")
    var shapes = List[ShapeN]()
    var known = List[Bool]()
    planned_shapes(p, shapes, known)
    _lifetimes_kept(p, placement_by_extent(p, shapes, known), "in place, by extent")
    var peak = run_peak(p, shapes, known)
    require(peak.known and peak.values == 20 and peak.node == 2 and peak.parameters == 0,
            "in place: a run holds " + String(peak.values) + " bytes at operation " + String(peak.node)
            + "; expected 20 at 2 (24 at 1: the operand kept beside the map's value)")
    var none = List[Int]()
    require(run_refusal(p, shapes, known, none, 20).byte_length() == 0, "a run that fits is refused")
    require(run_refusal(p, shapes, known, none, 0).byte_length() == 0, "a device that names no size refuses")
    var said = run_refusal(p, shapes, known, none, 19)
    require("a run of this program holds 20 bytes" in said and "the device has 19" in said
            and "8 bytes, is input0" in said and said.startswith("out of memory: "),
            "a run that does not fit is refused in other words: '" + said + "'")
    # a second reader of the operand: no operation takes its storage
    var a2 = scale(s, x, Float32(2.0))
    var b2 = op1(s, _RELU, a2)
    var c2 = op2(s, _ADD, a2, b2)
    var outs2: List[Int] = [c2]
    var qid = s.capture(ins, outs2)
    var q = s.program(qid)
    var over2 = in_place_operands(q, _last_readers(q, List[Bool]()))
    var over2_want: List[Int] = [-1, -1, -1]
    _same(over2, over2_want, "an operand with a second reader")
    _lifetimes_kept(q, program_placement(q), "an operand with a second reader")


def _check_step[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    """E and F of the module note."""
    var data: List[Float32] = [1.0, 2.0]
    var x = tensor(s, data, dims2(1, 2))
    var h = x
    for _ in range(3):  # small-loop(the program's layers)
        var w = tensor(s, data, dims2(1, 2))
        var m = op2(s, _MUL, h, w)
        h = op1(s, _RELU, m)
    var y = total(s, h)
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    var shapes = List[ShapeN]()
    var known = List[Bool]()
    planned_shapes(p, shapes, known)
    var trained = List[Bool](length=3, fill=True)
    var plan = step_placement_of(p, step_record(p, trained))
    var least = step_floor(p, shapes, known, trained, plan)
    require(least.known and least.values == 40 and least.gradients == 24 and least.parameters == 24 and least.node == 5,
            "a step holds at least " + String(least.values) + ", " + String(least.gradients) + " and "
            + String(least.parameters) + " bytes at operation " + String(least.node) + "; expected 40, 24, 24 at 5")
    var none = List[Int]()
    require(fit_refusal(p, shapes, known, trained, plan, none, 88).byte_length() == 0, "a step that fits is refused")
    var said = fit_refusal(p, shapes, known, trained, plan, none, 87)
    require("holds at least 88 bytes" in said and "the device has 87" in said and "8 bytes, is input0" in said,
            "a step that does not fit is refused in other words: '" + said + "'")
    # F: the order among the values that die at one operation
    var wide: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var x4 = tensor(s, wide, dims2(1, 4))
    var w4 = tensor(s, wide, dims2(1, 4))
    var big = op2(s, _MUL, x4, x4)
    var small = total(s, x4)
    var c = op2(s, _MUL, big, small)
    var d = op2(s, _MUL, c, w4)
    var y4 = total(s, d)
    var ins4: List[Int] = [x4]
    var outs4: List[Int] = [y4]
    var qid = s.capture(ins4, outs4)
    var q = s.program(qid)
    planned_shapes(q, shapes, known)
    var one = List[Bool](length=1, fill=True)
    var ordered = step_placement_of(q, step_record(q, one))
    var as_made: List[Int] = [0, 1, 3]
    _same(ordered.dies, as_made, "a step's plan, as made: the operations whose values die")
    step_order_by_extent(q, ordered, shapes, known)
    var by_extent: List[Int] = [1, 0, 3]
    _same(ordered.dies, by_extent, "a step's plan, by extent")
    var starts: List[Int] = [0, 0, 0, 2, 2, 3]
    _same(ordered.dies_at, starts, "a step's plan: the starts")


def test_memory_plan_by_extent() raises:
    comptime if CPU_COLUMN_BUILD:
        var s = OpsSession[HostExec](HostExec(), False)
        try:
            _check_extent(s)
            _check_in_place(s)
            _check_step(s)
        finally:
            s.close()
    else:
        var s = OpsSession[DeviceExec](DeviceExec(), False)
        try:
            _check_extent(s)
            _check_in_place(s)
            _check_step(s)
        finally:
            s.close()


def main() raises:
    var suite = TestSuite()
    suite.test[test_memory_plan_by_extent]()
    suite^.run()
