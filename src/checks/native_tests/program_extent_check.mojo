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
   extent (4 words): by extent A is handed back LAST: 1, 0, 3.
G. THE ANSWERS (audit w1399), run on the build's own executor. For EVERY map the in-place form admits (operations 6 to 12
   and 48 to 65), a = 1.5 x and b = map(a), b written where a lies; then a dense layer, a relu of it and a product with x; then
   a map whose operand is read again. Each program is run with every value in storage of its own, placed, and placed by
   extent, twice: every word is the one the eager session made. 6 numbers take a kernel's one element a thread; 515, which
   is four an element for 128 threads and 3 more, take the four-element kernel and its last elements one by one.
H. A FIT WITH A CONDITION (audit w1399; every batch runs the condition, and trains one branch). The condition, sum(x), holds
   x and its value: 12 bytes. The smaller branch, sum(x w), holds x, the product and the sum, 20, its gradient 8 and its
   parameter 8: 36. E's layers, with no plan, hold x, six values and the sum, 60, and 48: 108. On a device of 36 the
   fit may run (whichever branch is which); on one of 35 no branch does: refused by the first branch's 108; on one of 11
   the condition itself does not. In E, a value that only a constant of the fit reads (8 bytes) is none of a step's.
I. WHO REFUSES. The CPU library and an Apple GPU name no limit, so nothing there is refused; another GPU names its size. A run
   or a fit whose plan holds words is refused with those words, at the captured shapes alone: a fit of 3 rows by 1 a batch
   has batches of the captured (1, 2), one of 2 a batch has not, nor has a run of 3 rows."""
from std.testing import TestSuite
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram
from autograd.program_extent import (
    conditional_fit_refusal, fit_refusal, placement_by_extent, planned_shapes, run_refusal, step_order_by_extent,
)
from autograd.program_fold import FOLD_INSIDE
from autograd.program_inference_metadata import SlotPlacement
from autograd.program_kept import _device_bytes, _keep_owner, fit_refused, keep_plan, plan_refused, program_run_refused
from autograd.program_memory import run_peak, step_floor
from autograd.program_optimize import _last_readers, in_place_operands, program_placement, step_placement_of, step_record
from autograd.rankn import ShapeN
from checks.native_tests.core_ops_common import dims2
from checks.native_tests.ops_higher_common import linear, op1, op2, same_words, scale, tensor, total, values
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.cast_in import CastIn
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.ops import FP

comptime _ADD = 2
comptime _MUL = 4
comptime _RELU = 6
comptime _POW = 65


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


def _check_refused[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pid: Int) raises:
    """I of the module note: program `pid` of one input, captured at (1, 2)."""
    var limit = _device_bytes[E]()
    comptime if CPU_COLUMN_BUILD or TARGET_HAS_APPLE_GPU:
        require(limit == 0, "the CPU library or an Apple GPU names a limit: " + String(limit))
    else:
        require(limit > 0, "the device names no size")
    var pi = s._program_index(pid)
    keep_plan(s, pi, False)
    s.program_replays[pi][0].refusal = String("no run")
    s.program_replays[pi][0].step_refusal = String("no step")
    s.program_replays[pi][0].plain[0].refusal = String("no plan")
    var said = String("")
    try:
        program_run_refused(s, pi)
    except error:
        said = String(error)
    require(said == "no run", "the fixed-shape run said '" + said + "'")
    var rows: List[Int] = [1, 3, 3, 1]
    var cols: List[Int] = [2, 2, 2, 3]
    var batch: List[Int] = [1, 1, 2, 1]
    for i in range(len(rows)):  # small-loop(the cases by hand)
        var given: List[ShapeN] = [ShapeN.matrix(rows[i], cols[i])]
        var name = String(rows[i]) + " x " + String(cols[i]) + ", " + String(batch[i]) + " a batch"
        var fit = String("")
        try:
            fit_refused(s, pid, given, batch[i])
        except error:
            fit = String(error)
        require(fit == ("no step" if i < 2 else ""), "a fit of " + name + " said '" + fit + "'")
        var run = String("")
        try:
            plan_refused(s.program_replays[pi][0].plain[0], given)
        except error:
            run = String(error)
        require(run == ("no plan" if i == 0 else ""), "a prepared run of " + name + " said '" + run + "'")
    s.program_replays[pi][0].refusal = String("")
    s.program_replays[pi][0].step_refusal = String("")
    s.program_replays[pi][0].plain[0].refusal = String("")


def _check_step[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    """E, F, H and I of the module note."""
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
    require(fit_refusal(p, shapes, known, trained, plan, none, none, 88).byte_length() == 0, "a step that fits is refused")
    var said = fit_refusal(p, shapes, known, trained, plan, none, none, 87)
    require("holds at least 88 bytes" in said and "the device has 87 in all" in said and "8 bytes, is input0" in said,
            "a step that does not fit is refused in other words: '" + said + "'")
    # a constant's own operand, which no step holds, is no part of the figure
    var folds: List[Int] = [FOLD_INSIDE, 0, 0, 0, 0, 0, 0]
    require(fit_refusal(p, shapes, known, trained, plan, none, folds, 80).byte_length() == 0,
            "a step is refused for a value that it skips")
    var said_less = fit_refusal(p, shapes, known, trained, plan, none, folds, 79)
    require("holds at least 80 bytes" in said_less, "a step with a constant is refused in other words: '" + said_less + "'")
    # H: a condition over two branches, the layers and a smaller one
    var c = total(s, x)
    var c_outs: List[Int] = [c]
    var c_pid = s.capture(ins, c_outs)
    var condition = s.program(c_pid)
    var w_small = tensor(s, data, dims2(1, 2))
    var small_step = op2(s, _MUL, x, w_small)
    var small_sum = total(s, small_step)
    var small_outs: List[Int] = [small_sum]
    var small_pid = s.capture(ins, small_outs)
    var smaller = s.program(small_pid)
    var both = p.params.copy()
    for j in range(len(smaller.params)):  # small-loop(the smaller branch's one parameter)
        both.append(smaller.params[j])
    require(conditional_fit_refusal(condition, p, smaller, both, 36).byte_length() == 0,
            "a fit one branch of which fits is refused")
    require(conditional_fit_refusal(condition, smaller, p, both, 36).byte_length() == 0,
            "a fit one branch of which fits is refused, the branches exchanged")
    var neither = conditional_fit_refusal(condition, p, smaller, both, 35)
    require("holds at least 108 bytes" in neither and "the device has 35 in all" in neither,
            "a fit no branch of which fits is refused in other words: '" + neither + "'")
    var never = conditional_fit_refusal(condition, p, smaller, both, 11)
    require("a run of this program holds 12 bytes" in never, "a condition that does not fit is refused in other words: '"
            + never + "'")
    require(conditional_fit_refusal(condition, p, smaller, both, 0).byte_length() == 0,
            "a device that names no size refuses a fit with a condition")
    _check_refused(s, pid)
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


def _placed_run[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, data: List[Float32], dims: List[Int], count: Int, var placement: SlotPlacement,
) raises -> List[Float32]:
    """The one output of `count` words of program `pid`, as captured (no pass), run with `placement`."""
    var pi = s._program_index(pid)
    _keep_owner(s, pi)
    s.program_replays[pi][0].placement = placement^
    s.program_replays[pi][0].placed = True
    var srcs: List[CastIn] = [CastIn.f32_c(Int(data.unsafe_ptr()), dims[0], dims[1])]
    var answer = List[Float32](length=count, fill=Float32(-7.5))
    var dsts: List[FP] = [FP(unsafe_from_address=Int(answer.unsafe_ptr()))]
    s.run_program(pid, srcs, dsts)
    _ = len(data)  # read and written through their addresses during the run
    _ = len(answer)
    return answer^


def _same_when_placed[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, data: List[Float32], dims: List[Int], eager: List[Float32], what: String,
) raises:
    """G of the module note, for one program."""
    var p = s.program(pid)
    var shapes = List[ShapeN]()
    var known = List[Bool]()
    planned_shapes(p, shapes, known)
    var count = len(eager)
    var apart = _placed_run(s, pid, data, dims, count, SlotPlacement())
    same_words(apart, eager, what + ", every value in storage of its own, against the eager session")
    var plain = program_placement(p)
    require(plain.places(), what + ": the placement hands nothing back")
    var placed = _placed_run(s, pid, data, dims, count, plain^)
    same_words(placed, apart, what + ", placed")
    var sized = _placed_run(s, pid, data, dims, count, placement_by_extent(p, shapes, known))
    same_words(sized, apart, what + ", placed by extent")
    var again = _placed_run(s, pid, data, dims, count, placement_by_extent(p, shapes, known))
    same_words(again, apart, what + ", placed by extent, in the storage the run before left")


def _check_answers[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    """G of the module note."""
    for size in range(2):  # small-loop(the two sizes)
        var dims = dims2(2, 3) if size == 0 else dims2(5, 103)
        var count = dims[0] * dims[1]
        var data = List[Float32](length=count, fill=Float32(0))
        var above = List[Float32](length=count, fill=Float32(0))  # the same above zero: a logarithm's and a root's
        for i in range(count):  # small-loop(the check's numbers)
            data[i] = Float32((37 * i) % 257) / Float32(32) - Float32(4)
            above[i] = data[i] + Float32(4.5)
        var x = tensor(s, data, dims)
        var x_above = tensor(s, above, dims)
        var ins: List[Int] = [x]
        for code in range(_RELU, _POW + 1):  # small-loop(the admitted maps)
            if code > 12 and code < 48:
                continue
            var ints = List[Int]()
            var fs = List[Float32]()
            if code == 49:
                ints.append(1)  # gelu's approximation
            if code == 12 or code == 52 or code == 53:
                fs.append(Float32(0.3))  # a factor, or an alpha
            elif code == 54:
                fs = [Float32(0.2), Float32(0.5)]  # hard_sigmoid's slope and offset
            elif code == 56:
                fs = [Float32(-1.0), Float32(1.5)]  # clip's bounds
            elif code == _POW:
                fs.append(Float32(3.0))
            var signed = code != 10 and code != 11
            var fed: List[Int] = [x if signed else x_above]
            var a = scale(s, fed[0], Float32(1.5))
            var hs: List[Int] = [a]
            var b = s.op(code, hs, ints, fs)
            var outs: List[Int] = [b]
            var pid = s.capture(fed, outs)
            var p = s.program(pid)
            var over = in_place_operands(p, _last_readers(p, List[Bool]()))
            var over_want: List[Int] = [-1, 1]
            _same(over, over_want, "operation " + String(code) + ": the operand it takes the storage of")
            var eager = values(s, b, dims)
            var sent = data.copy() if signed else above.copy()
            _same_when_placed(s, pid, sent, dims, eager, "operation " + String(code) + " in place, " + String(count)
                              + " numbers")
        # a dense layer's value taken by the map after it, which a multiply by x then reads
        var wide = List[Float32](length=dims[1] * dims[1], fill=Float32(0))
        for i in range(dims[1]):  # small-loop(the layer's weight: twice the next column)
            wide[i * dims[1] + (i + 1) % dims[1]] = Float32(2)
        var w = tensor(s, wide, dims2(dims[1], dims[1]))
        var layer = linear(s, x, w, 0, 0)
        var bent = op1(s, _RELU, layer)
        var y = op2(s, _MUL, x, bent)
        var y_outs: List[Int] = [y]
        var y_pid = s.capture(ins, y_outs)
        var y_eager = values(s, y, dims)
        _same_when_placed(s, y_pid, data, dims, y_eager, "a layer, a map and a product, " + String(count) + " numbers")
        # and an operand that is read again: no operation takes its storage
        var twice = scale(s, x, Float32(1.5))
        var half = op1(s, _RELU, twice)
        var both = op2(s, _ADD, twice, half)
        var both_outs: List[Int] = [both]
        var both_pid = s.capture(ins, both_outs)
        var both_eager = values(s, both, dims)
        _same_when_placed(s, both_pid, data, dims, both_eager, "an operand read again, " + String(count) + " numbers")


def test_memory_plan_by_extent() raises:
    comptime if CPU_COLUMN_BUILD:
        var s = OpsSession[HostExec](HostExec(), False)
        try:
            _check_extent(s)
            _check_in_place(s)
            _check_step(s)
            _check_answers(s)
        finally:
            s.close()
    else:
        var s = OpsSession[DeviceExec](DeviceExec(), False)
        try:
            _check_extent(s)
            _check_in_place(s)
            _check_step(s)
            _check_answers(s)
        finally:
            s.close()


def main() raises:
    var suite = TestSuite()
    suite.test[test_memory_plan_by_extent]()
    suite^.run()
