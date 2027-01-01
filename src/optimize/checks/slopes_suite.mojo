# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of optimize/record_slopes.mojo (lane w1354): A REVERSE PASS OVER A REVERSE PASS, which the Jacobian as an operator, the sensitivity equation,
an event's derivatives and the rules of a program's values all stand on. Suite bodies only (`run_checks`); the entry is
checks/native_tests/record_slopes_check.mojo. No external oracle: polynomials worked here, whose every number is a small integer, so every word is exact.

    one number     f = x x x at x = 2: f 8, f' 12, the derived program of f' 12 (6 x), and of that one 6
    a product      f = (x A) * x, A = [[1, 2], [0, 1]], at x = (2, 3): f = (4, 21), J = [[2 x0, 0], [2 x1, 2 x0 + 2 x1]] = [[4, 0], [6, 10]]. u' J with
                   u = (1, 10) is (64, 100); the pass over that pass, whose seed is an input too, is J v: (4, 106) for v = (1, 10), whatever u is
"""
from autograd.program_literals import ProgramLiterals
from checks.native_tests.testsuite_cases import require
from optimize.record_slopes import RecordSlopes
from usermodel.arith import ufp
from usermodel.checks.usermodel_suite import Rec
from usermodel.eval import um_forward, um_header, um_load_inputs, um_ref, um_scratch_words
from usermodel.lower import UmRecord, um_plan_header
from usermodel.words import UH_D, UH_OUT, UH_OUTN


def _at(record: UmRecord, x: List[Float32]) raises -> List[Float32]:
    """The program's answer at x, its inputs' numbers one behind another."""
    var wide = ProgramLiterals()
    var lengths = List[Int]()
    var plan = record.lowered(lengths, wide)
    require(um_plan_header(plan, UH_D) == len(x), record.what + ": takes " + String(um_plan_header(plan, UH_D)) + " numbers")
    var p = ufp(Int(plan.unsafe_ptr()))
    var ws = List[Float32](length=um_scratch_words(p), fill=Float32(0))
    var w = ufp(Int(ws.unsafe_ptr()))
    um_load_inputs(p, w, ufp(Int(x.unsafe_ptr())))
    um_forward(p, w)
    var src = um_ref(p, w, um_header(p, UH_OUT))
    var made = List[Float32]()
    for k in range(um_header(p, UH_OUTN)):
        made.append(src[unsafe_offset=k])
    _ = len(plan)  # read through their addresses above
    _ = len(ws)
    _ = len(x)
    return made^


def _cube() -> UmRecord:
    """inputs [x (1,)]: x x x."""
    var r = Rec()
    r.put(1)
    r.shape1(1)
    r.put(0)
    r.put(2)
    var none = List[Int]()
    var nf = List[Float32]()
    var a0: List[Int] = [0, 0]
    r.node(4, a0, none, nf)   # node 0 (ref 1): x x
    var a1: List[Int] = [1, 0]
    r.node(4, a1, none, nf)   # node 1 (ref 2): x x x
    r.put(1)
    r.put(2)
    r.shape1(1)
    return UmRecord(r.xi.copy(), r.xf.copy(), List[Float32](), ProgramLiterals(), String("cube"))


def _turned() -> UmRecord:
    """inputs [x (2,)], parameters [A (2, 2)]: (x A) * x."""
    var r = Rec()
    r.put(1)
    r.shape1(2)
    r.put(1)
    r.shape2(2, 2)
    r.put(4)
    var none = List[Int]()
    var nf = List[Float32]()
    var row: List[Int] = [1, 2]
    var a0: List[Int] = [0]
    r.node(14, a0, row, nf)   # node 0 (ref 1): x as a row
    var a1: List[Int] = [1, -1]
    r.node(1, a1, none, nf)   # node 1 (ref 2): x A
    var a2: List[Int] = [2, 1]
    r.node(4, a2, none, nf)   # node 2 (ref 3): (x A) * x
    var line: List[Int] = [0, 2]
    var a3: List[Int] = [3]
    r.node(33, a3, line, nf)  # node 3 (ref 4): as a vector
    r.put(1)
    r.put(4)
    r.shape1(2)
    var A: List[Float32] = [1.0, 2.0, 0.0, 1.0]
    return UmRecord(r.xi.copy(), r.xf.copy(), A^, ProgramLiterals(), String("turned"))


def check_cube() raises:
    var x: List[Float32] = [2.0]
    var f = _cube()
    var first = RecordSlopes(f).derived(0, 0, 1, False, False)
    var second = RecordSlopes(first).derived(0, 0, 1, False, False)
    var third = RecordSlopes(second).derived(0, 0, 1, False, False)
    var wanted: List[Float32] = [8.0, 12.0, 12.0, 6.0]
    var found = List[Float32]()
    found.extend(_at(f, x))
    found.extend(_at(first, x))
    found.extend(_at(second, x))
    found.extend(_at(third, x))
    require(len(found) == 4, "cube: each of the four programs answers one value")
    for k in range(4):
        require(found[k] == wanted[k], "cube: derivative " + String(k) + " is " + String(found[k]) + ", not " + String(wanted[k]))


def check_product() raises:
    var f = _turned()
    var x: List[Float32] = [2.0, 3.0]
    var y = _at(f, x)
    require(len(y) == 2 and y[0] == Float32(4) and y[1] == Float32(21), "product: the program itself")
    var slopes = RecordSlopes(f)
    require(slopes.numbers == 2 and slopes.values == 2, "product: two numbers and two values")
    var pulled = slopes.weighed(0, 2)  # (x, u)
    var with_u: List[Float32] = [2.0, 3.0, 1.0, 10.0]
    var back = _at(pulled, with_u)
    require(len(back) == 2 and back[0] == Float32(64) and back[1] == Float32(100), "product: u' J is " + String(back[0]) + ", " + String(back[1]))
    var pushed = RecordSlopes(pulled).weighed(2, 2)  # (x, u, v): the slope in u
    for turn in range(2):
        var u = Float32(0) if turn == 0 else Float32(7)
        var with_v: List[Float32] = [2.0, 3.0, u, u, 1.0, 10.0]
        var along = _at(pushed, with_v)
        require(len(along) == 2 and along[0] == Float32(4) and along[1] == Float32(106),
                "product: J v is " + String(along[0]) + ", " + String(along[1]) + " at u = " + String(u))


def run_checks() raises:
    check_cube()
    check_product()
