# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A JOINT LAW'S MAPS, POINT BY POINT ON THE CALL'S COLUMN: from the unit cube to the law and back, draws, and the gradients of the
two maps. No law is compiled here: a variable's quantiles, tails and densities are steps of its law (core/dist_law_run.mojo), run by
the laws' own unit on the arrays of the call where they lie (`asked_of`, which the rules of quadrature.mojo ask too).

  inverse   x_d = F_d^-1(u_d); of dependent variables y = L z, z_d = Phi^-1(u_d), x_d = F_d^-1(Phi(y_d))
  forward   its inverse, Rosenblatt's transformation: u_d = F_d(x_d); of dependent variables u_d = Phi(z_d), L z = y,
            y_d = Phi^-1(F_d(x_d)), which is x_d's conditional distribution given the variables before it
  draws     the inverse of the uniforms of one counter-based stream, number d n + i for variable d of draw i
Between F_d and Phi a probability goes as its two tails, and the quantile is taken of the smaller one: the lower tail by itself is 1
past eight deviations, where the numbers of the other variables still turn on it.
Gradients: dx / du = 1 / f(x), and through L with phi(y) / f(x) and 1 / phi(z) on its two sides.

CARE: once a call: one run of the laws' unit a law (`_asked`), no value read home. No state."""
from core.cell_call import CellCall
from core.d64_words import D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dw
from core.device_write import DEVICE_ARRAY_BIT
from core.dist_law_cell_words import DLC_EXP, DLC_UNIFORM
from core.dist_law_run import GIVEN_LOWER, LawRun, Pair, Spread, law_density, law_ends, law_quantile, law_tails, quantile_of_tails
from core.dist_law_words import DL_MAGIC
from core.fn_entry_kit import FN_F64
from core.law_codes import ST_NORM
from core.native_descriptor_abi import NativeDescriptorCall
from pce.cells import PC_LAID, PC_LOWER, PC_LOWER_SOLVE, PC_RATIO, PceCells
from pce.words import Joint, joint_words

#: what is asked of a variable's law
comptime ASK_QUANTILE = 0
comptime ASK_TAIL = 1
comptime ASK_DENSITY = 2
comptime ASK_LOG_DENSITY = 3
comptime ASK_TAILS = 4  # the lower tails, and the upper ones beside them
comptime ASK_FROM_TAILS = 5  # the quantiles of the lower tails given and the upper ones beside them


#: the most numbers of several rows that go through their one law in one run: a run holds some dozens of arrays as long
comptime _TOGETHER = 1 << 22


def asked_of[DEVICE: Bool](joint: Joint, d: Int, x: Int, y: Int, n: Int, ask: Int, compute: NativeDescriptorCall, beside: Int = 0) raises:
    """The n numbers at address x through variable d's law, to address y; `beside`: the address of the upper tails (ASK_TAILS,
    ASK_FROM_TAILS). The addresses are of arrays of the call, on this column (core/cell_call.mojo `CellCall.place`)."""
    var word = FN_F64
    comptime if DEVICE:
        word = FN_F64 | DEVICE_ARRAY_BIT
    var run = LawRun()
    var law = joint.law(d)
    law.place = run.array_of(joint.laws[d])
    var at = run.array(x, n, word)
    var size: List[Int] = [n]
    var over = Spread(1, size^)
    var answer: Int
    if ask == ASK_QUANTILE:
        answer = law_quantile(run, law, over, at, GIVEN_LOWER)
    elif ask == ASK_FROM_TAILS:
        var high = run.array(beside, n, word)
        answer = quantile_of_tails(run, law, over, Pair(at, high), law_ends(run, law))
    elif ask == ASK_TAIL:
        answer = law_tails(run, law, over, at, False).low
    elif ask == ASK_TAILS:
        var tails = law_tails(run, law, over, at, False)
        answer = tails.low
        run.answer(run.copy_of(tails.high, n), beside, n)
    else:
        answer = law_density(run, law, over, at)
        if ask == ASK_DENSITY:
            var log = answer
            answer = run.hold(n)
            run.cell(DLC_EXP, n, log, answer)
    run.answer(run.copy_of(answer, n), y, n)
    comptime if DEVICE:
        run.out_word = word
    run.run(compute)


def same_words(a: List[UInt64], b: List[UInt64]) -> Bool:
    """Whether two laws are one."""
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the words of a law)
        if a[k] != b[k]:
            return False
    return True


def _asked[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, x: Int, y: Int, n: Int, ask: Int,
                         compute: NativeDescriptorCall, beside: Int = 0) raises:
    """Row d (n numbers) of array x through variable d's law into row d of array y, for every variable; `beside`: the array of the
    upper tails. Variables of one law that stand side by side (the standard normals all do) are one run over their rows."""
    var d = 0
    while d < joint.variables():  # driver-loop: over the laws of the variables
        var past = d + 1
        while (past < joint.variables() and (past + 1 - d) * n <= _TOGETHER
               and same_words(joint.laws[past], joint.laws[d])):  # small-loop(the variables)
            past += 1
        var row = 8 * d * n
        asked_of[DEVICE](joint, d, call.place(x) + row, call.place(y) + row, (past - d) * n, ask, compute, call.place(beside) + row)
        d = past


def _normals(variables: Int) raises -> Joint:
    """As many standard normal variables."""
    var law: List[UInt64] = [
        dw(Float64(DL_MAGIC)), D64_ONE, D64_ONE, dw(Float64(ST_NORM)), D64_ZERO, dw(2.0), D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO,
        D64_NEG_INF, D64_INF,
    ]
    var laws = List[List[UInt64]]()
    for _ in range(variables):  # small-loop(the variables)
        laws.append(law.copy())
    var none = List[UInt64]()
    return Joint(joint_words(laws, none), String("dist"))


def _through[CELL: Int, KIND: Int, DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, a: Int, n: Int) raises -> Int:
    """L, its transpose or an inverse of either applied at every point of array a."""
    var variables = joint.variables()
    var numbers: List[UInt64] = [UInt64(variables), UInt64(n)]
    numbers.extend(joint.lower.copy())
    var p = call.says(numbers^)
    var made = call.room(variables * n)
    call.run[CELL, KIND](n if CELL == PC_LOWER_SOLVE else variables * n, 2 * variables * (variables if CELL == PC_LOWER_SOLVE else 1),
                         p, a, 0, 0, made, 0)
    return made


def joint_inverse[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, u: Int, x: Int, n: Int,
                                compute: NativeDescriptorCall) raises:
    """The points of the uniforms u (D, n), into array x."""
    _ = _inverse_kept[DEVICE](call, joint, u, x, n, compute)


def _inverse_kept[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, u: Int, x: Int, n: Int,
                                compute: NativeDescriptorCall) raises -> Tuple[Int, Int]:
    """`joint_inverse`; the arrays of z and of y = L z it made on the way (of dependent variables), which its gradient reads."""
    if not joint.dependent():
        _asked[DEVICE](call, joint, u, x, n, ASK_QUANTILE, compute)
        return (0, 0)
    var count = joint.variables() * n
    var normal = _normals(joint.variables())
    var z = call.room(count)
    _asked[DEVICE](call, normal, u, z, n, ASK_QUANTILE, compute)
    var y = _through[PC_LOWER, 0, DEVICE](call, joint, z, n)
    var low = call.room(count)
    var high = call.room(count)
    _asked[DEVICE](call, normal, y, low, n, ASK_TAILS, compute, high)
    _asked[DEVICE](call, joint, low, x, n, ASK_FROM_TAILS, compute, high)
    return (z, y)


def joint_forward[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, x: Int, u: Int, n: Int,
                                compute: NativeDescriptorCall) raises:
    """The uniforms of the points x (D, n), into array u."""
    _ = _forward_kept[DEVICE](call, joint, x, u, n, compute)


def _forward_kept[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, x: Int, u: Int, n: Int,
                                compute: NativeDescriptorCall) raises -> Tuple[Int, Int]:
    """`joint_forward`, and z and y as `_inverse_kept`."""
    if not joint.dependent():
        _asked[DEVICE](call, joint, x, u, n, ASK_TAIL, compute)
        return (0, 0)
    var count = joint.variables() * n
    var normal = _normals(joint.variables())
    var low = call.room(count)
    var high = call.room(count)
    _asked[DEVICE](call, joint, x, low, n, ASK_TAILS, compute, high)
    var y = call.room(count)
    _asked[DEVICE](call, normal, low, y, n, ASK_FROM_TAILS, compute, high)
    var z = _through[PC_LOWER_SOLVE, 0, DEVICE](call, joint, y, n)
    _asked[DEVICE](call, normal, z, u, n, ASK_TAIL, compute)
    return (z, y)


def joint_draws[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, x: Int, n: Int, seed: UInt64,
                              compute: NativeDescriptorCall) raises:
    """n draws of the law, into array x (D, n)."""
    var count = joint.variables() * n
    var u = call.room(count)
    var run = LawRun()
    var low = run.hold(count)
    var high = run.hold(count)
    var word = run.constant(seed, 1)
    run.cell(DLC_UNIFORM, count, word, low, 0, high)
    run.answer(low, call.place(u), count)
    comptime if DEVICE:
        run.out_word = FN_F64 | DEVICE_ARRAY_BIT
    run.run(compute)
    joint_inverse[DEVICE](call, joint, u, x, n, compute)


def _ones[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], count: Int) raises -> Int:
    """An array of ones, written where the call runs."""
    var made = call.room(count)
    call.run[PC_LAID](count, 1, call.says([UInt64(0), UInt64(1)]), call.says([D64_ONE]), 0, 0, made, 0)
    return made


struct Pulled(ImplicitlyCopyable, Movable):
    """The arrays (D, n) that a pull through a map made on its way: the points x, and of dependent variables z and the gradient in
    y = L z (0: independent)."""
    var x: Int
    var z: Int
    var y_grad: Int

    def __init__(out self, x: Int, z: Int, y_grad: Int):
        self.x = x
        self.z = z
        self.y_grad = y_grad


def joint_pull[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, at: Int, grad: Int, to: Int, n: Int, forward: Bool,
                             compute: NativeDescriptorCall) raises -> Pulled:
    """The gradient in what a map is given, `at`, from the gradient `grad` of its answer, into array `to`; `forward`: of the forward
    map, else of the inverse one."""
    var count = joint.variables() * n
    var other = call.room(count)
    var kept = (_forward_kept[DEVICE](call, joint, at, other, n, compute) if forward
                else _inverse_kept[DEVICE](call, joint, at, other, n, compute))
    var x = at if forward else other
    var f = call.room(count)
    _asked[DEVICE](call, joint, x, f, n, ASK_DENSITY, compute)
    if not joint.dependent():
        var ones = _ones[DEVICE](call, count)
        if forward:
            call.run[PC_RATIO](count, 4, 0, grad, f, ones, to, 0)
        else:
            call.run[PC_RATIO](count, 4, 0, grad, ones, f, to, 0)
        return Pulled(x, 0, 0)
    # (the map's own z and y: of the forward one they come from its tails, whose digits a uniform near 1 has lost)
    var z = kept[0]
    var normal = _normals(joint.variables())
    var of_z = call.room(count)
    _asked[DEVICE](call, normal, z, of_z, n, ASK_DENSITY, compute)
    var of_y = call.room(count)
    _asked[DEVICE](call, normal, kept[1], of_y, n, ASK_DENSITY, compute)
    var held = call.room(count)
    var ones = _ones[DEVICE](call, count)
    if forward:
        call.run[PC_RATIO](count, 4, 0, grad, of_z, ones, held, 0)
        var turned = _through[PC_LOWER_SOLVE, 1, DEVICE](call, joint, held, n)
        call.run[PC_RATIO](count, 4, 0, turned, f, of_y, to, 0)
        return Pulled(x, z, turned)
    else:
        call.run[PC_RATIO](count, 4, 0, grad, of_y, f, held, 0)
        var turned = _through[PC_LOWER, 1, DEVICE](call, joint, held, n)
        call.run[PC_RATIO](count, 4, 0, turned, ones, of_z, to, 0)
        return Pulled(x, z, held)
