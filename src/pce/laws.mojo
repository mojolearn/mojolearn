# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A JOINT LAW'S MAPS, POINT BY POINT ON THE CALL'S COLUMN: from the unit cube to the law and back, draws, and the gradients of the
two maps. No law is compiled here: a variable's quantiles, tails and densities are steps of its law (core/dist_law_run.mojo), run by
the laws' own unit on the arrays of the call where they lie.

  inverse   x_d = F_d^-1(u_d); of dependent variables y = L z, z_d = Phi^-1(u_d), x_d = F_d^-1(Phi(y_d))
  forward   its inverse, Rosenblatt's transformation: u_d = F_d(x_d); of dependent variables u_d = Phi(z_d), L z = y,
            y_d = Phi^-1(F_d(x_d)), which is x_d's conditional distribution given the variables before it
  draws     the inverse of the uniforms of one counter-based stream, number d n + i for variable d of draw i
Gradients: dx / du = 1 / f(x), and through L with phi(y) / f(x) and 1 / phi(z) on its two sides.

CARE: once a call: one run of the laws' unit a variable, no value read home. No state."""
from core.cell_call import CellCall
from core.d64_words import D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dw
from core.device_write import DEVICE_ARRAY_BIT
from core.dist_law_cells import DLC_EXP, DLC_UNIFORM
from core.dist_law_run import GIVEN_LOWER, LawRun, Spread, law_density, law_quantile, law_tails
from core.dist_law_words import DL_MAGIC
from core.fn_entry_kit import FN_F64
from core.law_codes import ST_NORM
from core.native_descriptor_abi import NativeDescriptorCall
from pce.cells import PC_LOWER, PC_LOWER_SOLVE, PC_RATIO, PceCells
from pce.words import Joint, joint_words

#: what is asked of the variables' laws
comptime ASK_QUANTILE = 0
comptime ASK_TAIL = 1
comptime ASK_DENSITY = 2


def _asked[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, x: Int, y: Int, n: Int, ask: Int,
                         compute: NativeDescriptorCall) raises:
    """Row d (n numbers) of array x through variable d's law into row d of array y, for every variable."""
    for d in range(joint.variables()):  # driver-loop: over the variables
        var run = LawRun()
        var law = joint.law(d)
        law.place = run.array_of(joint.laws[d])
        var at = run.array(call.place(x) + 8 * d * n, n, DEVICE)
        var size: List[Int] = [n]
        var over = Spread(1, size^)
        var answer: Int
        if ask == ASK_QUANTILE:
            answer = law_quantile(run, law, over, at, GIVEN_LOWER)
        elif ask == ASK_TAIL:
            answer = law_tails(run, law, over, at, False).low
        else:
            var log = law_density(run, law, over, at)
            answer = run.hold(n)
            run.cell(DLC_EXP, n, log, answer)
        var kept = run.copy_of(answer, n)
        run.answer(kept, call.place(y) + 8 * d * n, n)
        comptime if DEVICE:
            run.out_word = FN_F64 | DEVICE_ARRAY_BIT
        run.run(compute)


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
    if not joint.dependent():
        _asked[DEVICE](call, joint, u, x, n, ASK_QUANTILE, compute)
        return
    var normal = _normals(joint.variables())
    var z = call.room(joint.variables() * n)
    _asked[DEVICE](call, normal, u, z, n, ASK_QUANTILE, compute)
    var y = _through[PC_LOWER, 0, DEVICE](call, joint, z, n)
    var tails = call.room(joint.variables() * n)
    _asked[DEVICE](call, normal, y, tails, n, ASK_TAIL, compute)
    _asked[DEVICE](call, joint, tails, x, n, ASK_QUANTILE, compute)


def joint_forward[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, x: Int, u: Int, n: Int,
                                compute: NativeDescriptorCall) raises:
    """The uniforms of the points x (D, n), into array u."""
    if not joint.dependent():
        _asked[DEVICE](call, joint, x, u, n, ASK_TAIL, compute)
        return
    var normal = _normals(joint.variables())
    var tails = call.room(joint.variables() * n)
    _asked[DEVICE](call, joint, x, tails, n, ASK_TAIL, compute)
    var y = call.room(joint.variables() * n)
    _asked[DEVICE](call, normal, tails, y, n, ASK_QUANTILE, compute)
    var z = _through[PC_LOWER_SOLVE, 0, DEVICE](call, joint, y, n)
    _asked[DEVICE](call, normal, z, u, n, ASK_TAIL, compute)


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


def joint_pull[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, at: Int, grad: Int, to: Int, n: Int, forward: Bool,
                             compute: NativeDescriptorCall) raises:
    """The gradient in what a map is given, `at`, from the gradient `grad` of its answer, into array `to`; `forward`: of the forward
    map, else of the inverse one."""
    var count = joint.variables() * n
    var other = call.room(count)
    if forward:
        joint_forward[DEVICE](call, joint, at, other, n, compute)
    else:
        joint_inverse[DEVICE](call, joint, at, other, n, compute)
    var x = at if forward else other
    var u = other if forward else at
    var f = call.room(count)
    _asked[DEVICE](call, joint, x, f, n, ASK_DENSITY, compute)
    if not joint.dependent():
        var ones = call.says(List[UInt64](length=count, fill=D64_ONE))
        if forward:
            call.run[PC_RATIO](count, 4, 0, grad, f, ones, to, 0)
        else:
            call.run[PC_RATIO](count, 4, 0, grad, ones, f, to, 0)
        return
    var normal = _normals(joint.variables())
    var z = call.room(count)
    _asked[DEVICE](call, normal, u, z, n, ASK_QUANTILE, compute)
    var of_z = call.room(count)
    _asked[DEVICE](call, normal, z, of_z, n, ASK_DENSITY, compute)
    var y = _through[PC_LOWER, 0, DEVICE](call, joint, z, n)
    var of_y = call.room(count)
    _asked[DEVICE](call, normal, y, of_y, n, ASK_DENSITY, compute)
    var held = call.room(count)
    var ones = call.says(List[UInt64](length=count, fill=D64_ONE))
    if forward:
        call.run[PC_RATIO](count, 4, 0, grad, of_z, ones, held, 0)
        var turned = _through[PC_LOWER_SOLVE, 1, DEVICE](call, joint, held, n)
        call.run[PC_RATIO](count, 4, 0, turned, f, of_y, to, 0)
    else:
        call.run[PC_RATIO](count, 4, 0, grad, of_y, f, held, 0)
        var turned = _through[PC_LOWER, 1, DEVICE](call, joint, held, n)
        call.run[PC_RATIO](count, 4, 0, turned, ones, of_z, to, 0)
