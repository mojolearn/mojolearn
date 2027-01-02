# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE JACOBIAN OF A SAVED PROGRAM AT A POINT AS A LINEAR OPERATOR (operator_jacobian): no entry of it is formed. For f of m values over x, n numbers, and
args, the operator's two products are two programs, derived from f's record by the reverse pass the rules use (optimize/record_slopes.mojo, a leaf: nothing of autograd's rules or of the verification comes with it):

  J^T u    g(x, args, u) = sum_i u_i df_i / dx, f's own slopes weighed by u
  J v      g is linear in u, so its slopes in u weighed by v are sum_j v_j dg_j / du_i = (J v)_i: a reverse pass over a reverse pass, whatever u
           is; it is 0

Both take the vector first and then x's and args' numbers, which the operator holds as its programs' args (operators/words.mojo ON_PROGRAM). So everything a
solve does with an operator over programs holds for this one: each product is a few launches, a solver's args= gives another point, and the gradient of a
solve in args is the gradient in x and in args.

Host code, once a call; no launch; no state."""
from autograd.program_literals import ProgramLiterals
from optimize.fn_shared import opt_objective_record
from optimize.record_slopes import ProgramRecord, RecordSlopes, record_arranged
from operators.words import operator_program
from usermodel.lower import um_pull_plan, um_record_asked, um_widen_plan


def _others(first: Int, count: Int) -> List[Int]:
    """`first`, then the inputs 0 .. count - 1."""
    var order: List[Int] = [first]
    for k in range(count):  # small-loop(the program's inputs)
        order.append(k)
    return order^


def operator_of_jacobian[W: DType](handle: Int, x: List[Scalar[W]], args: List[Scalar[W]]) raises -> List[UInt32]:
    """The words of the operator of the UserObjective `handle`'s program (module note), of numbers W: float32, or float64 as its 64 bits, which
    has no gradient in args."""
    var where = String("mojolearn.sparse.linalg.operator_jacobian")
    var record = opt_objective_record(handle, where, String("f must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
    if um_record_asked(record.ints, where).asks:
        raise Error("ValueError: " + where + ": the program of f calls functions of the library, whose products cannot run inside a solve's launches")
    var slopes = RecordSlopes(record)
    var n = len(x)
    var m = slopes.values
    if slopes.numbers != n + len(args) or n < 1:
        raise Error("ValueError: " + where + ": the program of f takes " + String(slopes.numbers) + " numbers; x holds " + String(n) + " and args "
                    + String(len(args)))
    var own = len(ProgramRecord(record.ints).inputs)
    var pulled = slopes.weighed(0, n)  # (the program's inputs, u)
    var pushed = RecordSlopes(pulled).weighed(slopes.numbers, m)  # (the program's inputs, u, v)
    var wide = ProgramLiterals()
    var adjoint = record_arranged(pulled, _others(own, own), -1)
    var forward = record_arranged(pushed, _others(own + 1, own), own)
    var held = x.copy()
    held.extend(args.copy())
    var ahead = forward.lowered(List[Int](), wide)
    comptime if W == DType.uint64:
        var others = ProgramLiterals()
        var back = adjoint.lowered(List[Int](), others)
        return operator_program[DType.uint64](m, n, um_widen_plan(ahead, wide), um_widen_plan(back, others), List[UInt64](),
                                              rebind[List[UInt64]](held))
    else:
        var back = adjoint.lowered(List[Int](), wide)
        return operator_program[DType.float32](m, n, ahead, back, um_pull_plan(forward, m), rebind[List[Float32]](held))
