# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize's hess AND fmin_ncg's fhess AS A PROGRAM (lane w1432): the caller's program answers the whole Hessian H(x, args), n x n values by rows,
or one line of them. The methods that read products of it with a vector take a program q(x, p, args) (optimize/given_product.mojo), which is H's own
nodes and three more: q = reshape(H, (n, n)) @ reshape(p, (n, 1)), as n values. dogleg and trust-exact read H itself.

A program that calls functions of the library is refused: these solves evaluate H where the objective is evaluated, by the point evaluator. Its
product can be given as hessp, which the rounds of such a solve replay.

CARE: host code over a small program's words, once a call. State: none. Unsafe memory operations: none."""
from autograd.program_literals import ProgramLiterals
from optimize.record_slopes import ProgramRecord
from optimize.sensitivity_program import _Joined, _RESHAPE_N, _placed, _size
from usermodel.lower import UmRecord, um_record_asked


def hessian_lowered(record: UmRecord, n: Int, numbers: Int, whole: Bool, name: String, where: String) raises -> List[Float32]:
    """The plan of the Hessian's program `record` (`whole`), or of its product with a vector, before args (`numbers` of them) are bound;
    refused in words where the program is another. `name`: the argument that gave it."""
    if um_record_asked(record.ints, where).asks:
        raise Error("ValueError: " + where + ": the program of " + name + " calls functions of the library, which these solves do not evaluate; "
                    + "give the product with a vector as " + ("fhess_p" if name == "fhess" else "hessp") + ", or neither")
    var h = ProgramRecord(record.ints)
    var rest = 0
    for k in range(1, len(h.inputs)):  # small-loop(the program's inputs)
        rest += _size(h.inputs[k])
    if len(h.inputs) < 1 or _size(h.inputs[0]) != n or rest != numbers or _size(h.answer_dims) != n * n:
        raise Error("ValueError: " + where + ": the program of " + name + " takes x, " + String(n) + " numbers, then args' " + String(numbers)
                    + ", and answers the " + String(n * n) + " of the Hessian, by rows")
    var rounded = ProgramLiterals()
    if whole:
        return record.lowered(List[Int](), rounded)
    var made = _Joined(record)
    made.r.inputs.insert(1, [n])
    if made.r.version != 1:
        made.r.kinds.insert(1, 0)
    var given: List[Int] = [0]
    for k in range(1, len(h.inputs)):  # small-loop(the program's inputs: p stands before args)
        given.append(k + 1)
    var at = List[Int](length=len(h.nodes), fill=0)
    made.write(h, record.floats, 0, given, List[Bool](length=len(h.nodes), fill=True), at)
    var matrix = made.shaped(_placed(h.answer, 0, given, at), n, n)
    var column = made.shaped(1, n, 1)
    made.r.answer = made.node(_RESHAPE_N, [made.times(matrix, column)], [0, n])
    made.r.answer_dims = [n]
    var joined = UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())
    return joined.lowered(List[Int](), rounded)
