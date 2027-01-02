# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE COUPLING FUNCTIONS: the table "mojolearn.coupling.functions.v2" (core/schema/functions/coupling.json), one entry on every
column; coupling/words.mojo states the request.

  0 transfer_matrix       a field on one mesh as a field on another: a csr matrix (coupling/transfer.mojo)
  1 transfer_matrix_vjp   its gradient in both meshes' points
  2 coupled_program       two programs and their exchange as one right-hand side, or two weak forms as one (coupling/record.mojo)
  3 solve_coupled         two programs advanced in windows, exchanging at their ends (coupling/solve.mojo)
  4 solve_coupled_vjp     its gradient in the start, args, the first reads and the numbers of the transfers and of the participants' matrices

No Python function is called. Once a call; no state."""
from autograd.program_literals import ProgramLiterals
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_floats, f5_ints, f5_lent_text, f5_mint, f5_rank_shape, f5_shape_text
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from coupling.ask import CoupledAsk, coupling_refused
from coupling.record import joined_form, joined_program
from coupling.solve import CoupledSlopes, coupled_gradient, coupled_solve
from coupling.transfer import transfer_back_fields, transfer_fields
from coupling.words import A_GRAD_INTERFACE, A_GRAD_Y, COUPLING_ADDRESSES, COUPLING_FLOATS, COUPLING_INTS, I_JOINED_PART, I_PATH, PART_DIAGONAL, T_PATH
from usermodel.lower import UmRecord
from usermodel.record_save import um_record_answer

comptime COUPLING_FN_ABI = "mojolearn.coupling.functions.v2"
comptime COUPLING_FN_TRANSFER = 0
comptime COUPLING_FN_TRANSFER_VJP = 1
comptime COUPLING_FN_PROGRAM = 2
comptime COUPLING_FN_SOLVE = 3
comptime COUPLING_FN_SOLVE_VJP = 4
comptime COUPLING_FN_OPERATION_COUNT = 5
comptime COUPLING_FN_OPERATIONS = "0 transfer_matrix -;1 transfer_matrix_vjp -;2 coupled_program -;3 solve_coupled -;4 solve_coupled_vjp -"

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST


def _program(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """coupled_program."""
    var ask = CoupledAsk(a, q, f, String("mojolearn.coupling.coupled_program"), True)
    if ask.gdim > 0:
        var form = joined_form(ask.people[0], ask.people[1], ask.gdim, q[unsafe_offset=I_JOINED_PART] == PART_DIAGONAL, ask.args_count)
        _answered(form, a, q, result)
        return
    var record = joined_program(ask.people[0], ask.people[1], ask.to_first.dense(ask.where), ask.to_second.dense(ask.where), ask.args_count)
    _answered(record, a, q, result)


def _answered(record: UmRecord, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """A program as the answer, and in the file asked for."""
    var wide = ProgramLiterals()
    _ = record.lowered(List[Int](), wide)  # (refused here, where it is made, in the lowering's words)
    um_record_answer(f5_lent_text(a[unsafe_offset=T_PATH], q[unsafe_offset=I_PATH]), record, result)


def _slope(a: F5IntPtr, q: F5IntPtr, k: Int, count: Int, ask: CoupledAsk, name: String, of: String) raises -> Int:
    """The given gradient in an answer, its shape checked."""
    if a[unsafe_offset=k] == 0:
        return 0
    var wanted = List[Int]()
    if ask.is_batch:
        wanted.append(ask.members)
    wanted.append(count)
    wanted.append(len(ask.times))
    var given = f5_rank_shape(q, 10 * k + 1, 10 * k + 2)
    var same = len(given) == len(wanted)
    for e in range(len(wanted)):  # small-loop(the axes)
        same = same and given[e] == wanted[e]
    if not same:
        raise coupling_refused(ask.where, name + " has the shape of solve_coupled's " + of + ", " + f5_shape_text(wanted) + ", got " + f5_shape_text(given))
    return a[unsafe_offset=k]


def _gradient(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """solve_coupled_vjp."""
    var ask = CoupledAsk(a, q, f, String("mojolearn.coupling.solve_coupled_vjp"), False)
    var slopes = CoupledSlopes()
    slopes.y = _slope(a, q, A_GRAD_Y, ask.n, ask, "grad_y", "y")
    slopes.y_there = on_device(q[unsafe_offset=10 * A_GRAD_Y])
    slopes.interface = _slope(a, q, A_GRAD_INTERFACE, ask.reads, ask, "grad_interface", "interface")
    slopes.interface_there = on_device(q[unsafe_offset=10 * A_GRAD_INTERFACE])
    if slopes.y == 0 and slopes.interface == 0:
        raise Error("TypeError: " + ask.where + ": give grad_y, the gradient in solve_coupled's y, or grad_interface, or both")
    if ask.transfer_gradients and ((ask.to_first.given and not ask.to_first.ordered) or (ask.to_second.given and not ask.to_second.ordered)):
        raise coupling_refused(ask.where, "transfer_gradients answers in the order of a csr matrix' stored numbers: give to_first and to_second as csr matrices")
    if ask.solved():
        f5_mint(coupled_gradient[_DEVICE, True](ask, slopes), result)
    else:
        f5_mint(coupled_gradient[_DEVICE, False](ask, slopes), result)


def _solution(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """solve_coupled."""
    var ask = CoupledAsk(a, q, f, String("mojolearn.coupling.solve_coupled"), False)
    if ask.solved():
        f5_mint(coupled_solve[_DEVICE, True](ask), result)
    else:
        f5_mint(coupled_solve[_DEVICE, False](ask), result)


def coupling_fn_entry_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.coupling.functions.v2" (module note)."""
    try:
        if na != COUPLING_ADDRESSES or np != COUPLING_INTS or nf != COUPLING_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn coupling entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == COUPLING_FN_TRANSFER:
            f5_mint(transfer_fields(a, q), result)
        elif operation == COUPLING_FN_TRANSFER_VJP:
            f5_mint(transfer_back_fields(a, q), result)
        elif operation == COUPLING_FN_PROGRAM:
            _program(a, q, f, result)
        elif operation == COUPLING_FN_SOLVE:
            _solution(a, q, f, result)
        elif operation == COUPLING_FN_SOLVE_VJP:
            _gradient(a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn coupling entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
