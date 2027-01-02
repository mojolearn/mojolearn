# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE METHOD OF LINES: the table "mojolearn.mol.functions.v1" (core/schema/functions/pde_lines.json), one entry on every
column; mol/words.mojo states the request.

  0 method_of_lines            the semi-discrete program, as the three arrays a UserObjective takes
  1 method_of_lines_sparsity   the places its Jacobian fills, a csr matrix

Both answers are structures, made on the host and read there by what takes them: a program is lowered on the host, and integrate.solve_ivp reads
jac_sparsity on the host. The numbers of a solution are not among them. No state; once per call."""
from core.d64_words import D64, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dmul, dsub, dto_f32, dw
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_lent_text, f5_mint, f5_rank_shape, f5_shape_text, f5_text_field
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from autograd.program_literals import ProgramLiterals
from mol.build import MolPrograms, mol_program
from mol.places import MolPlaces
from mol.record import MolGiven
from mol.statement import TERM_PLACE, TERM_VALUE, MolStatement, axis_name, mol_term
from mol.stencils import MolEnd, mol_end
from mol.words import (
    A_BOUNDS, A_COEFFICIENTS, A_VALUES, A_X, END_PERIODIC, F_SPEED, I_BOUNDARY, I_BOUNDARY_COUNT, I_BOUNDARY_PROGRAM, I_COMPONENTS, I_FLUX,
    I_FLUX_TERMS, I_FLUX_TERMS_COUNT, I_ORDER, I_PATH, I_PROGRAM, I_SCHEME, I_SPEED_GIVEN, I_TERMS, I_TERMS_COUNT, I_WORD, MOL_ADDRESSES, MOL_FLOATS,
    MOL_INTS, MOL_MOST_AXES, MOL_MOST_ORDER, SCHEME_CENTRAL, T_BOUNDARY, T_FLUX_TERMS, T_PATH, T_TERMS,
)
from optimize.fn_shared import opt_objective_record
from optimize.stepper_call import STEPPER_FLOAT64
from usermodel.lower import um_record_asked
from usermodel.record_save import um_record_answer

comptime MOL_FN_ABI = "mojolearn.mol.functions.v1"
comptime MOL_FN_PROGRAM = 0
comptime MOL_FN_SPARSITY = 1
comptime MOL_FN_OPERATION_COUNT = 2
comptime MOL_FN_OPERATIONS = "0 method_of_lines -;1 method_of_lines_sparsity -"


def _refused(where: String, words: String) -> Error:
    return Error("ValueError: " + where + ": " + words)


def _listed(a: F5IntPtr, q: F5IntPtr, text: Int, length: Int, count: Int) raises -> List[String]:
    """A list of str (its values joined by the unit separator); one str, whose count is 0, is the list of it."""
    var made = List[String]()
    var joined = f5_lent_text(a[unsafe_offset=text], q[unsafe_offset=length])
    if q[unsafe_offset=count] < 1:
        if joined.byte_length() > 0:
            made.append(joined^)
        return made^
    for part in joined.split("\x1f"):  # small-loop(a few names)
        made.append(String(part))
    return made^


def _numbers(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[D64]:
    """Array k, float64, as words."""
    var given = f5_lent[DType.float64](a[unsafe_offset=k], f5_count(f5_rank_shape(q, 10 * k + 1, 10 * k + 2)))
    var words = List[D64](capacity=len(given))
    for e in range(len(given)):  # admission: an axis' nodes, or a few numbers
        words.append(dw(given[e]))
    return words^


def _by_side(a: F5IntPtr, q: F5IntPtr, k: Int, sides: Int, each: Int, name: String, where: String) raises -> List[D64]:
    """Numbers of the boundaries, `each` a side: one for all of them, one a side, or `each` a side; none given: 0."""
    var made = List[D64](length=sides * each, fill=D64_ZERO)
    if a[unsafe_offset=k] == 0:
        return made^
    var shape = f5_rank_shape(q, 10 * k + 1, 10 * k + 2)
    var given = _numbers(a, q, k)
    var one = len(shape) == 0
    var by_side = len(shape) == 1 and shape[0] == sides
    var by_each = each > 1 and len(shape) == 2 and shape[0] == sides and shape[1] == each
    if not (one or by_side or by_each):
        raise _refused(where, name + " is one number, or one for each of the " + String(sides) + " ends (x low, x high, then y's and z's), "
                       + ("or a row of " + String(each) + " for each, " if each > 1 else "") + "got shape " + f5_shape_text(shape))
    for s in range(sides):  # small-loop(the boundaries)
        for c in range(each):  # small-loop(the components)
            made[s * each + c] = given[0 if one else (s if by_side else s * each + c)]
    return made^


def _at_node(place: D64, node: D64, beside: D64) -> D64:
    """A boundary's place; the last node's where they are less than a thousandth of a step apart, which is rounding (0.1 as a float32 number is
    above 0.1): a ghost mirrored there would stand on the node."""
    return node if dgt(dmul(dw(1.0e-3), dabs(dsub(beside, node))), dabs(dsub(node, place))) else place


def _grid(a: F5IntPtr, q: F5IntPtr, mut s: MolStatement) raises:
    """The nodes of every axis and what holds at its ends."""
    var where = s.where.copy()
    for k in range(MOL_MOST_AXES):  # small-loop(the axes)
        if a[unsafe_offset=A_X + k] == 0:
            continue
        if k > s.axes():
            raise _refused(where, axis_name(k) + " is given without " + axis_name(s.axes()))
        var shape = f5_rank_shape(q, 10 * k + 1, 10 * k + 2)
        if len(shape) != 1 or shape[0] < 2:
            raise _refused(where, axis_name(k) + " is the nodes' places along one axis, at least two, got shape " + f5_shape_text(shape))
        var x = _numbers(a, q, k)
        for i in range(1, len(x)):  # admission: the axis' nodes
            if not dgt(x[i], x[i - 1]):
                raise _refused(where, "the nodes' places in " + axis_name(k) + " must rise from each to the next")
        var single = True  # (the caller's float32 numbers reach this as float64 ones: each is one)
        for i in range(len(x)):  # admission: as above
            single = single and deq(dw(Float64(dto_f32(x[i]))), x[i])
        s.x.append(x^)
        s.single.append(single)
    var axes = s.axes()
    if axes == 0:
        raise Error("TypeError: " + where + ": x is required")
    var words = _listed(a, q, T_BOUNDARY, I_BOUNDARY, I_BOUNDARY_COUNT)
    var count = len(words)
    if count == 0 and a[unsafe_offset=T_BOUNDARY] != 0:  # (an empty text or list; None is the default)
        _ = mol_end("", where)
    if count != 0 and count != 1 and count != axes and count != 2 * axes:
        raise _refused(where, "boundary names one condition, one for each axis or one for each end, x low, x high, then y's and z's: "
                       + String(2 * axes) + " here, got " + String(count))
    var bounds = List[D64]()
    if a[unsafe_offset=A_BOUNDS] != 0:
        var shape = f5_rank_shape(q, 10 * A_BOUNDS + 1, 10 * A_BOUNDS + 2)
        if not ((len(shape) == 2 and shape[0] == axes and shape[1] == 2) or (axes == 1 and len(shape) == 1 and shape[0] == 2)):
            raise _refused(where, "bounds holds the two ends of each axis, (" + String(axes) + ", 2), got shape " + f5_shape_text(shape))
        bounds = _numbers(a, q, A_BOUNDS)
    var coefficients = _by_side(a, q, A_COEFFICIENTS, 2 * axes, 1, "boundary_coefficients", where)
    for k in range(axes):  # small-loop(the axes)
        var kinds: List[Int] = [END_PERIODIC, END_PERIODIC]
        for e in range(2):  # small-loop(the two ends)
            if count > 0:
                kinds[e] = mol_end(words[0 if count == 1 else (2 * k + e if count == 2 * axes else k)], where)
        if (kinds[0] == END_PERIODIC) != (kinds[1] == END_PERIODIC):
            raise _refused(where, axis_name(k) + " is periodic at one end and not at the other")
        ref x = s.x[k]
        var n = len(x)
        var low = x[0]
        var high = x[n - 1]
        if len(bounds) > 0:
            low = bounds[2 * k]
            high = bounds[2 * k + 1]
            if kinds[0] != END_PERIODIC:
                low = _at_node(low, x[0], x[1])
                high = _at_node(high, x[n - 1], x[n - 2])
            if not dgt(high, low) or dgt(low, x[0]) or dgt(x[n - 1], high):
                raise _refused(where, "the nodes of " + axis_name(k) + " lie between its two bounds, the lower one first")
        elif kinds[0] == END_PERIODIC:  # (one more step closes the period of an axis of equal steps)
            high = dadd(low, dmul(ddiv(dsub(x[n - 1], x[0]), dfrom_int(n - 1)), dfrom_int(n)))
        s.low.append(MolEnd(kinds[0], low, coefficients[2 * k]))
        s.high.append(MolEnd(kinds[1], high, coefficients[2 * k + 1]))


def _stated(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, var where: String) raises -> MolStatement:
    """The equation of a call."""
    var s = MolStatement(where^)
    _grid(a, q, s)
    var order = q[unsafe_offset=I_ORDER]
    if order < 2 or order > MOL_MOST_ORDER or order % 2 != 0:
        raise _refused(s.where, "order is 2, 4, 6 or 8, got " + String(order))
    s.order = order
    s.scheme = q[unsafe_offset=I_SCHEME]
    s.components = q[unsafe_offset=I_COMPONENTS]
    if s.components < 1:
        raise _refused(s.where, "n_components must be at least 1")
    var words = _listed(a, q, T_TERMS, I_TERMS, I_TERMS_COUNT)
    var has_rate = q[unsafe_offset=I_PROGRAM] != 0
    s.has_flux = q[unsafe_offset=I_FLUX] != 0
    if not has_rate and not s.has_flux:
        raise Error("TypeError: " + s.where + ": give program, the rate of u, or flux, or both")
    if not has_rate and len(words) > 0:
        raise _refused(s.where, "terms are what program reads, and no program is given")
    if has_rate and len(words) == 0:
        words.append(String("u"))
    for k in range(len(words)):  # small-loop(the terms)
        s.terms.append(mol_term(words[k], s.axes(), s.where))
    words = _listed(a, q, T_FLUX_TERMS, I_FLUX_TERMS, I_FLUX_TERMS_COUNT)
    if not s.has_flux:
        if len(words) > 0:
            raise _refused(s.where, "flux_terms are what flux reads, and no flux is given")
        return s^
    if len(words) == 0:
        words.append(String("u"))
    for k in range(len(words)):  # small-loop(the terms)
        var t = mol_term(words[k], s.axes(), s.where)
        if t.kind != TERM_VALUE and t.kind != TERM_PLACE:
            raise _refused(s.where, "flux_terms are u and the nodes' places: a flux that a derivative of u makes, as diffusion's, is a term of program")
        s.flux_terms.append(t^)
    if s.scheme == SCHEME_CENTRAL:
        if order == MOL_MOST_ORDER:
            raise _refused(s.where, "a central flux has order 2, 4 or 6")
    else:
        if q[unsafe_offset=I_SPEED_GIVEN] == 0:
            raise _refused(s.where, "a flux needs wave_speed, a number at least as large as the largest size of its derivative in u, or scheme='central'")
        var speed = f[unsafe_offset=F_SPEED]
        if not (speed >= 0.0) or not (speed < 1.0e30):
            raise _refused(s.where, "wave_speed must be a finite number that is not negative")
        s.speed = speed
    return s^


def _given(handle: Int, name: String, where: String, mut to: List[MolGiven]) raises:
    """A caller's program by its UserObjective, where one is given."""
    if handle == 0:
        return
    var record = opt_objective_record(handle, where, name + " must be a mojolearn.optimize.UserObjective")
    if um_record_asked(record.ints, record.what).asks:
        raise Error("NotImplementedError: " + where + ": " + name + " calls a function of the library, which the operations of a grid can not be set "
                    + "around: write it from the operations of mojolearn.ops")
    to.append(MolGiven(record))


def _program(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """method_of_lines."""
    var where = String("mojolearn.pde.method_of_lines")
    var s = _stated(a, q, f, where.copy())
    s.wide = q[unsafe_offset=I_WORD] == STEPPER_FLOAT64
    var values = _by_side(a, q, A_VALUES, 2 * s.axes(), s.components, "boundary_values", where)
    var programs = MolPrograms()
    _given(q[unsafe_offset=I_PROGRAM], "program", where, programs.rate)
    _given(q[unsafe_offset=I_FLUX], "flux", where, programs.flux)
    _given(q[unsafe_offset=I_BOUNDARY_PROGRAM], "boundary_program", where, programs.ends)
    if len(programs.ends) > 0 and a[unsafe_offset=A_VALUES] != 0:
        raise _refused(where, "give boundary_values, the numbers, or boundary_program, and not both")
    var record = mol_program(s^, programs, values^)
    var wide = ProgramLiterals()
    _ = record.lowered(List[Int](), wide)  # (refused here, where it is made, in the lowering's words)
    um_record_answer(f5_lent_text(a[unsafe_offset=T_PATH], q[unsafe_offset=I_PATH]), record, result)


def _sparsity(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """method_of_lines_sparsity."""
    var s = _stated(a, q, f, String("mojolearn.pde.method_of_lines_sparsity"))
    var places = MolPlaces(s)
    var nnz = places.nnz()
    var fields = List[ResultArray]()
    var formats: List[String] = [String("csr")]
    fields.append(f5_text_field(String("format"), formats, 0))
    var shape = f5_field("shape", MEMBER_I64, [2], False)
    var sides: List[Int64] = [Int64(places.n), Int64(places.n)]
    f5_fill(shape, sides)
    fields.append(shape^)
    var count = f5_field("nnz", MEMBER_I64, List[Int](), False)
    var held: List[Int64] = [Int64(nnz)]
    f5_fill(count, held)
    fields.append(count^)
    var ones = f5_field("data", MEMBER_F32, [nnz], False)
    f5_fill(ones, List[Float32](length=nnz, fill=Float32(1)))
    fields.append(ones^)
    var indices = f5_field("indices", MEMBER_I32, [nnz], False)
    f5_fill(indices, places.indices)
    fields.append(indices^)
    var indptr = f5_field("indptr", MEMBER_I32, [places.n + 1], False)
    f5_fill(indptr, places.indptr)
    fields.append(indptr^)
    f5_mint(fields^, result)


def mol_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.mol.functions.v1" (module note)."""
    try:
        if na != MOL_ADDRESSES or np != MOL_INTS or nf != MOL_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn mol entry: the request layout differs")
        if operation == MOL_FN_PROGRAM:
            _program(f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        elif operation == MOL_FN_SPARSITY:
            _sparsity(f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        else:
            raise Error("RuntimeError: mojolearn mol entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
