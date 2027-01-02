# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF mojolearn.integrate's equation systems: the table "mojolearn.integrate.equations.v1"
(core/schema/functions/integrate_equations.json), one entry on every column.

  0 equation_system   1 system_state   2 system_parameter   3 system_variable   4 system_equations   5 system_component   6 system_connect
  7 system_structure  8 system_describe   9 system_compile   10 system_program   11 system_names   12 system_jac_sparsity   13 system_dimensions
  14 system_conserve   15 system_conserved

Every function is one of EquationSystem's or EquationModel's methods in the form every language calls (the schema's "objects" name each: a method
is its function with the object's array in front); none is a second way to do what another does.

WHERE IT RUNS. A model's equations are its structure, a few words read and written on the host of every library; no array of data is among them. The
graph functions that system_structure, system_describe and system_compile ask (equations/structure.mojo), and of an index reduction the QR factorization
and the root of the start (equations/asked.mojo), run on the library's own device; the whole-number elimination that finds conserved quantities is host work of
the kinetics family's. The
program a compiled system is runs wherever the solver that takes it does.

THE REQUEST: an array its address (A_*), its rank and its extents (I_*); a text its address and its length; a setting an int or a float (F_*).
Once per call; no state."""
from core.float_text import schema_infinity
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_lent_text, f5_mint, f5_rank_shape, f5_text_field
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U32, MEMBER_U8
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from equations.compiled import (
    Compiled, FORM_IMPLICIT, Model, PART_CONSERVED, PART_EQUATIONS, PART_OBSERVED, PART_PROJECTION, described, model_of, model_read, model_words, single_of,
)
from equations.conserved import Conserved
from equations.dimensions import DECLARED, Dimensions, INFERRED, units_checked, units_of_roots
from equations.named import Chosen, Observed, Places, free_program
from equations.orders import Orders
from equations.reduction import REDUCE_PROJECTED, REDUCE_STABILIZED, Start, index_reduced, projection_rows, selection_row, start_values
from equations.structure import INDEX_SINGULAR, Structure
from equations.system import PARAMETER, STATE, Symbol, System, VARIABLE, system_new, system_read, system_words
from usermodel.lower import UmRecord
from usermodel.record_save import um_record_answer

comptime EQ_FN_ABI = "mojolearn.integrate.equations.v1"
comptime EQ_FN_SYSTEM = 0
comptime EQ_FN_STATE = 1
comptime EQ_FN_PARAMETER = 2
comptime EQ_FN_VARIABLE = 3
comptime EQ_FN_EQUATIONS = 4
comptime EQ_FN_COMPONENT = 5
comptime EQ_FN_CONNECT = 6
comptime EQ_FN_STRUCTURE = 7
comptime EQ_FN_DESCRIBE = 8
comptime EQ_FN_COMPILE = 9
comptime EQ_FN_PROGRAM = 10
comptime EQ_FN_NAMES = 11
comptime EQ_FN_JAC_SPARSITY = 12
comptime EQ_FN_DIMENSIONS = 13
comptime EQ_FN_CONSERVE = 14
comptime EQ_FN_CONSERVED = 15
comptime EQ_FN_OPERATION_COUNT = 16
comptime EQ_FN_OPERATIONS = "0 equation_system -;1 system_state -;2 system_parameter -;3 system_variable -;4 system_equations -;5 system_component -;6 system_connect -;7 system_structure -;8 system_describe -;9 system_compile -;10 system_program -;11 system_names -;12 system_jac_sparsity -;13 system_dimensions -;14 system_conserve -;15 system_conserved -"
comptime EQ_FN_ADDRESSES = 8
comptime EQ_FN_INTS = 40
comptime EQ_FN_FLOATS = 3

# ---- the arrays, the texts
comptime A_SYSTEM = 0
comptime A_COMPONENT = 1
comptime A_MODEL = 2
comptime T_NAME = 3
comptime T_UNIT = 4
comptime T_SECOND = 5
comptime T_EQUATIONS = 6
comptime T_PATH = 7
# ---- the ints: of array k its rank at 9 k and its extents from 9 k + 1 on
comptime I_NAME = 27
comptime I_UNIT = 28
comptime I_SECOND = 29
comptime I_EQUATIONS = 30
comptime I_EQUATIONS_COUNT = 31
comptime I_PATH = 32
comptime I_PORT = 33
comptime I_PART = 34
comptime I_SIMPLIFY = 35
comptime I_OF = 36
# ---- system_compile's own: index_reduction; `fixed` is its text T_EQUATIONS, `initial_names` its text T_SECOND, `initial` its array A_COMPONENT
comptime I_REDUCTION = 37
comptime I_NAMES_COUNT = 38
comptime I_CONSERVED = 39
# ---- system_program's own: `free` is its text T_EQUATIONS, `fixed` its text T_SECOND, `fixed_values` its array A_COMPONENT, `observed` its text T_NAME
comptime I_OBSERVED_COUNT = 39
# ---- the floats
comptime F_VALUE = 0
comptime F_LOWER = 1
comptime F_UPPER = 2
# ---- system_compile's
comptime F_ALPHA = 0
comptime F_BETA = 1
comptime F_TIME = 2


def _words(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[UInt32]:
    """The words of array k; none for one that is not given."""
    if a[unsafe_offset=k] == 0:
        return List[UInt32]()
    return f5_lent[DType.uint32](a[unsafe_offset=k], f5_count(f5_rank_shape(q, 9 * k, 9 * k + 1)))


def _text(a: F5IntPtr, q: F5IntPtr, address: Int, length: Int) raises -> String:
    return f5_lent_text(a[unsafe_offset=address], q[unsafe_offset=length])


def _listed(a: F5IntPtr, q: F5IntPtr, address: Int, length: Int, count: Int) raises -> List[String]:
    """A list of texts of the call (the equations, names): one text, or several with "\\x1f" between them."""
    var found = List[String]()
    var joined = _text(a, q, address, length)
    if q[unsafe_offset=count] == 0:
        return found^
    for part in joined.split("\x1f"):  # small-loop(the texts given)
        found.append(String(part))
    return found^


def _one(name: String, words: List[UInt32]) raises -> List[ResultArray]:
    var field = f5_field(name, MEMBER_U32, List[Int](length=1, fill=len(words)), False)
    f5_fill(field, words)
    var fields = List[ResultArray]()
    fields.append(field^)
    return fields^


def _wholes(name: String, values: List[Int], rank: Int) raises -> ResultArray:
    """Whole numbers, a line (rank 1) or one (rank 0)."""
    var shape = List[Int]()
    if rank == 1:
        shape.append(len(values))
    var field = f5_field(name, MEMBER_I64, shape, False)
    var words = List[Int64](capacity=len(values))
    for k in range(len(values)):  # small-loop(a label an equation)
        words.append(Int64(values[k]))
    f5_fill(field, words)
    return field^


def _singles(name: String, values: List[Float32], shape: List[Int]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_F32, shape, False)
    f5_fill(field, values)
    return field^


def _doubles(name: String, values: List[Float64]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_F64, List[Int](length=1, fill=len(values)), False)
    f5_fill(field, values)
    return field^


# ---------------------------------------------------------------- the declarations


def _declared(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[ResultArray]:
    """equation_system and what adds to a system: the system that then is."""
    if operation == EQ_FN_SYSTEM:
        return _one("system", system_words(system_new(_text(a, q, T_NAME, I_NAME), where)))
    var s = system_read(_words(a, q, A_SYSTEM), where)
    if operation == EQ_FN_EQUATIONS:
        var texts = _listed(a, q, T_EQUATIONS, I_EQUATIONS, I_EQUATIONS_COUNT)
        if len(texts) == 0:
            raise Error("ValueError: " + where + ": give an equation, 'D(x) == v', or a list of them")
        s.equate(texts, where)
    elif operation == EQ_FN_COMPONENT:
        s.include(_text(a, q, T_NAME, I_NAME), system_read(_words(a, q, A_COMPONENT), where), where)
    elif operation == EQ_FN_CONNECT:
        s.connect(_text(a, q, T_NAME, I_NAME), _text(a, q, T_SECOND, I_SECOND), where)
    elif operation == EQ_FN_CONSERVE:
        s.conserve(_text(a, q, T_NAME, I_NAME), _text(a, q, T_SECOND, I_SECOND), where)
    else:
        var kind = PARAMETER if operation == EQ_FN_PARAMETER else (STATE if operation == EQ_FN_STATE else VARIABLE)
        var name = _text(a, q, T_NAME, I_NAME)
        var value = f[unsafe_offset=F_VALUE]
        var lower = f[unsafe_offset=F_LOWER] if kind == PARAMETER else -schema_infinity()
        var upper = f[unsafe_offset=F_UPPER] if kind == PARAMETER else schema_infinity()
        if not (abs(value) < schema_infinity()):
            raise Error("ValueError: " + where + ": the value of '" + name + "' must be a finite number")
        if not (lower <= value and value <= upper):
            raise Error("ValueError: " + where + ": the value of '" + name + "' must lie between its bounds lower and upper")
        var port = q[unsafe_offset=I_PORT] if kind == VARIABLE else 0
        s.declare(Symbol(name^, kind, port, value, lower, upper, _text(a, q, T_UNIT, I_UNIT)), where)
    return _one("system", system_words(s))


# ---------------------------------------------------------------- the structure


def _structure(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[ResultArray]:
    """system_structure."""
    var s = system_read(_words(a, q, A_SYSTEM), where)
    var t = Structure(s)
    var names = s.names()
    var count = len(t.rows)
    var wide = len(t.unknowns)
    var texts = List[String](capacity=count)
    var algebraic = List[UInt8](capacity=count)
    var place = List[Int](length=len(s.symbols), fill=-1)
    for k in range(len(t.variables)):  # small-loop(the variables)
        place[t.variables[k]] = k
    var incidence = List[Float32](length=count * wide, fill=Float32(0))
    var occurrence = List[Float32](length=count * len(t.variables), fill=Float32(0))
    for e in range(count):  # driver-loop: over the equations
        texts.append(s.equation_text(e, names))
        algebraic.append(UInt8(1) if t.algebraic(e) else UInt8(0))
        for k in range(len(t.rows[e])):  # small-loop(an equation's unknowns)
            incidence[e * wide + t.rows[e][k]] = Float32(1)
        for k in range(len(t.held[e])):  # small-loop(an equation's symbols)
            occurrence[e * len(t.variables) + place[t.held[e][k] // 2]] += Float32(1 + t.held[e][k] % 2)
    var unknowns = List[String](capacity=wide)
    for c in range(wide):  # small-loop(the unknowns)
        unknowns.append(t.unknown_text(c, names))
    var variables = List[String](capacity=len(t.variables))
    for k in range(len(t.variables)):  # small-loop(the variables)
        variables.append(names[t.variables[k]].copy())
    var fields = List[ResultArray]()
    fields.append(f5_text_field("equations", texts, 1))
    fields.append(f5_text_field("unknowns", unknowns, 1))
    fields.append(f5_text_field("variables", variables, 1))
    fields.append(_singles("incidence", incidence, [count, wide]))
    fields.append(_singles("occurrence", occurrence, [count, len(t.variables)]))
    fields.append(_wholes("matching", t.matching, 1))
    fields.append(_wholes("subsystem", t.subsystem, 1))
    fields.append(_wholes("block", t.block, 1))
    var flags = f5_field("algebraic", MEMBER_U8, List[Int](length=1, fill=count), False)
    f5_fill(flags, algebraic)
    fields.append(flags^)
    var times = List[Int](length=count, fill=-1)
    var highest = List[Int](length=len(t.variables), fill=-1)
    var index = t.index
    if index >= 0:
        var orders = Orders(len(s.symbols), t)
        index = orders.index
        times = orders.times.copy()
        highest = orders.highest.copy()
    fields.append(_wholes("structural_index", [index], 0))
    fields.append(_wholes("differentiations", times, 1))
    fields.append(_wholes("orders", highest, 1))
    fields.append(_wholes("loose_unknowns", t.loose(), 1))
    fields.append(_wholes("excess_equations", t.excess(), 1))
    var said: List[String] = [t.words(s)]
    fields.append(f5_text_field("message", said, 0))
    return fields^


def _dimensions(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[ResultArray]:
    """system_dimensions (equations/dimensions.mojo)."""
    var s = system_read(_words(a, q, A_SYSTEM), where)
    var d = Dimensions(s, where)
    var units = List[String](capacity=len(s.symbols))
    var origins = List[String](capacity=len(s.symbols))
    for k in range(len(s.symbols)):  # small-loop(the symbols)
        units.append(s.symbols[k].unit.copy())
        origins.append(String("declared") if d.origins[k] == DECLARED else (String("inferred") if d.origins[k] == INFERRED else String("unknown")))
    var fits = List[UInt8](capacity=len(d.problems))
    for e in range(len(d.problems)):  # small-loop(the equations)
        fits.append(UInt8(1) if d.problems[e].byte_length() == 0 else UInt8(0))
    var fields = List[ResultArray]()
    fields.append(f5_text_field("equations", d.equations, 1))
    fields.append(f5_text_field("left", d.left, 1))
    fields.append(f5_text_field("right", d.right, 1))
    var flags = f5_field("consistent", MEMBER_U8, List[Int](length=1, fill=len(fits)), False)
    f5_fill(flags, fits)
    fields.append(flags^)
    fields.append(f5_text_field("problems", d.problems, 1))
    fields.append(f5_text_field("names", d.names, 1))
    fields.append(f5_text_field("units", units, 1))
    fields.append(f5_text_field("dimensions", d.measures, 1))
    fields.append(f5_text_field("origins", origins, 1))
    return fields^


def _conserved(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[ResultArray]:
    """system_conserved (equations/conserved.mojo). Whether the equations show a declared quantity conserved is read from the compiled system, where there is
    one: a system that is not determined, or of an index above 1, shows nothing of it."""
    var s = system_read(_words(a, q, A_SYSTEM), where)
    var t = Structure(s)
    var c = Conserved(s, t)
    var scales = units_checked(s, where)
    if c.declared > 0 and (t.index == 0 or t.index == 1):
        var solved = Compiled(s, t, scales, True, where)
        c.show(s, solved)
    var names = s.names()
    var texts = List[String](capacity=len(c.roots))
    var declared = List[UInt8](capacity=len(c.roots))
    var shown = List[UInt8](capacity=len(c.roots))
    for k in range(len(c.roots)):  # small-loop(the quantities)
        texts.append(s.pool.text(c.roots[k], names, s.time))
        declared.append(UInt8(1) if k < c.declared else UInt8(0))
        shown.append(UInt8(1) if c.shown[k] else UInt8(0))
    var fields = List[ResultArray]()
    fields.append(f5_text_field("names", c.names, 1))
    fields.append(f5_text_field("expressions", texts, 1))
    fields.append(f5_text_field("units", units_of_roots(s, c.roots, where), 1))
    var first = f5_field("declared", MEMBER_U8, List[Int](length=1, fill=len(declared)), False)
    f5_fill(first, declared)
    fields.append(first^)
    var second = f5_field("shown", MEMBER_U8, List[Int](length=1, fill=len(shown)), False)
    f5_fill(second, shown)
    fields.append(second^)
    return fields^


# ---------------------------------------------------------------- a system compiled


def _scaled(s: System, symbols: List[Int], scales: List[Float64], which: Int) -> List[Float64]:
    """Of each symbol its value (0), its lower (1) or upper bound (2) in the SI's unit, or its scale (3)."""
    var made = List[Float64](capacity=len(symbols))
    for k in range(len(symbols)):  # small-loop(the symbols)
        ref one = s.symbols[symbols[k]]
        var scale = scales[symbols[k]]
        if which == 3:
            made.append(scale)
        else:
            made.append((one.value if which == 0 else (one.lower if which == 1 else one.upper)) * scale)
    return made^


def _narrow(s: System, symbols: List[Int], values: List[Float64], where: String) raises -> List[Float32]:
    """The values of symbols as the float32 numbers a solver takes."""
    var made = List[Float32](capacity=len(values))
    for k in range(len(values)):  # small-loop(the numbers of a model)
        made.append(single_of(values[k], "the value of '" + s.symbols[symbols[k]].name + "' in the SI's unit", where))
    return made^


def _compile(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[ResultArray]:
    """system_compile. A system of index above 1, or one whose start is to be found (`fixed`), goes through equations/reduction.mojo first, and from
    there on is a system like every other; any other is not touched by it."""
    var fixed = _listed(a, q, T_EQUATIONS, I_EQUATIONS, I_EQUATIONS_COUNT)
    var named = _listed(a, q, T_SECOND, I_SECOND, I_NAMES_COUNT)
    var values = List[Float64]()
    if a[unsafe_offset=A_COMPONENT] != 0:
        values = f5_lent[DType.float64](a[unsafe_offset=A_COMPONENT], f5_count(f5_rank_shape(q, 9 * A_COMPONENT, 9 * A_COMPONENT + 1)))
    var start = Start(fixed^, named^, values^, f[unsafe_offset=F_TIME])
    var method = q[unsafe_offset=I_REDUCTION]
    var alpha = f[unsafe_offset=F_ALPHA] if method == REDUCE_STABILIZED else 0.0
    var beta = f[unsafe_offset=F_BETA] if method == REDUCE_STABILIZED else 0.0
    if method == REDUCE_STABILIZED and not (alpha > 0.0 and beta > 0.0 and max(alpha, beta) < schema_infinity()):
        raise Error("ValueError: " + where + ": alpha and beta must be finite and above 0: at 0 what a constraint is off by does not die out")
    if not (abs(start.time) < schema_infinity()):
        raise Error("ValueError: " + where + ": t0 must be a finite number")
    var s = system_read(_words(a, q, A_SYSTEM), where)
    if len(s.left) == 0:
        raise Error("ValueError: " + where + ": the system has no equation")
    var t = Structure(s)
    if t.index == INDEX_SINGULAR:
        raise Error("ValueError: " + where + ": " + t.words(s))
    var scales = units_checked(s, where)
    var least = -1                 # the program `selection`, and that of `projection`
    var projected = List[Int]()
    var simplify = q[unsafe_offset=I_SIMPLIFY] != 0
    var kept = List[Conserved]()   # what is conserved, read from the equations as they were declared
    var units = List[String]()
    if q[unsafe_offset=I_CONSERVED] != 0:
        kept.append(Conserved(s, t))
        units = units_of_roots(s, kept[0].roots, where)
    var c: Compiled
    if t.index == 2 or len(start.fixed) > 0:
        var r = index_reduced(s, t, scales, method, alpha, beta, start, where)
        var of_one = Structure(s)
        if of_one.index != 0 and of_one.index != 1:  # (what stood in an equation fell out of its derivative)
            raise Error("ValueError: " + where + ": the equations differentiated in time still do not determine every unknown: " + of_one.words(s))
        c = Compiled(s, of_one, scales, simplify, where)
        least = selection_row(s.pool, r, c)
        if method == REDUCE_PROJECTED and len(r.constraints) > 0:
            projected = projection_rows(s, r, c, where)
    else:
        start_values(s, t, scales, start, where)
        c = Compiled(s, t, scales, simplify, where)
    var n = len(c.states)
    var rows = List[Int]()         # the conserved quantities' expressions, and their names
    var said = List[String]()
    if len(kept) > 0 and len(kept[0].roots) > 0:
        var names = s.names()
        rows = kept[0].rows(s.pool, c, names, s.time, where)
        said = kept[0].names.copy()
    var made = model_of(s, c, projected, least, rows, said, units, where)
    var fields = _one("model", model_words(made))
    fields.append(_wholes("form", [c.form], 0))
    fields.append(_singles("y0", _narrow(s, c.states, _scaled(s, c.states, scales, 0), where), [n]))
    fields.append(_singles("args", _narrow(s, c.args, _scaled(s, c.args, scales, 0), where), [len(c.args)]))
    fields.append(_doubles("args_lower", _scaled(s, c.args, scales, 1)))
    fields.append(_doubles("args_upper", _scaled(s, c.args, scales, 2)))
    fields.append(_doubles("y_scale", _scaled(s, c.states, scales, 3)))
    fields.append(_doubles("args_scale", _scaled(s, c.args, scales, 3)))
    fields.append(_doubles("observed_scale", _scaled(s, c.observed, scales, 3)))
    var mass = c.mass()
    var sides: List[Int] = [n, n]
    if len(mass) == 0:
        sides = [0, 0]
    fields.append(_singles("mass", mass, sides))
    return fields^


def _jac_sparsity(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[ResultArray]:
    """system_jac_sparsity: a csr matrix of ones, in the form pde.method_of_lines_sparsity answers one."""
    var m = model_read(_words(a, q, A_MODEL), where)
    var n = len(m.states)
    var nnz = len(m.to)
    var fields = List[ResultArray]()
    var formats: List[String] = [String("csr")]
    fields.append(f5_text_field("format", formats, 0))
    fields.append(_wholes("shape", [n, n], 1))
    fields.append(_wholes("nnz", [nnz], 0))
    fields.append(_singles("data", List[Float32](length=nnz, fill=Float32(1)), [nnz]))
    var indices = f5_field("indices", MEMBER_I32, [nnz], False)
    f5_fill(indices, m.to)
    fields.append(indices^)
    var indptr = f5_field("indptr", MEMBER_I32, [n + 1], False)
    f5_fill(indptr, m.first)
    fields.append(indptr^)
    return fields^


def _named_program(a: F5IntPtr, q: F5IntPtr, mut m: Model, part: Int, free: List[String], fixed: List[String], watched: List[String],
                   where: String) raises -> UmRecord:
    """The equations, or what is `watched` (none: every observed variable), over y and the free numbers of args alone (equations/named.mojo)."""
    var values = List[Float64]()
    if a[unsafe_offset=A_COMPONENT] != 0:
        values = f5_lent[DType.float64](a[unsafe_offset=A_COMPONENT], f5_count(f5_rank_shape(q, 9 * A_COMPONENT, 9 * A_COMPONENT + 1)))
    var places = Places(m, where)
    var chosen = Chosen(m, places, free, fixed, values, where)
    for j in range(len(chosen.free)):  # small-loop(the free numbers)
        if len(free) + len(fixed) == 0:
            chosen.scale[j] = 1.0  # (none was named: args are the model's own, in the SI's units)
        if chosen.free[j] < len(m.states):
            raise Error("ValueError: " + where + ": '" + chosen.names[j] + "' is a state: a program takes the states in y, and their start is its solver's y0")
    if chosen.starts_held:
        raise Error("ValueError: " + where + ": fixed names a state: a program takes the states in y, and their start is its solver's y0")
    if part == PART_EQUATIONS:
        var rows = m.rows[m.which(PART_EQUATIONS)].copy()
        var rated = m.form == FORM_IMPLICIT
        return free_program(m, chosen, rows, rated, where)
    var asked = watched.copy() if len(watched) > 0 else m.observed.copy()
    if len(asked) == 0:
        raise Error("ValueError: " + where + ": the system has no observed variable: every one of its unknowns is in y")
    var seen = Observed(m, places, asked, where)
    return free_program(m, chosen, seen.roots, False, where)


def _program(a: F5IntPtr, q: F5IntPtr, result: Int, where: String) raises:
    """system_program."""
    var m = model_read(_words(a, q, A_MODEL), where)
    var part = q[unsafe_offset=I_PART]
    var which = m.which(part)
    var free = _listed(a, q, T_EQUATIONS, I_EQUATIONS, I_EQUATIONS_COUNT)
    var fixed = _listed(a, q, T_SECOND, I_SECOND, I_NAMES_COUNT)
    var watched = _listed(a, q, T_NAME, I_NAME, I_OBSERVED_COUNT)
    if len(watched) > 0 and part != PART_OBSERVED:
        raise Error("ValueError: " + where + ": observed says what part='observed' answers, and part is another")
    if len(free) + len(fixed) + len(watched) > 0 and part <= PART_OBSERVED:
        um_record_answer(_text(a, q, T_PATH, I_PATH), _named_program(a, q, m, part, free, fixed, watched, where), result)
        return
    if len(free) + len(fixed) > 0:
        raise Error("ValueError: " + where + ": free and fixed are for the parts 'equations' and 'observed'")
    if which >= 0:
        um_record_answer(_text(a, q, T_PATH, I_PATH), m.written(which, where), result)
        return
    if part == PART_OBSERVED:
        raise Error("ValueError: " + where + ": the system has no observed variable: every one of its unknowns is in y")
    if part == PART_PROJECTION:
        raise Error("ValueError: " + where + ": the system has no projection: it was not compiled with index_reduction='projection', or no constraint had to be "
                    + "differentiated")
    if part == PART_CONSERVED:
        raise Error("ValueError: " + where + ": the system has no program of conserved quantities: it was not compiled with conserved=True, or none was declared "
                    + "and none found")
    raise Error("ValueError: " + where + ": the system has no selection: no state was chosen among others when it was compiled")


def _names(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[ResultArray]:
    """system_names."""
    var m = model_read(_words(a, q, A_MODEL), where)
    var of = q[unsafe_offset=I_OF]
    var first = 0
    var names = m.states.copy()
    if of == 1:
        first = len(m.states)
        names = m.args.copy()
    elif of == 2:
        first = len(m.states) + len(m.args)
        names = m.observed.copy()
    elif of == 3:
        first = len(m.states) + len(m.args) + len(m.observed)
        names = m.conserved.copy()
    var units = List[String](capacity=len(names))
    for k in range(len(names)):  # small-loop(the names)
        units.append(m.units[first + k].copy())
    var fields = List[ResultArray]()
    fields.append(f5_text_field("names", names, 1))
    fields.append(f5_text_field("units", units, 1))
    return fields^


def _where(operation: Int) -> String:
    var names: List[String] = ["EquationSystem", "EquationSystem.state", "EquationSystem.parameter", "EquationSystem.variable", "EquationSystem.equations",
                               "EquationSystem.component", "EquationSystem.connect", "EquationSystem.structure", "EquationSystem.describe",
                               "EquationSystem.compile", "EquationModel.to_program", "EquationModel.names", "EquationModel.jac_sparsity",
                               "EquationSystem.dimensions", "EquationSystem.conserve", "EquationSystem.conserved"]
    return "mojolearn.integrate." + names[operation]


def equations_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                          sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.integrate.equations.v1" (module note)."""
    try:
        if na != EQ_FN_ADDRESSES or np != EQ_FN_INTS or nf != EQ_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn equations entry: the request layout differs")
        if operation < 0 or operation >= EQ_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn equations entry: unknown operation " + String(operation))
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        var where = _where(operation)
        if operation == EQ_FN_PROGRAM:
            _program(a, q, result, where)
            return 0
        var fields: List[ResultArray]
        if operation <= EQ_FN_CONNECT or operation == EQ_FN_CONSERVE:
            fields = _declared(operation, a, q, f, where)
        elif operation == EQ_FN_STRUCTURE:
            fields = _structure(a, q, where)
        elif operation == EQ_FN_DESCRIBE:
            var s = system_read(_words(a, q, A_SYSTEM), where)
            var said: List[String] = [described(s, where)]
            fields = List[ResultArray]()
            fields.append(f5_text_field("description", said, 0))
        elif operation == EQ_FN_COMPILE:
            fields = _compile(a, q, f, where)
        elif operation == EQ_FN_JAC_SPARSITY:
            fields = _jac_sparsity(a, q, where)
        elif operation == EQ_FN_DIMENSIONS:
            fields = _dimensions(a, q, where)
        elif operation == EQ_FN_CONSERVED:
            fields = _conserved(a, q, where)
        else:
            fields = _names(a, q, where)
        f5_mint(fields^, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
