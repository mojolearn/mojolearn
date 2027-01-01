# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of mojolearn.sindy and what is read from it: the objects made of their settings, the objects read back, and the samples of a
call. Host, once a call; no state.

THE REQUEST: of array k its address at address k, its dtype word at int 10 k, its rank at 10 k + 1 and its extents from 10 k + 2 on (A_*); a text
its address and its length (T_*, I_*); a setting an int (I_*) or a float (F_*)."""
from std.memory import bitcast
from core.device_lent import lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_ints, f5_lent, f5_lent_text, f5_rank_shape, f5_shape_text
from core.member_dtypes import MEMBER_F64
from optimize.fn_shared import opt_objective_record
from sindy.library import (
    FUNCTION_WORDS, SindyLibrary, function_code, library_expand, library_join, library_joined, pack_op, pack_open, pack_text,
    pack_whole, packed_of, unpack_whole,
)
from sindy.run import SindyData, SindyDerivative, SindyRule
from sindy.words import (
    DF_FINITE, DF_SMOOTHED, DF_SPECTRAL, DF_SPLINE, DF_TREND, LB_CONCAT, LB_FOURIER, LB_FUNCTIONS, LB_PDE, LB_POLYNOMIAL, LB_PROGRAM, LB_TENSOR, LB_WEAK,
    OF_BAGGING, OF_COLS, OF_DROP, OF_FIRST, OF_KIND, OF_MAX_ITER, OF_MEAN, OF_MODELS, OF_NORMALIZE, OF_ORDER, OF_REPLACE, OF_ROWS, OF_SECOND, OF_SEED,
    OF_SUBSET, OF_TOL, OF_UNBIAS, OP_CONSTRAINED, OP_FIELDS, OP_FROLS, OP_MIOSR, OP_SR3, OP_SSR, OP_STLSQ, PK_DERIVATIVE, PK_LEN, PK_LIBRARY,
    PK_OPTIMIZER, SINDY_MOST_WINDOW,
)
from usermodel.lower import UmRecord, um_plan_header, um_record_asked
from usermodel.packing import number_at, number_put
from usermodel.words import UH_OUTN

# ---- the arrays
comptime A_X = 0
comptime A_T = 1
comptime A_SLOPE = 2      # x_dot
comptime A_U = 3
comptime A_COEF = 4
comptime A_LIBRARY = 5
comptime A_OPTIMIZER = 6
comptime A_METHOD = 7
comptime A_GRAD = 8
comptime A_LENGTHS = 9
comptime A_THETA = 10
comptime A_Y = 11
comptime A_START = 12     # initial_guess
comptime A_RULE_LHS = 13
comptime A_RULE_RHS = 14
comptime A_GRID = 15
comptime A_X0 = 16
comptime A_TENSOR = 17
comptime A_INPUTS = 18
comptime A_LIBRARIES = 19 # a list
# ---- the texts
comptime T_FUNCTIONS = 20
comptime T_NAMES = 21
comptime T_FEATURES = 22
comptime T_PATH = 23
comptime SINDY_ADDRESSES = 24
# ---- the ints behind the arrays'
comptime I_DEGREE = 190
comptime I_INTERACTION = 191
comptime I_ONLY = 192
comptime I_BIAS = 193
comptime I_FREQUENCIES = 194
comptime I_SIN = 195
comptime I_COS = 196
comptime I_PROGRAM = 197
comptime I_FUNCTIONS = 198
comptime I_FUNCTIONS_COUNT = 199
comptime I_NAMES = 200
comptime I_NAMES_COUNT = 201
comptime I_DERIVATIVES = 202
comptime I_ORDER = 203
comptime I_D = 204
comptime I_AXIS = 205
comptime I_DROP = 207
comptime I_PERIODIC = 208
comptime I_WINDOW = 209
comptime I_POLYORDER = 210
comptime I_MAX_ITER = 211
comptime I_NORMALIZE = 212
comptime I_UNBIAS = 213
comptime I_KIND = 214
comptime I_BY_FEATURE = 215
comptime I_BAGGING = 217
comptime I_DROPPING = 218
comptime I_MODELS = 219
comptime I_SUBSET_GIVEN = 220
comptime I_SUBSET = 221
comptime I_DROP_COUNT = 222
comptime I_REPLACE = 223
comptime I_MEAN = 224
comptime I_SEED = 225
comptime I_FEATURES = 226
comptime I_FEATURES_COUNT = 227
comptime I_DISCRETE = 229
comptime I_TRANSPOSE = 230
comptime I_PRECISION = 231
comptime I_PATH = 232
comptime I_AS_ARGS = 233
comptime I_INTEGRATOR = 234
comptime I_KAPPA_GIVEN = 235
comptime I_CONTROLS = 236
comptime SINDY_INTS = 240
# ---- the floats
comptime F_FIRST = 0
comptime F_SECOND = 1
comptime F_TOL = 2
comptime F_STEP = 3       # t_default
comptime F_RTOL = 4
comptime F_ATOL = 5
comptime SINDY_FLOATS = 6


def shape_of(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, 10 * k + 1, 10 * k + 2)


def there(a: F5IntPtr, q: F5IntPtr, k: Int) -> Bool:
    """Whether array k was lent on the device."""
    return a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=10 * k])


def refused(where: String, words: String) -> Error:
    return Error("ValueError: mojolearn.sindy." + where + ": " + words)


def _listed(a: F5IntPtr, q: F5IntPtr, text: Int, length: Int, count: Int) raises -> List[String]:
    """A list of str (its values joined by the unit separator)."""
    var made = List[String]()
    if q[unsafe_offset=count] < 1:
        return made^
    var joined = f5_lent_text(a[unsafe_offset=text], q[unsafe_offset=length])
    for part in joined.split("\x1f"):  # small-loop(a few names)
        made.append(String(part))
    return made^


# ---------------------------------------------------------------- the libraries


def make_library(which: Int, a: F5IntPtr, q: F5IntPtr) raises -> List[UInt32]:
    """The array of a library of one of the first five kinds (LB_*)."""
    var words = pack_open(PK_LIBRARY)
    var fields: List[UInt32] = [UInt32(0)]  # (every input)
    if which == LB_POLYNOMIAL:
        var degree = q[unsafe_offset=I_DEGREE]
        if degree < 0:
            raise refused("PolynomialLibrary", "degree must be a nonnegative integer")
        if degree > 64:
            raise refused("PolynomialLibrary", "degree must be at most 64, got " + String(degree))
        if q[unsafe_offset=I_INTERACTION] == 0 and q[unsafe_offset=I_ONLY] != 0:
            raise refused("PolynomialLibrary", "Can't have include_interaction be False and interaction_only be True")
        fields.append(UInt32(degree))
        fields.append(UInt32(1 if q[unsafe_offset=I_INTERACTION] != 0 else 0))
        fields.append(UInt32(1 if q[unsafe_offset=I_ONLY] != 0 else 0))
        fields.append(UInt32(1 if q[unsafe_offset=I_BIAS] != 0 else 0))
    elif which == LB_FOURIER:
        var some = q[unsafe_offset=I_FREQUENCIES]
        if some < 1 or some > 1024:
            raise refused("FourierLibrary", "n_frequencies must be a positive integer, at most 1024")
        if q[unsafe_offset=I_SIN] == 0 and q[unsafe_offset=I_COS] == 0:
            raise refused("FourierLibrary", "include_sin and include_cos cannot both be False")
        fields.append(UInt32(some))
        fields.append(UInt32(1 if q[unsafe_offset=I_SIN] != 0 else 0))
        fields.append(UInt32(1 if q[unsafe_offset=I_COS] != 0 else 0))
    pack_op(words, which, fields)
    return words^


def make_custom(a: F5IntPtr, q: F5IntPtr) raises -> List[UInt32]:
    """CustomLibrary: functions by their names, or a program's numbers."""
    var where = String("CustomLibrary")
    var words = pack_open(PK_LIBRARY)
    var bias = UInt32(1 if q[unsafe_offset=I_BIAS] != 0 else 0)
    var functions = _listed(a, q, T_FUNCTIONS, I_FUNCTIONS, I_FUNCTIONS_COUNT)
    var names = _listed(a, q, T_NAMES, I_NAMES, I_NAMES_COUNT)
    var handle = q[unsafe_offset=I_PROGRAM]
    if (len(functions) == 0) == (handle == 0):
        raise refused(where, "give library_functions, a list of names, or program, a saved program, and not both")
    var fields: List[UInt32] = [UInt32(0), bias]
    if handle == 0:
        if len(names) != 0 and len(names) != len(functions):
            raise refused(where, "library_functions and function_names must have the same number of elements")
        fields.append(UInt32(len(functions)))
        for k in range(len(functions)):  # small-loop(the functions)
            var code = function_code(functions[k])
            if code == 0:
                raise refused(where, "library_functions names " + FUNCTION_WORDS + ", got '" + functions[k] + "'; another function is given as "
                              + "program, a saved mojolearn.ops program: a function of the caller's language is never called")
            fields.append(UInt32(code if code > 0 else -code))
        for k in range(len(functions)):  # small-loop(the functions)
            if len(names) > 0:
                pack_text(fields, names[k])
            else:  # (a power is written as a polynomial's)
                pack_text(fields, functions[k] if function_code(functions[k]) > 0 else String(""))
        pack_op(words, LB_FUNCTIONS, fields)
        return words^
    var record = opt_objective_record(handle, "mojolearn.sindy.CustomLibrary", "program must be a mojolearn.optimize.UserObjective")
    var asked = um_record_asked(record.ints, record.what)
    if asked.asks:
        raise Error("NotImplementedError: mojolearn.sindy.CustomLibrary: the program calls a function of the library, which a feature is not "
                    + "evaluated through: make the table of features in the session that has the program, and give it to sparse_regression")
    var wide = record.given.copy()
    wide.clear()
    var plan = record.lowered(List[Int](), wide)  # (refused here, where it is given, in the lowering's words)
    var count = um_plan_header(plan, UH_OUTN)
    if len(names) != 0 and len(names) != count:
        raise refused(where, "the program answers " + String(count) + " numbers, and function_names has " + String(len(names)))
    return program_words(record, count, names, q[unsafe_offset=I_BIAS] != 0)


def program_words(record: UmRecord, count: Int, names: List[String], bias: Bool) raises -> List[UInt32]:
    """The array of a library that holds one program of `count` answers, over every input; an answer without a name is f0(x), f1(x), .."""
    var words = pack_open(PK_LIBRARY)
    var fields: List[UInt32] = [UInt32(0), UInt32(1 if bias else 0)]
    fields.append(UInt32(count))
    fields.append(UInt32(len(record.ints)))
    fields.append(UInt32(len(record.floats)))
    fields.append(UInt32(len(record.params)))
    fields.append(UInt32(len(record.given.at)))
    for k in range(count):  # small-loop(the numbers it answers)
        pack_text(fields, names[k] if len(names) > 0 else "f" + String(k) + "(x)")
    for k in range(len(record.ints)):  # admission: the program's nodes
        pack_whole(fields, Int(record.ints[k]))
    for k in range(len(record.floats)):  # small-loop(its float arguments)
        fields.append(bitcast[DType.uint32](record.floats[k]))
    for k in range(len(record.params)):  # admission: its numbers
        fields.append(bitcast[DType.uint32](record.params[k]))
    for k in range(len(record.given.at)):  # small-loop(those float32 rounded)
        fields.append(UInt32(record.given.at[k]))
        number_put[DType.uint32](fields, record.given.value[k])
    pack_op(words, LB_PROGRAM, fields)
    return words^


def _library_wrong(where: String) -> String:
    return "mojolearn.sindy." + where + ": a library must be one of mojolearn.sindy's (PolynomialLibrary(...)), or the uint32 array one holds"


def _libraries(a: F5IntPtr, where: String) raises -> List[List[UInt32]]:
    """The libraries of a list (core/function_call.mojo `function_list_table`: their count, then address, columns, dtype and the address of
    [rank, extents] of each)."""
    var made = List[List[UInt32]]()
    if a[unsafe_offset=A_LIBRARIES] == 0:
        raise refused(where, "libraries must hold at least one library")
    var table = f5_ints(a[unsafe_offset=A_LIBRARIES])
    for k in range(table[unsafe_offset=0]):  # small-loop(the libraries)
        var shape = f5_ints(table[unsafe_offset=1 + 4 * k + 3])
        var count = 1
        for e in range(shape[unsafe_offset=0]):  # small-loop(one array's axes)
            count *= shape[unsafe_offset=1 + e]
        made.append(packed_of(table[unsafe_offset=1 + 4 * k], count, PK_LIBRARY, _library_wrong(where)))
    return made^


def make_joined(code: Int, a: F5IntPtr, q: F5IntPtr) raises -> List[UInt32]:
    """ConcatLibrary, TensoredLibrary, and (code 0) GeneralizedLibrary."""
    var where = String("ConcatLibrary") if code == LB_CONCAT else (String("TensoredLibrary") if code == LB_TENSOR else String("GeneralizedLibrary"))
    var libraries = _libraries(a, where)
    var words = pack_open(PK_LIBRARY)
    var many = len(libraries)
    var chosen = List[List[Int]]()
    for _ in range(many):  # small-loop(the libraries)
        chosen.append(List[Int]())
    if code == 0 and a[unsafe_offset=A_INPUTS] != 0:
        # a row a library, its inputs' numbers; a shorter choice repeats one of them, as in the reference
        var shape = shape_of(q, A_INPUTS)
        if len(shape) != 2 or shape[0] != many or shape[1] < 1:
            raise refused(where, "inputs_per_library has a row of input numbers for each of the " + String(many) + " libraries, got shape "
                          + f5_shape_text(shape))
        var numbers = f5_lent[DType.int64](a[unsafe_offset=A_INPUTS], f5_count(shape))
        for k in range(many):  # small-loop(the libraries)
            for e in range(shape[1]):  # small-loop(the inputs)
                var which = Int(numbers[k * shape[1] + e])
                if which < 0:
                    raise refused(where, "inputs_per_library must hold nonnegative input numbers")
                var known = False
                for s in range(len(chosen[k])):  # small-loop(as above)
                    known = known or chosen[k][s] == which
                if not known:
                    chosen[k].append(which)
    for k in range(many):  # small-loop(the libraries)
        library_joined(words, libraries[k], chosen[k], "mojolearn.sindy." + where)
    if code != 0:
        library_join(words, code, many)
        return words^
    var lists = many
    if a[unsafe_offset=A_TENSOR] != 0:
        var shape = shape_of(q, A_TENSOR)
        if len(shape) != 2 or shape[1] != many:
            raise refused(where, "tensor_array has a row a product and a column for each of the " + String(many) + " libraries, got shape "
                          + f5_shape_text(shape))
        var marks = f5_lent[DType.int64](a[unsafe_offset=A_TENSOR], f5_count(shape))
        for r in range(shape[0]):  # small-loop(the products)
            var taken = 0
            for k in range(many):  # small-loop(the libraries)
                var mark = marks[r * many + k]
                if mark != 0 and mark != 1:
                    raise refused(where, "tensor_array holds 0 and 1")
                if mark == 1:
                    library_joined(words, libraries[k], chosen[k], "mojolearn.sindy." + where)
                    taken += 1
            if taken < 2:
                raise refused(where, "a row of tensor_array names at least two libraries")
            library_join(words, LB_TENSOR, taken)
            lists += 1
    library_join(words, LB_CONCAT, lists)
    return words^


def make_spatial(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, weak: Bool) raises -> List[UInt32]:
    """PDELibrary; `weak`: WeakPDELibrary, the last axis of whose grid is time."""
    var where = String("WeakPDELibrary") if weak else String("PDELibrary")
    var grid_name = String("spatiotemporal_grid") if weak else String("spatial_grid")
    var words = pack_open(PK_LIBRARY)
    var functions = a[unsafe_offset=A_LIBRARY] != 0
    if functions:
        var own = packed_of(a[unsafe_offset=A_LIBRARY], f5_count(shape_of(q, A_LIBRARY)), PK_LIBRARY, _library_wrong(where))
        library_joined(words, own, List[Int](), "mojolearn.sindy." + where)
    var order = q[unsafe_offset=I_DERIVATIVES]
    if order < 0 or order > 6:
        raise refused(where, "derivative_order must be from 0 to 6")
    var grids = List[List[Float64]]()
    if a[unsafe_offset=A_GRID] != 0:
        var shape = shape_of(q, A_GRID)
        var numbers = f5_lent[DType.float64](a[unsafe_offset=A_GRID], f5_count(shape))
        var axes = 1 if len(shape) == 1 else len(shape) - 1
        if len(shape) < 1 or (len(shape) > 1 and shape[len(shape) - 1] != axes) or axes > (4 if weak else 3):
            raise refused(where, grid_name + (" is (times,), or the coordinates of a mesh whose last axis is time, (n1, times, 2), (n1, n2, times, 3) "
                          + "or (n1, n2, n3, times, 4)" if weak else " is (n,), one axis, or the coordinates of a mesh, (n1, n2, 2) or (n1, n2, n3, 3)")
                          + "; got shape " + f5_shape_text(shape))
        for axis in range(axes):  # small-loop(the axes)
            var step = 1
            for e in range(axis + 1, len(shape)):  # small-loop(the axes behind)
                step *= shape[e]
            var line = List[Float64](capacity=shape[axis])
            for k in range(shape[axis]):  # admission: an axis' places
                line.append(numbers[k * step + (axis if len(shape) > 1 else 0)])
                if k > 0 and not (line[k] > line[k - 1]) or not (abs(line[k]) < 1.0e300):
                    raise refused(where, grid_name + " must rise along each axis, and be finite")
            grids.append(line^)
    if weak:
        return _weak(words^, grids^, order, functions, q, f, where)
    if (order == 0) != (len(grids) == 0):
        raise refused(where, "Spatial grid must be provided if and only if derivative_order > 0")
    _space(words, grids, order, functions, q, where)
    return words^


def _space(mut words: List[UInt32], grids: List[List[Float64]], order: Int, functions: Bool, q: F5IntPtr, where: String) raises:
    """The operation of a PDELibrary over such axes of space, behind its functions'."""
    if not functions and order == 0:
        raise refused(where, "it has neither functions nor derivatives")
    var fields: List[UInt32] = [UInt32(order), UInt32(1 if q[unsafe_offset=I_BIAS] != 0 else 0),
                                UInt32(1 if q[unsafe_offset=I_INTERACTION] != 0 else 0), UInt32(1 if functions else 0), UInt32(len(grids))]
    for axis in range(len(grids)):  # small-loop(the axes)
        if len(grids[axis]) < order + 2:
            raise refused(where, "an axis of space needs at least derivative_order + 2 places")
        fields.append(UInt32(len(grids[axis])))
        for k in range(len(grids[axis])):  # admission: an axis' places
            number_put[DType.uint32](fields, grids[axis][k])
    pack_op(words, LB_PDE, fields)


def _weak(var words: List[UInt32], var grids: List[List[Float64]], order: Int, functions: Bool, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[UInt32]:
    """WeakPDELibrary: its functions' operations, a PDELibrary's over the axes before time, and the boxes."""
    if len(grids) < 1:
        raise refused(where, "spatiotemporal_grid is required: the times, or the places and the times")
    var times = grids.pop()
    if len(times) < 2:
        raise refused(where, "spatiotemporal_grid needs at least two times")
    if order > 0 and len(grids) == 0:
        raise refused(where, "derivative_order is that of the derivatives in space, and spatiotemporal_grid has no axis but time")
    var count = q[unsafe_offset=I_MAX_ITER]
    if count < 1:
        raise refused(where, "K, the count of boxes, must be positive")
    var power = q[unsafe_offset=I_ORDER]
    if power < max(order, 1) or power > 16:
        raise refused(where, "p, the power of the test function, must be from derivative_order (at least 1) to 16, got " + String(power))
    if q[unsafe_offset=I_SEED] < 0:
        raise refused(where, "random_state must be None or a nonnegative int")
    _space(words, grids, order, functions, q, where)
    var fields: List[UInt32] = [UInt32(count), UInt32(power)]
    pack_whole(fields, q[unsafe_offset=I_SEED])
    fields.append(UInt32(len(times)))
    fields.append(UInt32(len(grids) + 1))
    for k in range(len(times)):  # admission: the times
        number_put[DType.uint32](fields, times[k])
    var given = q[unsafe_offset=I_KAPPA_GIVEN] != 0
    for axis in range(len(grids) + 1):  # small-loop(the axes)
        var long = times[len(times) - 1] - times[0] if axis == len(grids) else grids[axis][len(grids[axis]) - 1] - grids[axis][0]
        var half = f[unsafe_offset=F_FIRST] if given else long / 20.0
        if not (half > 0.0) or not (2.0 * half <= long * (1.0 + 1.0e-12)):
            raise refused(where, "H_xt, half a box' length, must be positive and at most half of each axis, got " + String(half) + " for an axis of "
                          + String(long))
        number_put[DType.uint32](fields, min(half, 0.5 * long))
    pack_op(words, LB_WEAK, fields)
    return words^


def library_words(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[UInt32]:
    """The call's feature library; none: PolynomialLibrary()."""
    if a[unsafe_offset=A_LIBRARY] == 0:
        var words = pack_open(PK_LIBRARY)
        var fields: List[UInt32] = [UInt32(0), UInt32(2), UInt32(1), UInt32(0), UInt32(1)]
        pack_op(words, LB_POLYNOMIAL, fields)
        return words^
    return packed_of(a[unsafe_offset=A_LIBRARY], f5_count(shape_of(q, A_LIBRARY)), PK_LIBRARY, _library_wrong(where))


def input_names(a: F5IntPtr, q: F5IntPtr, states: Int, controls: Int, where: String) raises -> List[String]:
    """The inputs' names: feature_names, of the state or of the state and the controls, else x0, x1, .. and u0, u1, .."""
    var names = _listed(a, q, T_FEATURES, I_FEATURES, I_FEATURES_COUNT)
    if len(names) != 0 and len(names) != states and len(names) != states + controls:
        raise refused(where, "feature_names has " + String(len(names)) + " names for " + String(states + controls) + " inputs")
    for k in range(len(names), states + controls):  # small-loop(the inputs without one)
        names.append("x" + String(k) if k < states else "u" + String(k - states))
    return names^


# ---------------------------------------------------------------- the differentiation methods


def make_method(kind: Int, q: F5IntPtr) raises -> List[UInt32]:
    """The array of FiniteDifference, SmoothedFiniteDifference and SpectralDerivative."""
    var where = String("FiniteDifference") if kind == DF_FINITE else (
        String("SmoothedFiniteDifference") if kind == DF_SMOOTHED else String("SpectralDerivative"))
    var d = q[unsafe_offset=I_D]
    if d <= 0:
        raise refused(where, "Derivative order must be greater than 0")
    if d > 8:
        raise refused(where, "d must be at most 8")
    var words = pack_open(PK_DERIVATIVE)
    var fields = List[UInt32]()
    if kind == DF_SPECTRAL:
        fields.append(UInt32(d))
        pack_whole(fields, q[unsafe_offset=I_AXIS])
        pack_op(words, kind, fields)
        return words^
    var order = q[unsafe_offset=I_ORDER]
    if order <= 0:
        raise refused(where, "order must be a positive int")
    if order > 16:
        raise refused(where, "order must be at most 16")
    var periodic = q[unsafe_offset=I_PERIODIC] != 0
    if periodic and order % 2 == 1:
        raise refused(where, "a periodic axis takes an even order: its difference lies around each sample")
    fields.append(UInt32(order))
    fields.append(UInt32(d))
    pack_whole(fields, q[unsafe_offset=I_AXIS])
    fields.append(UInt32(1 if q[unsafe_offset=I_DROP] != 0 else 0))
    fields.append(UInt32(1 if periodic else 0))
    if kind == DF_SMOOTHED:
        var window = q[unsafe_offset=I_WINDOW]
        var degree = q[unsafe_offset=I_POLYORDER]
        if window < 1 or window % 2 == 0 or window > SINDY_MOST_WINDOW:
            raise refused(where, "window_length must be an odd positive integer, at most " + String(SINDY_MOST_WINDOW - 1))
        if degree < 0 or degree >= window or degree > 8:
            raise refused(where, "polyorder must be less than window_length, and at most 8")
        fields.append(UInt32(window))
        fields.append(UInt32(degree))
    pack_op(words, kind, fields)
    return words^


def make_spline(q: F5IntPtr, f: F5FloatPtr) raises -> List[UInt32]:
    """The array of SINDyDerivative: a spline (kind 0) or a trend filter (1)."""
    var where = String("SINDyDerivative")
    var given = q[unsafe_offset=I_SUBSET_GIVEN] != 0  # (an order)
    var weighs = q[unsafe_offset=I_KAPPA_GIVEN] != 0  # (an alpha)
    var degree = q[unsafe_offset=I_ORDER] if given else (0 if q[unsafe_offset=I_KIND] == 1 else 3)
    if q[unsafe_offset=I_KIND] == 1:
        var alpha = f[unsafe_offset=F_SECOND]
        if degree < 0 or degree > 3:
            raise refused(where, "order, that of the trend filter, must be from 0 to 3")
        if not weighs:
            raise refused(where, "kind='trend_filtered' takes alpha, what a change of the slopes costs")
        if not (alpha > 0.0) or not (alpha < 1.0e300):
            raise refused(where, "alpha must be positive and finite")
        if f[unsafe_offset=F_FIRST] != 0.0 or q[unsafe_offset=I_PERIODIC] != 0:
            raise refused(where, "s and periodic are those of kind='spline'")
        var made = pack_open(PK_DERIVATIVE)
        var own: List[UInt32] = [UInt32(degree)]
        pack_whole(own, q[unsafe_offset=I_AXIS])
        own.append(UInt32(0))
        number_put[DType.uint32](own, alpha)
        pack_op(made, DF_TREND, own)
        return made^
    if weighs:
        raise refused(where, "alpha is that of kind='trend_filtered'; a spline takes s")
    if degree < 1 or degree > 5:
        raise refused(where, "order, the degree of the spline, must be from 1 to 5")
    var s = f[unsafe_offset=F_FIRST]
    if not (s >= 0.0) or not (s < 1.0e300):
        raise refused(where, "s, the sum of squared residuals the spline is allowed, must be finite and not negative")
    var words = pack_open(PK_DERIVATIVE)
    var fields: List[UInt32] = [UInt32(degree)]
    pack_whole(fields, q[unsafe_offset=I_AXIS])
    fields.append(UInt32(1 if q[unsafe_offset=I_PERIODIC] != 0 else 0))
    number_put[DType.uint32](fields, s)
    pack_op(words, DF_SPLINE, fields)
    return words^


def method_of(a: F5IntPtr, q: F5IntPtr, where: String) raises -> SindyDerivative:
    """The call's differentiation method; none: FiniteDifference()."""
    if a[unsafe_offset=A_METHOD] == 0:
        return SindyDerivative(DF_FINITE, 2, 1, 0)
    var words = packed_of(a[unsafe_offset=A_METHOD], f5_count(shape_of(q, A_METHOD)), PK_DERIVATIVE,
                          "mojolearn.sindy." + where + ": differentiation_method must be a FiniteDifference, a SmoothedFiniteDifference, a "
                          + "SpectralDerivative or a SINDyDerivative, or the uint32 array one holds")
    var f = PK_LEN + 2
    var kind = Int(words[PK_LEN])
    if kind == DF_SPLINE:
        var spline = SindyDerivative(kind, Int(words[f]), 1, unpack_whole(words, f + 1))
        spline.periodic = words[f + 3] != 0
        spline.smoothing = number_at[DType.uint32](words, f + 4)
        return spline
    if kind == DF_TREND:  # (the slopes of what it leaves are the central differences)
        var trend = SindyDerivative(kind, 2, 1, unpack_whole(words, f + 1))
        trend.degree = Int(words[f])
        trend.smoothing = number_at[DType.uint32](words, f + 4)
        return trend
    if kind == DF_SPECTRAL:
        return SindyDerivative(kind, 0, Int(words[f]), unpack_whole(words, f + 1))
    var made = SindyDerivative(kind, Int(words[f]), Int(words[f + 1]), unpack_whole(words, f + 2))
    made.drop = words[f + 4] != 0
    made.periodic = words[f + 5] != 0
    if kind == DF_SMOOTHED:
        made.window = Int(words[f + 6])
        made.degree = Int(words[f + 7])
    return made


# ---------------------------------------------------------------- the optimizers


def _optimizer_name(code: Int) -> String:
    var names: List[String] = ["STLSQ", "SR3", "SSR", "FROLS", "ConstrainedSR3", "MIOSR"]
    return names[code - 1].copy()


def _pack_rule(rule: SindyRule) -> List[UInt32]:
    """The array of an optimizer: OP_FIELDS numbers of two words each, then its constraints."""
    var values = List[Float64](length=OP_FIELDS, fill=0.0)
    values[OF_FIRST] = rule.first
    values[OF_SECOND] = rule.second
    values[OF_TOL] = rule.tol
    values[OF_MAX_ITER] = Float64(rule.max_iter)
    values[OF_NORMALIZE] = 1.0 if rule.normalize else 0.0
    values[OF_UNBIAS] = 1.0 if rule.unbias else 0.0
    values[OF_KIND] = Float64(rule.kind)
    values[OF_ROWS] = Float64(rule.rows)
    values[OF_COLS] = Float64(rule.cols)
    values[OF_ORDER] = 1.0 if rule.by_feature else 0.0
    values[OF_MODELS] = Float64(rule.models)
    values[OF_SUBSET] = Float64(rule.subset)
    values[OF_DROP] = Float64(rule.drop)
    values[OF_REPLACE] = 1.0 if rule.replace else 0.0
    values[OF_BAGGING] = 1.0 if rule.bagging else 0.0
    values[OF_MEAN] = 1.0 if rule.mean else 0.0
    values[OF_SEED] = Float64(rule.seed)
    var fields = List[UInt32]()
    for k in range(OP_FIELDS):  # small-loop(the settings)
        number_put[DType.uint32](fields, values[k])
    for k in range(len(rule.constraint)):  # admission: the constraints' numbers
        number_put[DType.uint32](fields, rule.constraint[k])
    var words = pack_open(PK_OPTIMIZER)
    pack_op(words, rule.code, fields)
    return words^


def _rule_of(words: List[UInt32]) -> SindyRule:
    var rule = SindyRule(Int(words[PK_LEN]))
    var values = List[Float64]()
    for k in range(OP_FIELDS):  # small-loop(the settings)
        values.append(number_at[DType.uint32](words, PK_LEN + 2 + 2 * k))
    rule.first = values[OF_FIRST]
    rule.second = values[OF_SECOND]
    rule.tol = values[OF_TOL]
    rule.max_iter = Int(values[OF_MAX_ITER])
    rule.normalize = values[OF_NORMALIZE] != 0.0
    rule.unbias = values[OF_UNBIAS] != 0.0
    rule.kind = Int(values[OF_KIND])
    rule.rows = Int(values[OF_ROWS])
    rule.cols = Int(values[OF_COLS])
    rule.by_feature = values[OF_ORDER] != 0.0
    rule.models = Int(values[OF_MODELS])
    rule.subset = Int(values[OF_SUBSET])
    rule.drop = Int(values[OF_DROP])
    rule.replace = values[OF_REPLACE] != 0.0
    rule.bagging = values[OF_BAGGING] != 0.0
    rule.mean = values[OF_MEAN] != 0.0
    rule.seed = Int(values[OF_SEED])
    var at = PK_LEN + 2 + 2 * OP_FIELDS
    for k in range(rule.rows * (rule.cols + 1)):  # admission: the constraints' numbers
        rule.constraint.append(number_at[DType.uint32](words, at + 2 * k))
    return rule^


def _optimizer_words(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[UInt32]:
    return packed_of(a[unsafe_offset=A_OPTIMIZER], f5_count(shape_of(q, A_OPTIMIZER)), PK_OPTIMIZER,
                     "mojolearn.sindy." + where + ": the optimizer must be one of mojolearn.sindy's (STLSQ(...)), or the uint32 array one holds")


def make_optimizer(code: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises -> List[UInt32]:
    """The array of STLSQ, SR3, SSR, FROLS and ConstrainedSR3 (OP_*)."""
    var where = _optimizer_name(code)
    var rule = SindyRule(code)
    rule.first = f[unsafe_offset=F_FIRST]
    rule.second = f[unsafe_offset=F_SECOND]
    rule.max_iter = q[unsafe_offset=I_MAX_ITER]
    rule.normalize = q[unsafe_offset=I_NORMALIZE] != 0
    rule.unbias = q[unsafe_offset=I_UNBIAS] != 0
    rule.kind = q[unsafe_offset=I_KIND]
    if rule.max_iter <= 0:
        raise refused(where, "max_iter must be positive")
    if code == OP_STLSQ and not (rule.first >= 0.0):
        raise refused(where, "threshold cannot be negative")
    if code == OP_SR3 or code == OP_CONSTRAINED:
        rule.tol = f[unsafe_offset=F_TOL]
        if not (rule.tol > 0.0):
            raise refused(where, "tol must be positive")
        if not (rule.second > 0.0):
            raise refused(where, "relax_coeff_nu must be positive")
        if not (rule.first >= 0.0):
            raise refused(where, "reg_weight_lam must not be negative")
    elif not (rule.second >= 0.0):
        raise refused(where, "alpha cannot be negative")
    if code == OP_SSR or code == OP_FROLS:
        if q[unsafe_offset=I_KAPPA_GIVEN] == 0:
            rule.first = 0.0
        elif not (rule.first >= 0.0):
            raise refused(where, "kappa cannot be negative")
    if not (rule.first < 1.0e300) or not (rule.second < 1.0e300):
        raise refused(where, "its settings must be finite")
    if code == OP_CONSTRAINED:
        if a[unsafe_offset=A_RULE_LHS] == 0 or a[unsafe_offset=A_RULE_RHS] == 0:
            raise refused(where, "constraint_lhs and constraint_rhs are required: without constraints it is SR3")
        var left = shape_of(q, A_RULE_LHS)
        var right = shape_of(q, A_RULE_RHS)
        if len(left) != 2 or len(right) != 1 or right[0] != left[0] or left[0] < 1 or left[1] < 1:
            raise refused(where, "constraint_lhs has a row a constraint and a column a coefficient, constraint_rhs a number a constraint; got "
                          + f5_shape_text(left) + " and " + f5_shape_text(right))
        rule.rows = left[0]
        rule.cols = left[1]
        rule.by_feature = q[unsafe_offset=I_BY_FEATURE] != 0
        rule.constraint = f5_lent[DType.float64](a[unsafe_offset=A_RULE_LHS], f5_count(left))
        rule.constraint.extend(f5_lent[DType.float64](a[unsafe_offset=A_RULE_RHS], right[0]))
        for k in range(len(rule.constraint)):  # admission: the constraints' numbers
            if not (abs(rule.constraint[k]) < 1.0e300):
                raise refused(where, "the constraints must be finite")
    return _pack_rule(rule)


def make_subsets(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises -> List[UInt32]:
    """The array of MIOSR."""
    var where = _optimizer_name(OP_MIOSR)
    var rule = SindyRule(OP_MIOSR)
    rule.second = f[unsafe_offset=F_SECOND]
    rule.normalize = q[unsafe_offset=I_NORMALIZE] != 0
    rule.tol = Float64(q[unsafe_offset=I_MAX_ITER])
    if not (rule.second >= 0.0) or not (rule.second < 1.0e300):
        raise refused(where, "alpha cannot be negative, and must be finite")
    if not (rule.tol >= 1.0):
        raise refused(where, "max_nodes must be positive")
    var total = 0
    if a[unsafe_offset=A_RULE_RHS] != 0:
        var shape = shape_of(q, A_RULE_RHS)
        if len(shape) != 1 or shape[0] < 1:
            raise refused(where, "group_sparsity holds a whole number a target, got shape " + f5_shape_text(shape))
        rule.rows = shape[0]
        rule.constraint = f5_lent[DType.float64](a[unsafe_offset=A_RULE_RHS], shape[0])
        for k in range(len(rule.constraint)):  # small-loop(the targets)
            var count = rule.constraint[k]
            if not (count >= 0.0 and count <= 1.0e9) or Float64(Int(count)) != count:
                raise refused(where, "group_sparsity holds whole numbers, none of them negative")
            total += Int(count)
    if q[unsafe_offset=I_SUBSET_GIVEN] != 0:
        rule.max_iter = q[unsafe_offset=I_SUBSET]
        if rule.max_iter <= 0:
            raise refused(where, "target_sparsity must be positive")
    elif rule.rows == 0:
        raise refused(where, "give target_sparsity, group_sparsity, or both")
    else:
        rule.max_iter = max(total, 1)
    return _pack_rule(rule)


def make_ensemble(a: F5IntPtr, q: F5IntPtr) raises -> List[UInt32]:
    """EnsembleOptimizer over an optimizer."""
    var where = String("EnsembleOptimizer")
    if a[unsafe_offset=A_OPTIMIZER] == 0:
        raise Error("TypeError: mojolearn.sindy.EnsembleOptimizer: opt is required")
    var rule = _rule_of(_optimizer_words(a, q, where))
    if rule.models > 0:
        raise refused(where, "opt is an ensemble already")
    if rule.code == OP_CONSTRAINED:
        raise Error("NotImplementedError: mojolearn.sindy.EnsembleOptimizer: opt may be STLSQ, SR3, SSR, FROLS or MIOSR; a mean or a median of "
                    + "coefficients under constraints need not keep them")
    rule.bagging = q[unsafe_offset=I_BAGGING] != 0
    var dropping = q[unsafe_offset=I_DROPPING] != 0
    if not rule.bagging and not dropping:
        raise refused(where, "If not ensembling data or library terms, use another optimizer")
    rule.models = q[unsafe_offset=I_MODELS]
    if rule.models < 1 or rule.models > 10000:
        raise refused(where, "n_models must be a positive integer, at most 10000")
    if q[unsafe_offset=I_SUBSET_GIVEN] != 0:
        rule.subset = q[unsafe_offset=I_SUBSET]
        if rule.subset < 1:
            raise refused(where, "n_subset must be a positive integer")
    if dropping:
        rule.drop = q[unsafe_offset=I_DROP_COUNT]
        if rule.drop < 1:
            raise refused(where, "n_candidates_to_drop must be a positive integer")
    rule.replace = q[unsafe_offset=I_REPLACE] != 0
    rule.mean = q[unsafe_offset=I_MEAN] != 0
    rule.seed = q[unsafe_offset=I_SEED]
    if rule.seed < 0 or rule.seed > 1 << 52:
        raise refused(where, "random_state must be a nonnegative integer below 2^52")
    return _pack_rule(rule)


def rule_of(a: F5IntPtr, q: F5IntPtr, where: String) raises -> SindyRule:
    """The call's optimizer; none: STLSQ()."""
    if a[unsafe_offset=A_OPTIMIZER] == 0:
        var rule = SindyRule(OP_STLSQ)
        rule.first = 0.1
        rule.second = 0.05
        rule.max_iter = 20
        rule.unbias = True
        return rule^
    return _rule_of(_optimizer_words(a, q, where))


def rule_admitted(mut rule: SindyRule, n: Int, p: Int, q: Int, where: String) raises:
    """An optimizer against the size of its regression; its constraints put in the order the cells read, a target after another."""
    if rule.models > 0 and rule.bagging and rule.subset > n and not rule.replace:
        raise refused(where, "n_subset is larger than the " + String(n) + " samples, which are drawn without replacement")
    if rule.drop >= p and rule.drop > 0:
        raise refused(where, "n_candidates_to_drop must leave at least one of the " + String(p) + " features")
    if rule.rows == 0:
        return
    if rule.code == OP_MIOSR:
        if rule.rows != q:
            raise refused(where, "MIOSR's group_sparsity has " + String(rule.rows) + " numbers, and there are " + String(q) + " targets")
        return
    if rule.cols != p * q:
        raise refused(where, "constraint_lhs has " + String(rule.cols) + " columns; the model has " + String(p) + " features for each of "
                      + String(q) + " targets, " + String(p * q) + " coefficients")
    if rule.by_feature:
        var turned = List[Float64](capacity=len(rule.constraint))
        for r in range(rule.rows):  # admission: the constraints
            for j in range(q):  # small-loop(the targets)
                for k in range(p):  # small-loop(the features)
                    turned.append(rule.constraint[r * p * q + k * q + j])
        for r in range(rule.rows):  # admission: the right sides
            turned.append(rule.constraint[rule.rows * p * q + r])
        rule.constraint = turned^
        rule.by_feature = False


# ---------------------------------------------------------------- the samples


def lengths_of(a: F5IntPtr, q: F5IntPtr, times: Int, least: Int, where: String) raises -> List[Int]:
    """Where each trajectory begins along time, then the end."""
    var starts: List[Int] = [0]
    if a[unsafe_offset=A_LENGTHS] == 0:
        starts.append(times)
    else:
        var shape = shape_of(q, A_LENGTHS)
        var numbers = f5_lent[DType.int64](a[unsafe_offset=A_LENGTHS], f5_count(shape))
        for k in range(len(numbers)):  # small-loop(the trajectories)
            if numbers[k] < 1:
                raise refused(where, "lengths must hold positive integers")
            starts.append(starts[k] + Int(numbers[k]))
        if starts[len(starts) - 1] != times:
            raise refused(where, "lengths adds up to " + String(starts[len(starts) - 1]) + ", and x has " + String(times) + " samples in time")
    for k in range(len(starts) - 1):  # small-loop(the trajectories)
        if starts[k + 1] - starts[k] < least:
            raise refused(where, "a trajectory has " + String(starts[k + 1] - starts[k]) + " samples; it needs at least " + String(least))
    return starts^


def times_admitted(a: F5IntPtr, q: F5IntPtr, step: Float64, mut g: SindyData, where: String) raises:
    """t: none, equal steps of `step`; a number, equal steps; or every sample's time."""
    g.step = step
    if a[unsafe_offset=A_T] != 0:
        var shape = shape_of(q, A_T)
        g.t_there = there(a, q, A_T)
        g.t_wide = (q[unsafe_offset=10 * A_T] & ~DEVICE_ARRAY_BIT) == MEMBER_F64
        if len(shape) == 1 and shape[0] == g.times:
            g.t_at = a[unsafe_offset=A_T]
            if not g.t_there:
                var t = f5_lent[DType.float64](g.t_at, g.times)
                for k in range(len(g.starts) - 1):  # driver-loop: over the trajectories
                    for i in range(g.starts[k] + 1, g.starts[k + 1]):  # admission: the times the caller holds on the host
                        if not (t[i] > t[i - 1]):
                            raise refused(where, "Values in t should be in strictly increasing order.")
            return
        if len(shape) != 0 or g.t_there:
            raise refused(where, "t is one number, the step between two samples, or (" + String(g.times) + ",), each sample's time; got shape "
                          + f5_shape_text(shape))
        g.step = f5_lent[DType.float64](a[unsafe_offset=A_T], 1)[0]
    if not (g.step > 0.0) or not (g.step < 1.0e300):
        raise refused(where, "the step in time must be positive and finite")


def samples_admitted(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, method: SindyDerivative, targets: Bool, where: String) raises -> SindyData:
    """x, t, x_dot and u of a call."""
    var g = SindyData()
    if a[unsafe_offset=A_X] == 0:
        raise Error("TypeError: mojolearn.sindy." + where + ": x is required")
    g.dims = shape_of(q, A_X)
    if len(g.dims) == 1:
        g.dims.append(1)
    if len(g.dims) < 2 or len(g.dims) > 5 or f5_count(g.dims) < 1:
        raise refused(where, "x is (samples, states), (samples,) for one state, or a field, (places .., samples, states); got shape "
                      + f5_shape_text(shape_of(q, A_X)))
    g.states = g.dims[len(g.dims) - 1]
    g.times = g.dims[len(g.dims) - 2]
    g.samples = f5_count(g.dims) // g.states
    g.x_at = a[unsafe_offset=A_X]
    g.x_there = there(a, q, A_X)
    g.discrete = q[unsafe_offset=I_DISCRETE] != 0
    var given = a[unsafe_offset=A_SLOPE] != 0
    var derived = targets and not given and not g.discrete
    if given and g.discrete:
        raise refused(where, "a discrete_time model takes no x_dot: a sample's target is the next one")
    if g.discrete and len(g.dims) > 2:
        raise refused(where, "a discrete_time model takes (samples, states)")
    g.starts = lengths_of(a, q, g.times, method.least() if derived else (2 if g.discrete and targets else 1), where)
    if len(g.starts) > 2 and (len(g.dims) > 2 or (derived and method.kind == DF_SPECTRAL)):
        raise refused(where, "a field, and SpectralDerivative, take one trajectory: leave lengths out")
    if derived:
        times_admitted(a, q, f[unsafe_offset=F_STEP], g, where)
        if method.d != 1:
            raise refused(where, "differentiation_method must take the first derivative (d=1), got d=" + String(method.d))
    if given:
        var shape = shape_of(q, A_SLOPE)
        if len(shape) == 1:
            shape.append(1)
        if f5_shape_text(shape) != f5_shape_text(g.dims):
            raise refused(where, "x_dot has the shape of x, " + f5_shape_text(g.dims) + ", got " + f5_shape_text(shape_of(q, A_SLOPE)))
        g.slope_at = a[unsafe_offset=A_SLOPE]
        g.slope_there = there(a, q, A_SLOPE)
    if a[unsafe_offset=A_U] != 0:
        var shape = shape_of(q, A_U)
        var count = f5_count(shape)
        if len(shape) < 1 or len(shape) > 2 or shape[0] != g.samples or count < 1:
            raise refused(where, "u is (samples, controls), or (samples,) for one control, with x's " + String(g.samples) + " samples; got shape "
                          + f5_shape_text(shape))
        g.controls = count // g.samples
        g.u_at = a[unsafe_offset=A_U]
        g.u_there = there(a, q, A_U)
    return g^


def library_of(a: F5IntPtr, q: F5IntPtr, dims: List[Int], states: Int, controls: Int, where: String) raises -> SindyLibrary:
    """The call's library over its inputs; `dims`: x's, which a PDELibrary's axes are held to (empty: a model asked for its names)."""
    var lib = library_expand(library_words(a, q, where), input_names(a, q, states, controls, where), states, controls, "mojolearn.sindy." + where)
    if len(dims) == 0:
        return lib^
    if not lib.spatial or len(lib.grids) == 0:
        if len(dims) > 2 and not lib.spatial:
            raise refused(where, "x is (samples, states); a field is identified with a PDELibrary")
        return lib^
    if len(lib.grids) != len(dims) - 2:
        raise refused(where, "the PDELibrary has " + String(len(lib.grids)) + " axes in space, so x is (places .., samples, states) with as many")
    for axis in range(len(lib.grids)):  # small-loop(the axes)
        if len(lib.grids[axis]) != dims[axis]:
            raise refused(where, "axis " + String(axis) + " of x has " + String(dims[axis]) + " places, and spatial_grid "
                          + String(len(lib.grids[axis])))
    return lib^


def rows_admitted(a: F5IntPtr, q: F5IntPtr, g: SindyData, lib: SindyLibrary, where: String) raises -> Int:
    """The rows of the call's features: its samples; of a weak library the boxes, once the call is one it serves. The library holds the times, so a t
    that is given too has to be the same."""
    if len(lib.weak) == 0:
        return g.samples
    ref times = lib.weak[0].times
    if g.discrete:
        raise refused(where, "a discrete_time model has no derivative for a WeakPDELibrary to integrate")
    if len(g.starts) > 2:
        raise refused(where, "the boxes of a WeakPDELibrary lie in one trajectory: leave lengths out")
    if a[unsafe_offset=A_METHOD] != 0:
        raise refused(where, "a WeakPDELibrary takes no derivative of the samples in time: leave differentiation_method out")
    if len(times) != g.times:
        raise refused(where, "x has " + String(g.times) + " samples in time, and the library's spatiotemporal_grid " + String(len(times)))
    if a[unsafe_offset=A_T] != 0 and g.slope_at == 0:
        var given = List[Float64]()
        if g.t_at == 0:
            for k in range(g.times):  # admission: equal steps
                given.append(Float64(k) * g.step)
        elif not g.t_there:
            given = f5_lent[DType.float64](g.t_at, g.times)
        elif g.t_wide:
            given = lent_home[DType.float64](g.t_at, g.times)
        else:
            var home = lent_home(g.t_at, g.times)
            for k in range(g.times):  # admission: the times
                given.append(Float64(home[k]))
        var long = times[g.times - 1] - times[0]
        for k in range(g.times):  # admission: as above
            if not (abs((given[k] - given[0]) - (times[k] - times[0])) <= 1.0e-5 * long):
                raise refused(where, "t and the times of the library's spatiotemporal_grid are not the same: the library's are read, so t may be left out")
    return lib.weak[0].count


def coefficients_admitted(a: F5IntPtr, q: F5IntPtr, p: Int, where: String) raises -> Int:
    """coef, (targets, p); its rows."""
    if a[unsafe_offset=A_COEF] == 0:
        raise Error("NotFittedError: mojolearn.sindy." + where + ": the model has no coefficients yet: call fit first, or give coef")
    var shape = shape_of(q, A_COEF)
    if len(shape) != 2 or shape[1] != p or shape[0] < 1:
        raise refused(where, "coef has a row a target and a column for each of the library's " + String(p) + " features, got shape "
                      + f5_shape_text(shape))
    return shape[0]
