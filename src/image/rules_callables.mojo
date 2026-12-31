# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF ndimage's FUNCTIONS OF A USER'S PROGRAM, AND OF ITS DISTANCE TRANSFORMS IN THE SPACING (lane w1248, 2026-12-31),
answered by image/rule_rows_image.mojo.

A FILTER BY A PROGRAM f answers y_i = f(x[S_i], q): S_i the places its window reads, q extra_arguments. So with g the gradient of y,
dx = sum over i of (df / d window)' g_i added at S_i, and dq = sum over i of (df / dq)' g_i. The two products are ONE program
(optimize/program_slopes.mojo: (df)' u, u its last inputs), evaluated for every window side by side (`program_at_rows`).
WHERE A WINDOW READS IS ASKED OF THE FILTER ITSELF: ndimage.vectorized_filter with the call's own size, footprint, boundary mode, origin
and axes over the numbers 0, 1, 2, .., by the program that answers its window; -1 stands for the constant past an edge.

  generic_filter, vectorized_filter   a row a window
  generic_filter1d       a row a line, continued by filter_size - 1 elements past its ends; f answers the whole line
  generic_laplace        a row an axis: f takes the whole array and the axis, and answers the whole array; the axes' gradients add
  geometric_transform    y = the array read at the places f(o, q) of the answer's coordinates o: map_coordinates at those places, whose own
                         rule serves the input and the places; the places move by df / dq
  labeled_comprehension  a label's elements are a vector of a length of their own, so the program is read node by node over (elements,
                         labels) with the elements outside a label left out of its sums (`_grouped`)
  distance_transform_edt, distance_transform_bf   the distance to the nearest zero z_i is sqrt(sum over the axes of (s_a (i_a - z_a))^2):
                         its gradient in the spacing s, at the zeros the function finds. The input is a mask

TIES. Of several nearest zeros the one the function names gives the slope.
THE COST. A backward holds the table of the windows' numbers (windows x (window + q + values)); at most 2^26 of them.
CARE: once per node, output and set of shapes; the loops are over axes and a small program's nodes. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_calls import _settings, _wants_only, rule_reads_all
from autograd.function_rule_kit import (
    RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EQ, RULE_GE, RULE_GT, RULE_NE,
)
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked, stated_checked_by_size
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from core.native_json_value import JsonDoc
from optimize.program_slopes import ProgramRecord, ProgramSlopes, program_at_rows, program_loaded, same_numbers
from optimize.rule_arguments import rule_objective, rule_opened, rule_program_of

#: the filters, whose backward is written here; and those that are a formula (autograd/function_rule_state.mojo)
comptime CALLABLES_FILTER = 23500
comptime CALLABLES_FORMULA = 23501

#: the numbers of the windows' table one backward may hold
comptime _MOST_NUMBERS = 67108864
#: the numbers a program takes and answers whose slopes are written: the derived program holds matrices of 0 and 1 of their square
comptime _MOST_PROGRAM = 1024
#: float32 holds every whole number up to here: the most elements whose places are counted
comptime _MOST_ELEMENTS = 16777216


def callables_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if (name == "ndimage.generic_filter" or name == "ndimage.vectorized_filter" or name == "ndimage.generic_filter1d"
            or name == "ndimage.generic_laplace"):
        return CALLABLES_FILTER
    if (name == "ndimage.geometric_transform" or name == "ndimage.labeled_comprehension"
            or name == "ndimage.distance_transform_edt" or name == "ndimage.distance_transform_bf"):
        return CALLABLES_FORMULA
    return -1


def callables_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "ndimage.vectorized_filter":
        return String(". Its rule serves input, a real one")
    if name == "ndimage.geometric_transform":
        return String(". Its rule serves input and extra_arguments, a real input")
    if name == "ndimage.labeled_comprehension":
        return String(". Its rule serves input: a program of elementwise steps, sums and means of the label's elements, answered as "
                      + "floating-point numbers; the labels are whole numbers")
    if name.startswith("ndimage.distance_transform_"):
        return String(". Its rule serves sampling, of the Euclidean distance; the input is a mask")
    if callables_find(name) >= 0:
        return String(". Its rule serves input and extra_arguments, a real input, with one boundary mode and a program that takes and "
                      + "answers 1,024 numbers at most together")
    return String("")


def _program(call: RuleCall, name: String) raises -> String:
    """The saved program argument `name` is made of, as JSON; "" for none."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    return String("") if root < 0 else rule_program_of(doc, root, name)


# ================================================================================================ the filters
struct _Table(Copyable, Movable):
    """Where the rows of a filter's table come from: which element of the input each number of a row is, (rows, reads), -1 the constant."""
    var places: Int
    var rows: Int
    var reads: Int

    def __init__(out self, places: Int, rows: Int, reads: Int):
        self.places = places
        self.rows = rows
        self.reads = reads


def _count_of(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(an array's axes)
        n *= dims[k]
    return n


def _numbered(mut p: RuleProgram, dims: List[Int]) raises -> Int:
    """An array of extents `dims` holding 0, 1, 2, .. in row-major order."""
    return p.reshape(_counting(p, _count_of(dims)), dims)


def _windows(mut p: RuleProgram, call: RuleCall, footprint: Int, reads: Int) raises -> _Table:
    """The places of a filter's windows, asked of vectorized_filter with the call's own window."""
    var dims = call.in_shapes[call.array(String("input"))].dims()
    var rows = _count_of(dims)
    var out_dims = dims.copy()
    if call.name == "ndimage.vectorized_filter":
        out_dims = call.out_shape.dims()
        # (a program of several values has the answer's last axis)
        if len(out_dims) > len(dims):
            _ = out_dims.pop()
        rows = _count_of(out_dims)
    var args: List[Int] = [_numbered(p, dims)]
    var members = rule_mark(String("input"), 0) + ", \"function\": " + rule_objective(String(""), same_numbers(reads))
    if footprint >= 0:
        args.append(footprint)
        members += ", " + rule_mark(String("footprint"), 1)
    members += _settings(call, [String("function"), String("cval"), String("extra_keywords"), String("batch_memory")])
    var mode = call.text("mode", String("reflect"))
    if mode == "constant" or mode == "grid-constant":
        members += ", \"cval\": -1"
    if reads > 1:
        out_dims.append(reads)
    var made = p.call(String("ndimage.vectorized_filter"), args, members, out_dims)
    return _Table(p.reshape(made, [rows, reads]), rows, reads)


def _lines(mut p: RuleProgram, call: RuleCall, reads: Int, n: Int, axis: Int) raises -> _Table:
    """The places of generic_filter1d's lines, each continued past its ends."""
    var dims = call.in_shapes[call.array(String("input"))].dims()
    var size = reads - n + 1
    # what the windows along one line of n read: element j of the continued line is number j - i of window i = min(j, n - 1)
    var members = rule_mark(String("input"), 0) + ", \"function\": " + rule_objective(String(""), same_numbers(size))
    members += ", \"size\": " + String(size) + _settings(call, [String("function"), String("cval"), String("extra_keywords"),
                                                                String("filter_size"), String("axis")])
    var mode = call.text("mode", String("reflect"))
    if mode == "constant" or mode == "grid-constant":
        members += ", \"cval\": -1"
    var out_dims: List[Int] = [n]
    if size > 1:
        out_dims.append(size)
    var windows = p.reshape(p.call(String("ndimage.vectorized_filter"), [_counting(p, n)], members, out_dims), [n, size])
    var j = _counting(p, reads)
    var i = p._binary(_MINIMUM, j, p.full([1], Float32(n - 1)))
    var along = _index(p, windows, [i, p.sub(j, i)], [reads])  # (reads,): places along the axis, -1 for the constant
    # the lines' first elements, and the step between a line's elements
    var step = 1
    for k in range(axis + 1, len(dims)):  # small-loop(the axes after)
        step *= dims[k]
    var starts = p.reshape(p.narrow(_numbered(p, dims), axis, 0, 1), [_count_of(dims) // n, 1])
    var line = p.reshape(along, [1, reads])
    var inside = p.compare(RULE_GE, line, p.full([1, 1], Float32(0)))
    var places = p.add(starts, p.scale(line, Float32(step)))
    return _Table(p.pick(inside, places, p.full([1, 1], Float32(-1))), _count_of(dims) // n, reads)


comptime _MINIMUM = 66  # (the session's operation: autograd/ops_api.mojo OPS_MINIMUM)


struct _Pulled(Copyable, Movable):
    """The gradients of the input and of extra_arguments, -1 for none."""
    var x: Int
    var q: Int

    def __init__(out self):
        self.x = -1
        self.q = -1


def _pull(mut p: RuleProgram, call: RuleCall, slopes: ProgramSlopes, x: Int, q: Int, footprint: Int, g: Int) raises -> _Pulled:
    """The gradients of a filter of input x and extra_arguments q (-1: none) from that of its answer, g."""
    var dims = p.dims(x)
    var n = _count_of(dims)
    var extra = 0 if q < 0 else p.shapes[q].count()
    var made = _Pulled()
    var table: _Table
    var seeds: Int  # (rows, values)
    var fixed = List[Int]()  # numbers of a row between what it reads and extra_arguments: (rows, 1) each
    if call.name == "ndimage.generic_filter1d":
        var axis = call.whole("axis", -1)
        if axis < 0:
            axis += len(dims)
        table = _lines(p, call, slopes.numbers - extra, dims[axis], axis)
        var order = List[Int]()
        for k in range(len(dims)):  # small-loop(the array's axes)
            if k != axis:
                order.append(k)
        order.append(axis)
        seeds = p.reshape(p.permute(p.reshape(g, dims), order), [table.rows, dims[axis]])
    elif call.name == "ndimage.generic_laplace":
        var axes = _axes_of(call, len(dims))
        var count = len(axes)
        table = _Table(p.add(p.reshape(_counting(p, n), [1, n]), p.full([count, 1], Float32(0))), count, n)
        seeds = p.add(p.reshape(g, [1, n]), p.full([count, 1], Float32(0)))
        var numbers = List[Int]()
        for k in range(count):  # small-loop(the filtered axes)
            numbers.append(p.full([1, 1], Float32(axes[k])))
        fixed.append(p.join(numbers, 0))
        if slopes.numbers == n + 3 + extra:  # (a program that is told the boundary)
            fixed.append(p.full([count, 1], Float32(_mode_number(call.text("mode", String("reflect"))))))
            fixed.append(p.full([count, 1], Float32(call.real("cval", 0.0))))
    else:
        table = _windows(p, call, footprint, slopes.numbers - extra)
        seeds = p.reshape(g, [table.rows, slopes.values])
    # the numbers each row's program takes: what it reads, then what is the same for all, then the seeds
    var flat = p.line(x)
    var there = p.compare(RULE_GE, table.places, p.full([1, 1], Float32(0)))
    var places = p.mul(table.places, there)
    var constant = p.full([1, 1], Float32(call.real("cval", 0.0)))
    var parts: List[Int] = [p.pick(there, _index(p, flat, [places], [table.rows, table.reads]), constant)]
    for k in range(len(fixed)):  # small-loop(an axis' numbers)
        parts.append(fixed[k])
    if extra > 0:
        parts.append(p.add(p.reshape(q, [1, extra]), p.full([table.rows, 1], Float32(0))))
    parts.append(seeds)
    var rows = p.join(parts, 1)
    var pulled = program_at_rows(p, slopes.slopes_weighed(0, slopes.numbers), rows, slopes.numbers)
    var to_x = p.mul(p.narrow(pulled, 1, 0, table.reads), there)
    made.x = p.reshape(_add_at(p, [n], [places], [table.rows, table.reads], to_x), dims)
    if extra > 0:
        made.q = p.reshape(p.sum(p.narrow(pulled, 1, slopes.numbers - extra, extra), [0]), p.dims(q))
    return made^


def _axes_of(call: RuleCall, rank: Int) -> List[Int]:
    """The filtered axes, all of them where none is named."""
    var axes = call.whole_list("axes")
    if len(axes) == 0:
        for k in range(rank):  # small-loop(the array's axes)
            axes.append(k)
    for k in range(len(axes)):  # small-loop(as above)
        if axes[k] < 0:
            axes[k] += rank
    return axes^


def _mode_number(mode: String) -> Int:
    """The number generic_laplace gives its program for a boundary mode; -1 for another word."""
    var names: List[String] = [String("nearest"), String("wrap"), String("reflect"), String("mirror"), String("constant"),
                               String("grid-wrap"), String("grid-constant")]
    for k in range(len(names)):  # small-loop(the modes)
        if mode == names[k]:
            return k
    return 2 if mode == "grid-mirror" else -1


def callables_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a filter's rule for this node into `r`; False: no rule for these arguments."""
    var x_at = call.array(String("input"))
    if x_at < 0 or call.complex or call.output != 0 or not rule_reads_all_but_program(call):
        return False
    if not _wants_only(call, r, [String("input"), String("extra_arguments")]) or call.array(String("output")) >= 0:
        return False
    var q_at = call.array(String("extra_arguments"))
    var laplace = call.name == "ndimage.generic_laplace"
    var program = _program(call, String("derivative2") if laplace else String("function"))
    if program.byte_length() == 0 or _mode_number(call.text("mode", String("reflect"))) < 0 and call.text("mode", String("")) != "valid":
        return False
    var n = call.in_shapes[x_at].count()
    if n < 1 or n > _MOST_ELEMENTS or call.out_shape.count() < 1:
        return False
    var slopes = ProgramSlopes(program)
    var extra = 0 if q_at < 0 else call.in_shapes[q_at].count()
    var numbers = slopes.numbers
    if numbers <= extra:
        return False
    var rows: Int
    if laplace:
        if numbers != n + 1 + extra and numbers != n + 3 + extra:
            return False
        rows = len(_axes_of(call, call.in_shapes[x_at].ndim))
        if rows < 1 or slopes.values != n:
            return False
    elif call.name == "ndimage.generic_filter1d":
        rows = max(n // max(slopes.values, 1), 1)
        if numbers - extra < slopes.values:
            return False
    else:
        rows = call.out_shape.count() // max(slopes.values, 1)
    if rows * (numbers + slopes.values) > _MOST_NUMBERS or numbers + slopes.values > _MOST_PROGRAM or call.in_ids[x_at]:
        return False
    var foot_at = call.array(String("footprint"))
    var x = r.keep_input(x_at)
    var q = r.keep_input(q_at) if q_at >= 0 else -1
    var footprint = r.keep_input(foot_at) if foot_at >= 0 else -1
    var g = r.gradient()
    var pulled = _pull(r.backward, call, slopes, x, q, footprint, g)
    r.give(x_at, pulled.x)
    if q_at >= 0:
        r.give(q_at, pulled.q)
    # the guard: the same products from a gradient of 1 have to be finite numbers
    var ones = r.guard.full(call.out_shape.dims(), Float32(1))
    var seen = _pull(r.guard, call, slopes, x_at, q_at, foot_at, ones)
    var bad = r.bad_answer(False)
    var flags: List[Int] = [_unbounded(r.guard, seen.x), r.guard.worst(bad)]
    if q_at >= 0:
        flags.append(_unbounded(r.guard, seen.q))
    var all = r.guard.join(flags, 0)
    r.refuse_if(all, String("the program's value or its derivative is not a finite number at one of the windows"))
    return True


def _unbounded(mut p: RuleProgram, v: Int) raises -> Int:
    """One value, not 0 where an element of v is not a finite number."""
    var line = p.line(v)
    var itself = p.sub(line, line)
    return p.worst(p.compare(RULE_NE, itself, p.number(itself, Float32(0))))


def rule_reads_all_but_program(call: RuleCall) raises -> Bool:
    """`rule_reads_all` of the named values other than the user's program, which is handed on by its own words."""
    var own = RuleCall(call.name, List[String](), call.values, call.array_keys, call.array_inputs, call.in_shapes, call.in_ids,
                       call.out_shape, call.output, call.complex)
    own.values.clear()
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[k] != "function" and call.keys[k] != "derivative2" and call.keys[k] != "extra_keywords":
            own.keys.append(call.keys[k].copy())
            own.values.append(call.values[k].copy())
    return rule_reads_all(own)


# ================================================================================================ the formulas
def callables_admits(call: RuleCall) -> Bool:
    """Whether the formula reads every tensor given for a setting: `sampling` alone."""
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        var listed = False
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            listed = listed or call.array_inputs[k] == i
        if not listed:
            return False
    return call.array(String("output")) < 0 and call.array(String("distances")) < 0 and call.array(String("indices")) < 0


def callables_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex or call.output != 0:
        return -1
    if call.name == "ndimage.geometric_transform":
        return _moved(call, s)
    if call.name == "ndimage.labeled_comprehension":
        return _grouped(call, s)
    return _distances(call, s)


def _moved(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("input"))
    var q = s.arg(String("extra_arguments"))
    var program = _program(call, String("mapping"))
    if x < 0 or program.byte_length() == 0 or s.p.rank(x) < 1:
        return -1
    var slopes = ProgramSlopes(program)
    var dims = call.out_shape.dims()
    var axes = len(dims)
    var count = call.out_shape.count()
    var extra = 0 if q < 0 else s.p.shapes[q].count()
    var rank = s.p.rank(x)
    if axes < 1 or slopes.numbers != axes + extra or slopes.values != rank or count * slopes.numbers > _MOST_NUMBERS:
        return -1
    # each element of the answer, a row: its coordinates, then the extra numbers
    var parts = List[Int]()
    for k in range(axes):  # small-loop(the answer's axes)
        var ones = List[Int](length=axes, fill=1)
        ones[k] = dims[k]
        parts.append(s.p.reshape(_spread(s.p, s.p.reshape(_counting(s.p, dims[k]), ones), dims), [count, 1]))
    if extra > 0:
        parts.append(s.p.add(s.p.reshape(s.hold(q), [1, extra]), s.p.full([count, 1], Float32(0))))
    var rows = s.p.join(parts, 1)
    var places = s.p.transpose(program_at_rows(s.p, program, rows, rank))  # (rank, count)
    if extra > 0 and s.wants(String("extra_arguments")):
        var step = s.p.reshape(s.p.sub(q, s.hold(q)), [extra, 1])
        var moves = List[Int]()
        for a in range(rank):  # small-loop(the input's axes)
            var slope = program_at_rows(s.p, slopes.slopes(a, axes, extra), rows, extra)
            moves.append(s.p.reshape(s.p.matmul(s.hold(slope), step), [1, count]))
        places = s.p.add(s.hold(places), s.p.join(moves, 0))
    var at: List[Int] = [rank]
    for k in range(axes):  # small-loop(the answer's axes)
        at.append(dims[k])
    var names = List[String]()
    var values = call.values.copy()
    values.clear()
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        ref key = call.keys[k]
        if key == "order" or key == "mode" or key == "cval" or key == "prefilter":
            names.append(key.copy())
            values.append(call.values[k].copy())
    var made = s.call_with(String("ndimage.map_coordinates"), [String("input"), String("coordinates")], [x, s.p.reshape(places, at)],
                           names, values, dims)
    stated_checked_by_size(s, made, s.answer)
    return made


def _distances(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The Euclidean distance in the spacing, at the nearest zeros the function names."""
    var spacing = s.arg(String("sampling"))
    var at = -1
    for k in range(len(s.array_keys)):  # small-loop(the node's array arguments)
        if s.array_keys[k] == "input":
            at = s.raw[k]
    if spacing < 0 or at < 0 or s.p.rank(at) < 1:
        return -1
    var metric = call.text("metric", String("euclidean"))
    if metric != "euclidean":
        return -1  # (the other metrics count steps, and read no spacing)
    var dims = s.p.dims(at)
    var rank = len(dims)
    if s.p.shapes[spacing].count() != 1 and s.p.shapes[spacing].count() != rank:
        return -1
    var full: List[Int] = [rank]
    for k in range(rank):  # small-loop(the array's axes)
        full.append(dims[k])
    var line = s.p.line(spacing)
    var members = rule_mark(String("input"), 0) + ", \"sampling\": {\"@value\": 1}, \"return_indices\": true"
    var found = s.p.call(call.name, [at, s.hold(line)], members, dims)
    var nearest = s.p.values(s.p.output(found, 1, full), True)
    var total = -1
    for a in range(rank):  # small-loop(the array's axes)
        var ones = List[Int](length=rank, fill=1)
        ones[a] = dims[a]
        var here = s.p.reshape(_counting(s.p, dims[a]), ones)
        var there = s.p.reshape(s.p.narrow(nearest, 0, a, 1), dims)
        var size = line if s.p.dim(line, 0) == 1 else s.p.narrow(line, 0, a, 1)
        var leg = s.p.mul(s.p.sub(here, there), size)
        var square = s.p.mul(leg, leg)
        total = square if total < 0 else s.p.add(total, square)
    var made = s.formula(String("where(gt(t,0),sqrt(where(gt(t,0),t,1)),0)"), [String("t")], [total])
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)


# ------------------------------------------------------------------------------------------------ a function of a label's elements
comptime _OPS_BINARY_FIRST = 2  # add, sub, mul, div: 2 .. 5


def _grouped(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The program read node by node: a value of a label's elements is (elements, labels), one of the label (1, labels)."""
    var x = s.arg(String("input"))
    var labels = s.arg(String("labels"))
    var program = _program(call, String("func"))
    if x < 0 or program.byte_length() == 0:
        return -1
    var n = s.p.shapes[x].count()
    if n < 1 or n > _MOST_ELEMENTS:
        return -1
    var wanted = call.whole_list("index")
    var asked = s.arg(String("index"))
    var groups = max(len(wanted), 1) if asked < 0 else s.p.shapes[asked].count()
    if n * groups > _MOST_NUMBERS or call.out_shape.count() != groups:
        return -1
    var ones = s.p.full([n, groups], Float32(1))
    var inside = ones
    if labels >= 0:
        var each = s.p.reshape(_spread(s.p, labels, s.p.dims(x)), [n, 1])
        if asked >= 0:
            inside = s.p.compare(RULE_EQ, each, s.p.reshape(asked, [1, groups]))
        elif len(wanted) > 0:
            var numbers = List[Int]()
            for k in range(len(wanted)):  # small-loop(the labels asked for)
                numbers.append(s.p.full([1, 1], Float32(wanted[k])))
            inside = s.p.compare(RULE_EQ, each, s.p.join(numbers, 1))
        else:
            inside = s.p.compare(RULE_GT, each, s.p.full([1, 1], Float32(0)))
    elif asked >= 0 or len(wanted) > 0:
        return -1
    inside = s.hold(s.p.mul(inside, ones))
    var counts = s.p.sum(inside, [0])
    var some = s.p.compare(RULE_GT, counts, s.p.full([1, 1], Float32(0)))
    # an element outside a label is given one of the label's own values: no step meets a number the label does not hold
    var column = s.p.reshape(x, [n, 1])
    var most = s.p.largest(s.p.pick(inside, s.hold(column), s.p.full([1, 1], Float32(-3.0e38))), [0])
    var safe = s.p.pick(some, most, s.p.full([1, 1], Float32(1)))
    var given: List[Int] = [s.p.pick(inside, column, s.hold(safe))]
    if call.truth("pass_positions", False):
        var places = s.p.reshape(_counting(s.p, n), [n, 1])
        var last = s.p.largest(s.p.mul(inside, places), [0])
        given.append(s.p.pick(inside, places, last))
    var made = _node_by_node(s, program, given, inside, s.p.pick(some, counts, s.p.full([1, 1], Float32(1))))
    if made < 0:
        return -1
    var known = s.hold(s.p.reshape(s.answer, [1, groups]))
    var y = s.p.pick(some, s.p.add(made, s.p.full([1, groups], Float32(0))), known)  # (an empty label answers the default)
    stated_checked(s, y, s.answer)
    return s.shaped(y, call.out_shape)


def _node_by_node(mut s: RuleStatement, program: String, given: List[Int], inside: Int, counts: Int) raises -> Int:
    """The program's value for every label, (1, labels); -1 where a node is none of these: elementwise steps, sums and means of every
    element, constants of one value, a reshape that keeps the elements in a line."""
    var record = program_loaded(program)
    var r = ProgramRecord(record.ints)
    if len(r.inputs) != len(given):
        return -1
    var values = given.copy()
    var long = List[Bool](length=len(given), fill=True)  # by value: one number an element
    var single = List[Int]()  # by parameter: its value
    var word = 0
    for k in range(len(r.params)):  # small-loop(the program's parameters)
        var count = 1
        for a in range(len(r.params[k])):  # small-loop(a shape's axes)
            count *= r.params[k][a]
        if count != 1:
            return -1
        single.append(s.p.full([1, 1], record.params[word]))
        word += 1
    var at = 0
    for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per binding
        ref node = r.nodes[k]
        var args = List[Int]()
        var wide = False
        for j in range(len(node.refs)):  # small-loop(a node's operands)
            var rf = node.refs[j]
            args.append(values[rf] if rf >= 0 else single[-rf - 1])
            wide = wide or (rf >= 0 and long[rf])
        var number = record.floats[at] if node.floats > 0 else Float32(0)
        at += node.floats
        var made = _one_step(s, node.code, node.ints, args, number, node.floats, wide, inside, counts)
        if made < 0:
            return -1
        values.append(made)
        long.append(wide and not (node.code == 15 or node.code == 16 or node.code == 35 or node.code == 36))
    if r.answer < 0:
        return single[-r.answer - 1]
    return -1 if long[r.answer] else values[r.answer]


def _one_step(mut s: RuleStatement, code: Int, ints: List[Int], args: List[Int], number: Float32, floats: Int, wide: Bool, inside: Int,
              counts: Int) raises -> Int:
    """One node of the user-model language (usermodel/lower.mojo) over (elements, labels); -1: none of `_node_by_node`'s."""
    var n = len(args)
    if n == 2:
        if code >= _OPS_BINARY_FIRST and code <= 5:
            return s.p._binary(code, args[0], args[1])
        if code == 65 or code == 66 or code == 67:  # pow, minimum, maximum
            return s.p._binary(code, args[0], args[1])
        return -1
    if n == 0:  # full
        var count = 1
        for k in range(len(ints)):  # small-loop(a shape's axes)
            count *= ints[k]
        return s.p.full([1, 1], number) if code == 30 and count == 1 else -1
    if n != 1:
        return -1
    var x = args[0]
    if code == 12 and floats == 1:
        return s.p.scale(x, number)
    if code == 65 and floats == 1:
        return s.p.power(x, number)
    if code == 9 or code == 10 or code == 11 or code == 8 or code == 57 or code == 61 or code == 62 or code == 64:
        return s.p._unary(code, x)  # exp, log, sqrt, tanh, abs, sin, cos, reciprocal
    var text = String("")
    if code == 6:
        text = String("where(gt(x,0),x,0)")
    elif code == 7:
        text = String("sigmoid(x)")
    elif code == 48:
        text = String("erf(x)")
    elif code == 50:
        text = String("softplus(x)")
    if text.byte_length() > 0:
        return s.formula(text, [String("x")], [x])
    if code == 29:  # detach
        return s.hold(x)
    if code == 14 or code == 33:  # a reshape: of one number, or of the line of the elements to a line
        return x if not wide or (code == 33 and len(ints) == 2 and ints[1] == -1) else -1
    if code == 15 or code == 16 or code == 35 or code == 36:
        # (a sum or a mean along an axis of a line is over all of it)
        if not wide:
            return x
        var total = s.p.sum(s.p.mul(x, inside), [0])
        return s.p.div(total, counts) if code == 16 or code == 36 else total
    return -1
