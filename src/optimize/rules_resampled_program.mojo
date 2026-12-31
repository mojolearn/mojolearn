# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE BOOTSTRAP AND OF THE PERMUTATION TEST, whichever way their statistic is given (lane w1287, 2026-12-31), answered by
optimize/rule_rows_integrate.mojo: a named statistic by resample/rules_resampled.mojo's formulas, a saved program by the ones here.

WHERE IT LIVES. Beside the evaluation of the program, as the filters' rules do (optimize/rules_program_windows.mojo): the unit `integrate`
compiles a program's lowering anyway, the unit that holds the two functions' table (meta) does not (capi/split/front/autograd/rule_rows.mojo
`_beside`). A rule is found by its function's name, so the named statistics' formulas are answered here too; they are the resampling
family's own file, and nothing of them is written twice.

A SAVED PROGRAM f of the samples x, one behind another N numbers. A resample r reads them at places P(r, k) that depend on neither the data
nor the program, so D_r = f(x[P_r]) moves by sum over k of (df / dv_k)(x[P_r]) dx[P(r, k)], the slopes f's own backward
(optimize/program_slopes.mojo).
  permutation_test   the statistic of the data, r a slice of the data as they are; the p-value and the counts have no gradient and are refused
  monte_carlo_test   the same
  bootstrap          the distribution, its deviation, the estimate, and the interval by 'percentile', 'basic' and 'BCa', whose acceleration is
                     of the program over samples one observation shorter: its record with its inputs' extents changed (`program_sized`), as
                     the function itself lowers it. A program captured for samples of other lengths is differentiated the same way
WHERE A RESAMPLE READS IS ASKED OF THE BOOTSTRAP ITSELF: over the numbers 0 .. n - 1 in a sample's place and, behind the samples, one more
whose every number is k, with the statistic sum_i x_i max(0, 1 - |i - y_i|), which is the number drawn into place k. k is a slice of its own,
and every slice draws the same places. A further sample moves no other one's draws; of samples resampled together it is resampled with them.

REFUSED in words: of the bootstrap samples of more than one axis and bootstrap_result; a program that calls functions of the library.

CARE: once per node, output and set of shapes; the table of the places holds a value a resample and observation, and as many evaluations a
place, together at most 2^26 numbers. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_checked, stated_reads_all
from autograd.function_rule_statistics import named_statistic
from autograd.function_rule_steps import _counting, _formula, _index, _spread
from autograd.rule_text import rule_value_text as _value_text
from core.native_json_value import JsonDoc
from optimize.program_slopes import ProgramSlopes, program_at_rows, program_sized
from optimize.rule_arguments import rule_objective, rule_opened, rule_program_of
from resample.rules_resampled import bca_middle, bca_turn, fn_resampled_state, interval_ends

comptime _MOST_NUMBERS = 67108864


def resampled_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    var program = String("") if root < 0 else rule_program_of(doc, root, "statistic")
    if call.complex or not stated_reads_all(call, False):
        return -1
    if program.byte_length() == 0:
        return fn_resampled_state(call, s)
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == "bootstrap_result":
            return -1
    var samples = s.items(String("data"))
    if call.name != "stats.bootstrap":
        return _tested(call, s, program, samples)
    var sizes = List[Int]()
    var lines = List[Int]()
    var all = 0
    for j in range(len(samples)):  # small-loop(the samples)
        if s.p.rank(samples[j]) != 1:
            return -1
        sizes.append(s.p.dim(samples[j], 0))
        lines.append(samples[j])
        all += sizes[j]
    program = program_sized(program, sizes)
    if len(sizes) == 0 or program.byte_length() == 0:
        return -1
    var slopes = ProgramSlopes(program)
    if slopes.numbers != all or slopes.values != 1 or slopes.called.byte_length() > 0:
        return -1
    var line = s.p.join(lines, 0)
    return _bootstrap(call, s, program, slopes, sizes, line, all)


def _tested(call: RuleCall, mut s: RuleStatement, saved: String, samples: List[Int]) raises -> Int:
    """The statistic of a test's data: the program of each slice of the samples along `axis`, a row of the samples' observations one behind
    another. The samples have as many axes as each other, and broadcast apart from `axis` as the test's own do."""
    if call.output != 0 or len(samples) == 0:
        return -1
    var rank = s.p.rank(samples[0])
    var axis = call.whole("axis", 0)
    axis = axis + rank if axis < 0 else axis
    if axis < 0 or axis >= rank:
        return -1
    var order = List[Int]()
    var shape = List[Int]()  # the slices' axes
    for k in range(rank):  # small-loop(the axes)
        if k == axis:
            continue
        order.append(k)
        var extent = 1
        for j in range(len(samples)):  # small-loop(the samples)
            if s.p.rank(samples[j]) == rank and s.p.dim(samples[j], k) != 1:
                extent = s.p.dim(samples[j], k)
        shape.append(extent)
    order.append(axis)
    var count = 1
    for k in range(len(shape)):  # small-loop(the slices' axes)
        count *= shape[k]
    var parts = List[Int]()
    var sizes = List[Int]()
    var all = 0
    for j in range(len(samples)):  # small-loop(the samples)
        if s.p.rank(samples[j]) != rank:
            return -1
        var n = s.p.dim(samples[j], axis)
        sizes.append(n)
        var dims = shape.copy()
        dims.append(n)
        parts.append(s.p.reshape(_spread(s.p, s.p.permute(samples[j], order), dims), [count, n]))
        all += n
    var program = program_sized(saved, sizes)
    if program.byte_length() == 0:
        return -1
    var slopes = ProgramSlopes(program)
    if count < 1 or slopes.numbers != all or slopes.values != 1 or slopes.called.byte_length() > 0:
        return -1
    var made = _moved(s, program, slopes, s.p.join(parts, 1), all)
    if len(shape) == 0:
        shape.append(1)
    var seen = s.p.reshape(made, shape)
    stated_checked(s, seen, s.answer)
    return seen


def _moved(mut s: RuleStatement, program: String, slopes: ProgramSlopes, read_: Int, all: Int) raises -> Int:
    """The program's values (rows, 1) of the numbers `read_` (rows, all), with their slopes in them."""
    var held = s.hold(read_)
    var values = s.hold(program_at_rows(s.p, program, held, 1))
    var steep = s.hold(program_at_rows(s.p, slopes.slopes(0, 0, all), held, all))
    return s.p.add(values, s.p.sum(s.p.mul(steep, s.p.sub(read_, held)), [1]))


def _picking(sizes: List[Int], j: Int) -> String:
    """The program of the samples and of one more of sample j's length: sum_i x_i max(0, 1 - |i - y_i|), x sample j (module note). The words
    are usermodel/lower.mojo THE RECORD's: version, inputs, parameters (0 .. n - 1; ones; a column of ones), nodes, the answer."""
    var n = sizes[j]
    var m = len(sizes) + 1  # the inputs, the last y
    var size = String(n)
    var ints = String("1, ") + String(m)
    for k in range(len(sizes)):  # small-loop(the samples)
        ints += ", 1, " + String(sizes[k])
    ints += ", 1, " + size
    ints += ", 3, 1, " + size + ", 1, " + size + ", 2, " + size + ", 1"
    ints += ", 7"
    ints += ", 3, 2, -1, " + String(m - 1) + ", 0, 0"                       # i - y
    ints += ", 57, 1, " + String(m) + ", 0, 0"                              # its size
    ints += ", 3, 2, -2, " + String(m + 1) + ", 0, 0"                       # 1 less it
    ints += ", 6, 1, " + String(m + 2) + ", 0, 0"                           # not below 0
    ints += ", 4, 2, " + String(j) + ", " + String(m + 3) + ", 0, 0"        # times x
    ints += ", 14, 1, " + String(m + 4) + ", 2, 1, " + size + ", 0"         # as a row
    ints += ", 1, 2, " + String(m + 5) + ", -3, 0, 0"                       # their sum
    ints += ", 1, " + String(m + 6) + ", 2, 1, 1"
    var params = String("")
    for i in range(n):  # small-loop(one sample's places: the table below is bounded)
        params += String(i) + ".0, "
    for i in range(2 * n):  # small-loop(as above)
        params += "1.0, " if i + 1 < 2 * n else "1.0"
    return String("[[") + ints + "], [], [" + params + "]]"


def _drawn_places(call: RuleCall, mut s: RuleStatement, sizes: List[Int], drawn: Int) raises -> Int:
    """Where every resample reads, as places of the samples one behind another: (resamples, all)."""
    var parts = List[Int]()
    var start = 0
    for j in range(len(sizes)):  # small-loop(the samples)
        var n = sizes[j]
        var args = List[Int]()
        var words = String("\"data\": [")
        for k in range(len(sizes)):  # small-loop(as above)
            args.append(_counting(s.p, n) if k == j else s.p.full([sizes[k]], Float32(0)))
            words += "{\"@input\": " + String(k) + "}, "
        # slice k's further sample: k, n times
        args.append(s.p.add(s.p.reshape(_counting(s.p, n), [n, 1]), s.p.full([n, n], Float32(0))))
        words += "{\"@input\": " + String(len(sizes)) + "}], \"method\": \"percentile\", \"axis\": -1, \"statistic\": " + rule_objective(String(""), _picking(sizes, j))
        for k in range(len(call.keys)):  # small-loop(the call's named values)
            ref key = call.keys[k]
            if key == "n_resamples" or key == "paired" or key == "rng" or key == "random_state" or key == "r_first":
                var fine = True
                words += String(", \"") + key + "\": " + _value_text(call.values[k], fine)
        var called = s.p.call(call.name, args, words, [n, 2])
        var own = s.p.transpose(s.p.output(called, 1, [n, drawn]))  # (resamples, places)
        parts.append(s.p.add(own, s.p.full([1, 1], Float32(start))))
        start += n
    return s.hold(s.p.join(parts, 1))


def _bootstrap(call: RuleCall, mut s: RuleStatement, program: String, slopes: ProgramSlopes, sizes: List[Int], line: Int, all: Int) raises -> Int:
    var drawn = call.whole("n_resamples", 9999)
    var how = call.text("method", String("BCa")).lower()
    if call.output > 4 or drawn < 2:
        return -1
    var estimate = -1
    if call.output == 3 or call.output == 0:
        estimate = s.p.reshape(_moved(s, program, slopes, s.p.reshape(line, [1, all]), all), [1])
    if call.output == 3:
        stated_checked(s, estimate, s.answer)
        return estimate
    if call.output == 0 and how != "percentile" and how != "basic" and how != "bca":
        return -1
    var most = 0
    for j in range(len(sizes)):  # small-loop(the samples)
        most = max(most, sizes[j])
    if drawn * all * (most + 1) > _MOST_NUMBERS:
        return -1
    var places = _drawn_places(call, s, sizes, drawn)
    var values = _moved(s, program, slopes, _index(s.p, line, [places], [drawn, all]), all)
    var spread = s.p.reshape(values, [1, drawn])
    if call.output == 1:
        stated_checked(s, spread, s.answer)
        return spread
    if call.output == 2:
        var made = named_statistic(s, String("std"), [spread], 0.0, 1)
        stated_checked(s, made, s.answer)
        return made
    var ordered = s.sorted(spread)
    if call.output == 4:
        stated_checked(s, ordered, s.answer)
        return ordered
    if how != "bca":
        return interval_ends(call, s, estimate, ordered, drawn, how, -1, -1)
    var turn = _left_out(call, s, program, sizes, line)
    if turn < 0:
        return -1
    return interval_ends(call, s, estimate, ordered, drawn, how, bca_middle(s, spread, estimate, drawn), turn)


def _left_out(call: RuleCall, mut s: RuleStatement, program: String, sizes: List[Int], line: Int) raises -> Int:
    """The acceleration of 'BCa': the program, over one observation less, of each sample (of samples drawn together, of all) without each
    of its observations in turn (resample/program_statistic.mojo). -1: a program that has no form of that length."""
    var paired = len(sizes) > 1 and call.truth("paired", False)
    var lefts = List[Int]()
    for j in range(1 if paired else len(sizes)):  # small-loop(the samples)
        var n = sizes[j]
        var own = List[Int]()
        var all = 0
        for q in range(len(sizes)):  # small-loop(as above)
            own.append(sizes[q] - 1 if paired or q == j else sizes[q])
            all += own[q]
        var shorter = program_sized(program, own)
        if shorter.byte_length() == 0 or n * all > _MOST_NUMBERS:
            return -1
        var parts = List[Int]()
        var start = 0
        for q in range(len(sizes)):  # small-loop(as above)
            # row i reads the places 0 .. of the sample, and past i the next one where it is left out
            var place = _spread(s.p, s.p.reshape(_counting(s.p, own[q]), [1, own[q]]), [n, own[q]])
            if own[q] < sizes[q]:
                var row = _spread(s.p, s.p.reshape(_counting(s.p, n), [n, 1]), [n, own[q]])
                place = _formula(s.p, String("t+1-lt(t,i)"), [String("t"), String("i")], [place, row], List[String]())[0]
            parts.append(s.p.add(place, s.p.full([1, 1], Float32(start))))
            start += sizes[q]
        var places = s.hold(s.p.join(parts, 1))
        var slopes = ProgramSlopes(shorter)
        lefts.append(s.p.reshape(_moved(s, shorter, slopes, _index(s.p, line, [places], [n, all]), all), [n]))
    return bca_turn(s, lefts)


def resampled_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "stats.bootstrap":
        return String(". Its rule gives gradients with respect to data, samples of one dimension: one or two of a named statistic; as many as "
                      + "a saved program that calls no function of the library takes")
    if name == "stats.permutation_test":
        return String(". Its rule gives gradients with respect to data, of the statistic, a named one or a saved program that calls no "
                      + "function of the library: the p-value counts rearrangements")
    if name == "stats.monte_carlo_test":
        return String(". Its rule gives gradients with respect to data, of the statistic, a named one or a saved program that calls no "
                      + "function of the library: the p-value counts drawn samples")
    return String("")
