# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORED SIDE'S CLASS CODES AND A RESPONSE ON THE DEVICE (lanes w708c, w1052): what the metric runs ask of a side before
their program, without a pass over its rows on the host.

A search scorer's `response` (predicted class codes, float32 predictions or decision values) is a host address, or THE
FOLD X WORD of a resident slot (core/fold_x_word.mojo, negative): a member's predictions left on the device, which a
metric scores there. The programs read the slot in place of the host words (core/arena_prog_run.mojo MetricKeptInputs,
which the caller's route carries, keyed by the same word). What the runs read of the response before their program is
asked here:

  side_all_finite      are the words finite: the host scan, or the store's scan on the device (one word home)
  side_marks           which of the classes 0 .. k-1 the codes of one side or of both hold: one program of a counting
                       stage a side (k + 1 group starts home each), no code
  side_classes, side_one_class, side_listed
                       the class table a metric codes a side by: the held classes' ranks, a flag of one class, the
                       places of the caller's labels (k words, made of the marks)
  side_mapped          the program with its code inputs mapped through a class table first, in place, on the column that
                       scores (`MetricProgramPlan.with_maps`)

COST: a label metric runs one small program more per scored side (the marks) where the host walked the side's rows twice;
its own program maps the codes in its first stage. Serial by nature: one program at a time on one device."""
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.fold_x_word import fold_x_slot
from core.host_finite_scan import host_all_finite_f32
from core.hostptr import i32_ptr
from core.metric_route import MAP_CODES
from core.metrics_program_plan import MetricProgramPlan
from core.native_descriptor_call import native_descriptor_call
from core.xmetrics_descriptor_schema import MP_DEV_FIRST_NONFINITE
from metrics.mcls_common_run import MC_NONE


@always_inline
def side_on_device(address: Int) -> Bool:
    """`address` is a fold X word, not host memory."""
    return address < 0


def side_all_finite(route: MetricRoute, address: Int, words: Int) raises -> Bool:
    """Whether the `words` float32 words of a side are finite. Codes and ids that the caller's route reads as numbers are;
    chosen columns of an answer are tested as the route reads them, by one program."""
    if route.maps(address):
        return route.codes(address) or not side_flagged(route, address, words, SIDE_SCAN_NONFINITE)
    if side_on_device(address):
        if not route.store:
            raise Error("RuntimeError: a device-resident response needs an image with a resident store")
        var ints: List[Int] = [fold_x_slot(address), words]
        return native_descriptor_call(route.program, MP_DEV_FIRST_NONFINITE, List[Int](), ints, List[Float64]()) < 0
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), words)


#: side_flagged's tests (x_metrics/tail.mojo flag_scan)
comptime SIDE_SCAN_FRACTION = 3   # a number that is not whole, or not finite
comptime SIDE_SCAN_SHARE = 4      # outside [0, 1]
comptime SIDE_SCAN_NONFINITE = 5
comptime SIDE_SCAN_WEIGHT = 6     # not finite, or below zero
comptime SIDE_SCAN_NONZERO = 7


def side_flagged(route: MetricRoute, address: Int, words: Int, test: Int) raises -> Bool:
    """Whether a float32 word at `address`, as the route reads it, is what `test` looks for (SIDE_SCAN_*): one program, one
    word home."""
    if words < 1:
        return False
    var plan = MetricProgramPlan()
    var given = plan.input(words)
    var flag = plan.want(plan.scan_flag(given, words, test), 1, -1, 1)
    var addresses: List[Int] = [address]
    var sizes: List[Int] = [words]
    return metric_inputs_run(route, plan, addresses, sizes).i32(flag) != 0


def side_weights_check(route: MetricRoute, address: Int, n: Int, caller: String) raises:
    """core/reg_check_weights.mojo's rule and words over a scored side's `n` float32 weights, by one program: no weight is
    read on the host."""
    var plan = MetricProgramPlan()
    var given = plan.input(n)
    var refused = plan.want(plan.scan_flag(given, n, SIDE_SCAN_WEIGHT), 1, -1, 1)
    var positive = plan.want(plan.scan_flag(given, n, SIDE_SCAN_NONZERO), 1, -1, 1)
    var addresses: List[Int] = [address]
    var sizes: List[Int] = [n]
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    if arena.i32(refused) != 0:
        raise Error("mojolearn " + caller + ": sample_weight must have finite nonnegative entries")
    if arena.i32(positive) == 0:
        raise Error("mojolearn " + caller + ": sample_weight must have positive total weight")


@always_inline
def side_codes_held(grouped: Int, n: Int) raises:
    """Refuse a side of which a counting sort over the classes put only `grouped` of the `n` rows into a group: the others'
    codes are outside the classes."""
    if grouped != n:
        raise Error("ValueError: y codes outside [0, n_classes)")


def side_marks(route: MetricRoute, sides: List[Int], n: Int, k: Int, mut marks: List[Int32]) raises:
    """Set `marks[c]` to 0 for every class c in 0 .. k-1 among the int32 codes of `sides` (`n` each, host words or a device
    response; an absent class keeps its word): the counting sort's group starts of each, one program on the column that
    scores. A code outside the classes is refused."""
    if n < 1:
        return
    var each = List[List[Int32]](capacity=len(sides))
    for _ in range(len(sides)):  # small-loop(the sides: one or two)
        each.append(List[Int32](length=max(k, 1), fill=Int32(-1)))
    _side_marks_each(route, sides, n, k, each)
    for s in range(len(sides)):  # small-loop(the sides: one or two)
        for c in range(k):  # small-loop(the class codes)
            if each[s][c] == 0:
                marks[c] = 0


def _side_marks_each(route: MetricRoute, sides: List[Int], n: Int, k: Int, mut marks: List[List[Int32]]) raises:
    """`side_marks` with the marks of each side apart (`n` above 0): its one program."""
    var plan = MetricProgramPlan()
    var starts = List[Int](capacity=len(sides))
    var sizes = List[Int](capacity=len(sides))
    var keys = List[Int](capacity=len(sides))
    for _ in range(len(sides)):  # small-loop(the sides: one or two)
        keys.append(plan.input(n))
        sizes.append(n)
    for s in range(len(sides)):  # small-loop(the sides: one or two)
        starts.append(plan.group64(keys[s], n, k, MC_NONE, MC_NONE)[0])
    var arena = metric_inputs_run(route, plan, sides, sizes)
    for s in range(len(sides)):  # small-loop(the sides: one or two)
        side_codes_held(arena.i32(starts[s] + k), n)
        for c in range(k):  # small-loop(the class codes: their group's length)
            if arena.i32(starts[s] + c + 1) > arena.i32(starts[s] + c):
                marks[s][c] = 0


def side_classes(route: MetricRoute, sides: List[Int], n: Int, k: Int, mut held: Int) raises -> List[Int32]:
    """The class table that codes `sides` among the classes any of them holds, in the classes' order: a held class's rank,
    -1 for one none holds; `held` counts them. A program maps the codes through it as its first stage (`side_mapped`)."""
    var table = List[Int32](length=max(k, 1), fill=Int32(-1))
    side_marks(route, sides, n, k, table)
    held = side_ranks(table)
    return table^


def side_own_classes(route: MetricRoute, sides: List[Int], n: Int, k: Int, mut held: List[Int]) raises -> List[List[Int32]]:
    """`side_classes` of each side by itself, one table and one count a side, by the one program that counts them all."""
    var tables = List[List[Int32]](capacity=len(sides))
    for _ in range(len(sides)):  # small-loop(the sides: one or two)
        tables.append(List[Int32](length=max(k, 1), fill=Int32(-1)))
    if n > 0:
        _side_marks_each(route, sides, n, k, tables)
    held = List[Int](capacity=len(sides))
    for s in range(len(sides)):  # small-loop(the sides: one or two)
        held.append(side_ranks(tables[s]))
    return tables^


def side_one_class(k: Int, positive: Int) -> List[Int32]:
    """The class table of a flag: 1 for class `positive` (none: -1), 0 for another."""
    var table = List[Int32](length=max(k, 1), fill=Int32(0))
    if positive >= 0 and positive < k:
        table[positive] = Int32(1)
    return table^


def side_listed(table: List[Int32], k: Int, sel_at: Int, sel_n: Int, missing_words: String) raises -> List[Int32]:
    """The class table that codes a side among the caller's `labels`: `sel_n` int32 class codes at `sel_at`, in their order
    (a code >= k is a label no row holds), -1 for a class they do not name. `table`: `side_classes`' of the side; a class it
    holds that is not among the labels is refused with `missing_words` (no words: it stays -1)."""
    var sel = i32_ptr(sel_at)
    var span = k
    for j in range(sel_n):  # small-loop(the caller's labels)
        span = max(span, Int(sel[unsafe_offset=j]) + 1)
    var rank = List[Int32](length=max(span, 1), fill=Int32(-1))
    for j in range(sel_n):  # small-loop(the caller's labels: their ranks)
        var c = Int(sel[unsafe_offset=j])
        if c < 0 or rank[c] >= 0:
            raise Error("ValueError: labels must be unique")
        rank[c] = Int32(j)
    if missing_words.byte_length() > 0:
        for c in range(k):  # small-loop(the classes the side holds: each among the labels)
            if table[c] >= 0 and rank[c] < 0:
                raise Error(missing_words)
    return rank^


def side_ranks(mut marks: List[Int32]) -> Int:
    """Each marked class's rank among the marked ones, in place (an absent class keeps -1); the count of them."""
    var count = 0
    for c in range(len(marks)):  # small-loop(the class codes: their ranks)
        if marks[c] == 0:
            marks[c] = Int32(count)
            count += 1
    return count


def side_coded(plan: MetricProgramPlan, input: Int, n: Int, table: List[Int32]) raises -> MetricProgramPlan:
    """`side_mapped` of one code input."""
    var tables = List[List[Int32]](capacity=1)
    tables.append(table.copy())
    return side_mapped(plan, input, n, tables)


def side_mapped(plan: MetricProgramPlan, first: Int, n: Int, tables: List[List[Int32]]) raises -> MetricProgramPlan:
    """`side_mapped` of codes known to be among their tables' entries."""
    return side_mapped(plan, first, n, tables, List[Int](length=len(tables), fill=MAP_CODES))


def side_mapped(plan: MetricProgramPlan, first: Int, n: Int, tables: List[List[Int32]],
                forms: List[Int]) raises -> MetricProgramPlan:
    """`plan` with its buffer inputs `first`, `first` + 1, ... (`n` int32 codes each, one a table) mapped through
    `tables`, each read as its form says (MAP_CODES, or MAP_IDS: metrics/metric_side_labels.mojo `unasked_table`), before
    its stages."""
    var ats = List[Int]()
    var ns = List[Int]()
    var buffer = 0
    for k in range(len(plan.input_offsets)):  # driver-loop: over the program's input records
        if plan.input_consts[k] >= 0:
            continue
        if buffer >= first and buffer < first + len(tables):
            ats.append(plan.input_offsets[k])
            ns.append(n)
        buffer += 1
    return plan.with_maps(ats, ns, tables, forms)
