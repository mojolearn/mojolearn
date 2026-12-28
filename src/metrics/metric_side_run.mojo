# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORED SIDE WHOSE RESPONSE IS ON THE DEVICE (lane w708c): what the metric runs ask of a response they cannot read
on the host.

A search scorer's `response` (predicted class codes, float32 predictions or decision values) is a host address, or THE
FOLD X WORD of a resident slot (core/fold_x_word.mojo, negative): a member's predictions left on the device, which a
metric scores there. The programs read the slot in place of the host words (core/arena_prog_run.mojo MetricKeptInputs,
which the caller's route carries, keyed by the same word). What the runs read of the response before their program is
asked here:

  side_all_finite      are the words finite: the host scan, or the store's scan on the device (one word home)
  side_marks           which of the classes 0 .. k-1 the codes hold: one counting stage on the device (k + 1 group
                       starts home), no code
  side_mapped          the program with its code inputs mapped through a class table first, in place, on the device
                       (`MetricProgramPlan.with_maps`): the codes the host map would have handed, so the same bits

The true side always has host words (the caller's own column). COST: a host response pays one compare of its address per
run; a device response one or two small programs more per score, in place of a download of its rows and an upload of
their copy. Serial by nature: one program at a time on one device."""
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.fold_x_word import fold_x_slot
from core.host_finite_scan import host_all_finite_f32
from core.metrics_program_plan import MetricProgramPlan
from core.native_descriptor_call import native_descriptor_call
from core.xmetrics_descriptor_schema import MP_DEV_FIRST_NONFINITE
from metrics.mcls_common_run import MC_NONE


@always_inline
def side_on_device(address: Int) -> Bool:
    """`address` is a fold X word, not host memory."""
    return address < 0


def side_all_finite(route: MetricRoute, address: Int, words: Int) raises -> Bool:
    """Whether the `words` float32 words of a side are finite."""
    if side_on_device(address):
        if not route.store:
            raise Error("RuntimeError: a device-resident response needs an image with a resident store")
        var ints: List[Int] = [fold_x_slot(address), words]
        return native_descriptor_call(route.program, MP_DEV_FIRST_NONFINITE, List[Int](), ints, List[Float64]()) < 0
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), words)


def side_marks(route: MetricRoute, codes: Int, n: Int, k: Int, mut marks: List[Int32]) raises:
    """Set `marks[c]` to 0 for every class c in 0 .. k-1 among the `n` int32 `codes` of a device response (the marks the
    host passes write; an absent class keeps its word). A code outside the classes is refused in their words."""
    if n < 1:
        return
    var plan = MetricProgramPlan()
    var key = plan.input(n)
    var starts = plan.group(key, n, k, MC_NONE, 1, MC_NONE, 0)[0]  # width 0: the counting sort's group starts only
    var addresses: List[Int] = [codes]
    var sizes: List[Int] = [n]
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    if arena.i32(starts + k) != n:
        raise Error("ValueError: y codes outside [0, n_classes)")
    for c in range(k):  # small-loop(the class codes: their group's length)
        if arena.i32(starts + c + 1) > arena.i32(starts + c):
            marks[c] = 0


def side_host_marks(codes: Int, n: Int, k: Int, mut marks: List[Int32]) raises:
    """`side_marks` of host codes (the true side of a device response)."""
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
    for i in range(n):  # driver-loop: over the side's rows (the classes y_true holds, a mark per code)
        var c = Int(p[unsafe_offset=i])
        if c < 0 or c >= k:
            raise Error("ValueError: y codes outside [0, n_classes)")
        marks[c] = 0


def side_ranks(mut marks: List[Int32]) -> Int:
    """Each marked class's rank among the marked ones, in place (an absent class keeps -1); the count of them."""
    var count = 0
    for c in range(len(marks)):  # small-loop(the class codes: their ranks)
        if marks[c] == 0:
            marks[c] = Int32(count)
            count += 1
    return count


def side_mapped(plan: MetricProgramPlan, first: Int, n: Int, tables: List[List[Int32]]) raises -> MetricProgramPlan:
    """`plan` with its buffer inputs `first`, `first` + 1, ... (`n` int32 codes each, one a table) mapped through
    `tables` before its stages."""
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
    return plan.with_maps(ats, ns, tables)
