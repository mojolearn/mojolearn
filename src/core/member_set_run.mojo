# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of a SET OF NATIVE MEMBERS fitted together (lane bm-meta-2,
2026-11-22; docs/plans/PYTHON_AT_THE_BOUNDARY.md): the typed core of
bindings/member_set_door.mojo, moved here so that every meta-estimator's fit
RUN (Voting, MultiOutput, OneVsRest, Bagging, Stacking, ...) and a Mojo test
can fit a member set without CPython. No Python: no Python object parameter,
field, local or import.

The door keeps what touches CPython: UNPACK (`member_set_admit`: the
member's estimator, its family's admission, its plan words), THE PIN RULE
(a reference to the Python object that owns X), THE GIL RULE's lock
(releasing the GIL around `member_set_fit_free` and around a
`MEMBER_GIL_DOOR` member's turn) and PACK. Everything a fit reads is in
`MemberSetRun`, built by UNPACK; the module note of
bindings/member_set_door.mojo describes the two modes, the class-cover pass,
the gather and the lifetime rule, unchanged by the move: the same functions
run in the same order, so no bits change.

The RUN, in order (`member_set_fit` is all of it for a caller that holds no
GIL, a Mojo test or another RUN):
  1. `member_set_prepare`: the worker count, the workers' units (members
     whose kind has `MEMBER_GIL_FREE`) and the class-cover units.
  2. `member_set_fit_free` (no GIL may be needed): the class-cover pass on
     the host cores, then, unless a member's rows lack a class, the
     GIL-free members on `workers` host tasks.
  3. `member_set_turn` per other member, one after the other on the calling
     thread (the door holds or releases the GIL around each turn).
  4. `member_set_first_failure`: the first failing member in member order
     (its words in `errors`); the caller releases every state
     (`member_set_run_release`) and raises them.
"""
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined
from std.time import perf_counter_ns
from core.native_unit_os_threads_run import native_unit_cores
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_route import DEVICE_CPU
from core.host_parallel import host_parallelize
# lane nested-meta: a nested estimator's lent words at its fit
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free, MEMBER_OP_FIT, MEMBER_OP_CAPABILITIES,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_COLUMN_INDEX, MEMBER_SCOPE_NONE, MEMBER_FIT_OPTIONS,
)
from core.abi.abi_pins import member_pin_settle, member_y_pin_settle, member_weights_pin_settle
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_nested import member_fit_lent
from core.member_fit_handed import FoldHanded
from core.member_fit_work import member_fit_work
from core.device_route import DeviceRoute
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
# lane w1073: X in a hand-off slot (`member_slot_drawn`)
from core.io.io_core import MemberHandoff, member_handoff_free, member_handoff_new, member_word_view
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_columns import member_handoff_columns, member_handoff_rows
# lane w1143: targets made of a y in a slot (`MemberTargetRule`)
from core.io.io_columns import member_handoff_class_rows
from core.io.io_words import member_handoff_class_weight_rows, member_handoff_mapped, member_y_floats
from core.io.io_core import member_handoff_input, member_x_word
from core.member_predict_dst import MemberLeft
from core.member_csr_x import member_csr_mark, member_laid_view
from core.member_notices import member_notices_take  # `member_set_refused_notices`
from core.session_room import session_room  # `_together_rooms`
from core.step_words import StepWords
# lane w1426: the worker members of a kind fitted by one operation (`_member_set_together`)
from core.abi.abi_members import MEMBERS_ALONE, MEMBERS_FAILED, MEMBERS_FITTED, MemberFitMembers, member_fit_members
from core.abi.abi_reads import MEMBER_READS_MEMBERS

#: Words below which a gather is not split (a task costs more than the
#: copy); a cost rule over any shape.
comptime _SET_SPLIT_WORDS = 1048576

#: `MemberSetRun.gil_free` words (THE GIL RULE): a worker member, a member
#: fitted on the calling thread with the GIL released around its turn
#: (`MEMBER_GIL_DOOR`), a member fitted on the calling thread with the GIL
#: held.
comptime MEMBER_SET_WORKER = UInt8(1)
comptime MEMBER_SET_TURN_RELEASED = UInt8(2)
comptime MEMBER_SET_TURN_HELD = UInt8(0)


struct MemberTargetRule(Copyable, Movable):
    """HOW ONE MEMBER'S TARGETS ARE MADE OF A y IN A HAND-OFF SLOT (lane w1143): what an ensemble of independent units (a
    class against the others, a pair of classes, an output, a bag's draw) hands its set in the place of a target column a
    unit. The set makes them on the device in the member's own turn, on whatever worker fits it, and frees them when its fit
    has returned: a set of any number of units holds the targets of the units that are being fitted, and of no other."""
    # The caller's y, a hand-off view of X's rows, one column or several outputs.
    var y: MemberMatrix
    # The output the member is fitted on (-1: y is one column).
    var column: Int
    # What each class code becomes, by a table: the first word the code -1's, then one a class (empty: the codes as they are).
    var codes: List[Int32]
    # The classes whose rows the member is fitted on, 1 in a table as `codes`; it reads those rows of X, ascending, and no
    # others (empty: every row, or the rows of the member's own draw).
    var kept: List[Int32]
    # The targets are the codes as float32 numbers (a regressor fitted on classes).
    var numbers: Bool
    # A class weight's float32 word a class of y (empty: none): the member's weights are then each row's class word times its
    # weight at the set's host address (0: 1), made on the device for that member's fit. A member that draws no rows.
    var weighs: List[Float32]

    def __init__(out self, y: MemberMatrix, column: Int = -1, numbers: Bool = False):
        self.weighs = List[Float32]()
        self.y = y
        self.column = column
        self.codes = List[Int32]()
        self.kept = List[Int32]()
        self.numbers = numbers


struct MemberSetRun(Movable):
    """Everything typed the member fits read. Built by UNPACK; workers read
    it through one address and write only their own member's slots."""
    var plans: List[MemberPlan]
    # X: host float32, row-major, `rows` x `cols`.
    var x: Int
    var rows: Int
    var cols: Int
    # THE SEQUENCES (lane w3f5-c; core/member_abi.mojo `MemberMatrix.steps`):
    # 0, a plain matrix; T >= 1, each row of X is T steps of `cols / T`
    # features, handed on as `call.x.steps` to every whole-width view (a
    # column draw is a plain matrix). Set only for kinds with
    # MEMBER_CAN_STEPS (the search RUN's caller checks the mask).
    var steps: Int
    # AN X THAT IS NO DENSE BLOCK (lane w1095, audit w1095a): its form (core/member_csr_x.mojo FORM_*, 0: dense rows), `x`
    # the address of its block, and every member reads one (the caller checks). A member that draws rows is handed the block
    # of them its caller gathered (`drawn_block`), so the members of one fold share one; such a set draws no columns.
    var form: Int
    # What a call that is no fit of a member of this set is told of X (core/member_abi.mojo `member_x_told`; 0: nothing). Read
    # by the search that scores a set (model_selection/msel_search_run.mojo); no fit reads it.
    var x_told: Int
    # Per member: the address of that block (0: none; the caller keeps it to the end of the fits).
    var drawn_x: List[Int]
    # Per member: the address of its target column (`rows` values of
    # `y_dtype`: MEMBER_F32, or MEMBER_I32 class codes) and of its float32
    # sample weights (0: none).
    # A TARGET IN A HAND-OFF SLOT (lane w1090e; core/member_abi.mojo MEMBER_DEVICE_Y_FIT): a word below 0 is THE FOLD X
    # WORD of a slot that holds the targets of THE MEMBER'S OWN ROWS already, in their order (the rows of its draw, or
    # every row without one): its caller gathered them on the device, once for every member that reads those rows (a
    # search: once a fold, whatever the candidates), and keeps the slot until the set is released. Such a member reads a
    # hand-off X too (`x` or its own block below 0) and its kind reads y in a slot; the set gathers nothing of it and
    # hands its fit the slot's view. The weights the same way. A set of class codes in slots is given `skip_lacking`:
    # its caller counted the classes each slot holds where it lies (the cover pass reads host words).
    var targets: List[Int]
    var weights: List[Int]
    # THE TARGETS MADE IN A MEMBER'S TURN (lane w1143): one rule a member, or none at all. Such a set's targets are y's own
    # word (below 0) and it is given `skip_lacking`.
    var rules: List[MemberTargetRule]
    var y_dtype: Int
    # THE 2-D y (core/member_abi.mojo layout 4): the targets' columns, one per
    # output (1: every single-output caller). Each member's target address is
    # then `rows` x `y_cols` row-major words; its plan carries the per-output
    # class counts (`MemberPlan.class_counts`).
    var y_cols: Int
    # Per member, four words: row draw address and count (count 0: every
    # row), column draw address and count (count 0: every column). The
    # draws are `index_dtype` numbers (MEMBER_I32 or MEMBER_I64), in the
    # order the member sees them, repeats allowed.
    var picks: List[Int]
    var index_dtype: Int
    # Per member: the address and row count of an X block of its own (a cv
    # fold's rows the caller already gathered, shared by that fold's
    # members), 0: the set's X. A member with its own block has no draws.
    var own_x: List[Int]
    var own_rows: List[Int]
    # The caller's worker bound (an estimator's `n_jobs`), 0: none.
    var cap: Int
    var workers: Int
    var states: List[Int]
    var failed: List[UInt8]
    var errors: List[String]
    # The class-cover pass (bindings/member_set_door.mojo module note): the
    # units whose codes are read (one per distinct target and draw) and, per
    # member, 1 when its codes lack a class or hold a code out of range.
    var cover_units: List[Int]
    var uncovered: List[UInt8]
    # Per member: 1 when its KIND has `MEMBER_CAN_TEST_ROWS` (its entry
    # refuses non-finite X, y and weights itself: the caller scans nothing
    # for it). Read once per member class at admission.
    var tests: List[UInt8]
    # THE RESIDENT SCOPE: the caller's scope handle word (MEMBER_SCOPE_NONE:
    # none) and, per member, the pin token its fit offers (0: none; the
    # worker writes 0 when the member's cache took it).
    var scope: Int
    var pin_tokens: List[Int]
    # THE PER-INPUT PINS (lane vdf-scope-pins; core/member_abi.mojo
    # `MemberCall.y_pin`): per member, the token of its target's and its
    # weights' own objects (0: none), offered where its fit reads that whole
    # column by view or by index; the worker writes the token 0 and the
    # `*_taken` byte 1 when the member's cache took it.
    var y_pin_tokens: List[Int]
    var weights_pin_tokens: List[Int]
    var y_taken: List[UInt8]
    var weights_taken: List[UInt8]
    # THE LIFETIME RULE (MEMBER-ABI-V2.md item 34): every buffer handed to a
    # member's FIT stays valid until its state is freed or has been exported.
    # Every state of a set waits for PACK, so the drawn block a worker gathers
    # for a member whose KIND borrows its fit buffers (`borrows[u]`,
    # MEMBER_BORROWS_FIT) is the RUN's: `part_x[u]`, `part_y[u]`, `part_w[u]`,
    # emptied once that state is freed or owns its rows. A kind that owns its
    # state gathers into the worker's own buffers, freed when its fit
    # returns.
    var borrows: List[UInt8]
    # THE GIL RULE: per member one of the MEMBER_SET_* words; `parallel`:
    # the worker members' numbers, the units of the workers' lanes.
    var gil_free: List[UInt8]
    var parallel: List[Int]
    var part_x: List[List[Float32]]
    var part_y: List[List[Int32]]
    var part_w: List[List[Float32]]
    # Per member, its fit notices when the set is refused (`member_set_refused_notices`; empty: none).
    var notices: List[List[Float64]]
    # THE PER-UNIT COVER RULE (lane mf-cal, 2026-11-23; mf-cal2: the caller
    # reads the classes; default False): a caller whose units are
    # independent cv folds (CalibratedClassifierCV) has read every unit's
    # classes itself (xtrees/trees_calibrated_fit_run.mojo
    # `cal_fold_classes_run`: a fold that lacks a class, one class included,
    # is re-coded onto the classes it holds); the set then makes NO
    # class-cover pass and fits every unit (lane mf-cal3: no unit is left to
    # a door, so nothing is marked `uncovered` and the workers and turns no
    # longer skip one). False: the set's own cover pass, and one lacking unit
    # fails the whole set before any fit (every other caller).
    var skip_lacking: Bool
    # Per member, its fit's wall-clock seconds (lane mf-msel5: the cv tools'
    # `fit_time`, scikit-learn's `_fit_and_score` clock around one fit), 0.0
    # until fitted. One clock read before and one after each fit.
    var seconds: List[Float64]
    # THE GIVEN y (lane mf-tail5; core/member_abi.mojo `MemberCall.y_given`):
    # per member, the address of its targets as the caller was GIVEN them
    # (`given_dtype[u]`: MEMBER_F64, MEMBER_I64 or MEMBER_I32 words, rows x
    # `y_cols`, addressed exactly as `targets[u]`), 0: none. Set by
    # `given_target` only for a member whose kind has MEMBER_READS_Y_GIVEN;
    # a drawn member's are gathered with its rows (as float64 words) into
    # the worker's own buffer, which dies when the fit returns (the given y
    # is read during FIT only).
    var given: List[Int]
    var given_dtype: List[Int]
    # Per member, its targets' element type: `y_dtype`, or MEMBER_F32 for a regressor in a set of class codes
    # (`number_target`). Both are four bytes a target, so a gather moves either.
    var target_dtype: List[Int]
    # Per member, the address of the `FoldHanded` (core/member_fit_handed.mojo) its fit is handed beside its rows and y,
    # which the caller keeps to the end of the fits; 0: none (audit w1069a: a search given keywords for its candidates' fits)
    var handed: List[Int]
    # SEVERAL MEMBERS BY ONE OPERATION (lane w1426; `_member_set_together`), of the set's last fit: how many worker members
    # their families fitted together, the device waits those requests took in all, and the most members in one queue.
    # 0 of a set on the host, of one member, and of kinds that answer no such request. Read by the checks; no fit reads them
    var together: Int
    var together_waits: Int
    var together_queued: Int
    # Per member, its own new state that such a request made and left unfitted, which its lone fit takes (`_unit_begun`; 0:
    # none). Empty until a request is asked
    var fresh: List[Int]
    # (A member's fit option words are its plan's `fit_options`, read in `_member_set_unit`; the per-member
    # `options` list and its `set_options` had no caller and went, 2026-12-16: a fit's seed words travel in its plan
    # copy's words.)

    def __init__(out self, x: Int, rows: Int, cols: Int, y_dtype: Int, index_dtype: Int):
        self.plans = List[MemberPlan]()
        self.x = x
        self.rows = rows
        self.cols = cols
        self.steps = 0
        self.form = 0
        self.x_told = 0
        self.drawn_x = List[Int]()
        self.targets = List[Int]()
        self.weights = List[Int]()
        self.rules = List[MemberTargetRule]()
        self.y_dtype = y_dtype
        self.y_cols = 1
        self.picks = List[Int]()
        self.index_dtype = index_dtype
        self.own_x = List[Int]()
        self.own_rows = List[Int]()
        self.cap = 0
        self.workers = 1
        self.states = List[Int]()
        self.failed = List[UInt8]()
        self.errors = List[String]()
        self.cover_units = List[Int]()
        self.uncovered = List[UInt8]()
        self.tests = List[UInt8]()
        self.scope = MEMBER_SCOPE_NONE
        self.pin_tokens = List[Int]()
        self.y_pin_tokens = List[Int]()
        self.weights_pin_tokens = List[Int]()
        self.y_taken = List[UInt8]()
        self.weights_taken = List[UInt8]()
        self.notices = List[List[Float64]]()
        self.borrows = List[UInt8]()
        self.gil_free = List[UInt8]()
        self.parallel = List[Int]()
        self.part_x = List[List[Float32]]()
        self.part_y = List[List[Int32]]()
        self.part_w = List[List[Float32]]()
        self.skip_lacking = False
        self.seconds = List[Float64]()
        self.given = List[Int]()
        self.given_dtype = List[Int]()
        self.target_dtype = List[Int]()
        self.handed = List[Int]()
        self.together = 0
        self.together_waits = 0
        self.together_queued = 0
        self.fresh = List[Int]()

    def count(self) -> Int:
        return len(self.plans)

    def add(mut self, var plan: MemberPlan, target: Int, weights: Int, row_draw: Int, row_count: Int,
            column_draw: Int, column_count: Int, tests: UInt8, borrows: UInt8, gil_free: UInt8):
        """One member of the set: its plan, its target and weights
        addresses, its draws (counts 0: every row / column) and its kind's
        three answers. The member reads the set's X; `own_block` gives it
        one of its own."""
        self.tests.append(tests)
        self.plans.append(plan^)
        self.targets.append(target)
        self.target_dtype.append(self.y_dtype)
        self.weights.append(weights)
        self.picks.append(row_draw)
        self.picks.append(row_count)
        self.picks.append(column_draw)
        self.picks.append(column_count)
        self.own_x.append(0)
        self.own_rows.append(0)
        self.states.append(0)
        self.failed.append(UInt8(0))
        self.errors.append(String(""))
        self.uncovered.append(UInt8(0))
        self.pin_tokens.append(0)
        self.y_pin_tokens.append(0)
        self.weights_pin_tokens.append(0)
        self.y_taken.append(UInt8(0))
        self.weights_taken.append(UInt8(0))
        self.notices.append(List[Float64]())
        self.borrows.append(borrows)
        self.gil_free.append(gil_free)
        self.part_x.append(List[Float32]())
        self.part_y.append(List[Int32]())
        self.part_w.append(List[Float32]())
        self.seconds.append(0.0)
        self.given.append(0)
        self.given_dtype.append(MEMBER_F64)
        self.handed.append(0)
        self.drawn_x.append(0)

    def drawn_block(mut self, address: Int):
        """The rows the member added last draws, as a block of `form` at `address`."""
        self.drawn_x[len(self.drawn_x) - 1] = address

    def hand(mut self, address: Int):
        """The fit of the member added last is handed the `FoldHanded` at `address` (`handed`)."""
        self.handed[len(self.handed) - 1] = address

    def number_target(mut self):
        """The member added last reads its targets as float32 numbers in a set of class codes (a regressor stacked by a
        classifier); its plan names no classes."""
        self.target_dtype[len(self.target_dtype) - 1] = MEMBER_F32

    def given_target(mut self, address: Int, dtype: Int):
        """THE GIVEN y of the member added last (its targets' words as the
        caller was given them, addressed as its target is). The caller sets
        it only for a kind with MEMBER_READS_Y_GIVEN."""
        var last = len(self.given) - 1
        if last < 0:
            return
        self.given[last] = address
        self.given_dtype[last] = dtype

    def own_block(mut self, x: Int, rows: Int):
        """The member added last reads its own float32 C-order X block
        (`rows` x the set's columns at `x`) and not the set's X. THE
        LIFETIME RULE: the caller keeps it alive until every state of the
        set is packed or released."""
        var last = len(self.own_x) - 1
        if last < 0:
            return
        self.own_x[last] = x
        self.own_rows[last] = rows

    def part_free(mut self, u: Int):
        """Member `u`'s held gathered block is no longer read (its state was
        freed, or owns its rows)."""
        if len(self.part_x[u]) > 0 or len(self.part_y[u]) > 0:
            self.part_x[u] = List[Float32]()
            self.part_y[u] = List[Int32]()
            self.part_w[u] = List[Float32]()


def member_set_run_tests(run: MemberSetRun, u: Int) -> Bool:
    """Member `u`'s kind refuses non-finite X, y and weights itself."""
    return u >= 0 and u < len(run.tests) and run.tests[u] != UInt8(0)


def member_set_run_host(run: MemberSetRun) -> Bool:
    """Every member added so far runs on the CPU route."""
    for u in range(len(run.plans)):  # driver-loop: over the members (their resolved routes)
        if run.plans[u].route.device != DEVICE_CPU:
            return False
    return True


def member_set_run_cores(run: MemberSetRun) -> Int:
    """The host cores, bounded by the caller's worker bound when it gave one."""
    var cores = native_unit_cores()
    if run.cap > 0:
        cores = min(cores, run.cap)
    return max(cores, 1)


def member_set_run_workers(run: MemberSetRun) -> Int:
    """The host cores (bounded by `cap`) bounded by the count of worker
    members when every member's route is the CPU; one when any member runs
    on a GPU (the members share one device and its memory) or no member's
    kind runs on a worker.

    WHAT IS SIDE BY SIDE ON A GPU, exactly (lane w1424; lane w1426). Inside one member's fit everything: its rows,
    columns, trees or iterations are the device's threads. BETWEEN members: the worker members of a kind that answers the
    operation of several members (core/abi/abi_members.mojo; `_member_set_together`) are fitted by ONE request, their
    launches in one queue and what one fold's members share made once: Ridge by its centered-Gram route
    (glm/linear_member.mojo). Every other member is fitted when the one before has returned, each fit ending in waits of
    its own, for a fit answers host facts (the iterations made, the classes found, a refusal) before it returns.
    The other way, not taken: the arm below hands the members to host workers. They would share the process' contexts
    (core/neural_context.mojo `process_ctx`); a Metal build crashed so (`_metal_units_serial`), and since the device's
    work lock (core/device_work_lock.mojo) a member call holds its device for its whole operation, so workers would wait
    for one another there. A fold's statistics are never made from the whole set's less the fold's: another summation
    order, other bits than the member fitted alone."""
    if _metal_units_serial() or (_gpu_units_serial(run) and not member_set_run_host(run)):
        return 1
    var free = 0
    for u in range(len(run.gil_free)):  # driver-loop: over the members (one flag each)
        if run.gil_free[u] == MEMBER_SET_WORKER:
            free += 1
    return max(min(member_set_run_cores(run), free), 1)


def member_set_run_width(run: MemberSetRun) -> Int:
    """How many members a caller that fits in waves puts in one set: the
    host cores when every member added so far runs on the CPU, else one."""
    if _metal_units_serial() or (_gpu_units_serial(run) and not member_set_run_host(run)):
        return 1
    return member_set_run_cores(run)


#: THE A/B ARM `-D MOJOLEARN_MSEL_UNITS_GPU_PARALLEL` (default off; RUN OWED:
#: tools/ops/ab_msel_units.py, docs/apple-fast/EXPERIMENTS.md's row):
#: units whose members run on a GPU are fitted on the host workers like CPU
#: units instead of one at a time. Lane member-fits-8 round 9 moved the arm
#: here from the deleted Python cv units (bindings/msel_cv_door.mojo
#: `msel_cv_units`): every search, cv tool and meta unit set now runs this
#: RUN, so the arm switches all of them. The default (off) keeps one unit at
#: a time on a GPU: the members share one device and its memory.
comptime _UNITS_GPU_PARALLEL = is_defined["MOJOLEARN_MSEL_UNITS_GPU_PARALLEL"]()


@always_inline
def _gpu_units_serial(run: MemberSetRun) -> Bool:
    """True unless the GPU-parallel arm is compiled in (then a GPU member set
    is spread over the workers as a CPU one)."""
    comptime if _UNITS_GPU_PARALLEL:
        return False
    return True


@always_inline
def _metal_units_serial() -> Bool:
    """True in a Metal (Apple GPU) build: every member set runs one unit at a
    time, whatever the members' resolved routes. 0.9.0 Apple record,
    2026-11-27: cross_val_predict and permutation_test_score (Ridge /
    LogisticRegression members, n_jobs None) crashed in Metal (EXC_BAD_ACCESS
    in AGX useResource from a worker thread of _mojolearn_native_m1.so; also
    "Attempt to free non-Metal memory" at glm/impl/center_device.mojo:225)
    because a member set whose routes all read DEVICE_CPU still reached the
    process Metal context from several host workers; with one worker
    (n_jobs=1 or MOJOLEARN_CPU_THREADS=1) 40 of 40 runs were clean. The host
    column's extensions build with no accelerator target and keep the
    parallel units; NVIDIA and AMD are unchanged. Units are independent, so
    the bits do not depend on the worker count."""
    comptime if _UNITS_GPU_PARALLEL:
        return False
    comptime if TARGET_HAS_APPLE_GPU:
        return True
    return False


@always_inline
def _set_pick(address: Int, i: Int, wide: Bool) -> Int:
    if wide:
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
    return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])


@always_inline
def _slot_view(word: Int, rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    """The hand-off view of the slot that THE FOLD X WORD `word` (below 0) names, rows x cols words of `dtype` (a member's
    targets or weights in a slot, `MemberSetRun.targets`)."""
    var view = member_word_view(word, rows, cols)
    view.dtype = dtype
    return view


def member_slot_drawn(route: DeviceRoute, word: Int, rows: Int, cols: Int, row_draw: Int, row_count: Int,
                      column_draw: Int, column_count: Int, wide: Bool) raises -> MemberHandoff:
    """The drawn block of an X in a hand-off slot (`word`, THE FOLD X WORD: below 0), gathered on the device into a slot
    that the caller frees (`member_handoff_free`): the rows of the draw, then its columns (a count of 0: every one; both 0
    is the caller's own X, which it hands on). Only the draw's numbers go up. Two store calls at most, once per block.
    THE ONE ROW GATHER OF A SLOT, FOR EVERY WORD TYPE (lane w1090h, by reading): a search's y and sample weights in a slot
    are drawn by this too, and a classifier's int32 codes among them. Both launches move UInt32 words (core/
    device_store.mojo `_store_take_kernel`, `_store_cols_kernel` without a scale: `src.unsafe_load` / `dst.unsafe_store`
    through UInt32 pointers), so a code whose bits are a NaN's or a denormal's keeps them on every column; the host's own
    gathers of targets read Int32 words (`_set_gather_span`, model_selection/msel_search_run.mojo `_gather_words`,
    xtrees/glue_calls.mojo `xt_gather_i32`). No float32 load or store lies on the path of a code."""
    var held = MemberHandoff()
    var source = member_word_view(word, rows, cols)
    if row_count > 0:
        var numbers = List[Int64](length=row_count, fill=Int64(0))
        var into = StepWords[DType.int64](numbers.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(row_count, row_count), 1)
        var chunk = host_predict_chunk(row_count, tasks)

        def _widen(t: Int) {imm into, imm row_draw, imm row_count, imm wide, imm chunk}:
            for i in range(t * chunk, min((t + 1) * chunk, row_count)):  # native input marshaling: this task's row numbers
                into.store(i, Int64(_set_pick(row_draw, i, wide)))

        host_parallelize(_widen, tasks)
        held = member_handoff_rows(member_handoff_adopt(route, source), numbers)
        source = held.view()
    if column_count > 0:
        var picked = List[Int32](capacity=column_count)
        for j in range(column_count):  # small-loop(the drawn columns' numbers)
            picked.append(Int32(_set_pick(column_draw, j, wide)))
        var narrow = MemberHandoff()
        try:
            narrow = member_handoff_new(route, source.rows, column_count)
            member_handoff_columns(route, source, picked, narrow.view(), 0, 1.0)
        except error:
            member_handoff_free(narrow)
            member_handoff_free(held)
            raise error^
        swap(held, narrow)
        member_handoff_free(narrow)  # the drawn rows of every column (none: one compare)
    return held^


def member_marked_rows(route: DeviceRoute, x: MemberMatrix, y: MemberMatrix, marks: List[Int32], codes: List[Int32],
                       numbers: Bool, mut block: MemberLeft, mut target: MemberLeft) raises -> Bool:
    """The rows, ascending, of the classes that `marks` marks (`MemberTargetRule.kept`) of an X and int32 class codes in
    hand-off slots, taken on the device: X's into the slot `block` holds, and what the table `codes` makes of their classes
    into the one `target` holds, as float32 `numbers` when asked. No row comes home; a count of the rows does. False: no row
    is of those classes. Four launches, and one more for the numbers."""
    var marked = MemberLeft(member_handoff_mapped(route, y, marks))
    var made = MemberLeft(member_handoff_mapped(route, y, codes))
    if not marked.slot.given() or not made.slot.given():
        raise Error("ValueError: y codes outside [0, n_classes)")
    var rows = MemberLeft(member_handoff_class_rows(member_handoff_adopt(route, x), marked.slot, 1))
    if not rows.slot.given():
        return False
    swap(block.slot, rows.slot)
    var own = MemberLeft(member_handoff_class_rows(made.slot, marked.slot, 1))
    swap(target.slot, own.slot)
    if numbers:
        _slot_as_numbers(route, target)
    return True


def _slot_as_numbers(route: DeviceRoute, mut target: MemberLeft) raises:
    """The int32 codes of the slot `target` holds as float32 numbers, in a slot in its place. One launch."""
    var words = target.slot.view()
    words.dtype = MEMBER_I32
    var floats = MemberLeft(member_y_floats(route, words))
    swap(target.slot, floats.slot)  # (the codes go with `floats`)


def _targets_made(run: MutPointer[MemberSetRun, MutUntrackedOrigin], u: Int, mut call: MemberCall,
                  mut made: List[MemberLeft]) raises:
    """Member `u`'s targets by its rule (`MemberTargetRule`) and, of a rule that keeps some classes' rows, its rows of X, in
    slots that `made` holds: `call.y` and `call.x` are their views. Of a rule that says nothing but the draw or the column,
    one launch each; none at all for a y that is read as it is."""
    ref rule = run[].rules[u]
    ref route = run[].plans[u].route
    var dtype = MEMBER_F32 if rule.numbers else run[].target_dtype[u]
    var y = rule.y
    var target = MemberLeft(MemberHandoff())
    if len(rule.kept) > 0:
        var block = MemberLeft(MemberHandoff())
        if not member_marked_rows(route, call.x, y, rule.kept, rule.codes, rule.numbers, block, target):
            raise Error("mojolearn: internal error (please report it): a member's classes have no row")
        call.x = block.slot.view()
        call.y = target.slot.view()
        call.y.dtype = dtype
        made.append(block^)
        made.append(target^)
        return
    if rule.column >= 0 and y.cols > 1:
        var which: List[Int32] = [Int32(rule.column)]
        target.slot = member_handoff_new(route, y.rows, 1)
        member_handoff_columns(route, y, which, target.slot.view(), 0, 1.0)
        y = target.slot.view()
    if run[].picks[4 * u + 1] > 0:  # (the rows of the member's draw, as its rows of X are)
        var drawn = MemberLeft(member_slot_drawn(route, member_x_word(y), y.rows, 1, run[].picks[4 * u],
                                                 run[].picks[4 * u + 1], 0, 0, run[].index_dtype == MEMBER_I64))
        swap(target.slot, drawn.slot)  # (a column goes with `drawn`)
        y = target.slot.view()
    if len(rule.codes) > 0:
        y.dtype = MEMBER_I32
        var mapped = MemberLeft(member_handoff_mapped(route, y, rule.codes))
        if not mapped.slot.given():
            raise Error("ValueError: y codes outside [0, n_classes)")
        swap(target.slot, mapped.slot)
        y = target.slot.view()
    if rule.numbers:
        if target.slot.given():
            _slot_as_numbers(route, target)
        else:
            y.dtype = MEMBER_I32
            target.slot = member_y_floats(route, y)
        y = target.slot.view()
    call.y = y
    call.y.dtype = dtype
    made.append(target^)
    if len(rule.weighs) > 0:
        var own = MemberLeft(MemberHandoff())
        if run[].weights[u] > 0:
            own.slot = member_handoff_input(route, run[].weights[u], rule.y.rows, 1)
        var weights = MemberLeft(member_handoff_class_weight_rows(route, rule.y, rule.weighs, own.slot.slot))
        call.weights = weights.slot.view()
        made.append(own^)
        made.append(weights^)


def _set_gather_span[with_x: Bool = True](run: MutPointer[MemberSetRun, MutUntrackedOrigin], u: Int, first: Int, count: Int,
    dst_x: Int, dst_y: Int, dst_w: Int):
    """Drawn rows `first .. first + count` of member `u`: its X block (drawn
    columns), its targets and its weights into the worker's buffers. Rows
    are independent: a caller may split the range. Not `with_x`: the
    targets and the weights alone (X is in a slot, `member_slot_drawn`)."""
    var wide = run[].index_dtype == MEMBER_I64
    var row_draw = run[].picks[4 * u]
    var row_count = run[].picks[4 * u + 1]
    var column_draw = run[].picks[4 * u + 2]
    var column_count = run[].picks[4 * u + 3]
    var cols = run[].cols
    var width = column_count if column_count > 0 else cols
    var source = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=run[].x)
    var target = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_x)
    # (lane w1090e: a word below 0 is a slot of the member's own rows, `MemberSetRun.targets`: nothing of it is gathered here)
    var y_host = run[].targets[u] > 0
    var y_source = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=run[].targets[u] if y_host else 0)
    var y_target = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst_y)
    var has_w = run[].weights[u] > 0 and dst_w != 0
    var yc = run[].y_cols
    for i in range(first, first + count):
        var r = _set_pick(row_draw, i, wide) if row_count > 0 else i
        comptime if with_x:
            if column_count > 0:
                for j in range(width):
                    target[unsafe_offset=i * width + j] = source[unsafe_offset=r * cols + _set_pick(column_draw, j, wide)]
            else:
                unsafe_memcpy(dest=target.unsafe_offset(i * width), src=source.unsafe_offset(r * cols), count=cols)
        # Targets are 4-byte words of either element type: copied as bits
        # (THE 2-D y: one word per output). A member fitted without a
        # target (address 0, lane mf-msel5b: an unsupervised base) has none.
        if y_host:
            for c in range(yc):
                y_target[unsafe_offset=i * yc + c] = y_source[unsafe_offset=r * yc + c]
        if has_w:
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_w)[unsafe_offset=i] = MutPointer[
                Float32, MutUntrackedOrigin](unsafe_from_address=run[].weights[u])[unsafe_offset=r]


def _set_gather_given_span(address: Int, u: Int, first: Int, count: Int, dst: Int):
    """Drawn rows `first .. first + count` of member `u`'s GIVEN y (lane
    mf-tail5) as float64 words at `dst` (exact for MEMBER_F64, MEMBER_I32
    and |MEMBER_I64| <= 2^53). Rows are independent: a caller may split the
    range."""
    var run = MutPointer[MemberSetRun, MutUntrackedOrigin](unsafe_from_address=address)
    var wide = run[].index_dtype == MEMBER_I64
    var row_draw = run[].picks[4 * u]
    var row_count = run[].picks[4 * u + 1]
    var yc = run[].y_cols
    var kind = run[].given_dtype[u]
    var src = run[].given[u]
    var target = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
    for i in range(first, first + count):  # native data loop (the drawn rows' given targets)
        var r = _set_pick(row_draw, i, wide) if row_count > 0 else i
        for c in range(yc):
            var at = r * yc + c
            if kind == MEMBER_I64:
                target[unsafe_offset=i * yc + c] = Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=at])
            elif kind == MEMBER_I32:
                target[unsafe_offset=i * yc + c] = Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=at])
            else:
                target[unsafe_offset=i * yc + c] = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=at]


def _set_gather_given(address: Int, u: Int, count: Int, dst: Int, split: Bool):
    """THE GIVEN y of drawn member `u` (`_set_gather_given_span`); `split`:
    this member is the only one running, so the copy is split across the
    host cores, as `_set_gather` splits the block."""
    var cores = native_unit_cores()
    if not split or cores <= 1 or count < _SET_SPLIT_WORDS:
        _set_gather_given_span(address, u, 0, count, dst)
        return
    var chunks = min(cores, count)
    var per = (count + chunks - 1) // chunks

    def _chunk(part: Int) {imm address, imm u, imm count, imm dst, imm per}:
        var first = part * per
        if first >= count:
            return
        _set_gather_given_span(address, u, first, min(per, count - first), dst)

    host_parallelize(_chunk, chunks, 4 * count)  # a row: its pick and a converted word an output (one at least)


def _set_gather[with_x: Bool = True](address: Int, u: Int, count: Int, width: Int, dst_x: Int, dst_y: Int, dst_w: Int, split: Bool):
    """One member's gathered block. `split`: this member is the only one
    running, so the copy itself is split across the host cores. Not
    `with_x`: as `_set_gather_span`'s, `width` the targets' columns."""
    var run = MutPointer[MemberSetRun, MutUntrackedOrigin](unsafe_from_address=address)
    var cores = native_unit_cores()
    if not split or cores <= 1 or count * width < _SET_SPLIT_WORDS:
        _set_gather_span[with_x](run, u, 0, count, dst_x, dst_y, dst_w)
        return
    var chunks = min(cores, count)
    var per = (count + chunks - 1) // chunks

    def _chunk(part: Int) {imm address, imm u, imm count, imm dst_x, imm dst_y, imm dst_w, imm per}:
        var first = part * per
        if first >= count:
            return
        _set_gather_span[with_x](MutPointer[MemberSetRun, MutUntrackedOrigin](unsafe_from_address=address), u, first,
            min(per, count - first), dst_x, dst_y, dst_w)

    host_parallelize(_chunk, chunks, 2 * count * (width + 2))  # a row: its pick, width words moved, a target, a weight


def _set_cover_span(targets: Int, draw: Int, wide: Bool, first: Int, count: Int, classes: Int, seen: Int) -> Bool:
    """Mark in the `classes` bytes at `seen` every code of the int32 codes at
    `targets` over rows `first .. first + count` (the rows the draw at `draw`
    names, or the rows themselves when `draw` is 0). False when a code is
    outside 0 .. classes-1. Rows are independent: a caller may split the
    range, one `seen` block per part."""
    var y = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=targets)
    var marks = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=seen)
    var inside = True
    for i in range(first, first + count):
        var r = _set_pick(draw, i, wide) if draw != 0 else i
        var code = Int(y[unsafe_offset=r])
        if code < 0 or code >= classes:
            inside = False
        else:
            marks[unsafe_offset=code] = UInt8(1)
    return inside


def _set_cover_unit(address: Int, u: Int, split: Bool) -> Bool:
    """True when classifier member `u`'s own rows hold every code
    0 .. classes-1 and no other. `split`: this is the only unit being read,
    so its rows are split across the host cores."""
    var run = MutPointer[MemberSetRun, MutUntrackedOrigin](unsafe_from_address=address)
    var classes = run[].plans[u].classes
    if classes <= 0 or run[].y_dtype != MEMBER_I32:
        return True
    var own = run[].own_x[u] != 0
    var row_count = run[].picks[4 * u + 1]
    var count = run[].own_rows[u] if own else (row_count if row_count > 0 else run[].rows)
    var draw = 0 if (own or row_count == 0) else run[].picks[4 * u]
    var wide = run[].index_dtype == MEMBER_I64
    var targets = run[].targets[u]
    var cores = native_unit_cores()
    var chunks = 1
    if split and cores > 1 and count >= _SET_SPLIT_WORDS:
        chunks = cores
    var seen = List[UInt8](length=chunks * classes, fill=UInt8(0))
    var outside = List[UInt8](length=chunks, fill=UInt8(0))
    var seen_address = Int(seen.unsafe_ptr())
    var outside_address = Int(outside.unsafe_ptr())
    var per = (count + chunks - 1) // chunks

    def _part(part: Int) {imm targets, imm draw, imm wide, imm count, imm classes, imm seen_address,
                          imm outside_address, imm per}:
        var first = part * per
        if first >= count:
            return
        if not _set_cover_span(targets, draw, wide, first, min(per, count - first), classes,
                               seen_address + part * classes):
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=outside_address)[unsafe_offset=part] = UInt8(1)

    if chunks == 1:
        _part(0)
    else:
        host_parallelize(_part, chunks, 4 * count)  # a row: its pick, its code tested and marked
    var covered = True
    for part in range(chunks):  # driver-loop: over the parts of this unit's rows
        if outside[part] != UInt8(0):
            covered = False
    if covered:
        for code in range(classes):  # driver-loop: over the classes (each part's mark)
            var marked = UInt8(0)
            for part in range(chunks):  # driver-loop: over the parts of this unit's rows
                marked = marked | seen[part * classes + code]
            if marked == UInt8(0):
                covered = False
                break
    # Integer addresses carry no lifetime: the mark blocks live to here.
    _ = len(seen)
    _ = len(outside)
    return covered


def _member_set_cover_lane(address: Int, lane: Int, lanes: Int):
    """One worker of the class-cover pass: units lane, lane + lanes, ... of
    `cover_units`; each writes only its own `uncovered` slot."""
    var run = MutPointer[MemberSetRun, MutUntrackedOrigin](unsafe_from_address=address)
    var total = len(run[].cover_units)
    var i = lane
    while i < total:  # driver-loop: over this worker's units
        var u = run[].cover_units[i]
        if not _set_cover_unit(address, u, lanes <= 1):
            run[].uncovered[u] = UInt8(1)
        i += lanes


def _set_same_codes(run: MemberSetRun, u: Int, v: Int) -> Bool:
    """Members `u` and `v` read the same codes over the same rows (one
    target shared by a set's members, no draw): one cover pass serves both."""
    return (run.targets[u] == run.targets[v] and run.own_rows[u] == run.own_rows[v]
        and (run.own_x[u] != 0) == (run.own_x[v] != 0) and run.plans[u].classes == run.plans[v].classes
        and run.picks[4 * u + 1] == 0 and run.picks[4 * v + 1] == 0)


@always_inline
def _unit_begun(run: MutPointer[MemberSetRun, MutUntrackedOrigin], u: Int) raises -> MemberCall:
    """A call over member `u`'s own new state: the one a request of several members made and left unfitted
    (`MemberSetRun.fresh`), else made now. One length test a fit."""
    if len(run[].fresh) > 0 and run[].fresh[u] != 0:
        var made = member_call_of(run[].plans[u], run[].fresh[u])
        run[].fresh[u] = 0
        return made^
    return member_new(run[].plans[u])


@always_inline
def _unit_views(run: MutPointer[MemberSetRun, MutUntrackedOrigin], u: Int, rows: Int, mut call: MemberCall):
    """Member `u`'s targets and weights as the set holds them, `rows` the rows of the X it reads: a whole host column, or
    the view of a slot that holds the member's own rows' (`MemberSetRun.targets`). A fit without a target (lane mf-msel5b)
    or without weights is handed none."""
    var row_count = run[].picks[4 * u + 1]
    var own_rows = row_count if row_count > 0 else rows  # (the rows a slot of this member's targets holds)
    if run[].targets[u] < 0:
        call.y = _slot_view(run[].targets[u], own_rows, run[].y_cols, run[].target_dtype[u])
    elif run[].targets[u] != 0:
        call.y = MemberMatrix(run[].targets[u], rows, run[].y_cols, run[].target_dtype[u])
    if run[].weights[u] < 0:
        call.weights = _slot_view(run[].weights[u], own_rows, 1, MEMBER_F32)
    elif run[].weights[u] != 0:
        call.weights = MemberMatrix(run[].weights[u], rows, 1)


@always_inline
def _unit_words(run: MutPointer[MemberSetRun, MutUntrackedOrigin], u: Int, mut call: MemberCall):
    """Member `u`'s fit option words and flags, from its plan. One length test for a plan without options."""
    if len(run[].plans[u].fit_options) > 0:
        # audit doors-meta G (P3 a): a NESTED estimator's own fit option words, carried by its plan from its
        # construction (ensemble/meta_admit.mojo `meta_nested_carry`), as its standalone fit hands them
        # (core/member_host_door.mojo `_fit_steps`)
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(run[].plans[u].fit_options.unsafe_ptr())
        call.param_count = len(run[].plans[u].fit_options)
    call.flags |= run[].plans[u].fit_flags  # its fit flags (C19), 0 for every plan without (one OR)
    member_csr_mark(call)  # (one bit test)


def _member_set_unit(address: Int, u: Int, alone: Bool) raises:
    """Fit member `u` in a new state of its own; the state stays in
    `states[u]` for PACK. A failure releases it. `alone`: no other member
    is being fitted (one worker, or a turn on the calling thread), so a
    gather is split across the host cores. Touches no CPython."""
    var run = MutPointer[MemberSetRun, MutUntrackedOrigin](unsafe_from_address=address)
    if run[].failed[u] != UInt8(0):
        # lane mf-rows8b: a unit its caller refused before the fit (its words
        # already in `errors[u]`, core/msel_search_run.mojo
        # SEARCH_REFUSED_SHIFT): nothing is fitted
        return
    var own = run[].own_x[u] != 0
    var x_address = run[].own_x[u] if own else run[].x
    var rows = run[].own_rows[u] if own else run[].rows
    var cols = run[].cols
    var row_draw = run[].picks[4 * u]
    var row_count = run[].picks[4 * u + 1]
    var column_draw = run[].picks[4 * u + 2]
    var column_count = run[].picks[4 * u + 3]
    var drawn = not own and (row_count > 0 or column_count > 0)
    var member = run[].plans[u].member
    # X IN A HAND-OFF SLOT (lane w1073; `run.x` or the member's own block THE FOLD X WORD, below 0): a kind reads a slot
    # whole, with no index, so a drawn block is gathered into a slot of its own, which goes when the fit returns (a kind
    # with MEMBER_DEVICE_X_FIT keeps nothing of the slot it was handed: core/member_device_io.mojo `member_device_x`)
    var there = x_address < 0
    var form = run[].form
    var by_index = (drawn and not there and form == 0 and (row_count == 0 or member.can(MEMBER_CAN_ROW_INDEX))
        and (column_count == 0 or member.can(MEMBER_CAN_COLUMN_INDEX)))
    var x_part = List[Float32]()
    var y_part = List[Int32]()
    var w_part = List[Float32]()
    var given_part = List[Float64]()  # THE GIVEN y's gathered rows (FIT only)
    # THE LIFETIME RULE: a borrowing kind's gathered block is the run's (its
    # state reads it again at PACK); this unit's own slots, no other worker's.
    var hold = run[].borrows[u] != UInt8(0)
    var started = perf_counter_ns()
    var call = _unit_begun(run, u)
    call.scope = run[].scope
    call.pin = 0
    if by_index:
        # THE KIND'S ANSWER (lane gs-fix-4, 2026-11-26). `member.capabilities` is the FAMILY'S UNION (the probe
        # with no state); an index is read by a KIND. On a GPU route the x_neighbors union carries
        # MEMBER_CAN_ROW_INDEX (core/xneighbors_member.mojo `_fold_bits`, NearestCentroid and the fitted-rows
        # kinds), so a search's fold fit handed PolynomialCountSketch, SkewedChi2Sampler and SVGP a row index
        # and they refused it ("reads whole host views", test_mf_nbr6_members on the L40S). The new state is asked
        # once (core/member_abi.mojo: with a live state the entry answers for that state's kind), only for a
        # unit the union would hand an index; a kind without the bit gets the gathered block below, as the ABI
        # says ("without it the caller hands over a gathered host view"). One native call per such unit, no data.
        var kind_bits = 0
        try:
            kind_bits = member_call(member, MEMBER_OP_CAPABILITIES, call)
        except:
            kind_bits = 0
        by_index = ((row_count == 0 or (kind_bits & MEMBER_CAN_ROW_INDEX) != 0)
            and (column_count == 0 or (kind_bits & MEMBER_CAN_COLUMN_INDEX) != 0))
    # THE PIN RULE: the member's X object is offered unless the worker
    # gathers the drawn block into its own buffer below.
    var offer = run[].pin_tokens[u]
    # THE PER-INPUT PINS: y's and the weights' tokens on the same rule (their
    # whole columns are read by view or by index, never a gathered block).
    var y_offer = run[].y_pin_tokens[u]
    var w_offer = run[].weights_pin_tokens[u]
    if drawn and not by_index:
        offer = 0
        y_offer = 0
        w_offer = 0
    if run[].targets[u] == 0:
        y_offer = 0
    if run[].weights[u] == 0:
        w_offer = 0
    var done = False
    var block = MemberHandoff()
    var made = List[MemberLeft]()  # (lane w1143: `_targets_made`)
    try:
        call.x = member_laid_view(form, x_address, rows, cols) if form != 0 else member_word_view(x_address, rows, cols)
        call.x.steps = run[].steps
        var y_free = run[].targets[u] == 0  # a fit without a target (lane mf-msel5b)
        # A TARGET IN A HAND-OFF SLOT (lane w1090e; `MemberSetRun.targets`): the slot holds this member's own rows'
        # targets (or weights), so its view is what the fit reads, drawn or not. Two compares for host words
        var y_slot = run[].targets[u] < 0
        var w_slot = run[].weights[u] < 0
        if (y_slot or w_slot) and not there:
            raise Error("mojolearn: internal error (please report it): a member's targets in a hand-off slot go with an X in one")
        _unit_views(run, u, rows, call)
        var given = run[].given[u] if not y_free else 0
        if given != 0:
            # THE GIVEN y (lane mf-tail5): a view addressed as y (a row index
            # selects both); a gathered member's is gathered below.
            call.y_given = MemberMatrix(given, rows, run[].y_cols, run[].given_dtype[u])
        if by_index:
            if row_count > 0:
                call.row_index = MemberMatrix(row_draw, row_count, 1, run[].index_dtype)
            if column_count > 0:
                call.column_index = MemberMatrix(column_draw, column_count, 1, run[].index_dtype)
        elif drawn:
            var n = row_count if row_count > 0 else rows
            var width = column_count if column_count > 0 else cols
            var x_at = 0
            var y_at = 0
            var w_address = 0
            var words = 0 if there or form != 0 else n * width  # (X's words on the host)
            var y_words = 0 if y_slot else n * run[].y_cols  # (the targets' words on the host: none of a slot's)
            if hold:
                run[].part_x[u] = List[Float32](length=words, fill=0.0)
                run[].part_y[u] = List[Int32](length=y_words, fill=Int32(0))
                x_at = Int(run[].part_x[u].unsafe_ptr())
                y_at = Int(run[].part_y[u].unsafe_ptr())
                if run[].weights[u] > 0:
                    run[].part_w[u] = List[Float32](length=n, fill=0.0)
                    w_address = Int(run[].part_w[u].unsafe_ptr())
            else:
                x_part = List[Float32](length=words, fill=0.0)
                y_part = List[Int32](length=y_words, fill=Int32(0))
                x_at = Int(x_part.unsafe_ptr())
                y_at = Int(y_part.unsafe_ptr())
                if run[].weights[u] > 0:
                    w_part = List[Float32](length=n, fill=0.0)
                    w_address = Int(w_part.unsafe_ptr())
            if there:
                block = member_slot_drawn(run[].plans[u].route, x_address, rows, cols, row_draw, row_count, column_draw,
                                          column_count, run[].index_dtype == MEMBER_I64)
                if not y_slot or w_address != 0:  # (targets and weights in slots: no host word to gather)
                    _set_gather[False](address, u, n, max(run[].y_cols, 1), y_at, y_at, w_address, alone)
                call.x = block.view()
            elif form != 0:
                if column_count > 0 or run[].drawn_x[u] == 0:
                    raise Error("mojolearn: internal error (please report it): a member of a set over a sparse X or documents draws rows with no block of them")
                _set_gather[False](address, u, n, max(run[].y_cols, 1), y_at, y_at, w_address, alone)
                call.x = member_laid_view(form, run[].drawn_x[u], n, width)
            else:
                _set_gather(address, u, n, width, x_at, y_at, w_address, alone)
                call.x = MemberMatrix(x_at, n, width)
            if column_count == 0:
                call.x.steps = run[].steps  # whole rows gathered: each still T steps
            if not y_free and not y_slot:
                call.y = MemberMatrix(y_at, n, run[].y_cols, run[].target_dtype[u])
            if given != 0:
                given_part = List[Float64](length=n * run[].y_cols, fill=0.0)
                _set_gather_given(address, u, n, Int(given_part.unsafe_ptr()), alone)
                call.y_given = MemberMatrix(Int(given_part.unsafe_ptr()), n, run[].y_cols, MEMBER_F64)
            if w_address != 0:
                call.weights = MemberMatrix(w_address, n, 1)
        if len(run[].rules) > 0:  # (lane w1143: its targets made now; one compare a fit)
            _targets_made(run, u, call, made)
        _unit_words(run, u, call)
        if run[].handed[u] != 0:  # (one compare a fit)
            MutPointer[FoldHanded, MutUntrackedOrigin](unsafe_from_address=run[].handed[u])[].lend(call, by_index)
        # lane nested-meta (P3 a3 / b): its lent array words and its class-weight table (views by address into the
        # META's plan store entry / the plan: no copy per unit or fold); two compares for every plan without
        member_fit_lent(run[].plans[u], call)
        call.pin = offer
        call.y_pin = y_offer
        call.weights_pin = w_offer
        if offer == 0 and y_offer == 0 and w_offer == 0:
            _ = member_call(member, MEMBER_OP_FIT, call)
        else:
            try:
                _ = member_call(member, MEMBER_OP_FIT, call)
            finally:
                if member_pin_settle(call) != 0:
                    run[].pin_tokens[u] = 0  # the scope's cache holds this reference now
                if y_offer != 0 and member_y_pin_settle(call) != 0:
                    run[].y_pin_tokens[u] = 0
                    run[].y_taken[u] = UInt8(1)
                if w_offer != 0 and member_weights_pin_settle(call) != 0:
                    run[].weights_pin_tokens[u] = 0
                    run[].weights_taken[u] = UInt8(1)
        run[].states[u] = call.state
        run[].seconds[u] = Float64(perf_counter_ns() - started) / 1e9
        done = True
    finally:
        if not done:
            run[].seconds[u] = Float64(perf_counter_ns() - started) / 1e9
            # the warnings the refused fit raised before its refusal (a meta-estimator's, whose own members warned), read
            # before its state goes (`member_set_refused_notices`)
            try:
                member_notices_take(run[].plans[u], call.state, run[].notices[u])
            except:
                pass  # (the fit's own refusal stands)
            member_free(run[].plans[u], call)
            run[].part_free(u)
        if block.given():
            try:
                member_handoff_free(block)
            except:
                pass  # (the fit's own answer or refusal stands; the store keeps the slot)
        # Integer addresses carry no lifetime: the gathered block lives to here.
        _ = len(x_part)
        _ = len(y_part)
        _ = len(w_part)
        _ = len(given_part)
        _ = len(made)  # (and the slots of its made targets, read by the fit)


def _member_set_lane(address: Int, lane: Int):
    """One worker (no GIL): entries lane, lane + workers, ... of `parallel`.
    A failing member records its words in its own slot; the others still
    run (each is independent)."""
    var run = MutPointer[MemberSetRun, MutUntrackedOrigin](unsafe_from_address=address)
    var count = len(run[].parallel)
    var i = lane
    while i < count:  # driver-loop: over this worker's members
        var u = run[].parallel[i]
        try:
            _member_set_unit(address, u, run[].workers <= 1)
        except error:
            run[].errors[u] = String(error)
            run[].failed[u] = UInt8(1)
        i += run[].workers


def _member_set_work(run: MemberSetRun) -> Int:
    """The worker members' fits together (core/member_fit_work.mojo), each with its plan's own settings on the rows and
    columns its own request names: its block's or its draw's, else the set's. A few words read a member, once per set."""
    var work = 0
    for i in range(len(run.parallel)):  # driver-loop: over the workers' members (their stated work)
        var u = run.parallel[i]
        var rows = run.own_rows[u] if run.own_x[u] != 0 else run.rows
        var cols = run.cols
        var steps = run.steps
        if run.own_x[u] == 0:
            if run.picks[4 * u + 1] > 0:
                rows = run.picks[4 * u + 1]
            if run.picks[4 * u + 3] > 0:
                cols = run.picks[4 * u + 3]
                steps = 0  # a column draw is a plain matrix
        var classes = run.plans[u].classes
        if run.y_cols > 1 and len(run.plans[u].class_counts) > 0:
            classes = run.plans[u].class_counts[0]  # (each output's own: the first stands for them)
        work += member_fit_work(run.plans[u].family, run.plans[u].params, rows, cols, steps, classes, run.y_cols)
    return work


# ---------------------------------------------------------------- several members by one operation (lane w1426)
comptime _RunAt = MutPointer[MemberSetRun, MutUntrackedOrigin]


def _together_may(run: _RunAt, u: Int) -> Bool:
    """Worker member `u` may be named in the operation of several members (core/abi/abi_members.mojo): it runs on a GPU,
    its caller refused nothing of it, and its call is built from the set's own words: X whole (the set's, or the member's
    own block), or the whole host X and a row index, or the rows it draws of an X in a slot, whose block the members of
    one draw share (`_together_fit`), with its targets and weights in slots too or (lane w1431) host words gathered once
    a draw beside the block; no column draw, nothing handed, no given y. A few compares a member, once a set."""
    if run[].failed[u] != UInt8(0) or run[].plans[u].route.device == DEVICE_CPU:
        return False
    if run[].handed[u] != 0 or run[].given[u] != 0 or run[].picks[4 * u + 3] > 0:
        return False
    var own = run[].own_x[u] != 0
    var there = (run[].own_x[u] if own else run[].x) < 0
    if not own and run[].picks[4 * u + 1] > 0 and there and (run[].targets[u] > 0 or run[].weights[u] > 0):
        # (lane w1431) host targets or weights beside a block in a slot: they are gathered once a draw, for every
        # member of it (`_together_fit`), as a lone fit gathers them a member. Lane w1426 left such a member to its
        # lone fit. A kind that borrows its fit buffers keeps a gathered block of its own to PACK: its lone fit's
        if run[].borrows[u] != UInt8(0):
            return False
    if (run[].targets[u] < 0 or run[].weights[u] < 0) and not there:
        return False
    return True


def _together_like(a: MemberPlan, b: MemberPlan) -> Bool:
    """Two plans are members of one kind on one route: one family entry answers for both."""
    return (a.family == b.family and a.kind == b.kind and a.route.device == b.route.device and a.route.mode == b.route.mode
        and a.route.vendor == b.route.vendor)


def _together_views(run: _RunAt, u: Int, mut call: MemberCall, by_index: Bool):
    """Member `u`'s FIT call as `_member_set_unit` builds it for a member `_together_may` admits: the same views, option
    words, flags, lent words and pin offers, by the same bodies. `by_index`: it draws rows, read through its index."""
    var own = run[].own_x[u] != 0
    var rows = run[].own_rows[u] if own else run[].rows
    call.scope = run[].scope
    call.x = member_word_view(run[].own_x[u] if own else run[].x, rows, run[].cols)
    call.x.steps = run[].steps
    _unit_views(run, u, rows, call)
    if by_index:
        call.row_index = MemberMatrix(run[].picks[4 * u], run[].picks[4 * u + 1], 1, run[].index_dtype)
    _unit_words(run, u, call)
    member_fit_lent(run[].plans[u], call)
    call.pin = run[].pin_tokens[u]
    call.y_pin = run[].y_pin_tokens[u] if run[].targets[u] != 0 else 0
    call.weights_pin = run[].weights_pin_tokens[u] if run[].weights[u] != 0 else 0


def _together_rooms(run: _RunAt, places: List[Int]) -> List[List[Int]]:
    """The members `places` in the requests they are asked in: one, or, where they draw rows of an X in a slot, whose block a draw
    `_together_fit` gathers on the device and keeps to the end of its request, runs of as many draws as the device's free memory
    holds the blocks of (core/session_room.mojo). A draw's members stay in one run. Members are independent, so no answer depends on
    the cut. A few compares a member, and for members that draw one look at the room a set. Never raises."""
    var draws = List[Int]()  # the draws in the order they appear: address, count
    var of = List[Int](length=len(places), fill=-1)
    var words = 0
    for k in range(len(places)):  # driver-loop: over the members (which draw each has)
        var u = run[].parallel[places[k]]
        if run[].own_x[u] != 0 or run[].picks[4 * u + 1] <= 0 or run[].x >= 0:
            continue
        for b in range(len(draws) // 2):  # driver-loop: over the draws so far (a set's folds)
            if draws[2 * b] == run[].picks[4 * u] and draws[2 * b + 1] == run[].picks[4 * u + 1]:
                of[k] = b
                break
        if of[k] < 0:
            of[k] = len(draws) // 2
            draws.append(run[].picks[4 * u])
            draws.append(run[].picks[4 * u + 1])
            words = max(words, run[].picks[4 * u + 1] * run[].cols)
    var count = max(len(draws) // 2, 1)
    var at_once = count
    if count > 1:
        try:
            at_once = max(session_room(count, 4 * words), 1)
        except:
            at_once = count  # (a device that says nothing: a block it cannot hold sends its draw to the lone fits)
    var runs = List[List[Int]]()
    for _ in range((count + at_once - 1) // at_once):  # small-loop(the requests)
        runs.append(List[Int]())
    for k in range(len(places)):  # driver-loop: over the members (which request each is in)
        runs[max(of[k], 0) // at_once].append(places[k])
    return runs^


def _together_fit(address: Int, places: List[Int], mut taken: List[Bool]) -> Bool:
    """One run of like worker members (`places`: their places in `parallel`) asked of their family together. The first
    member's kind is asked once, with a state (MEMBER_READS_MEMBERS, and whether it reads a row index); a kind that does
    not answer is left to the lone fits, as is a member whose rows it would have gathered. A FITTED member's state is
    the set's, as `_member_set_unit` leaves it, and a FAILED member's words are recorded as its lone fit's are; both are
    `taken` out of the workers' list. A member answered ALONE, or every member when the family refuses the request, keeps
    its place there and its unfitted state (`MemberSetRun.fresh`), which `_member_set_unit` fits. Never raises.
    NO STATE IS MADE FOR THE QUESTION: the first member's own is asked, and is then named in the request or left to that
    member's lone fit. So a kind that does not answer costs its set one capability question a run of like members and
    nothing else. Every state is made once, whoever fits it; ONE member call for the fits. Answers whether the kind does."""
    var run = _RunAt(unsafe_from_address=address)
    var started = perf_counter_ns()
    var lead = run[].parallel[places[0]]
    var asked = MemberCall(run[].plans[lead].route)
    var kind_bits = 0
    var answers = False
    try:
        asked = member_new(run[].plans[lead])
        kind_bits = member_call(run[].plans[lead].member, MEMBER_OP_CAPABILITIES, asked)
        answers = (asked.reads & MEMBER_READS_MEMBERS) != 0
    except:
        answers = False  # (its lone fit says what it refuses)
    if len(run[].fresh) == 0:
        run[].fresh = List[Int](length=len(run[].plans), fill=0)
    run[].fresh[lead] = asked.state  # (0 where it was refused: its lone fit makes one, and says why not)
    if not answers:
        return False
    var calls = List[MemberCall](capacity=len(places))
    var units = List[Int](capacity=len(places))
    var spots = List[Int](capacity=len(places))  # each member's place in `parallel`
    # THE DRAWN BLOCKS OF AN X IN A SLOT: one a distinct draw (a fold's train rows, whatever the candidates), gathered on
    # the device as the lone fit gathers one a member (`member_slot_drawn`: the same launches over the same rows, the same
    # words), kept to the end of the request
    var blocks = List[MemberLeft]()
    var block_views = List[MemberMatrix]()
    var block_draws = List[Int]()
    var block_counts = List[Int]()
    # (lane w1431) THE HOST TARGETS AND WEIGHTS OF A DRAW: a block's members that read the same host targets and weights
    # share one gather of them too (`_set_gather[False]`, the lone fit's, a member's there), kept to the end of the
    # request; a member of the same draw with other targets or weights has a block of its own. Empty lists: none (slots)
    var block_targets = List[Int]()
    var block_weights = List[Int]()
    var gathered_y = List[List[Int32]]()
    var gathered_w = List[List[Float32]]()
    for k in range(len(places)):  # driver-loop: over the run's members (a state and a call each)
        var u = run[].parallel[places[k]]
        var drawn = run[].own_x[u] == 0 and run[].picks[4 * u + 1] > 0
        var there = drawn and run[].x < 0
        if drawn and not there and (kind_bits & MEMBER_CAN_ROW_INDEX) == 0:
            continue  # (the kind reads no index: its lone fit gathers its rows)
        try:
            var at = -1
            if there:
                for b in range(len(blocks)):  # driver-loop: over the blocks so far (a set's folds)
                    if (block_draws[b] == run[].picks[4 * u] and block_counts[b] == run[].picks[4 * u + 1]
                            and block_targets[b] == run[].targets[u] and block_weights[b] == run[].weights[u]):
                        at = b
                        break
                if at < 0:
                    var block = member_slot_drawn(run[].plans[u].route, run[].x, run[].rows, run[].cols, run[].picks[4 * u],
                                                  run[].picks[4 * u + 1], 0, 0, run[].index_dtype == MEMBER_I64)
                    # (refused, for want of room beside the folds before it: this fold's members are fitted alone, after
                    # the request's blocks are given back)
                    var n = run[].picks[4 * u + 1]
                    var y_host = List[Int32](length=n * run[].y_cols if run[].targets[u] > 0 else 0, fill=Int32(0))
                    var w_host = List[Float32](length=n if run[].weights[u] > 0 else 0, fill=0.0)
                    if len(y_host) > 0 or len(w_host) > 0:
                        _set_gather[False](address, u, n, max(run[].y_cols, 1), Int(y_host.unsafe_ptr()),
                                           Int(y_host.unsafe_ptr()), Int(w_host.unsafe_ptr()) if len(w_host) > 0 else 0, True)
                    block_views.append(block.view())
                    blocks.append(MemberLeft(block^))
                    block_draws.append(run[].picks[4 * u])
                    block_counts.append(run[].picks[4 * u + 1])
                    block_targets.append(run[].targets[u])
                    block_weights.append(run[].weights[u])
                    gathered_y.append(y_host^)
                    gathered_w.append(w_host^)
                    at = len(blocks) - 1
            var call = _unit_begun(run, u)  # (the first member's: the state that was asked)
            _together_views(run, u, call, drawn and not there)
            if there:
                call.x = block_views[at]
                call.x.steps = run[].steps  # whole rows gathered: each still T steps
                # (lane w1431) the draw's gathered host targets and weights, as `_member_set_unit` hands a member its
                # own; and no pin is offered beside a gathered block, as there (two compares for targets in slots)
                if run[].targets[u] > 0:
                    call.y = MemberMatrix(Int(gathered_y[at].unsafe_ptr()), run[].picks[4 * u + 1], run[].y_cols,
                                          run[].target_dtype[u])
                if run[].weights[u] > 0:
                    call.weights = MemberMatrix(Int(gathered_w[at].unsafe_ptr()), run[].picks[4 * u + 1], 1)
                call.pin = 0
                call.y_pin = 0
                call.weights_pin = 0
            calls.append(call^)
            units.append(u)
            spots.append(places[k])
        except:
            pass  # (its lone fit makes its state, or refuses in its own words)
    var count = len(calls)
    var addresses = List[Int](capacity=count)
    for k in range(count):  # driver-loop: over the members (their calls' addresses, once the list holds them all)
        addresses.append(Int(Pointer(to=calls[k])))
    var status = List[Int32](length=max(count, 1), fill=MEMBERS_ALONE)
    var errors = List[String](length=max(count, 1), fill=String(""))
    var request = MemberFitMembers(Int(addresses.unsafe_ptr()), count, Int(status.unsafe_ptr()), Int(errors.unsafe_ptr()))
    var refused = count < 2
    if not refused:
        try:
            member_fit_members(run[].plans[lead].member, run[].plans[lead].route, calls[0].state, request)
        except:
            refused = True  # (each member's lone fit)
    var fitted = 0
    for k in range(count):  # driver-loop: over the members (how many the request fitted)
        if not refused and status[k] == MEMBERS_FITTED:
            fitted += 1
    # (a member's seconds: the request's, shared by the members it fitted; one clock read a run)
    var each = Float64(perf_counter_ns() - started) / 1e9 / Float64(max(fitted, 1))
    for k in range(count):  # driver-loop: over the members (their states kept, left to their lone fits, or freed)
        # (the list's own element, named `calls[k]`: no pop of a struct, no second name for it)
        var u = units[k]
        # THE PIN RULE and THE PER-INPUT PINS, as after a lone fit
        if calls[k].pin != 0 and member_pin_settle(calls[k]) != 0:
            run[].pin_tokens[u] = 0
        if calls[k].y_pin != 0 and member_y_pin_settle(calls[k]) != 0:
            run[].y_pin_tokens[u] = 0
            run[].y_taken[u] = UInt8(1)
        if calls[k].weights_pin != 0 and member_weights_pin_settle(calls[k]) != 0:
            run[].weights_pin_tokens[u] = 0
            run[].weights_taken[u] = UInt8(1)
        if not refused and status[k] == MEMBERS_FITTED:
            run[].states[u] = calls[k].state
            run[].seconds[u] = each
            taken[spots[k]] = True
        elif not refused and status[k] == MEMBERS_FAILED:
            run[].errors[u] = errors[k].copy()
            run[].failed[u] = UInt8(1)
            run[].seconds[u] = each
            try:
                member_notices_take(run[].plans[u], calls[k].state, run[].notices[u])
            except:
                pass  # (the fit's own refusal stands)
            member_free(run[].plans[u], calls[k])
            run[].part_free(u)
            taken[spots[k]] = True
        else:
            run[].fresh[u] = calls[k].state  # MEMBERS_ALONE: unfitted, for its lone fit (`_unit_begun`)
    run[].together += fitted
    run[].together_waits += request.waits
    run[].together_queued = max(run[].together_queued, request.queued)
    # read through their addresses by the request above
    _ = len(calls)
    _ = len(addresses)
    _ = len(status)
    _ = len(errors)
    _ = len(gathered_y)
    _ = len(gathered_w)
    _ = len(calls)
    _ = len(blocks)  # (and the drawn blocks, read by the members' fits; freed here)
    return True


def _member_set_together(address: Int):
    """THE OPERATION OF SEVERAL MEMBERS (core/abi/abi_members.mojo), asked for the worker members of a set on a GPU
    before their lone fits: each run of like members (`_together_like`) that `_together_may` admits is asked of its
    family once (`_together_fit`). What a request fitted, or failed, leaves the workers' list; the rest are fitted by
    `_member_set_unit` as before. The members' answers are their lone fits' (the operation's rule), so a set's states do
    not depend on which members a family took. Never raises. Called only for a set of more than one worker member that
    one worker fits (`member_set_fit_free`): a set of one member, and a host set across its cores, never reach this."""
    var run = _RunAt(unsafe_from_address=address)
    var count = len(run[].parallel)
    var taken = List[Bool](length=count, fill=False)
    var tried = List[Bool](length=count, fill=False)
    for i in range(count):  # driver-loop: over the worker members (each begins one run of like members)
        if tried[i] or not _together_may(run, run[].parallel[i]):
            continue
        tried[i] = True
        var places = List[Int]()
        places.append(i)
        for j in range(i + 1, count):  # driver-loop: over the later worker members (the like ones)
            if tried[j] or not _together_may(run, run[].parallel[j]):
                continue
            if _together_like(run[].plans[run[].parallel[i]], run[].plans[run[].parallel[j]]):
                tried[j] = True
                places.append(j)
        if len(places) > 1:
            var runs = _together_rooms(run, places)
            for r in range(len(runs)):  # driver-loop: over the requests (one, where the device holds every draw's block)
                # (a run of one member is its lone fit's; a kind that does not answer is asked once)
                if len(runs[r]) > 1 and not _together_fit(address, runs[r], taken):
                    break
    var rest = List[Int](capacity=count)
    for i in range(count):  # driver-loop: over the worker members (the ones still to fit alone)
        if not taken[i]:
            rest.append(run[].parallel[i])
    if len(rest) < count:
        run[].parallel = rest^


def member_set_prepare(mut run: MemberSetRun) -> Bool:
    """RUN step 1: the worker count, the workers' units and the class-cover
    units (one per distinct target of a classifier set). True when some
    member is not a worker member (the caller then takes its turns)."""
    var count = len(run.plans)
    run.workers = member_set_run_workers(run)
    run.parallel.clear()
    for u in range(count):  # driver-loop: over the members (the workers' units)
        if run.gil_free[u] == MEMBER_SET_WORKER:
            run.parallel.append(u)
    run.cover_units.clear()
    # skip_lacking: the caller read every unit's classes (no second pass).
    # A 2-D y has one class set per output: the members' own fits decide.
    if run.y_dtype == MEMBER_I32 and not run.skip_lacking and run.y_cols == 1:
        for u in range(count):  # driver-loop: over the members (one cover pass per distinct target)
            if run.plans[u].classes <= 0:
                continue
            if u > 0 and _set_same_codes(run, u, u - 1):
                continue
            run.cover_units.append(u)
    return len(run.parallel) < count


def member_set_fit_free(mut run: MemberSetRun) -> Bool:
    """RUN step 2, needing no GIL: the class-cover pass across the host
    cores, then (unless a member's rows lack a class) every worker member on
    `workers` host tasks. False when a member's rows lack a class: nothing
    was fitted. Never raises: a failing member records its words."""
    var address = Int(Pointer(to=run))
    var cover_lanes = max(min(native_unit_cores(), len(run.cover_units)), 1)
    var lanes = run.workers

    def _cover(lane: Int) {imm address, imm cover_lanes}:
        _member_set_cover_lane(address, lane, cover_lanes)

    def _lane(lane: Int) {imm address}:
        _member_set_lane(address, lane)

    if len(run.cover_units) > 0:
        # a cover unit marks the codes of its rows (`_set_cover_span`: a pick, a test and a mark a row); the set's rows
        # stand for a unit's own count, which this split does not read
        host_parallelize(_cover, cover_lanes, 4 * len(run.cover_units) * run.rows)
        for u in range(len(run.plans)):  # driver-loop: over the members (the cover verdicts)
            if run.uncovered[u] != UInt8(0):
                return False
    if (len(run.parallel) > 1 and run.workers == 1 and len(run.rules) == 0 and run.form == 0
            and not member_set_run_host(run)):
        # lane w1426: more than one worker member for ONE worker, on a GPU: the members of a kind that answers it are
        # fitted by one operation and leave `parallel` (`_member_set_together`). A set of one member stops at the first
        # compare, a host set across its cores at the second
        _member_set_together(address)
    if len(run.parallel) > 0:
        # a fit is a whole item at any thread count: the lanes are the members' numbers modulo `workers` whatever the
        # threads that take them, and a set too small for two threads fits its members in turn on this one
        host_parallelize(_lane, lanes, _member_set_work(run))
    return True


def member_set_turn(mut run: MemberSetRun, u: Int):
    """RUN step 3: member `u` (not a worker member) fitted on the calling
    thread. SERIAL BY RULE, not by nature (THE GIL RULE): a kind becomes a
    worker member when its trace earns `MEMBER_GIL_FREE`. The caller holds
    or releases the GIL around the call as `gil_free[u]` says. Never raises:
    a failure records its words."""
    var address = Int(Pointer(to=run))
    try:
        _member_set_unit(address, u, True)
    except error:
        run.errors[u] = String(error)
        run.failed[u] = UInt8(1)


def member_set_first_failure(run: MemberSetRun) -> Int:
    """RUN step 4: the first failing member in member order, -1: none."""
    for u in range(len(run.failed)):  # driver-loop: over the members, for the first failure in member order
        if run.failed[u] != UInt8(0):
            return u
    return -1


def member_set_refused_notices(mut run: MemberSetRun, last: Int):
    """THE WARNINGS OF A REFUSED SET: the fit notices of the members up to `last` (the refused one, whose own were kept
    where its fit refused), left in `run.notices` before the states go. The reference fits one member after another, so
    these are the warnings a caller saw before the refusal; a member after the refused one never ran there. The refusal
    path only: a set whose fits return reads its notices from the states it keeps. Never raises."""
    for u in range(min(last + 1, len(run.plans))):  # driver-loop: over the members before the refusal (one export each)
        if run.states[u] == 0:
            continue
        run.notices[u] = List[Float64]()
        try:
            member_notices_take(run.plans[u], run.states[u], run.notices[u])
        except:
            pass  # (the refusal's words stand)


def member_set_run_release(mut run: MemberSetRun):
    """Release every state the run still holds. Never raises."""
    for u in range(len(run.plans)):  # driver-loop: over the members (their states)
        if run.states[u] != 0:
            var call = MemberCall(run.plans[u].route, run.states[u])
            member_free(run.plans[u], call)
            run.states[u] = 0
        if len(run.fresh) > 0 and run.fresh[u] != 0:  # (a new state no fit took; every worker member's lone fit takes its own)
            var unfitted = MemberCall(run.plans[u].route, run.fresh[u])
            member_free(run.plans[u], unfitted)
            run.fresh[u] = 0
        # After the state: nothing reads the held block any more.
        run.part_free(u)


comptime MEMBER_SET_LACKING = "ValueError: a member's rows do not hold every class of the ensemble: its own fit decides"


# ---------------------------------------------------------------- a member fit's extra inputs (lane mf-gbdt5)
struct MemberFitExtras(Copyable, Movable):
    """A member FIT's typed inputs beyond X and y (lane mf-gbdt5, 2026-11-23):
    the caller's fit parameters as its UNPACK admitted them in the
    estimator's own fit door's checks and words (for the Gbdt member:
    providers/python/member_gbdt_boundary_door.mojo
    `gbdt_member_fit_params`). Plain addresses of host words the caller's
    UNPACK holds alive until the fit returns (THE LIFETIME RULE); 0 / a count
    0: not given. No Python.

    `rows`: the fit's rows the weights and group ids cover. `eval_x`: the
    held-out set's float32 C-order rows over the caller's FULL columns
    (`eval_cols` of them); a fit on a column selection (RFE's rounds) reads
    the same columns of it (`member_fit_extras_apply`). `eval_y`: its targets
    (`eval_y_dtype`: MEMBER_F32 values, or MEMBER_I32 class codes of a
    classifier kind). `groups`: one int32 group id per fit row. `pairs`:
    `pair_count` int32 (winner, loser) rows, `pairs_weight` float32 (0: ones).

    THE EVAL SLOT. This is the per-member eval slot the member-set callers
    would carry; today only RFE hands a member fit parameters (Bagging,
    Voting and Stacking refuse every key but sample_weight, the searches
    hand a fold's through `MemberSetRun.handed`, IterativeImputer and Calibrated take none: lane mf-split4b item 5), and
    RFE's rounds are serial and fit one member each on a block its own
    program gathered, so the slot rides RFE's member calls
    (bindings/prep_select_run.mojo `rfe_member_fit`), not `MemberSetRun`."""
    var rows: Int
    var weights: Int
    var eval_x: Int
    var eval_rows: Int
    var eval_cols: Int
    var eval_y: Int
    var eval_y_dtype: Int
    var groups: Int
    var pairs: Int
    var pair_count: Int
    var pairs_weight: Int
    # Lane mf-hostent5: OrderedRMSE's `permutation` as the estimator's fit
    # door admits it (int64 row ids, `rows` of them; 0: not given), handed to
    # the member as `call.permutation`; the member checks the bijection.
    var permutation: Int
    # THE GIVEN y (lane mf-tail5; core/member_abi.mojo `MemberCall.y_given`):
    # the fit's targets as the caller was given them (`y_given_dtype`:
    # MEMBER_F64 / _I64 / _I32 words, one per fit row and output), 0: none.
    # Handed only when the member's kind reads it (MEMBER_READS_Y_GIVEN): the
    # caller sets it after asking the kind's mask.
    var y_given: Int
    var y_given_dtype: Int
    # Lane wiring-core (parity-main G01 W1, RFE.fit(**fit_params)): the member
    # fit's OPTION WORDS (`option_count` float64 words at `options`, packed by
    # the member's own fit schema from the caller's keywords; 0: none), handed
    # to every round's fit and the final fit as MEMBER_FIT_OPTIONS.
    var options: Int
    var option_count: Int
    # Lane core8 (capi-root2 FOR ensemble owner: RFE.fit's keyword arrays): the group ids' and the pairs' dtype words
    # as the caller gave them (MEMBER_I32 / _I64, never narrowed), and a held-out X given as a TABLE: its keyed
    # columns' keys (`eval_text`, `eval_text_keyed` rows x eval_rows, int64) and info rows (`eval_text_info`,
    # `eval_text_keyed` x `eval_text_info_cols` int64), handed to the member as `call.eval_x_text` / `_info` (the
    # member encodes them, gbdt_member.mojo `_table_view_keys`); 0: not given.
    var groups_dtype: Int
    var pairs_dtype: Int
    var eval_text: Int
    var eval_text_keyed: Int
    var eval_text_info: Int
    var eval_text_info_cols: Int
    # Lane w726: the held-out rows' weights (float32, `eval_rows` of them; 0: none), handed as `call.eval_weights`.
    var eval_weights: Int
    # Audit w1068a: a ranking loss's held-out query ids (`eval_rows` words of `eval_groups_dtype`, as given; 0: none) and
    # its rows' subgroup codes (float32; 0: none), handed as `call.eval_groups` and `call.eval_subgroups`.
    var eval_groups: Int
    var eval_groups_dtype: Int
    var eval_subgroups: Int

    def __init__(out self):
        self.rows = 0
        self.weights = 0
        self.eval_x = 0
        self.eval_rows = 0
        self.eval_cols = 0
        self.eval_y = 0
        self.eval_y_dtype = MEMBER_F32
        self.groups = 0
        self.pairs = 0
        self.pair_count = 0
        self.pairs_weight = 0
        self.permutation = 0
        self.y_given = 0
        self.y_given_dtype = MEMBER_F64
        self.options = 0
        self.option_count = 0
        self.groups_dtype = MEMBER_I32
        self.pairs_dtype = MEMBER_I32
        self.eval_text = 0
        self.eval_text_keyed = 0
        self.eval_text_info = 0
        self.eval_text_info_cols = 0
        self.eval_weights = 0
        self.eval_groups = 0
        self.eval_groups_dtype = MEMBER_I64
        self.eval_subgroups = 0

    def given(self) -> Bool:
        return (self.weights != 0 or self.eval_rows > 0 or self.groups != 0 or self.pair_count > 0
                or self.permutation != 0)


def _eval_columns_span(source: Int, cols: Int, columns: Int, count: Int, wide: Bool, first: Int, rows: Int,
                       dst: Int):
    """Rows `first .. first + rows` of the held-out set's columns `columns`
    (`count` ids) into `dst` (row-major, `count` wide). Rows are independent:
    a caller may split the range."""
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=source)
    var target = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
    for i in range(first, first + rows):  # native data loop (one task's held-out rows)
        for j in range(count):
            target[unsafe_offset=i * count + j] = src[unsafe_offset=i * cols + _set_pick(columns, j, wide)]


def member_eval_columns(source: Int, rows: Int, cols: Int, columns: Int, count: Int, wide: Bool,
                        mut dst: List[Float32]) raises -> Bool:
    """The held-out set's columns for a fit on a column selection: the
    `rows` x `cols` float32 C-order block at `source` restricted to the
    `count` column ids at `columns` (int32, or int64 when `wide`), in their
    order, the way a member's drawn columns are gathered (`_set_gather_span`).
    False (nothing copied, `dst` untouched) when the selection is every
    column in order: the caller reads `source` itself. The rows are split
    across the host cores above `_SET_SPLIT_WORDS` words."""
    if columns == 0 or count <= 0:
        return False
    var identity = count == cols
    for j in range(count):  # driver-loop: over the selected column ids (bounds, and the in-order test)
        var c = _set_pick(columns, j, wide)
        if c < 0 or c >= cols:
            raise Error("mojolearn: internal error (please report it): a held-out column id " + String(c) + " is outside the "
                        + String(cols) + " columns of the eval set")
        if c != j:
            identity = False
    if identity:
        return False
    dst = List[Float32](length=rows * count, fill=0.0)
    var dst_address = Int(dst.unsafe_ptr())
    var cores = native_unit_cores()
    if cores <= 1 or rows * count < _SET_SPLIT_WORDS:
        _eval_columns_span(source, cols, columns, count, wide, 0, rows, dst_address)
        return True
    var chunks = min(cores, rows)
    var per = (rows + chunks - 1) // chunks

    def _chunk(part: Int) {imm source, imm cols, imm columns, imm count, imm wide, imm rows, imm per,
                           imm dst_address}:
        var first = part * per
        if first >= rows:
            return
        _eval_columns_span(source, cols, columns, count, wide, first, min(per, rows - first), dst_address)

    host_parallelize(_chunk, chunks, 2 * rows * count)
    _ = len(dst)
    return True


def member_fit_extras_apply(extras: MemberFitExtras, mut call: MemberCall, columns: Int, count: Int, wide: Bool,
                            mut held: List[Float32]) raises:
    """Fill a member FIT call's optional views from `extras`: the weights,
    the group ids, the pairs and the held-out set, whose X is the eval set's
    columns `columns` (`count` ids, the columns of the fit's X; 0: every
    column) gathered into `held` (`member_eval_columns`); a held-out table's
    keys are lent for every column, and for a selection by the caller, who
    holds the picked columns' (`rfe_eval_texts`). THE LIFETIME RULE:
    the caller keeps `held` alive until the fit returns, and clears
    `call.eval_x` after it (`member_fit_extras_clear`)."""
    if extras.weights != 0:
        call.weights = member_word_view(extras.weights, extras.rows, 1)  # (lane w1143: a host address, or a slot's word)
    if extras.option_count > 0:
        # lane wiring-core (G01 W1): the member's own fit option words (RFE.fit's forwarded keywords), lent
        call.params = extras.options
        call.param_count = extras.option_count
        call.flags |= MEMBER_FIT_OPTIONS
    if extras.y_given != 0 and call.y.rows > 0:
        # THE GIVEN y, beside the call's y (the same rows: RFE's rounds select
        # columns only).
        call.y_given = MemberMatrix(extras.y_given, call.y.rows, call.y.cols, extras.y_given_dtype)
    if extras.groups != 0:
        call.groups = MemberMatrix(extras.groups, extras.rows, 1, extras.groups_dtype)
    if extras.permutation != 0:
        call.permutation = MemberMatrix(extras.permutation, extras.rows, 1, MEMBER_I64)
    if extras.pair_count > 0:
        call.pairs = MemberMatrix(extras.pairs, extras.pair_count, 2, extras.pairs_dtype)
        if extras.pairs_weight != 0:
            call.pairs_weight = MemberMatrix(extras.pairs_weight, extras.pair_count, 1)
    if extras.eval_rows > 0:
        var width = extras.eval_cols
        var address = extras.eval_x
        var gathered = member_eval_columns(extras.eval_x, extras.eval_rows, extras.eval_cols, columns, count, wide, held)
        if gathered:
            width = count
            address = Int(held.unsafe_ptr())
        call.eval_x = MemberMatrix(address, extras.eval_rows, width)
        call.eval_y = MemberMatrix(extras.eval_y, extras.eval_rows, 1, extras.eval_y_dtype)
        if extras.eval_weights != 0:
            call.eval_weights = MemberMatrix(extras.eval_weights, extras.eval_rows, 1)
        if extras.eval_groups != 0:
            call.eval_groups = MemberMatrix(extras.eval_groups, extras.eval_rows, 1, extras.eval_groups_dtype)
        if extras.eval_subgroups != 0:
            call.eval_subgroups = MemberMatrix(extras.eval_subgroups, extras.eval_rows, 1)
        if extras.eval_text != 0 and not gathered:
            # lane core8: a held-out TABLE X's keys and info rows as the caller's fit gave them (the member encodes); of a
            # column selection the caller's to pick (lane w1087: x_prep/prep_select_run.mojo `rfe_eval_texts`)
            call.eval_x_text = MemberMatrix(extras.eval_text, extras.eval_text_keyed, extras.eval_rows, MEMBER_I64)
            call.eval_x_text_info = MemberMatrix(extras.eval_text_info, extras.eval_text_keyed,
                                                 extras.eval_text_info_cols, MEMBER_I64)


def member_fit_extras_clear(mut call: MemberCall):
    """After the FIT: the call no longer names the caller's extra buffers
    (the gathered held-out block dies with the caller's frame)."""
    call.weights = MemberMatrix()
    call.groups = MemberMatrix()
    call.pairs = MemberMatrix()
    call.pairs_weight = MemberMatrix()
    call.eval_x = MemberMatrix()
    call.eval_y = MemberMatrix()
    call.eval_weights = MemberMatrix()
    call.eval_groups = MemberMatrix()
    call.eval_subgroups = MemberMatrix()
    call.eval_cat_keys = MemberMatrix()
    call.eval_x_text = MemberMatrix()
    call.eval_x_text_info = MemberMatrix()
    call.permutation = MemberMatrix()
    call.y_given = MemberMatrix()


def member_fit_extras_options_clear(extras: MemberFitExtras, mut call: MemberCall):
    """Lane wiring-core: after the FIT, the option words `member_fit_extras_apply` lent go with it (a later call on
    this state names none). Nothing for extras without options (a call's own option words are left as they were)."""
    if extras.option_count > 0:
        call.flags &= ~MEMBER_FIT_OPTIONS
        call.params = 0
        call.param_count = 0


def member_set_fit(mut run: MemberSetRun) raises:
    """The whole RUN for a caller that holds no GIL (a Mojo test, another
    RUN): steps 1 to 4, the turns one after the other on this thread. On a
    failure every state is released and the first failing member's words
    (in member order) are raised; a member whose rows lack a class raises
    `MEMBER_SET_LACKING` before any fit."""
    var failed_at = -1
    member_set_fit_at(run, failed_at)


def member_set_fit_at(mut run: MemberSetRun, mut failed_at: Int) raises:
    """`member_set_fit`, with the first failing member's set index left in
    `failed_at` before its words are raised (-1: none failed, or the set
    lacked a class). Lane typed-core-L7, wave 4j: the META member names the
    nested member that refused (core/ensemble_member.mojo `_fit_set`)."""
    failed_at = -1
    if len(run.plans) == 0:
        return
    var turns = member_set_prepare(run)
    if not member_set_fit_free(run):
        raise Error(MEMBER_SET_LACKING)
    if turns:
        for u in range(len(run.plans)):  # driver-loop: over the members that are not worker members
            if run.gil_free[u] != MEMBER_SET_WORKER:
                member_set_turn(run, u)
    var first = member_set_first_failure(run)
    if first >= 0:
        var words = run.errors[first].copy()
        member_set_refused_notices(run, first)
        member_set_run_release(run)
        failed_at = first
        raise Error(words)


# ------------------------------------------------------------------ THE GIL HOOKS
#: THE GIL HOOKS (wave 7b lane MSE-D, 2026-12-05): CPython's `PyEval_SaveThread` and `PyEval_RestoreThread`
#: as plain C addresses (the thread state travels as an address word), resolved ONCE per process by the
#: adapter (bindings/py_cpython_table.mojo) and handed to a typed RUN that the adapter calls WITH the GIL
#: held, so that RUN releases the GIL in exactly the windows the old door's member set released it
#: (bindings/member_set_door.mojo `member_set_run` at f2ed0dbf1e :572-612) and holds it everywhere else. This
#: file stays Python-free: it calls two addresses, it never names an interpreter object.
comptime MemberGilSave = def() thin abi("C") -> Int
comptime MemberGilRestore = def(Int) thin abi("C") -> NoneType


def _gil_none_save() abi("C") -> Int:
    """The hooks of a caller that handed none: never called (`MemberGilHooks.held` is False)."""
    return 0


def _gil_none_restore(state: Int) abi("C") -> NoneType:
    """The hooks of a caller that handed none: never called (`MemberGilHooks.held` is False)."""
    _ = state
    return None


struct MemberGilHooks(ImplicitlyCopyable, Movable):
    """THE GIL HOOKS of one typed RUN. `held`: the caller holds the GIL and handed its two hooks, so the RUN
    releases it around its GIL-free work (`release` / `reacquire`, always in pairs on the calling thread)
    and holds it for everything else. Not held (the default: a Mojo test, a nested RUN, a caller that
    released the GIL itself): `release` answers 0 and `reacquire` does nothing; no address is called."""
    var save_thread: MemberGilSave
    var restore_thread: MemberGilRestore
    var held: Bool

    def __init__(out self):
        self.save_thread = _gil_none_save
        self.restore_thread = _gil_none_restore
        self.held = False

    def __init__(out self, save_thread: MemberGilSave, restore_thread: MemberGilRestore):
        self.save_thread = save_thread
        self.restore_thread = restore_thread
        self.held = True

    def release(self) -> Int:
        """Release the GIL (held hooks only): the thread state the matching `reacquire` takes back."""
        if not self.held:
            return 0
        var save = self.save_thread
        return save()

    def reacquire(self, state: Int):
        """Take the GIL back after the matching `release` (held hooks only)."""
        if not self.held:
            return
        var restore = self.restore_thread
        restore(state)


def member_set_fit_hooked(mut run: MemberSetRun, mut failed_at: Int, hooks: MemberGilHooks) raises:
    """`member_set_fit_at` for a caller that holds the GIL and handed THE GIL HOOKS (wave 7b lane MSE-D): the
    old door's `member_set_run` windows, moved here whole: `member_set_fit_free` (the class-cover pass, then
    the worker members on host workers) with the GIL released; then each other member's turn on this
    thread, the GIL released around a `MEMBER_GIL_DOOR` member's turn and held for any other. The same
    functions in the same order as `member_set_fit_at` (so the same fits, the same first failure in member
    order, the same words); only the GIL windows differ. Without held hooks it IS `member_set_fit_at`.

    Per site: loop = one nested set of a public meta fit; old = the door's two releases (worker phase, each
    GIL_DOOR turn); new = the same two releases through two C calls each; no copy, scan or allocation."""
    if not hooks.held:
        member_set_fit_at(run, failed_at)
        return
    failed_at = -1
    if len(run.plans) == 0:
        return
    var turns = member_set_prepare(run)
    # THE GIL RULE: no member of the worker phase touches the interpreter (`member_set_fit_free` never raises).
    var state = hooks.release()
    var covered = member_set_fit_free(run)
    hooks.reacquire(state)
    if not covered:
        raise Error(MEMBER_SET_LACKING)
    if turns:
        for u in range(len(run.plans)):  # driver-loop: over the members that are not worker members
            if run.gil_free[u] == MEMBER_SET_WORKER:
                continue
            if run.gil_free[u] == MEMBER_SET_TURN_RELEASED:
                # MEMBER_GIL_DOOR: still this thread, one member at a time; other Python threads run meanwhile,
                # as during the family's own door (`member_set_turn` never raises).
                var turn_state = hooks.release()
                member_set_turn(run, u)
                hooks.reacquire(turn_state)
            else:
                member_set_turn(run, u)
    var first = member_set_first_failure(run)
    if first >= 0:
        var words = run.errors[first].copy()
        member_set_refused_notices(run, first)
        member_set_run_release(run)
        failed_at = first
        raise Error(words)
