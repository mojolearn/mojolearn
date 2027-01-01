# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelExplainer and PermutationExplainer as typed RUNs (lane bm-rest-shap, 2026-11-23).

The chunk loops that bindings/trees_agnostic_native_door.mojo drove over Python objects: the coalition schedule,
the synthetic rows, the explained model on them, the background means, the weighted solve (Kernel SHAP) or the
permutation fold (Permutation SHAP) and the logit link. Every stage is the x_trees glue operation the door called
as a Python entry before (xtrees/glue_runs.mojo, `XT_KSHAP_*`, `XT_PSHAP_*`, `XT_AGN_*`, `XT_BLOCK_MEAN`,
`XT_LOGIT`), reached here through the resolved glue entry: no Python object, import or callback in this file.

THE MODEL is an `AgnModel`: a typed evaluator of the explained estimator on a float32 row buffer.
`AgnMember` is the NATIVE MODEL HANDLE: the estimator's held member state (core/member_abi.mojo) and the member
operation of the explained method (predict of a regressor kind, predict_proba of a classifier). The families
with a published member entry serve it: the forests (RandomForest, ExtraTrees, the decision trees), DART and
the GBDT host and device images, and every other family that publishes one, the meta-estimators included (a
VotingClassifier's own member answers its predict_proba: ensemble/ensemble_member.mojo).
It is the only evaluator of the library (xtrees/explain_member.mojo makes one for every model); the trait is what the
native checks implement for their independent reference models.

PARALLEL. Chunks are independent (each row's coalitions and permutations are drawn from its own stream
(seed, row): chunk boundaries move no bit), and each chunk writes its own rows of phi. On the CPU column with a
member whose kind is `MEMBER_GIL_FREE`, the chunks run across the allocation's cores (`host_predict_workers`),
one evaluator, one synthetic buffer and one member call per worker; the in-flight synthetic words stay under the
one-chunk budget (`AGN_BUDGET`). A GPU glue image (one device context, the pooled device buffer of
MOJOLEARN_AGN_IDN_SYN_POOL) and every other evaluator run the chunks in order on the calling thread.
"""
from std.math import min, max
from core.entry_table import EntryRef
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_workers
from core.session_room import session_room
from core.abi.abi_core import MemberRef, MemberPlan, MemberCall, MemberMatrix, member_call
from core.abi.abi_nested import member_call_staged
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.hotpath_impl import cast_elements, HP_F32, HP_F64, HP_I32, HP_I64
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.admitted_cast_elements import admitted_cast_elements
from core.fold_x_word import fold_x_word
from core.io.io_core import MemberHandoff, member_handoff_free, member_handoff_new, member_word_view
from core.io.io_answer import member_handoff_labelled
from core.io.io_columns import member_handoff_rows
from core.io.io_words import member_y_floats
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES
from core.member_dtypes import MEMBER_F32
from core.member_codes_there import member_codes_leave, member_codes_there
from core.member_predict_dst import MemberLeft
from core.device_lent import LentSlots, lent_address  # lane w1184: `_Places`
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from xtrees.trees_agnostic_native_run import _chunk
from xtrees.glue_abi import AGN_HEAD_NONE
from xtrees.glue_calls import (
    xt_kshap_schedule, xt_kshap_synth, xt_kshap_solve, xt_kshap_means, xt_kshap_solve_ey, xt_kshap_solve_model,
    xt_pshap_synth, xt_pshap_values, xt_pshap_dsynth, xt_pshap_dvalues, xt_pshap_values_linear, xt_kshap_solve_linear,
    xt_pshap_values_model, xt_agn_model_load, xt_agn_model_release, xt_agn_pool_release, xt_block_mean, xt_logit,
    gather_view_f32,
)

comptime _I64 = MutPointer[Int64, MutUntrackedOrigin]

#: xtrees/agnostic.mojo AGN_BUDGET: synthetic words per explainer chunk (trees_agnostic_native_run `_chunk`).
comptime AGN_BUDGET = 1 << 25
#: MOJOLEARN_IDN_PSHAP_RESIDENT: 2^28 float32 words (1 GiB of synthetic rows on the device), a memory bound that
#: fits every supported GPU.
comptime AGN_BUDGET_RESIDENT = 1 << 28
#: bits of the glue image's switch word (xtrees/glue_runs.mojo XTREES_FAST_SWITCHES).
comptime AGN_SW_KSHAP_FAST_BATCH = 8
comptime AGN_SW_IDN_SYN_POOL = 16
comptime AGN_SW_PSHAP_DELTA = 32
#: the image runs a flat forest on the device inside the explainer's stream (a GPU image: `identical`, and `fast` on
#: NVIDIA and AMD); an `identical` image that sets it holds the resident linear route too
#: (xtrees/agnostic_device.mojo PSHAP_IDN_RESIDENT)
comptime AGN_SW_DEVICE_MODEL = 64


trait AgnModel(Movable & Deinitable):
    """The explained estimator on float32 C-order rows of `d` features, answering float32 (rows, k)."""

    def explained(mut self) raises -> Int:
        """The model on the explained rows (the request's `x`, `n` rows): the address of float32 (n, k) words,
        valid until the evaluator is destroyed."""
        ...

    def synthetic(mut self, count: Int, filled: Bool) raises -> Int:
        """A float32 input buffer of `count` words (zeroed when `filled`) for the next `rows` call; valid until
        the next `synthetic` call. A buffer of the same size is reused. Its address, or, from a model that reads its
        rows on the device, a negative word naming a slot of that device (core/fold_x_word.mojo)."""
        ...

    def rows(mut self, n: Int) raises -> Int:
        """The model on the first `n` rows of the synthetic buffer: the address of float32 (n, k) words, valid
        until the next `rows` or `synthetic` call."""
        ...

    def workers(self) -> Int:
        """How many evaluators may run at once (1: the calling thread only)."""
        ...

    def worker(self) raises -> Self:
        """A parallel worker's own evaluator over the same fitted state (only asked when `workers() > 1`)."""
        ...


def agn_labels_run(glue: EntryRef, labels: Int, n_labels: Int, codes: Span[Int32, _], n: Int, dst: Int,
                   split: Bool) raises:
    """THE LABEL MAP of a classifier explained through predict (lane mf-shap2, 2026-11-23): `dst` (float32 n) =
    `labels[codes[i]]`, the float32 label of each int32 class code, through the x_trees glue gather (`labels` is a
    float32 `n_labels` x 1 table: the estimator's `classes_` narrowed to float32 once at UNPACK, the conversion the
    door's `_evaluate` made of the public predict's labels, element by element, so no bit differs). `split` (the
    CPU column's serial chunk): the rows in tasks across the host's cores, one gather per task; else one gather (a
    parallel worker's chunk: the workers are the split; a GPU image: the device kernel over every row). A code
    outside `0 .. n_labels-1` raises the gather's words before any cell is written (the caller's refusal rule)."""
    if n <= 0:
        return
    var col0 = List[Int32](length=1, fill=Int32(0))
    var tasks = host_predict_task_count_work(n, n) if split else 1
    if tasks <= 1:
        gather_view_f32(glue, labels, n_labels, 1, codes[:n], Span(col0), dst)
        return
    var chunk = host_predict_chunk(n, tasks)
    var failed = List[Int](length=tasks, fill=0)
    var fp = failed.unsafe_ptr()

    def task(unit: Int) {imm glue, imm labels, imm n_labels, imm codes, imm n, imm dst, imm chunk, imm col0, imm fp}:
        var r0 = unit * chunk
        var rows = min(chunk, n - r0)
        if rows <= 0:
            return
        try:
            gather_view_f32(glue, labels, n_labels, 1, codes[r0 : r0 + rows], Span(col0), dst + 4 * r0)
        except:
            fp.unsafe_store(unit, 1)

    host_parallelize(task, tasks)
    for t in range(tasks):  # driver-loop: over the tasks, after the join
        if failed[t] != 0:
            raise Error("x_trees gather: row index out of range")
    _ = failed^


def agn_narrow(src: Int, dst: Int, count: Int, split: Bool) raises:
    """`dst` (float32 `count`) = the float64 words at `src` rounded to float32 element by element, the conversion
    the door's `_evaluate` made of a public float64 output (core/hotpath_impl.mojo `cast_elements`). `split`: the
    CPU column's serial chunk, across the host's cores; else on the calling thread (a parallel worker's chunk, a
    GPU image's). A word float32 cannot hold raises."""
    var bad = (admitted_cast_elements(src, HP_F64, dst, HP_F32, count) if split
               else cast_elements(src, HP_F64, dst, HP_F32, count))
    if bad != 0:
        raise Error("ValueError: the explained model output is not representable as float32")


def agn_ints_run(src: Int, src_type: Int, dst: Int, count: Int, split: Bool) raises:
    """`dst` (float32 `count`) = the int32 (`HP_I32`) or int64 (`HP_I64`) values at `src`, each converted to
    float32 (core/hotpath_impl.mojo `cast_elements`: the conversion the door's `_evaluate` made of a public integer
    output, `labels_cast` to "<f4", element by element, so no bit differs). `split`: the CPU column's serial chunk,
    across the host's cores; else on the calling thread (lane mf-shap3b, 2026-11-23)."""
    var bad = (admitted_cast_elements(src, src_type, dst, HP_F32, count) if split
               else cast_elements(src, src_type, dst, HP_F32, count))
    if bad != 0:
        raise Error("ValueError: the explained model output is not representable as float32")


struct AgnMember(AgnModel):
    """THE NATIVE MODEL HANDLE: one held member state of the explained estimator and the member operation of the
    explained method. `plan` is the address of the caller's `MemberPlan`; it outlives the RUN (the caller's
    UNPACK holds it). A member refusal (a kind that tests its rows refusing a non-finite chunk) raises the
    member's own words out of the RUN (lane mf-shap3, 2026-11-23: before, the caller then answered the whole
    call again through the model's door, `_DoorModel` (deleted by lane mf-door7), only to raise that door's
    words).
    `wide` (lane mf-shaprfe, 2026-11-23): the member writes the operation's output as float64 (or, on the label
    route, its codes as int64: lane mf-shap3) (the predict_proba
    of LogisticRegression, SVC, DART and GP classifiers, the naive Bayes and discriminant members on a
    float64-proba route): it writes into a float64 buffer of the chunk and the RUN reads that narrowed to
    float32, the conversion the door's `_evaluate` made of the public float64 output (core/hotpath_impl.mojo
    `cast_elements`, element by element, so no bit differs from the door's). `host`: the glue image is the CPU
    column (the request's `host`). Before, such a class was
    evaluated through the door, serially with the GIL held.
    `labels` (lane mf-shap2, 2026-11-23; 0: not this route): a classifier explained through predict (LinearSVC,
    RidgeClassifier, PassiveAggressiveClassifier, Perceptron, SGDClassifier with a hinge loss,
    SVC(probability=False), NearestCentroid). The member writes int32 class CODES into a reused buffer of the
    chunk and `agn_labels_run` maps them to the float32 label table at `labels` (`n_labels` words, the caller's
    UNPACK holds it) through the glue gather `glue`: one column (k is 1). Before, such a class was evaluated
    through the door (its public predict per chunk, serially with the GIL held).
    `ints` (lane mf-shap3b, 2026-11-23): a model that is not a classifier whose member writes integer values
    (IsolationForest's predict, int32 1 / -1; the other outlier detectors' predict, int64): the member writes them
    into a reused integer buffer of the chunk and the RUN widens them to float32 (`agn_ints_run`, the cast the
    door's `_evaluate` made of the public int output, element by element). Before, such a class had no native
    route.
    `handed` (lane w994; a GPU library, a member that answers MEMBER_DEVICE_X_PREDICT): the synthetic rows are a slot of
    the hand-off store, written device to device by the glue and read there by the member (THE DEVICE HAND-OFF,
    core/member_abi.mojo), so no row of them visits the host; the same words, so no bit differs. Before, every chunk was
    downloaded and uploaded again by the member's predict. One slot, made at the first chunk (and again for a last,
    shorter one), freed when this value ends, returned or raised.
    `together` (audit w994a; 0: a model whose rows are separable): the background's row count, for a model that says it
    reads its rows TOGETHER (MEMBER_ROWS_TOGETHER, core/member_abi.mojo: a hidden Markov model reads X as one sequence).
    THE GROUP is then the problem's, never a chunk's: the value of a coalition is the mean of the model over the
    background rows with the coalition's features taken from the explained row, so those rows, in the background's order,
    are ONE member call, whatever chunk they lie in (a chunk holds whole explained rows, so whole groups); none known is
    the background itself, the expected value's one call. KernelExplainer's f(x), what a row's values sum to with the
    expected value (`explained`), is the model on that row ALONE, a call of one row, as shap asks it. (shap stacks the
    coalitions of one row, or of one permutation without the rows that repeat, in one call: a coalition's value would
    follow the coalitions drawn before it, so it would be no function of the coalition.)
    The groups run one after another in the rows' order on every column: a member may move a stream of its own
    at each call (an IterativeImputer that samples its posterior), so their order is part of the answer."""
    var member: MemberRef
    var plan: Int
    var state: Int
    var operation: Int
    var x: Int
    var n: Int
    var d: Int
    var k: Int
    var parallel: Bool
    var wide: Bool
    var host: Bool
    var glue: EntryRef
    var labels: Int
    var n_labels: Int
    var call: MemberCall
    var fx: List[Float32]
    var syn: List[Float32]
    var out: List[Float32]
    var wide_out: List[Float64]
    var codes: List[Int32]
    var codes64: List[Int64]
    var ints: Bool
    var handed: Bool
    var slot: MemberHandoff
    var together: Int
    # THE EXPLAINED OUTPUTS STAY ON THE DEVICE (lane w1027; ~/mojolearn-evidence/w994/needs.txt task 1): the model's
    # outputs of a chunk's synthetic rows in a slot the member writes (core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT),
    # which the explainer's stream reads on the device (xtrees/agnostic_device.mojo `_rows_f32`). `out_handed`: the
    # member writes float32 outputs there and reads the synthetic rows from a slot too (`handed`), its answer no labels or
    # integers. Before: k words a synthetic row came home and went up again
    var out_handed: Bool
    # (lane w1184) labels or integers: the member leaves its int32 words in a slot (core/member_codes_there.mojo; `mask`: what
    # its state answers it can do), `_codes_out`
    var codes_there: Bool
    var mask: Int
    var label_words: List[Int32]
    var out_slot: MemberHandoff
    var fx_slot: MemberHandoff  # (lane w1184) the model's outputs of explained rows that lie in a slot (`explained`)
    # what came to host memory from the device the model ran on before the explanation read its outputs (lane w1041;
    # `execution_`, xtrees/explain_member.mojo): one a chunk for a member that writes host words, and what the member
    # counted in its own calls (core/member_abi.mojo `MemberCall.crossed`: a fallback, a step of the prediction); 0 on
    # the CPU column, where the next stage reads host words. The count is these calls' own: no other thread moves it
    var crossed: Int

    def __init__(out self, member: MemberRef, plan: Int, state: Int, operation: Int, x: Int, n: Int, d: Int, k: Int,
                 parallel: Bool, wide: Bool, host: Bool, glue: EntryRef, labels: Int, n_labels: Int,
                 ints: Bool = False, handed: Bool = False, together: Int = 0, out_handed: Bool = False,
                 mask: Int = 0) raises:
        self.member = member
        self.plan = plan
        self.state = state
        self.operation = operation
        self.x = x
        self.n = n
        self.d = d
        self.k = k
        self.parallel = parallel
        self.wide = wide
        self.host = host
        self.glue = glue
        self.labels = labels
        self.n_labels = n_labels
        # with the model's call-stage option words, as its own predict reads them (lane w904a); once per handle
        self.call = member_call_staged(MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=plan)[], state)
        self.fx = List[Float32]()
        self.syn = List[Float32]()
        self.out = List[Float32]()
        self.wide_out = List[Float64]()
        self.codes = List[Int32]()
        self.codes64 = List[Int64]()
        self.ints = ints
        self.handed = handed
        self.slot = MemberHandoff()
        self.together = together
        self.out_handed = out_handed and handed and labels == 0 and not ints
        self.mask = mask
        self.codes_there = handed and together == 0 and k == 1 and (
            (labels != 0 and member_codes_leave(mask)) or (ints and (mask & MEMBER_DEVICE_DST_CODES) != 0))
        self.label_words = List[Int32]()
        if self.codes_there and labels != 0:
            var table = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=labels)  # (the float32 labels' bits)
            for c in range(self.n_labels):  # small-loop(the classes)
                self.label_words.append(table[unsafe_offset=c])
        self.out_slot = MemberHandoff()
        self.fx_slot = MemberHandoff()
        self.crossed = 0

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)  # (nothing without one)
        except:
            pass  # (the call's own answer or refusal stands; the store keeps the slot)
        try:
            member_handoff_free(self.out_slot)  # (nothing without one)
        except:
            pass
        try:
            member_handoff_free(self.fx_slot)  # (nothing without one)
        except:
            pass

    def _run(mut self, x: Int, n: Int, dst: Int) raises:
        var d = self.d
        var k = self.k
        var member = self.member
        var operation = self.operation
        self.call.x = member_word_view(x, n, d)  # host rows, or the slot a negative word names
        if self.labels != 0 or self.ints:
            var count = n * k if self.ints else n
            if len(self.codes) < count:
                self.codes = List[Int32]()
                # Unfilled: the member writes every value before the label map or the widening reads it.
                self.codes = List[Int32](unsafe_uninit_length=count)
            if self.wide:
                # int64 codes (lane mf-shap3) or values: written here, narrowed to int32 before the label map, or
                # widened to float32 straight from int64.
                if len(self.codes64) < count:
                    self.codes64 = List[Int64]()
                    self.codes64 = List[Int64](unsafe_uninit_length=count)
                self.call.dst = MemberMatrix(Int(self.codes64.unsafe_ptr()), n, k if self.ints else 1, MEMBER_I64)
            else:
                self.call.dst = MemberMatrix(Int(self.codes.unsafe_ptr()), n, k if self.ints else 1, MEMBER_I32)
        elif dst < 0 or not self.wide:
            self.call.dst = member_word_view(dst, n, k)  # host words, or the slot a negative word names (`out_handed`)
        else:
            if len(self.wide_out) < n * k:
                self.wide_out = List[Float64]()
                # Unfilled: the member writes every cell of dst before the narrowing reads it.
                self.wide_out = List[Float64](unsafe_uninit_length=n * k)
            self.call.dst = MemberMatrix(Int(self.wide_out.unsafe_ptr()), n, k, MEMBER_F64)
        # A refusal raises the member's own words out of the RUN.
        _ = member_call(member, operation, self.call)
        if self.ints:
            if self.wide:
                agn_ints_run(Int(self.codes64.unsafe_ptr()), HP_I64, dst, n * k, self.host and not self.parallel)
            else:
                agn_ints_run(Int(self.codes.unsafe_ptr()), HP_I32, dst, n * k, self.host and not self.parallel)
        elif self.labels != 0:
            if self.wide:
                # The int64 codes narrowed once, as the door's int32 cast of them narrowed (every code is a
                # class index; the gather below refuses one outside the table).
                _ = cast_elements(Int(self.codes64.unsafe_ptr()), HP_I64, Int(self.codes.unsafe_ptr()), HP_I32, n)
            agn_labels_run(self.glue, self.labels, self.n_labels, Span(self.codes), n, dst,
                           self.host and not self.parallel)
        elif self.wide and dst >= 0:
            var src = Int(self.wide_out.unsafe_ptr())
            # The CPU column's serial chunk across the host's cores, as the door's cast did; a parallel
            # worker's chunk (the workers are the split) and a GPU image's (no host threads in a GPU
            # binding) on the calling thread.
            agn_narrow(src, dst, n * k, self.host and not self.parallel)

    def _codes_out(mut self, x: Int, n: Int) raises -> MemberHandoff:
        """The outputs of the n rows of the slot word `x` for a model explained by its labels or whole numbers
        (`codes_there`; lane w1184), float32 in a fresh slot: the member's int32 words left on the device, then the label of
        each, or the numbers as floats, made there. Before, a code a synthetic row came home and its label went up."""
        self.call.x = member_word_view(x, n, self.d)
        self.call.crossed = 0
        ref plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=self.plan)[]
        var classes = max(self.n_labels, 1)
        var mask = self.mask
        var codes = MemberLeft(member_codes_there(plan, self.call, n, classes, mask))
        self.crossed += self.call.crossed
        var made: MemberHandoff
        if self.labels == 0:
            made = member_y_floats(self.call.route, codes.slot.view())
        else:
            made = member_handoff_labelled(codes.slot, False, self.label_words, MEMBER_F32)
        _ = codes.slot.given()  # (read by the launch above)
        return made^

    def explained(mut self) raises -> Int:
        var x = self.x
        var n = self.n
        var dst: Int
        if x < 0 and self.codes_there:
            member_handoff_free(self.fx_slot)
            self.fx_slot = self._codes_out(x, n)
            return fold_x_word(self.fx_slot.slot)
        if x < 0 and self.out_handed:
            # (lane w1184: the explained rows in a slot, and the model's outputs of them left in another)
            member_handoff_free(self.fx_slot)
            self.fx_slot = member_handoff_new(self.call.route, n, self.k)
            dst = fold_x_word(self.fx_slot.slot)
        else:
            if len(self.fx) != n * self.k:
                # Unfilled: the member writes every cell of dst before anything reads it.
                self.fx = List[Float32](unsafe_uninit_length=n * self.k)
            dst = Int(self.fx.unsafe_ptr())
        self.call.crossed = 0
        if self.together > 0:
            var rows_at = lent_address(x, n * self.d) if x < 0 else x
            var out_at = lent_address(dst, n * self.k) if dst < 0 else dst
            for i in range(n):  # driver-loop: over the explained rows (`together`: each is a call of its own)
                var part = LentSlots()  # (a row of a slot is lent as a slot of its own: a member reads a slot whole)
                var row = part.word(rows_at + 4 * i * self.d, self.d, x < 0)
                var into = part.word(out_at + 4 * i * self.k, self.k, dst < 0)
                self._run(row, 1, into)
                part.keep()
        else:
            self._run(x, n, dst)
        if x < 0:
            self.crossed += self.call.crossed + (0 if dst < 0 else 1)
        return dst

    def _row_groups(mut self, n: Int, dst: Int) raises:
        """The model on n synthetic rows, group by group (`together`): consecutive rows of one coalition of one explained
        row (xtrees/agnostic.mojo `kshap_synth_unit`, `pshap_synth_unit`: the background row runs fastest). On a GPU each
        group is gathered into a slot of its own on the device, for a member reads a slot whole; and (lane w1184) its
        outputs are written where they stand in the slot `dst` names, lent as a slot of their own."""
        var nb = self.together
        var d = self.d
        var k = self.k
        var out_at = lent_address(dst, n * k) if dst < 0 else dst
        for g in range(n // nb):  # driver-loop: over the groups (one member call each; `together` says why in order)
            var lent = LentSlots()
            var at = lent.word(out_at + 4 * g * nb * k, nb * k, dst < 0)
            if not self.handed:
                self._run(Int(self.syn.unsafe_ptr()) + 4 * g * nb * d, nb, at)
                continue
            var rows = List[Int64](capacity=nb)
            for r in range(nb):  # small-loop(the group's row numbers)
                rows.append(Int64(g * nb + r))
            var part = member_handoff_rows(self.slot, rows)
            try:
                self._run(fold_x_word(part.slot), nb, at)
            finally:
                member_handoff_free(part)
            lent.keep()

    def synthetic(mut self, count: Int, filled: Bool) raises -> Int:
        if self.handed:
            var rows = count // self.d
            if not self.slot.given() or self.slot.rows != rows:
                member_handoff_free(self.slot)
                self.slot = member_handoff_new(self.call.route, rows, self.d)
            return fold_x_word(self.slot.slot)
        if len(self.syn) != count:
            self.syn = List[Float32]()
            if filled:
                self.syn = List[Float32](length=count, fill=Float32(0))
            else:
                self.syn = List[Float32](unsafe_uninit_length=count)
        # A reused buffer is not zeroed again: every synthetic writer writes each cell the model then reads.
        return Int(self.syn.unsafe_ptr())

    def rows(mut self, n: Int) raises -> Int:
        if n * self.d > (self.slot.rows * self.d if self.handed else len(self.syn)):
            raise Error("RuntimeError: agnostic explainer: synthetic rows exceed their buffer")
        if self.codes_there:
            member_handoff_free(self.out_slot)
            self.out_slot = self._codes_out(fold_x_word(self.slot.slot), n)
            return fold_x_word(self.out_slot.slot)
        if self.out_handed:
            # lane w1027: the outputs in a slot the member writes; its fold word is what the stream reads. One slot a
            # call (two when the last chunk is shorter), as the synthetic rows' own
            if not self.out_slot.given() or self.out_slot.rows != n:
                member_handoff_free(self.out_slot)
                self.out_slot = member_handoff_new(self.call.route, n, self.k)
            self.call.crossed = 0
            if self.together > 0:
                self._row_groups(n, fold_x_word(self.out_slot.slot))
            else:
                self._run(fold_x_word(self.slot.slot), n, fold_x_word(self.out_slot.slot))
            self.crossed += self.call.crossed
            return fold_x_word(self.out_slot.slot)
        self.call.crossed = 0
        if not self.host:
            self.crossed += 1
        if len(self.out) < n * self.k:
            self.out = List[Float32]()
            self.out = List[Float32](unsafe_uninit_length=n * self.k)
        var dst = Int(self.out.unsafe_ptr())
        if self.together > 0:
            self._row_groups(n, dst)
            self.crossed += self.call.crossed
            return dst
        var src = fold_x_word(self.slot.slot) if self.handed else Int(self.syn.unsafe_ptr())
        self._run(src, n, dst)
        self.crossed += self.call.crossed
        return dst

    def workers(self) -> Int:
        # (one after another where the model reads its rows together: `together`)
        return host_predict_workers() if self.parallel and self.together == 0 else 1

    def worker(self) raises -> Self:
        return Self(self.member, self.plan, self.state, self.operation, self.x, self.n, self.d, self.k,
                    self.parallel, self.wide, self.host, self.glue, self.labels, self.n_labels, self.ints, self.handed,
                    self.together, self.out_handed, self.mask)


struct AgnRequest(Copyable, Movable):
    """One shap_values call, typed. `x` float32 n x d (the explained rows), `bg` float32 nb x d (the background),
    `phi` float64 n x d x k (the caller's output, every cell written). `switches`: the glue image's
    x_trees_fast_switches; `fast`: the FAST tier; `host`: the glue image is the CPU column. `forest`: the five
    flat-forest array addresses of MOJOLEARN_IDN_SHAP_DEVICE_MODEL (empty: not that route) with
    `forest_words` = [trees, nodes, k, d, nb, rf_input]. `fits`, `head`, `table`, `table_n`: the resident linear
    route's words beside its link (xtrees/glue_abi.mojo AGN_HEAD_*): the model's scores a row, what makes the k outputs
    of them, the float32 label table's address and length. `bg` may name a slot on a GPU image (a negative word).
    `together`: the model reads its rows together (`AgnMember`), so the coalitions' rows stay whole: not the delta route,
    which leaves out the rows that repeat."""
    var x: Int
    var bg: Int
    var phi: Int
    var n: Int
    var nb: Int
    var d: Int
    var k: Int
    var seed: Int
    var switches: Int
    var fast: Bool
    var host: Bool
    var forest: List[Int]
    var forest_words: List[Int]
    var fits: Int
    var head: Int
    var table: Int
    var table_n: Int
    var together: Bool
    #: KernelExplainer's l1_reg (xtrees/agnostic_l1.mojo): KL1_*, num_features' r, the criterion's factor or the lasso
    #: penalty as float64 bits; 0, 0, 0 for no feature selection
    var l1_mode: Int
    var l1_limit: Int
    var l1_word: Int
    #: (lane w1184) `x`, and `phi`, is a device address: the caller's rows, the answer's own words (`_Places`)
    var x_there: Bool
    var phi_there: Bool

    def __init__(out self, x: Int, bg: Int, phi: Int, n: Int, nb: Int, d: Int, k: Int, seed: Int, switches: Int,
                 fast: Bool, host: Bool):
        self.x = x
        self.bg = bg
        self.phi = phi
        self.n = n
        self.nb = nb
        self.d = d
        self.k = k
        self.seed = seed
        self.switches = switches
        self.fast = fast
        self.host = host
        self.forest = List[Int]()
        self.forest_words = List[Int]()
        self.fits = k
        self.head = AGN_HEAD_NONE
        self.table = 0
        self.table_n = 0
        self.together = False
        self.l1_mode = 0
        self.l1_limit = 0
        self.l1_word = 0
        self.x_there = False
        self.phi_there = False

    def device_forest(self) -> Bool:
        return len(self.forest) == 5

    def linear_rows(self, per_row: Int) raises -> Int:
        """The explained rows of one resident linear chunk, `per_row` synthetic rows each: AGN_BUDGET_RESIDENT over the
        float32 words the device holds a synthetic row: its d features, or, where wider, its scores and outputs (a head's
        binary64 probabilities count twice); fewer where the device has less free (lane w1383; core/device_room.mojo). A
        chunk size moves no bit: a row's masks are drawn by its own number and it is solved on its own. Once a call."""
        var words = self.k if self.head == AGN_HEAD_NONE else self.fits + 3 * self.k
        var row = max(1, per_row * max(self.d, words))
        return max(1, session_room(min(self.n, max(1, AGN_BUDGET_RESIDENT // row)), 4 * row))


struct _Places(Movable):
    """The parts of one call's arrays that a chunk of its rows reads and writes, as the glue's programs take them: host
    addresses, or (lane w1184: a request whose rows and values lie on the device) the hand-off words of slots that stand
    over those device words, freed when this value ends. One compare a chunk and array for host arrays."""
    var slots: LentSlots
    var x: Int
    var phi: Int
    var d: Int
    var k: Int
    var x_there: Bool
    var phi_there: Bool
    var fx: Int
    var fx_there: Bool

    def __init__(out self, req: AgnRequest):
        self.slots = LentSlots()
        self.x = req.x
        self.phi = req.phi
        self.d = req.d
        self.k = req.k
        self.x_there = req.x_there
        self.phi_there = req.phi_there
        self.fx = 0
        self.fx_there = False

    def own(mut self, fx: Int, n: Int) raises:
        """The model on the explained rows, float32 n x k: a host address, or the word of a slot (`AgnModel.explained`)."""
        self.fx = fx
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if fx < 0:
                self.fx = lent_address(fx, n * self.k)
                self.fx_there = True

    def rows(mut self, r0: Int, rows: Int) raises -> Int:
        return self.slots.word(self.x + 4 * r0 * self.d, rows * self.d, self.x_there)

    def outputs(mut self, r0: Int, rows: Int) raises -> Int:
        return self.slots.word(self.fx + 4 * r0 * self.k, rows * self.k, self.fx_there)

    def values(mut self, r0: Int, rows: Int) raises -> Int:
        return self.slots.word(self.phi + 8 * r0 * self.d * self.k, 2 * rows * self.d * self.k, self.phi_there)


def agn_expected_run(glue: EntryRef, y: Int, nb: Int, k: Int, logit: Bool, ev: Int) raises:
    """The explainer's expected value: ev (float64 k) = the background mean of the model outputs y (float32
    nb x k), then (KernelExplainer, link 'logit') the link: shap's `expected_value = link(fnull)`."""
    _ = xt_block_mean(glue, y, ev, 1, nb, k)
    if logit:
        _ = xt_logit(glue, ev, k)


struct _KshapSchedule(Movable):
    """`x_trees_kshap_schedule` for M features and the resolved sample count, and its words."""
    var size_off: List[Int64]
    var size_w: List[Float64]
    var cdf: List[Float64]
    var m: Int
    var nfixed: Int
    var nfull: Int
    var npaired: Int
    var L: Int
    var wbits: Int

    def __init__(out self, glue: EntryRef, M: Int, ns: Int) raises:
        var h = max(1, M // 2)
        self.size_off = List[Int64](length=h + 1, fill=Int64(0))
        self.size_w = List[Float64](length=h, fill=0.0)
        self.cdf = List[Float64](length=h, fill=0.0)
        var sched = List[Int64](length=6, fill=Int64(0))
        if M > 1:
            _ = xt_kshap_schedule(glue, Int(self.size_off.unsafe_ptr()), Int(self.size_w.unsafe_ptr()),
                                  Int(self.cdf.unsafe_ptr()), Int(sched.unsafe_ptr()), M, max(ns, 0))
        self.m = Int(sched[0])
        self.nfixed = Int(sched[1])
        self.nfull = Int(sched[2])
        self.npaired = Int(sched[3])
        self.L = Int(sched[4])
        self.wbits = Int(sched[5])

    def so(self) -> Int:
        return Int(self.size_off.unsafe_ptr())

    def sw(self) -> Int:
        return Int(self.size_w.unsafe_ptr())

    def cd(self) -> Int:
        return Int(self.cdf.unsafe_ptr())

    def synth_words(self, rows: Int, nb: Int, d: Int, r0: Int, seed: Int) -> List[Int]:
        var p: List[Int] = [rows, nb, d, self.nfixed, self.m, self.nfull, self.L, self.npaired, r0, seed, self.wbits]
        return p^

    def solve_words(self, rows: Int, r0: Int, link: Int, req: AgnRequest) -> List[Int]:
        var p: List[Int] = [rows, req.nb, req.d, self.nfixed, self.m, self.nfull, self.L, self.npaired, r0, req.seed,
                            self.wbits, req.k, link, req.l1_mode, req.l1_limit, req.l1_word]
        return p^


def _join(failed: List[Int], messages: List[String]) raises:
    for w in range(len(failed)):  # driver-loop: over the workers, after the join
        if failed[w] != 0:
            raise Error(messages[w])


#: One synthetic word's scalar operations (core/host_predict_threads.mojo's unit): written, then read by the model on
#: its row (an ensemble of trees reads a row some hundreds of times over a few tens of words; a linear or a kernel
#: model's row costs less or more by its own size, which the evaluator does not say).
comptime _AGN_WORD_WORK = 32


def _plan_workers(n: Int, per_row: Int, available: Int) -> Tuple[Int, Int]:
    """(workers, rows per task) for a parallel chunk loop: at most `available` workers, never more than one chunk
    budget of synthetic words in flight across them (each task holds rows * per_row words), at least one row per
    task. A worker count moves no bit."""
    var w = min(available, max(1, AGN_BUDGET // max(1, per_row)))
    w = max(1, min(w, n))
    var rows = max(1, min((n + w - 1) // w, AGN_BUDGET // max(1, w * per_row)))
    var tasks = (n + rows - 1) // rows
    return (max(1, min(w, tasks)), rows)


def agn_kernel_values_run[M: AgnModel](glue: EntryRef, req: AgnRequest, ns: Int, fnull: Int, logit: Bool,
                                       linear_wb: Int, linear_link: Int, mut model: M) raises:
    """KernelExplainer values of `req.n > 0` rows into req.phi. `ns`: the requested sample count ('auto' already
    resolved to 2 M + 2048), capped at 2^M - 2 for M <= 30 as shap does; `fnull` float64 k (linked); `logit`: the
    link meets every background mean and the model on the rows before the solve. `linear_wb` (nonzero, lane
    vdf-explain): MOJOLEARN_IDN_PSHAP_RESIDENT's [w | b] float32 block (`req.fits` rows; an address or a slot's word) of
    one of this library's linear models, its cell `linear_link` and head `req.head`: masks, synthetic rows, the linear
    model on them and on the
    explained rows, means and the solve on the device; the evaluator is not called (`agn_permutation_values_run`'s
    resident linear route, for KernelExplainer)."""
    var n = req.n
    var d = req.d
    var k = req.k
    var nb = req.nb
    var Mf = d
    var nsc = ns
    if Mf <= 30:
        nsc = min(nsc, (1 << Mf) - 2)
    var sc = _KshapSchedule(glue, Mf, nsc)
    var m = sc.m
    var link = 1 if logit else 0
    var at = _Places(req)
    if linear_wb != 0 and not req.device_forest():
        # The resident linear block: nothing crosses per chunk but the chunk's rows and phi, so the chunk budget
        # is the device's (AGN_BUDGET_RESIDENT, the permutation route's memory bound). A chunk size moves no bit:
        # every row's masks are drawn from (seed, row) and every row is solved on its own.
        var Rl = req.linear_rows(m * nb)
        var r0 = 0
        while r0 < n:  # driver-loop: over coalition batches (one glue call per row chunk)
            var rows = min(Rl, n - r0)
            var p = sc.solve_words(rows, r0, link, req)
            p.append(linear_link)
            p.append(req.fits)
            p.append(req.head)
            p.append(req.table_n)
            _ = xt_kshap_solve_linear(glue, at.rows(r0, rows), req.bg, linear_wb, fnull, sc.so(), sc.sw(), sc.cd(),
                                      at.values(r0, rows), req.table, p)
            r0 += rows
        _ = sc^
        _ = len(at.slots.ids)  # (read by the runs above)
        return
    var fx = model.explained()   # the explained rows, one model call (the device forest route needs only this)
    at.own(fx, n)
    var R = _chunk(m * nb * d, n)
    var bits = req.switches
    if m > 0 and req.fast and (bits & AGN_SW_KSHAP_FAST_BATCH) != 0 and not req.device_forest():
        # MOJOLEARN_KSHAP_FAST_BATCH: one host buffer for every chunk's synthetic rows, each chunk's linked
        # background means into one float64 (n, m, k) block, then the solve over as many rows per call as the
        # budget holds (the same words as the per-chunk solve).
        var ey = List[Float64](length=n * m * k, fill=0.0)
        var e0 = Int(ey.unsafe_ptr())
        var r0 = 0
        while r0 < n:  # driver-loop: one glue call per row chunk
            var rows = min(R, n - r0)
            var syn = model.synthetic(rows * m * nb * d, True)
            _ = xt_kshap_synth(glue, at.rows(r0, rows), req.bg, sc.so(), sc.sw(), sc.cd(), syn,
                               sc.synth_words(rows, nb, d, r0, req.seed))
            var out = model.rows(rows * m * nb)
            var means: List[Int] = [rows, nb, m, k, link]
            _ = xt_kshap_means(glue, out, e0 + 8 * r0 * m * k, means)
            r0 += rows
        var S = _chunk(m * d, n)
        var s0 = 0
        while s0 < n:  # driver-loop: solve-batch loop (one glue call per batch)
            var rows = min(S, n - s0)
            _ = xt_kshap_solve_ey(glue, e0 + 8 * s0 * m * k, at.outputs(s0, rows), fnull, sc.so(), sc.sw(), sc.cd(),
                                  at.values(s0, rows), sc.solve_words(rows, s0, link, req))
            s0 += rows
        _ = ey^
    elif req.device_forest():
        # The forest on the device: masks -> model -> means -> solve per chunk, nothing crossing but the
        # chunk's rows and phi.
        _ = xt_agn_model_load(glue, req.forest, req.bg, req.forest_words)
        try:
            var r0 = 0
            while r0 < n:  # driver-loop: one glue call per row chunk
                var rows = min(R, n - r0)
                _ = xt_kshap_solve_model(glue, at.rows(r0, rows), at.outputs(r0, rows), fnull, sc.so(), sc.sw(),
                                         sc.cd(), at.values(r0, rows),
                                         sc.solve_words(rows, r0, link, req))
                r0 += rows
        finally:
            _ = xt_agn_model_release(glue)
    elif m > 0 and req.host and model.workers() > 1 and n > 1:
        # The CPU column, a member safe on parallel workers: the chunks across the allocation's cores.
        var per_row = m * nb * d
        var plan = _plan_workers(n, per_row, model.workers())
        var W = plan[0]
        var Rp = plan[1]
        var tasks = (n + Rp - 1) // Rp
        var failed = List[Int](length=W, fill=0)
        var messages = List[String](length=W, fill=String(""))
        var fp = failed.unsafe_ptr()
        var mp = messages.unsafe_ptr()
        var x0 = req.x
        var bg0 = req.bg
        var p0 = req.phi
        var seed = req.seed
        var so = sc.so()
        var sw = sc.sw()
        var cd = sc.cd()
        var nfixed = sc.nfixed
        var nfull = sc.nfull
        var L = sc.L
        var npaired = sc.npaired
        var wbits = sc.wbits
        var l1_mode = req.l1_mode
        var l1_limit = req.l1_limit
        var l1_word = req.l1_word

        def task(w: Int) {imm fp, imm mp, imm model, imm glue, imm x0, imm bg0, imm p0, imm seed, imm so, imm sw,
                          imm cd, imm nfixed, imm nfull, imm L, imm npaired, imm wbits, imm l1_mode, imm l1_limit,
                          imm l1_word, imm fx, imm fnull, imm n,
                          imm d, imm k, imm nb, imm m, imm link, imm Rp, imm tasks, imm W}:
            try:
                var mine = model.worker()
                var t = w
                while t < tasks:  # driver-loop: this worker's chunks (round robin)
                    var r0 = t * Rp
                    var rows = min(Rp, n - r0)
                    var syn = mine.synthetic(rows * m * nb * d, False)
                    var sp: List[Int] = [rows, nb, d, nfixed, m, nfull, L, npaired, r0, seed, wbits]
                    _ = xt_kshap_synth(glue, x0 + 4 * r0 * d, bg0, so, sw, cd, syn, sp)
                    var out = mine.rows(rows * m * nb)
                    var vp: List[Int] = [rows, nb, d, nfixed, m, nfull, L, npaired, r0, seed, wbits, k, link, l1_mode,
                                         l1_limit, l1_word]
                    _ = xt_kshap_solve(glue, out, fx + 4 * r0 * k, fnull, so, sw, cd, p0 + 8 * r0 * d * k, vp)
                    t += W
                _ = mine^
            except problem:
                mp[unsafe_offset=w] = String(problem)
                fp.unsafe_store(w, 1)

        host_parallelize(task, W, _AGN_WORD_WORK * n * per_row)
        _join(failed, messages)
        _ = failed^
        _ = messages^
    else:
        var reuse = (bits & AGN_SW_IDN_SYN_POOL) != 0   # the pooled device synthetic buffer (GPU glue)
        try:
            var r0 = 0
            while r0 < n:  # driver-loop: one glue call per row chunk
                var rows = min(R, n - r0)
                var y_addr = 0
                if m > 0:
                    # Unfilled (fb-infer/C, 2026-11-17): x_trees_kshap_synth writes every cell.
                    var syn = model.synthetic(rows * m * nb * d, False)
                    _ = xt_kshap_synth(glue, at.rows(r0, rows), req.bg, sc.so(), sc.sw(), sc.cd(), syn,
                                       sc.synth_words(rows, nb, d, r0, req.seed))
                    y_addr = model.rows(rows * m * nb)
                _ = xt_kshap_solve(glue, y_addr, at.outputs(r0, rows), fnull, sc.so(), sc.sw(), sc.cd(),
                                   at.values(r0, rows), sc.solve_words(rows, r0, link, req))
                r0 += rows
        finally:
            if reuse:
                _ = xt_agn_pool_release(glue)   # the pooled device buffer does not outlive the explanation
    _ = sc^
    _ = len(at.slots.ids)  # (read by the runs above)


def agn_permutation_values_run[M: AgnModel](glue: EntryRef, req: AgnRequest, npm: Int, linear_wb: Int,
                                            linear_link: Int, mut model: M) raises:
    """PermutationExplainer values of `req.n > 0` rows into req.phi with `npm >= 1` permutations per row.
    `linear_wb` (nonzero), `linear_link`: MOJOLEARN_IDN_PSHAP_RESIDENT, the linear model as `agn_kernel_values_run`
    takes it: synthetic rows, the linear model, means and marginals on the device; the evaluator is not called."""
    var n = req.n
    var d = req.d
    var k = req.k
    var nb = req.nb
    var mm = npm * (2 * d + 1)
    var R = _chunk(mm * nb * d, n)
    var at = _Places(req)
    if req.device_forest():
        # The forest on the device: permutations -> model -> means -> marginals per chunk.
        _ = xt_agn_model_load(glue, req.forest, req.bg, req.forest_words)
        try:
            var r0 = 0
            while r0 < n:  # driver-loop: one glue call per row chunk
                var rows = min(R, n - r0)
                var p: List[Int] = [rows, nb, d, npm, r0, req.seed, k]
                _ = xt_pshap_values_model(glue, at.rows(r0, rows), at.values(r0, rows), p)
                r0 += rows
        finally:
            _ = xt_agn_model_release(glue)
        _ = len(at.slots.ids)  # (read by the runs above)
        return
    if linear_wb != 0:
        var Rl = req.linear_rows(mm * nb)
        var r0 = 0
        while r0 < n:  # driver-loop: one glue call per row chunk
            var rows = min(Rl, n - r0)
            var p: List[Int] = [rows, nb, d, npm, r0, req.seed, k, linear_link, req.fits, req.head, req.table_n]
            _ = xt_pshap_values_linear(glue, at.rows(r0, rows), req.bg, linear_wb, at.values(r0, rows), req.table, p)
            r0 += rows
        _ = len(at.slots.ids)  # (read by the runs above)
        return
    var bits = req.switches
    var idn_pool = (bits & AGN_SW_IDN_SYN_POOL) != 0
    if req.fast and (bits & AGN_SW_PSHAP_DELTA) != 0 and not req.together:
        # MOJOLEARN_PSHAP_DELTA: per chunk, the device builds only the synthetic rows that differ from their
        # previous coalition's into the front of one reused buffer (their count into `tot`), the model runs on
        # that prefix, and the device expands the outputs back to every (coalition, background row). Three Int64
        # words per (coalition, background row): bound them as if d were at least 16.
        var Rd = min(R, _chunk(mm * nb * max(d, 16), n))
        var tot = List[Int64](length=1, fill=Int64(0))
        var t0 = Int(tot.unsafe_ptr())
        var syn = model.synthetic(Rd * mm * nb * d, True)
        var r0 = 0
        while r0 < n:  # driver-loop: one model call per row chunk
            var rows = min(Rd, n - r0)
            var sp: List[Int] = [rows, nb, d, npm, r0, req.seed]
            var x_at = at.rows(r0, rows)  # (one word for the two programs: the second finds the first's work by it)
            _ = xt_pshap_dsynth(glue, x_at, req.bg, syn, t0, sp)
            var nv = Int(_I64(unsafe_from_address=t0)[unsafe_offset=0])
            if nv < 0 or nv > rows * mm * nb:
                raise Error("RuntimeError: x_trees_pshap_dsynth returned an invalid row count")
            # The model on the first nv rows of the buffer (read in place).
            var out = model.rows(nv)
            var vp: List[Int] = [rows, nb, d, npm, r0, req.seed, k]
            _ = xt_pshap_dvalues(glue, x_at, req.bg, out, at.values(r0, rows), t0, vp)
            r0 += rows
        _ = tot^
        _ = len(at.slots.ids)  # (read by the runs above)
        return
    if req.host and model.workers() > 1 and n > 1:
        # The CPU column, a member safe on parallel workers: the chunks across the allocation's cores.
        var per_row = mm * nb * d
        var plan = _plan_workers(n, per_row, model.workers())
        var W = plan[0]
        var Rp = plan[1]
        var tasks = (n + Rp - 1) // Rp
        var failed = List[Int](length=W, fill=0)
        var messages = List[String](length=W, fill=String(""))
        var fp = failed.unsafe_ptr()
        var mp = messages.unsafe_ptr()
        var x0 = req.x
        var bg0 = req.bg
        var p0 = req.phi
        var seed = req.seed

        def task(w: Int) {imm fp, imm mp, imm model, imm glue, imm x0, imm bg0, imm p0, imm seed, imm n, imm d,
                          imm k, imm nb, imm npm, imm mm, imm Rp, imm tasks, imm W}:
            try:
                var mine = model.worker()
                var t = w
                while t < tasks:  # driver-loop: this worker's chunks (round robin)
                    var r0 = t * Rp
                    var rows = min(Rp, n - r0)
                    var syn = mine.synthetic(rows * mm * nb * d, True)
                    var sp: List[Int] = [rows, nb, d, npm, r0, seed]
                    _ = xt_pshap_synth(glue, x0 + 4 * r0 * d, bg0, syn, sp)
                    var out = mine.rows(rows * mm * nb)
                    var vp: List[Int] = [rows, nb, d, npm, r0, seed, k]
                    _ = xt_pshap_values(glue, out, p0 + 8 * r0 * d * k, vp)
                    t += W
                _ = mine^
            except problem:
                mp[unsafe_offset=w] = String(problem)
                fp.unsafe_store(w, 1)

        host_parallelize(task, W, _AGN_WORD_WORK * n * per_row)
        _join(failed, messages)
        _ = failed^
        _ = messages^
        return
    try:
        var r0 = 0
        while r0 < n:  # driver-loop: one model call per row chunk
            var rows = min(R, n - r0)
            var syn = model.synthetic(rows * mm * nb * d, True)
            var sp: List[Int] = [rows, nb, d, npm, r0, req.seed]
            _ = xt_pshap_synth(glue, at.rows(r0, rows), req.bg, syn, sp)
            var out = model.rows(rows * mm * nb)
            var vp: List[Int] = [rows, nb, d, npm, r0, req.seed, k]
            _ = xt_pshap_values(glue, out, at.values(r0, rows), vp)
            r0 += rows
    finally:
        if idn_pool:
            _ = xt_agn_pool_release(glue)   # the pooled device buffer does not outlive the explanation
    _ = len(at.slots.ids)  # (read by the runs above)
