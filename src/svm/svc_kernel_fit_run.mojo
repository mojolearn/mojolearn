# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the kernel SVC's fit: the gamma, the per-row bounds, the binary
machine or the one-vs-one machines with scikit-learn's multiclass layout,
and libsvm's Platt cross-validation, as typed drivers over the SVM binding's
entry tables (core/svc_native_api.mojo SvcDrivers). No Python: the caller
(bindings/svc_kernel_native_door.mojo) releases the GIL around each run and
holds the owners of every address in the plan. Every launch is the one the
door always made, with the same operands in the same order.

The pair loop and the fold loop are serial by nature: each step launches on
the one device and the next reads what it wrote (a pair's rows, a fold's
held rows, the fold decisions). The independent units inside a launch (rows,
kernel cells) are parallel in the binding's owners.

Scratch is Mojo-owned and reused across the solves of one pair (the entries
read and write only the prefixes they report), so the worst-case buffers are
allocated once per pair, not once per solve and fold."""
from std.math import nan
from std.memory import unsafe_memcpy
from svm.impl.nu_rule import nu_fold_undefined
from svm.svc_native_api import SvcDrivers, SvcFitRequest, SvcQueryRequest
from svm.svm_there_api import SvmThere  # lane w1090f: a fit whose y and bounds lie in device slots
from kernel_methods.scale_gamma_exact import scale_gamma_from_limbs
from svm.operation_metadata import SvcOperationSettings
from svm.svc_kernel_native_run import SVC_KERNEL_PRECOMPUTED, SVC_GLUE_GATHER
from core.entry_table import EntryRef, entry_ref_unresolved
from core.prep_entry_table import xp_transport_call
from core.fold_x_device import fold_x_slot, fold_x_word
from core.host_parallel import host_parallelize, host_widen_index_i64
from core.transport_abi import XP_DEV_TAKE_ROWS, XP_DEV_FREE, XP_DEV_CREATE
from core.member_device_io import MemberHandoff
from core.member_predict_dst import MemberLeft

# `svc_pair_epilogue`'s row-glue modes (svm/impl/svc_rows.mojo GLUE_*).
comptime SVC_GLUE_SELECT = 7
comptime SVC_GLUE_C_ROWS = 8
comptime SVC_GLUE_FOLD = 9
comptime SVC_GLUE_FOLD_FINISH = 10
# `_scale_gamma`: the limb words.
comptime SVC_SCALE_GAMMA_SLOTS = 28
comptime SVC_GAMMA_VALUE = 0
comptime SVC_GAMMA_AUTO = 1
comptime SVC_GAMMA_SCALE = 2
comptime SVC_PLATT_FOLDS = 5


def _f32(values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) else 0


def _i32(values: List[Int32]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) else 0


def _f64(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) else 0


def _round_f32(value: Float64) -> Float64:
    return Float64(Float32(value))


def svc_gamma_run(drivers: SvcDrivers, kind: Int, value: Float64, x: Int, cells: Int, cols: Int) raises -> Float64:
    """`SVC._resolve_gamma` on host words: 'auto' 1 / n_cols; 'scale' the
    exact variance's once-rounded reciprocal (the binding's limbs, then
    core/scale_gamma_exact.mojo); else the float."""
    if kind == SVC_GAMMA_AUTO:
        return 1.0 / Float64(cols)
    if kind == SVC_GAMMA_SCALE:
        var limbs = List[Int64](length=SVC_SCALE_GAMMA_SLOTS, fill=Int64(0))
        _ = drivers.scale_gamma_limbs(x, cells, Int(limbs.unsafe_ptr()))
        return scale_gamma_from_limbs(limbs, cells, cols)
    return value


def svc_bounds_run(drivers: SvcDrivers, rows: Int, sample_weights: Int, codes: Int, class_weights: Int,
                   classes: Int, c: Float64, dst: Int) raises:
    """`_svm_impl._c_rows`: the per-row bounds C * class_weight[y_i] *
    sample_weight_i as float32 at `dst` (an absent factor, address 0, is 1)."""
    if rows > 0:
        _ = drivers.epilogue(SVC_GLUE_C_ROWS, sample_weights, codes if class_weights != 0 else 0, class_weights, dst,
                             rows, classes if class_weights != 0 else 0, 0, 0, c)


def _gather(drivers: SvcDrivers, x: Int, rows: Int, cols: Int, row_index: Int, out_rows: Int, col_index: Int,
            out_cols: Int, dst: Int) raises:
    """`x[rows][:, cols]` (an absent index list, address 0, keeps that axis
    whole), an exact copy, gathered in the binding."""
    if out_rows > 0 and out_cols > 0:
        _ = drivers.epilogue(SVC_GLUE_GATHER, x, row_index, col_index, dst, rows, cols, out_rows, out_cols)


def _take_word(plan: SvcFitPlan, rows_i32: Int, count: Int, mut taken: List[Int]) raises -> Int:
    """THE FOLD X WORD (lane vdf-scope-linear3) of the rows `rows_i32`
    (int32 row numbers of X, `count` of them) of the fold slot `plan.x`
    names: taken ON THE DEVICE into a fresh slot of `plan.fold_store` (the
    same bytes in the same order as `_gather`; only the index words cross
    the bus, widened across the host's cores). The slot id goes on `taken`
    (`_free_taken` frees it after the entry that read it returned)."""
    var wide = List[Int64](unsafe_uninit_length=max(count, 1))
    host_widen_index_i64(rows_i32, Int(wide.unsafe_ptr()), count)
    var source: List[Int] = [Int(wide.unsafe_ptr())]
    var counts: List[Int] = [fold_x_slot(plan.x), plan.cols, count]
    var slot = xp_transport_call(plan.fold_store, XP_DEV_TAKE_ROWS, source, counts)
    _ = wide^  # keep alive: the take read it through its address
    taken.append(slot)
    return fold_x_word(slot)


def _slot_word(plan: SvcFitPlan, words: Int, mut held: List[MemberLeft]) raises -> Int:
    """The word of a fresh slot of `words` words, `held`'s (lane w1090f: an array of a row's length that a fit in device
    slots makes; once a fit)."""
    var slot = MemberHandoff()
    slot.store = plan.fold_store
    slot.rows = words
    slot.cols = 1
    slot.slot = xp_transport_call(plan.fold_store, XP_DEV_CREATE, List[Int](), [max(words, 1)])
    var word = fold_x_word(slot.slot)
    held.append(MemberLeft(slot^))
    return word


def _take_there(drivers: SvcDrivers, plan: SvcFitPlan, index: Int, first: Int, count: Int,
                mut taken: List[Int]) raises -> Int:
    """`_take_word` by row numbers that lie in a slot (lane w1090f): the rows of X at its words [first, first + count),
    nothing crossing the bus."""
    var slot = xp_transport_call(plan.fold_store, XP_DEV_CREATE, List[Int](), [max(count * plan.cols, 1)])
    try:
        SvmThere(drivers.device).take(plan.x, plan.rows, plan.cols, index, first, count, fold_x_word(slot))
    except error:
        _ = xp_transport_call(plan.fold_store, XP_DEV_FREE, List[Int](), [slot])
        raise error^
    taken.append(slot)
    return fold_x_word(slot)


def _columns_there(drivers: SvcDrivers, plan: SvcFitPlan, src: Int, rows: Int, cols: Int, columns: Int, width: Int,
                   mut taken: List[Int]) raises -> Int:
    """The word of a fresh slot of `src`'s columns `columns` (int32, `width` of them, host words or a slot's), of the
    rows x cols slot `src` names: gathered on the device."""
    var slot = xp_transport_call(plan.fold_store, XP_DEV_CREATE, List[Int](), [max(rows * width, 1)])
    try:
        _gather(drivers, src, rows, cols, 0, rows, columns, width, fold_x_word(slot))
    except error:
        _ = xp_transport_call(plan.fold_store, XP_DEV_FREE, List[Int](), [slot])
        raise error^
    taken.append(slot)
    return fold_x_word(slot)


def _kernel_there[THERE: Bool](drivers: SvcDrivers, plan: SvcFitPlan, index: Int, first: Int, count: Int, columns: Int,
                               width: Int, mut taken: List[Int]) raises -> Int:
    """kernel='precomputed' with its matrix in a slot: the word of a fresh slot of its rows `index`[first, first + count)
    and its columns `columns`[0, width), row numbers of host words or (`THERE`) of a slot. One gather of the block (no slot
    of the whole rows between); no cell comes home."""
    var slot = xp_transport_call(plan.fold_store, XP_DEV_CREATE, List[Int](), [max(count * width, 1)])
    try:
        comptime if THERE:
            SvmThere(drivers.device).take(plan.x, plan.rows, width, index, first, count, fold_x_word(slot), columns)
        else:
            _gather(drivers, plan.x, plan.rows, plan.cols, index + 4 * first, count, columns, width, fold_x_word(slot))
    except error:
        _ = xp_transport_call(plan.fold_store, XP_DEV_FREE, List[Int](), [slot])
        raise error^
    taken.append(slot)
    return fold_x_word(slot)


def _free_taken(plan: SvcFitPlan, mut taken: List[Int]) raises:
    """Free every slot `_take_word` put on `taken` (the entries synchronized)."""
    while len(taken) > 0:  # driver-loop: over this step's taken slots (at most two, three of a given kernel's)
        var ids: List[Int] = [taken.pop()]
        _ = xp_transport_call(plan.fold_store, XP_DEV_FREE, List[Int](), ids)


def _rows_of_x(drivers: SvcDrivers, plan: SvcFitPlan, rows_i32: Int, count: Int, dst: List[Float32],
               mut taken: List[Int]) raises -> Int:
    """The rows `rows_i32` of a computed-kernel X as the address an entry
    reads: the host gather into `dst` (host X), or a device take of a fold
    slot (`_take_word`; `dst` is then not written)."""
    if plan.x < 0 and count > 0:
        return _take_word(plan, rows_i32, count, taken)
    _gather(drivers, plan.x, plan.rows, plan.cols, rows_i32, count, 0, plan.cols, _f32(dst))
    return _f32(dst)


struct SvcSolveScratch(Movable):
    """The worst-case buffers of one binary solve (`rows` x `cols`): duals,
    support indices, support rows and the info words."""
    var dual: List[Float32]
    var support: List[Int32]
    var vectors: List[Float32]
    var info: List[Float64]

    def __init__(out self, rows: Int, cols: Int):
        self.dual = List[Float32](length=max(rows, 1), fill=Float32(0))
        self.support = List[Int32](length=max(rows, 1), fill=Int32(0))
        self.vectors = List[Float32](length=max(rows * cols, 1), fill=Float32(0))
        self.info = List[Float64](length=8, fill=0.0)


def _solve[THERE: Bool](drivers: SvcDrivers, settings: SvcOperationSettings, x: Int, rows: Int, cols: Int, labels: Int,
                        bounds: Int, scratch: SvcSolveScratch) raises -> Int:
    """ONE binary C-SVC (or, `settings.nu`, nu-SVC) solve in the short form (host words, a flagged X
    refused by the entry). Returns n_support; the model is in `scratch`."""
    comptime if THERE:
        # (lane w1090f) x, the labels and the bounds in slots; X's own words as the short form refuses them
        var count = SvmThere(drivers.device).fit(SvcFitRequest(x, labels, _f32(scratch.dual), _i32(scratch.support),
            _f32(scratch.vectors), _f64(scratch.info), bounds, rows, cols, settings.kernel, settings.max_iter,
            settings.nochange_steps, settings.degree, False, True, settings.gamma, settings.c, settings.tol,
            settings.coef0, settings.nu))
        if scratch.info[5] != 0.0:
            raise Error("Input X contains NaN or infinity (SVC).")
        return count
    return drivers.fit(SvcFitRequest(x, labels, _f32(scratch.dual), _i32(scratch.support), _f32(scratch.vectors),
        _f64(scratch.info), bounds, rows, cols, settings.kernel, settings.max_iter, settings.nochange_steps,
        settings.degree, False, False, settings.gamma, settings.c, settings.tol, settings.coef0,
        settings.nu))


def _solve_fold[THERE: Bool](drivers: SvcDrivers, settings: SvcOperationSettings, x: Int, rows: Int, cols: Int,
                             labels: Int, bounds: Int, scratch: SvcSolveScratch) raises -> Int:
    """`_solve` of one of Platt's folds; -1 for a nu fold that has no finite machine (`nu_fold_undefined`), which
    libsvm does not refuse there."""
    try:
        return _solve[THERE](drivers, settings, x, rows, cols, labels, bounds, scratch)
    except error:
        if settings.nu == 0.0 or not nu_fold_undefined(String(error)):
            raise error^
    return -1


struct SvcPairFit(Copyable, Movable):
    """One fitted pair machine (class i against class j, j the solver's +1):
    its duals, its support rows (of the pair's rows; of the WHOLE kernel
    matrix for kernel='precomputed') and its support in X's row numbers."""
    var i: Int
    var j: Int
    var supports: Int
    var vector_cols: Int
    var dual: List[Float32]
    var vectors: List[Float32]
    var support: List[Int32]
    var bias: Float64
    var n_iter: Int

    def __init__(out self, i: Int, j: Int, supports: Int, vector_cols: Int, var dual: List[Float32],
                 var vectors: List[Float32], var support: List[Int32], bias: Float64, n_iter: Int):
        self.i = i
        self.j = j
        self.supports = supports
        self.vector_cols = vector_cols
        self.dual = dual^
        self.vectors = vectors^
        self.support = support^
        self.bias = bias
        self.n_iter = n_iter


struct SvcFitPlan(Movable):
    """One `SVC.fit`. X is the float32 host words at `x` (`rows` x `cols`),
    or, in the device form (`device_form`: one binary machine on a computed
    kernel), the host words the entry stages on the device or the slot a
    negative `x` names (`fold_store`), with `scale_gamma` resolved
    there. `labels`: the binary machine's float32 labels; `codes`: the int32
    class code of every row (the pairs and Platt read them). The bounds'
    operands are 0 when that factor is absent (`weighted`: any present).
    `seed`: the key of probability's fold shuffle."""
    var settings: SvcOperationSettings
    var x: Int
    var rows: Int
    var cols: Int
    var cells: Int
    var device_form: Bool
    var scale_gamma: Bool
    var gamma_kind: Int
    var gamma: Float64
    var classes: Int
    var labels: Int
    var codes: Int
    var weighted: Bool
    var sample_weights: Int
    var class_weights: Int
    var probability: Bool
    var seed: UInt64
    #: THE FOLD X WORD's store (lane vdf-scope-linear3): with `x` a fold
    #: word (negative, core/fold_x_device.mojo; a 'precomputed' kernel's
    #: matrix too, whose rows and columns are both taken there) the caller
    #: sets the x_prep family store holding its slot, and every row
    #: selection of X below is a take on the device (`_take_word`).
    var fold_store: EntryRef
    #: THE FIT'S y AND BOUNDS IN SLOTS (lane w1090f; read by the runs with
    #: THERE alone, whose `x` is a fold word). `labels` and `codes` are then
    #: slots' words, and `bounds` the slot's word of the whole fit's bounds,
    #: made and tested by the caller (0: unweighted).
    var bounds: Int

    def __init__(out self, settings: SvcOperationSettings):
        self.settings = settings.copy()
        self.x = 0
        self.rows = 0
        self.cols = 0
        self.cells = 0
        self.device_form = False
        self.scale_gamma = False
        self.gamma_kind = SVC_GAMMA_VALUE
        self.gamma = 1.0
        self.classes = 0
        self.labels = 0
        self.codes = 0
        self.weighted = False
        self.sample_weights = 0
        self.class_weights = 0
        self.probability = False
        self.seed = UInt64(0)
        self.fold_store = entry_ref_unresolved()
        self.bounds = 0


struct SvcFitResult(Movable):
    """What the fit produced, Mojo-owned until PACK. `status`: SVC_FIT_OK,
    or SVC_FIT_PAIR_LABELS (the solver's label pair of classes
    (`bad_i`, `bad_j`) was not (0.0, 1.0)). Binary: `solved` and its count.
    One-vs-one: `pairs`, then the layout (`support`, `n_support`,
    `dual_all`, `total` support vectors, `intercept` = -b per pair,
    `n_iter` per pair). Probability: `prob_a`, `prob_b` per pair."""
    var status: Int
    var bad_i: Int
    var bad_j: Int
    var gamma: Float64
    var bounds: List[Float32]
    var solved: SvcSolveScratch
    var supports: Int
    var pairs: List[SvcPairFit]
    var support: List[Int32]
    var n_support: List[Int32]
    var dual_all: List[Float32]
    var total: Int
    var intercept: List[Float32]
    var n_iter: List[Int32]
    var prob_a: List[Float64]
    var prob_b: List[Float64]

    def __init__(out self):
        self.status = SVC_FIT_OK
        self.bad_i = 0
        self.bad_j = 0
        self.gamma = 1.0
        self.bounds = List[Float32]()
        self.solved = SvcSolveScratch(0, 0)
        self.supports = 0
        self.pairs = List[SvcPairFit]()
        self.support = List[Int32]()
        self.n_support = List[Int32]()
        self.dual_all = List[Float32]()
        self.total = 0
        self.intercept = List[Float32]()
        self.n_iter = List[Int32]()
        self.prob_a = List[Float64]()
        self.prob_b = List[Float64]()


comptime SVC_FIT_OK = 0
comptime SVC_FIT_PAIR_LABELS = 1


def _fit_ovo[THERE: Bool](drivers: SvcDrivers, plan: SvcFitPlan, settings: SvcOperationSettings, bounds: Int,
                          mut result: SvcFitResult) raises:
    """`SVC._fit_ovo` and `_set_ovo_native`: one binary machine per class
    pair (i < j, class j the solver's +1), then scikit-learn's multiclass
    layout from `svc_ovo_layout`. `THERE` (lane w1090f): the codes and the
    bounds lie in slots, and so do every pair's rows, labels and bounds;
    chosen once a fit, compiled out of every other."""
    var n = plan.rows
    var k = plan.classes
    var precomputed = settings.kernel == SVC_KERNEL_PRECOMPUTED
    var n_pairs = k * (k - 1) // 2
    result.intercept = List[Float32](length=max(n_pairs, 1), fill=Float32(0))
    result.n_iter = List[Int32](length=max(n_pairs, 1), fill=Int32(0))
    # The pair's row indices, its 0/1 labels and its bounds: their first m entries are the pair's.
    var index = List[Int32](length=max(n, 1) if not THERE else 0, fill=Int32(0))
    var pair_labels = List[Float32](length=max(n, 1) if not THERE else 0, fill=Float32(0))
    var pair_bounds = List[Float32](length=max(n, 1) if not THERE and bounds != 0 else 0, fill=Float32(0))
    var index_at = _i32(index)
    var labels_at = _f32(pair_labels)
    var bounds_at = _f32(pair_bounds)
    var held = List[MemberLeft]()
    comptime if THERE:
        index_at = _slot_word(plan, n, held)
        labels_at = _slot_word(plan, n, held)
        if bounds != 0:
            bounds_at = _slot_word(plan, n, held)
    var total = 0
    var q_no = 0
    for i in range(k):  # driver-loop: over the class pairs (one binary machine each)
        for j in range(i + 1, k):  # driver-loop: over the class pairs (one binary machine each)
            var m = 0
            comptime if THERE:
                m = SvmThere(drivers.device).select(plan.codes, bounds, n, i, j, index_at, labels_at, bounds_at)
            else:
                if n > 0:
                    m = drivers.epilogue(SVC_GLUE_SELECT, plan.codes, bounds, labels_at, index_at, n, i, j, bounds_at)
            # the pair's kernel matrix (its rows AND its columns), or its rows of X
            var sub_cols = m if precomputed else plan.cols
            var on_device = plan.x < 0
            var sub = List[Float32](length=max(m * sub_cols, 1) if not on_device else 1, fill=Float32(0))
            var taken = List[Int]()
            var sub_at = _f32(sub)
            comptime if THERE:
                if precomputed:
                    sub_at = _kernel_there[True](drivers, plan, index_at, 0, m, index_at, m, taken)
                else:
                    sub_at = _take_there(drivers, plan, index_at, 0, m, taken)
            else:
                if precomputed and on_device:
                    sub_at = _kernel_there[False](drivers, plan, index_at, 0, m, index_at, m, taken)
                elif precomputed:
                    _gather(drivers, plan.x, n, plan.cols, index_at, m, index_at, sub_cols, _f32(sub))
                else:
                    sub_at = _rows_of_x(drivers, plan, index_at, m, sub, taken)
            var scratch = SvcSolveScratch(m, sub_cols)
            var n_sv = 0
            try:
                n_sv = _solve[THERE](drivers, settings, sub_at, m, sub_cols, labels_at, bounds_at, scratch)
            finally:
                _free_taken(plan, taken)
            _ = sub^  # keep alive: the call above reads it through an untracked pointer
            if _round_f32(scratch.info[3]) != 0.0 or _round_f32(scratch.info[4]) != 1.0:
                result.status = SVC_FIT_PAIR_LABELS
                result.bad_i = i
                result.bad_j = j
                return
            # the pair's support in X's row numbers, gathered in the binding
            var pair_support = List[Int32](length=n_sv, fill=Int32(0))
            comptime if THERE:
                SvmThere(drivers.device).pick(index_at, m, _i32(scratch.support), n_sv, _i32(pair_support))
            else:
                _gather(drivers, index_at, m, 1, _i32(scratch.support), n_sv, 0, 1, _i32(pair_support))
            var vector_cols = plan.cols if precomputed else sub_cols
            var vectors = List[Float32](length=n_sv * vector_cols, fill=Float32(0))
            if precomputed:
                # the support rows of the WHOLE kernel matrix
                _gather(drivers, plan.x, n, plan.cols, _i32(pair_support), n_sv, 0, plan.cols, _f32(vectors))
            elif n_sv * vector_cols > 0:
                unsafe_memcpy(dest=vectors.unsafe_ptr(), src=scratch.vectors.unsafe_ptr(), count=n_sv * vector_cols)
            var dual = List[Float32](length=n_sv, fill=Float32(0))
            if n_sv > 0:
                unsafe_memcpy(dest=dual.unsafe_ptr(), src=scratch.dual.unsafe_ptr(), count=n_sv)
            var bias = _round_f32(scratch.info[0])
            var iters = Int(scratch.info[2])
            result.intercept[q_no] = Float32(-bias)
            result.n_iter[q_no] = Int32(iters)
            result.pairs.append(SvcPairFit(i, j, n_sv, vector_cols, dual^, vectors^, pair_support^, bias, iters))
            total += n_sv
            q_no += 1
    _ = index^  # read through `index_at`, `labels_at` and `bounds_at` by every pair above
    _ = pair_labels^
    _ = pair_bounds^
    _ = held^
    # `_set_ovo_native`: the support_ order, dual_coef_ cells and n_support_
    var cap = min(n, total)
    result.support = List[Int32](length=max(1, cap), fill=Int32(0))
    result.n_support = List[Int32](length=k, fill=Int32(0))
    result.dual_all = List[Float32](length=max(1, (k - 1) * cap), fill=Float32(0))
    var addresses: List[Int] = [_i32(result.support), _i32(result.n_support), _f32(result.dual_all)]
    var words: List[Int] = [k, n, n_pairs, cap]
    for q in range(len(result.pairs)):  # driver-loop: over the class pairs (their layout descriptors)
        addresses.append(_i32(result.pairs[q].support) if result.pairs[q].supports > 0 else 0)
        addresses.append(_f32(result.pairs[q].dual) if result.pairs[q].supports > 0 else 0)
        words.append(result.pairs[q].i)
        words.append(result.pairs[q].j)
        words.append(result.pairs[q].supports)
    result.total = drivers.ovo_layout(addresses, words)


def _platt[THERE: Bool](drivers: SvcDrivers, plan: SvcFitPlan, settings: SvcOperationSettings, bounds: Int,
                        mut result: SvcFitResult) raises:
    """`SVC._fit_probability`: libsvm's `svm_binary_svc_probability` per
    class pair, five shuffled folds, then `sigmoid_train`: (A, B) per pair.
    `THERE` (lane w1090f), as `_fit_ovo`: the shuffle, the folds' rows,
    labels and bounds and the held-out decisions and their signs are slots
    too; each fold's machine and (A, B) come home."""
    var k = plan.classes
    var n_all = plan.rows
    var precomputed = settings.kernel == SVC_KERNEL_PRECOMPUTED
    var n_pairs = k * (k - 1) // 2
    result.prob_a = List[Float64](length=n_pairs, fill=0.0)
    result.prob_b = List[Float64](length=n_pairs, fill=0.0)
    var index = List[Int32](length=max(n_all, 1) if not THERE else 0, fill=Int32(0))
    var pair_labels = List[Float32](length=max(n_all, 1) if not THERE else 0, fill=Float32(0))
    var index_at = _i32(index)
    var labels_at = _f32(pair_labels)
    # (THERE: this fit's slots, a word a row each and reused by every pair)
    var slots = List[MemberLeft]()
    var perm_there = 0
    var decisions_there = 0
    var rows_there = 0
    var fold_labels_there = 0
    var fold_bounds_there = 0
    var fold_decisions_there = 0
    comptime if THERE:
        index_at = _slot_word(plan, n_all, slots)
        labels_at = _slot_word(plan, n_all, slots)
        perm_there = _slot_word(plan, n_all, slots)
        decisions_there = _slot_word(plan, n_all, slots)
        rows_there = _slot_word(plan, n_all, slots)
        fold_labels_there = _slot_word(plan, n_all, slots)
        fold_decisions_there = _slot_word(plan, n_all, slots)
        if bounds != 0:
            fold_bounds_there = _slot_word(plan, n_all, slots)
    # SplitMix64's golden-ratio increment: the key of pair q's fold shuffle
    # is seed XOR (q * golden mod 2^64).
    var golden: UInt64 = 0x9E3779B97F4A7C15
    var pair_no = 0
    for ci in range(k):  # driver-loop: over the class pairs (one probability fit each)
        for cj in range(ci + 1, k):  # driver-loop: over the class pairs (one probability fit each)
            # the pair's rows in row order; libsvm's +1 is class ci
            var n = 0
            comptime if THERE:
                n = SvmThere(drivers.device).select(plan.codes, 0, n_all, ci, cj, index_at, labels_at, 0)
            else:
                if n_all > 0:
                    n = drivers.epilogue(SVC_GLUE_SELECT, plan.codes, 0, labels_at, index_at, n_all, ci, cj, 0)
            var key = plan.seed ^ (UInt64(pair_no) * golden)
            var perm = List[Int32](length=max(n, 1) if not THERE else 0, fill=Int32(0))
            comptime if THERE:
                SvmThere(drivers.device).order(perm_there, decisions_there, n, Int(key & UInt64(0xFFFFFFFF)),
                                               Int(key >> UInt64(32)))
            else:
                if n > 0:
                    _ = drivers.splitmix(_i32(perm), n, Int(key & UInt64(0xFFFFFFFF)), Int(key >> UInt64(32)))
            # Zeroed per pair: a fold that is skipped leaves its decisions 0 and its constants 0.
            var dec_perm = List[Float32](length=max(n, 1) if not THERE else 0, fill=Float32(0))
            var consts = List[Float32](length=2 * SVC_PLATT_FOLDS, fill=Float32(0))
            # The pair's scratch, reused by its folds (each fold writes what it reads).
            var width = n if precomputed else plan.cols
            var rows_held = List[Int32](length=max(n, 1) if not THERE else 0, fill=Int32(0))
            var fold_labels = List[Float32](length=max(n, 1) if not THERE else 0, fill=Float32(0))
            var fold_bounds = List[Float32](length=max(n, 1) if not THERE and bounds != 0 else 0, fill=Float32(0))
            var on_device = plan.x < 0
            var sub = List[Float32](length=max(n * width, 1) if not on_device else 1, fill=Float32(0))
            var held = List[Float32](length=max(n * width, 1) if not on_device else 1, fill=Float32(0))
            var cross = List[Float32](length=max(n * n, 1) if precomputed and not on_device else 0, fill=Float32(0))
            var scratch = SvcSolveScratch(n, width)
            for f in range(SVC_PLATT_FOLDS):  # small-loop(Platt folds: five per pair)
                var begin = f * n // SVC_PLATT_FOLDS
                var end = (f + 1) * n // SVC_PLATT_FOLDS
                var h = end - begin
                var nt = n - h
                var n_pos = 0
                comptime if THERE:
                    n_pos = SvmThere(drivers.device).fold(index_at, perm_there, labels_at, n, begin, end, rows_there,
                                                          fold_labels_there)
                else:
                    if n > 0:
                        n_pos = drivers.epilogue(SVC_GLUE_FOLD, index_at, _i32(perm), labels_at, _i32(rows_held),
                                                 n, begin, end, _f32(fold_labels))
                var n_neg = nt - n_pos
                if n_pos == 0 or n_neg == 0:
                    consts[2 * f] = Float32(1.0)
                    consts[2 * f + 1] = Float32(0.0) if nt == 0 else (Float32(1.0) if n_pos > 0 else Float32(-1.0))
                    continue
                if h == 0:
                    continue
                var train_rows = _i32(rows_held)
                var held_rows = train_rows + 4 * nt
                var cols = nt if precomputed else plan.cols
                var taken = List[Int]()
                try:
                    var sub_at = _f32(sub)
                    comptime if THERE:
                        if precomputed:
                            sub_at = _kernel_there[True](drivers, plan, rows_there, 0, nt, rows_there, nt, taken)
                        else:
                            sub_at = _take_there(drivers, plan, rows_there, 0, nt, taken)
                        if bounds != 0:
                            SvmThere(drivers.device).take(bounds, n_all, 1, rows_there, 0, nt, fold_bounds_there)
                    else:
                        if precomputed and on_device:
                            sub_at = _kernel_there[False](drivers, plan, train_rows, 0, nt, train_rows, nt, taken)
                        elif precomputed:
                            _gather(drivers, plan.x, n_all, plan.cols, train_rows, nt, train_rows, cols, _f32(sub))
                        else:
                            sub_at = _rows_of_x(drivers, plan, train_rows, nt, sub, taken)
                        if bounds != 0:
                            _gather(drivers, bounds, n_all, 1, train_rows, nt, 0, 1, _f32(fold_bounds))
                    var n_sv = _solve_fold[THERE](drivers, settings, sub_at, nt, cols,
                                                  fold_labels_there if THERE else _f32(fold_labels),
                                                  fold_bounds_there if THERE else _f32(fold_bounds), scratch)
                    if n_sv < 0:
                        # no finite machine: the held rows' decisions are NaN, as libsvm's (the constant is
                        # read in place of what the query below writes)
                        consts[2 * f] = Float32(1.0)
                        consts[2 * f + 1] = nan[DType.float32]()
                        n_sv = 0
                    var query = _f32(held)
                    comptime if THERE:
                        if precomputed:
                            query = _kernel_there[True](drivers, plan, rows_there, nt, h, rows_there, nt, taken)
                        else:
                            query = _take_there(drivers, plan, rows_there, nt, h, taken)
                    else:
                        if precomputed and on_device:
                            query = _kernel_there[False](drivers, plan, held_rows, 0, h, train_rows, nt, taken)
                        elif precomputed:
                            _gather(drivers, plan.x, n_all, plan.cols, held_rows, h, train_rows, cols, _f32(held))
                        else:
                            query = _rows_of_x(drivers, plan, held_rows, h, held, taken)
                    var features = cols
                    var vectors = _f32(scratch.vectors)
                    if precomputed and n_sv > 0:
                        # the held rows' cross-kernel columns at the fold's support vectors
                        if on_device:
                            query = _columns_there(drivers, plan, query, h, nt, _i32(scratch.support), n_sv, taken)
                        else:
                            _gather(drivers, _f32(held), h, nt, 0, h, _i32(scratch.support), n_sv, _f32(cross))
                            query = _f32(cross)
                        features = n_sv
                        vectors = _f32(scratch.dual)
                    # THE FOLD X WORD (lane gs-fix-5). On a fold slot `query` is the negative word of
                    # the held rows' device slot (`_take_word`), which only the device table's resident
                    # entry reads (core/device_query_x.mojo `fold_x_fill`); the shared table's query
                    # reads host words (svm/native_descriptor_dispatch.mojo `read_f32`). Before, the
                    # word went to the shared table: every SVC(probability=True) fit under a row index
                    # on a GPU route read a negative address (SIGSEGV in core::hostptr::read_f32 under
                    # svc_fit_finish_run; the four StackingClassifier proving cases on the L40S,
                    # 2103f25a6c). The fold's fresh machine is uploaded for this call (lease 0), as
                    # the member's fold queries upload theirs.
                    # THERE: always that entry, which leaves the decisions in a slot, a machine with no support
                    # row's bias included (svm/svm_resident_state.mojo `_svm_bias_decide`).
                    var device_query = THERE or (on_device and n_sv > 0)
                    var no_rows = List[Float32]()
                    if not THERE and on_device and n_sv == 0:
                        # No support row: the decision reads no cell of X (the host-list route of
                        # both entries); zero words of the held rows' shape stand for the slot.
                        no_rows = List[Float32](length=max(h * features, 1), fill=Float32(0))
                        query = _f32(no_rows)
                    var flags = List[Int32](length=2, fill=Int32(0))
                    _ = drivers.query(SvcQueryRequest(query, _f32(scratch.dual) if n_sv > 0 else 0,
                        vectors if n_sv > 0 else 0, fold_decisions_there if THERE else _f32(dec_perm) + 4 * begin,
                        _i32(flags) if device_query else 0, h,
                        features, n_sv, settings.kernel, settings.degree, False, 0, 0, device_query,
                        _round_f32(scratch.info[0]), 0.0, 1.0, settings.gamma, settings.cache_mib, settings.coef0))
                    _ = no_rows^  # keep alive: the query above reads it through an untracked pointer
                    if flags[0] != 0 or flags[1] != 0:
                        # the entry's finite / range words of the held rows (the fit tested X before)
                        raise Error("ValueError: Input X contains NaN or infinity (SVC).")
                    comptime if THERE:
                        SvmThere(drivers.device).place(fold_decisions_there, decisions_there, begin, h)
                finally:
                    _free_taken(plan, taken)
            # libsvm's orientation (positive toward class i) and +1/-1
            # labels, back in pair row order, float64
            var decisions = List[Float64](length=max(n, 1) if not THERE else 0, fill=0.0)
            var signs = List[Float64](length=max(n, 1) if not THERE else 0, fill=0.0)
            var ab = List[Float64](length=2, fill=0.0)
            comptime if THERE:
                SvmThere(drivers.device).platt(decisions_there, perm_there, labels_at, _f32(consts), n, _f64(ab))
            else:
                if n > 0:
                    _ = drivers.epilogue(SVC_GLUE_FOLD_FINISH, _f32(dec_perm), _i32(perm), labels_at, _f64(decisions),
                                         n, _f32(consts), _f64(signs), 0)
                _ = drivers.platt(_f64(decisions) if n > 0 else 0, _f64(signs) if n > 0 else 0, _f64(ab), n)
            _ = decisions^  # keep alive: the call above reads it through an untracked pointer
            _ = signs^  # keep alive: the epilogue / platt calls above read it through an untracked pointer
            _ = consts^  # keep alive: the epilogue / platt calls above read it through an untracked pointer
            _ = dec_perm^  # keep alive: the epilogue / platt calls above read it through an untracked pointer
            _ = perm^  # keep alive: the epilogue / platt calls above read it through an untracked pointer
            result.prob_a[pair_no] = ab[0]
            result.prob_b[pair_no] = ab[1]
            pair_no += 1
    _ = index^  # read through `index_at` and `labels_at` by every pair above
    _ = pair_labels^
    _ = slots^


def _solve_there(drivers: SvcDrivers, plan: SvcFitPlan, settings: SvcOperationSettings, mut result: SvcFitResult) raises:
    """`svc_fit_run`'s binary machine on labels and bounds in slots (lane w1090f)."""
    result.supports = SvmThere(drivers.device).fit(SvcFitRequest(plan.x, plan.labels, _f32(result.solved.dual),
        _i32(result.solved.support), _f32(result.solved.vectors), _f64(result.solved.info), plan.bounds, plan.rows,
        plan.cols, settings.kernel, settings.max_iter, settings.nochange_steps, settings.degree,
        plan.scale_gamma, True, settings.gamma, settings.c, settings.tol, settings.coef0, settings.nu))
    if plan.device_form:
        result.gamma = result.solved.info[7]
    elif result.solved.info[5] != 0.0:
        raise Error("Input X contains NaN or infinity (SVC).")  # the short form's refusal


def svc_fit_run[THERE: Bool = False](drivers: SvcDrivers, plan: SvcFitPlan, mut result: SvcFitResult) raises:
    """Gamma, the bounds, then the binary machine (its model stays in
    `result.solved`) or the one-vs-one machines and their layout. A flagged
    device X and the binary label pair are the caller's to check before
    `svc_fit_finish_run`. `THERE` (lane w1090f): the labels or codes and the
    bounds lie in slots (`SvcFitPlan.bounds`), chosen once a fit."""
    var settings = plan.settings.copy()
    result.gamma = plan.gamma
    if not plan.device_form:
        result.gamma = svc_gamma_run(drivers, plan.gamma_kind, plan.gamma, plan.x, plan.cells, plan.cols)
    settings.gamma = result.gamma
    comptime if THERE:
        if plan.classes > 2:
            _fit_ovo[True](drivers, plan, settings, plan.bounds, result)
            return
        result.solved = SvcSolveScratch(plan.rows, plan.cols)
        _solve_there(drivers, plan, settings, result)
        return
    if plan.weighted:
        result.bounds = List[Float32](length=max(plan.rows, 1), fill=Float32(0))
        svc_bounds_run(drivers, plan.rows, plan.sample_weights, plan.codes, plan.class_weights, plan.classes,
                       settings.c, _f32(result.bounds))
    var bounds = _f32(result.bounds) if plan.weighted else 0
    if plan.classes > 2:
        _fit_ovo[False](drivers, plan, settings, bounds, result)
        return
    result.solved = SvcSolveScratch(plan.rows, plan.cols)
    result.supports = drivers.fit(SvcFitRequest(plan.x, plan.labels, _f32(result.solved.dual),
        _i32(result.solved.support), _f32(result.solved.vectors), _f64(result.solved.info), bounds, plan.rows,
        plan.cols, settings.kernel, settings.max_iter, settings.nochange_steps, settings.degree,
        plan.scale_gamma, plan.device_form, settings.gamma, settings.c, settings.tol,
        settings.coef0, settings.nu))
    if plan.device_form:
        # the gamma the entry solved with (gamma='scale' from its device copy)
        result.gamma = result.solved.info[7]


#: Support rows of one copy task of `_support_from_pairs`.
comptime _SV_CHUNK = 4096


def _support_from_pairs(plan: SvcFitPlan, result: SvcFitResult, dst: Int) raises:
    """`support_vectors_` of a one-vs-one fit over a fold slot: row t is the
    X row `result.support[t]`, copied from a pair machine that holds it (every
    support row is some pair's support vector). The row -> (pair, position)
    map is filled one task per pair (two pairs naming one row hold the same
    bytes, so either write is the answer) and the rows are copied in chunks
    across the host's cores: model words, no X read."""
    var cols = plan.cols
    var n = plan.rows
    var pairs = len(result.pairs)
    var counts = List[Int](length=max(pairs, 1), fill=0)
    var supports = List[Int](length=max(pairs, 1), fill=0)
    var vectors = List[Int](length=max(pairs, 1), fill=0)
    for q in range(pairs):  # driver-loop: over the class pairs (their descriptors)
        counts[q] = result.pairs[q].supports
        supports[q] = Int(result.pairs[q].support.unsafe_ptr())
        vectors[q] = Int(result.pairs[q].vectors.unsafe_ptr())
    var pair_of = List[Int32](length=max(n, 1), fill=Int32(-1))
    var pos_of = List[Int32](length=max(n, 1), fill=Int32(-1))
    var pair_at = Int(pair_of.unsafe_ptr())
    var pos_at = Int(pos_of.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())
    var supports_at = Int(supports.unsafe_ptr())
    var vectors_at = Int(vectors.unsafe_ptr())

    def _map(q: Int) {imm pair_at, imm pos_at, imm counts_at, imm supports_at}:
        var po = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pair_at)
        var so = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pos_at)
        var count = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=counts_at)[unsafe_offset=q]
        var sup = MutPointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=supports_at)[unsafe_offset=q])
        for s in range(count):  # the pair's support rows (one task per pair)
            var row = Int(sup[unsafe_offset=s])
            po[unsafe_offset=row] = Int32(q)
            so[unsafe_offset=row] = Int32(s)

    var held = 0
    for q in range(pairs):  # small-loop(the class pairs: their support counts)
        held += counts[q]
    host_parallelize(_map, pairs, 4 * held + 8 * pairs)
    var total = result.total
    var support_at = Int(result.support.unsafe_ptr())
    var tasks = (total + _SV_CHUNK - 1) // _SV_CHUNK
    var missing = List[UInt8](length=max(tasks, 1), fill=UInt8(0))
    var miss_at = Int(missing.unsafe_ptr())

    def _copy(t: Int) {imm pair_at, imm pos_at, imm vectors_at, imm support_at, imm dst, imm cols, imm total,
                       imm miss_at}:
        var po = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pair_at)
        var so = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pos_at)
        var vec = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=vectors_at)
        var sup = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=support_at)
        var out = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * _SV_CHUNK
        var hi = min(total, lo + _SV_CHUNK)
        for u in range(lo, hi):  # the task's support rows (one chunk of the split)
            var row = Int(sup[unsafe_offset=u])
            var q = Int(po[unsafe_offset=row])
            if q < 0:
                MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=miss_at)[unsafe_offset=t] = UInt8(1)
                return
            var src = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=vec[unsafe_offset=q] + 4 * Int(so[unsafe_offset=row]) * cols)
            for c in range(cols):  # small-loop(one support row's words)
                out[unsafe_offset=u * cols + c] = src[unsafe_offset=c]

    host_parallelize(_copy, tasks, total * (2 * cols + 8))
    for t in range(tasks):  # small-loop(one flag per task)
        if missing[t] != UInt8(0):
            raise Error("RuntimeError: mojolearn SVC: a support row is in no pair machine")
    _ = pair_of^
    _ = pos_of^
    _ = counts^
    _ = supports^
    _ = vectors^
    _ = missing^


def svc_fit_finish_run[THERE: Bool = False](drivers: SvcDrivers, plan: SvcFitPlan, support_vectors: Int,
                                            mut result: SvcFitResult) raises:
    """After the caller's checks: the one-vs-one `support_vectors_` (the
    rows of X at `result.support`, gathered into the public array at
    `support_vectors`), then the probability fit."""
    # lane radius-est-1: no public array (0) for a fingerprint-kernel fit, whose support_vectors_ are its
    # fingerprint rows (svm/kernel_svm_member.mojo `_fp_support_rows`);
    # one compare per fit.
    if plan.classes > 2 and result.total > 0 and support_vectors != 0:
        if plan.x < 0:
            # THE FOLD X WORD (lane vdf-scope-linear3): no host X to gather;
            # each support row is the pair machines' own copy of it (the
            # solver's device gather of the same X row: the same bytes).
            _support_from_pairs(plan, result, support_vectors)
        else:
            _gather(drivers, plan.x, plan.rows, plan.cols, _i32(result.support), result.total, 0, plan.cols,
                    support_vectors)
    if plan.probability:
        var settings = plan.settings.copy()
        settings.gamma = result.gamma
        comptime if THERE:
            _platt[True](drivers, plan, settings, plan.bounds, result)
        else:
            _platt[False](drivers, plan, settings, _f32(result.bounds) if plan.weighted else 0, result)
