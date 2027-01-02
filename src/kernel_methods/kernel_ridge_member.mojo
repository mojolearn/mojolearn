# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelRidge as a MEMBER (core/member_abi.mojo, family
`MEMBER_FAMILY_KERNEL_RIDGE`), after core/linear_member.mojo.

One entry, `kernel_ridge_member_v2`, named by the family's route rows
(kernel_methods/member_route_rows_fam2b.mojo). It runs the family's existing
typed RUN (kernel_methods/native_call_run.mojo `KmCall` requests: the
estimator's own door's operations, in its order) over `route.entry`, the
image's kernel methods provider table (both tiers: a `fast` estimator's own
door keeps its list and pointer entries, its member admission takes the
image's table, which runs the same bodies; lane mf-img3).
`route.flags` is the provider's capability word (operation 14): bit 1 =
the pointer fit and the device-resident predict (a GPU image), as the
estimator's door reads it. No kernel is touched.

KIND: 0 KernelRidge (a regressor).

MEMBER_OP_NEW parameters (8 Float64 words, then the values of an alpha array): [0] kernel code (0 linear,
1 poly, 2 rbf, 3 sigmoid, 4 precomputed (lane mf-adm3: X is the kernel
matrix, square at fit, query rows x training rows at predict, handed to the
provider with code 4 as the estimator's own door hands it), 5 laplacian,
6 cosine, 7 chi2, 8 additive_chi2); [1] degree; [2] gamma kind (0 a value,
1 None: 1 / n_features at fit, 1.0 for chi2); [3] gamma (kind 0); [4] coef0;
[5] alpha (one number); [6] the count of an alpha array, one value a target,
its float64 values after the eight words; [7] 1 when alpha is an array. An
array of one repeated value >= 0 is that one number (scikit-learn's
`one_alpha`); any other is one factorization a different value, shared by the
targets that hold it.

VIEWS: X dense row-major host float32 (the caller's; NOT copied: see
LIFETIME). y host float32 rows x targets (targets >= 1). Sample weights
host float64 or float32, one per row. predict writes float32 rows x
targets. Anything else is refused in words (a device-home view, a row or
column index, a nonzero `fit_output`). X, y and the query are tested for
NaN or infinity on the host before the provider call (the estimator's own
UNPACK test: the provider route returns no status word), and the chi2
kernels refuse negative X, as the estimator does. No score is published:
the caller predicts and runs its own metric (as the SVR member).

CALL FLAG (default off): MEMBER_X_TESTED (FIT / PREDICT): the caller's
admission tested X, y and the weights; no host scan here.
REMOVED (audit w1090fa, 2026-12-28): the arms of MEMBER_ENTRY_TESTS (the
Python `fast` door's list form: nine fit addresses with status words, and a
DeviceRows fold of model selection) and of MEMBER_NO_RESIDENT (a predict
over the fitted host words). Nothing in the tree has set either flag since
the Python package's doors went, and the provider's table refused nine
addresses. Code at 5480ae27c5.

LIFETIME (no copy of X at fit): a fitted state reads X_fit_ from the
caller's fit view until its next fit, import or free; the caller keeps that
view alive until then (MEMBER-ABI-V2 "NO COPY OF X AT FIT"). An imported
state owns its X_fit_ words. On a GPU route the first predict uploads
X_fit_ and dual_coef_ once (the provider's resident prepare, the
estimator's own route) and every later predict reads the device copy; the
handle is released before a refit, an import or a free.
A fit whose X lies in a device slot (a hand-off X, or a member fold's; lane
w1090f) copies it there device to device, at the fit: X_fit_ then lies in
the handle alone until a reader of the block asks for its words
(`_rows_home`: one download, kept), and y and the weights are read where
they lie.

FITTED-STATE BLOCKS, in index order (count 3):
 0 `MEMBER_BLOCK_SCALARS` float64 1 x 9 [kernel, degree, gamma (resolved),
   coef0, alpha, rows, features, targets, info];
 1 FAMILY+0 X_fit_ float32 rows x features;
 2 FAMILY+1 dual_coef_ float32 rows x targets.
An import needs all three (DONE on the last).

The fitted state is OWNED here, in a process-wide store of fixed chunks
(the linear member's store): the lock covers only mint, free and lookup.
Serial by nature here: the store's bookkeeping and one provider call per
operation (the provider's kernels are parallel inside); the host tests of
X are row tasks across the cores (core/host_finite_scan.mojo).
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_SQUARE
# lane w1431: several KernelRidge members fitted by one request (`_fit_members`)
from core.abi.abi_reads import MEMBER_READS_MEMBERS, MEMBER_READS_PREDICT_MEMBERS
from core.abi.abi_members import (
    MEMBER_FIT_MEMBERS, MEMBERS_FITTED, MembersAt, member_members_answer, member_members_call, member_members_of,
    member_members_refuse,
)
from core.device_route import DeviceRoute
from core.io.io_core import member_is_handoff
from core.member_fold_x import member_fold_x_close
from std.memory import unsafe_memcpy
from std.atomic import Atomic, Ordering
from core.admitted_cast_elements import admitted_cast_elements
from core.admitted_refusals import admitted_finite_wording
from core.entry_table import EntryRef, entry_ref_unresolved
from core.family_cast_impl import family_min_f32
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.hotpath_impl import HP_F32, HP_F64
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_TEST_ROWS, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_ridge_singular import MEMBER_NOTICE_RIDGE_SINGULAR  # a leaf
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.io.io_enter import MemberHanded
# lane w1090f: a fit's X, y and sample weights in device slots
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT
from core.io.io_core import member_handoff_finite, member_word_view
from core.abi.abi_finite import MEMBER_X_TESTED
from core.abi.abi_core import MEMBER_HOME_DEVICE
from core.resident_upload_count import handoff_crossing_note
from kernel_methods.kernel_family_admit import KERNEL_RIDGE_Y_TESTED
from core.device_route import DEVICE_GPU
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_finish,
    member_fold_take_into, member_fold_store_ready,
)
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_leased_call
from core.member_store import MemberStore
from kernel_methods.km_door_run import (
    KM_KERNEL_PRECOMPUTED, km_is_chi2, km_check_precomputed, km_check_targets,
    km_check_features, km_gamma_default, km_pointer_operation,
)
from kernel_methods.km_chi2_refusal import km_check_nonnegative
from kernel_methods.native_call_run import (
    KmCall, KmKernel, km_call, km_krr_fit_call, km_krr_predict_call, km_krr_prepare_call,
    KM_OP_KRR_PREDICT, KM_OP_KRR_PREDICT_MEMBERS, KM_OP_KRR_PREDICT_RESIDENT, KM_OP_KRR_RESIDENT_ROWS,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _PARAMS = 8
comptime _SCALARS = 9
comptime _BLOCKS = 3
comptime _B_X_FIT = MEMBER_BLOCK_FAMILY
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 1
# kernel_methods/descriptor_schema.mojo operation 5: release a resident fit.
comptime _KM_OP_KRR_RESIDENT_RELEASE = 5
comptime _WHERE = "KernelRidge"


struct KernelRidgeMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    # One penalty a target (alpha given as an array of different values); empty: params[5] is the one alpha.
    var alphas: List[Float64]
    var fitted: Bool
    var rows: Int
    var cols: Int
    var targets: Int
    var gamma: Float64
    var info: Int
    # X_fit_: the caller's fit view (borrowed, LIFETIME) or `x_owned`; 0 on a
    # fitted state: in the resident copy `handle` names alone.
    var x_fit: Int
    var x_owned: List[Float32]
    var dual: List[Float32]
    var scalars: List[Float64]
    # FIT NOTICES (core/member_notices.mojo): the least-squares solution of a matrix that did not factor (`info`).
    var notices: List[Float64]
    # The provider's resident copy of X_fit_ and dual_coef_ (GPU route), and
    # the entry that releases it. 0: none held.
    var handle: Int
    var handle_entry: EntryRef
    # (lane w1448) of a fit made with others over one fold in a slot: the resident handle of the first of them, a number
    # never given twice. States that hold the same one were fitted on the same rows by the same kernel. 0: none
    var fold_of: Int

    def __init__(out self):
        self.params = List[Float64]()
        self.alphas = List[Float64]()
        self.fitted = False
        self.rows = 0
        self.cols = 0
        self.targets = 0
        self.gamma = 0.0
        self.info = 0
        self.x_fit = 0
        self.x_owned = List[Float32]()
        self.dual = List[Float32]()
        self.scalars = List[Float64]()
        self.notices = List[Float64]()
        self.handle = 0
        self.handle_entry = entry_ref_unresolved()
        self.fold_of = 0

    def clear(mut self):
        self.fold_of = 0
        self.fitted = False
        self.rows = 0
        self.cols = 0
        self.targets = 0
        self.info = 0
        self.x_fit = 0
        self.x_owned = List[Float32]()
        self.dual = List[Float32]()
        self.scalars = List[Float64]()
        self.notices = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# KernelRidgeMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state comes back from `release`, its resident fit and lists dropped after the unlock,
# `_release_slot`). V3: the store became MemberStoreTable[KernelRidgeMemberSlot] (generation / live moved from the
# slot to the store's cell); name and version moved together.
# V4: the slot's `notices`. V5: its `alphas`. V6: its `fold_of`.
comptime _STORE = MemberStore[KernelRidgeMemberSlot, "MojolearnKernelRidgeMemberStoreV6", 6, "KernelRidge", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[KernelRidgeMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64], var alphas: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear, with
    no resident fit)."""
    var state = KernelRidgeMemberSlot()
    state.params = params^
    state.alphas = alphas^
    return _STORE.mint(state^)


def _alphas_taken(call: _Call, mut words: List[Float64]) raises -> List[Float64]:
    """The values of an alpha array, after the parameter words. One repeated value >= 0 becomes `words[5]`, the one
    alpha of every target, and the list is empty."""
    var count = Int(words[6])
    if count < 1 or call[].param_count != _PARAMS + count:
        raise Error("ValueError: KernelRidge: alpha is a number or an array of at least one number")
    var alphas = List[Float64](length=count, fill=0.0)
    var tail = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(call[].params) + 8 * _PARAMS)
    unsafe_memcpy(dest=alphas.unsafe_ptr(), src=tail, count=count)
    var one = alphas[0] >= 0.0
    for c in range(count):  # small-loop(one penalty a target)
        one = one and alphas[c] == alphas[0]
    if one:
        words[5] = alphas[0]
        return List[Float64]()
    return alphas^


def _alphas_admit(alphas: List[Float64], targets: Int) raises:
    """One finite penalty for each column of y. The count's words are scikit-learn's (`_ridge_regression`), the finite
    test's NumPy's, as `scipy.linalg.solve` states it of the matrix the penalty is added to."""
    if len(alphas) != targets:
        raise Error("ValueError: Number of targets and number of penalties do not correspond: " + String(len(alphas))
                    + " != " + String(targets))
    for c in range(targets):  # small-loop(one penalty a target)
        if not (abs(alphas[c]) <= 3.4028234663852886e38):
            raise Error("ValueError: array must not contain infs or NaNs")


def _run(entry: NativeDescriptorCall, call: KmCall) raises -> Int:
    """One provider request on the route's entry."""
    return native_descriptor_leased_call(entry, 0, call.operation, call.a, call.p, call.f)


def _release_handle(entry: EntryRef, handle: Int):
    """Drop a resident fit. Never raises (FREE never raises)."""
    try:
        var call = km_call(_KM_OP_KRR_RESIDENT_RELEASE)
        call.address(handle)
        _ = _run(entry.call, call)
    except:
        pass


def _drop_handle(slot: _Slot):
    """Before the fitted state changes (fit, import): its device copy goes."""
    if slot[].handle != 0:
        var handle = slot[].handle
        slot[].handle = 0
        _release_handle(slot[].handle_entry, handle)


def _release_slot(handle: Int) raises:
    """FREE: the state comes back from the store (`release`) and its resident fit is dropped after the store's
    unlock, with its lists (as the old `_lookup(handle, True)` dropped the resident fit after its unlock)."""
    var gone = _STORE.release(handle)
    if gone.handle != 0:
        _release_handle(gone.handle_entry, gone.handle)


def _f32p(address: Int) -> MutPointer[Float32, MutUntrackedOrigin]:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)


def _whole(call: _Call) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a KernelRidge member reads whole host views (no row or column index)")


def _dense(view: MemberMatrix, dtype: Int, what: String) raises:
    if not view.dense_host(dtype):
        var word = String("float32") if dtype == MEMBER_F32 else String("float64")
        raise Error("TypeError: a KernelRidge member reads " + what + " as a dense host " + word + " view")


def _kernel(slot: _Slot) -> KmKernel:
    return KmKernel(Int(slot[].params[0]), Int(slot[].params[1]), slot[].gamma, slot[].params[4])


def _tested(view: MemberMatrix, kernel: Int, name: String) raises:
    """The estimator's UNPACK tests of a host float32 view: finite (the
    provider route returns no status word), and x >= 0 for the chi2
    kernels (`_km_chi2_input`)."""
    var count = view.rows * view.cols
    if count == 0:
        return
    if not host_all_finite_f32(_f32p(view.data), count):
        raise Error("ValueError: " + admitted_finite_wording(_WHERE, name))
    if name == "X" and km_is_chi2(kernel):
        km_check_nonnegative(Float64(family_min_f32(_f32p(view.data), count)), "KernelRidge")


def _weights(call: _Call, rows: Int, mut held: List[Float64], tested: Bool = False) raises -> Int:
    """The float64 sample weights the provider reads (0: none). `tested`:
    the caller's UNPACK admitted them (MEMBER_X_TESTED), no scan here.
    Weights in a device slot (lane w1090f; MEMBER_DEVICE_W_FIT): its word,
    whose float32 words the provider widens where they lie; the door tested
    them there (core/member_handed_y.mojo `handed_weights`), and the
    provider refuses a factor that is no number."""
    if call[].weights.rows == 0:
        return 0
    if call[].weights.rows != rows or call[].weights.cols != 1:
        raise Error("ValueError: sample_weight and X have different numbers of rows")
    if call[].weights.data < 0:
        return call[].weights.data
    # The finite test of the weights (one parallel pass): with X and y
    # tested at fit and X at predict, the member tests every row it reads.
    if call[].weights.dense_host(MEMBER_F64):
        if not tested and not host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].weights.data), rows):
            raise Error("ValueError: " + admitted_finite_wording(_WHERE, "sample_weight"))
        return call[].weights.data
    _dense(call[].weights, MEMBER_F32, "sample_weight")
    if not tested and not host_all_finite_f32(_f32p(call[].weights.data), rows):
        raise Error("ValueError: " + admitted_finite_wording(_WHERE, "sample_weight"))
    held = List[Float64](length=rows, fill=0.0)
    if admitted_cast_elements(call[].weights.data, HP_F32, Int(held.unsafe_ptr()), HP_F64, rows) != 0:
        raise Error("ValueError: a member view holds a value its element type cannot convert")
    return Int(held.unsafe_ptr())


struct _Kept(Movable):
    """One member's fit, made ready by `_fit` and NOT run (lane w1431, `_fit_members`): the words of the lone fit's
    own provider request, and the weights it widened, kept until its fold group's one request returned."""
    var ready: Bool
    var x: Int
    var y: Int
    var weights: Int
    var held: List[Float64]
    var n: Int
    var d: Int
    var t: Int
    var alpha: Float64
    var fold_x: Bool

    def __init__(out self):
        self.ready = False
        self.x = 0
        self.y = 0
        self.weights = 0
        self.held = List[Float64]()
        self.n = 0
        self.d = 0
        self.t = 0
        self.alpha = 0.0
        self.fold_x = False


def _fit_done(slot: _Slot, call: _Call, x: Int, n: Int, d: Int, t: Int, info: Int, fold_x: Bool,
              var dual: List[Float32]) raises:
    """What `_fit` does once the provider wrote `dual` (n x t): the state's own resident fit of an X that lies in a
    slot, the fitted shape, the notice of a least-squares fit, the fitted state. One body for a lone fit and for a
    member of a request of several (`_fit_members`)."""
    var route = call[].route
    if fold_x:
        # THE ROWS STAY ON THE DEVICE (lane w1090f): X_fit_ is copied from the slot into the state's own resident fit
        # beside dual_coef_, the copy the first predict would have uploaded, and comes home when it is asked for
        # (`_rows_home`). The slot is its owner's again when the fit returns
        var upload = km_krr_prepare_call(x, Int(dual.unsafe_ptr()), n, d, t)
        slot[].handle_entry = route.entry
        slot[].handle = _run(route.entry.call, upload)
    slot[].rows = n
    slot[].cols = d
    slot[].targets = t
    slot[].info = info
    slot[].x_fit = 0 if fold_x else x
    slot[].dual = dual^
    slot[].fitted = True
    if info != 0:
        member_notice_add(slot[].notices, MEMBER_NOTICE_RIDGE_SINGULAR)


def _fit(slot: _Slot, call: _Call, gather: Int = 0) raises:
    """`gather` (lane w1431): 0, a fit. Else the address of a `_Kept`: the fit is made ready by every statement below
    up to its provider request, whose words are KEPT there and not run (`_fit_members` runs its fold group's in one
    request, and then `_fit_done`). One compare a lone fit."""
    _whole(call)
    if call[].fit_output != 0:
        member_unsupported(_WHERE, call[].fit_output)
    _dense(call[].x, MEMBER_F32, "X")
    _dense(call[].y, MEMBER_F32, "y")
    var n = call[].x.rows
    var d = call[].x.cols
    var t = call[].y.cols
    km_check_targets(call[].y.rows, n, t >= 1, "KernelRidge")
    var each = len(slot[].alphas) > 0  # one penalty a target
    if each:
        _alphas_admit(slot[].alphas, t)
    var kernel = Int(slot[].params[0])
    km_check_precomputed(kernel, n, d, "KernelRidge")
    var fold_x = call[].x.data < 0  # THE FOLD X WORD (`_fold_op`, or a hand-off X): tested on the device
    var tested = (call[].flags & MEMBER_X_TESTED) != 0
    if not fold_x and not tested:
        _tested(call[].x, kernel, "X")
    # KERNEL_RIDGE_Y_TESTED (lane afam1-b): the C door's admission tested y in the door's words
    # (core/kernel_family_admit.mojo `kernel_ridge_admit_fit`): one pass over y, not two.
    if not tested and (call[].flags & KERNEL_RIDGE_Y_TESTED) == 0:
        if call[].y.data >= 0:
            _tested(call[].y, kernel, "y")
        elif not member_handoff_finite(call[].route, member_word_view(call[].y.data, n, t)):
            # (lane w1090f) targets in a slot, handed by a meta-estimator: tested there
            raise Error("ValueError: " + admitted_finite_wording(_WHERE, "y"))
    var held = List[Float64]()
    var sample_weights = _weights(call, n, held, tested)
    # `_km_gamma`: None is 1 / n_features (1.0 for chi2).
    var gamma = slot[].params[3]
    if slot[].params[2] != 0.0:
        gamma = km_gamma_default(kernel, d)
    _drop_handle(slot)
    slot[].clear()
    slot[].gamma = gamma
    if gather != 0:
        # (lane w1431) a member of a request of several: its request's words are its fold group's now. One penalty a
        # target is the form the group's request itself takes: such a member is its lone fit's
        if each:
            raise Error("RuntimeError: mojolearn: a KernelRidge fit with an alpha array is not made ready for a request "
                        + "of several")
        var kept = MutPointer[_Kept, MutUntrackedOrigin](unsafe_from_address=gather)
        kept[].x = call[].x.data
        kept[].y = call[].y.data
        kept[].weights = sample_weights
        kept[].held = held^
        kept[].n = n
        kept[].d = d
        kept[].t = t
        kept[].alpha = slot[].params[5]
        kept[].fold_x = fold_x
        kept[].ready = True
        return
    var dual = List[Float32](length=max(1, n * t), fill=Float32(0))
    var scalars = List[Float64](length=1, fill=0.0)
    var route = call[].route
    var call_km = km_krr_fit_call(km_pointer_operation(True, False, route.flags), call[].x.data,
        call[].y.data, Int(dual.unsafe_ptr()), Int(scalars.unsafe_ptr()), n, d, t, _kernel(slot), slot[].params[5])
    if sample_weights != 0 or each:
        call_km.address(sample_weights)  # (a host address, a slot's word, or 0: none)
    if each:
        # The penalties' host words end the list, after the weights, in both tables; X, y and the weights may lie in slots
        # beside them (`_krr_solve_each` reads the fit's own device copies)
        call_km.address(Int(slot[].alphas.unsafe_ptr()))
    var info = _run(route.entry.call, call_km)
    _ = scalars^
    _ = held^
    _fit_done(slot, call, call[].x.data, n, d, t, info, fold_x, dual^)


def _rows_home(slot: _Slot) raises:
    """X_fit_ as host words the state owns, for a reader of the block (X_fit_ asked for, a save) and nothing else: of a
    state whose rows lie in its resident fit alone (`x_fit` 0; lane w1090f) one download, once a fit, counted as an array
    brought home (core/resident_upload_count.mojo); nothing for a state that has them. Predict never comes here."""
    if slot[].x_fit != 0:
        return
    var words = List[Float32](unsafe_uninit_length=max(slot[].rows * slot[].cols, 1))
    var call = km_call(KM_OP_KRR_RESIDENT_ROWS)
    call.address(slot[].handle)
    call.address(Int(words.unsafe_ptr()))
    _ = _run(slot[].handle_entry.call, call)
    handoff_crossing_note()
    slot[].x_owned = words^
    slot[].x_fit = Int(slot[].x_owned.unsafe_ptr())


def _resident(slot: _Slot, call: _Call) raises -> Int:
    """The provider's device copy of X_fit_ and dual_coef_ (GPU route),
    uploaded once per fitted state, as the estimator's own door keeps one.
    THE UPLOAD ONCE (w7 round 3 safety, lane R3-SVM): a predict runs with the
    GIL released, so two first resident predicts on one state may both find
    no copy: each uploads one, the compare-and-swap publishes the first, and
    the other releases its own and uses the published one (before: both wrote
    the word and the earlier copy was never released). After the first
    predict: one acquire load, no lock. `handle_entry` is read only by the
    drop and the release, which no predict overlaps (the caller's keeper)."""
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].handle)))
    var current = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if current != 0:
        return current
    var upload = km_krr_prepare_call(slot[].x_fit, Int(slot[].dual.unsafe_ptr()), slot[].rows, slot[].cols,
        slot[].targets)
    var made = _run(call[].route.entry.call, upload)
    if made == 0:
        return 0
    var expected = Int64(0)
    if not Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.ACQUIRE](
            word, expected, Int64(made)):
        _release_handle(call[].route.entry, made)
        return Int(expected)
    slot[].handle_entry = call[].route.entry
    return made


def _predict(slot: _Slot, call: _Call) raises:
    if not slot[].fitted:
        # lane fix-convc: the old door's words and class (e8b04101e1^ bindings/member_kernel_ridge_boundary_door.mojo
        # :537 "mojolearn KernelRidge: call fit before predict", a ValueError; archived test_parity_kernel_methods.py
        # test_refusals); the refusal path only
        raise Error("ValueError: mojolearn KernelRidge: call fit before predict")
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    var q = call[].x.rows
    var d = slot[].cols
    var t = slot[].targets
    km_check_features(call[].x.cols, d, "KernelRidge")
    _dense(call[].dst, MEMBER_F32, "the output buffer")
    if call[].dst.rows != q or call[].dst.cols != t:
        raise Error("ValueError: the output buffer holds " + String(t) + " value(s) per row of X")
    if q == 0:
        return
    var kernel = Int(slot[].params[0])
    var route = call[].route
    var pointer = km_pointer_operation(True, False, route.flags)
    if call[].x.data >= 0 and (call[].flags & MEMBER_X_TESTED) == 0:
        # a fold X word (`_fold_op`) is tested on the device by the predict entry
        _tested(call[].x, kernel, "X")
    var alpha = slot[].params[5]
    if pointer:
        # a GPU route: the state's own device copy, its fit's rows where a fit on a slot left them (lane w1090f), else
        # uploaded at the first predict (`_resident`), a loaded state's too
        var handle = _resident(slot, call)
        var resident = km_krr_predict_call(KM_OP_KRR_PREDICT_RESIDENT, slot[].rows, d, t, _kernel(slot), alpha,
            slot[].info, q)
        resident.address(handle)
        resident.address(call[].x.data)
        resident.address(call[].dst.data)
        _ = _run(route.entry.call, resident)
        return
    # the CPU route: x_fit, dual, x_new, out (its states hold X_fit_ as host words always)
    var plain = km_krr_predict_call(KM_OP_KRR_PREDICT, slot[].rows, d, t, _kernel(slot), alpha, slot[].info, q)
    plain.address(slot[].x_fit)
    plain.address(Int(slot[].dual.unsafe_ptr()))
    plain.address(call[].x.data)
    plain.address(call[].dst.data)
    _ = _run(route.entry.call, plain)


def _own_fit(slot: _Slot):
    """THE LIFETIME RULE (MEMBER_EXPORT_OWN): copy the borrowed X_fit_ into
    the state, once (one memcpy); the state reads its own words from then
    on. A resident device handle holds a copy of the same words and stays;
    a state whose rows are there alone (`x_fit` 0) borrows nothing."""
    var count = slot[].rows * slot[].cols
    if slot[].x_fit == 0 or (slot[].x_fit == Int(slot[].x_owned.unsafe_ptr()) and len(slot[].x_owned) == count):
        return
    var owned = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=owned.unsafe_ptr(), src=_f32p(slot[].x_fit), count=count)
    slot[].x_owned = owned^
    slot[].x_fit = Int(slot[].x_owned.unsafe_ptr())


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. X_fit_ is the caller's fit view (or the
    imported words); the rest is owned here. Valid until this state's next
    fit, import or free."""
    if call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & (MEMBER_BLOCK_BY_INDEX | MEMBER_EXPORT_OWN)) == 0:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
        return
    if not slot[].fitted:
        raise Error("NotFittedError: This KernelRidge instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        _own_fit(slot)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this KernelRidge member has " + String(_BLOCKS) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        slot[].scalars[1] = slot[].params[1]
        slot[].scalars[2] = slot[].gamma
        slot[].scalars[3] = slot[].params[4]
        slot[].scalars[4] = slot[].params[5]
        slot[].scalars[5] = Float64(slot[].rows)
        slot[].scalars[6] = Float64(slot[].cols)
        slot[].scalars[7] = Float64(slot[].targets)
        slot[].scalars[8] = Float64(slot[].info)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == _B_X_FIT:
        _rows_home(slot)
        call[].dst = MemberMatrix(slot[].x_fit, slot[].rows, slot[].cols)
    elif block == _B_DUAL:
        call[].dst = MemberMatrix(Int(slot[].dual.unsafe_ptr()), slot[].rows, slot[].targets)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelRidge member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _copy_f32(view: MemberMatrix, what: String) raises -> List[Float32]:
    _dense(view, MEMBER_F32, what)
    var count = view.rows * view.cols
    var words = List[Float32](length=max(1, count), fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_f32p(view.data), count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state.
    The scalars come first."""
    _drop_handle(slot)
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the scalars block")
        if call[].x.rows * call[].x.cols != _SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KernelRidge scalars block is nine float64 words")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        if Int(words[unsafe_offset=0]) != Int(slot[].params[0]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KernelRidge scalars block holds another kernel")
        slot[].clear()
        slot[].gamma = words[unsafe_offset=2]
        slot[].rows = Int(words[unsafe_offset=5])
        slot[].cols = Int(words[unsafe_offset=6])
        slot[].targets = Int(words[unsafe_offset=7])
        slot[].info = Int(words[unsafe_offset=8])
    elif block == _B_X_FIT:
        if call[].x.rows != slot[].rows or call[].x.cols != slot[].cols:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KernelRidge X_fit_ block does not match the scalars block")
        slot[].x_owned = _copy_f32(call[].x, "X_fit_")
        slot[].x_fit = Int(slot[].x_owned.unsafe_ptr())
    elif block == _B_DUAL:
        if call[].x.rows * call[].x.cols != slot[].rows * slot[].targets:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the KernelRidge dual_coef_ block does not match the scalars block")
        slot[].dual = _copy_f32(call[].x, "dual_coef_")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelRidge member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if slot[].rows < 1 or slot[].targets < 1 or slot[].x_fit == 0 or len(slot[].dual) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted KernelRidge state needs its scalars, X_fit_ and dual_coef_ blocks")
    slot[].fitted = True


# ---------------------------------------------------------------- several members in one request (lane w1431)
#: How a member's call names its rows (`_members_shape`): X in a hand-off slot (`MemberHanded`); the whole host X
#: and a row index (`_fold_op`); host rows as they are
comptime _KRR_HANDED = 0
comptime _KRR_INDEXED = 1
comptime _KRR_WHOLE = 2


def _members_shape(call: _Call) -> Int:
    """Whether `_fit_members` fits this member, and by which form (_KRR_*): a KernelRidge with one alpha (an alpha
    array is the form the request itself takes) and no fit output, on a GPU route with the pointer fit. -1: anything
    else (its lone fit's). No word of the call or the state is changed. One store lookup."""
    var address = 0
    try:
        address = _STORE.lookup(call[].state)
    except:
        return -1
    var slot = _Slot(unsafe_from_address=address)
    if len(slot[].alphas) > 0 or call[].fit_output != 0 or call[].column_index.rows > 0 or not _route_fold(call):
        return -1
    # (lane w1443) a negative alpha or a NaN is refused by the lone fit's run (kernel_methods/estimator.mojo
    # `_krr_validate_alpha`), and the form of one penalty a target takes its penalties as admitted: it would be fitted
    if not (slot[].params[5] >= 0.0):
        return -1
    if member_is_handoff(call[].x):
        return _KRR_HANDED if call[].row_index.rows == 0 else -1
    if call[].x.home == MEMBER_HOME_DEVICE:
        return -1
    if call[].row_index.rows > 0:
        return _KRR_INDEXED if Int(slot[].params[0]) != KM_KERNEL_PRECOMPUTED else -1
    return _KRR_WHOLE


@always_inline
def _view_same(a: MemberMatrix, b: MemberMatrix) -> Bool:
    """Two views name the same words in the same layout."""
    return (a.data == b.data and a.rows == b.rows and a.cols == b.cols and a.stride == b.stride and a.offset == b.offset
        and a.dtype == b.dtype and a.home == b.home)


def _members_alike(a: _Call, b: _Call) raises -> Bool:
    """Two members' calls name the same rows, targets and sample weights by the same words, with the same flags, and
    their states the same kernel (its code, degree, gamma and coef0): the kernel matrix of those rows is one matrix for
    both, and only alpha is each member's own. Two dozen compares and a store lookup each."""
    if not (_view_same(a[].x, b[].x) and _view_same(a[].row_index, b[].row_index) and _view_same(a[].y, b[].y)
            and _view_same(a[].weights, b[].weights) and a[].scope == b[].scope and a[].flags == b[].flags):
        return False
    var pa = _Slot(unsafe_from_address=_STORE.lookup(a[].state))
    var pb = _Slot(unsafe_from_address=_STORE.lookup(b[].state))
    for i in range(5):  # small-loop(the kernel's words: code, degree, gamma kind, gamma, coef0)
        if pa[].params[i] != pb[].params[i]:
            return False
    return True


def _fit_members(carrier: _Call) raises:
    """MEMBER_FIT_MEMBERS (core/abi/abi_members.mojo): the fits of several KernelRidge members that share their rows
    and their kernel by ONE provider request a fold group: the kernel matrix is formed ONCE, each different alpha is
    one factorization of it and a right-hand side is solved in its own thread (the provider's own form for one penalty
    a target, kernel_methods/estimator.mojo `_krr_solve_each`; the request's seventh word says how many members'
    targets stand side by side, and the duals come down member by member). Each member's words are its lone fit's.

    WHICH MEMBERS: `_members_shape`. Every other is left MEMBERS_ALONE, untouched, for its lone fit.
    THE FOLD GROUPS: `_members_alike`. A group's rows are made ready ONCE on its first member's call by the statements
    the entry runs for its form (`MemberHanded`; `_fold_op`: the row index's rows taken on the device, the targets and
    weights through the index on the host), and every member is then made ready by `_fit` ITSELF over those views
    (`gather`: every statement of a lone fit up to its provider request, whose words are kept and not run). X, y and
    the weights are tested by the group's first ready member, once.
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit` leaves it (`_fit_done`); ALONE, where making it or its
    group's rows ready refused, or where the group's request did (a matrix that does not factor is answered by each
    lone fit's least squares and its notice; a group of one ready member is that member's lone fit); FAILED where a
    fold's slot was not freed.
    THE ROOM: a group after another, each group's rows given back before the next group's are taken: one fold's rows
    on the device at a time, its kernel matrix and the copy each factorization overwrites (a lone fit holds the matrix
    alone). Nothing of a group can be cut smaller, so no question is asked of the device's room: where it does not hold
    the copy, the request is refused once its launches have ended, and each member is its lone fit's.
    Never refuses the whole request. Cost: one provider request a fold group where a lone fit makes one a member."""
    var request = member_members_of(carrier)
    var count = request[].count
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var shape = _members_shape(call)
        if shape < 0:
            continue
        shapes[i] = shape
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if _members_alike(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    for g in range(len(leads)):  # driver-loop: over the fold groups (each its own request)
        try:
            _members_group(request, carrier[].route, leads[g], g, group_of, shapes[leads[g]])
        except:
            pass  # (a hand-off X that could not be entered: the group's members stay MEMBERS_ALONE)


def _members_group(request: MembersAt, route: DeviceRoute, first: Int, group: Int, group_of: List[Int],
                   shape: Int) raises:
    """One fold group of `_fit_members`: its rows made ready on its first member's call, its members made ready by
    `_fit`, ONE provider request, their answers, its rows given back."""
    var count = request[].count
    var lead = member_members_call(request, first)
    var fold = MemberFoldX()
    var host_y = List[UInt64]()
    var host_w = List[UInt64]()
    var x0 = lead[].x
    var y0 = lead[].y
    var w0 = lead[].weights
    var index0 = lead[].row_index
    var handed = MemberHanded(lead, MEMBER_OP_FIT, _WHERE, fits=True)  # (a hand-off X entered; nothing of a host X)
    var ready = False
    var takes = 0
    try:
        if shape == _KRR_INDEXED:
            # `_fold_op`'s statements: the fold's rows on the device, the targets and the weights through the index
            member_fold_x_open(lead, fold, _WHERE)
            takes += 1
            lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
            if not y0.dense_host(MEMBER_F32) or y0.rows != x0.rows:
                raise Error("mojolearn KernelRidge: y has " + String(y0.rows) + " rows, X has " + String(x0.rows))
            lead[].y = member_fold_take_into(y0, fold, host_y)
            if w0.rows > 0:
                if w0.rows != x0.rows or w0.cols != 1 or not w0.dense_host(w0.dtype):
                    raise Error("ValueError: sample_weight and X have different numbers of rows")
                lead[].weights = member_fold_take_into(w0, fold, host_w)
            lead[].row_index = MemberMatrix()
        ready = True
    except:
        pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
    # the group's views, as its first member's call holds them now; each member is made ready over them
    var gx = lead[].x
    var gy = lead[].y
    var gw = lead[].weights
    var gflags = lead[].flags
    var kept = List[_Kept](capacity=count)
    var order = List[Int](capacity=count)  # the request's members, by their numbers in the caller's
    var order_at = List[Int](capacity=count)  # and by their places in `kept`
    if ready:
        for i in range(first, count):  # driver-loop: over the members (this group's, in the caller's order)
            if group_of[i] != group:
                continue
            var call = member_members_call(request, i)
            var cx = call[].x
            var cy = call[].y
            var cw = call[].weights
            var cindex = call[].row_index
            var cflags = call[].flags
            call[].x = gx
            call[].y = gy
            call[].weights = gw
            call[].row_index = MemberMatrix()
            # (the host tests of X, y and the weights are the group's first ready member's, once: the same words)
            call[].flags = gflags if len(order) == 0 else gflags | MEMBER_X_TESTED
            kept.append(_Kept())
            var j = len(kept) - 1
            try:
                var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
                _fit(slot, call, Int(Pointer(to=kept[j])))
            except:
                kept[j].ready = False  # (MEMBERS_ALONE: its lone fit raises its own words)
            if i != first:
                call[].x = cx
                call[].y = cy
                call[].weights = cw
                call[].row_index = cindex
            call[].flags = cflags if i != first else gflags
            if kept[j].ready:
                order.append(i)
                order_at.append(j)
    # ONE provider request: the members' targets side by side, each column with its member's alpha
    var members = len(order)
    var fitted = False
    var n = 0
    var d = 0
    var t = 0
    var duals = List[Float32]()
    var alphas = List[Float64]()
    if members > 1:
        var source = order_at[0]
        n = kept[source].n
        d = kept[source].d
        t = kept[source].t
        duals = List[Float32](length=max(1, n * t * members), fill=Float32(0))
        alphas = List[Float64](capacity=members * t)
        for r in range(members):  # driver-loop: over the request's members (their penalties, one a target)
            for c in range(t):  # small-loop(a member's targets)
                alphas.append(kept[order_at[r]].alpha)
        var scalars = List[Float64](length=1, fill=0.0)
        try:
            var slot = _Slot(unsafe_from_address=_STORE.lookup(member_members_call(request, order[0])[].state))
            var call_km = km_krr_fit_call(km_pointer_operation(True, False, route.flags), kept[source].x,
                kept[source].y, Int(duals.unsafe_ptr()), Int(scalars.unsafe_ptr()), n, d, members * t, _kernel(slot),
                kept[source].alpha)
            call_km.address(kept[source].weights)  # (a host address, a slot's word, or 0: none)
            call_km.address(Int(alphas.unsafe_ptr()))
            call_km.address(members)  # (a count, the request's seventh word: the members' targets side by side)
            fitted = _run(route.entry.call, call_km) == 0
        except:
            fitted = False  # (each member's lone fit says what the provider refused, or fits by least squares)
        _ = len(scalars)
    # the members' states
    if fitted:
        var fold_of = 0  # (`KernelRidgeMemberSlot.fold_of`: the first fitted member's resident handle)
        for r in range(members):  # driver-loop: over the request's members (their fitted states)
            var i = order[r]
            try:
                var call = member_members_call(request, i)
                var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
                var dual = List[Float32](unsafe_uninit_length=max(1, n * t))
                unsafe_memcpy(dest=dual.unsafe_ptr(), src=duals.unsafe_ptr().unsafe_offset(r * n * t), count=n * t)
                # (the group's views are still the first member's call's: the resident fit of an X in a slot is made
                # while the slot lies there)
                _fit_done(slot, call, kept[order_at[0]].x, n, d, t, 0, kept[order_at[0]].fold_x, dual^)
                if fold_of == 0:
                    fold_of = slot[].handle
                slot[].fold_of = fold_of
                member_members_answer(request, i, MEMBERS_FITTED)
            except error:
                member_members_refuse(request, i, String(error))
    # the group's rows given back (after the request and the members' resident fits: they read them)
    lead[].x = x0
    lead[].y = y0
    lead[].weights = w0
    lead[].row_index = index0
    handed.close(lead)
    try:
        member_fold_x_close(fold)
    except error:
        if ready:
            for i in range(count):  # driver-loop: over the members (this group's, with its lone fit's words)
                if group_of[i] == group:
                    member_members_refuse(request, i, "RuntimeError: a KernelRidge member's fold slot was not freed: "
                                          + String(error))
    request[].waits += takes + (1 if fitted else 0)
    request[].queued = max(request[].queued, members if fitted else 0)
    # read through their addresses by the request above
    _ = len(kept)
    _ = len(host_y)
    _ = len(host_w)
    _ = len(alphas)
    _ = len(duals)


# ---------------------------------------------------------------- several members' predictions (lane w1448)
def _predicts_alike(a: _Call, b: _Call) raises -> Bool:
    """Two fitted members' K(X, X_fit_) is one matrix: the same rows asked by the same words, the same kernel with the same
    resolved gamma, and the same training rows: one fold's (`fold_of`), or the same borrowed host words, which nobody writes
    while either state is fitted (LIFETIME)."""
    if not (_view_same(a[].x, b[].x) and _view_same(a[].row_index, b[].row_index) and a[].scope == b[].scope
            and a[].flags == b[].flags):
        return False
    var pa = _STORE.state(a[].state)
    var pb = _STORE.state(b[].state)
    if (pa[].rows != pb[].rows or pa[].cols != pb[].cols or pa[].targets != pb[].targets or pa[].gamma != pb[].gamma
            or pa[].params[0] != pb[].params[0] or pa[].params[1] != pb[].params[1] or pa[].params[4] != pb[].params[4]):
        return False
    return (pa[].fold_of != 0 and pa[].fold_of == pb[].fold_of) or (pa[].x_fit != 0 and pa[].x_fit == pb[].x_fit)


def _predict_members(carrier: _Call) raises:
    """MEMBER_OP_PREDICT of several members (core/abi/abi_members.mojo THE PREDICTIONS): those whose kernel matrix is one
    (`_predicts_alike`) answer by ONE provider request (KM_OP_KRR_PREDICT_MEMBERS: the matrix formed once over the first one's
    resident rows, then each member's own product), each answer's words its lone predict's. ALONE: a group of one, a member
    on the CPU route, and every member of a group whose rows or answers were refused (its lone predict says it)."""
    var request = member_members_of(carrier)
    var count = request[].count
    var group_of = List[Int](length=count, fill=-1)
    var leads = List[Int]()
    var sizes = List[Int]()
    for i in range(count):  # driver-loop: over the members (whose kernel matrix they share)
        var call = member_members_call(request, i)
        try:
            if not (_STORE.state(call[].state)[].fitted and _route_fold(call)) or call[].column_index.rows > 0 or call[].x.rows < 1:
                continue
            var group = -1
            for k in range(len(leads)):  # driver-loop: over the groups so far (a wave's sides)
                if _predicts_alike(member_members_call(request, leads[k]), call):
                    group = k
                    break
            if group < 0:
                leads.append(i)
                sizes.append(0)
                group = len(leads) - 1
            group_of[i] = group
            sizes[group] += 1
        except:
            continue  # (no such state: its lone predict says so)
    for g in range(len(leads)):  # driver-loop: over the groups (one provider request each)
        if sizes[g] > 1:
            _predict_group(request, leads[g], g, group_of, sizes[g])


def _predict_group(request: MembersAt, first: Int, group: Int, group_of: List[Int], size: Int) raises:
    """One group of `_predict_members`: its rows named on its first member's call, by `_fold_op`'s statements or the entry's.
    Raises only where the rows' slot was not freed (the operation's refusal)."""
    var lead = member_members_call(request, first)
    var x0 = lead[].x
    var index0 = lead[].row_index
    var flags0 = lead[].flags
    var fold = MemberFoldX()
    var members = List[Int](capacity=size)
    var opened = List[MemberHandedDst](capacity=size)
    try:
        var handed = MemberHanded(lead, MEMBER_OP_PREDICT, _WHERE)
        try:
            if index0.rows > 0:
                member_fold_x_open(lead, fold, _WHERE)
                lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
                lead[].row_index = MemberMatrix()
            var slot = _STORE.state(lead[].state)
            var q = lead[].x.rows
            var t = slot[].targets
            _dense(lead[].x, MEMBER_F32, "X")
            km_check_features(lead[].x.cols, slot[].cols, "KernelRidge")
            if lead[].x.data >= 0 and (flags0 & MEMBER_X_TESTED) == 0:
                _tested(lead[].x, Int(slot[].params[0]), "X")
            var duals = List[Int](capacity=size)
            var outs = List[Int](capacity=size)
            for i in range(first, len(group_of)):  # driver-loop: over the members (this group's duals and answers)
                if group_of[i] != group:
                    continue
                var call = member_members_call(request, i)
                members.append(i)
                opened.append(MemberHandedDst(call, MEMBER_OP_PREDICT))
                opened[len(opened) - 1].open_slot(call)
                _dense(call[].dst, MEMBER_F32, "the output buffer")
                if call[].dst.rows != q or call[].dst.cols != t:
                    raise Error("ValueError: the output buffer holds " + String(t) + " value(s) per row of X")
                duals.append(Int(_STORE.state(call[].state)[].dual.unsafe_ptr()))
                outs.append(call[].dst.data)
            var call_km = km_krr_predict_call(KM_OP_KRR_PREDICT_MEMBERS, slot[].rows, slot[].cols, t, _kernel(slot),
                                              slot[].params[5], slot[].info, q)
            call_km.address(_resident(slot, lead))
            call_km.address(lead[].x.data)
            call_km.address(Int(duals.unsafe_ptr()))
            call_km.address(Int(outs.unsafe_ptr()))
            call_km.address(len(members))
            _ = _run(lead[].route.entry.call, call_km)
            _ = len(duals)  # read through their addresses by the request above
            _ = len(outs)
            for r in range(len(members)):  # driver-loop: over the group's members (their statuses)
                member_members_answer(request, members[r], MEMBERS_FITTED)
            request[].waits += 1
            request[].queued = max(request[].queued, len(members))
        finally:
            handed.close(lead)
    except:
        pass  # (MEMBERS_ALONE: each lone predict refuses in its own words, or has the device to itself)
    for r in range(len(opened)):  # driver-loop: over the group's members (their answers' views put back)
        opened[r].close(member_members_call(request, members[r]))
    lead[].x = x0
    lead[].row_index = index0
    lead[].flags = flags0
    member_fold_x_finish(fold, _WHERE, String(""))


def _kernel_ridge_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_SQUARE
        if call[].state != 0 and _route_fold(call):
            # (lane w1431) KIND-EXACT, of a live state on a GPU route with the pointer fit: several members in one
            # request (`_fit_members`), so a caller makes no state and gathers no row for a request it would be
            # refused. Said on a line of its own: the line above is the family's for every state
            call[].reads |= MEMBER_READS_MEMBERS | MEMBER_READS_PREDICT_MEMBERS  # (lane w1448: and their predictions)
        # TEST_ROWS: `_tested` X and y at fit, X at predict, `_weights` the
        # sample weights; one parallel pass each.
        # MEMBER_BORROWS_FIT: the fitted state reads the caller's fit X as
        # X_fit_ at every predict and its export hands those words back
        # themselves; MEMBER_EXPORT_OWN (`_own_fit`) or an import owns them.
        var bits = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT
            | MEMBER_CAN_TEST_ROWS | MEMBER_BORROWS_FIT | MEMBER_CAN_NOTICES)
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear2): a
        # GPU image's pointer fit and device predict read THE FOLD X WORD
        # through DeviceQueryX (core/device_query_x.mojo); `_fold_op`.
        # Lane vdf-scope-linear3: the chi2 kernels too (their x >= 0 test of a
        # fold slot runs on the device, kernel_methods/estimator.mojo
        # `krr_chi2_fold_check`); a 'precomputed' state answers no fold: its X
        # is a kernel matrix, whose fold is a row AND column take.
        if _route_fold(call) and not (call[].state != 0 and _precomputed_state(call[].state)):
            # (lane w833) the predict's entry reads a hand-off X as the same word: `MemberHanded` in the ABI entry
            # and its one download writes a hand-off dst (lane w1041: `MemberHandedDst` there)
            bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
        elif call[].state != 0 and _route_fold(call):
            # a 'precomputed' state's query: K(X, X_fit) read whole, the same entry
            bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
        if (bits & MEMBER_DEVICE_X_PREDICT) != 0:
            # (lane w1090f) a fit reads X, y (rows x targets) and the sample weights in slots, by the same entry, and
            # keeps X_fit_ in its own resident fit: nothing of the caller's slot is read after it
            bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_W_FIT
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
        # (lock word), the resident registry (kernel_methods/krr_resident.mojo KRR_RESIDENT_REGISTRY: its lock word;
        # two first resident predicts of ONE state were already designed for, `_resident` below), the arena cache
        # (lock), the API tables and the family context (published once; used under the device-work lock). So its
        # C calls take no process lock.
        return bits | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        if call[].param_count < _PARAMS or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelRidge member takes " + String(_PARAMS) + " parameters")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        var words = List[Float64](length=_PARAMS, fill=0.0)
        for i in range(_PARAMS):  # small-loop(the member's parameter words)
            words[i] = source[unsafe_offset=i]
        var alphas = List[Float64]()
        if words[7] != 0.0:
            alphas = _alphas_taken(call, words)
        call[].state = _mint(words^, alphas^)
        return 0
    if operation == MEMBER_OP_FREE:
        _release_slot(call[].state)  # the resident fit and the state's lists are freed after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # predict: float32, one column per target (the fitted state's, else
        # the caller's `y.cols`, item 10). Another operation is refused.
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported(_WHERE, call[].flags)
        var targets = max(1, call[].y.cols)
        if call[].state != 0:
            var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            if held[].fitted:
                targets = held[].targets
        call[].out_cols = targets
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    # The x_prep fold below reads a host X; a device-home view is refused in words by `_whole` / `_dense`.
    if (call[].x.home != MEMBER_HOME_DEVICE and call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT)):
        _fold_op(slot, call, operation)
        return 0
    if operation == MEMBER_OP_FIT and (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (one bit test a fit; 0 of every lone fit)
        _fit_members(call)  # (here and not in `_fit`, which `_members_group` calls: no function calls itself in a circle)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (one bit test; 0 of a lone predict)
        _predict_members(call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_WHERE, operation)
    return 0


def _route_fold(call: _Call) -> Bool:
    """A GPU image with the pointer fit and the device predict (flags bit
    1) that ships the x_prep family store. Asked with the capabilities."""
    return call[].route.device == DEVICE_GPU and km_pointer_operation(True, False, call[].route.flags) and member_fold_store_ready(call)


def _precomputed_state(state: Int) -> Bool:
    """Whether the live state's kernel is 'precomputed' (False on a bad word:
    the capability answer stays the family's)."""
    try:
        var held = _Slot(unsafe_from_address=_STORE.lookup(state))
        return Int(held[].params[0]) == KM_KERNEL_PRECOMPUTED
    except:
        return False


def _fold_op(slot: _Slot, call: _Call, operation: Int) raises:
    """FIT / PREDICT over the rows `call.row_index` of the WHOLE host X
    (core/member_fold_x.mojo): X resident in the caller's scope, the fold's
    rows taken on the device and read by DeviceQueryX in the provider's
    entries (THE FOLD X WORD; its finite test, and for the chi2 kernels its
    x >= 0 test, on the device: lane vdf-scope-linear3). 'precomputed' is
    refused: its X is a kernel matrix, a row-only fold of it is no kernel
    matrix of the fold (the caller takes rows and columns itself; the
    member answers no fold for it). y and the weights are taken bitwise
    through the index on the host. Views restored before this returns or
    raises."""
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[UInt64]()
    var host_w = List[UInt64]()
    if Int(slot[].params[0]) == KM_KERNEL_PRECOMPUTED:
        raise Error("TypeError: a KernelRidge member with kernel='precomputed' takes no row index (its X is the "
                    + "kernel matrix: the caller selects its rows and columns)")
    if not _route_fold(call):
        raise Error("TypeError: a KernelRidge member reads a row index only on a GPU route with the pointer fit "
                    + "and the x_prep store")
    var failure = String("")
    try:
        member_fold_x_open(call, fold, _WHERE)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if operation == MEMBER_OP_FIT:
            if not y.dense_host(MEMBER_F32) or y.rows != x.rows:
                raise Error("mojolearn KernelRidge: y has " + String(y.rows) + " rows, X has " + String(x.rows))
            call[].y = member_fold_take_into(y, fold, host_y)
            if weights.rows > 0:
                if weights.rows != x.rows or weights.cols != 1 or not weights.dense_host(weights.dtype):
                    raise Error("ValueError: sample_weight and X have different numbers of rows")
                call[].weights = member_fold_take_into(weights, fold, host_w)
        call[].row_index = MemberMatrix()
        if operation == MEMBER_OP_FIT:
            _fit(slot, call)
        else:
            _predict(slot, call)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].row_index = index
    member_fold_x_finish(fold, _WHERE, failure^)
    _ = host_y^
    _ = host_w^


def kernel_ridge_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of KernelRidge (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, _WHERE, fits=True)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            left.open_slot(call)
            word = _kernel_ridge_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
