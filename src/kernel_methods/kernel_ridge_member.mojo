# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelRidge as a MEMBER (core/member_abi.mojo, family
`MEMBER_FAMILY_KERNEL_RIDGE`), after core/linear_member.mojo.

One entry, `kernel_ridge_member_v2`, published by each kernel methods image
(`kernel_ridge_member_publish`: bindings/_mojolearn_kernel_methods.mojo and
bindings/_mojolearn_kernel_methods_host.mojo). It runs the family's existing
typed RUN (kernel_methods/native_call_run.mojo `KmCall` requests: the
estimator's own door's operations, in its order) over `route.entry`, the
image's kernel methods provider table (both tiers: a `fast` estimator's own
door keeps its list and pointer entries, its member admission takes the
image's table, which runs the same bodies; lane mf-img3).
`route.flags` is the provider's capability word (operation 14): bit 1 =
the pointer fit and the device-resident predict (a GPU image), as the
estimator's door reads it. No kernel is touched.

KIND: 0 KernelRidge (a regressor).

MEMBER_OP_NEW parameters (8 Float64 words, or the first 6 alone): [0] kernel code (0 linear,
1 poly, 2 rbf, 3 sigmoid, 4 precomputed (lane mf-adm3: X is the kernel
matrix, square at fit, query rows x training rows at predict, handed to the
provider with code 4 as the estimator's own door hands it), 5 laplacian,
6 cosine, 7 chi2, 8 additive_chi2); [1] degree; [2] gamma kind (0 a value,
1 None: 1 / n_features at fit, 1.0 for chi2); [3] gamma (kind 0); [4] coef0;
[5] alpha; [6] 1 where alpha is a list, one number a target: [7] its count,
its numbers from word 8 on (then [5] is not read).

VIEWS: X dense row-major host float32 (the caller's; NOT copied: see
LIFETIME). y host float32 rows x targets (targets >= 1). Sample weights
host float64 or float32, one per row. predict writes float32 rows x
targets. Anything else is refused in words (a device-home view, a row or
column index, a nonzero `fit_output`). X, y and the query are tested for
NaN or infinity on the host before the provider call (the estimator's own
UNPACK test: the provider route returns no status word), and the chi2
kernels refuse negative X, as the estimator does. No score is published:
the caller predicts and runs its own metric (as the SVR member).

CALL FLAGS (lane typed-core-L2, wave 4c: the public door's routes, moved in
from bindings/kernel_methods_native_door.mojo `_krr_fit` / `_krr_predict`;
default off): MEMBER_X_TESTED (FIT / PREDICT): the door's UNPACK tested X,
y and the weights; no host scan here. MEMBER_ENTRY_TESTS: the `fast`
door's pointer entries in their list form (fit: 9 addresses, the status
words in scalars_out; predict: the answer word), refused in the door's
wording; and only with it a DeviceRows fold of model selection (device-home
`x` = the base store, device-home `row_index` = the fold's index store):
the fit keeps the device copy of the fold's rows as X_fit_, the predict
gathers the query rows on the device over the fitted host words.
MEMBER_NO_RESIDENT (PREDICT, the multi-GPU driver): the pointer predict
over the fitted host words, no device copy kept.

LIFETIME (no copy of X at fit): a fitted state reads X_fit_ from the
caller's fit view until its next fit, import or free; the caller keeps that
view alive until then (MEMBER-ABI-V2 "NO COPY OF X AT FIT"). An imported
state owns its X_fit_ words. On a GPU route the first predict uploads
X_fit_ and dual_coef_ once (the provider's resident prepare, the
estimator's own route) and every later predict reads the device copy; the
handle is released before a refit, an import or a free.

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
from std.memory import unsafe_memcpy
from std.atomic import Atomic, Ordering
from core.admitted_cast_elements import admitted_cast_elements
from core.admitted_refusals import admitted_finite_wording
from core.entry_table import EntryRef, entry_ref_unresolved
from core.family_cast_impl import family_min_f32
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.hotpath_impl import HP_F32, HP_F64
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT,
    MEMBER_CAN_TEST_ROWS, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_ridge_singular import MEMBER_NOTICE_RIDGE_SINGULAR  # a leaf
from core.member_abi import MEMBER_GIL_FREE, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.member_device_io import MemberHanded
from core.member_abi import MEMBER_X_TESTED, MEMBER_ENTRY_TESTS, MEMBER_NO_RESIDENT, MEMBER_HOME_DEVICE
from core.admitted_refusals import admitted_finite_refuse, door_rows_refuse
from core.member_families import MEMBER_FAMILY_KERNEL_RIDGE
from kernel_methods.kernel_family_admit import KERNEL_RIDGE_Y_TESTED
from core.device_route import DEVICE_GPU
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_close,
    member_fold_take_into, member_fold_store_ready,
)
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_leased_call
from core.member_store import MemberStore
from core.member_convert import member_convert
from core.nan_canon import nan_f64
from kernel_methods.km_door_run import (
    KM_KERNEL_PRECOMPUTED, km_is_chi2, km_check_precomputed, km_check_targets,
    km_check_features, km_gamma_default, km_pointer_operation, km_krr_predict_operation,
)
from kernel_methods.km_chi2_refusal import km_check_nonnegative
from kernel_methods.native_call_run import (
    KmCall, KmKernel, km_call, km_krr_fit_call, km_krr_predict_call, km_krr_prepare_call,
    KM_OP_KRR_PREDICT, KM_OP_KRR_PREDICT_RESIDENT, KM_OP_KRR_PREDICT_PTR,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _PARAMS = 8
comptime _PARAMS_ONE_ALPHA = 6  # a caller's words without the list's two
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
    var fitted: Bool
    var rows: Int
    var cols: Int
    var targets: Int
    var gamma: Float64
    var info: Int
    # X_fit_: the caller's fit view (borrowed, LIFETIME) or `x_owned`.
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

    def __init__(out self):
        self.params = List[Float64]()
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

    def clear(mut self):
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
# V4: the slot's `notices`.
comptime _STORE = MemberStore[KernelRidgeMemberSlot, "MojolearnKernelRidgeMemberStoreV4", 4, "KernelRidge", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[KernelRidgeMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear, with
    no resident fit)."""
    var state = KernelRidgeMemberSlot()
    state.params = params^
    return _STORE.mint(state^)


def _run(entry: NativeDescriptorCall, call: KmCall) raises -> Int:
    """One provider request (the estimator's `km_call_run`, on the route's
    entry instead of a Python-held record)."""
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


def _tested(view: MemberMatrix, kernel: Int, name: String, finite: Bool = True) raises:
    """The estimator's UNPACK tests of a host float32 view: finite (the
    provider route returns no status word; `finite` False: the entry's
    status words test it, MEMBER_ENTRY_TESTS), and x >= 0 for the chi2
    kernels (`_km_chi2_input`)."""
    var count = view.rows * view.cols
    if count == 0:
        return
    if finite and not host_all_finite_f32(_f32p(view.data), count):
        raise Error("ValueError: " + admitted_finite_wording(_WHERE, name))
    if name == "X" and km_is_chi2(kernel):
        km_check_nonnegative(Float64(family_min_f32(_f32p(view.data), count)), "KernelRidge")


def _weights(call: _Call, rows: Int, mut held: List[Float64], tested: Bool = False) raises -> Int:
    """The float64 sample weights the provider reads (0: none). `tested`:
    the caller's UNPACK admitted them (MEMBER_X_TESTED), no scan here."""
    if call[].weights.rows == 0:
        return 0
    if call[].weights.rows != rows or call[].weights.cols != 1:
        raise Error("ValueError: sample_weight and X have different numbers of rows")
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


def _rows_admit(slot: _Slot, call: _Call) raises:
    """A DeviceRows fold of model selection (device-home `x` and `row_index`,
    MEMBER_ENTRY_TESTS): only the route's pointer entries in their list form
    gather it on the device, and never for a chi2 kernel (its sign test
    reads host words) or 'precomputed' (its X is a kernel matrix): the
    caller gathers those host rows itself, as the estimator's door did."""
    var kernel = Int(slot[].params[0])
    if (call[].flags & MEMBER_ENTRY_TESTS) == 0 or not km_pointer_operation(True, False, call[].route.flags):
        raise Error("TypeError: a KernelRidge member reads a DeviceRows fold only through its route's pointer "
                    + "entries with their status words (MEMBER_ENTRY_TESTS)")
    if km_is_chi2(kernel) or kernel == KM_KERNEL_PRECOMPUTED:
        raise Error("TypeError: a KernelRidge member with a chi2 or 'precomputed' kernel takes no DeviceRows fold "
                    + "(the caller gathers its host rows)")
    var index = call[].row_index
    if index.home != MEMBER_HOME_DEVICE or index.rows < 1 or call[].column_index.rows > 0:
        raise Error("TypeError: a KernelRidge member reads a DeviceRows fold as a device-home int64 row index")


def _alpha_list(slot: _Slot) -> Int:
    """How many alphas the caller gave as a list (module note, words 6 and 7), 0 for one number."""
    return Int(slot[].params[7]) if slot[].params[6] != 0.0 else 0


def _alphas(slot: _Slot, t: Int) raises -> List[Float64]:
    """The ridge of each factorization of a fit of `t` targets: one, or one a target where a list holds different
    numbers. Another count is refused in scikit-learn's words (sklearn/linear_model/_ridge.py `_ridge_regression`)."""
    var count = _alpha_list(slot)
    if slot[].params[6] == 0.0:
        return [slot[].params[5]]
    if count != 1 and count != t:
        raise Error("ValueError: Number of targets and number of penalties do not correspond: " + String(count) + " != "
                    + String(t))
    var alphas = List[Float64](capacity=count)
    var same = True
    for j in range(count):  # small-loop(the targets' penalties, once per fit)
        alphas.append(slot[].params[_PARAMS + j])
        same = same and alphas[j] == alphas[0]
    if same:
        return [alphas[0]]
    return alphas^


def _fit(slot: _Slot, call: _Call) raises:
    # A DeviceRows fold (MEMBER_ENTRY_TESTS; lane typed-core-L2, wave 4c: the
    # `fast` door's device fold fit, moved in): `x` is the base store, the
    # fold's rows are `row_index.rows`.
    var rows_fold = call[].x.home == MEMBER_HOME_DEVICE
    if rows_fold:
        _rows_admit(slot, call)
    else:
        _whole(call)
    if call[].fit_output != 0:
        member_unsupported(_WHERE, call[].fit_output)
    if not rows_fold:
        _dense(call[].x, MEMBER_F32, "X")
    _dense(call[].y, MEMBER_F32, "y")
    var n = call[].row_index.rows if rows_fold else call[].x.rows
    var d = call[].x.cols
    var t = call[].y.cols
    km_check_targets(call[].y.rows, n, t >= 1, "KernelRidge")
    var kernel = Int(slot[].params[0])
    km_check_precomputed(kernel, n, d, "KernelRidge")
    var fold_x = call[].x.data < 0 and not rows_fold  # THE FOLD X WORD (`_fold_op`): tested on the device
    var tested = (call[].flags & MEMBER_X_TESTED) != 0
    var entry_tests = ((call[].flags & MEMBER_ENTRY_TESTS) != 0 and km_pointer_operation(True, False, call[].route.flags)
        and not fold_x)
    if not fold_x and not rows_fold and not tested:
        _tested(call[].x, kernel, "X", not entry_tests)
    # KERNEL_RIDGE_Y_TESTED (lane afam1-b): the C door's admission tested y in the door's words
    # (core/kernel_family_admit.mojo `kernel_ridge_admit_fit`): one pass over y, not two.
    if not tested and (call[].flags & KERNEL_RIDGE_Y_TESTED) == 0:
        _tested(call[].y, kernel, "y")
    var held = List[Float64]()
    var sample_weights = _weights(call, n, held, tested)
    # `_km_gamma`: None is 1 / n_features (1.0 for chi2).
    var gamma = slot[].params[3]
    if slot[].params[2] != 0.0:
        gamma = km_gamma_default(kernel, d)
    var alphas = _alphas(slot, t)
    _drop_handle(slot)
    slot[].clear()
    slot[].gamma = gamma
    var dual = List[Float32](length=max(1, n * t), fill=Float32(0))
    var scalars = List[Float64](length=3, fill=0.0)
    var route = call[].route
    var owned = List[Float32]()
    if (entry_tests and rows_fold) or fold_x:
        owned = List[Float32](unsafe_uninit_length=max(n * d, 1))
    # one alpha: one factorization for every target; an alpha per target: one for each, as scikit-learn's
    # `_solve_cholesky_kernel`, the targets' columns taken one after another and their solutions written back in one pass
    var each = len(alphas) > 1
    var column = List[Float32](length=n if each else 0, fill=Float32(0))
    var columns = List[Float32](length=n * t if each else 0, fill=Float32(0))
    var info = 0
    for j in range(len(alphas)):  # driver-loop: over the factorizations (one, or one a target)
        var y_at = call[].y.data
        var dual_at = Int(dual.unsafe_ptr())
        if each:
            member_convert(y_at + 4 * j, MEMBER_F32, t, Int(column.unsafe_ptr()), MEMBER_F32, n, 1, False)
            y_at = Int(column.unsafe_ptr())
            dual_at = Int(columns.unsafe_ptr()) + 4 * n * j
        var call_km = km_krr_fit_call(km_pointer_operation(True, False, route.flags), 0 if rows_fold else call[].x.data,
            y_at, dual_at, Int(scalars.unsafe_ptr()), n, d, 1 if each else t, _kernel(slot), alphas[j])
        if entry_tests:
            # THE LIST FORM (the `fast` door's `kernel_ridge_fit_ptr`, 9 addresses,
            # in its order): the weights, x_fit_out (a fold's device copy of its
            # rows, which the state owns as X_fit_), then the fold's store ids
            # (-1, 0, -1: none). The status words come back in scalars [1], [2].
            call_km.address(sample_weights)
            call_km.address(Int(owned.unsafe_ptr()) if rows_fold else 0)
            call_km.address(call[].x.data if rows_fold else -1)
            call_km.address(call[].x.rows if rows_fold else 0)
            call_km.address(call[].row_index.data if rows_fold else -1)
        elif fold_x:
            # the pointer fit copies the fold's rows it read back as X_fit_
            # (x_fit_out; kernel_methods/native_descriptor_dispatch.mojo) and
            # refuses a non-finite fold there; the state owns them.
            call_km.address(sample_weights)
            call_km.address(Int(owned.unsafe_ptr()))
        elif sample_weights != 0:
            call_km.address(sample_weights)
        var word = _run(route.entry.call, call_km)
        if entry_tests:
            # The door's refusals of the list form's words (lane a8a): a fold's
            # index range and finite words, else X's finite word.
            if rows_fold:
                door_rows_refuse(Int(scalars[1]), Int(scalars[2]), _WHERE, call[].x.rows)
            else:
                admitted_finite_refuse(Int(scalars[1]), _WHERE)
        if info == 0:
            info = word  # (the first matrix that did not factor)
    if each:
        # `columns` holds one target after another: t rows of n, written column by column
        member_convert(Int(columns.unsafe_ptr()), MEMBER_F32, n, Int(dual.unsafe_ptr()), MEMBER_F32, t, n, True)
    _ = len(column)  # read and written through their addresses above
    _ = len(columns)
    slot[].rows = n
    slot[].cols = d
    slot[].targets = t
    slot[].info = info
    if info != 0:
        member_notice_add(slot[].notices, MEMBER_NOTICE_RIDGE_SINGULAR)
    slot[].x_fit = call[].x.data
    if fold_x or rows_fold:
        slot[].x_owned = owned^
        slot[].x_fit = Int(slot[].x_owned.unsafe_ptr())
    slot[].dual = dual^
    slot[].fitted = True
    _ = scalars^
    _ = held^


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
    var rows_fold = call[].x.home == MEMBER_HOME_DEVICE
    if rows_fold:
        _rows_admit(slot, call)
    else:
        _whole(call)
        _dense(call[].x, MEMBER_F32, "X")
    var q = call[].row_index.rows if rows_fold else call[].x.rows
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
    var entry_tests = (call[].flags & MEMBER_ENTRY_TESTS) != 0 and pointer
    if call[].x.data >= 0 and not rows_fold and (call[].flags & MEMBER_X_TESTED) == 0:
        # a fold X word (`_fold_op`) is tested on the device by the predict entry
        _tested(call[].x, kernel, "X", not entry_tests)
    var alpha = slot[].params[5]
    if rows_fold:
        # The `fast` door's device fold predict (lane a7a; moved in, wave 4c):
        # the pointer predict over the fitted host words, the query rows
        # gathered on the device out of the fold's stores; no device copy kept.
        # ORDER MATCHES bindings/_mojolearn_kernel_methods.mojo::kernel_ridge_predict_ptr_binding:
        # x_fit, dual, x_new (0: the fold), out, then the fold's store ids.
        var fold_call = km_krr_predict_call(KM_OP_KRR_PREDICT_PTR, slot[].rows, d, t, _kernel(slot), alpha,
            slot[].info, q)
        fold_call.address(slot[].x_fit)
        fold_call.address(Int(slot[].dual.unsafe_ptr()))
        fold_call.address(0)
        fold_call.address(call[].dst.data)
        fold_call.address(call[].x.data)
        fold_call.address(call[].x.rows)
        fold_call.address(call[].row_index.data)
        var fold_words = _run(route.entry.call, fold_call)
        door_rows_refuse(fold_words & 1, fold_words & 2, _WHERE, call[].x.rows)
        return
    if pointer and (call[].flags & MEMBER_NO_RESIDENT) == 0:
        var handle = _resident(slot, call)
        var resident = km_krr_predict_call(KM_OP_KRR_PREDICT_RESIDENT, slot[].rows, d, t, _kernel(slot), alpha,
            slot[].info, q)
        resident.address(handle)
        resident.address(call[].x.data)
        resident.address(call[].dst.data)
        var resident_words = _run(route.entry.call, resident)
        if entry_tests:
            admitted_finite_refuse(resident_words & 1, _WHERE)
        return
    # ORDER MATCHES bindings/_mojolearn_kernel_methods.mojo::kernel_ridge_predict_binding:
    # x_fit, dual, x_new, out. MEMBER_NO_RESIDENT on a pointer route: the
    # pointer predict over the fitted host words (the door's per-call form).
    var plain = km_krr_predict_call(km_krr_predict_operation(pointer and (call[].flags & MEMBER_NO_RESIDENT) != 0),
        slot[].rows, d, t, _kernel(slot), alpha, slot[].info, q)
    plain.address(slot[].x_fit)
    plain.address(Int(slot[].dual.unsafe_ptr()))
    plain.address(call[].x.data)
    plain.address(call[].dst.data)
    var plain_words = _run(route.entry.call, plain)
    if entry_tests:
        admitted_finite_refuse(plain_words & 1, _WHERE)


def _own_fit(slot: _Slot):
    """THE LIFETIME RULE (MEMBER_EXPORT_OWN): copy the borrowed X_fit_ into
    the state, once (one memcpy); the state reads its own words from then
    on. A resident device handle holds a copy of the same words and stays."""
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
        # (a list of alphas has no one number: NaN, which the class's own model file refuses to hold)
        slot[].scalars[4] = slot[].params[5] if slot[].params[6] == 0.0 else nan_f64()
        slot[].scalars[5] = Float64(slot[].rows)
        slot[].scalars[6] = Float64(slot[].cols)
        slot[].scalars[7] = Float64(slot[].targets)
        slot[].scalars[8] = Float64(slot[].info)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == _B_X_FIT:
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


def _kernel_ridge_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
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
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
        # (lock word), the resident registry (kernel_methods/krr_resident.mojo KRR_RESIDENT_REGISTRY: its lock word;
        # two first resident predicts of ONE state were already designed for, `_resident` below), the arena cache
        # (lock), the API tables and the family context (published once; used under the device-work lock). So its
        # C calls take no process lock.
        return bits | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        var given = call[].param_count
        var refusal = ("ValueError: mojolearn core C API: mojolearn_member_*: a KernelRidge member takes "
                       + String(_PARAMS_ONE_ALPHA) + " parameters, or " + String(_PARAMS) + " and its list of alphas")
        if not call[].params or (given != _PARAMS_ONE_ALPHA and given < _PARAMS):
            raise Error(refusal)
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        var words = List[Float64](length=max(given, _PARAMS), fill=0.0)
        for i in range(given):  # small-loop(the member's parameter words)
            words[i] = source[unsafe_offset=i]
        if len(words) != _PARAMS + (Int(words[7]) if words[6] != 0.0 else 0):
            raise Error(refusal)
        call[].state = _mint(words^)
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
    # A device-home X (a DeviceRows fold, MEMBER_ENTRY_TESTS) is `_fit` /
    # `_predict`'s own; the x_prep fold below reads a host X.
    if (call[].x.home != MEMBER_HOME_DEVICE and call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT)):
        _fold_op(slot, call, operation)
        return 0
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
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
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a KernelRidge member's fold slot was not freed: " + String(close_error)
    _ = host_y^
    _ = host_w^
    if failure.byte_length() > 0:
        raise Error(failure)


def kernel_ridge_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of KernelRidge (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, _WHERE)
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


def kernel_ridge_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's KernelRidge member entry. One line in each
    kernel methods image's module initialization."""
    member_publish[MEMBER_FAMILY_KERNEL_RIDGE](mode, vendor, publisher, kernel_ridge_member_v2)
