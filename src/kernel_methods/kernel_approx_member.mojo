# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Nystroem and RBFSampler as MEMBERS (core/member_abi.mojo, family
`MEMBER_FAMILY_KERNEL_APPROX`), after core/linear_member.mojo.

One entry, `kernel_approx_member_v2`, published by each kernel methods
image (`kernel_approx_member_publish`: bindings/_mojolearn_kernel_methods.mojo
and bindings/_mojolearn_kernel_methods_host.mojo). It runs the family's
existing typed RUN (kernel_methods/native_call_run.mojo `KmCall` requests:
the estimator's own door's operations, in its order) over `route.entry`,
the image's kernel methods provider table (both tiers: a `fast` estimator's
own doors keep their entries, the member reads the image's table, lane
mf-lin6, as core/kernel_ridge_member.mojo).
`route.flags` is the provider's capability word (operation 14): bit 2 =
Nystroem's pointer fit, as the estimator's door reads it. No kernel is
touched.

KINDS: 0 Nystroem, 1 RBFSampler (transformers: fit, transform).

MEMBER_OP_NEW parameters (9 Float64 words): [0] kind; [1] kernel code
(Nystroem: 0 linear, 1 poly, 2 rbf, 3 sigmoid, 5 laplacian, 6 cosine,
7 chi2, 8 additive_chi2; RBFSampler: 2); [2] degree; [3] gamma kind (0 a
value, 1 None: 1 / n_features at fit, 1.0 for chi2; 2 'scale', RBFSampler:
the provider's exact limbs of X at fit); [4] gamma (kind 0); [5] coef0;
[6] n_components; [7] random_state's word, low 32 bits, [8] its high 32
bits (two's complement, as `km_seed` answers it).

VIEWS: X dense row-major host float32 (read during the call only: no copy,
nothing kept). transform writes float32 rows x n_components. FIT with
`fit_output = MEMBER_OP_TRANSFORM` (fit_transform, lane typed-core-L2 wave
4b: the public door's joint route moved here) also writes the transform of
the training rows into `dst`: Nystroem's one fit-and-transform entry
(operation 7, X uploaded once) where the route's flag word has it
(`km_nys_joint_described`), RBFSampler's resident one (operation 17, flag
bit 8, KM_FAST_RBF_RESIDENT builds), else the fit and then the transform of
the same X, as the door ran them. Anything else is refused in words (a
device-home view, a row or column index). The chi2 kernels refuse negative
X (`_km_chi2_input`), X is tested for NaN or infinity on the host (the
estimator's admission test); `MEMBER_X_TESTED` (the public door ran those
tests in its UNPACK) skips both scans and gamma='scale''s cell count. Nystroem's n_components above the rows
becomes the rows (scikit-learn's rule); its UserWarning is the state's FIT
NOTICE (`MEMBER_BLOCK_NOTICES` by name, one `MEMBER_NOTICE_NYSTROEM_COMPONENTS`),
raised by the caller (core/member_notices.mojo).

FITTED-STATE BLOCKS, in index order:
 0 `MEMBER_BLOCK_SCALARS` float64 1 x 12 [kind, kernel, degree, gamma
   (resolved), coef0, n_components (effective), features, sweeps, sigma,
   scale, seed low, seed high];
 Nystroem (count 6): FAMILY+0 components_ float32 q x d; FAMILY+1
   component_indices_ int32 1 x q; FAMILY+2 normalization_ float32 q x q;
   FAMILY+3 eigenvalues_ float32 1 x q; FAMILY+4 eigenvectors_ float32 q x q.
 RBFSampler (count 3): FAMILY+0 random_weights_ float32 d x q; FAMILY+1
   random_offset_ float32 1 x q.
An import needs every block of its kind (DONE on the last).

The fitted state is OWNED here, in a process-wide store of fixed chunks
(the linear member's store): the lock covers only mint, free and lookup.
Serial by nature here: the store's bookkeeping and one provider call per
operation (the provider's kernels are parallel inside); the host test of X
is row tasks across the cores (core/host_finite_scan.mojo).
"""
from std.memory import unsafe_memcpy
from core.admitted_refusals import admitted_finite_wording
from kernel_methods.scale_gamma_exact import SGX_BAD
from core.family_cast_impl import family_min_f32
from core.host_finite_scan import host_all_finite_f32
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_TEST_ROWS,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_CAN_NOTICES, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_NOTICES,
    MEMBER_IMPORT_DONE, MEMBER_X_TESTED, member_publish, member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_GIL_FREE
from core.member_families import MEMBER_FAMILY_KERNEL_APPROX
from core.device_route import DEVICE_GPU
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM
from core.member_handed_dst import MemberHandedDst
from core.member_device_io import member_is_handoff, member_handoff_enter
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_close, member_fold_store_ready,
)
from core.member_notices import member_notice_add, MEMBER_NOTICE_NYSTROEM_COMPONENTS, MEMBER_NOTICE_WORDS
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_leased_call
from core.member_store import MemberStore
from kernel_methods.km_door_run import (
    KM_KERNEL_PRECOMPUTED, km_is_chi2, km_check_features, km_gamma_default,
    km_check_scale_cells, km_check_components, km_components_clamp, km_nys_fit_operation, km_nys_joint_described,
    KM_FLAG_RBF_JOINT,
)
from kernel_methods.km_chi2_refusal import km_check_nonnegative
from kernel_methods.native_call_run import (
    KmCall, KmKernel, km_nys_fit_call, km_nys_transform_call, km_rbf_fit_call, km_rbf_transform_call, km_rbf_joint_call,
    km_scale_gamma_words, km_scale_gamma_value, KM_OP_NYS_FIT, KM_OP_NYS_FIT_PTR, KM_OP_SCALE_GAMMA_LIMBS,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _PARAMS = 9
comptime _SCALARS = 12
comptime _KIND_NYSTROEM = 0
comptime _KIND_RBF = 1
comptime _B_FIRST = MEMBER_BLOCK_FAMILY


struct KernelApproxMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var cols: Int
    var components: Int
    var gamma: Float64
    var sweeps: Int
    var sigma: Float64
    var scale: Float64
    # Nystroem: components_, normalization_, eigenvalues_, eigenvectors_,
    # component_indices_. RBFSampler: random_weights_ (first),
    # random_offset_ (second).
    var first: List[Float32]
    var second: List[Float32]
    var third: List[Float32]
    var fourth: List[Float32]
    var indices: List[Int32]
    var scalars: List[Float64]
    # FIT NOTICES (core/member_notices.mojo), set by `_fit`.
    var notices: List[Float64]

    def __init__(out self):
        self.params = List[Float64]()
        self.fitted = False
        self.cols = 0
        self.components = 0
        self.gamma = 0.0
        self.sweeps = 0
        self.sigma = 0.0
        self.scale = 0.0
        self.first = List[Float32]()
        self.second = List[Float32]()
        self.third = List[Float32]()
        self.fourth = List[Float32]()
        self.indices = List[Int32]()
        self.scalars = List[Float64]()
        self.notices = List[Float64]()

    def clear(mut self):
        self.fitted = False
        self.cols = 0
        self.components = 0
        self.sweeps = 0
        self.sigma = 0.0
        self.scale = 0.0
        self.first = List[Float32]()
        self.second = List[Float32]()
        self.third = List[Float32]()
        self.fourth = List[Float32]()
        self.indices = List[Int32]()
        self.scalars = List[Float64]()
        self.notices = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# KernelApproxMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock). V3: the store became
# MemberStoreTable[KernelApproxMemberSlot] (generation / live moved from the slot to the store's cell); name and
# version moved together.
comptime _STORE = MemberStore[KernelApproxMemberSlot, "MojolearnKernelApproxMemberStoreV3", 3, "kernel approximation", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[KernelApproxMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear)."""
    var state = KernelApproxMemberSlot()
    state.params = params^
    return _STORE.mint(state^)


def _run(entry: NativeDescriptorCall, call: KmCall) raises -> Int:
    """One provider request (the estimator's `km_call_run`, on the route's
    entry instead of a Python-held record)."""
    return native_descriptor_leased_call(entry, 0, call.operation, call.a, call.p, call.f)


def _limbs(entry: NativeDescriptorCall, x: Int, cells: Int) raises -> List[Int64]:
    """The provider's exact limb words of the `cells` float32 cells at `x`
    (a host address or THE FOLD X WORD): operation 16."""
    var words = km_scale_gamma_words()
    var limbs = KmCall(KM_OP_SCALE_GAMMA_LIMBS, 1, 0)
    limbs.address(x)
    limbs.address(Int(words.unsafe_ptr()))
    limbs.p[0] = cells
    _ = _run(entry, limbs)
    return words^


def _nystroem(slot: _Slot) -> Bool:
    return Int(slot[].params[0]) == _KIND_NYSTROEM


def _name(slot: _Slot) -> String:
    return String("Nystroem") if _nystroem(slot) else String("RBFSampler")


def _seed(slot: _Slot) -> Int:
    return (Int(slot[].params[8]) << 32) | (Int(slot[].params[7]) & 0xFFFFFFFF)


def _kernel(slot: _Slot) -> KmKernel:
    return KmKernel(Int(slot[].params[1]), Int(slot[].params[2]), slot[].gamma, slot[].params[5])


def _f32(values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr())


def _f32p(address: Int) -> MutPointer[Float32, MutUntrackedOrigin]:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)


def _x(slot: _Slot, call: _Call) raises:
    """The view checks and the estimator's admission tests of X."""
    var estimator = _name(slot)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads whole host views (no row or column index)")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads X as a dense host float32 view")
    var count = call[].x.rows * call[].x.cols
    if count == 0 or call[].x.data < 0:
        # a fold X word (`_fold_op`): the provider's `_upload_checked` tests it on the device
        return
    if (call[].flags & MEMBER_X_TESTED) != 0:
        # The public door's UNPACK ran these tests once (lane typed-core-L2, wave 4b).
        return
    if not host_all_finite_f32(_f32p(call[].x.data), count):
        raise Error("ValueError: " + admitted_finite_wording(estimator, "X"))
    var kernel = Int(slot[].params[1])
    if _nystroem(slot) and km_is_chi2(kernel):
        km_check_nonnegative(Float64(family_min_f32(_f32p(call[].x.data), count)), "Nystroem")


def _output_check(slot: _Slot, call: _Call, m: Int, q: Int) raises:
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != m or call[].dst.cols != q:
        raise Error("TypeError: a " + _name(slot) + " member writes a dense host float32 rows x n_components buffer")


def _fit(slot: _Slot, call: _Call) raises:
    var joint = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not joint:
        member_unsupported(_name(slot), call[].fit_output)
    if call[].weights.rows > 0:
        # No MEMBER_CAN_SAMPLE_WEIGHT: a given weight is refused, never ignored.
        raise Error("TypeError: " + _name(slot) + ".fit() got an unexpected keyword argument 'sample_weight'")
    _x(slot, call)
    var n = call[].x.rows
    var d = call[].x.cols
    var q = Int(slot[].params[6])
    var gamma_kind = Int(slot[].params[3])
    var kernel = Int(slot[].params[1])
    var route = call[].route
    var gamma = slot[].params[4]
    var fold_rbf = call[].x.data < 0 and not _nystroem(slot)
    if gamma_kind == 1:
        gamma = km_gamma_default(kernel, d)
    elif gamma_kind == 2:
        # `_km_scale_gamma`: the provider's exact limbs of X's cells, the one
        # rounding in exact integer math.
        var cells = n * d
        if (call[].flags & MEMBER_X_TESTED) == 0:
            km_check_scale_cells(cells)
        var words = _limbs(route.entry.call, call[].x.data, cells)
        if fold_rbf and words[SGX_BAD] != 0:
            # The fold's admission test in the host test's wording (`_x`).
            raise Error("ValueError: " + admitted_finite_wording(_name(slot), "X"))
        gamma = km_scale_gamma_value(words, cells, d)
    if fold_rbf and gamma_kind != 2:
        # RBFSampler's fit reads no X, but the estimator refuses a NaN or an
        # infinity at fit (lane vdf-scope-linear4): a fold slot is tested ON
        # THE DEVICE by the limbs entry, whose non-finite word counts every
        # cell that is not finite (svm/impl/scale_gamma_device.mojo; the
        # entry reads THE FOLD X WORD). One pass over the fold's rows on the
        # device, one small download of the words; the gamma is not read.
        var cells = n * d
        if cells > 0 and _limbs(route.entry.call, call[].x.data, cells)[SGX_BAD] != 0:
            raise Error("ValueError: " + admitted_finite_wording(_name(slot), "X"))
    slot[].clear()
    slot[].gamma = gamma
    slot[].cols = d
    # The one fit-and-transform entry reads X by host address (a fold word goes fit, then transform).
    var fused = False
    if _nystroem(slot):
        # scikit-learn's rule: n_components above the rows becomes the rows,
        # with the estimator's UserWarning (a fit notice: the caller raises it).
        var kept = km_components_clamp(q, n)
        if kept != q:
            member_notice_add(slot[].notices, MEMBER_NOTICE_NYSTROEM_COMPONENTS, Float64(q), Float64(n))
            q = kept
        if joint:
            _output_check(slot, call, n, q)
            fused = call[].x.data >= 0 and call[].dst.data >= 0 and km_nys_joint_described(True, route.flags)
        var components = List[Float32](length=max(1, q * d), fill=Float32(0))
        var indices = List[Int32](length=max(1, q), fill=Int32(0))
        var normalization = List[Float32](length=max(1, q * q), fill=Float32(0))
        var eigenvalues = List[Float32](length=max(1, q), fill=Float32(0))
        var eigenvectors = List[Float32](length=max(1, q * q), fill=Float32(0))
        var scalars = List[Float64](length=1, fill=0.0)
        var operation = km_nys_fit_operation(fused, True, route.flags)
        var request = km_nys_fit_call(operation, call[].x.data, _f32(components), Int(indices.unsafe_ptr()),
            _f32(normalization), _f32(eigenvalues), _f32(eigenvectors), Int(scalars.unsafe_ptr()), n, d,
            _kernel(slot), q, _seed(slot))
        if fused:
            # ORDER MATCHES nystroem_fit_transform_ptr_binding: the seven fit
            # addresses, then the n x q transform.
            request.address(call[].dst.data)
        slot[].sweeps = _run(route.entry.call, request)
        slot[].first = components^
        slot[].second = normalization^
        slot[].third = eigenvalues^
        slot[].fourth = eigenvectors^
        slot[].indices = indices^
        _ = scalars^
    else:
        var weights = List[Float32](length=max(1, d * q), fill=Float32(0))
        var offset = List[Float32](length=max(1, q), fill=Float32(0))
        var scalars = List[Float64](length=2, fill=0.0)
        if joint:
            _output_check(slot, call, n, q)
            fused = call[].x.data >= 0 and call[].dst.data >= 0 and (route.flags & KM_FLAG_RBF_JOINT) != 0
        if fused:
            # lane apple-fast-w2-kfeat MOJOLEARN_KM_FAST_RBF_RESIDENT
            # (kernel_methods/rbf_resident.mojo): the draws, the upload, the
            # projection and every download in one call and one wait.
            var request = km_rbf_joint_call(_f32(weights), _f32(offset), Int(scalars.unsafe_ptr()), call[].x.data,
                call[].dst.data, d, q, gamma, _seed(slot), n)
            _ = _run(route.entry.call, request)
        else:
            var request = km_rbf_fit_call(_f32(weights), _f32(offset), Int(scalars.unsafe_ptr()), d, q, gamma,
                _seed(slot))
            _ = _run(route.entry.call, request)
        slot[].sigma = scalars[0]
        slot[].scale = scalars[1]
        slot[].first = weights^
        slot[].second = offset^
    slot[].components = q
    slot[].fitted = True
    if joint and not fused:
        # The door's second call: the transform of the same admitted X.
        _transform_run(slot, call)


def _route_fold(call: _Call) -> Bool:
    """Whether every fold operation of this route reads THE FOLD X WORD (lane
    vdf-scope-linear3): a GPU image with the x_prep store whose transforms
    read X by address (flags bit 3) and, for Nystroem (or no state: the
    family's union), whose fit does too (bit 2; RBFSampler's fit reads X
    only for gamma='scale', through the limbs entry, which reads the word).
    The chi2 kernels' x >= 0 test (kernel_methods/estimator.mojo
    `nys_chi2_fold_check`) and gamma='scale''s limbs
    (svm/impl/scale_gamma_device.mojo) read the slot on the device."""
    if call[].route.device != DEVICE_GPU or (call[].route.flags & 4) == 0 or not member_fold_store_ready(call):
        return False
    var nystroem = True
    if call[].state != 0:
        try:
            nystroem = _nystroem(_Slot(unsafe_from_address=_STORE.lookup(call[].state)))
        except:
            return False
    return (call[].route.flags & 2) != 0 or not nystroem


def _fold_op(slot: _Slot, call: _Call, operation: Int) raises:
    """FIT / TRANSFORM over the rows `call.row_index` of the WHOLE host X
    (core/member_fold_x.mojo): X resident in the caller's scope, the fold's
    rows taken on the device and read by the provider (THE FOLD X WORD;
    `_route_fold`: every operation of the route reads it, lane
    vdf-scope-linear3, so no host take is left). Views restored before
    this returns or raises."""
    var estimator = _name(slot)
    var x = call[].x
    var index = call[].row_index
    var fold = MemberFoldX()
    if not _route_fold(call):
        raise Error("TypeError: a " + estimator + " member reads a row index only on a GPU route whose fit and "
                    + "transforms read X by address")
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        call[].row_index = MemberMatrix()
        if operation == MEMBER_OP_FIT:
            _fit(slot, call)
        else:
            _transform(slot, call)
    except error:
        failure = String(error)
    call[].x = x
    call[].row_index = index
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + estimator + " member's fold slot was not freed: " + String(close_error)
    if failure.byte_length() > 0:
        raise Error(failure)


def _transform(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _x(slot, call)
    var m = call[].x.rows
    var d = slot[].cols
    var q = slot[].components
    km_check_features(call[].x.cols, d, estimator)
    _output_check(slot, call, m, q)
    _transform_run(slot, call)


def _transform_run(slot: _Slot, call: _Call) raises:
    """The transform request of the fitted state over the checked `call.x`
    into the checked `call.dst`."""
    var m = call[].x.rows
    var d = slot[].cols
    var q = slot[].components
    if m == 0:
        return
    var entry = call[].route.entry.call
    if _nystroem(slot):
        var request = km_nys_transform_call(_f32(slot[].first), Int(slot[].indices.unsafe_ptr()), _f32(slot[].second),
            _f32(slot[].third), _f32(slot[].fourth), call[].x.data, call[].dst.data, q, d, _kernel(slot), _seed(slot),
            slot[].sweeps, m)
        _ = _run(entry, request)
        return
    var request = km_rbf_transform_call(_f32(slot[].first), _f32(slot[].second), call[].x.data, call[].dst.data,
        d, q, slot[].gamma, _seed(slot), slot[].sigma, slot[].scale, m)
    _ = _run(entry, request)


def _blocks(slot: _Slot) -> Int:
    return 6 if _nystroem(slot) else 3


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var count = _blocks(slot)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this " + _name(slot) + " member has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else _B_FIRST + block - 1
    var q = slot[].components
    var d = slot[].cols
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        slot[].scalars[1] = slot[].params[1]
        slot[].scalars[2] = slot[].params[2]
        slot[].scalars[3] = slot[].gamma
        slot[].scalars[4] = slot[].params[5]
        slot[].scalars[5] = Float64(q)
        slot[].scalars[6] = Float64(d)
        slot[].scalars[7] = Float64(slot[].sweeps)
        slot[].scalars[8] = slot[].sigma
        slot[].scalars[9] = slot[].scale
        slot[].scalars[10] = slot[].params[7]
        slot[].scalars[11] = slot[].params[8]
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif _nystroem(slot) and block == _B_FIRST:
        call[].dst = MemberMatrix(_f32(slot[].first), q, d)
    elif _nystroem(slot) and block == _B_FIRST + 1:
        call[].dst = MemberMatrix(Int(slot[].indices.unsafe_ptr()), 1, q, MEMBER_I32)
    elif _nystroem(slot) and block == _B_FIRST + 2:
        call[].dst = MemberMatrix(_f32(slot[].second), q, q)
    elif _nystroem(slot) and block == _B_FIRST + 3:
        call[].dst = MemberMatrix(_f32(slot[].third), 1, q)
    elif _nystroem(slot) and block == _B_FIRST + 4:
        call[].dst = MemberMatrix(_f32(slot[].fourth), q, q)
    elif not _nystroem(slot) and block == _B_FIRST:
        call[].dst = MemberMatrix(_f32(slot[].first), d, q)
    elif not _nystroem(slot) and block == _B_FIRST + 1:
        call[].dst = MemberMatrix(_f32(slot[].second), 1, q)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _copy_f32(view: MemberMatrix, count: Int, what: String) raises -> List[Float32]:
    if not view.dense_host(MEMBER_F32) or view.rows * view.cols != count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + what + " block is a dense host float32 view of " + String(count)
            + " words")
    var words = List[Float32](length=max(1, count), fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_f32p(view.data), count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state.
    The scalars come first."""
    var block = call[].block
    var q = slot[].components
    var d = slot[].cols
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != _SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the kernel approximation scalars block is twelve float64 words")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        if Int(words[unsafe_offset=0]) != Int(slot[].params[0]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the scalars block holds another kernel approximation kind")
        slot[].clear()
        slot[].gamma = words[unsafe_offset=3]
        slot[].components = Int(words[unsafe_offset=5])
        slot[].cols = Int(words[unsafe_offset=6])
        slot[].sweeps = Int(words[unsafe_offset=7])
        slot[].sigma = words[unsafe_offset=8]
        slot[].scale = words[unsafe_offset=9]
    elif _nystroem(slot) and block == _B_FIRST:
        slot[].first = _copy_f32(call[].x, q * d, "components_")
    elif _nystroem(slot) and block == _B_FIRST + 1:
        if not call[].x.dense_host(MEMBER_I32) or call[].x.rows * call[].x.cols != q:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the component_indices_ block is a dense host int32 view of " + String(q)
                + " words")
        slot[].indices = List[Int32](length=max(1, q), fill=Int32(0))
        if q > 0:
            unsafe_memcpy(dest=slot[].indices.unsafe_ptr(),
                src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=q)
    elif _nystroem(slot) and block == _B_FIRST + 2:
        slot[].second = _copy_f32(call[].x, q * q, "normalization_")
    elif _nystroem(slot) and block == _B_FIRST + 3:
        slot[].third = _copy_f32(call[].x, q, "eigenvalues_")
    elif _nystroem(slot) and block == _B_FIRST + 4:
        slot[].fourth = _copy_f32(call[].x, q * q, "eigenvectors_")
    elif not _nystroem(slot) and block == _B_FIRST:
        slot[].first = _copy_f32(call[].x, d * q, "random_weights_")
    elif not _nystroem(slot) and block == _B_FIRST + 1:
        slot[].second = _copy_f32(call[].x, q, "random_offset_")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var complete = q > 0 and d > 0 and len(slot[].first) > 0 and len(slot[].second) > 0
    if _nystroem(slot):
        complete = complete and len(slot[].third) > 0 and len(slot[].fourth) > 0 and len(slot[].indices) > 0
    if not complete:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _name(slot) + " state needs every block of its kind")
    slot[].fitted = True


def _kernel_approx_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # TEST_ROWS: `_x` tests X at fit and transform (no y, no weights).
        # NOTICES: Nystroem's n_components clamp (RBFSampler's are always empty).
        var bits = (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_TEST_ROWS
            | MEMBER_CAN_NOTICES)
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear2): a GPU
        # image whose transforms read X by address (flags bit 3) reads THE
        # FOLD X WORD (`_upload_checked`); `_fold_op`, `_route_fold`. Lane
        # vdf-scope-linear3: only where EVERY operation reads it (Nystroem's
        # fit by address too, flags bit 2).
        if _route_fold(call):
            bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            # THE DEVICE HAND-OFF (lane w29-device-io): the same fit and transform read a hand-off X (below); lane w1042:
            # and the same transforms leave their output in a hand-off dst (kernel_methods/estimator.mojo `fold_x_emit`)
            bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
        # (lock word), the arena cache (lock), the device pools and download stages (core/device_pool.mojo,
        # core/staged_download.mojo: per context, locked), the API tables; RBFSampler's resident scan stage
        # (kernel_methods/rbf_resident.mojo `_RBF_STAGE`) is taken out by a call under the slot's lock word and given
        # back, keyed by context (lane lock-audit-b: it was one unlocked pair shared by every device's calls). So its
        # C calls take no process lock.
        return bits | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        if call[].param_count != _PARAMS or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kernel approximation member takes " + String(_PARAMS) + " parameters")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        var words = List[Float64](length=_PARAMS, fill=0.0)
        for i in range(_PARAMS):  # small-loop(the member's parameter words)
            words[i] = source[unsafe_offset=i]
        if words[0] != 0.0 and words[0] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown kernel approximation member kind")
        if Int(words[1]) == KM_KERNEL_PRECOMPUTED:
            raise Error("mojolearn: Nystroem does not support kernel='precomputed'")
        # The door's public words (km_door_run `km_check_components`), with the member's estimator name.
        km_check_components(Int(words[6]), String("Nystroem") if words[0] == 0.0 else String("RBFSampler"))
        call[].state = _mint(words^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # transform: float32 x n_components. A fitted state answers its own
        # width; without one RBFSampler answers n_components from its NEW
        # words, while Nystroem's width is chosen by the fit
        # (min(n_components, rows)) and is refused in words.
        if call[].flags != MEMBER_OP_TRANSFORM:
            member_unsupported("a kernel approximation member", call[].flags)
        var width = 0
        if call[].state != 0:
            var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            if held[].fitted:
                width = held[].components
            elif not _nystroem(held):
                width = Int(held[].params[6])
        elif call[].param_count == _PARAMS and call[].params:
            var named = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
            if named[unsafe_offset=0] == 1.0:
                width = Int(named[unsafe_offset=6])
        if width == 0:
            # lane w3-core: the words carry the core's marker (core/member_present_entry.mojo _WIDTH_AFTER_FIT), so a
            # fit_transform ask is presented as a RESULT the fit sizes (was refused before the fit in every adapter)
            raise Error("NotFittedError: This Nystroem instance is not fitted yet (its output width is known after its fit)")
        call[].out_cols = width
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if member_is_handoff(call[].x) and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
        # THE DEVICE HAND-OFF (lane w29-device-io): the slot's fold word, read by the provider `_fold_op` feeds
        if not _route_fold(call):
            raise Error("TypeError: a " + _name(slot) + " member reads a hand-off X only on a GPU route whose fit and "
                        + "transforms read X by address")
        var saved = member_handoff_enter(call, _name(slot), True)  # MEMBER_CAN_TEST_ROWS: its entries test X
        try:
            if operation == MEMBER_OP_FIT:
                _fit(slot, call)
            else:
                _transform(slot, call)
        finally:
            saved.restore(call)
        return 0
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM)):
        _fold_op(slot, call, operation)
        return 0
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        _transform(slot, call)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def kernel_approx_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of Nystroem and RBFSampler (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        var dst = MemberHandedDst(call, operation, "kernel approximation")  # (lane w1042; one compare for a host dst)
        var word = 0
        try:
            word = _kernel_approx_member(operation, address)
        finally:
            dst.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def kernel_approx_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's kernel approximation member entry. One line in
    each kernel methods image's module initialization."""
    member_publish[MEMBER_FAMILY_KERNEL_APPROX](mode, vendor, publisher, kernel_approx_member_v2)
