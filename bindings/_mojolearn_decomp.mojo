# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the PCA and TruncatedSVD kernels (release family decomp).

These entries left `bindings/_mojolearn_estimators.mojo` for this binding (lane
binding-split-2, 2026-11-28): that binding held DBSCAN, KernelDensity, PCA,
TruncatedSVD and the linear estimators together, so a change to any of the
three release families (linear, cluster, decomp) rebuilt and re-recorded all of
them. Every entry below is the estimators binding's, character for character,
under the same Python-visible name; the read-back probes are this binding's own
(`decomp_vendor`, `decomp_numeric_mode`), and the PCA and TruncatedSVD member
entry (core/decomposition_member.mojo) is published here at init.

Compiled with the estimators binding's flags (a `darwin_metal1` member, as that
binding is), so the kernels compile as they did there. The process DeviceContext
they launch on is the one they launched on in the estimators binding: the slot
named "MojolearnEstimatorsContext*V3" (decomposition/mojolearn_decomp_run.mojo),
a named SharedSlot, one per process whichever binary creates it.

Arrays cross as borrowed NumPy addresses; all device buffers live for one call
and no pointer is retained past the return, except the resident TruncatedSVD
components a lease owns (decomposition/tsvd_resident_state.mojo).
"""
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.native_owner_registry_run import native_owner_no_pins
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
# The refusals of removed PCA/TruncatedSVD/DBSCAN/KernelDensity defines stay in the linear guards
# (core/experiment_guards_linear.mojo, the record): a removed define is read by no code, so this binding
# asserts its own family's guards only (one family module per binding, tools/experiment_guards.py).
from decomposition.mojolearn_decomp_run import (
    _DEVCTX_SLOT, _pca_whiten_pointer, _pca_whiten_dims, _pca_whiten_device,
    _publish_decomposition_member,
)
# `_f32_ptr` of the estimators binding (glm/mojolearn_estimators_run.mojo) was a
# one-line call of `core.hostptr.f32_ptr`; the moved entries call it directly.
from core.hostptr import f32_ptr as _f32_ptr
from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule
from decomposition.pca_native_device import PCA_DEVICE_API
from decomposition.tsvd_native_device import TSVD_DEVICE_API
from bindings.device_plan_binding_pack import device_plan_log_binding, device_plan_native_api_v1_binding
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor

from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR

from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
# THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): these exports drive device work themselves (no
# core entry yet): each holds the device's lock inside its GIL release (door-level; to core with the Python pass)
from core.device_work_lock import DeviceWorkHold, device_work_entry

from decomposition.estimator import (
    inverse_transform_host,
    pca_fit_host,
    pca_fit_full_host,
    pca_transform_host,
    tsvd_explained_host,
    tsvd_fit_explained_host,
    tsvd_fit_host,
    tsvd_transform_host,
)
# Device-resident TruncatedSVD components (lane ne1-a-decomp-resident, N351).
from decomposition.tsvd_resident_state import (
    TsvdResidentLease,
    tsvd_resident_lease_open,
    tsvd_resident_stats_words,
    tsvd_transform_resident_device,
    tsvd_inverse_resident_device,
)
from decomposition.impl.linalg.detail.svd_full import pca_full_validate
from decomposition.impl.pca_owner import pca_randomized_owned
from decomposition.pca_ops_entry_device import PCA_OPS_DEVICE_API, pca_ops_device_v1, pca_fit_owned_device_run
from core.decomp_entry_table_pca import pca_ops_publish
from core.neighbors_entry_table import NeighborsEntryKey, neighbors_vendor_word
from bindings.py_balanced import py_setattr
from core.estimators_impl import (
    pca_whiten_overlap_check,
)


def pca_fit_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    mean_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    singular_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Fit PCA and write its five public arrays; return noise variance."""
    if len(params) != 3:
        raise Error("pca_fit: params must contain n_rows, n_features, n_components")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var mp = _f32_ptr(Int(py=mean_addr))
    var ep = _f32_ptr(Int(py=explained_addr))
    var rp = _f32_ptr(Int(py=ratio_addr))
    var sp = _f32_ptr(Int(py=singular_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    var noise = Float64(0.0)
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        noise = pca_fit_host(
            ctx, xp, cp, mp, ep, rp, sp, nr, nf, nc
        )
        ctx.synchronize()
        hold.give()
    return PythonObject(noise)


def pca_fit_full_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    mean_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    singular_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Additive R-SVD fit export; same five outputs as pca_fit.

    This exposes existing arithmetic, not a new numerical certificate.
    Validate its tall-matrix contract before creating a device context.
    """
    if len(params) != 3:
        raise Error("pca_fit_full: params must contain n_rows, n_features, n_components")
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    pca_full_validate(nr, nf, nc)
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var mp = _f32_ptr(Int(py=mean_addr))
    var ep = _f32_ptr(Int(py=explained_addr))
    var rp = _f32_ptr(Int(py=ratio_addr))
    var sp = _f32_ptr(Int(py=singular_addr))
    var noise = Float64(0.0)
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        noise = pca_fit_full_host(ctx, xp, cp, mp, ep, rp, sp, nr, nf, nc)
        ctx.synchronize()
        hold.give()
    return PythonObject(noise)


def pca_transform_binding(
    x_addr: PythonObject,
    mean_addr: PythonObject,
    components_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    if len(params) != 3:
        raise Error("pca_transform: params must contain 3 values")
    var xp = _f32_ptr(Int(py=x_addr))
    var mp = _f32_ptr(Int(py=mean_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    # Returns X's finite status word (0 = finite), tested on the device after
    # the upload (lane a6; the door defers its finite scan to this entry).
    var status: Int32
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        status = pca_transform_host(ctx, xp, mp, cp, op, nr, nf, nc)
        hold.give()
    return PythonObject(Int(status))


def _pca_whiten_apply(
    input_addr: PythonObject,
    mean_addr: PythonObject,
    components_addr: PythonObject,
    singular_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
    inverse: Bool,
) raises -> PythonObject:
    # Additive ABI only: the unwhitened transform exports keep their arity
    # and arithmetic. All host input checks precede the DeviceContext.
    if len(params) != 4:
        raise Error("PCA whitening params require rows, features, components, fit_rows")
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    var nfit = Int(py=params[3])
    _pca_whiten_dims(nr, nf, nc, nfit)
    var input_count = nr * (nc if inverse else nf)
    var output_count = nr * (nf if inverse else nc)
    var xa = Int(py=input_addr)
    var ma = Int(py=mean_addr)
    var ca = Int(py=components_addr)
    var sa = Int(py=singular_addr)
    var oa = Int(py=out_addr)
    var xp = _pca_whiten_pointer(xa, input_count)
    var mp = _pca_whiten_pointer(ma, nf)
    var cp = _pca_whiten_pointer(ca, nc * nf)
    var sp = _pca_whiten_pointer(sa, nc)
    var op = _pca_whiten_pointer(oa, output_count)
    pca_whiten_overlap_check(xa, ma, ca, sa, oa, input_count, nf, nc, output_count)
    # cpu2-l6-bindings: the finiteness and sign refusals of every input
    # and of the output run as device scans of the resident buffers
    # (`device_checks=True`), never as host walks of the caller's arrays.
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        _pca_whiten_device(xp, mp, cp, sp, op, nr, nf, nc, nfit, inverse)
        hold.give()
    return PythonObject(0)


def pca_whiten_transform_binding(
    x_addr: PythonObject, mean_addr: PythonObject,
    components_addr: PythonObject, singular_addr: PythonObject,
    out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    return _pca_whiten_apply(
        x_addr, mean_addr, components_addr, singular_addr, out_addr, params, False)


def pca_whiten_inverse_transform_binding(
    scores_addr: PythonObject, components_addr: PythonObject,
    singular_addr: PythonObject, mean_addr: PythonObject,
    out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    return _pca_whiten_apply(
        scores_addr, mean_addr, components_addr, singular_addr, out_addr, params, True)


def tsvd_fit_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    singular_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Fit tSVD. Only components and singular values are claimed.
    An OPTIONAL last param (lane a7d) of 1 asks for X's finite status word over the entry's own upload, returned instead of 0 (the door refuses a nonzero word)."""
    if len(params) != 3 and len(params) != 4:
        raise Error("tsvd_fit: params must contain 3 values")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var sp = _f32_ptr(Int(py=singular_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    var test = len(params) == 4 and Int(py=params[3]) != 0
    var word = List[Int32](length=1, fill=Int32(0))
    var word_addr = Int(word.unsafe_ptr()) if test else 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        tsvd_fit_host(ctx, xp, cp, sp, nr, nf, nc, word_addr)
        ctx.synchronize()
        hold.give()
    return PythonObject(Int(word[0]) if test else 0)


def tsvd_explained_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """TruncatedSVD's explained_variance_ and explained_variance_ratio_
    (`tsvd_explained_host`): params `n_rows, n_features, n_components`."""
    if len(params) != 3:
        raise Error("tsvd_explained: params must contain 3 values")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var ep = _f32_ptr(Int(py=explained_addr))
    var rp = _f32_ptr(Int(py=ratio_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        tsvd_explained_host(ctx, xp, cp, ep, rp, nr, nf, nc)
        ctx.synchronize()
        hold.give()
    return PythonObject(0)


def tsvd_fit_explained_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    singular_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`tsvd_fit` then `tsvd_explained` in one call (`tsvd_fit_explained_host`,
    lane fg-pca T1: one upload of X under the IDENTICAL default; the two
    calls in order under -D MOJOLEARN_IDN_TSVD_ONE_UPLOAD_OFF): params
    `n_rows, n_features, n_components`. An OPTIONAL last param (lane a7d) of 1 asks for X's finite status word over the entry's own upload, returned instead of 0 (the door refuses a nonzero word)."""
    if len(params) != 3 and len(params) != 4:
        raise Error("tsvd_fit_explained: params must contain 3 values")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var sp = _f32_ptr(Int(py=singular_addr))
    var ep = _f32_ptr(Int(py=explained_addr))
    var rp = _f32_ptr(Int(py=ratio_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    var test = len(params) == 4 and Int(py=params[3]) != 0
    var word = List[Int32](length=1, fill=Int32(0))
    var word_addr = Int(word.unsafe_ptr()) if test else 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        tsvd_fit_explained_host(ctx, xp, cp, sp, ep, rp, nr, nf, nc, word_addr)
        ctx.synchronize()
        hold.give()
    return PythonObject(Int(word[0]) if test else 0)


def tsvd_transform_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`TruncatedSVD.transform`: params n_rows, n_features, n_components.
    An OPTIONAL last param (lane a7d) of 1 asks for X's finite status word over the entry's own upload, returned instead of 0 (the door refuses a nonzero word)."""
    if len(params) != 3 and len(params) != 4:
        raise Error("tsvd_transform: params must contain 3 values")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    var test = len(params) == 4 and Int(py=params[3]) != 0
    var word = List[Int32](length=1, fill=Int32(0))
    var word_addr = Int(word.unsafe_ptr()) if test else 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        tsvd_transform_host(ctx, xp, cp, op, nr, nf, nc, word_addr)
        ctx.synchronize()
        hold.give()
    return PythonObject(Int(word[0]) if test else 0)


def tsvd_resident_lease_binding() raises -> PythonObject:
    """A new lease of this binding's TruncatedSVD store: `(owner, lease)`.
    `owner` is the native object whose destruction frees the device copy the
    lease holds; the caller keeps it as long as the copy may be used
    (bindings/fitted_resident_door.mojo)."""
    var lease = tsvd_resident_lease_open()
    var owner = PythonObject(alloc=TsvdResidentLease(lease))
    return Python.tuple(owner, PythonObject(lease))


def tsvd_resident_stats_binding() raises -> PythonObject:
    """`(live leases, kept entries, kept bytes, uploads, cap bytes)` of this
    binding's TruncatedSVD store: a test-only readout."""
    var words = tsvd_resident_stats_words()
    return Python.tuple(PythonObject(words[0]), PythonObject(words[1]), PythonObject(words[2]),
                        PythonObject(words[3]), PythonObject(words[4]))


def _tsvd_resident_params(params: PythonObject, who: String) raises -> Tuple[Int, Int, Int, Int]:
    # Lane a7d: a fifth value is the optional finite flag (read by the caller).
    if len(params) != 4 and len(params) != 5:
        raise Error(who + ": params must contain 4 values (n_rows, n_features, n_components, lease), got "
                    + String(len(params)))
    var lease = Int(py=params[3])
    if lease < 0:
        raise Error(who + ": the lease must be 0 or a lease, got " + String(lease))
    return (Int(py=params[0]), Int(py=params[1]), Int(py=params[2]), lease)


def tsvd_transform_resident_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`tsvd_transform` with `params` = its 3 values followed by the lease
    (`tsvd_resident_lease`; 0 uploads the components for this call only).
    The components are read from the lease's device copy. Returns 0, or
    with a fifth param of 1 (lane a7d) X's finite status word over the
    entry's own upload."""
    var words = _tsvd_resident_params(params, "tsvd_transform_resident")
    var xp = _f32_ptr(Int(py=x_addr))
    var c_address = Int(py=components_addr)
    var op = _f32_ptr(Int(py=out_addr))
    var test = len(params) == 5 and Int(py=params[4]) != 0
    var word = List[Int32](length=1, fill=Int32(0))
    var word_addr = Int(word.unsafe_ptr()) if test else 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        tsvd_transform_resident_device(ctx, words[3], xp, c_address, op, words[0], words[1], words[2], word_addr)
        ctx.synchronize()
        hold.give()
    return PythonObject(Int(word[0]) if test else 0)


def tsvd_inverse_transform_resident_binding(
    scores_addr: PythonObject,
    components_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """TruncatedSVD's `inverse_transform` (scores @ components, no mean) with
    `params` = (n_rows, n_features, n_components, lease); the components are
    read from the lease's device copy. Returns 0."""
    var words = _tsvd_resident_params(params, "tsvd_inverse_transform_resident")
    var zp = _f32_ptr(Int(py=scores_addr))
    var c_address = Int(py=components_addr)
    var op = _f32_ptr(Int(py=out_addr))
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        tsvd_inverse_resident_device(ctx, words[3], zp, c_address, op, words[0], words[1], words[2])
        ctx.synchronize()
        hold.give()
    return PythonObject(0)


def inverse_transform_binding(
    scores_addr: PythonObject,
    components_addr: PythonObject,
    mean_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Reconstruct scores @ components, optionally adding a PCA mean.

    params: n_rows, n_features, n_components, add_mean.
    """
    if len(params) != 4:
        raise Error("inverse_transform: params must contain 4 values")
    var zp = _f32_ptr(Int(py=scores_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var mp = _f32_ptr(Int(py=mean_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    var add_mean = Int(py=params[3]) != 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        inverse_transform_host(ctx, zp, cp, mp, op, nr, nf, nc, add_mean)
        ctx.synchronize()
        hold.give()
    return PythonObject(0)


def pca_fit_owned_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    mean_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    singular_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`PCA.fit` / `fit_transform` for the exact solvers in one call
    (decomposition/impl/pca_owner.mojo):
    the five public arrays written at n_components, the kept count chosen,
    and with an output address (0: none) X projected onto the kept
    components. params: n_rows, n_features, n_components, dense (1:
    svd_solver='full'), keep mode (0: every component, 1: the fraction, 2:
    "mle"), whiten, the fraction, and OPTIONALLY (lane a7d) a finite flag: 1
    asks for X's finite status word. Returns (kept count, noise variance),
    with the status word third when asked (0 = finite; the door refuses
    otherwise).
    UNPACK and PACK only: the body is decomposition/pca_ops_entry_device.mojo `pca_fit_owned_device_run`, which
    the PCA owned-fit table (core/decomp_entry_table_pca.mojo) also calls.
    The export remains for bindings/pca_fit_native_door.mojo,
    bindings/msel_device.mojo and python/mojolearn/host_surface.py."""
    if len(params) != 7 and len(params) != 8:
        raise Error("pca_fit_owned: params must contain n_rows, n_features, n_components, dense, keep mode, whiten, fraction")
    var test = len(params) == 8 and Int(py=params[7]) != 0
    var word = List[Int32](length=1, fill=Int32(0))
    var a: List[Int] = [Int(py=x_addr), Int(py=components_addr), Int(py=mean_addr), Int(py=explained_addr),
                        Int(py=ratio_addr), Int(py=singular_addr), Int(py=out_addr), 0,
                        Int(word.unsafe_ptr()) if test else 0]
    var p: List[Int] = [Int(py=params[0]), Int(py=params[1]), Int(py=params[2]), Int(py=params[3]),
                        Int(py=params[4]), Int(py=params[5])]
    var fraction = Float64(py=params[6])
    var kept = 0
    var noise = Float64(0.0)
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var fitted = pca_fit_owned_device_run(a, p, fraction)
        hold.give()
        kept = fitted[0]
        noise = fitted[1]
    var status = Int(word[0])
    _ = word^  # the body wrote it through its address; keep it alive past the read
    if test:
        return Python.tuple(PythonObject(kept), PythonObject(noise), PythonObject(status))
    return Python.tuple(PythonObject(kept), PythonObject(noise))


def pca_fit_randomized_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    mean_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    singular_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`PCA(svd_solver='randomized').fit` / `fit_transform` in one call
    (decomposition/impl/pca_owner.mojo `pca_randomized_owned`). params:
    n_rows, n_features, n_components, n_oversamples, power iterations, auto
    (1: iterated_power='auto'), whiten, the Philox seed mod 2^32.
    With an output address (0: none) X is projected. Returns the noise
    variance."""
    # Lane a8d: an optional ninth value, the finite flag: 1 asks for X's
    # finite status word (returned as [noise, word]; a flagged X is not fit).
    if len(params) != 8 and len(params) != 9:
        raise Error("pca_fit_randomized: params must contain rows, features, components, oversamples, iterations, auto, whiten, seed")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=components_addr))
    var mp = _f32_ptr(Int(py=mean_addr))
    var ep = _f32_ptr(Int(py=explained_addr))
    var rp = _f32_ptr(Int(py=ratio_addr))
    var sp = _f32_ptr(Int(py=singular_addr))
    var oa = Int(py=out_addr)
    var op = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=oa)  # read only when oa != 0
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var nc = Int(py=params[2])
    var oversamples = Int(py=params[3])
    var iterations = Int(py=params[4])
    var auto = Int(py=params[5]) != 0
    var whiten = Int(py=params[6]) != 0
    var s = Int(py=params[7])
    var test = len(params) == 9 and Int(py=params[8]) != 0
    var word = List[Int32](length=1, fill=Int32(0))
    var word_addr = Int(word.unsafe_ptr()) if test else 0
    var noise = Float64(0.0)
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        noise = pca_randomized_owned(
            ctx, xp, cp, mp, ep, rp, sp, nr, nf, nc, oversamples, iterations, auto, s, op, oa != 0, whiten,
            word_addr,
        )
        hold.give()
    if test:
        return Python.list(PythonObject(noise), PythonObject(Int(word[0])))
    return PythonObject(noise)


def tsvd_native_api_v1_binding() raises -> PythonObject:
    var api = TSVD_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def pca_native_api_v1_binding() raises -> PythonObject:
    var api = PCA_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_decomp.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).


def _publish_decomp_pca_ops(module: PythonObject) raises:
    # The device column of the PCA owned-fit table
    # (core/decomp_entry_table_pca.mojo): the TSNE owner's 'pca' start
    # (bindings/mani_tsne_native.mojo) calls this entry with plain values and
    # reads the key from the module attribute `decomp_pca_native_key`. The
    # `pca_fit_owned` export remains for its other callers. A build with no
    # GPU vendor ("none") publishes nothing and records no key.
    var word = neighbors_vendor_word(COMPILED_VENDOR)
    if word < 0:
        return
    var api = PCA_OPS_DEVICE_API.get_or_create_ptr()
    pca_ops_publish(NeighborsEntryKey(Int(GLOBAL_NUMERIC_MODE), word), Int(api[].entries.unsafe_ptr()),
                    pca_ops_device_v1)
    py_setattr(module, "decomp_pca_native_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(word)))


def build__mojolearn_decomp() -> PythonObject:
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_decomp")
        m.def_function[device_plan_native_api_v1_binding]("device_plan_native_api_v1")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[entry_vendor]("decomp_vendor")
        m.def_function[entry_numeric_mode]("decomp_numeric_mode")
        # The estimators binding's registrations of these entries, in its order
        # (lane binding-split-2 moved them with their bodies).
        m.def_function[pca_fit_binding]("pca_fit")
        m.def_function[pca_fit_full_binding]("pca_fit_full")
        m.def_function[pca_transform_binding]("pca_transform")
        m.def_function[pca_whiten_transform_binding]("pca_whiten_transform")
        m.def_function[pca_whiten_inverse_transform_binding]("pca_whiten_inverse_transform")
        m.def_function[tsvd_fit_binding]("tsvd_fit")
        m.def_function[tsvd_transform_binding]("tsvd_transform")
        m.def_function[tsvd_explained_binding]("tsvd_explained")
        m.def_function[tsvd_fit_explained_binding]("tsvd_fit_explained")
        m.def_function[inverse_transform_binding]("inverse_transform")
        # Device-resident TruncatedSVD components (lane ne1-a-decomp-resident).
        # The ONE registration of this type in a process (AGENTS.md part 6): it
        # moved here from the estimators binding, which no longer registers it.
        _ = m.add_type[TsvdResidentLease]("_TsvdResidentLease")
        m.def_function[tsvd_resident_lease_binding]("tsvd_resident_lease")
        m.def_function[tsvd_resident_stats_binding]("tsvd_resident_stats")
        m.def_function[tsvd_transform_resident_binding]("tsvd_transform_resident")
        m.def_function[tsvd_inverse_transform_resident_binding]("tsvd_inverse_transform_resident")
        m.def_function[pca_fit_owned_binding]("pca_fit_owned")
        m.def_function[pca_fit_randomized_binding]("pca_fit_randomized")
        m.def_function[pca_native_api_v1_binding]("pca_native_api_v1")
        m.def_function[tsvd_native_api_v1_binding]("tsvd_native_api_v1")
        var published_module = m.finalize()
        # The owner identity needs the finalized type object (Mojo 1.2 creates
        # it in finalize(); see bindings/native_owner_registry.mojo).
        register_native_owner_type[TsvdResidentLease](published_module, native_owner_no_pins)
        # The PCA and TruncatedSVD member entry (core/decomposition_member.mojo),
        # published by the estimators binding beside the linear member until lane
        # binding-split-2.
        _publish_decomposition_member()
        _publish_decomp_pca_ops(published_module)
        return published_module
    except e:
        abort(String("failed to create _mojolearn_decomp: ", e))
