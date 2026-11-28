# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_decomp` family: PCA and TruncatedSVD on the
host column (release family decomp).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. Moved out of
`bindings/_mojolearn_estimators_host.mojo` (lane binding-split-2, 2026-11-28),
where these entries sat beside KernelDensity, DBSCAN and the linear models, so
a change to any of those families rebuilt and re-recorded all of them. Every
entry below is that file's, character for character (its module docstring
describes them: `decomposition/host/pca_oracle.mojo`'s column mean, split-K
Gram, Jacobi and sign flip; `core/classical_host_predict.mojo`'s transform
restatements), now over `decomposition/decomp_host_impl.mojo` and
`decomposition/mojolearn_decomp_host_run.mojo`.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`bindings/_mojolearn_decomp.mojo`;
`decomp_vendor` answering "cpu", `decomp_numeric_mode`), so the PCA and
TruncatedSVD owners run unchanged on a CPU-only install through
`_backend._HOST_MODULES` (`"_mojolearn_decomp": "_mojolearn_decomp_host"`). The
read-back probes `decomp_host_*` are the host loader's
(`_backend.load_host_module`). The sabotage probe answers for the arithmetic
this binary carries (-D MOJOLEARN_HOST_SABOTAGE=1: the PCA oracle's split-K
chunks and the classical transform's dot products).
"""
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
# The PCA and TruncatedSVD refusals of removed defines live in the linear guards
# (core/experiment_guards_linear.mojo); this binding asserts them too, as the
# estimators host binding did for this code.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
# `_index`: the estimators host binding's, now the leaf both import (lane binding-split-2).
from bindings.host_estimators_index_unpack import _index
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from decomposition.pca_native_host import PCA_HOST_API
from decomposition.tsvd_native_host import TSVD_HOST_API
from decomposition.mojolearn_decomp_host_run import (
    tsvd_transform_host_words, inverse_transform_host_words, _publish_decomposition_member,
)
from decomposition.pca_ops_entry_host import PCA_OPS_HOST_API, pca_ops_host_v1, pca_fit_owned_host_run_words
from core.decomp_entry_table_pca import pca_ops_publish
from core.neighbors_entry_table import NeighborsEntryKey
from bindings.py_balanced import py_setattr

from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32
from core.host_finite_scan import host_finite_status
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, ftz
from core.classical_host_predict import (
    CLASSICAL_HOST_SABOTAGE,
    host_pca_transform_into,
    host_pca_whiten_inverse_transform_into,
    host_pca_whiten_transform_into,
)
from decomposition.host.pca_oracle import (
    PCA_ORACLE_HOST_SABOTAGE,
    host_pca_fit,
    host_pca_validate,
    host_tsvd_explained,
    host_tsvd_fit,
)
from decomposition.host.pca_full_oracle import (
    host_pca_fit_full,
    host_pca_full_validate,
)
from core.host_predict_threads import HostF32Ptr, host_list_ptr, host_predict_task_count
from core.estimators_host_positive import _positive
from decomposition.decomp_host_impl import (
    host_pca_validate_first,
    pca_fit_full_host_run,
    pca_fit_host_run,
    pca_randomized_owned_host_run,
    pca_whiten_check_host,
    pca_whiten_host_run,
    tsvd_fit_explained_host_run,
    tsvd_fit_host_run,
)


def decomp_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def decomp_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def decomp_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_decomp_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "decomp host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_decomp_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def decomp_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary folds the split-K Gram's chunks descending and walks
    every dot product descending on purpose (-D MOJOLEARN_HOST_SABOTAGE=1, the
    gate's negative control; the estimators host binding's answer for the PCA
    and TruncatedSVD arithmetic it carried)."""
    return PythonObject(CLASSICAL_HOST_SABOTAGE or PCA_ORACLE_HOST_SABOTAGE)


# The GPU binding's names, same contract.


def decomp_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def decomp_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def pca_fit_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    mean_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    singular_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`PCA.fit` (svd_solver 'auto', 'covariance_eigh', 'jacobi') on the
    host by `host_pca_fit`: the GPU binding's contract, params `n_rows,
    n_features, n_components`, the five public arrays written, the noise
    variance returned. The shape refusals are `pca_validate`'s, raised
    BEFORE anything is read."""
    if len(params) != 3:
        raise Error("pca_fit: params must contain n_rows, n_features, n_components")
    var x_address = _index(x_addr)
    var cp = f32_ptr(_index(components_addr))
    var mp = f32_ptr(_index(mean_addr))
    var ep = f32_ptr(_index(explained_addr))
    var rp = f32_ptr(_index(ratio_addr))
    var sp = f32_ptr(_index(singular_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    var noise = Float64(0.0)
    with GILReleased(Python()):
        noise = pca_fit_host_run(x_address, cp, mp, ep, rp, sp, nr, nf, nc)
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
    """`PCA.fit` with svd_solver='full' on the host by `host_pca_fit_full`
    (decomposition/host/pca_full_oracle.mojo, the pca-full-whiten lane): the
    GPU binding's contract, params `n_rows, n_features, n_components`, the
    five public arrays written, the noise variance returned. The shape
    refusals are `pca_full_validate`'s, raised BEFORE anything is read; a
    wide matrix is refused by name (the host carries the tall route only)."""
    if len(params) != 3:
        raise Error("pca_fit_full: params must contain n_rows, n_features, n_components")
    var x_address = _index(x_addr)
    var cp = f32_ptr(_index(components_addr))
    var mp = f32_ptr(_index(mean_addr))
    var ep = f32_ptr(_index(explained_addr))
    var rp = f32_ptr(_index(ratio_addr))
    var sp = f32_ptr(_index(singular_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    host_pca_full_validate(nr, nf, nc)
    var noise = Float64(0.0)
    with GILReleased(Python()):
        noise = pca_fit_full_host_run(x_address, cp, mp, ep, rp, sp, nr, nf, nc)
    return PythonObject(noise)


def tsvd_fit_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    singular_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`TruncatedSVD.fit` on the host by `host_tsvd_fit`: params `n_rows,
    n_features, n_components`; components and singular values written.
    Returns 0. An OPTIONAL last param (lane a7d) of 1 asks for X's finite status word over the entry's own upload, returned instead of 0 (the door refuses a nonzero word)."""
    if len(params) != 3 and len(params) != 4:
        raise Error("tsvd_fit: params must contain 3 values")
    var x_address = _index(x_addr)
    var cp = f32_ptr(_index(components_addr))
    var sp = f32_ptr(_index(singular_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    var test = len(params) == 4 and _index(params[3]) != 0
    var status = 0
    with GILReleased(Python()):
        if test and nr >= 1 and nf >= 1:
            # parallel: the deferred finite test of X (SIMD scan across the host's cores)
            status = Int(host_finite_status(x_address, nr * nf))
        if status == 0:
            tsvd_fit_host_run(x_address, cp, sp, nr, nf, nc)
    return PythonObject(status)


def tsvd_explained_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`TruncatedSVD`'s explained variance on the host by
    `host_tsvd_explained`: params `n_rows, n_features, n_components`;
    `n_components` values written to each output. Returns 0."""
    if len(params) != 3:
        raise Error("tsvd_explained: params must contain 3 values")
    var x_address = _index(x_addr)
    var c_address = _index(components_addr)
    var ep = f32_ptr(_index(explained_addr))
    var rp = f32_ptr(_index(ratio_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    with GILReleased(Python()):
        host_pca_validate_first(nr, nf, nc)
        host_tsvd_explained(f32_ptr(x_address), f32_ptr(c_address), ep, rp, nr, nf, nc)
    return PythonObject(0)



def tsvd_fit_explained_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    singular_addr: PythonObject,
    explained_addr: PythonObject,
    ratio_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """The GPU binding's `tsvd_fit_explained` (lane fg-pca T1) on the host:
    `host_tsvd_fit` then `host_tsvd_explained` on the components just
    written, exactly the two calls above in order (the host column has no
    upload to save). Returns 0. An OPTIONAL last param (lane a7d) of 1 asks for X's finite status word over the entry's own upload, returned instead of 0 (the door refuses a nonzero word)."""
    if len(params) != 3 and len(params) != 4:
        raise Error("tsvd_fit_explained: params must contain 3 values")
    var x_address = _index(x_addr)
    var c_address = _index(components_addr)
    var cp = f32_ptr(c_address)
    var sp = f32_ptr(_index(singular_addr))
    var ep = f32_ptr(_index(explained_addr))
    var rp = f32_ptr(_index(ratio_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    var test = len(params) == 4 and _index(params[3]) != 0
    var status = 0
    with GILReleased(Python()):
        if test and nr >= 1 and nf >= 1:
            # parallel: the deferred finite test of X (SIMD scan across the host's cores)
            status = Int(host_finite_status(x_address, nr * nf))
        if status == 0:
            tsvd_fit_explained_host_run(x_address, c_address, cp, sp, ep, rp, nr, nf, nc)
    return PythonObject(status)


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
    """`PCA.fit` / `fit_transform` for the exact solvers in one call on the
    host (core/estimators_host_impl.mojo `pca_fit_owned_host_run`):
    the five public arrays written at n_components, the kept count chosen,
    and with an output address (0: none) X projected onto the kept
    components. params: n_rows, n_features, n_components, dense (1:
    svd_solver='full'), keep mode (0: every component, 1: the fraction, 2:
    "mle"), whiten, the fraction, and OPTIONALLY (lane a7d) a finite flag: 1
    asks for X's finite status word. Returns (kept count, noise variance),
    with the status word third when asked (0 = finite; the door refuses
    otherwise).
    UNPACK and PACK only: the body is decomposition/pca_ops_entry_host.mojo `pca_fit_owned_host_run_words`, which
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
        var fitted = pca_fit_owned_host_run_words(a, p, fraction)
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
    """`PCA(svd_solver='randomized').fit` / `fit_transform` in one call on
    the host (core/estimators_host_impl.mojo `pca_randomized_owned_host_run`):
    the GPU binding's contract. params: n_rows, n_features, n_components,
    n_oversamples, power iterations, auto (1: iterated_power='auto'),
    whiten, the Philox seed mod 2^32. Returns the noise variance."""
    # Lane a8d: an optional ninth value, the finite flag: 1 asks for X's
    # finite status word (returned as [noise, word]; a flagged X is not fit).
    if len(params) != 8 and len(params) != 9:
        raise Error("pca_fit_randomized: params must contain rows, features, components, oversamples, iterations, auto, whiten, seed")
    var x_address = Int(py=x_addr)
    var cp = f32_ptr(Int(py=components_addr))
    var mp = f32_ptr(Int(py=mean_addr))
    var ep = f32_ptr(Int(py=explained_addr))
    var rp = f32_ptr(Int(py=ratio_addr))
    var sp = f32_ptr(Int(py=singular_addr))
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
        noise = pca_randomized_owned_host_run(
            x_address, cp, mp, ep, rp, sp, nr, nf, nc, oversamples, iterations, auto, s, op, oa != 0, whiten,
            word_addr,
        )
    if test:
        return Python.list(PythonObject(noise), PythonObject(Int(word[0])))
    return PythonObject(noise)


def tsvd_native_api_v1_binding() raises -> PythonObject:
    var api = TSVD_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def pca_native_api_v1_binding() raises -> PythonObject:
    var api = PCA_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def tsvd_transform_binding(
    x_addr: PythonObject,
    components_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`TruncatedSVD.transform` on the host: `out[n_rows x n_components] =
    X . components^T` by `host_tsvd_transform`. params: n_rows, n_features,
    n_components. Returns 0. An OPTIONAL last param (lane a7d) of 1 asks for X's finite status word over the entry's own upload, returned instead of 0 (the door refuses a nonzero word)."""
    if len(params) != 3 and len(params) != 4:
        raise Error("tsvd_transform: params must contain 3 values")
    var x_address = _index(x_addr)
    var c_address = _index(components_addr)
    var op = f32_ptr(_index(out_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    var test = len(params) == 4 and _index(params[3]) != 0
    var status = 0
    with GILReleased(Python()):
        status = tsvd_transform_host_words(x_address, c_address, op, nr, nf, nc, test)
    return PythonObject(status)


def pca_transform_binding(
    x_addr: PythonObject,
    mean_addr: PythonObject,
    components_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`PCA.transform` (whiten=False) on the host: center by `mean_`, then
    `out = (X - mean) . components^T` by `host_pca_transform`. params:
    n_rows, n_features, n_components. Returns X's finite status word (0 =
    every word finite: the door's deferred finite test, lane a6; a non-zero
    word means the door refuses and discards `out`). The whitened pair is
    `pca_whiten_transform` and `pca_whiten_inverse_transform` below."""
    if len(params) != 3:
        raise Error("pca_transform: params must contain 3 values")
    var x_address = _index(x_addr)
    var m_address = _index(mean_addr)
    var c_address = _index(components_addr)
    var op = f32_ptr(_index(out_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    with GILReleased(Python()):
        _positive(nr, "n_rows")
        _positive(nf, "n_features")
        _positive(nc, "n_components")
    # parallel: the deferred finite test of X (SIMD scan across the host's cores)
    var status = Int(host_finite_status(x_address, nr * nf))
    if status == 0:
        with GILReleased(Python()):
            host_pca_transform_into(
                f32_ptr(x_address), f32_ptr(m_address), f32_ptr(c_address),
                op, nr, nf, nc, host_predict_task_count(nr),
            )
    return PythonObject(status)


def inverse_transform_binding(
    scores_addr: PythonObject,
    components_addr: PythonObject,
    mean_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`PCA.inverse_transform` (whiten=False) and
    `TruncatedSVD.inverse_transform` on the host, the GPU binding's arity,
    argument order and params (n_rows, n_features, n_components, add_mean):
    `out = scores . components`, plus `mean_` when add_mean, by
    `host_inverse_transform`. The mean is read only when add_mean is set
    (TruncatedSVD passes its components as the unused mean address, as it
    does on the GPU). Returns 0."""
    if len(params) != 4:
        raise Error("inverse_transform: params must contain 4 values")
    var z_address = _index(scores_addr)
    var c_address = _index(components_addr)
    var m_address = _index(mean_addr)
    var op = f32_ptr(_index(out_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    var add_mean = _index(params[3]) != 0
    with GILReleased(Python()):
        inverse_transform_host_words(z_address, c_address, m_address, op, nr, nf, nc, add_mean)
    return PythonObject(0)


def _pca_whiten_apply(
    input_addr: PythonObject,
    mean_addr: PythonObject,
    components_addr: PythonObject,
    singular_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
    inverse: Bool,
) raises -> PythonObject:
    """`bindings/_mojolearn_estimators.mojo::_pca_whiten_apply` without the
    DeviceContext: the same params check, the same dimension refusals in the
    same words, the same overlap refusal, the same finiteness and sign
    refusals BEFORE anything is computed, the same finiteness refusal of the
    output after, and the arithmetic by `host_pca_whiten_transform` or
    `host_pca_whiten_inverse_transform`. params: n_rows, n_features,
    n_components, n_fit_rows (the FIT's row count, DEVIATION 580)."""
    if len(params) != 4:
        raise Error("PCA whitening params require rows, features, components, fit_rows")
    var nr = _index(params[0])
    var nf = _index(params[1])
    var nc = _index(params[2])
    var nfit = _index(params[3])
    if nr < 1 or nf < 1 or nc < 1 or nc > nf or nfit < 2:
        # one feature admitted with the one-column PCA fit (lane sk-kernels)
        raise Error("PCA whitening requires positive rows/features/components and fit_rows>=2")
    if nr > 2147483647 or nf > 2147483647 or nc > 2147483647 or nfit > 2147483647:
        raise Error("PCA whitening dimensions exceed Int32")
    if nr > 2147483647 // nf or nc > 2147483647 // nf:
        raise Error("PCA whitening matrix cell count exceeds Int32")
    var input_count = nr * (nc if inverse else nf)
    var output_count = nr * (nf if inverse else nc)
    var xa = _index(input_addr)
    var ma = _index(mean_addr)
    var ca = _index(components_addr)
    var sa = _index(singular_addr)
    var oa = _index(out_addr)
    pca_whiten_check_host(xa, ma, ca, sa, oa, input_count, nf, nc, output_count)
    var op = f32_ptr(oa)
    with GILReleased(Python()):
        pca_whiten_host_run(
            xa, ma, ca, sa, op, nr, nf, nc, nfit, input_count, output_count, inverse
        )
    return PythonObject(0)


def pca_whiten_transform_binding(
    x_addr: PythonObject, mean_addr: PythonObject,
    components_addr: PythonObject, singular_addr: PythonObject,
    out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """`PCA.transform` (whiten=True) on the host, the GPU binding's arity
    and argument order (x, mean, components, singular_values, out, params).
    Returns 0."""
    return _pca_whiten_apply(
        x_addr, mean_addr, components_addr, singular_addr, out_addr, params, False)


def pca_whiten_inverse_transform_binding(
    scores_addr: PythonObject, components_addr: PythonObject,
    singular_addr: PythonObject, mean_addr: PythonObject,
    out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """`PCA.inverse_transform` (whiten=True) on the host, the GPU binding's
    arity and argument order (scores, components, singular_values, mean, out,
    params). Returns 0."""
    return _pca_whiten_apply(
        scores_addr, mean_addr, components_addr, singular_addr, out_addr, params, True)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_decomp_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).


def _publish_decomp_pca_ops(module: PythonObject) raises:
    # The CPU column of the PCA owned-fit table
    # (core/decomp_entry_table_pca.mojo): the TSNE owner's 'pca' start calls
    # this entry with plain values and reads the key from the module
    # attribute `decomp_pca_native_key`. The `pca_fit_owned` export remains
    # for its other callers.
    var api = PCA_OPS_HOST_API.get_or_create_ptr()
    pca_ops_publish(NeighborsEntryKey(Int(GLOBAL_NUMERIC_MODE), 0), Int(api[].entries.unsafe_ptr()),
                    pca_ops_host_v1)
    py_setattr(module, "decomp_pca_native_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(0)))


def build__mojolearn_decomp_host() -> PythonObject:
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_decomp_host")
        module.def_function[decomp_host_numeric_mode_binding]("decomp_host_numeric_mode")
        module.def_function[decomp_host_vendor_binding]("decomp_host_vendor")
        module.def_function[decomp_host_column_binding]("decomp_host_column")
        module.def_function[decomp_host_sabotage_binding]("decomp_host_sabotage")
        module.def_function[decomp_vendor_binding]("decomp_vendor")
        module.def_function[decomp_numeric_mode_binding]("decomp_numeric_mode")
        # The estimators host binding's registrations of these entries, in its
        # order (lane binding-split-2 moved them with their bodies).
        module.def_function[pca_fit_binding]("pca_fit")
        module.def_function[pca_fit_full_binding]("pca_fit_full")
        module.def_function[tsvd_fit_binding]("tsvd_fit")
        module.def_function[tsvd_explained_binding]("tsvd_explained")
        module.def_function[tsvd_fit_explained_binding]("tsvd_fit_explained")
        module.def_function[pca_fit_owned_binding]("pca_fit_owned")
        module.def_function[pca_fit_randomized_binding]("pca_fit_randomized")
        module.def_function[pca_native_api_v1_binding]("pca_native_api_v1")
        module.def_function[tsvd_native_api_v1_binding]("tsvd_native_api_v1")
        module.def_function[tsvd_transform_binding]("tsvd_transform")
        module.def_function[pca_transform_binding]("pca_transform")
        module.def_function[pca_whiten_transform_binding]("pca_whiten_transform")
        module.def_function[pca_whiten_inverse_transform_binding]("pca_whiten_inverse_transform")
        module.def_function[inverse_transform_binding]("inverse_transform")
        var published_module = module.finalize()
        # The PCA and TruncatedSVD member entry (core/decomposition_member.mojo),
        # published by the estimators host binding beside the linear member until
        # lane binding-split-2.
        _publish_decomposition_member()
        _publish_decomp_pca_ops(published_module)
        return published_module
    except error:
        abort(String("failed to create _mojolearn_decomp_host: ", error))
