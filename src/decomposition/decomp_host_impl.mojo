# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host work of the PCA and TruncatedSVD entries of the CPU column
(`bindings/_mojolearn_decomp_host.mojo`, `decomposition/pca_native_host.mojo`,
`decomposition/tsvd_native_host.mojo`, `decomposition/pca_ops_entry_host.mojo`).

Moved whole out of `glm/estimators_host_impl.mojo` by lane binding-split-2
(2026-11-28): the PCA and TruncatedSVD bodies left the estimators host binding
(release family linear) for the decomposition binding, and that file compiled
every family's host body into each binding that imported one of them. The
bodies below are that file's, character for character (lines 73-77, 112-279,
394-464 of it as it stood), so the bits are unchanged.
"""
from core.host_finite_scan import host_all_finite_f32, host_all_finite_list

from core.hostptr import f32_ptr, read_f32
from core.classical_host_predict import (
    host_pca_transform_into,
    host_pca_whiten_inverse_transform_into,
    host_pca_whiten_transform_into,
)
from core.host_predict_threads import HostF32Ptr, host_predict_task_count_work
from x_decomp.pca_full_oracle import host_pca_fit_full, host_pca_full_validate
from decomposition.impl.pca_rank import pca_rank_finish
from core.soft_f64 import sf64_from_f32
from std.memory import bitcast
from x_decomp.pca_mle import mle_scratch_words, pca_mle_rank_host
# the randomized fit is the linalg stack's coarse entry (split-stack-linalg, 2026-12-08): a whole fit, once per fit
from x_decomp.seam_linalg import seam_pca_randomized_fit_host
from x_decomp.pca_oracle import (
    host_pca_fit,
    host_pca_validate,
    host_tsvd_explained,
    host_tsvd_fit,
)
from glm.estimators_host_positive import _positive

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def host_pca_validate_first(nr: Int, nf: Int, nc: Int) raises:
    """`pca_validate` before the read, so a refused shape reads no address;
    the fit validates again on entry, the device order."""
    host_pca_validate(nr, nf, nc)


def pca_fit_host_run(
    x_address: Int, cp: _F32P, mp: _F32P, ep: _F32P, rp: _F32P, sp: _F32P,
    nr: Int, nf: Int, nc: Int,
) raises -> Float64:
    """`pca_fit` on the host: the five public arrays written, the noise
    variance returned."""
    host_pca_validate_first(nr, nf, nc)
    var x = read_f32(x_address, nr * nf)
    var fit = host_pca_fit(x, nr, nf, nc)
    for i in range(nc * nf):
        cp[unsafe_offset=i] = Float32(fit.result.components[i])
    for i in range(nc):
        ep[unsafe_offset=i] = Float32(fit.result.explained_var[i])
        rp[unsafe_offset=i] = Float32(fit.result.explained_var_ratio[i])
        sp[unsafe_offset=i] = Float32(fit.result.singular_vals[i])
    for i in range(nf):
        mp[unsafe_offset=i] = fit.mean[i]
    return fit.result.noise_var


def pca_fit_full_host_run(
    x_address: Int, cp: _F32P, mp: _F32P, ep: _F32P, rp: _F32P, sp: _F32P,
    nr: Int, nf: Int, nc: Int,
) raises -> Float64:
    """`pca_fit_full` on the host (shape already validated): the five
    public arrays written, the noise variance returned."""
    var x = read_f32(x_address, nr * nf)
    var fit = host_pca_fit_full(x, nr, nf, nc)
    for i in range(nc * nf):
        cp[unsafe_offset=i] = Float32(fit.result.components[i])
    for i in range(nc):
        ep[unsafe_offset=i] = Float32(fit.result.explained_var[i])
        rp[unsafe_offset=i] = Float32(fit.result.explained_var_ratio[i])
        sp[unsafe_offset=i] = Float32(fit.result.singular_vals[i])
    for i in range(nf):
        mp[unsafe_offset=i] = fit.mean[i]
    return fit.result.noise_var


def pca_mle_rank_host_run(ev: _F32P, d: Int, n: Int) raises -> Int:
    """Minka's MLE rank of the d-value spectrum at `ev` (n samples) on the
    host column (`pca_mle_rank_host`); its input is the exact binary64
    widening of each float32 value, two float32 words each, low first (the
    words `array('d')` held when Python built them). 0 below two values."""
    if d < 2:
        return 0
    var words = List[Float32](length=2 * d, fill=Float32(0))
    for k in range(d):  # small-loop(d: fitted component count): one spectrum value per component
        var v = sf64_from_f32(ev[unsafe_offset=k])
        words[2 * k] = bitcast[DType.float32](UInt32(v & UInt64(0xFFFFFFFF)))
        words[2 * k + 1] = bitcast[DType.float32](UInt32(v >> UInt64(32)))
    var scratch = List[Float32](length=mle_scratch_words(d), fill=Float32(0))
    var sp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    var ss = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(scratch.unsafe_ptr()))
    var rank = pca_mle_rank_host(sp, d, n, ss)
    _ = words^
    _ = scratch^
    return rank


def pca_project_host_run(
    x_address: Int, mp: _F32P, cp: _F32P, sp: _F32P, op: _F32P,
    nr: Int, nf: Int, nc: Int, whiten: Bool,
) raises:
    """`transform(X)` of the model just fitted on X, on the host: the
    `pca_transform` / `pca_whiten_transform` entries' refusals and
    arithmetic, the whitened scale from the fit's own row count. Nothing to
    write when no component is kept."""
    if whiten:
        if nr < 1 or nf < 1 or nc < 1 or nc > nf or nr < 2:
            raise Error("PCA whitening requires positive rows/features/components and fit_rows>=2")
        if nr > 2147483647 or nf > 2147483647 or nc > 2147483647:
            raise Error("PCA whitening dimensions exceed Int32")
        if nr > 2147483647 // nf or nc > 2147483647 // nf:
            raise Error("PCA whitening matrix cell count exceeds Int32")
        pca_whiten_check_host(x_address, Int(mp), Int(cp), Int(sp), Int(op), nr * nf, nf, nc, nr * nc)
        pca_whiten_host_run(x_address, Int(mp), Int(cp), Int(sp), op, nr, nf, nc, nr, nr * nf, nr * nc, False)
        return
    if nc < 1:
        return
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    host_pca_transform_into(f32_ptr(x_address), mp, cp, op, nr, nf, nc, host_predict_task_count_work(nr, 2 * nr * nf * nc))


def pca_fit_owned_host_run(
    x_address: Int, cp: _F32P, mp: _F32P, ep: _F32P, rp: _F32P, sp: _F32P,
    nr: Int, nf: Int, nc: Int, dense: Bool, keep_mode: Int, frac: Float64,
    op: _F32P, project: Bool, whiten: Bool,
) raises -> Tuple[Int, Float64]:
    """`PCA.fit` / `fit_transform` for the exact solvers as one host
    operation (the GPU binding's `decomposition/impl/pca_owner.mojo::
    pca_fit_owned`): the fit, then for a float (`keep_mode` 1) or "mle"
    (`keep_mode` 2) `n_components` the kept count and the dropped tail's
    noise variance, then with `project` X's projection at `op`. Returns
    (kept count, noise variance)."""
    if keep_mode < 0 or keep_mode > 2:
        raise Error("pca_fit_owned: unknown n_components mode")
    var noise: Float64
    if dense:
        host_pca_full_validate(nr, nf, nc)
        noise = pca_fit_full_host_run(x_address, cp, mp, ep, rp, sp, nr, nf, nc)
    else:
        noise = pca_fit_host_run(x_address, cp, mp, ep, rp, sp, nr, nf, nc)
    var keep = nc
    if keep_mode != 0:
        var keep_in = -1
        if keep_mode == 2:
            keep_in = pca_mle_rank_host_run(ep, nc, nr)
        noise = 0.0
        keep = 0
        if nc > 0:
            keep = pca_rank_finish(rp, ep, nc, keep_in, frac, noise)
    if project:
        pca_project_host_run(x_address, mp, cp, sp, op, nr, nf, keep, whiten)
    return (keep, noise)


def pca_randomized_owned_host_run(
    x_address: Int, cp: _F32P, mp: _F32P, ep: _F32P, rp: _F32P, sp: _F32P,
    nr: Int, nf: Int, nc: Int, oversamples: Int, iterations: Int, auto_iterations: Bool, seed: Int,
    op: _F32P, project: Bool, whiten: Bool, finite_word: Int, normalizer: Int,
) raises -> Float64:
    """`PCA(svd_solver='randomized').fit` / `fit_transform` on the host: the
    decomp lane's randomized driver on the host executor, then with
    `project` X's projection at `op`. Returns the noise variance.
    `finite_word` (lane a8d): as `pca_randomized_fit_run`'s."""
    var noise = seam_pca_randomized_fit_host(
        x_address, Int(cp), Int(mp), Int(ep), Int(rp), Int(sp),
        nr, nf, nc, oversamples, iterations, auto_iterations, seed, finite_word, normalizer,
    )
    if finite_word != 0 and MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] != 0:
        return 0.0
    if project:
        pca_project_host_run(x_address, mp, cp, sp, op, nr, nf, nc, whiten)
    return noise


def tsvd_fit_host_run(
    x_address: Int, cp: _F32P, sp: _F32P, nr: Int, nf: Int, nc: Int,
) raises:
    """`tsvd_fit` on the host: components and singular values written."""
    host_pca_validate_first(nr, nf, nc)
    var x = read_f32(x_address, nr * nf)
    var result = host_tsvd_fit(x, nr, nf, nc)
    for i in range(nc * nf):
        cp[unsafe_offset=i] = Float32(result.components[i])
    for i in range(nc):
        sp[unsafe_offset=i] = Float32(result.singular_vals[i])


def tsvd_fit_explained_host_run(
    x_address: Int, c_address: Int, cp: _F32P, sp: _F32P, ep: _F32P, rp: _F32P,
    nr: Int, nf: Int, nc: Int,
) raises:
    """`tsvd_fit` then `tsvd_explained` on the components just written."""
    host_pca_validate_first(nr, nf, nc)
    var x = read_f32(x_address, nr * nf)
    var result = host_tsvd_fit(x, nr, nf, nc)
    for i in range(nc * nf):
        cp[unsafe_offset=i] = Float32(result.components[i])
    for i in range(nc):
        sp[unsafe_offset=i] = Float32(result.singular_vals[i])
    host_pca_validate_first(nr, nf, nc)
    host_tsvd_explained(f32_ptr(x_address), f32_ptr(c_address), ep, rp, nr, nf, nc)


def _whiten_finite(values: List[Float32], what: String) raises:
    """`_pca_whiten_finite` of the GPU binding, over the copy this side
    reads, with the GPU binding's sentence."""
    # parallel: the one host finite scan (was a serial isfinite loop)
    if not host_all_finite_list(values):
        raise Error("PCA whitening requires finite inputs and outputs")


def _whiten_finite_ptr(values: HostF32Ptr, count: Int, what: String) raises:
    """The same finite refusal over caller-owned memory, without a copy."""
    # parallel: the one host finite scan (was a serial isfinite loop)
    if not host_all_finite_f32(values, count):
        raise Error("PCA whitening requires finite inputs and outputs")


def pca_whiten_check_host(
    xa: Int, ma: Int, ca: Int, sa: Int, oa: Int,
    input_count: Int, nf: Int, nc: Int, output_count: Int,
) raises:
    """The whitening entries' pointer refusals: every input and the output
    positive and FP32 aligned, the output overlapping no input."""
    var starts = List[Int]()
    starts.append(xa)
    starts.append(ma)
    starts.append(ca)
    starts.append(sa)
    var counts = List[Int]()
    counts.append(input_count)
    counts.append(nf)
    counts.append(nc * nf)
    counts.append(nc)
    for i in range(4):
        if starts[i] <= 0 or starts[i] % 4 != 0:
            raise Error("PCA whitening requires positive aligned FP32 pointers")
    if oa <= 0 or oa % 4 != 0:
        raise Error("PCA whitening requires positive aligned FP32 pointers")
    for i in range(4):
        if oa < starts[i] + counts[i] * 4 and starts[i] < oa + output_count * 4:
            raise Error("PCA whitening output must not overlap any input")


def pca_whiten_host_run(
    xa: Int, ma: Int, ca: Int, sa: Int, op: _F32P,
    nr: Int, nf: Int, nc: Int, nfit: Int,
    input_count: Int, output_count: Int, inverse: Bool,
) raises:
    """The whitening arithmetic with its finiteness and sign refusals
    before and the output finiteness refusal after."""
    var mu = read_f32(ma, nf)
    var components = read_f32(ca, nc * nf)
    var singular = read_f32(sa, nc)
    var xp = f32_ptr(xa)
    _whiten_finite_ptr(xp, input_count, "input")
    _whiten_finite(mu, "mean")
    _whiten_finite(components, "components")
    _whiten_finite(singular, "singular")
    for i in range(nc):
        if singular[i] < Float32(0):
            raise Error("PCA whitening singular values must be nonnegative")
    if inverse:
        host_pca_whiten_inverse_transform_into(
            xp, components, singular, mu, op, nr, nf, nc, nfit,
            host_predict_task_count_work(nr, 2 * nr * nf * nc),
        )
    else:
        host_pca_whiten_transform_into(
            xp, mu, components, singular, op, nr, nf, nc, nfit,
            host_predict_task_count_work(nr, 2 * nr * nf * nc),
        )
    _whiten_finite_ptr(op, output_count, "output")
