# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINALG STACK'S COARSE ENTRIES (sub-lane split-stack-linalg, 2026-12-08; seam ids 200-249 in
core/seam_ids_linalg.mojo). The families that use the linalg stack (x_decomp, the gemm linalg table, the TSQR
tables) reach it through these names only where the call is COARSE: an entry table a route row hands a member (every
later member call is one indirect call through the EntryRef it builds, as before), a capability word read once per
route, a whole randomized PCA fit. In the single library they are the direct references and calls, inlined
(@always_inline: the same code as before, no call added). A split build stages
capi/split/front/x_decomp/seam_linalg.mojo over this file: the same names, each answered by the linalg unit
(capi/split/unit_linalg.mojo, SPLIT_OP_SEAM), so the cluster, decomposition and linear units compile none of the
stack's executors, tables or kernels.

WHEN EACH IS CALLED: the entries and words once per route (a state's construction: core/member_route_rows_fam2e.mojo,
_fam2d.mojo, _own.mojo) or function plan (core/function_rows_f3a.mojo, _f3b.mojo: once per function per process);
the PCA fits once per fit (decomposition/decomp_host_impl.mojo, decomposition/impl/pca_owner.mojo). None is called per
row, element, iteration or call of a fitted model: the whole loop of each stays on the stack's side.

THE LEAVES (linked directly by the families, not through here: hot inner calls or words, small modules): the
x_decomp cells, eigh_scale, rr, jacobi_par, jacobi2, pca_mle kernels, the dense eigensolves (eigh_ops, eigh_ops_host,
rr_solve) a family runs on its own context inside its fit, the Cholesky kernels (cholesky/checks/potrf, trsm,
cholesky/host/chol_oracle, cholesky/estimator, logdet_fold) a GP / mixture / geostat / CSP fit runs per iteration,
and the word modules (descriptor_schema, descriptor_mani_schema, tsvd_run, resident_flags, pool_slot, nmf_words,
core/seam_ids_linalg, gemm/linalg_native_abi)."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the ids the split form and the linalg unit use (imported here too so tools/ops/capi_split.py's staging walk, which
# starts at the route rows, stages the leaf both of them read)
from core.seam_ids_linalg import SEAM_LINALG_ENTRY
from x_decomp.kpca_native_api import kpca_native_v1
from x_decomp.cells import F32Ptr
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.descriptor_device import x_decomp_device_v1
from x_decomp.member_store import x_decomp_store_v1
from x_decomp.host import HostExec
from x_decomp.device import DevExec
from x_decomp.pca_randomized import NoRDev, pca_randomized_fit_run
from x_decomp.pca_randomized_dev import DevRDev
from x_decomp.ipca_owner import NoIpcaDev
from x_decomp.ipca_owner_dev import DevIpcaDev
from x_decomp.decomp_owner_host import HostDecomp
from x_decomp.decomp_owner_dev import DevDecomp
from x_decomp.tsvd_native_decomp import TSVDDecompKernels, tsvd_decomp_native_v1
from x_decomp.ipca_native_provider import ipca_native_v1
from x_decomp.nmf_native_provider import nmf_native_v1
from x_decomp.kpca_native_provider import KPCAEigenKernels
from x_decomp.tsqr_descriptor_host import x_linear_tsqr_host_v1
from x_decomp.tsqr_descriptor_device import x_linear_tsqr_device_v1
from gemm.host.linalg_dispatch import linalg_native_v1 as linalg_native_host_v1
from gemm.linalg_dispatch import linalg_native_v1 as linalg_native_device_v1


@always_inline
def seam_xd_table() raises -> NativeDescriptorCall:
    """x_decomp's operations table of this column (x_decomp_host_v1 / x_decomp_device_v1). Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = x_decomp_host_v1
        return call
    else:
        var call: NativeDescriptorCall = x_decomp_device_v1
        return call


@always_inline
def seam_xd_store() raises -> NativeDescriptorCall:
    """x_decomp's member store (x_decomp_store_v1: the device pool as a scope transport). Once per route."""
    var call: NativeDescriptorCall = x_decomp_store_v1
    return call


@always_inline
def seam_tsvd_decomp() raises -> NativeDescriptorCall:
    """The TruncatedSVD decomp provider of this column. Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = tsvd_decomp_native_v1[HostExec, NoRDev, False]
        return call
    else:
        var call: NativeDescriptorCall = tsvd_decomp_native_v1[DevExec, DevRDev, True]
        return call


@always_inline
def seam_tsvd_decomp_caps() raises -> Int:
    """TSVDDecompKernels[<this column's>].capabilities() (a compile-time word). Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return TSVDDecompKernels[HostExec, NoRDev, False].capabilities()
    else:
        return TSVDDecompKernels[DevExec, DevRDev, True].capabilities()


@always_inline
def seam_tsvd_decomp_qfix() raises -> Int:
    """TSVDDecompKernels[<this column's>].qfix() (a compile-time word). Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return TSVDDecompKernels[HostExec, NoRDev, False].qfix()
    else:
        return TSVDDecompKernels[DevExec, DevRDev, True].qfix()


@always_inline
def seam_ipca() raises -> NativeDescriptorCall:
    """The IncrementalPCA provider of this column. Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = ipca_native_v1[HostExec, NoRDev, False, NoIpcaDev]
        return call
    else:
        var call: NativeDescriptorCall = ipca_native_v1[DevExec, DevRDev, True, DevIpcaDev]
        return call


@always_inline
def seam_nmf() raises -> NativeDescriptorCall:
    """The NMF provider of this column. Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = nmf_native_v1[HostExec, NoRDev, False, HostDecomp]
        return call
    else:
        var call: NativeDescriptorCall = nmf_native_v1[DevExec, DevRDev, True, DevDecomp]
        return call


@always_inline
def seam_kpca_eigen() raises -> NativeDescriptorCall:
    """KernelPCA's eigensolver and reductions on this column's x_decomp kernels. Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = kpca_native_v1[KPCAEigenKernels[HostExec, NoRDev, False, HostDecomp]]
        return call
    else:
        var call: NativeDescriptorCall = kpca_native_v1[KPCAEigenKernels[DevExec, DevRDev, True, DevDecomp]]
        return call


@always_inline
def seam_linalg_native() raises -> NativeDescriptorCall:
    """The linalg operations table of this column (gemm's `linalg_native_v1`). Once per route or function plan."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = linalg_native_host_v1
        return call
    else:
        var call: NativeDescriptorCall = linalg_native_device_v1
        return call


@always_inline
def seam_linear_tsqr() raises -> NativeDescriptorCall:
    """LinearRegression's TSQR table of this column (x_decomp/tsqr_descriptor_*.mojo). Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = x_linear_tsqr_host_v1
        return call
    else:
        var call: NativeDescriptorCall = x_linear_tsqr_device_v1
        return call


@always_inline
def seam_pca_randomized_fit_host(
    x: Int, components_out: Int, mean_out: Int, variance_out: Int, ratio_out: Int, singular_out: Int,
    rows: Int, cols: Int, components: Int, oversamples: Int, iterations: Int, auto_iterations: Bool, seed: Int,
    finite_word: Int, normalizer: Int,
) raises -> Float64:
    """`pca_randomized_fit_run[HostExec, NoRDev, False]` (the whole randomized fit on the host executor; the
    arrays by address). Once per fit."""
    return pca_randomized_fit_run[HostExec, NoRDev, False](
        F32Ptr(unsafe_from_address=x), F32Ptr(unsafe_from_address=components_out),
        F32Ptr(unsafe_from_address=mean_out), F32Ptr(unsafe_from_address=variance_out),
        F32Ptr(unsafe_from_address=ratio_out), F32Ptr(unsafe_from_address=singular_out),
        rows, cols, components, oversamples, iterations, auto_iterations, seed, finite_word, normalizer=normalizer,
    )


@always_inline
def seam_pca_randomized_fit_device(
    x: Int, components_out: Int, mean_out: Int, variance_out: Int, ratio_out: Int, singular_out: Int,
    rows: Int, cols: Int, components: Int, oversamples: Int, iterations: Int, auto_iterations: Bool, seed: Int,
    finite_word: Int, x_dev: Int, normalizer: Int,
) raises -> Float64:
    """`pca_randomized_fit_run[DevExec, DevRDev, True]` (the whole randomized fit on the device executor, on the
    x_decomp pool's context; `x_dev` X's resident pool id or -1). Once per fit; a GPU column only."""
    return pca_randomized_fit_run[DevExec, DevRDev, True](
        F32Ptr(unsafe_from_address=x), F32Ptr(unsafe_from_address=components_out),
        F32Ptr(unsafe_from_address=mean_out), F32Ptr(unsafe_from_address=variance_out),
        F32Ptr(unsafe_from_address=ratio_out), F32Ptr(unsafe_from_address=singular_out),
        rows, cols, components, oversamples, iterations, auto_iterations, seed, finite_word, x_dev, normalizer,
    )
