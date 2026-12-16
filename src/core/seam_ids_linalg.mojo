# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The linalg stack unit's seam ids and entry codes (sub-lane split-stack-linalg, 2026-12-08; range 200-249). A LEAF:
words only. Read by both forms of x_decomp/seam_linalg.mojo (the single library's direct calls and the split build's
form, capi/split/front/x_decomp/seam_linalg.mojo) and by the linalg unit's root (capi/split/unit_linalg.mojo), so the
three agree by construction."""

#: SEAM: the address of one of the stack's entry tables on this library's column (ints[1] the LINALG_ENTRY_* code;
#: addresses[0] the caller's Int that receives the thin C function's address). Once per route (a state's
#: construction) or function plan; every later call is the same indirect call through the EntryRef it builds.
comptime SEAM_LINALG_ENTRY = 200
#: SEAM: one of the stack's compile-time capability words on this column (ints[1] the LINALG_WORD_* code;
#: addresses[0] the caller's Int). Once per route.
comptime SEAM_LINALG_WORD = 201
#: SEAM: a whole randomized PCA fit (x_decomp/pca_randomized.mojo `pca_randomized_fit_run`) on the host executor
#: (ints[1 ..] its arguments; addresses[0] the caller's Float64 noise variance). Once per fit.
comptime SEAM_LINALG_PCA_RANDOMIZED_HOST = 202
#: SEAM: the same fit on the device executor (DevExec, DevRDev, resident). Once per fit; a GPU column only.
comptime SEAM_LINALG_PCA_RANDOMIZED_DEVICE = 203

# the entry tables (SEAM_LINALG_ENTRY), each the one of THIS column (host image on the CPU column, device image on a
# GPU column), as core/member_route_rows_fam2e.mojo / _fam2d.mojo / _own.mojo and core/function_rows_f3a.mojo /
# _f3b.mojo name them
#: x_decomp's operations table: x_decomp_host_v1 / x_decomp_device_v1
comptime LINALG_ENTRY_XD_TABLE = 0
#: x_decomp's member store (the device pool as a scope transport): x_decomp_store_v1
comptime LINALG_ENTRY_XD_STORE = 1
#: the TruncatedSVD decomp provider: tsvd_decomp_native_v1[HostExec, NoRDev, False] / [DevExec, DevRDev, True]
comptime LINALG_ENTRY_TSVD_DECOMP = 2
#: the IncrementalPCA provider: ipca_native_v1[HostExec, NoRDev, False, NoIpcaDev] / [DevExec, DevRDev, True, DevIpcaDev]
comptime LINALG_ENTRY_IPCA = 3
#: the NMF provider: nmf_native_v1[HostExec, NoRDev, False, HostDecomp] / [DevExec, DevRDev, True, DevDecomp]
comptime LINALG_ENTRY_NMF = 4
#: KernelPCA's eigensolver and reductions: kpca_native_v1[KPCAEigenKernels[<the column's executor, kit, decomp>]]
comptime LINALG_ENTRY_KPCA_EIGEN = 5
#: the linalg operations table: gemm/host/linalg_dispatch.mojo / gemm/linalg_dispatch.mojo `linalg_native_v1`
comptime LINALG_ENTRY_LINALG_NATIVE = 6
#: LinearRegression's TSQR table: x_decomp/tsqr_descriptor_host.mojo / _device.mojo `x_linear_tsqr_*_v1`
comptime LINALG_ENTRY_LINEAR_TSQR = 7
comptime LINALG_ENTRY_COUNT = 8

# the capability words (SEAM_LINALG_WORD)
#: TSVDDecompKernels[<this column's>].capabilities()
comptime LINALG_WORD_TSVD_DECOMP_CAPS = 0
#: TSVDDecompKernels[<this column's>].qfix()
comptime LINALG_WORD_TSVD_DECOMP_QFIX = 1
comptime LINALG_WORD_COUNT = 2
