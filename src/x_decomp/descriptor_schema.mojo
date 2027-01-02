# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The operations of the x_decomp entry, in the shape of x_neighbors/descriptor_schema.mojo: an operation count
# and the operation ids. Each column has one `abi("C")` dispatch function over the shared NativeDescriptorCall ABI
# (core/native_descriptor_abi.mojo): x_decomp/descriptor_device.mojo and x_decomp/descriptor_host.mojo, named by the
# family's route rows. Device ids (the x_decomp pool's) travel in the integer span; host buffers in the address span;
# float scalars, rounded to float32 by the entry, in the Float64 span.
from x_decomp.descriptor_mani_schema import XD_MANI_OPERATION_END, xd_is_mani_op, xd_mani_schema
from core.device_route import descriptor_vendor_answer as xd_vendor_code  # lane dedup-core: the one body

comptime XD_MODE = 0           # -> GLOBAL_NUMERIC_MODE of the image
comptime XD_CAPABILITIES = 1   # -> XD_CAP_* bits
# Host-address operations (both images; the image's own executor).
comptime XD_EW = 2             # a: [a, b, c, dst]  i: [op, count, d, lb, bm, lc, cm]  f: [s]
comptime XD_GEMM = 3           # a: [a, b, c]       i: [m, k, n, ta, tb]
comptime XD_COLSUM = 4         # a: [a, dst]        i: [n, d]
comptime XD_ROWSUM = 5         # a: [a, dst]        i: [n, d]
comptime XD_SQDIST = 6         # a: [a, b, dst]     i: [na, nb, d, kind]       f: [pw]
comptime XD_MOVE = 7           # a: [src, idx, dst] i: [op, count, a1, a2, a3, ist, ioff, nsrc, ndst, nidx]
# Device-resident operations (GPU image only; the host image refuses them).
comptime XD_DEV_ALLOC = 8      # i: [n]                    -> id
comptime XD_DEV_FREE = 9       # i: [id]
comptime XD_DEV_UPLOAD = 10    # a: [src]  i: [id, n]
comptime XD_DEV_DOWNLOAD = 11  # a: [dst]  i: [id, n]
comptime XD_DEV_EW = 12        # i: [a, b, c, dst, op, count, d, lb, bm, lc, cm]  f: [s]
comptime XD_DEV_GEMM = 13      # i: [a, b, c, m, k, n, ta, tb]
comptime XD_DEV_COLSUM = 14    # i: [a, dst, n, d]
comptime XD_DEV_ROWSUM = 15    # i: [a, dst, n, d]
comptime XD_DEV_SQDIST = 16    # i: [a, b, dst, na, nb, d, kind]  f: [pw]
comptime XD_DEV_MOVE = 17      # i: [src, idx, dst, op, count, a1, a2, a3, ist, ioff, nsrc, ndst, nidx]
# Isomap.transform's geodesic gather-min (row N295): for each neighbor rank
# a < nn, rows im[t * nn + a] of D (dc columns, dn words; im holds imn
# words) plus column a of SQ (q x nn), folded by MIN into G (q x dc),
# exactly the take_rows / take_cols / ew ADD / ew MIN sequence the kit made
# with seven crossings per rank. -> the id of G (q x n), caller-owned.
comptime XD_DEV_ISO_GATHER_MIN = 18  # i: [d, im, sq, q, dc, nn, one, dn, imn]
# XD_DEV_UPLOAD with X's finite test on the device over the uploaded words
# (lane a8d-device-x-decomp-manifold, 2026-11-09): -> 0 when every word is
# finite, 1 when one is NaN or infinite (read at the upload's own
# synchronisation; the caller refuses). Replaces the host scan before the
# manifold kit's resident upload (bindings/mani_kit.mojo from_snapshot).
comptime XD_DEV_UPLOAD_FINITE = 19  # a: [src]  i: [id, n]
# Existing TSQR/SVD primitives used by the typed LinearRegression owner.
comptime XD_FLAGS = 20        # -> existing idn_flags_run route bits
comptime XD_TSQR_R = 21       # a: [x, y, r] i: [rows, cols, nrhs, keep]  (keep: returns the factorization's owner handle)
comptime XD_OLS_TSQR_R = 22   # a: [x, y, r, mean, ymean] i: [rows, cols]
comptime XD_ORDER = 23        # a: [x, dst] i: [n]
comptime XD_DEV_REDUCE = 24   # i: [x, dst, n, op]
comptime XD_DEV_ORDER = 25    # i: [x, skip, dst, count, n, negate, has_skip]
comptime XD_SVD = 26          # a: [x, s, v] i: [rows, cols]
comptime XD_DEV_SVD = 27      # a: [s, v] i: [x, rows, cols]
comptime XD_RANK = 28         # a: [s] i: [n] f: [rtol]
comptime XD_ORTH_DIAG = 29    # a: [x, diag] i: [rows, cols]
comptime XD_DEV_ORTH_DIAG = 30 # a: [diag] i: [x, dst, rows, cols]
comptime XD_GEQRF = 31        # a: [x, tau] i: [rows, cols]
comptime XD_ORGQR = 32        # a: [h, tau, q] i: [rows, cols, k, qc]
comptime XD_VENDOR = 33       # -> xd_vendor_code(compiled vendor)
# The remaining operations of the decomposition kit (bindings/decomp_kit_native.mojo
# DecompKit), lane calltable-prep-decomp 2026-11-11: each is the body of the
# `*_py` door the kit called by name (providers/python/x_decomp_api_pyapi.mojo,
# x_decomp_select_ops_pyapi.mojo, x_decomp_resident_pyapi.mojo,
# x_decomp_select_dev_pyapi.mojo, x_decomp_qfix_pyapi.mojo,
# x_decomp_s_linalg_fast_pyapi.mojo) on typed words: the same checks, the same
# float32 rounding of scalars, the same typed entry. An operation whose door a
# binding does not register refuses there (the kit tests the entry's presence
# first, as before).
comptime XD_RAND = 34          # a: [dst] i: [count, seed, stream, kind]
comptime XD_LU = 35            # a: [a, piv(int32), info] i: [n]
comptime XD_LU_SOLVE = 36      # a: [lu, piv(int32), b] i: [n, nrhs, trans]
comptime XD_EIGH = 37          # a: [a, w, v] i: [n, uplo]
comptime XD_LASSO_ROWS = 38    # a: [g, q, w, its] i: [n, k, max_iter, positive] f: [alpha, tol]
comptime XD_LARS_ROWS = 39     # a: [g, q, w, na] i: [n, k, m, nnz]
comptime XD_OMP_ROWS = 40      # a: [g, q, w, na] i: [n, k, nnz]
comptime XD_LU_AUX = 41        # a: [lu, piv(int32), pm, im, diag, stats] i: [n, clamp]
comptime XD_ABSMAX_SIGN = 42   # a: [a, dst] i: [n, d, by_col]
comptime XD_REDUCE = 43        # a: [a, dst] i: [count, op]
comptime XD_SELECT_SMALLEST = 44  # a: [x, sel, mask(int32)] i: [m, h]
comptime XD_ARGMIN_ALL = 45    # a: [x, dst] i: [n]
comptime XD_LU_RESID = 46      # a: [a, x, b, r] i: [n, nrhs]   (GPU image, LU_QFIX builds)
comptime XD_S_FLAGS = 47       # -> s_flags_run() (GPU image; 0 on the host image)
comptime XD_QFIX_FLAGS = 48    # -> the qfix bits (GPU image; 0 on the host image)
comptime XD_DEV_RAND = 49      # i: [dst, count, seed, stream, kind]
comptime XD_DEV_ABSMAX = 50    # i: [a, dst, n, d, by_col]
comptime XD_DEV_LU = 51        # a: [piv(int32), info] i: [a, lu, n]          (IDN_LU_RESIDENT)
comptime XD_DEV_LU_AUX = 52    # a: [piv(int32), pm, im, diag, stats] i: [lu, n, clamp]  (IDN_LU_RESIDENT)
comptime XD_DEV_CODE_ROWS = 53 # i: [g, q, w, kind, n, k, a, b] f: [alpha, tol]  (IDN_CODE_RESIDENT)
comptime XD_DEV_EIGH_TO = 54   # i: [a, w, v, n, uplo]                         (IDN_EIGH_RESIDENT)
comptime XD_DEV_ARGMIN_ALL = 55  # i: [a, dst, cnt, n]
comptime XD_DEV_SELECT_SMALLEST = 56  # i: [a, sel, mask, n, h]
# lane pyout-decomp-linalg (2026-11-11): the solver and owner doors the
# native decomposition owners (bindings/{als,dict_learning,mcd,pls,linalg_decomp}_native.mojo)
# called as Python entries of the binding module (`kit.entries[...]`).
# Implemented in x_decomp/descriptor_owner_ops.mojo (both images) and
# x_decomp/descriptor_owner_device.mojo / descriptor_owner_host.mojo.
# An "out" address is a host word the operation writes (int64 or float64).
comptime XD_ALS_FIT = 57          # a: [c, x, y, losses(f64), loop ns out(int64; 0: none)] i: [n, m, f, iterations, use_cg, cg_steps, calc_loss, c's pool id (-1: a[0])] f: [reg]
comptime XD_TOPN_DESC = 58        # a: [x, skip (0: none), dst(int32)] i: [m, n]       -> count
comptime XD_GATHER = 59           # a: [src, idx(int32), dst] i: [count]
comptime XD_MCD = 62              # a: [x, loc, cov, sup (0 / 1), dist] on the host, 0 on a GPU image, i: [n, d, h, seed, n_sub, n_ss, h_sub, n_trials, n_m, h_m, n_best_m, then on a GPU image the pool ids of the same five, on the host -1, groups (0: one search; else x is that many runs of n rows, loc and cov hold a row and a d x d each and sup and dist are not asked)] -> the searches whose determinant rose
comptime XD_DICT_LEARNING = 60    # a: [x, code, d, errs(f64), ne out(int64)] i: [n, m, nc, algo, max_iter, enc_iter, pos_dict, pos_code, seed, nnz, max_no_imp, x's pool id (-1: a[0]), the code's pool id (-1: a[1])] f: [alpha, tol] -> ii
comptime XD_DICT_MINIBATCH = 61   # a: [x, d, A out (nc x nc f32; 0: none), B out (m x nc f32; 0: none), resample count out (int64; 0: none)] i: [the first 11 words of XD_DICT_LEARNING, bs, n_steps] f: [alpha, tol] -> steps (lane w520-s3: the inner statistics out, kept for partial_fit)
comptime XD_CONSISTENCY_FACTOR = 63  # a: [dst out(f64)] f: [p, num, den]
comptime XD_CHI2_QUANTILE = 64    # a: [dst out(f64)] f: [dof, upper]
comptime XD_PLS_FIT = 65          # a: [x, y, xw, yw, xs, ys, xl, yl, its(int32), nits out(int64)] i: [n, px, q, nc, max_iter, mode_b, norm_y, canonical, svd_algo, x pool id, y pool id (-1: a[0] / a[1]; lane vdf-scope-pls)] f: [tol] -> done
comptime XD_LU_GESV = 66          # a: [a, b, info] i: [n, nrhs]
comptime XD_DEV_LU_FACTOR = 67    # a: [a, lu, piv(int32), info] i: [ia, ilu, ipv, n]   (LU_RESIDENT_ENTRIES)
comptime XD_DEV_LU_SOLVE = 68     # a: [b, x] i: [ilu, ipv, ia, n, nrhs, refine]        (LU_RESIDENT_ENTRIES)
comptime XD_RANDOMIZED_SVD = 69   # a: [x, u, s, vt] i: [rows, cols, nc, oversamples, iterations, auto, transpose, flip_sign, seed, deferred, x id, u id, s id, vt id, normalizer] (an id >= 0, lane vdf-linalg7: that pool id in place of the address, which is unread; GPU images only)
#: XD_RANDOMIZED_SVD's flip_sign word when the call asks for the range finder alone, u its basis (lane w818;
#: x_decomp/randomized_svd_owner.mojo randomized_range_finder_run)
comptime RSVD_RANGE = 2
#: The last int word: power_iteration_normalizer, the code of its word in core/schema (PCA, TruncatedSVD, randomized_svd,
#: randomized_range_finder): what each product of a power iteration becomes. 'auto' (0) and 'QR' (1) orthonormalize it,
#: 'LU' takes the L of its LU factorization, 'none' leaves it
comptime RSVD_NORMALIZER_AUTO = 0
comptime RSVD_NORMALIZER_LU = 2
comptime RSVD_NORMALIZER_NONE = 3
#: In that word's place, PCA's svd_solver='arpack' and TruncatedSVD's algorithm='arpack': no sketch and no power iteration, the
#: basis is the Lanczos bidiagonalization's (x_decomp/pca_randomized.mojo `lanczos_range_body`), and the iterations word is
#: the float32 bits of its tolerance. No public spelling of power_iteration_normalizer has this code
comptime RSVD_LANCZOS = 4
# lane entangled-kits (2026-11-12): the order_small doors the linalg kit
# (core/linalg_ops_kit_run.mojo) called as Python entries
# (`x_decomp_order_small`, `x_decomp_dev_order_small`), appended.
comptime XD_ORDER_SMALL = 70      # a: [x, dst] i: [n]
comptime XD_DEV_ORDER_SMALL = 71  # i: [x, dst, n]
# lane entangled-decompkit (2026-11-12): the TSQR doors linalg.qr / svd
# (bindings/linalg_ops_decomp.mojo) still called as Python entries
# (`x_decomp_tsqr_q`, `x_decomp_r_signs`), appended.
comptime XD_TSQR_Q = 72           # a: [c, q] i: [m, n, k, owner]   (frees the owner XD_TSQR_R returned; k == 0 frees only)
comptime XD_R_SIGNS = 73          # a: [r, c] i: [n]
# lane dw-decomp (2026-11-21): the FastICA, FactorAnalysis,
# LatentDirichletAllocation and random projection drivers their native doors
# (bindings/{ica,fa,lda,rp}_native_*.mojo) called as Python entries of the
# binding module (`x_decomp_ica_fit`, ..., `x_decomp_rp_project`: one boxed
# parameter list and one float list per call), appended. Typed requests and
# their packing: core/decomp_factor_api.mojo; bodies:
# x_decomp/descriptor_factor_ops.mojo (both images, one generic body).
comptime XD_ICA_FIT = 74          # a: [x, w_init (0: drawn), components, mixing, whitening, mean, sources, loop ns out(int64; 0: none), unmixing W out (nc x nc f32; 0: none; lane w520-s3a), history (0: none)] i: [n, d, nc, whiten, seed, algorithm, fun, max_iter, project, whiten_solver (0 eigh, 1 svd), X pool id] f: [alpha, tol] -> n_iter
comptime XD_ICA_PROJECT = 75      # a: [x, matrix, mean, dst] i: [inverse, n, width, rows, whiten]
comptime XD_FA_FIT = 76           # a: [x, psi0, components, noise, mean, loglike(f64), loop ns out] i: [n, d, nc, max_iter, rotation, randomized (svd_method), iterated_power, seed, X pool id] f: [tol] -> n_iter
comptime XD_FA_QUERY = 77         # a: [x, components, noise, mean, dst, value out(f64)] i: [op, n, d, nc]
comptime XD_LDA = 78              # a: [x, comps in, exp in, comps out, exp out, dst, draw inout(int64), n_batch_iter inout(int64), value out(f64)] i: [op, n, v, nc, fresh, flag, max_iter, online, batch_size, max_doc_update_iter, seed, evaluate_every, refusal (0 fit, 1 partial_fit, 2 transform)] f: [doc prior, topic prior, offset, decay, mean_change_tol, total samples, perp_tol] -> n_iter
comptime XD_RP_FIT = 79           # a: [x, components, inverse] i: [n, d, kc, sparse, seed, inverse, fused_ok] f: [density] -> first non-finite index or -1
comptime XD_RP_PROJECT = 80       # a: [x, matrix, dst] i: [m, d, rows, tiled (0 plain, 1 tiled, 2 tiled and X untested, 3 no product: the pseudo-inverse of the matrix (the components, d x rows) into dst, rows x d, X unread), matrix pool id (-1: none), X pool id (-1: none; lane vdf-scope-neural3: X then is that id's words and a[0] is unread)] -> 1 when X was flagged non-finite
# lane vdf-linalg2 (2026-11-24): linalg.qr's geqrf, orgqr and R cut on pool ids
# (x_decomp/resident_qr.mojo), so h, tau, Q and R stay on the device and each
# result is downloaded once (were XD_GEQRF / XD_ORGQR host-address round trips
# and the door's host `_lin_triu`). GPU image only; the host image refuses them.
comptime XD_DEV_GEQRF = 81        # i: [a, h, tau, rows, cols]           -> min(rows, cols)
comptime XD_DEV_ORGQR = 82        # i: [h, tau, q, rows, cols, k, qc]
comptime XD_DEV_TRIU = 83         # i: [h, dst, r, c]   (dst r x c: the first r rows of h, below the diagonal zero)
# lane vdf-linalg6 (2026-11-24): a training device array (core/train_dev_pool.mojo handle) into the pool and back,
# device to device, and the TSQR on pool ids (x_decomp/resident_train.mojo), so linalg.eigh / qr / svd read a
# TrainDeviceArray in place on the host input's route. GPU image only (identical); the host image refuses them.
comptime XD_DEV_FROM_TRAIN = 84   # i: [train handle, dst id, n]
comptime XD_DEV_TO_TRAIN = 85     # i: [src id, train handle, n]
comptime XD_DEV_TSQR_R = 86       # a: [r (read when r id < 0)] i: [x id, rows, cols, keep, r id (-1: host r), b id, nrhs]  -> the owner handle with keep, else cols + nrhs
comptime XD_DEV_TSQR_Q = 87       # a: [c (read when c id < 0)] i: [owner, c id (-1: host c), q id, m, n, k]  (frees the owner)
# lane vdf-linalg7 (2026-11-24): the device operand's finite test, qr's R signs on pool ids, solve's gesv and the
# resident LU pair (factor, solve) with every operand on a pool id (x_decomp/resident_train.mojo,
# x_decomp/s_linalg_fast.mojo), so solve / lstsq / randomized_svd / sparse_encode read a TrainDeviceArray in place and
# qr / svd keep the TSQR's R on the device. GPU images (identical and fast); the host image refuses them.
comptime XD_DEV_FINITE = 88       # i: [id, n]  -> 0 every word finite, 1 otherwise
comptime XD_DEV_R_SIGNS = 89      # i: [r id, c id, n]
comptime XD_DEV_LU_GESV = 90      # a: [info] i: [a id, b id, x id, n, nrhs]
comptime XD_DEV_LU_FACTOR_IN = 91 # a: [info] i: [ia (holds A), ilu, ipv, n]   (LU_RESIDENT_ENTRIES)
comptime XD_DEV_LU_SOLVE_IN = 92  # i: [ilu, ipv, ia, ib, ix, n, nrhs, refine]  (LU_RESIDENT_ENTRIES)
comptime XD_DEV_TOPN_ROWS = 93    # i: [s id, skip id, ids id, scores id, rows, m, w, skip mode]  (select_dev.mojo)
# lane w520-s3 (2026-12-20): MiniBatchDictionaryLearning.partial_fit's one step (x_decomp/dictl.mojo `minibatch_partial_run`,
# dictl_dev.mojo `minibatch_partial_dev_run`), an owner operation (`xd_is_owner_op`)
comptime XD_DICT_MB_PARTIAL = 94  # a: [x, d (in/out), A (in/out, nc x nc f32), B (in/out, m x nc f32), resample count (in/out int64)] i: [the first 11 words of XD_DICT_LEARNING, step] f: [alpha, tol] -> 1
# lane w530-t13 (2026-12-20): linalg.norm's and linalg.cond's reduction, a host-address operation on both executors
# (x_decomp/norm_cell.mojo; HostExec / DevExec `norm_reduce`): dst[o * inner + i] = the kind's norm of
# x[(o * length + k) * inner + i] over k (kind: norm_cell NORM_*; p the float32 order of NORM_POWP) -> count
comptime XD_NORM = 95             # a: [x, dst] i: [outer, length, inner, kind] f: [p]
# audit w743a (2026-12-23): one fused pass of a BernoulliRBM step (x_decomp/rbm_cells.mojo has the phases and their
# operands), on the image's own column: the nine operand words are host addresses on the host image and pool ids on a
# GPU image (one launch, enqueued)
comptime XD_RBM_PHASE = 96        # i: [phase, the nine operand words, rows, batch, k, d, seed, stream] f: [rate] -> cells
# lane w778 (2026-12-23): an identity made on the device (x_decomp/resident_qr.mojo `dev_eye_run`). GPU images only.
comptime XD_DEV_EYE = 97          # i: [dst id, r, c]
# lane w778: linalg.lu of one square matrix, split from the factorization's own buffers (x_decomp/s_linalg_fast.mojo
# `dev_lu_answers_run`; want: x_decomp/lu_rect.mojo LUR_P_*). -1: a is not finite. GPU images only.
comptime XD_DEV_LU_ANSWERS = 98   # a: [a, l, u, p] i: [ilu, ipv, n, permute, want]   (LU_RESIDENT_ENTRIES)
# lane w844 (2026-12-24): the column order of linalg.qr's pivoting (x_decomp/pivot_order.mojo), a host-address operation on
# both executors: the n columns of x (m x n; pairs 2: interleaved complex64) in the order they are taken (n words) -> n.
# At most `steps` are (lane w1236). A tolerance of 0 or more: none past a remaining part of that times the first one's length, and
# how many were in word n; below 0: no such test and no such word
comptime XD_PIVOT_ORDER = 99      # a: [x, order(int32)] i: [m, n, pairs (1, 2), steps] f: [tolerance]
# lane w890 (2026-12-25): a function lent a matrix where it lies on the device (the schema's "device_read"; x_decomp/
# resident_lent.mojo): the lent words into the pool, a pool matrix into the answer's own device memory. GPU images only.
# (100 was XD_DEV_LEND, the lend of the family's context for one call: deleted by lane w898, the family's context is the
# session's queue, core/session_queue.mojo. The number is not given again.)
comptime XD_DEV_FROM_LENT = 101   # i: [device address, dst id, n]       (one copy)
comptime XD_DEV_TO_LENT = 102     # i: [src id, device address, n]       (published: core/nan_canon.mojo's one NaN word)
# (103 and 104 were the finite test of lent words and the fill of an answer: core/lent_call.mojo `lent_finite`, `lent_fill`
# for every family since lane w928. The numbers are not given again.)
# the host-address operations' launches on pool ids, for the steps a host operand takes between two host addresses
comptime XD_DEV_SVD_TO = 105      # i: [a, s, vt, m, n]                  (XD_DEV_SVD, s descending and Vt left on the device)
comptime XD_DEV_PART = 106        # i: [src, dst, n, part (XD_PART_*)]   (the part of a square matrix a function reads)
comptime XD_DEV_CHOL = 107        # i: [a, l, n]                         -> 0, or the leading minor that is not positive definite
comptime XD_DEV_TRSM = 108        # i: [a, b, x, n, nrhs, lower, trans, unit]
comptime XD_DEV_CHO_SOLVE = 109   # i: [l, b, x, n, nrhs]
comptime XD_DEV_NORM = 110        # i: [x, dst, outer, length, inner, kind] f: [p]   (XD_NORM)
# (111 was a factorization and transposed solve in one: x_decomp/lu_told.mojo keeps the factor, XD_DEV_LU_SOLVE_IN solves)
comptime XD_DEV_PERMUTE = 112     # i: [src, dst, nd, eight output extents, eight input strides]
comptime XD_DEV_PIVOT_ORDER = 113 # a: [order(int32)] i: [x, m, n, pairs (1, 2), steps] f: [tolerance]     (XD_PIVOT_ORDER)
comptime XD_DEV_SVDVALS = 114     # i: [x, s, m, n]                      (linalg.svdvals' body, a tall x)
comptime XD_DEV_QR_R = 115        # i: [x, r, m, n]                      (linalg.qr(mode='r')'s body, a tall x)
# XD_DEV_GEMM of a run of rows inside a larger matrix (a batch of X), read in place
comptime XD_DEV_GEMM_AT = 116     # i: [a, b, c, m, k, n, ta, tb, a's first word, b's first word]
# One half-step of alternating least squares over the listed entries of a matrix (x_decomp/als_cells.mojo; an owner operation,
# `xd_is_owner_op`): every row of x from the other side's rows y. The seven operand words are addresses in the image's own memory
# (host words on the host image, device words on a GPU image, where the launches are queued and not waited for): the entries'
# numbers (f32), the n + 1 offsets and the places (int32), y, Y'Y (unread by ALS_RATED), x, the scratch of `most` rows
# (`als_listed_words` each). weights: ALS_RAISED or ALS_RATED. cg steps: 0 the exact solve, else that many from the rows x holds
comptime XD_ALS_ROWS = 117        # i: [numbers, offsets, places, y, yty, x, scratch, most, n, f, weights, cg steps] f: [reg, alpha] -> n
# lane S10e (2027-01-02): float32 words as binary64 ones (XD_WIDE beside them, as every operation of binary64 words)
comptime XD_WIDEN = 118           # a: [src (float32), dst (binary64)] i: [n]
comptime XD_DEV_WIDEN = 119       # i: [src id (float32), dst id (binary64), n]
#: ADDED TO AN OPERATION'S CODE: its matrices hold binary64 numbers, two float32 words of the pool each, its counts are counts of numbers, its
#: float span is taken as it is given, and index lists (XD_MOVE's) stay float32. x_decomp/wide_ops.mojo (host) and
#: wide_device.mojo serve the operations they name and refuse the others by name
comptime XD_WIDE = 1 << 12
#: XD_DEV_PART's part
comptime XD_PART_SYM_LOWER = 0   # the symmetric matrix of the lower triangle
comptime XD_PART_SYM_UPPER = 1
comptime XD_PART_LOWER = 2        # that triangle, zero elsewhere
comptime XD_PART_UPPER = 3
comptime XD_PART_DIAGONAL = 4
comptime XD_PART_TRIDIAGONAL = 5
# lane entangled-mkit (2026-11-12): the manifold kit's operations 120 ..
# XD_MANI_OPERATION_END - 1 (above every operation here, 0 .. 119) (x_decomp/descriptor_mani_schema.mojo).
comptime XD_OPERATION_COUNT = XD_MANI_OPERATION_END

comptime XD_CAP_HOST = 1       # the host-address operations
comptime XD_CAP_RESIDENT = 2   # the device-resident operations
# The image registers `x_decomp_dev_svd` (IDN_SVD_RESIDENT): the kits read
# this bit instead of probing the module namespace for the entry.
comptime XD_CAP_DEV_SVD = 4

# x_decomp/cells.mojo and moves.mojo codes the fused operation uses (the same
# values bindings/mani_kit.mojo spells as OP_* / MV_*).
comptime XD_CELL_ADD = 0
comptime XD_CELL_MIN = 31
comptime XD_MV_TAKE_ROWS = 0
comptime XD_MV_TAKE_COLS = 4


def xd_schema(op: Int) -> Int:
    """The counts each operation takes, exactly, packed in one word: addresses | integers << 16 | floats << 32
    (each written beside its return); -1 for an unknown operation.

    One word and no raise on purpose (2026-12-06). This table returned Tuple[Int, Int, Int] from a raising
    function; in the core C library (mojo build --emit shared-lib) `xd_validate_call` then read a third element of
    2 for operations whose row says 0 (operation 22 "takes 5, 2 and 2 floats", operation 33 "takes 0, 0 and 2
    floats (got 0, 0, 0)"), in some builds and not in others of nearly the same source, refusing every
    LinearRegression / Ridge fit through C. The same table in an executable and in the Python images read right.
    Evidence: ~/mojolearn-evidence/build-20261205/fam1-integ-f049f32821/capi-smoke.log, integ-edeac8bf1e/."""
    if op == XD_MODE or op == XD_CAPABILITIES:
        return 0  # (0, 0, 0)
    if op == XD_EW:
        return 4295426052  # (4, 7, 1)
    if op == XD_GEMM:
        return 327683  # (3, 5, 0)
    if op == XD_COLSUM or op == XD_ROWSUM:
        return 131074  # (2, 2, 0)
    if op == XD_SQDIST:
        return 4295229443  # (3, 4, 1)
    if op == XD_MOVE:
        return 655363  # (3, 10, 0)
    if op == XD_DEV_ALLOC or op == XD_DEV_FREE:
        return 65536  # (0, 1, 0)
    if op == XD_DEV_FROM_LENT or op == XD_DEV_TO_LENT or op == XD_DEV_CHOL:
        return 196608  # (0, 3, 0)
    if op == XD_DEV_SVD_TO or op == XD_DEV_CHO_SOLVE:
        return 327680  # (0, 5, 0)
    if op == XD_DEV_PART or op == XD_DEV_SVDVALS or op == XD_DEV_QR_R:
        return 262144  # (0, 4, 0)
    if op == XD_DEV_TRSM:
        return 524288  # (0, 8, 0)
    if op == XD_DEV_NORM:
        return 4295360512  # (0, 6, 1)
    if op == XD_DEV_GEMM_AT:
        return 655360  # (0, 10, 0)
    if op == XD_DEV_PERMUTE:
        return 1245184  # (0, 19, 0)
    if op == XD_DEV_PIVOT_ORDER:
        return 4295294977  # (1, 5, 1)
    if op == XD_DEV_UPLOAD or op == XD_DEV_DOWNLOAD or op == XD_DEV_UPLOAD_FINITE:
        return 131073  # (1, 2, 0)
    if op == XD_DEV_EW:
        return 4295688192  # (0, 11, 1)
    if op == XD_DEV_GEMM:
        return 524288  # (0, 8, 0)
    if op == XD_DEV_COLSUM or op == XD_DEV_ROWSUM:
        return 262144  # (0, 4, 0)
    if op == XD_DEV_SQDIST:
        return 4295426048  # (0, 7, 1)
    if op == XD_DEV_MOVE:
        return 851968  # (0, 13, 0)
    if op == XD_DEV_ISO_GATHER_MIN:
        return 589824  # (0, 9, 0)
    if op == XD_FLAGS or op == XD_VENDOR:
        return 0  # (0, 0, 0)
    if op == XD_TSQR_R or op == XD_ORGQR:
        return 262147  # (3, 4, 0)
    if op == XD_OLS_TSQR_R:
        return 131077  # (5, 2, 0)
    if op == XD_ORDER:
        return 65538  # (2, 1, 0)
    if op == XD_DEV_REDUCE:
        return 262144  # (0, 4, 0)
    if op == XD_DEV_ORDER:
        return 458752  # (0, 7, 0)
    if op == XD_SVD:
        return 131075  # (3, 2, 0)
    if op == XD_DEV_SVD:
        return 196610  # (2, 3, 0)
    if op == XD_RANK:
        return 4295032833  # (1, 1, 1)
    if op == XD_ORTH_DIAG or op == XD_GEQRF:
        return 131074  # (2, 2, 0)
    if op == XD_DEV_ORTH_DIAG:
        return 262145  # (1, 4, 0)
    if op == XD_RAND:
        return 262145  # (1, 4, 0)
    if op == XD_LU:
        return 65539  # (3, 1, 0)
    if op == XD_LU_SOLVE:
        return 196611  # (3, 3, 0)
    if op == XD_EIGH:
        return 131075  # (3, 2, 0)
    if op == XD_LASSO_ROWS:
        return 8590196740  # (4, 4, 2)
    if op == XD_LARS_ROWS:
        return 262148  # (4, 4, 0)
    if op == XD_OMP_ROWS:
        return 196612  # (4, 3, 0)
    if op == XD_LU_AUX:
        return 131078  # (6, 2, 0)
    if op == XD_ABSMAX_SIGN:
        return 196610  # (2, 3, 0)
    if op == XD_REDUCE:
        return 131074  # (2, 2, 0)
    if op == XD_SELECT_SMALLEST:
        return 131075  # (3, 2, 0)
    if op == XD_ARGMIN_ALL:
        return 65538  # (2, 1, 0)
    if op == XD_LU_RESID:
        return 131076  # (4, 2, 0)
    if op == XD_S_FLAGS or op == XD_QFIX_FLAGS:
        return 0  # (0, 0, 0)
    if op == XD_DEV_RAND or op == XD_DEV_ABSMAX:
        return 327680  # (0, 5, 0)
    if op == XD_DEV_LU:
        return 196610  # (2, 3, 0)
    if op == XD_DEV_LU_AUX:
        return 196613  # (5, 3, 0)
    if op == XD_DEV_CODE_ROWS:
        return 8590458880  # (0, 8, 2)
    if op == XD_DEV_EIGH_TO:
        return 327680  # (0, 5, 0)
    if op == XD_DEV_ARGMIN_ALL:
        return 262144  # (0, 4, 0)
    if op == XD_DEV_SELECT_SMALLEST:
        return 327680  # (0, 5, 0)
    if op == XD_ALS_FIT:
        return 4295491589  # (5, 8, 1)
    if op == XD_ALS_ROWS:
        return 8590721024  # (0, 12, 2)
    if op == XD_TOPN_DESC:
        return 131075  # (3, 2, 0)
    if op == XD_GATHER:
        return 65539  # (3, 1, 0)
    if op == XD_DICT_LEARNING:
        return 8590786565  # (5, 13, 2)
    if op == XD_DICT_MINIBATCH:
        return 8590786565  # (5, 13, 2)
    if op == XD_DICT_MB_PARTIAL:
        return 8590721029  # (5, 12, 2)
    if op == XD_MCD:
        return 1114117  # (5, 17, 0)
    if op == XD_CONSISTENCY_FACTOR:
        return 12884901889  # (1, 0, 3)
    if op == XD_CHI2_QUANTILE:
        return 8589934593  # (1, 0, 2)
    if op == XD_PLS_FIT:
        return 4295688202  # (10, 11, 1)  # int words 9 / 10: the centred X / Y pool ids, -1 none (lane vdf-scope-pls)
    if op == XD_LU_GESV:
        return 131075  # (3, 2, 0)
    if op == XD_DEV_LU_FACTOR:
        return 262148  # (4, 4, 0)
    if op == XD_DEV_LU_SOLVE:
        return 393218  # (2, 6, 0)
    if op == XD_RANDOMIZED_SVD:
        return 983044  # (4, 15, 0)
    if op == XD_ORDER_SMALL:
        return 65538  # (2, 1, 0)
    if op == XD_DEV_ORDER_SMALL:
        return 196608  # (0, 3, 0)
    if op == XD_DEV_GEQRF:
        return 327680  # (0, 5, 0)
    if op == XD_DEV_ORGQR:
        return 458752  # (0, 7, 0)
    if op == XD_DEV_TRIU:
        return 262144  # (0, 4, 0)
    if op == XD_DEV_EYE:
        return 196608  # (0, 3, 0)
    if op == XD_DEV_LU_ANSWERS:
        return 327684  # (4, 5, 0)
    if op == XD_DEV_FROM_TRAIN or op == XD_DEV_TO_TRAIN:
        return 196608  # (0, 3, 0)
    if op == XD_DEV_TSQR_R:
        return 458753  # (1, 7, 0)
    if op == XD_DEV_TSQR_Q:
        return 393217  # (1, 6, 0)
    if op == XD_DEV_FINITE:
        return 131072  # (0, 2, 0)
    if op == XD_DEV_R_SIGNS:
        return 196608  # (0, 3, 0)
    if op == XD_DEV_LU_GESV:
        return 327681  # (1, 5, 0)
    if op == XD_DEV_LU_FACTOR_IN:
        return 262145  # (1, 4, 0)
    if op == XD_DEV_LU_SOLVE_IN or op == XD_DEV_TOPN_ROWS:
        return 524288  # (0, 8, 0)
    if op == XD_TSQR_Q:
        return 262146  # (2, 4, 0)
    if op == XD_R_SIGNS:
        return 65538  # (2, 1, 0)
    # The last int word of ICA_FIT, ICA_PROJECT, FA_FIT and FA_QUERY (lane vdf-scope-neural3): X's resident pool
    # id (a fold the XDecomp member took on the device), -1: X is a[0].
    if op == XD_ICA_FIT:
        return 8590655498  # (10, 11, 2): address 9 store_history's FitHistory, 0 none (lane w530-t11b); int word 9
                           # the whitening's solver (lane w768), X's pool id after it
    if op == XD_ICA_PROJECT:
        return 393220  # (4, 6, 0)
    if op == XD_FA_FIT:
        return 4295557127  # (7, 9, 1): int words 5 to 7 the randomized method, its power iterations and seed (w749b)
    if op == XD_FA_QUERY:
        return 327686  # (6, 5, 0)
    if op == XD_LDA:
        # int word 13: X's resident pool id, -1 none (lane vdf-scope-neural3); address 9: store_history's FitHistory,
        # 0 none (lane w530-t11b)
        return 30065688586  # (10, 14, 7)
    if op == XD_RP_FIT:
        return 4295426051  # (3, 7, 1)
    if op == XD_NORM:
        return 4295229442  # (2, 4, 1)
    if op == XD_PIVOT_ORDER:
        return 4295229442  # (2, 4, 1)
    if op == XD_RBM_PHASE:
        return 4296015872  # (0, 16, 1)
    if op == XD_RP_PROJECT:
        return 393219  # (3, 6, 0)
    if op == XD_WIDEN:
        return 65538  # (2, 1, 0)
    if op == XD_DEV_WIDEN:
        return 196608  # (0, 3, 0)
    if xd_is_mani_op(op):
        return xd_mani_schema(op)
    return -1


def xd_validate_call(op: Int, na: Int, ni: Int, nf: Int, result: Int) raises:
    var want = xd_schema(op - XD_WIDE if op >= XD_WIDE else op)
    if want < 0:
        raise Error("x_decomp native ABI: unknown operation " + String(op))
    var want_a = want & 65535
    var want_i = (want >> 16) & 65535
    var want_f = (want >> 32) & 65535
    if na != want_a or ni != want_i or nf != want_f:
        raise Error("x_decomp native ABI: operation " + String(op) + " takes " + String(want_a)
                    + " addresses, " + String(want_i) + " integers and " + String(want_f) + " floats"
                    + " (got " + String(na) + ", " + String(ni) + ", " + String(nf) + ")")
    if result == 0:
        raise Error("x_decomp native ABI: null result address")


def xd_wide_refused(op: Int) -> Error:
    """The refusal of an operation asked of binary64 words (XD_WIDE) that has no such form."""
    return Error("NotImplementedError: x_decomp: operation " + String(op) + " of the kit has no float64 form: its kernels are float32 ones")


def xd_dim(v: Int) raises -> Int:
    """The `_n` bound of the `*_py` doors: a dimension in [0, 2^31 - 1]."""
    if v < 0 or v > 2147483647:
        raise Error("x_decomp: dimension out of range")
    return v


# xd_vendor_code: deleted by lane dedup-core (2026-12-10); the one body is core/device_route.mojo
# `descriptor_vendor_answer`, imported above under this name.
