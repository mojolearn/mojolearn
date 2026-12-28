# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Typed auxiliary transport to the existing backend owners; no numerical work
# moves between devices. The common descriptor provider controls GIL/lifetimes.
from x_neighbors.graph_dev import op_leiden, op_leiden_csr, op_snn, op_paga, op_paga_csr, op_size_relabel
from x_neighbors.fp_dev import op_fp_check, op_fp_pairs, op_fp_knn, op_fp_radius_count, op_fp_radius_emit
from x_neighbors.spatial_dev import op_spatial_graph
from x_neighbors.spatial_par import sp_request_of
from x_neighbors.graph_dev import op_phenograph_graph, op_size_relabel_cut
from x_neighbors.spatial_dev import op_spatial_autocorr
from x_neighbors.spatial_autocorr import sa_request_of
from x_neighbors.spatial_dev import op_spatial_ripley
from x_neighbors.spatial_ripley import rp_request_of
from x_neighbors.spatial_dev import op_spatial_nhood, op_spatial_cooccur
from x_neighbors.spatial_nhood import nh_request_of, co_request_of
from x_neighbors.ocsvm_init import XN_OCSVM_DEV_INIT, XN_UNIT_DEV, oci_nu_hi, oci_nu_lo
from x_neighbors.ocsvm_dev import op_ocsvm_alpha_init, op_unit_ff, op_ocsvm_x, OCSVM_IDN_RES
from x_neighbors.kfeat_rng import XN_IDN_SKETCH_CTR
from x_neighbors.kfeat_dev import (
    kfeat_pcs_draw_idn, kfeat_schi2_fit_idn, kfeat_first_negative, kfeat_schi2_weights, kfeat_schi2_transform,
    XN_KFEAT_ANY, XN_FAST_SCHI2_LAZYW,
)
from x_neighbors.iter_device import op_ocsvm_labels
# Capability bit 4: this binary carries the ocsvm_labels auxiliary operation.
comptime XN_AUX_OCSVM_LABELS = True
from x_neighbors.device_ops import op_nc_labels, op_nc_proba, XN_NC_SOFTMAX64, op_lp_dense_proba
from x_neighbors.proba64_nc import NC_PROBA64
# Capability bit 5: this binary carries nc_labels and nc_proba.
comptime XN_AUX_NC_FUSED = True
# Capability bit 6: this binary carries lp_dense_proba.
comptime XN_AUX_LP_DENSE = True


# Capability bit 7 retains the existing NearestCentroid Float64 probability switch.
def xn_aux_capabilities() -> Int:
    return (Int(OCSVM_IDN_RES) | (Int(XN_OCSVM_DEV_INIT) << 1) | (Int(XN_UNIT_DEV) << 2)
            | (Int(XN_IDN_SKETCH_CTR) << 3) | (Int(XN_AUX_OCSVM_LABELS) << 4)
            | (Int(XN_AUX_NC_FUSED) << 5) | (Int(XN_AUX_LP_DENSE) << 6) | (Int(NC_PROBA64) << 7))


def xn_aux_execute(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == 3:
        return xn_aux_capabilities()
    if op == 4:
        # TOMBSTONE: MOJOLEARN_IDN_XN_SKETCH_CTR_OFF (old path: the MT19937 sketch draws in IDENTICAL; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 3ce1491344.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_SKETCH_CTR_OFF.patch; record in docs/TOMBSTONES.md.
        # The unchanged device owner validates dimensions, owns its uploads,
        # counter-based kernel, downloads and final synchronization.
        if a[0] == 0 or a[1] == 0:
            raise Error("x_neighbors_kfeat_pcs_draw_idn: null buffer address")
        kfeat_pcs_draw_idn(p[0], p[1], p[2], a[0], a[1])
        return 0
    if op == 0:
        var cv = a[0]
        var alpha = a[1]
        var n = p[0]
        if n < 0:
            raise Error("x_neighbors: a negative size was passed")
        if n > 0 and (cv == 0 or alpha == 0):
            raise Error("x_neighbors: null buffer address")
        var nu = f[0]
        op_ocsvm_alpha_init(cv, alpha, n, oci_nu_hi(nu), oci_nu_lo(nu))
        return 0
    if op == 1:
        # TOMBSTONE: MOJOLEARN_IDN_XN_UNIT_DEV_OFF (old path; XN_UNIT_DEV is True; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at bf86b83ff3.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_UNIT_DEV_OFF.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
        var v = a[0]
        var res = a[1]
        var info = a[2]
        var n = p[0]
        if n < 0:
            raise Error("x_neighbors: a negative size was passed")
        if info == 0 or (n > 0 and (v == 0 or res == 0)):
            raise Error("x_neighbors: null buffer address")
        op_unit_ff(v, res, info, n)
        return 0
    if op == 2:
        comptime if not OCSVM_IDN_RES:
            raise Error("AttributeError: x_neighbors_ocsvm_resident_idn is not exported by this binding")
        for k in range(5):  # small-loop(five admitted address and dimension words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        var gamma = Float32(f[0])
        var coef0 = Float32(f[1])
        var eps = Float32(f[2])
        op_ocsvm_x(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], gamma, coef0, p[3], eps, p[4])
        return 0
    if op == 5:
        # ocsvm_labels (lane ne3-g-svc-gp-neighbors, N369): addresses
        # (q, support rows, dual column, int32 labels), ints (n, m, d, kind,
        # degree, sign mode), floats (gamma, coef0, scale, shift, threshold).
        for k in range(4):  # small-loop(four admitted address words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
        for k in range(6):  # small-loop(six admitted dimension words)
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        op_ocsvm_labels(a[0], a[1], a[2], a[3], p[0], p[1], p[2], p[3], p[4], Float32(f[0]), Float32(f[1]),
                        Float32(f[2]), Float32(f[3]), p[5], Float32(f[4]))
        return 0
    if op == 6 or op == 7:
        # nc_labels (6) / nc_proba (7) (lane ne3-g-svc-gp-neighbors, N327):
        # addresses (q, centroids, std, prior, out), ints (n, d, classes,
        # mode). std and prior are read by the decision modes only; the
        # caller passes a live address for each.
        for k in range(5):  # small-loop(five admitted address words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
        for k in range(4):  # small-loop(four admitted dimension words)
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        # The optional fifth int (lane a8b-device-x-neighbors-rest): the host
        # address of q's finite status word (0: not asked).
        var status = p[4] if len(p) > 4 else 0
        if op == 6:
            if p[3] > 3:
                raise Error("x_neighbors nc_labels: unknown mode")
            op_nc_labels(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], p[3], status)
            return 0
        if p[3] > XN_NC_SOFTMAX64:
            raise Error("x_neighbors nc_proba: unknown mode")
        if p[3] == XN_NC_SOFTMAX64:
            comptime if not NC_PROBA64:
                raise Error("AttributeError: xn_softmax64 is not exported by this binding")
        op_nc_proba(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], p[3], status)
        return 0
    if op == 8:
        # lp_dense_proba (lane ne3-g-svc-gp-neighbors, N324): addresses
        # (q, X_, label_distributions_, proba out, int32 codes out), ints
        # (nq, n, d, classes, kind, want_codes), floats (gamma, coef0). With
        # want_codes only the codes are written, else only the proba.
        for k in range(5):  # small-loop(five admitted address words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
        for k in range(6):  # small-loop(six admitted dimension words)
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        # The optional seventh int (lane a8b-device-x-neighbors-rest): the
        # host address of q's finite status word (0: not asked).
        var status = p[6] if len(p) > 6 else 0
        op_lp_dense_proba(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], p[3], p[4], Float32(f[0]), Float32(f[1]),
                          p[5], status)
        return 0
    # Operations 9 to 12 (lane dw-neighbors-b, 2026-11-21): the chi2 samplers'
    # typed RUN (neighbors/chi2_run.mojo). Each is the body of the Python
    # export of the same owner, with that export's admission.
    if op == 9:
        # schi2_fit: addresses (random_weights_ d x nc, random_offset_ nc),
        # ints (seed & 2^32 - 1, d, n_components). The device owner checks
        # the dimensions and owns its kernel, downloads and synchronization.
        if a[0] == 0 or a[1] == 0:
            raise Error("x_neighbors_kfeat_schi2_fit_idn: null buffer address")
        kfeat_schi2_fit_idn(p[0], p[1], p[2], a[0], a[1])
        return 0
    if op == 10:
        # achi2_first_negative (FAST + Apple, XN_FAST_ACHI2_DEVSCAN): the
        # first flat index with a negative entry, -1 none, -2 not scanned.
        comptime if XN_KFEAT_ANY:
            return kfeat_first_negative(a[0], p[0])
        else:
            raise Error("AttributeError: x_neighbors_kfeat_first_negative is not exported by this binding")
    if op == 11:
        # schi2_weights (FAST + Apple, XN_FAST_SCHI2_LAZYW): addresses
        # (pending z, weights out), ints (count).
        comptime if XN_FAST_SCHI2_LAZYW:
            kfeat_schi2_weights(a[0], a[1], p[0])
            return 0
        else:
            raise Error("AttributeError: x_neighbors_kfeat_schi2_weights is not exported by this binding")
    if op == 12:
        # schi2_lazy_transform (FAST + Apple, XN_FAST_SCHI2_LAZYW): addresses
        # (x, weights or pending z, weights out or 0, offset, out), ints
        # (n, d, n_components, pending), floats (skewedness as float32).
        comptime if XN_FAST_SCHI2_LAZYW:
            kfeat_schi2_transform(p[0], p[1], p[2], p[3], a[0], a[1], a[2], a[3], a[4], f[0])
            return 0
        else:
            raise Error("AttributeError: x_neighbors_kfeat_schi2_transform is not exported by this binding")
    if op == 13 or op == 14:
        # leiden (13) / leiden_csr (14) (lane leiden-umap-1, 2026-11-28):
        # graph_par.ld_drive / ld_drive_csr on this column. Dense: addresses
        # (a n x n, int32 labels n, float32 info 2), ints (n, n_iterations
        # + 1, quality, seed & 2^32 - 1). CSR: addresses (indptr, indices,
        # vals or a length-1 dummy, labels, info), ints (n, nnz, has_vals,
        # n_iterations + 1, quality, seed & 2^32 - 1). Floats: resolution
        # (float32). n_iterations rides shifted by one so the descriptor's
        # non-negative words carry -1 ("until stable").
        var na = 3 if op == 13 else 5
        for k in range(na):  # small-loop(the operation's admitted address words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
        for k in range(len(p)):  # small-loop(the operation's dimension words)
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        if op == 13:
            # int 4: store_history's FitHistory, optional (lane w530-t11b); int 5: the asymmetric-adjacency word
            # (graph_par.LD_ASYM_*), optional: none is 0, the refusal of before
            op_leiden(a[0], a[1], a[2], p[0], p[1] - 1, p[2], p[3], Float32(f[0]), p[4] if len(p) > 4 else 0,
                      p[5] if len(p) > 5 else 0)
            return 0
        # int 6: store_history's FitHistory, optional (lane w530-t11b); int 7: the asymmetric-adjacency word, optional
        op_leiden_csr(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], p[3] - 1, p[4], p[5], Float32(f[0]),
                      p[6] if len(p) > 6 else 0, p[7] if len(p) > 7 else 0)
        return 0
    if op == 15 or op == 16 or op == 17:
        # snn (15), paga (16), paga_csr (17) (lane sc-graph-1, 2026-11-28):
        # graph_par.sn_drive / pg_drive on this column. snn: addresses
        # (indptr n + 1 or a length-1 dummy, indices nnz, out indptr n + 1,
        # out indices cap, out data cap, int32 info 2), ints (n, nnz,
        # k_uniform, cap), floats (prune, float32). paga: addresses (a n x n,
        # int32 labels n, conn c x c, tree c x c, sizes c, info 2), ints (n,
        # cap); paga_csr: addresses (indptr, indices, labels, conn, tree,
        # sizes, info), ints (n, nnz, cap). An output too small for the
        # result leaves only info written (info[1] = 1).
        var na = 6 if op != 17 else 7
        for k in range(na):  # small-loop(the operation's admitted address words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
        for k in range(len(p)):  # small-loop(the operation's dimension words)
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        if op == 15:
            op_snn(a[0], a[1], a[2], a[3], a[4], a[5], p[0], p[1], p[2], p[3], Float32(f[0]))
            return 0
        if op == 16:
            op_paga(a[0], a[1], a[2], a[3], a[4], a[5], p[0], p[1])
            return 0
        op_paga_csr(a[0], a[1], a[2], a[3], a[4], a[5], a[6], p[0], p[1], p[2])
        return 0
    if op == 18:
        # size_relabel (lane sc-graph-1): addresses (int32 labels n, in
        # place), ints (n, c): graph_par.sr_drive.
        if a[0] == 0:
            raise Error("x_neighbors: null buffer address")
        if p[0] < 0 or p[1] < 0:
            raise Error("x_neighbors: a negative size was passed")
        op_size_relabel(a[0], p[0], p[1])
        return 0
    if op >= 19 and op <= 23:
        # fingerprint operations (lane chem-graph-1, 2026-11-29;
        # x_neighbors/fp_items.mojo). fp_check (19): addresses (float32
        # counts, int32 info 1), ints (count). fp_pairs (20): addresses (x, y,
        # float32 n x m), ints (n, m, width, metric, dist). fp_knn (21):
        # addresses (x, y, float32 n x k, int32 n x k), ints (n, m, width,
        # metric, k, exclude_self). fp_radius_count (22): addresses (x, y,
        # int32 offsets n x chunks, int32 indptr n + 1, int32 info 1), ints
        # (n, m, width, metric, exclude_self), floats (radius). fp_radius_emit
        # (23): addresses (x, y, offsets, int32 columns, float32 distances),
        # ints (n, m, width, metric, exclude_self, nnz), floats (radius).
        # width is a row's packed byte count (Tanimoto) or feature count
        # (MinMax); x and y may be the same address.
        for k in range(len(a)):  # small-loop(the operation's admitted address words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
        for k in range(len(p)):  # small-loop(the operation's dimension words)
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        if op == 19:
            op_fp_check(a[0], a[1], p[0])
            return 0
        if op == 20:
            op_fp_pairs(a[0], a[1], a[2], p[0], p[1], p[2], p[3], p[4])
            return 0
        if op == 21:
            op_fp_knn(a[0], a[1], a[2], a[3], p[0], p[1], p[2], p[3], p[4], p[5])
            return 0
        if op == 22:
            op_fp_radius_count(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], p[3], p[4], Float32(f[0]))
            return 0
        op_fp_radius_emit(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], p[3], p[4], p[5], Float32(f[0]))
        return 0
    if op == 24:
        # spatial_graph (lane spatial-1, 2026-11-29): x_neighbors/spatial_par.mojo sp_drive on this column; the
        # words and their refusals are spatial_par.sp_request_of's.
        op_spatial_graph(sp_request_of(a, p, f))
        return 0
    if op == 25:
        # phenograph_graph (lane sc-cyto-2, 2026-11-29): graph_par.ph_drive on
        # this column. Addresses (indptr n + 1 or a length-1 dummy, indices
        # nnz, out indptr n + 1, out indices 2 * nnz, out data 2 * nnz, int32
        # info 1), ints (n, nnz, k_uniform, the form: 0 the mean with the transpose, 1 the product (prune), 2 the
        # rows as they are (directed)), then two optional ints: the address of the entries' distances (nnz float32;
        # 0 or absent: the Jaccard weights; else the Gaussian kernel graph) and 1 when they are squared distances.
        for k in range(6):  # small-loop(the operation's admitted address words)
            if a[k] == 0:
                raise Error("x_neighbors: null buffer address")
        for k in range(4):  # small-loop(the operation's dimension words)
            if p[k] < 0:
                raise Error("x_neighbors: a negative size was passed")
        if p[3] > 2:
            raise Error("x_neighbors: phenograph_graph's form is 0 (mean), 1 (product) or 2 (directed)")
        op_phenograph_graph(a[0], a[1], a[2], a[3], a[4], a[5], p[0], p[1], p[2], p[3], p[4] if len(p) > 4 else 0,
                            p[5] if len(p) > 5 else 0)
        return 0
    if op == 26:
        # size_relabel_cut (lane sc-cyto-2): addresses (int32 labels n, in
        # place; int32 info 1), ints (n, c, min_size): graph_par.sr_cut_drive.
        if a[0] == 0 or a[1] == 0:
            raise Error("x_neighbors: null buffer address")
        if p[0] < 0 or p[1] < 0 or p[2] < 0:
            raise Error("x_neighbors: a negative size was passed")
        op_size_relabel_cut(a[0], a[1], p[0], p[1], p[2])
        return 0
    if op == 27:
        # spatial_autocorr (lane spatial-2, 2026-11-29): x_neighbors/spatial_autocorr.mojo sa_drive on this column;
        # the words and their refusals are spatial_autocorr.sa_request_of's.
        op_spatial_autocorr(sa_request_of(a, p))
        return 0
    if op == 28:
        # spatial_ripley (lane spatial-2): x_neighbors/spatial_ripley.mojo rp_drive; spatial_ripley.rp_request_of's words
        op_spatial_ripley(rp_request_of(a, p, f))
        return 0
    if op == 29:
        # spatial_nhood (lane spatial-2): x_neighbors/spatial_nhood.mojo nh_drive; nh_request_of's words
        op_spatial_nhood(nh_request_of(a, p))
        return 0
    if op == 30:
        # spatial_cooccur (lane spatial-2): x_neighbors/spatial_nhood.mojo co_drive; co_request_of's words
        op_spatial_cooccur(co_request_of(a, p))
        return 0
    raise Error("x_neighbors auxiliary native ABI: unknown operation")
