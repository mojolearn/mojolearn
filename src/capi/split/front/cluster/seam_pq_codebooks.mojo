# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cluster/seam_pq_codebooks.mojo IN A SPLIT BUILD (lane untangle3, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "cluster/seam_pq_codebooks.mojo", for the front and every unit): the same name, one call
of the cluster unit (capi/split/unit_cluster.mojo answers SEAM_PQ_CODEBOOKS with the direct call) with the caller's
values by address. Once per IVF-PQ build (the single form's note); the subspace loop runs in the unit. Imports no
cluster or nbr module: the caller holds every value and names it again after the call."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_CLUSTER
from core.seam_ids_u3 import SEAM_PQ_CODEBOOKS


def seam_pq_codebooks_at(ctx: Int, dr: Int, drows: Int, rows: Int, codebooks: Int, cbs: Int, use_rows: Int,
                         n_train: Int, rot_dim: Int, pq_dim: Int, pq_len: Int, n_codes: Int, pq_iters: Int, seed: Int,
                         cb_len: Int) raises:
    var addresses: List[Int] = [ctx, dr, drows, rows, codebooks, cbs]
    var ints: List[Int] = [use_rows, n_train, rot_dim, pq_dim, pq_len, n_codes, pq_iters, seed, cb_len]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_PQ_CODEBOOKS, addresses, ints^)
