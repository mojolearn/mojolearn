# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""OneClassSVM's FAST + Apple resident-solve switch words (lane untangle2-map, 2026-12-09): moved unchanged out of
x_neighbors/ocsvm_dev.mojo, which imports them back (its importers keep reading them there). A leaf of the nbr stack
(tools/ops/layering.json): it imports only core/ and checks/, so the cluster unit's XNeighbors route row
(cluster/member_route_rows_fam2d.mojo `_device_slots`, once per construction) reads the switch without linking the
device SMO kernels. Words only; no state."""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST


# lane/apple-fast-gap-cls2 (2026-10-03), FAST + Apple, every switch default
# ON (below). Board (M3 FAST): ocsvm taxi 372 ms vs scikit-learn 181 (10,000 rows).
#   MOJOLEARN_XN_FAST_CLS2_OCSVM_RES: the 10,000 x 10,000 Gram never leaves
#     the device. Main forms it with `xn_kernel` (x_neighbors/device_ops.mojo
#     op_kernel), DOWNLOADS its 400 MB into a fresh host array
#     (bindings/mojolearn/_expansion_neighbors.py OneClassSVM.fit `_kernel`),
#     and `op_ocsvm` UPLOADS it back (`_buf(ctx, q, n * n, True)`).
#     `op_ocsvm_x` takes X, forms the same Gram with the same kernel into the
#     device buffer the solve reads: the same Q words, the same solve.
#   MOJOLEARN_XN_FAST_CLS2_OCSVM_2L: two launches per SMO iteration, not
#     three: the step kernel also writes the NEXT iteration's sel_i partials
#     (its own samples' gradients and alphas are final there; ping-pong
#     partial buffers, so no block overwrites a partial another block of the
#     same launch folds), and sel_j commits the pending pair. The same
#     maxima / minima under the same total order: the same alpha bits.
#   MOJOLEARN_XN_FAST_CLS2_OCSVM_CHUNK256: 256 iterations between two reads
#     of the stop flag, not 64 (fewer synchronizes; the iterations past the
#     stop are no-op launches, as they are now).
comptime _OC_FA = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
# All three are the FAST + Apple default since the M3 A/B (n=1, quality
# identical): ocsvm taxi 375.7 -> 65.0 ms (RES+2L+CHUNK256; RES alone -77%).
# The old -D names stay harmless. None of the three has a rollback:
# TOMBSTONE: MOJOLEARN_XN_FAST_CLS2_OCSVM_RES_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 976cce176d.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_CLS2_OCSVM_RES_OFF.patch; record in docs/TOMBSTONES.md.
comptime OCSVM_CLS2_RES = _OC_FA
