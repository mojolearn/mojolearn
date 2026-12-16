# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP STACK'S SEAM WORDS (sub-lane split-stack-prep, round 3, 2026-12-08): the seam ids (this stack's range,
250-299) and the entry numbers of x_prep/seam_prep.mojo, read by its two forms and by the prep unit's root
(capi/split/unit_prep.mojo). A LEAF: constants and the address <-> entry conversion only, no stack or family import,
so every unit may link it.

THE RULE. A family's call into the prep stack (x_prep/, preprocessing/, metrics/, x_metrics/) that is COARSE (a
whole transport program, metric program, scaler fit or transform, scorecard or cluster-metric operation, one whole
score) goes through the stack's ENTRIES: the family's route row (or function plan, or score) asks once for the
entry's C pointer and keeps it in its plan; every later call is the same one indirect call through that pointer
(in a split build the pointer is into the prep unit). The per-row and per-element helpers (x_prep/common.mojo,
x_prep/prims.mojo, x_prep/transport_abi.mojo, metrics/checks/pinned_sum.mojo, ...) are LEAVES the family links.
"""
from core.native_descriptor_abi import NativeDescriptorCall

#: addresses none; ints[1] the entry number below; result the entry's address. Once per route row / function plan /
#: score that names the entry (the plan keeps the pointer).
comptime SEAM_PREP_ENTRY = 250
#: ints[1] 0 the host scaler kernels, 1 the device ones; result `ScalerHostKernels.direct()` / the device one's.
#: Once per Scaler route.
comptime SEAM_PREP_SCALER_DIRECT = 251
# 252 / 253 (the R^2 values) removed by audit2-seams (2026-12-09): the split form calls the R^2 host entry it keeps
# (PREP_ENTRY_METRICS_R2_HOST, ops MR_R2 / MR_R2_WEIGHTED) instead of a seam per score call; do not reuse the ids.
#: no arguments: publish this column's Scrublet operations table (x_prep/scrublet_table.mojo) unless published.
#: Once per Scrublet construction.
comptime SEAM_PREP_SCRUBLET_PUBLISH = 254
#: no arguments: publish this GPU column's resident store entry (x_prep/store_transport_device.mojo
#: `publish_store_transport_device`; idempotent). On a store table miss only (core/seam_store.mojo; lane w73-providers).
comptime SEAM_PREP_STORE_PUBLISH = 255
#: no arguments: publish this GPU column's metrics store entry (metrics/metrics_store.mojo
#: `metrics_store_publish_column`; idempotent). Once per SpectralClustering / UMAP route row on a GPU column whose
#: table is unpublished (core/seam_metrics_store.mojo; lane w74-tables).
comptime SEAM_PREP_METRICS_STORE_PUBLISH = 256

# the entries SEAM_PREP_ENTRY names (host entries on every column; device entries only on a GPU column)
comptime PREP_ENTRY_XP_TRANSPORT_HOST = 0
comptime PREP_ENTRY_XP_TRANSPORT_DEVICE = 1
comptime PREP_ENTRY_METRICS_PROGRAM_HOST = 2
comptime PREP_ENTRY_METRICS_PROGRAM_DEVICE = 3
comptime PREP_ENTRY_METRICS_R2_HOST = 4
comptime PREP_ENTRY_METRICS_R2_DEVICE = 5
comptime PREP_ENTRY_METRICS_CLUSTER_HOST = 6
comptime PREP_ENTRY_METRICS_CLUSTER_DEVICE = 7
comptime PREP_ENTRY_SCORECARD_OPS_HOST = 8
comptime PREP_ENTRY_SCORECARD_OPS_DEVICE = 9
comptime PREP_ENTRY_SCALER_NATIVE_HOST = 10
comptime PREP_ENTRY_SCALER_NATIVE_DEVICE = 11
comptime PREP_ENTRY_PREP_PROGRAM_HOST = 12
comptime PREP_ENTRY_PREP_PROGRAM_DEVICE = 13
comptime PREP_ENTRY_PREP_MEMBER_STORE = 14
comptime PREP_ENTRY_COUNT = 15


@always_inline
def prep_entry_of(address: Int) -> NativeDescriptorCall:
    """The thin C entry at `address` (the prep unit's answer) as a NativeDescriptorCall (core/split_unit.mojo
    `_entry_of`'s form)."""
    var word = address
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


@always_inline
def prep_entry_address(entry: NativeDescriptorCall) -> Int:
    """The address of a thin C entry (core/split_unit.mojo `_split_locate`'s form), for the prep unit's answer."""
    var held = entry
    var address = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return address


#: the two operation words of the metrics-regression entry the split form of the R^2 seams calls
#: (capi/split/front/x_prep/seam_prep.mojo: a split form imports only core/ and capi/, layering rule d). They restate
#: metrics/metrics_entry_table.mojo MR_R2 / MR_R2_WEIGHTED; capi/split/unit_prep.mojo asserts the two agree.
comptime PREP_METRICS_OP_R2 = 0
comptime PREP_METRICS_OP_R2_WEIGHTED = 1
