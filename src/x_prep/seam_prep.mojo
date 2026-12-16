# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP STACK'S COARSE ENTRIES (sub-lane split-stack-prep, round 3, 2026-12-08; the rule: core/seam_ids_prep.mojo).
A family's route row, function plan or score that runs a whole prep-stack operation (x_prep/, preprocessing/,
metrics/, x_metrics/) names the stack's entry through these functions. In the single library they are the entries
themselves, inlined (@always_inline: the same pointer the row named before, no call added). A split build stages
capi/split/front/x_prep/seam_prep.mojo over this file: the same names, each asking the prep unit
(capi/split/unit_prep.mojo, SPLIT_OP_SEAM) once for the entry's C pointer, so a family unit compiles no stack
operation: the stack's code is compiled once, in the prep unit.

WHEN. Once per route row (a state's construction), per function plan (once per function per process), per score
call, per Scaler route, per Scrublet construction: the caller keeps the pointer in its plan and every later call is
the same one indirect call through it. None is called per row, element, iteration or fitted-model call.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.scaler_native_api import scaler_native_v1, prep_program_v1
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
from x_prep.host.scorecard_host import scorecard_ops_host_v1
from x_prep.scorecard_device import scorecard_ops_device_v1
from x_prep.prep_program_native_host import PrepProgramHostKernels
from x_prep.prep_program_native_device import PrepProgramDeviceKernels
from x_prep.scrublet_publish import scrublet_ops_publish_column
from x_metrics.descriptor_host import metrics_program_host_v1
from x_metrics.descriptor_device import metrics_program_device_v1
from metrics.host.r2_entry_host import metrics_r2_host_v1, _r2_value, _r2_weighted_value
from metrics.r2_entry_device import metrics_r2_device_v1
from metrics.host.cluster_entry_host import metrics_cluster_host_v1
from metrics.cluster_entry_device import metrics_cluster_device_v1
from x_prep.scaler_native_host import ScalerHostKernels
from x_prep.scaler_native_device import ScalerDeviceKernels
from x_prep.prep_member_store import prep_member_store_v1


# ---- x_prep: the transport (the program interpreter), the scorecard operations, the prep programs


@always_inline
def seam_xp_transport_host() raises -> NativeDescriptorCall:
    """x_prep/transport_host.mojo `x_prep_transport_host_v1`."""
    return x_prep_transport_host_v1


@always_inline
def seam_xp_transport_device() raises -> NativeDescriptorCall:
    """x_prep/transport_device.mojo `x_prep_transport_device_v1` (a GPU column)."""
    return x_prep_transport_device_v1


@always_inline
def seam_scorecard_ops_host() raises -> NativeDescriptorCall:
    """x_prep/host/scorecard_host.mojo `scorecard_ops_host_v1`."""
    return scorecard_ops_host_v1


@always_inline
def seam_scorecard_ops_device() raises -> NativeDescriptorCall:
    """x_prep/scorecard_device.mojo `scorecard_ops_device_v1` (a GPU column)."""
    return scorecard_ops_device_v1


@always_inline
def seam_prep_program_host() raises -> NativeDescriptorCall:
    """core/scaler_native_api.mojo `prep_program_v1` over x_prep/prep_program_native_host.mojo's kernels."""
    return prep_program_v1[PrepProgramHostKernels]


@always_inline
def seam_prep_program_device() raises -> NativeDescriptorCall:
    """core/scaler_native_api.mojo `prep_program_v1` over x_prep/prep_program_native_device.mojo's kernels."""
    return prep_program_v1[PrepProgramDeviceKernels]


@always_inline
def seam_scrublet_ops_publish() raises:
    """x_prep/scrublet_publish.mojo `scrublet_ops_publish_column`: this column's Scrublet operations table, published
    unless one is already. Once per Scrublet construction."""
    scrublet_ops_publish_column()


# ---- x_metrics: the metric programs


@always_inline
def seam_metrics_program_host() raises -> NativeDescriptorCall:
    """x_metrics/descriptor_host.mojo `metrics_program_host_v1`."""
    return metrics_program_host_v1


@always_inline
def seam_metrics_program_device() raises -> NativeDescriptorCall:
    """x_metrics/descriptor_device.mojo `metrics_program_device_v1` (a GPU column)."""
    return metrics_program_device_v1


# ---- metrics: R^2, the cluster metrics


@always_inline
def seam_metrics_r2_host() raises -> NativeDescriptorCall:
    """metrics/host/r2_entry_host.mojo `metrics_r2_host_v1`."""
    return metrics_r2_host_v1


@always_inline
def seam_metrics_r2_device() raises -> NativeDescriptorCall:
    """metrics/r2_entry_device.mojo `metrics_r2_device_v1` (a GPU column)."""
    return metrics_r2_device_v1


@always_inline
def seam_metrics_cluster_host() raises -> NativeDescriptorCall:
    """metrics/host/cluster_entry_host.mojo `metrics_cluster_host_v1`."""
    return metrics_cluster_host_v1


@always_inline
def seam_metrics_cluster_device() raises -> NativeDescriptorCall:
    """metrics/cluster_entry_device.mojo `metrics_cluster_device_v1` (a GPU column)."""
    return metrics_cluster_device_v1


@always_inline
def seam_metrics_r2_value(y_addr: Int, yh_addr: Int, n: Int) raises -> Float32:
    """metrics/host/r2_entry_host.mojo `_r2_value`: one whole R^2 over `n` rows (once per score call)."""
    return _r2_value(y_addr, yh_addr, n)


@always_inline
def seam_metrics_r2_weighted_value(y_addr: Int, yh_addr: Int, w_addr: Int, n: Int) raises -> Float32:
    """metrics/host/r2_entry_host.mojo `_r2_weighted_value`: one whole weighted R^2 (once per score call)."""
    return _r2_weighted_value(y_addr, yh_addr, w_addr, n)


# ---- the scaler tables, the prep member store (x_prep/ since lane untangle2-map; the Scaler kernels stay in
# preprocessing/, classical leaves)


@always_inline
def seam_scaler_native_host() raises -> NativeDescriptorCall:
    """core/scaler_native_api.mojo `scaler_native_v1` over x_prep/scaler_native_host.mojo's kernels."""
    return scaler_native_v1[ScalerHostKernels]


@always_inline
def seam_scaler_native_device() raises -> NativeDescriptorCall:
    """core/scaler_native_api.mojo `scaler_native_v1` over x_prep/scaler_native_device.mojo's kernels."""
    return scaler_native_v1[ScalerDeviceKernels]


@always_inline
def seam_scaler_host_direct() raises -> Int:
    """x_prep/scaler_native_host.mojo `ScalerHostKernels.direct()` (once per Scaler route)."""
    return ScalerHostKernels.direct()


@always_inline
def seam_scaler_device_direct() raises -> Int:
    """x_prep/scaler_native_device.mojo `ScalerDeviceKernels.direct()` (once per Scaler route)."""
    return ScalerDeviceKernels.direct()


@always_inline
def seam_prep_member_store() raises -> NativeDescriptorCall:
    """x_prep/prep_member_store.mojo `prep_member_store_v1` (a GPU column's Scaler store)."""
    return prep_member_store_v1
