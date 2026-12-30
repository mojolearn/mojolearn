# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The GPU column of the IVF-Flat entry (ivf/ivf_entry_table.mojo has its
operations and layouts), over the typed RUN bodies of ivf/ivf_device_run.mojo
and ivf/resident.mojo on one process-lifetime DeviceContext.

Threads (lane lock-device, 2026-12-09): the resident registry
(ivf/resident.mojo `IVF_FLAT_REGISTRY`) has its own lock (one dictionary
step, core/registry_lock.mojo), and the shared process DeviceContext is
used only under the device-work lock this entry holds (`ivf_ops_device_v1`),
so the entry may be called from several threads at once.
"""
from ivf.ivf_entry_table import (
    IVF_OP_BUILD, IVF_OP_BUILD_RESIDENT, IVF_OP_EXTEND, IVF_OP_INDEX_EXPORT,
    IVF_OP_INDEX_PREPARE, IVF_OP_INDEX_RELEASE, IVF_OP_INDEX_SEARCH, IVF_OP_PARTS_ADMIT, IVF_OP_PARTS_MERGE,
    IVF_OP_PARTS_ROOM, IVF_OP_PARTS_ROOM_FREE, IVF_OP_PART_PREPARE, IVF_OP_PART_SEARCH, IVF_OP_SEARCH,
    ivf_ops_check_spans,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from ivf.ivf_device_run import (
    ivf_device_extend_run,
    ivf_device_prepare_run,
    ivf_device_resident_search_run,
    ivf_device_search_run,
    ivf_flat_build_resident_run,
    ivf_flat_build_run,
    ivf_flat_index_export_device_run,
)
from ivf.parts_device import (
    ivf_part_prepare_run,
    ivf_part_search_run,
    ivf_parts_admit_run,
    ivf_parts_merge_run,
    ivf_parts_room_release_run,
    ivf_parts_room_run,
)
from ivf.ivf_index_arrays_run import (
    ivf_admit_index_arrays_run,
    ivf_extend_count_word,
    ivf_filter_words,
    ivf_index_extent_words,
    ivf_search_extent_words,
)
from ivf.resident import ivf_resident_check, ivf_resident_n_rows, ivf_resident_release
from x_ann.stage_timer import AnnStages


def ivf_ops_device_run(operation: Int, a: MutPointer[Int, MutUntrackedOrigin],
                       p: MutPointer[Int, MutUntrackedOrigin]) raises -> Int:
    if operation == IVF_OP_INDEX_SEARCH:
        # The export's body (ivf_flat_index_search_binding).
        var handle = p[unsafe_offset=0]
        ivf_resident_check(handle, p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4])
        ivf_search_extent_words(p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7])
        var keep = ivf_filter_words(a[unsafe_offset=4], ivf_resident_n_rows(handle))
        ivf_device_resident_search_run(handle, a[unsafe_offset=0], p[unsafe_offset=2], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], keep, a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3])
        return 0
    if operation == IVF_OP_SEARCH:
        # The export's body (_ivf_search_arrays).
        var arrays = ivf_admit_index_arrays_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=3],
                                                String("ivf_flat_search"))
        var keep = ivf_filter_words(a[unsafe_offset=9], arrays.n_rows)
        ivf_search_extent_words(p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6])
        ivf_device_search_run(arrays^, keep, a[unsafe_offset=5], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8])
        return 0
    if operation == IVF_OP_INDEX_PREPARE:
        # The export's body (ivf_flat_index_prepare_binding).
        var bst = AnnStages("ivf_flat_prepare")
        var arrays = ivf_admit_index_arrays_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=3],
                                                String("ivf_flat_search"))
        bst.host("read_admit")
        return ivf_device_prepare_run(arrays^, bst)
    if operation == IVF_OP_INDEX_RELEASE:
        ivf_resident_release(p[unsafe_offset=0])
        return 0
    if operation == IVF_OP_INDEX_EXPORT:
        ivf_flat_index_export_device_run(p[unsafe_offset=0], a[unsafe_offset=0], p[unsafe_offset=1])
        return 0
    if operation == IVF_OP_BUILD_RESIDENT:
        # The export's body (ivf_flat_build_resident_binding).
        ivf_index_extent_words(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
        return ivf_flat_build_resident_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4],
                                           UInt64(p[unsafe_offset=5]))
    if operation == IVF_OP_BUILD:
        # The export's body (ivf_flat_build_binding).
        ivf_index_extent_words(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
        ivf_flat_build_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], UInt64(p[unsafe_offset=5]))
        return 0
    # an index over several devices (ivf/parts_device.mojo)
    if operation == IVF_OP_PART_SEARCH:
        return ivf_part_search_run(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=0], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7])
    if operation == IVF_OP_PARTS_MERGE:
        ivf_parts_merge_run(p[unsafe_offset=0], p[unsafe_offset=1], a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2])
        return 0
    if operation == IVF_OP_PARTS_ROOM:
        return ivf_parts_room_run(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
    if operation == IVF_OP_PARTS_ROOM_FREE:
        ivf_parts_room_release_run(p[unsafe_offset=0])
        return 0
    if operation == IVF_OP_PART_PREPARE:
        return ivf_part_prepare_run(p[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6])
    if operation == IVF_OP_PARTS_ADMIT:
        ivf_parts_admit_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
        return 0
    # IVF_OP_EXTEND (ivf_ops_check_spans refused any other id): the export's
    # body (ivf_flat_extend_binding).
    var arrays = ivf_admit_index_arrays_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=3],
                                            String("ivf_flat_extend"))
    var n_new = ivf_extend_count_word(p[unsafe_offset=4], arrays.n_rows, arrays.dim)
    ivf_device_extend_run(arrays^, a[unsafe_offset=5], n_new, a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9])
    return 0


from core.device_work_lock import DeviceWorkHold, device_work_entry


def ivf_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _ivf_ops_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _ivf_ops_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        ivf_ops_check_spans(operation, aa, na, pp, np, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        r[] = ivf_ops_device_run(operation, a, p)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
