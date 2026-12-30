# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column of the IVF-Flat entry (ivf/ivf_entry_table.mojo has its
operations and layouts): the build and every operation of
ivf/ops_entry_host.mojo.
"""
from core.hostptr import read_f32
from ivf.ivf_entry_table import IVF_OP_BUILD, ivf_ops_check_spans
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from ivf.host.ivf_host import host_ivf_build
from ivf.ivf_index_arrays_run import ivf_index_extent_words, ivf_write_index_arrays_run
from ivf.ops_entry_host import ivf_ops_host_run


def ivf_ops_host_build_run(a: MutPointer[Int, MutUntrackedOrigin],
                           p: MutPointer[Int, MutUntrackedOrigin]) raises -> Int:
    """`ivf_flat::build` restated on the host, the index written to the
    caller's five buffers."""
    var n = p[unsafe_offset=0]
    var dim = p[unsafe_offset=1]
    var n_lists = p[unsafe_offset=2]
    ivf_index_extent_words(n, dim, n_lists)
    var x = read_f32(a[unsafe_offset=0], n * dim)
    var index = host_ivf_build(x, n, dim, n_lists, p[unsafe_offset=3], p[unsafe_offset=4], UInt64(p[unsafe_offset=5]))
    ivf_write_index_arrays_run(
        a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], index.n_rows, index.dim, index.n_lists, index.centers,
        index.center_norms, index.offsets, index.list_indices, index.list_data,
    )
    return 0


def ivf_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        ivf_ops_check_spans(operation, aa, na, pp, np, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if operation == IVF_OP_BUILD:
            r[] = ivf_ops_host_build_run(a, p)
        else:
            r[] = ivf_ops_host_run(operation, a, p)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
