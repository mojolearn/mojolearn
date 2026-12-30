# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's operations of the IVF-Flat entry (ivf/ivf_entry_table.mojo
has the layouts), every one but the build, over the typed RUN bodies of
ivf/ivf_host_search_run.mojo and the arithmetic of `ivf/host/ivf_host.mojo`.

ivf/ops_entry_host_build.mojo `ivf_ops_host_v1`, the entry the route rows
name, adds the build and answers the rest through `ivf_ops_host_run`. The
handle registry is `HOST_IVF_REGISTRY` (locked, handles held by reference
count). The CPU keeps no device index: the resident build and the list-data
export are refused.
"""
from core.hostptr import read_f32
from ivf.ivf_entry_table import (
    IVF_OP_EXTEND, IVF_OP_INDEX_PREPARE, IVF_OP_INDEX_RELEASE, IVF_OP_INDEX_SEARCH, IVF_OP_SEARCH,
)
from ivf.ivf_host_search_run import (
    ivf_host_extend_run,
    ivf_host_index_of,
    ivf_host_register,
    ivf_host_release,
    ivf_host_search_run,
    _host_ivf_view,
)
from ivf.ivf_index_arrays_run import (
    ivf_admit_index_arrays_run,
    ivf_extend_count_word,
    ivf_filter_words,
    ivf_search_extent_words,
    ivf_write_search_result_run,
)


def ivf_ops_host_run(operation: Int, a: MutPointer[Int, MutUntrackedOrigin],
                     p: MutPointer[Int, MutUntrackedOrigin]) raises -> Int:
    if operation == IVF_OP_INDEX_SEARCH:
        # The export's body (ivf_flat_index_search_binding).
        var e = _host_ivf_view(p[unsafe_offset=0])
        var partial = p[unsafe_offset=8] != 0
        if (
            e[].index.n_rows != p[unsafe_offset=1] or e[].index.dim != p[unsafe_offset=2]
            or e[].index.n_lists != p[unsafe_offset=3] or e[].index.metric != p[unsafe_offset=4]
            or e[].partial_storage != partial
        ):
            raise Error("ivf_flat_index_search: the handle holds another index than the call names")
        var m = p[unsafe_offset=5]
        var k = p[unsafe_offset=6]
        var n_probes = p[unsafe_offset=7]
        ivf_search_extent_words(m, k, n_probes)
        var queries = read_f32(a[unsafe_offset=0], m * e[].index.dim)
        var keep = ivf_filter_words(a[unsafe_offset=4], e[].index.n_rows)
        var dist = List[Float32]()
        var idx = List[UInt32]()
        var cand = List[Int32]()
        ivf_host_search_run(e[].index, queries, m, k, n_probes, partial, keep, dist, idx, cand)
        ivf_write_search_result_run(a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], dist, idx, cand, m, k)
        _ = e^
        return 0
    if operation == IVF_OP_SEARCH:
        # The export's body (_ivf_host_search_arrays): the sample filter is
        # the whole-index search's only.
        var partial = p[unsafe_offset=7] != 0
        if partial and a[unsafe_offset=9] != 0:
            raise Error("ivf_flat_search: a sample filter is not taken under partial storage")
        var arrays = ivf_admit_index_arrays_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=3], partial,
                                                String("ivf_flat_search"))
        var keep = ivf_filter_words(a[unsafe_offset=9], arrays.n_rows)
        var m = p[unsafe_offset=4]
        var k = p[unsafe_offset=5]
        var n_probes = p[unsafe_offset=6]
        ivf_search_extent_words(m, k, n_probes)
        var queries = read_f32(a[unsafe_offset=5], m * arrays.dim)
        var index = ivf_host_index_of(arrays^)
        var dist = List[Float32]()
        var idx = List[UInt32]()
        var cand = List[Int32]()
        ivf_host_search_run(index, queries, m, k, n_probes, partial, keep, dist, idx, cand)
        ivf_write_search_result_run(a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], dist, idx, cand, m, k)
        return 0
    if operation == IVF_OP_INDEX_PREPARE:
        # The export's body (ivf_flat_index_prepare_binding).
        var partial = p[unsafe_offset=4] != 0
        var arrays = ivf_admit_index_arrays_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=3], partial,
                                                String("ivf_flat_search"))
        return ivf_host_register(arrays^, partial)
    if operation == IVF_OP_INDEX_RELEASE:
        ivf_host_release(p[unsafe_offset=0])
        return 0
    if operation == IVF_OP_EXTEND:
        # The export's body (ivf_flat_extend_binding).
        var arrays = ivf_admit_index_arrays_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=3], False,
                                                String("ivf_flat_extend"))
        var n_new = ivf_extend_count_word(p[unsafe_offset=4], arrays.n_rows, arrays.dim)
        ivf_host_extend_run(arrays^, a[unsafe_offset=5], n_new, a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9])
        return 0
    raise Error("ivf ops: operation " + String(operation)
                + " needs an index kept on a device, which a CPU image does not keep")
