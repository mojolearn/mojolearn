# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN pieces of the IVF-Flat five-buffer contract (bindings/ivf_index_arrays.mojo):
the admitted index record, the cell bound, and the reads and writes of the
index, search and extend buffers at plain addresses. Typed Mojo only, no Python import
(tools/python_free_dirs.sh). The door reads the address and parameter words
from the caller's lists and checks their counts; these bodies are the former
statements after those reads, unchanged, so the bits are the same (lane
rs-decomposition, 2026-11-12)."""
from core.hostptr import f32_ptr, i32_ptr, u32_ptr, read_f32, read_i32, list_u32
from ivf.impl.neighbors.ivf_flat.ivf_flat_index import ivf_validate_index_arrays
from ivf.index_arrays_impl import (
    ivf_store_extended_arrays,
    ivf_store_index_arrays,
    ivf_store_search_result,
)


#: Extents far from any Int edge: rows and lists below 2^31 (the ids cross
#: as int32), `n * dim` and `m * k` below 2^40.
comptime IVF_ARRAYS_MAX_ROWS = 2147483647
comptime IVF_ARRAYS_MAX_CELLS = 1099511627776


@fieldwise_init
struct IvfIndexArrays(Movable):
    """A built index read from the caller's five buffers and admitted."""

    var n_lists: Int
    var dim: Int
    var n_rows: Int
    var metric: Int
    var centers: List[Float32]
    var center_norms: List[Float32]
    var offsets: List[Int32]
    var list_indices: List[UInt32]
    var list_data: List[Float32]


def ivf_arrays_check_cells(a: Int, b: Int, what: String) raises:
    if a > 0 and b > IVF_ARRAYS_MAX_CELLS // a:
        raise Error("ivf_flat: " + what + " exceeds 2^40 cells")


def ivf_extent_word(v: Int, name: String) raises -> Int:
    """A non-negative extent word within the row bound, by name (the typed
    half of `ivf_arrays_extent`; a Boolean is refused at UNPACK)."""
    if v < 0 or v > IVF_ARRAYS_MAX_ROWS:
        raise Error(
            "ivf_flat: " + name + " must be in [0, 2^31), got " + String(v)
        )
    return v


def ivf_index_extent_words(n: Int, dim: Int, n_lists: Int) raises:
    """The three extents of a built index and their two cell bounds."""
    _ = ivf_extent_word(n, String("n"))
    _ = ivf_extent_word(dim, String("dim"))
    _ = ivf_extent_word(n_lists, String("n_lists"))
    ivf_arrays_check_cells(n, dim, String("n * dim"))
    ivf_arrays_check_cells(n_lists, dim, String("n_lists * dim"))


def ivf_admit_index_arrays_run(
    centers_addr: Int,
    center_norms_addr: Int,
    offsets_addr: Int,
    indices_addr: Int,
    list_data_addr: Int,
    n_lists: Int,
    dim: Int,
    n: Int,
    metric: Int,
    what: String,
) raises -> IvfIndexArrays:
    """A built index named by typed words: its extents admitted, then its
    five buffers read and admitted (`ivf_read_index_arrays` after its two
    list-count checks)."""
    ivf_index_extent_words(n, dim, n_lists)
    if n < 1 or dim < 1 or n_lists < 1:
        raise Error(
            what + ": n, dim and n_lists must all be at least 1, got n="
            + String(n) + " dim=" + String(dim) + " n_lists=" + String(n_lists)
        )
    return ivf_read_index_arrays_run(
        centers_addr, center_norms_addr, offsets_addr, indices_addr, list_data_addr,
        n_lists, dim, n, metric,
    )


def ivf_search_extent_words(m: Int, k: Int, n_probes: Int) raises:
    """`ivf_flat_search`'s m, k and n_probes, and the `m * k` cell bound."""
    _ = ivf_extent_word(m, String("m"))
    _ = ivf_extent_word(k, String("k"))
    _ = ivf_extent_word(n_probes, String("n_probes"))
    ivf_arrays_check_cells(m, k, String("m * k"))


def ivf_extend_count_word(n_new: Int, n_rows: Int, dim: Int) raises -> Int:
    """`ivf_flat_extend`'s `n_new`: at least one row, the extended row count
    below 2^31 (the ids cross as int32) and `(n + n_new) * dim` below 2^40."""
    _ = ivf_extent_word(n_new, String("n_new"))
    if n_new < 1:
        raise Error("ivf_flat_extend: n_new must be at least 1, got " + String(n_new))
    if n_new > IVF_ARRAYS_MAX_ROWS - n_rows:
        raise Error(
            "ivf_flat_extend: n + n_new = " + String(n_rows) + " + " + String(n_new)
            + " would carry an id past 2^31 - 1"
        )
    ivf_arrays_check_cells(n_rows + n_new, dim, String("(n + n_new) * dim"))
    return n_new


def ivf_filter_words(address: Int, n_rows: Int) raises -> List[Int32]:
    """The optional sample filter, one int32 per ORIGINAL row id (0 removes
    the row; DEVIATION 5863). Address 0 is no filter: an empty list."""
    if address == 0:
        return List[Int32]()
    return read_i32(address, n_rows)


def ivf_read_index_arrays_run(
    centers_addr: Int,
    center_norms_addr: Int,
    offsets_addr: Int,
    indices_addr: Int,
    list_data_addr: Int,
    n_lists: Int,
    dim: Int,
    n: Int,
    metric: Int,
) raises -> IvfIndexArrays:
    """The RUN half of `ivf_read_index_arrays`: the five index buffers at
    their addresses, read and admitted."""
    var centers = read_f32(centers_addr, n_lists * dim)
    var center_norms = read_f32(center_norms_addr, n_lists)
    var offsets = read_i32(offsets_addr, n_lists + 1)
    var list_data = read_f32(list_data_addr, n * dim)
    # cpu3-bindings: the int32 ids' bits in one memcpy (no per-slot host
    # loop). A negative id reads as >= 2^31 > n, so the id range check of
    # `ivf_validate_index_arrays` below refuses it by name.
    var list_indices = list_u32(u32_ptr(indices_addr), n)
    ivf_validate_index_arrays(
        n_lists, dim, n, metric, centers, center_norms, offsets, list_indices,
        list_data,
    )
    return IvfIndexArrays(
        n_lists, dim, n, metric, centers^, center_norms^, offsets^,
        list_indices^, list_data^,
    )


def ivf_write_search_result_run(
    dist_addr: Int,
    idx_addr: Int,
    cand_addr: Int,
    distances: List[Float32],
    indices: List[UInt32],
    n_candidates: List[Int32],
    m: Int,
    k: Int,
) raises:
    """The RUN half of `ivf_write_search_result`: distances, ORIGINAL row
    ids as int32 and the candidate count per query, at their addresses."""
    var dp = f32_ptr(dist_addr)
    var ip = i32_ptr(idx_addr)
    var cp = i32_ptr(cand_addr)
    ivf_store_search_result(dp, ip, cp, distances, indices, n_candidates, m, k)


def ivf_write_index_arrays_run(
    centers_addr: Int,
    center_norms_addr: Int,
    offsets_addr: Int,
    indices_addr: Int,
    list_data_addr: Int,
    n_rows: Int,
    dim: Int,
    n_lists: Int,
    centers: List[Float32],
    center_norms: List[Float32],
    offsets: List[Int32],
    list_indices: List[UInt32],
    list_data: List[Float32],
) raises:
    """The RUN half of `ivf_write_index_arrays`: a built index written to
    the five output buffers at their addresses."""
    var cp = f32_ptr(centers_addr)
    var np_ = f32_ptr(center_norms_addr)
    var op = i32_ptr(offsets_addr)
    var ip = i32_ptr(indices_addr)
    var lp = f32_ptr(list_data_addr)
    ivf_store_index_arrays(
        cp, np_, op, ip, lp, n_rows, dim, n_lists, centers, center_norms,
        offsets, list_indices, list_data,
    )


def ivf_write_extended_arrays_run(
    offsets_addr: Int,
    indices_addr: Int,
    list_data_addr: Int,
    labels_addr: Int,
    n_total: Int,
    dim: Int,
    n_lists: Int,
    offsets: List[Int32],
    list_indices: List[UInt32],
    list_data: List[Float32],
    new_labels: List[UInt32],
    n_new: Int,
) raises:
    """The RUN half of `ivf_write_extended_arrays`: the extended index
    written to the four output buffers at their addresses."""
    var op = i32_ptr(offsets_addr)
    var ip = i32_ptr(indices_addr)
    var lp = f32_ptr(list_data_addr)
    var bp = i32_ptr(labels_addr)
    ivf_store_extended_arrays(
        op, ip, lp, bp, n_total, dim, n_lists, offsets, list_indices,
        list_data, new_labels, n_new,
    )

