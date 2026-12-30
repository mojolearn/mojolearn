# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pieces every IVF index shares: chunk offsets and the two postprocesses.

Reference: `cuvs/src/neighbors/ivf_common.cuh` (`kOutOfBoundsRecord` :31,
`calc_chunk_indices` :49-77 with its kernel in `ivf_common.cu:22-51`,
`find_chunk_ix` :94-109, `postprocess_neighbors` :113-165,
`postprocess_distances` :175-...) (cuVS `6ba2ce2`). Partial, and the
partiality is the interesting part.

WHAT THIS FILE'S REFERENCE IS FOR, AND WHICH HALF SURVIVES
----------------------------------------------------------
Their candidate numbering is PROBE-CONCATENATED: for one query, sample `s`
means "the `s`-th vector of the probed lists laid end to end, in probe
order". Two things follow, and both are in their file.

  - `calc_chunk_indices` is the segmented inclusive scan of the probed
    list sizes, so `chunk_indices[p]` is where probe `p` ends and
    `n_samples[q]` is how many candidates query `q` has at all.
  - `find_chunk_ix` binary-searches those offsets to turn a sample index
    back into `(which probe, which position in that list)`, and
    `postprocess_neighbors_kernel` then reads
    `db_indices[clusters_to_probe[chunk_ix]][data_ix]` to get the database
    id. That whole path exists because their scan's output is a position
    and the caller wants a row id.

THE FIRST HALF IS IMPLEMENTED AND THE SECOND HALF IS NOT, **DEVIATION 1790**.
This implementation's candidate row is not probe-concatenated: it is the ascending-
original-index merge of the probed lists (`ivf/checks/list_layout.mojo`,
DEVIATION 1786), carried alongside a `cand_orig` array of original row ids.
So the "turn a position into a row id" step is one array read, and their
binary search would be a second, slower spelling of a mapping this implementation
already holds explicitly. Recorded in `ivf/NOT_IMPLEMENTED.tsv` with this
sentence.

`calc_chunk_indices` survives with its job intact -- `n_samples[q]`, the
candidate count, is a number the search needs and a stage the card
records -- and it runs on the host here for DEVIATION 1800's reason. It is
INTEGER ARITHMETIC END TO END: a sum of `uint32` list sizes has one value
on every machine, so their `cub::BlockScan` and this loop are the same
function and there is nothing for `IDENTICAL` to pin.
"""

from checks.numerics import ftz, identical_sqrt
from cluster.impl.kmeans_params import (
    METRIC_L2_EXPANDED,
    METRIC_L2_SQRT_EXPANDED,
)


comptime IVF_OUT_OF_BOUNDS_RECORD: UInt32 = 0xFFFFFFFF
"""`kOutOfBoundsRecord<IdxT>`, `ivf_common.cuh:31`
(`std::numeric_limits<IdxT>::max()`).

WRITTEN (lane ivf-short-fill, 2026-10-21; DEVIATION 1794 lifted). Their
`postprocess_neighbors_kernel` stores it wherever `find_chunk_ix` returns
`n_probes`, which happens when the probed lists between them hold fewer
than `k` vectors (`:106-108`); the distance of such a slot is the
selection's upper bound, `+inf` under both implemented L2 metrics (the
root of `+inf` is `+inf`). Here the same: a query with `c < k` candidates
gets its `c` real neighbours in slots `0 .. c-1`, ascending by
`(distance, index)` as always, and slots `c .. k-1` hold
`(IVF_OUT_OF_BOUNDS_DISTANCE, IVF_OUT_OF_BOUNDS_RECORD)`. The fill is a
constant per slot, so it has one value on every vendor and in the host
column, and a query with `c >= k` never reaches it (its bits are the ones
the search returned before the fill existed). The int32 surface returns the
record as `-1` (`ivf_id_to_i32`). A part of an index over several devices
fills its own short rows the same way (ivf/parts_device.mojo merges the
real candidates and fills the merged row again)."""


@always_inline
def ivf_out_of_bounds_distance() -> Float32:
    """`+inf`, the distance of an out-of-bounds slot (see above)."""
    from std.memory import bitcast

    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def ivf_id_to_i32(v: UInt32) -> Int32:
    """An ORIGINAL row id as the int32 the Python surface returns: the row
    bound keeps real ids below 2^31, and `IVF_OUT_OF_BOUNDS_RECORD` is `-1`."""
    if v == IVF_OUT_OF_BOUNDS_RECORD:
        return Int32(-1)
    return Int32(Int(v))


def calc_chunk_indices(
    list_sizes: List[Int32], probe_list_ids: List[UInt32], n_probes: Int
) raises -> List[Int32]:
    """`calc_chunk_indices_kernel`, `ivf_common.cu:22-51`, for one query.

    Returns `n_probes` INCLUSIVE prefix sums of the probed lists' sizes, in
    probe order, exactly as theirs does. `out[n_probes - 1]` is their
    `n_samples[blockIdx.x]`, the total candidate count for this query.

    Their kernel is a `cub::BlockScan` per query block with a running
    `total` carried between tiles when `n_probes` exceeds the block width;
    ours is the same scan spelled as one ascending loop, because it is a
    sum of unsigned integers and integer addition is associative on every
    machine. There is no float here and therefore no pathway for
    `IDENTITY_PATHS` to have a row about.
    """
    if len(probe_list_ids) < n_probes:
        raise Error(
            "calc_chunk_indices: probe_list_ids has "
            + String(len(probe_list_ids))
            + " entries, expected at least "
            + String(n_probes)
        )
    var out = List[Int32]()
    var total = Int32(0)
    for p in range(n_probes):
        var l = Int(probe_list_ids[p])
        if l < 0 or l + 1 >= len(list_sizes) + 1:
            raise Error(
                "calc_chunk_indices: probe " + String(p) + " names list "
                + String(l) + ", which has no size entry"
            )
        total = total + list_sizes[l]
        out.append(total)
    return out^


def n_samples_from_chunks(chunk_indices: List[Int32], n_probes: Int) -> Int:
    """Their `n_samples[q]`. Zero when every probed list is empty, which is
    a reachable state (`check_empty_list`) and not an error here; a query
    with fewer candidates than `k` is short-filled by the search
    (`IVF_OUT_OF_BOUNDS_RECORD`)."""
    if n_probes <= 0:
        return 0
    return Int(chunk_indices[n_probes - 1])


def postprocess_neighbors(
    selected_positions: List[UInt32], cand_orig: List[UInt32], k: Int
) raises -> List[UInt32]:
    """`postprocess_neighbors`, `ivf_common.cuh:148-165`, through the carry.

    Theirs: `find_chunk_ix` the sample index into `(chunk, position)`, then
    `db_indices[clusters_to_probe[chunk]][position]`. Ours: `cand_orig` was
    built by `gather_candidate_indices` at the same time as the candidate
    vectors and holds the row id for every candidate position, so the
    lookup is one read. **DEVIATION 1790.**

    THE BOUNDS CHECK IS NOT DEFENSIVE TIDINESS. A selected position outside
    the candidate row means the selector returned a slot it never filled,
    which is what happens when `k` exceeds the candidate count -- the
    silent-wrong-answer failure `knn_brute_force.mojo` documents at its own
    `k > n_index` refusal. The search refuses that case before it reaches
    here; this raise is what would catch a NEW way of producing it.
    """
    if len(selected_positions) < k:
        raise Error(
            "postprocess_neighbors: the selector returned "
            + String(len(selected_positions))
            + " positions, expected k = "
            + String(k)
        )
    var out = List[UInt32]()
    for i in range(k):
        var p = Int(selected_positions[i])
        if p < 0 or p >= len(cand_orig):
            raise Error(
                "postprocess_neighbors: slot "
                + String(i)
                + " holds candidate position "
                + String(p)
                + ", outside [0, "
                + String(len(cand_orig))
                + "). The selector wrote a slot it never filled."
            )
        out.append(cand_orig[p])
    return out^


def postprocess_distances_is_identity(metric: Int) raises -> Bool:
    """Whether `postprocess_distances` has anything to do on this metric.

    `ivf_common.cuh:175-...` switches on the metric and, for `L2Expanded`
    at `scaling_factor == 1.0` with `in == out` and no type change, does
    NOTHING -- `needs_cast` is false, `needs_copy` is false, and the
    `scaling_factor != 1.0` arm is not taken. **DEVIATION 1791.** For
    `L2SqrtExpanded` it maps `raft::sqrt_op` over the distances
    (`:206-221`). It raises rather than returning `False` for anything
    else, because a `False` here would be read as "the root arm ran" and no
    other arm exists in this tree.

    CORRECTED 2026-09-14. This used to answer `True` for both metrics and
    say the root was taken at the distance seam, inside the pinned tile
    (and `core/expand_distances.mojo` under `FAST`), where the k-NN lane
    takes it. That placement roots every candidate BEFORE selection, which
    their IVF search does not do: the coarse step is squared
    (`ivf_flat_search.cuh:110-162`) and the scan roots a distance only as
    its local top-k stores it (`interleaved_scan_impl.cuh:204`,
    `tag_post_process_sqrt`). It also sat next to the defect that made
    L2SqrtExpanded return zeros: the norms were rooted as well. The search
    now scores and selects on squared distances under both metrics and
    calls `postprocess_distances` on the `k` it kept.
    """
    if metric == METRIC_L2_EXPANDED:
        return True
    if metric == METRIC_L2_SQRT_EXPANDED:
        return False
    raise Error(
        "postprocess_distances: metric "
        + String(metric)
        + " is not one this implementation carries; there is no arm to run."
    )


def postprocess_distances(mut dist: List[Float32], metric: Int) raises:
    """`ivf_common.cuh:206-221`'s `L2SqrtExpanded` arm, `raft::sqrt_op` over
    every selected distance, in place.

    On the host, over the `k` distances already downloaded, because the
    selection and the order are fixed by then and the root is elementwise:
    no position, block width or device reaches it. The root is
    `identical_sqrt` (IDENTITY_PATHS row 10, DEVIATION 550), the same
    correctly rounded function the pinned tile calls under `IDENTICAL`, so
    the value is the one the tile's `is_sqrt` arm would have written for
    that cell. The squared distances are already clamped at zero by the
    tile, so there is no negative input. A no-op on `L2Expanded`.
    """
    if postprocess_distances_is_identity(metric):
        return
    for i in range(len(dist)):
        dist[i] = ftz(identical_sqrt(dist[i]))
