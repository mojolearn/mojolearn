# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The IVF-Flat kind of the neighbors member (core/neighbors_member.mojo,
lane IVF, wave 6): its numbers, shared by the member and by the doors that
call it (bindings/ivf_held_door.mojo, bindings/neighbors_ann_native_door.mojo,
bindings/neighbor_query_native_door.mojo, bindings/archive_schema_native_door.mojo,
bindings/parallel_neighbor_worker_door.mojo). A leaf: no import, so a door that
only reads the numbers does not compile the member into its image.

THE IVF STATE: one `IVFIndex`'s resident IVF-Flat index (the handle the IVF
image's operations table minted, core/ivf_entry_table.mojo), owned by one
member state; the state's owner object (`MemberHeldOwner`) sits in the
estimator's `_resident` field, so the handle is released exactly once, when the
last holder of that owner lets it go (the estimator, a cross-device twin that
was handed the same field, or a search in flight).

Numbers (taken after the highest of each kind at the merged head d3d5ebf6e1
of origin/lane/post091-next; no NEXT FREE was recorded for them):
  * kind 6 (kinds 0 .. 5 are the k-NN, point and radius kinds);
  * family queries 5 and 6 (`call.block`; 1 .. 4 are kneighbors, the two
    radius passes and the radius vote);
  * THE FAMILY WORD bit 512 (1 .. 256 are taken).
"""

#: NEW word [0]: the IVF-Flat index of an `IVFIndex` (or its saved CPU class).
comptime NB_KIND_IVF = 6
#: MEMBER_OP_PREDICT + MEMBER_FAMILY_QUERY, `call.block`: one search of the
#: state's resident index.
comptime NB_QUERY_IVF_SEARCH = 5
#: MEMBER_OP_PREDICT + MEMBER_FAMILY_QUERY, `call.block`: the state's list
#: vectors copied into the caller's buffer (a device index's export).
comptime NB_QUERY_IVF_EXPORT = 6
#: THE FAMILY WORD (FIT option word [0]) of an IVF fit: the resident BUILD of
#: the rows in `x` (a GPU image); without it, the PREPARE of the five fitted
#: arrays (the first search after a CPU fit, a load, an extend or a replaced
#: array).
comptime NB_IVF_BUILD = 512
#: FIT option words of the IVF kind: [THE FAMILY WORD, the IVF table key word,
#: n_lists, metric code, kmeans_n_iters, random_state].
comptime NB_IVF_FIT_WORDS = 6
#: Query option words of the IVF search: [n_neighbors, n_probes].
comptime NB_IVF_SEARCH_WORDS = 2


@always_inline
def nb_ivf_key_word(mode: Int, vendor: Int, image: Int) -> Int:
    """The IVF table key as one word, the image's own `ivf_native_key` form
    (mode | vendor << 8 | image << 16)."""
    return mode | (vendor << 8) | (image << 16)
