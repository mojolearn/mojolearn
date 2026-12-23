# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CLUSTERER FITTED INSIDE ANOTHER MEMBER'S FIT (audit w735a, 2026-12-23): the caller's side. Birch(n_clusters=<a
clusterer>) groups its subclusters with that clusterer's fit_predict (hierarchy/hierarchy_member.mojo `_birch_group`).
The clusterer is held as a meta-estimator holds a leaf (ensemble/meta_admit.mojo `meta_nested_of_state`): its family, its
kind and the words its own construction handed NEW, copied when the holder is made, so the caller's handle may be freed,
and a holder saved, loaded, cloned or fitted inside a search needs no handle.

THE LATE ENTRY. The fit needs the route of the clusterer's family, and the resolver (core/member_route_resolve.mojo)
imports every family's member, the holder's among them, so the holder cannot import it. It calls
core/nested_clusterer_entry.mojo `nested_clusterer_v1` through the late-bound slot (core/member_late_entry.mojo), where
core/member_host_params.mojo `_named_state` publishes it when a member of the holder's family is made by name (a load and a
clone make theirs by name too).

A leaf: no member, no route. One late-entry read (a lock and a scan of a few entries) per grouping, never per row."""
from core.entry_table import EntryRef, entry_ref_call
from core.member_late_entry import member_late_entry

#: the late-bound slot's key (the other keys below zero: core/meta_fitted_copy.mojo META_WALK_COPY_LATE_KEY, -1003, lists
#: them; -1004 core/member_devices.mojo, -1005 core/byte_parallel_words.mojo)
comptime NESTED_CLUSTERER_LATE_KEY = -1006
#: the entry's one operation. Addresses: the rows (float32, n x d), the labels (int32, n), the holder's notice words
#: (List[Float64], appended to). Ints: family, kind, n, d. Floats: the clusterer's NEW words
comptime NESTED_CLUSTERER_LABELS = 1
comptime NESTED_CLUSTERER_ADDRESSES = 3
comptime NESTED_CLUSTERER_INTS = 4


def nested_clusterer_labels(family: Int, kind: Int, words: List[Float64], rows: List[Float32], n: Int, d: Int,
                            mut labels: List[Int32], mut notices: List[Float64]) raises:
    """The clusterer's fit_predict of the n x d `rows` into `labels` (n of them), its fit's notices after `notices`. The
    clusterer's refusal is raised in its own words."""
    var entry = EntryRef(member_late_entry(NESTED_CLUSTERER_LATE_KEY, String("nested clusterer")), 0)
    var a: Array[Int, NESTED_CLUSTERER_ADDRESSES] = [Int(rows.unsafe_ptr()), Int(labels.unsafe_ptr()),
        Int(MutPointer(to=notices))]
    var p: Array[Int, NESTED_CLUSTERER_INTS] = [family, kind, n, d]
    _ = entry_ref_call(entry, NESTED_CLUSTERER_LABELS, Int(a.unsafe_ptr()), NESTED_CLUSTERER_ADDRESSES,
        Int(p.unsafe_ptr()), NESTED_CLUSTERER_INTS, Int(words.unsafe_ptr()), len(words))
    # read and written through the addresses above: named past the call
    _ = a
    _ = p
    _ = len(words)
    _ = len(rows)
    _ = len(labels)
    _ = len(notices)
