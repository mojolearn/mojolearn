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

ONE OWNED REQUEST, `NestedClustererFit`, as core/nested_covariance.mojo's: the one address that crosses is the struct's.

A leaf: no member, no route. One late-entry read (a lock and a scan of a few entries) per grouping, never per row."""
from core.entry_table import EntryRef, entry_ref_call
from core.member_late_entry import member_late_entry

#: the late-bound slot's key (the other keys below zero: core/meta_fitted_copy.mojo META_WALK_COPY_LATE_KEY, -1003, lists
#: them; -1004 core/member_devices.mojo, -1005 core/byte_parallel_words.mojo)
comptime NESTED_CLUSTERER_LATE_KEY = -1006
#: the entry's one operation; its one address is the request's
comptime NESTED_CLUSTERER_LABELS = 1


struct NestedClustererFit(Movable):
    """One request: the clusterer (`family`, `kind`, its NEW `words`) and the `n` x `d` float32 `rows`, which the holder
    lends by a swap and takes back. The answer: `labels`, n of them, and the fit's notice words in `notices`."""
    var family: Int
    var kind: Int
    var n: Int
    var d: Int
    var words: List[Float64]
    var rows: List[Float32]
    var labels: List[Int32]
    var notices: List[Float64]

    def __init__(out self, family: Int, kind: Int, n: Int, d: Int):
        self.family = family
        self.kind = kind
        self.n = n
        self.d = d
        self.words = List[Float64]()
        self.rows = List[Float32]()
        self.labels = List[Int32](length=n, fill=Int32(0))
        self.notices = List[Float64]()


def nested_clusterer_labels(mut ask: NestedClustererFit) raises:
    """The clusterer's fit_predict of the request's rows into its labels, its fit's notices into its notices. The
    clusterer's refusal is raised in its own words."""
    var entry = EntryRef(member_late_entry(NESTED_CLUSTERER_LATE_KEY, String("nested clusterer")), 0)
    var request: List[Int] = [Int(MutPointer(to=ask))]
    _ = entry_ref_call(entry, NESTED_CLUSTERER_LABELS, request, List[Int](), List[Float64]())
