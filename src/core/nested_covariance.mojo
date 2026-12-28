# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COVARIANCE ESTIMATOR FITTED INSIDE ANOTHER MEMBER'S FIT (lane w993): the caller's side.
LinearDiscriminantAnalysis and QuadraticDiscriminantAnalysis with a covariance_estimator fit it on each class's rows
('eigen' of the first: on every row too) and read its covariance_ (naive_bayes/discriminant_member.mojo). The estimator is
held as Birch holds a clusterer (core/nested_clusterer.mojo): its family, its kind and the words its own construction
handed NEW, copied when the holder is made, so the caller's handle may be freed, and a holder saved, loaded, cloned or
fitted inside a search needs no handle.

THE LATE ENTRY, as there: the fits need the route of the estimator's family, and the resolver imports every family's
member, the holder's among them, so the holder calls core/nested_covariance_entry.mojo `nested_covariance_v1` through the
late-bound slot (core/member_late_entry.mojo), where core/member_host_params.mojo `_named_state` publishes it when a member
of the holder's family is made by name.

A leaf: no member, no route. One late-entry read (a lock and a scan of a few entries) per fit, never per row or class."""
from core.entry_table import EntryRef, entry_ref_call
from core.member_late_entry import member_late_entry

#: the late-bound slot's key (core/nested_clusterer.mojo NESTED_CLUSTERER_LATE_KEY names the others)
comptime NESTED_COVARIANCE_LATE_KEY = -1008
#: the entry's one operation. Addresses: X (float32, the whole base), the groups' row numbers in it (int32, group after
#: group), the groups' offsets among them (int32, groups + 1), the covariances (float32, groups x d x d), the holder's
#: notice words (List[Float64], appended to). Ints: family, kind, the base's rows, d, groups. Floats: the estimator's NEW
#: words
comptime NESTED_COVARIANCE_FIT = 1
comptime NESTED_COVARIANCE_ADDRESSES = 5
comptime NESTED_COVARIANCE_INTS = 5


def nested_covariances(family: Int, kind: Int, words: List[Float64], x: Int, base_rows: Int, d: Int,
                       rows: List[Int32], starts: List[Int32], mut notices: List[Float64]) raises -> List[Float32]:
    """The covariance_ of the estimator fitted on each group of rows of the `base_rows` x `d` float32 X at address `x`:
    group g's rows are `rows[starts[g] .. starts[g + 1])`. The d x d matrices one after the other; the fits' notices after
    `notices`. The estimator's refusal is raised in its own words."""
    var groups = len(starts) - 1
    var covariances = List[Float32](length=groups * d * d, fill=Float32(0))
    var entry = EntryRef(member_late_entry(NESTED_COVARIANCE_LATE_KEY, String("nested covariance estimator")), 0)
    var addresses: List[Int] = [x, Int(rows.unsafe_ptr()), Int(starts.unsafe_ptr()), Int(covariances.unsafe_ptr()),
        Int(MutPointer(to=notices))]
    var ints: List[Int] = [family, kind, base_rows, d, groups]
    _ = entry_ref_call(entry, NESTED_COVARIANCE_FIT, addresses, ints, words)
    # read and written through the addresses above: named past the call
    _ = len(rows)
    _ = len(starts)
    _ = len(notices)
    return covariances^
