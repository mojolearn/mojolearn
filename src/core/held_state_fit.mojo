# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT OF A STATE ANOTHER STATE HOLDS (lane w1072; moved out of conformal/conformal_member.mojo `_fit_kw`, statement
for statement, when a boosting's `init` estimator became the second holder that fits one). The C fit's core steps
(core/member_state_ops.mojo `member_state_fit`, which a module that file publishes cannot import): a meta-estimator's
fit-time admission where its kind has one, the member's fit through the host door (its casts, its admission, its labels
encoded once), what the fit changed kept in the state's record.

Its holders: the conformal classes (conformal/conformal_member.mojo) and a boosting's starting estimator
(ensemble/nested_start_entry.mojo). Once per nested fit. SECOND BINARY: the unit that holds its two holders only; no state."""
from core.member_abi import MemberCall, MemberMatrix
from core.member_host_door import member_host_fit
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_schema_state import MemberFitKept
from core.member_schema_types import SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER
from core.member_state_entry import MemberStatePtr
from core.meta_words import meta_admit_renews
from core.seam_meta import seam_meta_admit_renew


def held_state_fit(entry: MemberStatePtr, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, keys: List[String],
                   values: List[SchemaValue]) raises:
    """The state at `entry` fitted on `x` (a host matrix or a hand-off slot) and `y` as given: a classifier's y is its
    labels. `keys` / `values` every other fit keyword."""
    var classes = MEMBER_CLASSES_LABELS if entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER else 0
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = x
    call.y = y
    call.classes = classes
    call.weights = weights
    call.flags = 0
    call.fit_output = 0
    if meta_admit_renews(entry[].plan):
        var meta_fit = seam_meta_admit_renew(entry, y, classes, x.rows, x.cols, keys, values)
        call.state = entry[].state
        call.route = entry[].plan.route
        if meta_fit.encoded():
            call.y = meta_fit.y_codes()
            call.classes = meta_fit.classes()
            call.class_counts = meta_fit.counts_address()
        call.groups = meta_fit.groups_view()
        var kept = MemberFitKept()
        try:
            member_host_fit(entry[].plan, entry[].record, call, keys, values, kept)
        except error:
            if meta_fit.encoded() and kept.labels_set:
                swap(kept.labels, meta_fit.labels)
            entry[].record.keep_fit(kept)
            raise error^
        if meta_fit.encoded():
            kept.labels_set = True
            swap(kept.labels, meta_fit.labels)
        entry[].record.keep_fit(kept)
        _ = len(meta_fit.codes)  # read through the call's views: alive past the fit
        _ = len(meta_fit.groups)
        _ = len(meta_fit.counts)
        return
    var kept = MemberFitKept()
    try:
        member_host_fit(entry[].plan, entry[].record, call, keys, values, kept)
    except error:
        entry[].record.keep_fit(kept)
        raise error^
    entry[].record.keep_fit(kept)
