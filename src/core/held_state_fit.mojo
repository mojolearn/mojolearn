# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT OF A STATE ANOTHER STATE HOLDS (lane w1072; moved out of conformal/conformal_member.mojo `_fit_kw`, statement
for statement, when a boosting's `init` estimator became the second holder that fits one). The C fit's core steps
(core/member_state_ops.mojo `member_state_fit`, which a module that file publishes cannot import): a meta-estimator's
fit-time admission where its kind has one, the member's fit through the host door (its casts, its admission, its labels
encoded once), what the fit changed kept in the state's record.

X, y AND THE WEIGHTS IN HAND-OFF SLOTS (lane w1196): each is host words or a slot's view. `state_fit_reads_y` says whether a
state's fit reads a y in one, by the one rule a session's own fit goes by (capi/mojolearn_core_capi.mojo
`_member_reads_inside` asks it too); a y handed in a slot to a fit that reads it on the host after all comes home in the
host door, once, counted.

Its holders: the conformal classes (conformal/conformal_member.mojo) and a boosting's starting estimator, with the causal
learners' models (ensemble/nested_start_entry.mojo). Once per nested fit. SECOND BINARY: the units that hold its holders and
the C door; no state."""
from core.abi.abi_core import MemberCall, MemberMatrix
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT
from core.member_dtypes import MEMBER_F64
from core.abi.abi_reads import MEMBER_READS_Y_SPLIT
from core.host_door_api import member_host_fit, member_host_fit_of_set
from core.member_label_one import member_label_words
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_schema_state import MemberFitKept
from core.member_schema_types import SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER
from core.member_state_entry import MemberStatePtr
from core.meta_words import meta_admit_renews, meta_more_renews, meta_search_renews, meta_y_there
from core.seam_meta import seam_meta_admit_renew


def state_fit_reads_y(entry: MemberStatePtr, mask: Int) -> Bool:
    """Whether the fit of the state at `entry` reads a y in a hand-off slot beside its X (`mask`: what it answers it can do).
    What reads a y before the member does takes a host one: a state not made by name, splits drawn from y, a composition
    admitted again at each fit. But a search's, a threshold classifier's and `meta_y_there`'s kinds' admissions code the
    labels where they lie, and their folds, the x_linear CV kinds' and TargetEncoder's are drawn from the slot."""
    ref record = entry[].record
    if (mask & MEMBER_DEVICE_Y_FIT) == 0 or record.y_raw or record.index < 0:
        return False
    if meta_search_renews(entry[].plan) or meta_more_renews(entry[].plan) or meta_y_there(entry[].plan):
        return True
    if meta_admit_renews(entry[].plan):
        return False
    return ((record.reads & MEMBER_READS_Y_SPLIT) != 0
            or (len(record.cv_spec) == 0 and len(record.fold_test_ends) == 0))


def held_state_fit[OF_SET: Bool = False](entry: MemberStatePtr, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                   keys: List[String], values: List[SchemaValue], fits: Int = 0) raises:
    """The state at `entry` fitted on `x` and `y` as given, each a host matrix or a hand-off slot's view, and `weights`
    likewise: a classifier's y is its labels. `keys` / `values` every other fit keyword. OF_SET (lanes w1443, w1445): the
    instance of a fit that is one of the set of nested fits at address `fits` (core/nested_start.mojo), whose maker alone
    asks for it; a meta-estimator admitted at each fit is fitted alone."""
    var classes = MEMBER_CLASSES_LABELS if entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER else 0
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = x
    call.y = y
    call.classes = classes
    call.weights = weights
    call.flags = 0
    call.fit_output = 0
    var label_words = List[Float64]()  # what `call.labels_told` reads (none: no words, nothing allocated)
    if meta_admit_renews(entry[].plan):
        var meta_fit = seam_meta_admit_renew(entry, y, classes, x.rows, x.cols, keys, values)
        call.state = entry[].state
        call.route = entry[].plan.route
        if meta_fit.encoded():
            call.y = meta_fit.y_codes()
            call.classes = meta_fit.classes()
            call.class_counts = meta_fit.counts_address()
            # what the codes stand for, as the C fit says it: the door keeps codes in a slot there for a fit told so
            label_words = member_label_words(meta_fit.labels, call.classes)
            call.labels_told = MemberMatrix(Int(label_words.unsafe_ptr()), len(label_words), 1, MEMBER_F64)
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
        _ = len(meta_fit.left)  # (or the slot of codes made on the device)
        _ = len(meta_fit.groups)
        _ = len(meta_fit.counts)
        _ = len(label_words)
        return
    var kept = MemberFitKept()
    try:
        comptime if OF_SET:
            member_host_fit_of_set(entry[].plan, entry[].record, call, keys, values, kept, fits)
        else:
            member_host_fit(entry[].plan, entry[].record, call, keys, values, kept)
    except error:
        entry[].record.keep_fit(kept)
        raise error^
    entry[].record.keep_fit(kept)
    _ = len(label_words)  # the call's to its end, on both ways
