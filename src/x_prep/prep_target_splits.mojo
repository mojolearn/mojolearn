# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TargetEncoder's `cv` AS A SPLITTER OR AS EXPLICIT FOLDS, through the C library (lane parity-large-a, 2026-12-08;
G06 OPEN-LARGE "TargetEncoder cv"). Python-free.

origin/main's TargetEncoder.fit_transform took `cv` as an integer (its own KFold / StratifiedKFold words, the member's
NEW words 7 .. 10, unchanged here), a mojolearn splitter (its `split(X, y)`, run by the model-selection owner), or a
list of (train, test) index pairs (bindings/prep_encode_native_door.mojo `_target_splitter_folds` :2492-2550, called
from :2963-2970 for a cv that is not an integer). The C forms:

  * a splitter: `cv` given as a splitter's STATE HANDLE (the schema's "type": "cv" reading, which checks the handle
    names a splitter); its spec is copied into the record at construction (`prep_target_cv_capture`, round 2: a
    handle freed after construction does not refuse the fit), and its splits of
    THIS fit's rows computed by the splitter door's plans (core/msel_split_spec_run.mojo `msel_spec_sides`: the core's
    class codes for a labelled y, so a stratified splitter stratifies on the labels as `cv.split(X, y)` did;
    `msel_spec_sides_targets` for a numeric y);
  * explicit folds: given with `mojolearn_estimator_folds` (spec 3.3, kept in the record: `member_host_folds`).

The core's door hands the splits to the member as MEMBER_SPLITS_GIVEN rows (core/member_abi.mojo: four int64 words a
split, train address and count, test address and count, in split order), which the TargetEncoder member documents
(x_prep/prep_member.mojo `_target_given_folds`: the old door's row -> fold table and its two refusals). Only a Prep fit
whose output is its transform (fit_transform) given such a cv pays anything; every other fit pays one family compare.

Cost: once per fit_transform: the splitter's plans over the n rows (its own cost, as the Python door's split), and
one list of 4 x n_splits words. Nothing per row here.
"""
from core.abi.abi_core import MemberCall
from core.abi.abi_calls import MEMBER_SPLITS_GIVEN
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR
from core.msel_split_words import MselSplitSpec, MSEL_SPEC_NONE
from model_selection.msel_member_splits import (  # (one body with a nested fit's)
    msel_record_sides, msel_split_rows,
)
from x_prep.prep_splits_there import prep_sides_there
from model_selection.msel_split_spec_run import msel_sides_within
# lane split-seams-b: the splitter's spec through core/seam_split.mojo (the SPLIT family's member, its unit in a split
# build); once per construction / set_params
from core.seam_split import seam_split_spec_of_handle
# PrepSplitsHeld moved unchanged to core/seam_front_words.mojo (lane untangle-front, 2026-12-09: the host door holds one
# in its frame and calls this module through core/seam_door_family.mojo); imported back.
from core.seam_front_words import PrepSplitsHeld

#: The parameter whose splitter or folds this module reads (TargetEncoder's `cv`).
comptime _CV_KEY = "cv"


def _cv_handle(record: MemberSchemaRecord) -> Int:
    """The splitter handle of the state's `cv` value (0: not a splitter). A scan of the state's few named values."""
    for i in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[i] == _CV_KEY and record.values[i].kind == SCHEMA_VALUE_ESTIMATOR and len(
                record.values[i].handles) > 0:
            return Int(record.values[i].handles[0])
    return 0


def prep_target_cv_capture(mut record: MemberSchemaRecord):
    """THE SPLITTER'S SPEC, COPIED AT CONSTRUCTION (lane parity-large-a round 2): a `cv` given as a splitter handle
    has its spec read now into `record.cv_spec` (origin/main's door kept the splitter object itself), so the fit reads
    the record and a handle freed after construction does not refuse it. A handle that names no live splitter keeps
    nothing (the fit then refuses it in words). Once per construction / set_params of a Prep state."""
    record.cv_spec = List[MselSplitSpec]()
    var handle = _cv_handle(record)
    if handle == 0:
        return
    try:
        var spec = seam_split_spec_of_handle(handle)
        if spec.kind != MSEL_SPEC_NONE:
            record.cv_spec.append(spec^)
    except:
        pass  # no live splitter: the fit's words


def prep_target_splits(record: MemberSchemaRecord, mut call: MemberCall, est: String,
                       mut held: PrepSplitsHeld) raises -> Bool:
    """The splits of a TargetEncoder fit_transform given a splitter or explicit folds (module note) into `held`, and
    `call` flagged MEMBER_SPLITS_GIVEN with `call.column_index` their rows. False (nothing done) for an integer cv.
    `call.y` is the member's y: the core's int32 class codes (`call.classes` > 0) or the caller's numbers as given."""
    var explicit = len(record.fold_test_ends) > 0
    if not explicit and len(record.cv_spec) == 0:
        return False  # an integer cv (or a splitter no longer live at construction: refused by its reading then)
    if explicit:
        held.sides = msel_record_sides(record)
        msel_sides_within(held.sides, call.x.rows)
    else:
        # the spec copied at construction (`prep_target_cv_capture`): read in place, no handle lookup per fit
        held.sides = prep_sides_there(record.cv_spec[0], call, call.x.rows)  # (y in host words, or in a slot)
    call.column_index = msel_split_rows(held)
    call.flags |= MEMBER_SPLITS_GIVEN
    return True
