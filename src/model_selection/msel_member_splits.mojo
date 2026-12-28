# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPLITS OF ONE FIT FROM A SPLITTER'S SPEC, for a member that cross-validates inside its own fit (RidgeCV and the
other linear CV models, GraphicalLassoCV, TargetEncoder). Such a member reads its splits as MEMBER_SPLITS_GIVEN rows
(core/member_abi.mojo: four int64 words a split, the train address and count, the test address and count), and they reach
it in two ways:

  * its own fit: core/member_host_door.mojo hands the rows (x_prep/prep_target_splits.mojo `prep_target_splits`);
  * a fit inside a composition, where no door runs: its cv word is minus the handle of the splitter's spec
    (ensemble/meta_admit.mojo `meta_nested_cv`, for every such estimator), and `msel_word_splits` makes the same rows of
    this fit's own.

A unit that compiles no splitter asks through core/seam_split.mojo `seam_split_word_splits`. Once per fit; the plans' own
cost over the fit's rows, as the splitter's `split(X, y)`."""
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_HOME_HOST
from core.member_schema_state import MemberSchemaRecord
from core.msel_split_words import MselSides, MselSplitSpec, MSEL_SPEC_LISTED, msel_spec_stratified
from core.seam_front_words import PrepSplitsHeld
from core.seq_member_rows import _take_host  # the one host gather by row number
from model_selection.msel_split_spec_run import (
    MselGroupCodes, msel_spec_copy, msel_spec_sides, msel_spec_sides_targets,
)


def msel_call_sides(spec: MselSplitSpec, call: MemberCall, n: Int) raises -> MselSides:
    """The splits of `call`'s n rows by a splitter's spec: over the core's class codes, else over the caller's numbers. A
    row index names its rows in y as it does in X (scikit-learn: `cv.split(X, y)` of a fold's fit is handed the fold's y,
    which GraphicalLassoCV passes on too): a splitter that stratifies has them taken first. A fit without y has no label:
    such a splitter then refuses in its words."""
    var y = call.y
    var taken = List[Int32]()
    if y.home == MEMBER_HOME_HOST and y.given() and call.row_index.rows == n and msel_spec_stratified(spec.kind):
        if y.stride != y.cols or y.offset != 0:
            raise Error("mojolearn: internal error (please report it): a splitter reads the rows of a y that is dense")
        var words = y.cols * (y.element_bytes() // 4)
        taken = List[Int32](length=max(n * words, 1), fill=Int32(0))
        _take_host(call.row_index.data, (call.row_index.dtype & 255) == MEMBER_I64, n, y.rows, y.data, words,
                   Int(taken.unsafe_ptr()))
        y = MemberMatrix(Int(taken.unsafe_ptr()), n, y.cols, y.dtype)
    if y.home != MEMBER_HOME_HOST or not (y.rows == n or y.rows * y.cols == n):
        return msel_spec_sides_targets(spec, n, 0, 0, 0, MselGroupCodes(), 1)
    var sides: MselSides
    if call.classes > 0 and y.dense_host(MEMBER_I32):
        sides = msel_spec_sides(spec, n, y.data, call.classes, MselGroupCodes())
    else:
        sides = msel_spec_sides_targets(spec, n, y.data if y.dense_host(MEMBER_F32) else 0, y.data, y.dtype & 255,
                                        MselGroupCodes(), y.cols if y.rows == n else 1)
    _ = len(taken)  # read through `y` above
    return sides^


def msel_record_sides(record: MemberSchemaRecord) -> MselSides:
    """The folds given to a state one by one (mojolearn_estimator_folds), as their splits. Once per fit, or once per
    clone of the state for a composition (`msel_record_cv`)."""
    var sides = MselSides()
    var train_at = 0
    var test_at = 0
    for f in range(len(record.fold_test_ends)):  # small-loop(the given folds)
        var tr = List[Int64](capacity=record.fold_train_ends[f] - train_at)
        for i in range(train_at, record.fold_train_ends[f]):  # driver-loop: over one fold's train rows
            tr.append(record.fold_train[i])
        var te = List[Int64](capacity=record.fold_test_ends[f] - test_at)
        for i in range(test_at, record.fold_test_ends[f]):  # driver-loop: over one fold's test rows
            te.append(record.fold_test[i])
        train_at = record.fold_train_ends[f]
        test_at = record.fold_test_ends[f]
        sides.train.append(tr^)
        sides.test.append(te^)
    return sides^


def msel_record_cv(record: MemberSchemaRecord) -> List[MselSplitSpec]:
    """The splits a state's own fit would take, as a spec a composition's clone of it carries: its given folds first, as
    there (`prep_target_splits`), else the splitter copied when the state was made; none for an integer cv. Once per
    nested estimator per construction."""
    if len(record.fold_test_ends) == 0:
        return record.cv_spec.copy()
    var sides = msel_record_sides(record)
    var spec = MselSplitSpec()
    spec.kind = MSEL_SPEC_LISTED
    swap(spec.listed_train, sides.train)
    swap(spec.listed_test, sides.test)
    var one = List[MselSplitSpec]()
    one.append(spec^)
    return one^


def msel_split_rows(mut held: PrepSplitsHeld) -> MemberMatrix:
    """`held`'s splits as MEMBER_SPLITS_GIVEN rows, four words a split, which `held` owns."""
    var count = held.sides.splits()
    held.rows = List[Int64](capacity=max(4 * count, 1))
    for s in range(count):  # small-loop(the splits, once per fit): their four words
        var tr_n = len(held.sides.train[s])
        var te_n = len(held.sides.test[s])
        held.rows.append(Int64(Int(held.sides.train[s].unsafe_ptr())) if tr_n > 0 else Int64(0))
        held.rows.append(Int64(tr_n))
        held.rows.append(Int64(Int(held.sides.test[s].unsafe_ptr())) if te_n > 0 else Int64(0))
        held.rows.append(Int64(te_n))
    return MemberMatrix(Int(held.rows.unsafe_ptr()), count, 4, MEMBER_I64)


def msel_word_splits(word: Float64, call: MemberCall, n: Int, mut held: PrepSplitsHeld) raises -> MemberMatrix:
    """The rows for a fit whose cv word `word` is minus a splitter spec's handle (module note): the splits of its n rows,
    held in `held`, which the caller names again after the rows' last read. Once per such fit."""
    held.sides = msel_call_sides(msel_spec_copy(Int(-word)), call, n)
    if held.sides.splits() == 0:
        raise Error("mojolearn: cv produced no (train, test) split")
    return msel_split_rows(held)
