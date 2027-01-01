# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABELS OF A CLASSIFIER'S PARTIAL FIT IN A HAND-OFF SLOT (lane w1108; core/member_abi.mojo MEMBER_DEVICE_X_STEP):
what core/member_partial_classes.mojo does to a host batch, done where the batch's labels lie. The classes are resolved by
that module's own functions (`classes=` of the first call, or the record's); the batch is coded by the library's one
encoder run on the device, over its own classes, and those codes are written over the resolved ones by one launch through a
table of one word a class. A batch that holds every class, in order, needs no second launch. No row comes home, but for a
refused batch: the host's own coding then says the refusal, in its words and its order.

COST: once a partial_fit given a y in a slot; nothing for any other call. No state."""
from core.device_route import DeviceRoute
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.io.io_columns import member_handoff_columns
from core.io.io_core import member_handoff_home, member_handoff_new, member_words_view
from core.io.io_words import member_handoff_label_codes, member_handoff_recoded
from core.member_labels import member_labels_codes
from core.member_labels_types import MemberLabels
from core.member_partial_classes import (
    member_partial_classes_codes, member_partial_classes_outputs, member_partial_classes_table, member_partial_labels,
    member_partial_indicator_places, member_partial_labels_table, member_partial_outputs_table, member_warm_same_classes,
)
from core.member_handed_y import handed_indicator
from core.member_predict_dst import MemberLeft
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE


def handed_labels_among(route: DeviceRoute, mut y: MemberMatrix, known: MemberLabels, est: String,
                        mut held: List[MemberLeft]) raises -> List[MemberLabels]:
    """The labels of the hand-off view `y` (float32 or int32, one column) as int32 codes among the classes `known`: `y`
    becomes the view of the codes' slot, which `held` owns. Answers the batch's own classes; none, and `y` as it was, for a
    batch the host would refuse (a label that is no class or not one of these, text classes). One coding launch, at most
    one map; the batch's own classes come home, no row does."""
    var said = List[MemberLabels]()
    if known.is_text():
        return said^
    var words = List[UInt64]()
    var codes = MemberLeft(member_handoff_label_codes(route, y, words))
    if not codes.slot.given():
        return said^
    var own = MemberLabels(MEMBER_I64 if y.dtype == MEMBER_I32 else MEMBER_F64, words^)
    var place = List[Int32]()
    member_labels_codes(known, MemberMatrix(own.address(), own.count(), 1, own.dtype), est, place)
    var moved = False
    for c in range(own.count()):  # small-loop(the batch's own classes)
        if place[c] < 0:
            return said^
        moved = moved or place[c] != Int32(c)
    if moved:
        member_handoff_recoded(codes.slot, place)
    y = codes.slot.view()
    y.dtype = MEMBER_I32
    held.append(codes^)
    said.append(own^)
    return said^


def handed_partial_classes(route: DeviceRoute, known: List[MemberLabels], given: List[SchemaValue], mut y: MemberMatrix,
                           rows: Int, est: String, mut held: List[MemberLeft], mut table: List[MemberLabels]) raises -> Int:
    """`member_partial_classes_codes` (the naive Bayes rule and words) of a batch in a slot. Returns the class count."""
    member_partial_classes_table(known, given, y.dtype, est, table)
    var count = known[0].count() if len(known) > 0 else table[0].count()
    var own = List[MemberLabels]()
    if y.rows == rows and len(known) > 0:
        own = handed_labels_among(route, y, known[0], est, held)
    elif y.rows == rows:
        own = handed_labels_among(route, y, table[0], est, held)
    if len(own) == 0:
        var home = member_handoff_home(route, y)
        var view = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
        var codes = List[Int32]()
        var again = List[MemberLabels]()
        _ = member_partial_classes_codes(known, given, view, rows, est, codes, again)  # (raises: the batch is refused)
        _ = len(home)  # read through its address above
        raise Error(_disagree(est))
    return count


def handed_partial_labels(route: DeviceRoute, known: List[MemberLabels], takes_classes: Bool, given: List[SchemaValue],
                          mut y: MemberMatrix, est: String, mut held: List[MemberLeft], mut table: List[MemberLabels],
                          warm: Bool = False) raises -> Int:
    """`member_partial_labels` (the neural rule and words) of a batch in a slot. Returns the class count."""
    var first = len(known) == 0
    var own = List[MemberLabels]()
    if takes_classes:
        member_partial_labels_table(known, given, y.dtype, est, table)
    elif first:
        # the first call's own labels fix the classes
        var words = List[UInt64]()
        var codes = MemberLeft(member_handoff_label_codes(route, y, words))
        if codes.slot.given():
            table.append(MemberLabels(MEMBER_I64 if y.dtype == MEMBER_I32 else MEMBER_F64, words^))
            y = codes.slot.view()
            y.dtype = MEMBER_I32
            held.append(codes^)
            return table[0].count()
        _refused(route, known, takes_classes, given, y, est, warm)
    if first:
        own = handed_labels_among(route, y, table[0], est, held)
    else:
        own = handed_labels_among(route, y, known[0], est, held)
    if len(own) == 0:
        _refused(route, known, takes_classes, given, y, est, warm)
    if warm:
        if first:
            member_warm_same_classes(table[0], own[0])
        else:
            member_warm_same_classes(known[0], own[0])
    return table[0].count() if first else known[0].count()


def handed_partial_indicator(route: DeviceRoute, known: List[MemberLabels], given: List[SchemaValue], mut y: MemberMatrix,
                             est: String, mut held: List[MemberLeft], mut table: List[MemberLabels],
                             takes_classes: Bool = True) raises -> Int:
    """`member_partial_indicator` (MLPClassifier's label indicator; with `takes_classes` False, lane w1152, a recurrent
    classifier's, whose first call's columns are the classes) of a batch in a slot, whose truth is made there
    (core/member_handed_y.mojo `handed_indicator`; audit w1108a). Returns the columns."""
    if takes_classes or len(known) > 0 or (len(given) > 0 and given[0].kind != SCHEMA_VALUE_NONE):
        member_partial_labels_table(known, given, y.dtype, est, table)
    var columns = handed_indicator(route, y, est, held)
    return member_partial_indicator_places(known, columns, est, table)


def _refused(route: DeviceRoute, known: List[MemberLabels], takes_classes: Bool, given: List[SchemaValue], y: MemberMatrix,
             est: String, warm: Bool) raises:
    """The refusal of a batch `handed_partial_labels` could not code, by the host's own coding of it. Always raises."""
    var home = member_handoff_home(route, y)
    var view = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
    var codes = List[Int32]()
    var again = List[MemberLabels]()
    _ = member_partial_labels(known, takes_classes, given, view, est, codes, again, warm)
    _ = len(home)  # read through its address above
    raise Error(_disagree(est))


def handed_partial_outputs(route: DeviceRoute, known: List[MemberLabels], given: List[SchemaValue], mut y: MemberMatrix,
                           rows: Int, est: String, mut held: List[MemberLeft], mut table: List[MemberLabels],
                           mut counts: List[Int]) raises:
    """`member_partial_classes_outputs` (MultiOutputClassifier's rule and words) of a batch in a slot, rows x outputs labels:
    each output taken out of the slot, coded among its own classes and laid in its place in one slot of rows x outputs
    codes, a launch each beside the coding (core/member_handed_y.mojo `handed_label_columns`, of a fit)."""
    var outputs = y.cols
    member_partial_outputs_table(known, given, y.dtype, outputs, est, table, counts)
    var labels = y
    var fresh = len(known) == 0
    if outputs == 1:
        var own = List[MemberLabels]()
        if fresh:
            own = handed_labels_among(route, y, table[0], est, held)
        else:
            own = handed_labels_among(route, y, known[0], est, held)
        if len(own) > 0:
            return
    else:
        var joined = MemberLeft(member_handoff_new(route, labels.rows, outputs))
        var into = joined.slot.view()
        var first: List[Int32] = [Int32(0)]
        var coded = True
        for j in range(outputs):  # small-loop(the outputs)
            var column = MemberLeft(member_handoff_new(route, labels.rows, 1))
            var one = column.slot.view()
            var which: List[Int32] = [Int32(j)]
            member_handoff_columns(route, labels, which, one, 0, 1.0)
            one.dtype = labels.dtype
            var made = List[MemberLeft]()  # (this output's codes, freed with it)
            var own = List[MemberLabels]()
            if fresh:
                own = handed_labels_among(route, one, table[j], est, made)
            else:
                own = handed_labels_among(route, one, known[j], est, made)
            if len(own) == 0:
                coded = False
                break
            member_handoff_columns(route, one, first, into, j, 1.0)
            _ = column.slot.given()  # read by the coding above
            _ = len(made)
        if coded:
            into.dtype = MEMBER_I32
            y = into
            held.append(joined^)
            return
    var home = member_handoff_home(route, labels)
    var view = MemberMatrix(member_words_view(home, labels.rows, labels.cols).data, labels.rows, labels.cols, labels.dtype)
    var codes = List[Int32]()
    var again = List[MemberLabels]()
    var counted = List[Int]()
    member_partial_classes_outputs(known, given, view, rows, est, codes, again, counted)  # (raises)
    _ = len(home)  # read through its address above
    raise Error(_disagree(est))


def _disagree(est: String) -> String:
    """The device refused a batch that the host codes (never expected)."""
    return "RuntimeError: mojolearn core: the device refused a batch of labels " + est + ".partial_fit codes on the host"
