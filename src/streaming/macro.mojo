# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTERS OF A STREAM, made of its micro-clusters when they are asked (streaming/micro_cells.mojo THE GROUPS): CluStream's by the library's KMeans over
the micro-clusters' centres with their weights as sample_weight, DenStream's by its DBSCAN over the core ones. Each estimator is made by name and fitted
once through the library's C functions (core/estimator_form.mojo), so k-means and DBSCAN are not written here and an edit of theirs does not rebuild this
unit.

WHAT COMES HOME: the number of points, which sizes the fit, and the fit's labels, one a point, which KMeans and DBSCAN answer on the host. The centres and
the weights are lent where they lie. State: none."""
from core.device_write import DEVICE_ARRAY_BIT
from core.estimator_form import FORM_READS_WEIGHTS, EstimatorForm, FormBeside, FormX
from core.fn_f5_shared import f5_lent
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SchemaValue
from core.result_store import ResultArray
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from streaming.learn import _came_home
from streaming.micro_cells import MK_CLUSTREAM, MS_EPSILON, MS_GROUPS, MS_KIND, MS_SEED_HIGH, MS_SEED_LOW, MU_HEAD, NO_GROUP
from streaming.request import Given, StreamAnswers
from streaming.words import SC_MACRO_COUNT, SC_MACRO_LABEL, SC_MACRO_NEAREST, SC_MACRO_PACK, SC_MACRO_PICTURE, SC_MACRO_TELL


def _setting(mut keys: List[String], mut values: List[SchemaValue], key: String, kind: Int, value: Float64):
    keys.append(key.copy())
    values.append(SchemaValue(kind, value, String("")))


def _clustered(head: List[Float64], points: Int, weights: Int, count: Int, d: Int) raises -> List[Int]:
    """The label of each of `count` points, float32 rows at `points` on this column's side, with their weights at `weights`."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    var name = String("KMeans")
    var by_weight = head[MS_KIND] == Float64(MK_CLUSTREAM)
    if by_weight:
        _setting(keys, values, String("n_clusters"), SCHEMA_VALUE_INT, min(head[MS_GROUPS], Float64(count)))
        _setting(keys, values, String("random_state"), SCHEMA_VALUE_INT, head[MS_SEED_LOW] + 65536.0 * head[MS_SEED_HIGH])
    else:
        name = String("DBSCAN")
        _setting(keys, values, String("eps"), SCHEMA_VALUE_FLOAT, 2.0 * head[MS_EPSILON])
        _setting(keys, values, String("min_samples"), SCHEMA_VALUE_INT, 1.0)
    var form = EstimatorForm(name, String("streaming.macro_clusters"), keys, values)
    var word = MEMBER_F32
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        word = MEMBER_F32 | DEVICE_ARRAY_BIT
    var x = FormX(form, points, count, d, word)
    var beside = FormBeside(form, x, weights if by_weight else 0, count, 1, word, FORM_READS_WEIGHTS)
    form.fit(x.view, MemberMatrix(), beside.view, 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    beside.keep()
    _came_home()  # (the labels: KMeans and DBSCAN answer them on the host)
    var found = List[ResultArray]()
    form.attribute(String("labels_"), String("labels"), found)
    if len(found) < 1 or found[0].on_device() or (found[0].dtype != MEMBER_I32 and found[0].dtype != MEMBER_I64) or found[0].count() != count:
        raise Error("RuntimeError: mojolearn.streaming: " + name + ".labels_ is no host array of a whole number a point")
    var short = found[0].dtype == MEMBER_I32
    var narrow = f5_lent[DType.int32](Int(found[0].data.unsafe_ptr()), count if short else 0)
    var wide = f5_lent[DType.int64](Int(found[0].data.unsafe_ptr()), 0 if short else count)
    var labels = List[Int](capacity=count)
    for k in range(count):  # small-loop(a model's micro-clusters)
        labels.append(Int(narrow[k]) if short else Int(wide[k]))
    _ = len(found)  # read through its address above
    return labels^


def macro_told_on[C: WordColumn](head: List[Float64], d: Int, q: Int, pictured: Bool, words: Int, state: Given, x: Given, n: Int, lead: List[Int],
                                 mut answers: StreamAnswers) raises:
    """The groups of the micro-clusters of a record of `words` numbers: their centres, their weights, the group of each micro-cluster, and that of each of
    n rows at `x` (0: none are given), whose answer has the axes `lead`. `pictured`: by the picture the record holds."""
    var points = words
    var weights = points + q * d
    var ranks = weights + q
    var total = ranks + q
    var labels = total + 1
    var groups = labels + q
    var centres = groups + q
    var masses = centres + q * d
    var rows = masses + q
    var told = rows + n * d
    var c = C(told + n, 1)
    c.load(0, state.address, words, state.wide, state.there)
    if pictured:
        c.run[SC_MACRO_PICTURE](q * (MU_HEAD + d), 0, 0, 1, QuadArgs())
    c.run[SC_MACRO_PACK](q, 0, 0, d + 32 * q, QuadArgs(points, weights, ranks))
    c.run[SC_MACRO_COUNT](1, 0, 0, q, QuadArgs(ranks, q, total))
    _came_home()
    var count = Int(c.take(total, 1)[0])
    var made = 0
    if count > 0:
        var there = not MEMBER_ROUTE_COLUMN_HOST
        var lent_points = c.lend_room(count * d)
        var lent_weights = c.lend_room(count)
        c.give(points, count * d, lent_points, False, there)
        c.give(weights, count, lent_weights, False, there)
        var found = _clustered(head, lent_points, lent_weights, count, d)
        var told_labels = List[UInt64](capacity=count)
        for k in range(count):  # small-loop(a model's micro-clusters)
            made = max(made, found[k] + 1)
            told_labels.append(UInt64(found[k]) if found[k] >= 0 else NO_GROUP)
        c.put(labels, told_labels^)
    c.run[SC_MACRO_LABEL](q, 0, 0, d * q, QuadArgs(ranks, labels, groups))
    c.run[SC_MACRO_TELL](made, 0, 0, 2 * d * q, QuadArgs(groups, centres, masses))
    if n > 0:
        c.load(rows, x.address, n * d, x.wide, x.there)
        c.run[SC_MACRO_NEAREST](n, 0, 0, 3 * d * q, QuadArgs(rows, groups, told))
    var to_centres = answers.add("centers", [made, d], MEMBER_F32)
    var to_weights = answers.add("weights", List[Int](length=1, fill=made), MEMBER_F32)
    var to_groups = answers.add("groups", List[Int](length=1, fill=q), MEMBER_I64)
    var to_rows = answers.add("labels", lead, MEMBER_I64)
    c.give(centres, made * d, to_centres.address, to_centres.wide, to_centres.there)
    c.give(masses, made, to_weights.address, to_weights.wide, to_weights.there)
    c.give(groups, q, to_groups.address, to_groups.wide, to_groups.there)
    c.give(told, n, to_rows.address, to_rows.wide, to_rows.there)
    c.finish()
