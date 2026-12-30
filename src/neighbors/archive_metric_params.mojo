# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""metric_params IN A MODEL FILE: the optional member of the k-NN, DBSCAN, KernelDensity and HDBSCAN formats
(neighbors/archive_member_neighbors.mojo, dbscan/archive_member_density.mojo), as float64 words and back. Its own module so
that the density unit compiles no k-NN file, and neither file the metric's hook, its map or a distance. Imports layouts only.
Once per save or load.
"""
from core.archive_member_common import ArchiveLoad
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT
from core.native_archive_fields import native_archive_field_index
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import archive_exact, archive_f64
from core.native_archive_write import NativeArchiveMember
from core.native_archive_writer import archive_add_named, archive_f64_words
from neighbors.metric_space_words import (
    MSPACE_FORM_COV, MSPACE_FORM_NONE, MSPACE_FORM_VI, MSPACE_FORM_W, MSPACE_TAIL, MSPACE_TAIL_VALUES,
)

#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST, TREE_DICT (restated, as neighbors/metric_params_schema.mojo
#: restates them: that module imports the construction half of the host door)
comptime _TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_DICT = 22


def archive_metric_params_save(mut admitted: List[NativeArchiveMember], record: MemberSchemaRecord):
    """metric_params in a k-NN or DBSCAN file (lane w709), an optional member <f8: a file without it (every one written
    without the parameter or before it) loads as None, so the format keeps its version. One length test per save."""
    var params = metric_params_saved(record.words)
    if len(params) > 0:
        archive_add_named(admitted, archive_f64_words(String("metric_params"), params))


def archive_metric_params_load(members: List[NativeArchiveDecoded], mut load: ArchiveLoad) raises:
    """`archive_metric_params_save`'s member put back; the completing import makes the metric's map from it."""
    if native_archive_field_index(members, "metric_params") < 0:
        return
    var at = archive_exact(members, "metric_params", "<f8")
    var saved = List[Float64]()
    for k in range(members[at].layout.count):  # small-loop(the metric's own values, once per load)
        saved.append(archive_f64(members[at], k))
    load.put(String("metric_params"), metric_params_loaded(saved))


def metric_params_saved(words: List[Float64], first: Int = MSPACE_TAIL) -> List[Float64]:
    """The words a k-NN, DBSCAN or HDBSCAN model file keeps of metric_params, the tail itself: [the form, the size, the
    dict's p or 0], then the values as given; empty when the state was made without any. `words` the state's NEW words,
    `first` the tail's place in them (HDBSCAN: 15, after its own). Once per save."""
    var saved = List[Float64]()
    if len(words) < first + (MSPACE_TAIL_VALUES - MSPACE_TAIL):
        return saved^
    for k in range(first, len(words)):  # small-loop(the metric's own values)
        saved.append(words[k])
    return saved^


def metric_params_loaded(saved: List[Float64]) raises -> SchemaValue:
    """The dict `metric_params_saved` wrote, as the TREE a caller's dict arrives as: {'p': p, 'w': [...]} or a matrix as
    the list of its rows. The words come from a file: their layout is checked here, their values by the import that makes
    the map. Once per load."""
    var malformed = String("ValueError: mojolearn: the model bytes are malformed: metric_params")
    if len(saved) < 3:
        raise Error(malformed)
    var form = saved[0]
    if not (form == 0.0 or form == 1.0 or form == 2.0 or form == 3.0 or form == 4.0) or not (
            saved[1] >= 0.0 and saved[1] <= Float64(len(saved))) or not (saved[2] >= 0.0):
        raise Error(malformed)
    var matrix = Int(form) == MSPACE_FORM_COV or Int(form) == MSPACE_FORM_VI
    var d = Int(saved[1])
    var given_p = saved[2] != 0.0
    if len(saved) != 3 + (d * d if matrix else d) or (Int(form) == MSPACE_FORM_NONE) != (d == 0) or (
            form == 0.0 and not given_p):
        raise Error(malformed)
    var tree = SchemaValue(_TREE, 0.0, String(""))
    _node_put(tree, _TREE_DICT, (1 if given_p else 0) + (1 if d > 0 else 0), 0.0, String(""))
    if given_p:
        _node_put(tree, SCHEMA_VALUE_TEXT, 0, 0.0, String("p"))
        _node_put(tree, SCHEMA_VALUE_FLOAT, 0, saved[2], String(""))
    if d > 0:
        var key = String("w") if Int(form) == MSPACE_FORM_W else (
            String("VI") if Int(form) == MSPACE_FORM_VI else String("V"))
        _node_put(tree, SCHEMA_VALUE_TEXT, 0, 0.0, key^)
        _node_put(tree, _TREE_LIST, d, 0.0, String(""))
        for i in range(d):  # small-loop(the metric's own values)
            if matrix:
                _node_put(tree, _TREE_LIST, d, 0.0, String(""))
            for j in range(d if matrix else 1):  # small-loop(one row of a matrix)
                _node_put(tree, SCHEMA_VALUE_FLOAT, 0, saved[3 + (i * d + j if matrix else i)], String(""))
    tree.integer = Int64(len(tree.numbers))
    tree.number = Float64(len(tree.numbers))
    return tree^


def _node_put(mut tree: SchemaValue, kind: Int, count: Int, number: Float64, var text: String):
    """One node of a TREE value (core/member_param_tree.mojo's layout), after the nodes before it."""
    tree.exact.append(Int64(kind | (count << 8)))
    tree.exact.append(0)
    tree.numbers.append(number)
    tree.texts.append(text^)
