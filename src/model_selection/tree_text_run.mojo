# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FITTED DECISION TREE AS TEXT (lane w818, 2026-12-24): scikit-learn 1.9.1's `sklearn.tree.export_text` and
`export_graphviz` (sklearn/tree/_export.py), operations 9 and 10 of the cross-validation tools' entry, which serves the
functions that borrow a fitted estimator (model_selection/msel_cv_entry.mojo; core/schema/functions/tree.json).

Both read `tree_`'s own arrays (ensemble/forest_member_run.mojo FM_BLOCK_TREE) and write characters: nothing is computed
that a device could change, so they run on the host on every column. The nodes are walked in scikit-learn's order, a node
before its left subtree before its right one, by a list of what is left to write in place of recursion. The NODE NUMBERS
are this library's (`tree_`'s order, a node's two children side by side), which scikit-learn numbers in the walk's order.

Numbers are written as Python writes them: `format(x, '.nf')` (core/float_text.mojo) and `str(round(x, n))`. The colours
of `filled=True` are float64 with pinned products.

Once per call: one pass over the tree's nodes. No state."""
from std.memory import bitcast
from checks.numerics import identical_mul64
from core.archive_member_common import archive_block, archive_f64_at
from core.fn_entry_kit import fn_lent, fn_text
from core.fn_f5_shared import f5_text_field
from core.fn_words import fn_given, fn_word_int
from core.abi.abi_core import MEMBER_BLOCK_FAMILY, MemberPlan
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_host_surface import member_host_shape
from core.member_labels_types import MemberLabels, MEMBER_LABELS_TEXT
from core.member_schema_text import schema_float_fixed, schema_float_repr, schema_parse_float
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from core.result_store import ResultArray, result_mint

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]

#: ensemble/forest_member_run.mojo FM_BLOCK_TREE (tree_'s ten arrays) and FM_BLOCK_N_OUTPUTS
comptime _TREE = MEMBER_BLOCK_FAMILY + 40
comptime _N_OUTPUTS = MEMBER_BLOCK_FAMILY + 32

#: class_names' forms in the request (int 12)
comptime _NAMES_NONE = 0
comptime _NAMES_TRUE = 1
comptime _NAMES_GIVEN = 2


struct _Tree(Movable):
    """The fitted tree as the walk reads it."""
    var name: String
    var classifier: Bool
    var criterion: String
    var features: Int
    var outputs: Int
    var classes: Int  # of an output (1: a regressor)
    var classes_shown: List[String]  # classes_ of a fit on one output, as Python's str() writes each
    var left: List[Int]
    var right: List[Int]
    var feature: List[Int]
    var samples: List[Int]
    var threshold: List[Float64]
    var value: List[Float64]  # nodes x (outputs x classes)
    var impurity: List[Float64]  # empty when it was not asked for
    var weighted: List[Float64]

    def __init__(out self, who: String, handle: Int, impurity: Bool) raises:
        if handle == 0:
            raise Error("TypeError: " + who + "(): decision_tree is a fitted Mojolearn decision tree (a state handle of this "
                        + "library)")
        var entry = member_state_find(handle)
        self.name = entry[].record.name.copy()
        self.classifier = self.name == "DecisionTreeClassifier" or self.name == "ExtraTreeClassifier"
        if not self.classifier and self.name != "DecisionTreeRegressor" and self.name != "ExtraTreeRegressor":
            raise Error("InvalidParameterError: The 'decision_tree' parameter of " + who + " must be an instance of "
                        + "'DecisionTreeClassifier' or an instance of 'DecisionTreeRegressor'. Got " + self.name + "() "
                        + "instead.")
        if not entry[].record.fitted:
            raise Error("NotFittedError: This " + self.name + " instance is not fitted yet. Call 'fit' with appropriate "
                        + "arguments before using this estimator.")
        self.criterion = String("gini") if self.classifier else String("squared_error")
        for i in range(len(entry[].record.keys)):  # small-loop(the model's named values)
            if entry[].record.keys[i] == "criterion" and entry[].record.values[i].kind == SCHEMA_VALUE_TEXT:
                self.criterion = entry[].record.values[i].text.copy()
        self.features = member_host_shape(entry[].plan, entry[].state, entry[].record.mask, entry[].record.fitted_shape)[0]
        self.left = _ints(entry[].plan, entry[].state, 0, self.name)
        self.right = _ints(entry[].plan, entry[].state, 1, self.name)
        self.feature = _ints(entry[].plan, entry[].state, 2, self.name)
        self.samples = _ints(entry[].plan, entry[].state, 6, self.name)
        self.threshold = _floats(entry[].plan, entry[].state, 3, self.name)
        self.value = _floats(entry[].plan, entry[].state, 4, self.name)
        self.impurity = _floats(entry[].plan, entry[].state, 5, self.name) if impurity else List[Float64]()
        self.weighted = _floats(entry[].plan, entry[].state, 7, self.name)
        self.outputs = max(1, Int(archive_f64_at(archive_block(entry[].plan, entry[].state, _N_OUTPUTS, self.name), 0,
                                                 self.name)))
        self.classes = len(self.value) // (max(len(self.left), 1) * self.outputs)
        self.classes_shown = List[String]()
        if self.classifier and self.outputs == 1:
            for c in range(self.classes):  # small-loop(the classes)
                self.classes_shown.append(_class_text(entry[].record.labels[0], c) if len(entry[].record.labels) > 0
                                          else String(c))

    def heaviest(self, node: Int) -> Int:
        """np.argmax of the node's words of output 0 (the first of equals)."""
        var at = node * self.outputs * self.classes
        var best = 0
        for c in range(1, self.classes):  # small-loop(the classes)
            if self.value[at + c] > self.value[at + best]:
                best = c
        return best


def _ints(plan: MemberPlan, state: Int, item: Int, est: String) raises -> List[Int]:
    var view = archive_block(plan, state, _TREE + item, est)
    if view.dtype != MEMBER_I64:
        raise Error("RuntimeError: mojolearn core: " + est + ".tree_'s array " + String(item) + " is not int64")
    var words = fn_lent[DType.int64](view.data, view.rows * view.cols)
    var held = List[Int](capacity=len(words))
    for i in range(len(words)):  # small-loop(the tree's nodes)
        held.append(Int(words[i]))
    return held^


def _floats(plan: MemberPlan, state: Int, item: Int, est: String) raises -> List[Float64]:
    var view = archive_block(plan, state, _TREE + item, est)
    if view.dtype != MEMBER_F64:
        raise Error("RuntimeError: mojolearn core: " + est + ".tree_'s array " + String(item) + " is not float64")
    var words = fn_lent[DType.float64](view.data, view.rows * view.cols)
    var held = List[Float64](capacity=len(words))
    for i in range(len(words)):  # small-loop(the tree's nodes)
        held.append(words[i])
    return held^


def _class_text(labels: MemberLabels, c: Int) raises -> String:
    """classes_[c] as Python's str() writes it."""
    if labels.dtype == MEMBER_LABELS_TEXT:
        var start = Int(labels.words[c])
        var stop = Int(labels.words[c + 1]) - 1 if c + 1 < len(labels.words) else len(labels.text) - 1
        return fn_text(Int(labels.text.unsafe_ptr()) + start, stop - start)
    if labels.dtype == MEMBER_F64:
        return schema_float_repr(bitcast[DType.float64](labels.words[c]))
    return String(bitcast[DType.int64](labels.words[c]))


def _names(a: _IntP, q: _IntP, address: Int, length: Int, count: Int) raises -> List[String]:
    """A list of names the request lends (joined by chr(31)): none for an empty list."""
    var held = List[String]()
    if q[unsafe_offset=count] < 1:
        return held^
    var joined = fn_text(a[unsafe_offset=address], q[unsafe_offset=length])
    for part in joined.split("\x1f"):  # small-loop(the names)
        held.append(String(part))
    return held^


def _rounded(x: Float64, places: Int) raises -> String:
    """str(round(x, places)): the decimal nearest x of that many places, read back and written the shortest way."""
    return schema_float_repr(schema_parse_float(schema_float_fixed(x, places)).number)


# ---------------------------------------------------------------- export_text


def tree_export_text(a: _IntP, q: _IntP) raises -> Int:
    """`export_text(decision_tree, *, feature_names=None, class_names=None, max_depth=10, spacing=3, decimals=2,
    show_weights=False)`: the RESULT of one text field.

    ints 5 the tree's handle, 8 / 9 feature_names' bytes and count, 10 given, 12 class_names' form, 13 / 14 its bytes and
    count, 15 max_depth, 16 spacing, 17 decimals, 18 show_weights; addresses 3 feature_names, 4 class_names."""
    var t = _Tree("export_text", q[unsafe_offset=5], False)
    var feature_names = _names(a, q, 3, 8, 9)
    var class_names = _names(a, q, 4, 13, 14)
    if t.classifier:
        if fn_word_int(q, 12) != _NAMES_GIVEN:
            class_names = t.classes_shown.copy()
        elif t.outputs == 1 and len(class_names) != t.classes:
            raise Error("ValueError: When `class_names` is an array, it should contain as many items as "
                        + "`decision_tree.classes_`. Got " + String(len(class_names)) + " while the tree was fitted with "
                        + String(t.classes) + " classes.")
    if fn_given(q, 10) and len(feature_names) != t.features:
        raise Error("ValueError: feature_names must contain " + String(t.features) + " elements, got "
                    + String(len(feature_names)))
    var max_depth = q[unsafe_offset=15]
    var decimals = q[unsafe_offset=17]
    var nodes = len(t.left)
    # each node's height in levels (children follow their parent)
    var height = List[Int](length=nodes, fill=1)
    for k in range(nodes):  # small-loop(the tree's nodes)
        var i = nodes - 1 - k
        if t.left[i] != -1:
            height[i] = 1 + max(height[t.left[i]], height[t.right[i]])
    var gap = String()
    var dash = String()
    for _ in range(q[unsafe_offset=16]):  # small-loop(the characters of one level)
        gap += " "
        dash += "-"
    var report = String()
    # what is left to write, the next one last: a node, its depth, and whether its left side is written already
    var node: List[Int] = [0]
    var depth: List[Int] = [1]
    var second: List[Bool] = [False]
    while len(node) > 0:  # small-loop(the tree's nodes, an inner one twice)
        var i = node.pop()
        var d = depth.pop()
        var right_side = second.pop()
        var indent = String()
        for _ in range(d - 1):  # small-loop(the levels above)
            indent += "|" + gap
        indent += "|" + dash
        if t.left[i] != -1 and d <= max_depth + 1:
            var name = feature_names[t.feature[i]].copy() if len(feature_names) > 0 else "feature_" + String(t.feature[i])
            report += indent + " " + name + (" >  " if right_side else " <= ") + schema_float_fixed(t.threshold[i], decimals)
            report += "\n"
            if not right_side:
                node.append(i)
                depth.append(d)
                second.append(True)
            node.append(t.right[i] if right_side else t.left[i])
            depth.append(d + 1)
            second.append(False)
            continue
        if t.left[i] != -1:
            report += indent + " truncated branch of depth " + String(height[i]) + "\n"
            continue
        # a leaf: its values (of several outputs, each output's first)
        var shown = t.classes if t.outputs == 1 else t.outputs
        var step = 1 if t.outputs == 1 else t.classes
        var words = String("[")
        var best = 0
        for c in range(shown):  # small-loop(the classes, or the outputs)
            var v = t.value[i * t.outputs * t.classes + c * step]
            if v > t.value[i * t.outputs * t.classes + best * step]:
                best = c
            if t.classifier:
                v = identical_mul64(v, t.weighted[i])
            words += (", " if c > 0 else "") + schema_float_fixed(v, decimals)
        words += "]"
        if not t.classifier:
            report += indent + " value: " + words + "\n"
            continue
        if q[unsafe_offset=18] != 0:
            report += indent + " weights: " + words
        else:
            report += indent
        report += " class: " + (class_names[best] if t.outputs == 1 and t.classes != 1 else String(best)) + "\n"
    var fields = List[ResultArray]()
    fields.append(f5_text_field("report", [report], 0))
    return result_mint(-1, fields^)


# ---------------------------------------------------------------- export_graphviz


struct _Colours(Movable):
    """_BaseTreeExporter's fill colours: one hue a class (`_color_brew`), its strength the lead of the heaviest class, a
    regressor's value or a multi-output fit's impurity between the tree's least and largest."""
    var hues: List[Int]  # r, g, b of each
    var bounded: Bool
    var low: Float64
    var high: Float64

    def __init__(out self, t: _Tree, asked: Bool):
        self.hues = List[Int]()
        self.bounded = False
        self.low = 0.0
        self.high = 0.0
        if not asked:
            return
        # s, v = 0.75, 0.9: c = s v, m = v - c
        var c = identical_mul64(0.75, 0.9)
        var m = 0.9 - c
        var step = 360.0 / Float64(t.classes)
        for k in range(t.classes):  # small-loop(the classes)
            var h_bar = Float64(Int(25.0 + identical_mul64(Float64(k), step))) / 60.0
            var x = identical_mul64(c, 1.0 - abs(h_bar - identical_mul64(2.0, Float64(Int(h_bar / 2.0))) - 1.0))
            var part = Int(h_bar)
            var r = c if part == 0 or part >= 5 else (x if part == 1 or part == 4 else 0.0)
            var g = c if part == 1 or part == 2 else (x if part == 0 or part == 3 or part == 6 else 0.0)
            var b = c if part == 3 or part == 4 else (x if part == 2 or part == 5 else 0.0)
            self.hues.append(Int(identical_mul64(255.0, r + m)))
            self.hues.append(Int(identical_mul64(255.0, g + m)))
            self.hues.append(Int(identical_mul64(255.0, b + m)))
        if t.outputs != 1:
            self.bounded = True
            self.low = -t.impurity[0]
            self.high = -t.impurity[0]
            for i in range(len(t.impurity)):  # small-loop(the tree's nodes)
                self.low = min(self.low, -t.impurity[i])
                self.high = max(self.high, -t.impurity[i])
        elif t.classes == 1:
            self.low = t.value[0]
            self.high = t.value[0]
            for i in range(len(t.value)):  # small-loop(the tree's nodes)
                self.low = min(self.low, t.value[i])
                self.high = max(self.high, t.value[i])
            self.bounded = self.low != self.high

    def of(self, t: _Tree, node: Int) -> String:
        var alpha = 0.0
        var hue = 0
        if self.bounded:
            var v = -t.impurity[node] if t.outputs != 1 else t.value[node]
            if self.high > self.low:
                alpha = (v - self.low) / (self.high - self.low)
        else:
            hue = t.heaviest(node)
            var first = -1.0
            var next = -1.0
            for c in range(t.classes):  # small-loop(the classes)
                var v = t.value[node * t.classes + c]
                if v > first:
                    next = first
                    first = v
                elif v > next:
                    next = v
            if t.classes > 1 and next < 1.0:
                alpha = (first - next) / (1.0 - next)
        var text = String("#")
        for k in range(3):  # small-loop(red, green, blue)
            var mixed = identical_mul64(alpha, Float64(self.hues[3 * hue + k])) + identical_mul64(1.0 - alpha, 255.0)
            text += _hex2(_half_even(mixed))
        return text


def _half_even(x: Float64) -> Int:
    """round(x) of a value that is not negative: the nearest whole number, the even one of two."""
    var whole = Int(x)
    var rest = x - Float64(whole)
    if rest > 0.5 or (rest == 0.5 and whole % 2 == 1):
        whole += 1
    return whole


def _hex1(v: Int) -> String:
    return chr(48 + v if v < 10 else 87 + v)


def _hex2(v: Int) -> String:
    return _hex1(v // 16) + _hex1(v % 16)


def _quoted(name: String) -> String:
    """`str_escape`: a quotation mark in a name, for the DOT text."""
    return name.replace('"', '\\"')


struct _Words(Movable):
    """_DOTTreeExporter's characters: plain, or special_characters=True's HTML-like labels."""
    var number: String
    var sub: String
    var end_sub: String
    var at_most: String
    var line: String
    var open: String
    var close: String

    def __init__(out self, special: Bool):
        self.number = String("&#35;") if special else String("#")
        self.sub = String("<SUB>") if special else String("[")
        self.end_sub = String("</SUB>") if special else String("]")
        self.at_most = String("&le;") if special else String("<=")
        self.line = String("<br/>") if special else String("\\n")
        self.open = String("<") if special else String('"')
        self.close = String(">") if special else String('"')


def _value_text(t: _Tree, node: Int, proportion: Bool, precision: Int, w: _Words) raises -> String:
    """`value` as node_to_str prints it: a class count (a class weight), a class fraction (proportion), or a
    regressor's value; one bracketed row an output when there are several."""
    var at = node * t.outputs * t.classes
    var width = t.outputs * t.classes
    var scaled = List[Float64](capacity=width)
    var whole = t.classes != 1 and not proportion
    for c in range(width):  # small-loop(the node's words)
        var v = t.value[at + c]
        if t.classes != 1 and not proportion:
            v = identical_mul64(v, t.weighted[node])
            whole = whole and v == Float64(Int(v))
        scaled.append(v)
    var text = String()
    for o in range(t.outputs):  # small-loop(the outputs)
        if o > 0:
            text += w.line
        if t.classes != 1 or t.outputs != 1:
            text += "["
        for c in range(t.classes):  # small-loop(the classes)
            var v = scaled[o * t.classes + c]
            text += (", " if c > 0 else "") + (String(Int(v)) if whole else _rounded(v, precision))
        if t.classes != 1 or t.outputs != 1:
            text += "]"
    return "[" + text + "]" if t.outputs != 1 else text


def tree_export_graphviz(a: _IntP, q: _IntP) raises -> Int:
    """`export_graphviz(decision_tree, out_file=None, *, max_depth=None, feature_names=None, class_names=None,
    label='all', filled=False, leaves_parallel=False, impurity=True, node_ids=False, proportion=False, rotate=False,
    rounded=False, special_characters=False, precision=3, fontname='helvetica')`: the DOT text, or the file it writes.

    ints 5 the tree's handle, 8 / 9 / 10 feature_names' bytes, count and given, 12 class_names' form, 13 / 14 its bytes
    and count, 15 max_depth, 16 given, 17 precision, 18 label (0 all, 1 root, 2 none), 19 filled, 22 leaves_parallel,
    23 impurity, 24 node_ids, 25 proportion, 26 rotate, 0 rounded, 1 special_characters, 20 the font's bytes, 21
    out_file's bytes; addresses 3 feature_names, 4 class_names, 5 fontname, 6 out_file."""
    var filled = q[unsafe_offset=19] != 0
    var parallel = q[unsafe_offset=22] != 0
    var impurity = q[unsafe_offset=23] != 0
    var rotate = q[unsafe_offset=26] != 0
    var rounded = q[unsafe_offset=0] != 0
    var t = _Tree("export_graphviz", q[unsafe_offset=5], impurity)
    if filled and not impurity and t.outputs != 1:
        t = _Tree("export_graphviz", q[unsafe_offset=5], True)  # (a multi-output tree is coloured by its impurity)
    var w = _Words(q[unsafe_offset=1] != 0)
    var feature_names = _names(a, q, 3, 8, 9)
    var class_names = _names(a, q, 4, 13, 14)
    var names = fn_word_int(q, 12)
    if fn_given(q, 10) and len(feature_names) != t.features:
        raise Error("ValueError: Length of feature_names, " + String(len(feature_names))
                    + " does not match number of features, " + String(t.features))
    if names == _NAMES_GIVEN and t.classes != 1 and t.outputs == 1 and len(class_names) < t.classes:
        raise Error("IndexError: list index out of range: class_names holds " + String(len(class_names))
                    + " names, the tree has " + String(t.classes) + " classes")
    var limit = min(q[unsafe_offset=15], len(t.left)) if fn_given(q, 16) else len(t.left)
    var precision = q[unsafe_offset=17]
    var font = fn_text(a[unsafe_offset=5], q[unsafe_offset=20])
    var colours = _Colours(t, filled)
    var text = String("digraph Tree {\nnode [shape=box")
    if filled or rounded:
        var style = String("filled") if filled else String()
        if rounded:
            style += ", rounded" if filled else "rounded"
        text += ', style="' + style + '", color="black"'
    text += ', fontname="' + font + '"] ;\n'
    if parallel:
        text += "graph [ranksep=equally, splines=polyline] ;\n"
    text += 'edge [fontname="' + font + '"] ;\n'
    if rotate:
        text += "rankdir=LR ;\n"
    var ranks = List[String](length=limit + 2, fill=String())  # the nodes of each depth, then (last) the leaves
    var leaves = limit + 1
    var node: List[Int] = [0]
    var parent: List[Int] = [-1]
    var depth: List[Int] = [0]
    while len(node) > 0:  # small-loop(the tree's nodes)
        var i = node.pop()
        var above = parent.pop()
        var d = depth.pop()
        var leaf = t.left[i] == -1
        var cropped = d > limit
        var rank = leaves if leaf or cropped else d
        var beside = ranks[rank].byte_length() > 0
        ranks[rank] += (String("; ") if beside else String()) + String(i)
        if cropped:
            text += String(i) + ' [label="(...)"' + (', fillcolor="#C0C0C0"' if filled else "") + "] ;\n"
            text += String(above) + " -> " + String(i) + " ;\n"
            continue
        text += String(i) + " [label=" + _node_text(t, i, w, feature_names, class_names, names, q[unsafe_offset=18], impurity,
                                                         q[unsafe_offset=24] != 0, q[unsafe_offset=25] != 0, precision)
        if filled:
            text += ', fillcolor="' + colours.of(t, i) + '"'
        text += "] ;\n"
        if above >= 0:
            text += String(above) + " -> " + String(i)
            if above == 0:
                var is_left = t.left[0] == i
                text += " [labeldistance=2.5, labelangle=" + ("45" if is_left != rotate else "-45")
                text += ', headlabel="' + ("True" if is_left else "False") + '"]'
            text += " ;\n"
        if not leaf:
            node.append(t.right[i])
            parent.append(i)
            depth.append(d + 1)
            node.append(t.left[i])
            parent.append(i)
            depth.append(d + 1)
    if parallel:
        # sorted(self.ranks): the depths as texts, then 'leaves'
        var order = List[Int]()
        for d in range(leaves):  # small-loop(the depths)
            if ranks[d].byte_length() == 0:
                continue
            var at = len(order)
            order.append(d)
            while at > 0 and String(order[at - 1]) > String(d):  # small-loop(one depth's place)
                order[at] = order[at - 1]
                at -= 1
            order[at] = d
        order.append(leaves)
        for k in range(len(order)):  # small-loop(the depths)
            text += "{rank=same ; " + ranks[order[k]] + "} ;\n"
    text += "}"
    var fields = List[ResultArray]()
    if a[unsafe_offset=6] != 0:
        var path = fn_text(a[unsafe_offset=6], q[unsafe_offset=21])
        try:
            with open(path, "w") as handle:
                handle.write(text)
        except error:
            raise Error("OSError: cannot write '" + path + "': " + String(error))
    else:
        fields.append(f5_text_field("dot_data", [text], 0))
    return result_mint(-1, fields^)


def _node_text(t: _Tree, i: Int, w: _Words, feature_names: List[String], class_names: List[String], names: Int, label: Int,
               impurity: Bool, node_ids: Bool, proportion: Bool, precision: Int) raises -> String:
    """_BaseTreeExporter.node_to_str: the label of node i."""
    var labels = label == 0 or (label == 1 and i == 0)
    var lines = List[String]()
    if node_ids:
        lines.append((String("node ") if labels else String()) + w.number + String(i))
    if t.left[i] != -1:
        var name = _quoted(feature_names[t.feature[i]]) if len(feature_names) > 0 else (
            "x" + w.sub + String(t.feature[i]) + w.end_sub)
        lines.append(name + " " + w.at_most + " " + _rounded(t.threshold[i], precision))
    if impurity:
        lines.append((t.criterion + " = " if labels else String()) + _rounded(t.impurity[i], precision))
    var samples = String(t.samples[i])
    if proportion:
        samples = _rounded(identical_mul64(100.0, Float64(t.samples[i])) / Float64(t.samples[0]), 1) + "%"
    lines.append((String("samples = ") if labels else String()) + samples)
    lines.append((String("value = ") if labels else String()) + _value_text(t, i, proportion, precision, w))
    if names != _NAMES_NONE and t.classes != 1 and t.outputs == 1:
        var best = t.heaviest(i)
        var shown = _quoted(class_names[best]) if names == _NAMES_GIVEN else (
            "y" + w.sub + String(best) + w.end_sub)
        lines.append((String("class = ") if labels else String()) + shown)
    var text = w.open.copy()
    for k in range(len(lines)):  # small-loop(the label's lines)
        text += (w.line if k > 0 else String()) + lines[k]
    return text + w.close
