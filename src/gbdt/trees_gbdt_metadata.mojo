# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The gradient-boosting model text's tree inspection records
# (`GradientBoosting.get_tree_leaf_counts` / `get_leaf_values`): the
# `trees`, `tree`/`ntree` and `leaf` lines read the way
# `ensemble.GradientBoosting._tree_metadata` read them, with its refusals
# and wording. Float leaf values come only from their IEEE bits, widened
# exactly to float64. No Python; the shell (bindings/trees_public_gbdt.mojo)
# publishes the lists as Arrays.
from std.memory import bitcast
from checks.numerics import identical_mul64


@fieldwise_init
struct GBDTTreeMetadata(Movable):
    var counts: List[UInt32]
    var values: List[Float64]


def _is_space(byte: UInt8) -> Bool:
    # str.split(): ASCII whitespace (the model text is ASCII).
    return (byte == 32 or byte == 9 or byte == 10 or byte == 11 or byte == 12 or byte == 13
        or byte == 28 or byte == 29 or byte == 30 or byte == 31)


def _fields(line: String) -> List[String]:
    var out = List[String]()
    var bytes = line.as_bytes()
    var start = -1
    for i in range(len(bytes)):
        if _is_space(bytes[i]):
            if start >= 0:
                out.append(String(line[byte=start:i]))
                start = -1
        elif start < 0:
            start = i
    if start >= 0:
        out.append(String(line[byte=start:len(bytes)]))
    return out^


def _field(fields: List[String], index: Int) raises -> String:
    if index >= len(fields):
        raise Error("IndexError: list index out of range")
    return fields[index]


def _int(token: String, base: Int = 10) raises -> Int:
    """Python's `int(token, base)` for the decimal and hex words the text
    holds (a sign, digits, surrounding whitespace already split off)."""
    var bytes = token.as_bytes()
    var n = len(bytes)
    var i = 0
    var negative = False
    if n > 0 and (bytes[0] == 43 or bytes[0] == 45):
        negative = bytes[0] == 45
        i = 1
    if i >= n:
        raise Error("invalid literal for int() with base " + String(base) + ": '" + token + "'")
    var value = 0
    while i < n:
        var c = Int(bytes[i])
        var digit = -1
        if c >= 48 and c <= 57:
            digit = c - 48
        elif base == 16 and c >= 97 and c <= 102:
            digit = c - 87
        elif base == 16 and c >= 65 and c <= 70:
            digit = c - 55
        elif c == 95 and i > 0 and i + 1 < n:
            i += 1
            continue
        if digit < 0 or digit >= base:
            raise Error("invalid literal for int() with base " + String(base) + ": '" + token + "'")
        if value > (9223372036854775807 - digit) // base:
            # Larger than any count or bit pattern the checks accept.
            value = 9223372036854775807
        else:
            value = value * base + digit
        i += 1
    return -value if negative else value


def gbdt_tree_metadata(text: String) raises -> GBDTTreeMetadata:
    """The per-tree leaf counts and the leaf values, tree-major then
    leaf-major (`_tree_metadata`'s walk and refusals)."""
    var counts = List[Int]()
    var dims = List[Int]()
    var leaves = List[List[UInt32]]()
    var declared = -1
    var have_declared = False
    var bytes = text.as_bytes()
    var start = 0
    var n = len(bytes)
    while start <= n:
        var end = start
        while end < n and bytes[end] != 10 and bytes[end] != 13:
            end += 1
        var line = String(text[byte=start:end])
        if end < n and bytes[end] == 13 and end + 1 < n and bytes[end + 1] == 10:
            end += 1
        start = end + 1
        var fields = _fields(line)
        if len(fields) == 0:
            if end >= n:
                break
            continue
        var head = fields[0]
        if head == "trees":
            declared = _int(_field(fields, 1))
            have_declared = True
        elif head == "tree" or head == "ntree":
            if _int(_field(fields, 1)) != len(counts):
                raise Error("mojolearn: invalid tree order in model metadata")
            var size = _int(_field(fields, 3))
            var dim = _int(_field(fields, 5))
            if size < 0 or dim < 1 or (head == "tree" and size > 31):
                raise Error("mojolearn: invalid tree dimensions in model metadata")
            counts.append((1 << size) if head == "tree" else size + 1)
            dims.append(dim)
            leaves.append(List[UInt32]())
        elif head == "leaf":
            var tree = _int(_field(fields, 1))
            var index = _int(_field(fields, 2))
            if tree < 0 or tree >= len(leaves) or index != len(leaves[tree]):
                raise Error("mojolearn: invalid leaf order in model metadata")
            var word = _field(fields, 3)
            var slash = word.find("/")
            if slash < 0:
                raise Error("IndexError: list index out of range")
            var rest = String(word[byte=slash + 1:word.byte_length()])
            var second = rest.find("/")
            var hex = rest if second < 0 else String(rest[byte=0:second])
            var bits = _int(hex, 16)
            if bits < 0 or bits > 0xFFFFFFFF:
                raise Error("mojolearn: invalid leaf bits in model metadata")
            leaves[tree].append(UInt32(bits))
        if end >= n:
            break
    if not have_declared or declared != len(counts):
        raise Error("mojolearn: incomplete tree metadata")
    for t in range(len(counts)):
        if len(leaves[t]) != counts[t] * dims[t]:
            raise Error("mojolearn: incomplete tree metadata")
    var out_counts = List[UInt32]()
    var values = List[Float64]()
    for t in range(len(counts)):
        out_counts.append(UInt32(counts[t]))
        for i in range(len(leaves[t])):
            values.append(Float64(bitcast[DType.float32](leaves[t][i])))
    return GBDTTreeMetadata(out_counts^, values^)


# ---- THE TREE COUNT OF A MODEL (lane w520-s4; its first-k-trees text, which the staged answers read before lane
# w520-s4a captured the cursor instead, was deleted with it; estimators_, apply and the staged sizing read the count)


def gbdt_text_tree_count(text: String) raises -> Int:
    """The tree count the model text's `trees` header record declares (the header comes first: the scan stops
    there)."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var start = 0
    while start < n:
        var end = start
        while end < n and bytes[end] != 10 and bytes[end] != 13:
            end += 1
        var fields = _fields(String(text[byte=start:end]))
        if len(fields) >= 2 and fields[0] == "trees":
            return _int(fields[1])
        start = end + 1
    raise Error("mojolearn: the model text declares no trees record")




# ---- THE TREES AS DECISION TREES (lane w520-s4a: the scikit-learn classes' estimators_ and apply,
# gbdt/gbdt_member.mojo `_sk_trees`). One pass over the model text: every tree in the TREE family's node layout
# (ensemble/forest_member_run.mojo, xtrees/ops_device.mojo `apply_trees`: node 0 the root, `x[colid] <= quesval` goes to
# the left child `left`, else `left + 1`, `left` -1 for a leaf; the two children are adjacent), level by level. A split
# on feature f at border index b sends a row right when its value exceeds the b-th border of f (the quantizer counts
# the borders a value exceeds; the split asks whether that count exceeds b), so the threshold is that border and the
# comparison is the same float32 one. A missing value goes right when the feature's NaN treatment is as_true
# (nan_mode Max, the scikit-learn classes' setting), as `x <= threshold` sends NaN right. Leaves hold the stored leaf
# values times `scale` (the scikit-learn classes pass 1 / learning_rate: scikit-learn's trees hold the values before
# the learning rate). One-hot (TakeBin) splits, CTR columns and a NaN treatment that sends missing values left have no
# such form and are refused in words.


@fieldwise_init
struct GBDTDecisionTrees(Movable):
    var offsets: List[Int32]  # the node prefix, trees + 1 words
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]  # tree-local; -1 a leaf
    var value: List[Float32]  # nodes x dim (a leaf's values; 0 for an inner node)
    var leaf_node: List[Int32]  # each leaf's tree-local node, leaf after leaf in the model's leaf order
    var leaf_offsets: List[Int32]  # the leaf prefix, trees + 1 words
    var dim: Int
    var leaf_weight: List[Float64]  # each leaf's row weight, as `leaf_node` (read when asked; empty when a tree has none)


def _f64_of_token(word: String) raises -> Float64:
    """A weight token: `<decimal>/<16 hex digits>` (a float64) or `/<8 hex digits>` (a float32, widened)."""
    var slash = word.find("/")
    if slash < 0 or word.byte_length() - slash != 17:
        return Float64(_f32_of_token(word))
    # two halves: `_int` refuses a word past the signed range
    var high = _int(String(word[byte=slash + 1:slash + 9]), 16)
    var low = _int(String(word[byte=slash + 9:slash + 17]), 16)
    return bitcast[DType.float64]((UInt64(high) << UInt64(32)) | UInt64(low))


def _f32_of_token(word: String) raises -> Float32:
    """A float token `<decimal>/<8 hex digits>`: the bits after the slash (the authoritative half)."""
    var slash = word.find("/")
    if slash < 0:
        raise Error("mojolearn: invalid float token in model text: " + word)
    var hex = String(word[byte=slash + 1:word.byte_length()])
    var bits = _int(hex, 16)
    if bits < 0 or bits > 0xFFFFFFFF:
        raise Error("mojolearn: invalid float bits in model text: " + word)
    return bitcast[DType.float32](UInt32(bits))


def _f32_token(v: Float32) -> String:
    """`<decimal>/<8 hex digits>`, the model text's float token (gbdt/models/model_text.mojo `f32_token`)."""
    var bits = Int(bitcast[DType.uint32](v))
    var digits = String("")
    for k in range(8):  # small-loop(the token's eight hex digits)
        var nibble = (bits >> ((7 - k) * 4)) & 15
        digits += String(chr(nibble + 48 if nibble < 10 else nibble + 87))
    return String(v) + "/" + digits


def gbdt_decision_trees(text: String, scale: Float32, weights: Bool = False) raises -> GBDTDecisionTrees:
    """The model text's trees in the TREE family's layout (the section note). One pass over the text, then one pass
    over each tree's nodes; once per fitted model (the member keeps the answer). `weights` (audit w707a): the leaves'
    row weights are read too (model_selection/inspection_recursion.mojo)."""
    # the records, collected per tree in one pass over the lines
    var borders = List[List[Float32]]()
    var nan_right = List[Bool]()
    var oblivious = List[Bool]()
    var sizes = List[Int]()  # an oblivious tree's depth, a non-symmetric tree's node count
    var dims = List[Int]()
    var split_f = List[List[Int]]()  # per tree, per level or node: the feature
    var split_b = List[List[Int]]()  # the border index
    var node_l = List[List[Int]]()  # a non-symmetric node's left / right leaf counts
    var node_r = List[List[Int]]()
    var leaves = List[List[Float32]]()
    var leaf_weight = List[Float64]()
    var bytes = text.as_bytes()
    var n = len(bytes)
    var start = 0
    while start < n:
        var end = start
        while end < n and bytes[end] != 10 and bytes[end] != 13:
            end += 1
        var fields = _fields(String(text[byte=start:end]))
        start = end + 1
        if len(fields) == 0:
            continue
        var head = fields[0]
        if head == "feature":
            # feature <f> folds <k> one_hot <0|1> type <t> nan <n> borders <count> <tok>...
            if _int(_field(fields, 1)) != len(borders):
                raise Error("mojolearn: invalid feature order in model text")
            if _field(fields, 7) != "float":
                raise Error("NotImplementedError: estimators_ and apply read numeric features only; this model holds a "
                    + _field(fields, 7) + " column")
            var count = _int(_field(fields, 11))
            var row = List[Float32](capacity=count)
            for k in range(count):  # small-loop(the feature's borders)
                row.append(_f32_of_token(_field(fields, 12 + k)))
            borders.append(row^)
            nan_right.append(_field(fields, 9) != "as_false")  # as_is: the fit saw no NaN, and a predict refuses one
        elif head == "tree" or head == "ntree":
            if _int(_field(fields, 1)) != len(sizes):
                raise Error("mojolearn: invalid tree order in model text")
            oblivious.append(head == "tree")
            sizes.append(_int(_field(fields, 3)))
            dims.append(_int(_field(fields, 5)))
            split_f.append(List[Int]())
            split_b.append(List[Int]())
            node_l.append(List[Int]())
            node_r.append(List[Int]())
            leaves.append(List[Float32]())
        elif head == "split" or head == "node":
            var t = _int(_field(fields, 1))
            if t < 0 or t >= len(sizes) or _int(_field(fields, 2)) != len(split_f[t]):
                raise Error("mojolearn: invalid split order in model text")
            var at = 3
            split_f[t].append(_int(_field(fields, at)))
            split_b[t].append(_int(_field(fields, at + 1)))
            if head == "node":
                node_l[t].append(_int(_field(fields, at + 2)))
                node_r[t].append(_int(_field(fields, at + 3)))
                at += 2
            if len(fields) > at + 2 and _field(fields, at + 2) == "split_type":
                raise Error("NotImplementedError: estimators_ and apply read threshold splits only; this model holds a "
                    + "one-hot split")
        elif head == "leaf":
            var t = _int(_field(fields, 1))
            if t < 0 or t >= len(sizes) or _int(_field(fields, 2)) != len(leaves[t]):
                raise Error("mojolearn: invalid leaf order in model text")
            leaves[t].append(_f32_of_token(_field(fields, 3)))
        elif weights and head == "weight":
            if _int(_field(fields, 1)) != len(sizes) - 1:
                raise Error("mojolearn: invalid leaf weight order in model text")
            leaf_weight.append(_f64_of_token(_field(fields, 3)))
    var trees = len(sizes)
    var dim = dims[0] if trees > 0 else 1
    var offsets = List[Int32](capacity=trees + 1)
    var leaf_offsets = List[Int32](capacity=trees + 1)
    var colid = List[Int32]()
    var quesval = List[Float32]()
    var left = List[Int32]()
    var value = List[Float32]()
    var leaf_node = List[Int32]()
    offsets.append(0)
    leaf_offsets.append(0)
    for t in range(trees):  # driver-loop: over the trees of the model
        if dims[t] != dim:
            raise Error("mojolearn: the trees of one model hold one approx dimension")
        var base = len(colid)
        var n_leaves = (1 << sizes[t]) if oblivious[t] else sizes[t] + 1
        if len(leaves[t]) != n_leaves * dim:
            raise Error("mojolearn: incomplete tree metadata")
        var local_leaf = List[Int32](length=n_leaves, fill=-1)
        # the queue of the tree's nodes in level order: (kind, a, b) with kind 0 an oblivious node (a its level, b its
        # prefix bits), 1 a non-symmetric inner node (a its node index), 2 a leaf (a its leaf index)
        var q_kind = List[Int]()
        var q_a = List[Int]()
        var q_b = List[Int]()
        if sizes[t] == 0:
            q_kind.append(2)  # the constant tree: one leaf
        else:
            q_kind.append(0 if oblivious[t] else 1)
        q_a.append(0)  # the root's level (oblivious) or node (non-symmetric), or the constant tree's leaf
        q_b.append(0)  # the root's prefix (oblivious) or first leaf (non-symmetric)
        var head_q = 0
        while head_q < len(q_kind):  # small-loop(the tree's nodes, level by level)
            var kind = q_kind[head_q]
            var a = q_a[head_q]
            var b = q_b[head_q]
            var me = len(colid) - base
            if kind == 2:
                colid.append(0)
                quesval.append(0.0)
                left.append(-1)
                for d in range(dim):  # small-loop(the leaf's approx dimension)
                    value.append(leaves[t][a * dim + d] * scale)
                local_leaf[a] = Int32(me)
            else:
                var feature = split_f[t][a]  # an oblivious level's split, or a non-symmetric node's
                var border = split_b[t][a]
                if feature < 0 or feature >= len(borders) or border < 0 or border >= len(borders[feature]):
                    raise Error("mojolearn: a split of tree " + String(t) + " names no border of its feature")
                if not nan_right[feature]:
                    raise Error("NotImplementedError: estimators_ and apply need missing values sent right (nan_mode "
                        + "'Max'); this model sends them left")
                colid.append(Int32(feature))
                quesval.append(borders[feature][border])
                left.append(Int32(len(q_kind)))  # the children enter the queue next, adjacent
                for _ in range(dim):  # small-loop(the approx dimension)
                    value.append(0.0)
                if kind == 0:
                    for bit in range(2):  # small-loop(the two children)
                        var prefix = b * 2 + bit
                        if a + 1 == sizes[t]:
                            # the leaf index sums bit_l << l over the levels: the prefix read least-significant first
                            var index = 0
                            for l in range(sizes[t]):  # small-loop(depth)
                                if (prefix >> (sizes[t] - 1 - l)) & 1 == 1:
                                    index += 1 << l
                            q_kind.append(2)
                            q_a.append(index)
                            q_b.append(0)
                        else:
                            q_kind.append(0)
                            q_a.append(a + 1)
                            q_b.append(prefix)
                else:
                    var lc = node_l[t][a]
                    var rc = node_r[t][a]
                    if lc < 1 or rc < 1:
                        raise Error("mojolearn: a node of tree " + String(t) + " has an empty subtree")
                    if lc == 1:
                        q_kind.append(2)
                        q_a.append(b)
                    else:
                        q_kind.append(1)
                        q_a.append(a + 1)
                    q_b.append(b)
                    if rc == 1:
                        q_kind.append(2)
                        q_a.append(b + lc)
                    else:
                        q_kind.append(1)
                        q_a.append(a + lc)
                    q_b.append(b + lc)
            head_q += 1
        for i in range(n_leaves):  # small-loop(the tree's leaves)
            if local_leaf[i] < 0:
                raise Error("mojolearn: leaf " + String(i) + " of tree " + String(t) + " is reached by no path")
            leaf_node.append(local_leaf[i])
        offsets.append(Int32(len(colid)))
        leaf_offsets.append(Int32(len(leaf_node)))
    if len(leaf_weight) != len(leaf_node):
        leaf_weight = List[Float64]()  # not asked, or a tree that holds none
    return GBDTDecisionTrees(offsets^, colid^, quesval^, left^, value^, leaf_node^, leaf_offsets^, dim, leaf_weight^)


# ---- A WARM FIT'S MODEL (lane w707): a warm fit's trainer returns the trees it grew, on the kept model's grid and bias;
# the model is the kept text with those trees behind its own. Text to text, so the kept trees' bits are not parsed and
# written again, and on the same data the joined text is the text of one fit of all the stages, byte for byte.


def _word_end(text: String, at: Int, end: Int) -> Int:
    """The end of the word starting at byte `at`: the next space, or `end`."""
    var bytes = text.as_bytes()
    var i = at
    while i < end and bytes[i] != 32:  # small-loop(one word's bytes)
        i += 1
    return i


def _shifted(text: String, start: Int, stop: Int, end: Int, shift: Int) raises -> String:
    """The record text[start:stop] (its words end at `end`) with its first index, the second word, `shift` higher."""
    var head = _word_end(text, start, end)
    var last = _word_end(text, head + 1, end)
    return (String(text[byte=start:head + 1]) + String(_int(String(text[byte=head + 1:last])) + shift)
        + String(text[byte=last:stop]))


def gbdt_text_scaled(text: String, scale: Float64, starts: Bool = False) raises -> String:
    """The model text with every leaf value multiplied by `scale`: the kept trees of a warm GradientBoosting fit at
    another learning_rate, which scikit-learn's take at each predict (the new rate over the old). One pass over the
    text, once per such fit. With `starts` (lane w1049) the starting scores of the `bias` record too, so the whole
    raw score is multiplied: the exponential loss's probability reads twice the score (gbdt/gbdt_member.mojo
    `_twice_text`), an exact doubling of every word."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var out = String(capacity_bytes=n)
    var start = 0
    while start < n:
        var end = start
        while end < n and bytes[end] != 10:
            end += 1
        var stop = min(end + 1, n)
        var word = String(text[byte=start:_word_end(text, start, end)])
        if word == "leaf":
            var fields = _fields(String(text[byte=start:end]))
            var value = Float32(identical_mul64(Float64(_f32_of_token(_field(fields, 3))), scale))
            out += "leaf " + fields[1] + " " + fields[2] + " " + _f32_token(value) + "\n"
        elif starts and word == "bias":
            var tokens = _fields(String(text[byte=start:end]))
            out += "bias"
            for k in range(1, len(tokens)):  # small-loop(the output columns' starting scores)
                out += " " + _f64_token(identical_mul64(_f64_of_token(tokens[k]), scale))
            out += "\n"
        else:
            out += String(text[byte=start:stop])
        start = stop
    return out^


def _f64_token(v: Float64) -> String:
    """`<decimal>/<16 hex digits>`, the model text's float64 token (gbdt/models/model_text.mojo `f64_token`)."""
    var bits = bitcast[DType.uint64](v)
    var digits = String("")
    for k in range(16):  # small-loop(the token's sixteen hex digits)
        var nibble = Int((bits >> UInt64((15 - k) * 4)) & UInt64(15))
        digits += String(chr(nibble + 48 if nibble < 10 else nibble + 87))
    return String(v) + "/" + digits


#: the fewest bytes of a `leaf <tree> <index> <decimal>/<8 hex digits>` record with its newline
comptime GBDT_LEAF_RECORD_LEAST = 20


def gbdt_text_leaf_room(nbytes: Int, dim: Int) -> Int:
    """No fewer leaves than a model text of `nbytes` bytes with `dim` values a leaf holds: each value is a record of its
    own. Read from the length alone, so a fit sizes its leaf weights without a pass over the text."""
    return nbytes // (GBDT_LEAF_RECORD_LEAST * dim) + 1


def gbdt_text_leaf_weights(text: String, pairs: List[UInt32]) raises -> String:
    """(audit w707a) The model text of symmetric trees with each tree's leaf weights behind its leaves, the records a
    non-symmetric tree of this text has (`weights 1`, then `weight <t> <leaf> <float>`): `pairs` holds two words (low,
    high) for every leaf of every tree, the exact row weights `feature_importances_` summed (more room than leaves is
    fine). A tree that has its weights (a kept stage of a warm fit) keeps them. One pass over the text, at the first
    read of the model's text (gbdt/gbdt_member.mojo `_full_text`); no fit runs it."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var out = String(capacity_bytes=n + 24 * len(pairs))
    var at = 0  # the open tree's first leaf in `pairs`
    var count = 0  # its leaves
    var owed = False  # its weights are to be written where its records end
    var tree = String("")
    var start = 0
    while start < n:
        var end = start
        while end < n and bytes[end] != 10:
            end += 1
        var stop = min(end + 1, n)
        var head = String(text[byte=start:_word_end(text, start, end)])
        if head == "tree" or head == "loss":
            if owed:
                out += _weight_records(tree, pairs, at, count)
                owed = False
            at += count
            count = 0
        if head == "tree":
            var fields = _fields(String(text[byte=start:end]))  # tree <t> depth <d> dim <k> weights <w>
            tree = _field(fields, 1)
            count = 1 << _int(_field(fields, 3))
            if 2 * (at + count) > len(pairs):
                raise Error("mojolearn: incomplete tree metadata")
            owed = _field(fields, 7) == "0"
            out += "tree " + tree + " depth " + fields[3] + " dim " + fields[5] + " weights 1\n"
        else:
            out += String(text[byte=start:stop])
        start = stop
    if owed:
        out += _weight_records(tree, pairs, at, count)
    return out^


def _weight_records(tree: String, pairs: List[UInt32], at: Int, count: Int) -> String:
    """The `weight` records of one tree: leaves `at` .. `at + count - 1` of `pairs`."""
    var out = String("")
    for i in range(count):  # small-loop(the tree's leaves)
        var words = UInt64(pairs[2 * (at + i)]) | (UInt64(pairs[2 * (at + i) + 1]) << UInt64(32))
        out += "weight " + tree + " " + String(i) + " " + _f32_token(Float32(words)) + "\n"
    return out^


def _class_stage_records(
    stage: Int, classes: Int, splits: List[String], leaves: List[String], weights: List[Float64],
) raises -> String:
    """One shared symmetric tree (its levels' `<feature> <border>` words, its leaf tokens leaf-major over classes - 1
    columns, its leaf weights) as `classes` pre-order trees, numbered stage * classes on (`gbdt_text_class_stages`)."""
    var depth = len(splits)
    var free = classes - 1
    var n_leaves = 1 << depth
    if len(leaves) != n_leaves * free or (len(weights) != n_leaves and len(weights) != 0):
        raise Error("mojolearn: incomplete tree metadata")
    var held = String(" weights 1\n") if len(weights) > 0 else String(" weights 0\n")
    # the leaf of each position left to right: the levels' answers most significant first, where the shared tree's
    # leaf index holds level l's answer at bit l
    var at = List[Int](length=n_leaves, fill=0)
    var total = 0.0
    for p in range(n_leaves):  # small-loop(the tree's leaves)
        for l in range(depth):  # small-loop(depth)
            at[p] |= ((p >> (depth - 1 - l)) & 1) << l
    for p in range(len(weights)):  # small-loop(the tree's leaves)
        total += weights[p]
    var zero = _f32_token(Float32(0.0))
    var out = String("")
    for k in range(free):  # driver-loop: over the free classes
        var t = String(stage * classes + k)
        out += "ntree " + t + " nodes " + String(n_leaves - 1) + " dim " + String(free) + held
        var made = 0
        var levels = List[Int]()  # the pre-order walk of the complete tree: a node's record is its level's
        if depth > 0:
            levels.append(0)
        while len(levels) > 0:  # small-loop(the tree's nodes)
            var l = levels.pop()
            var side = String(1 << (depth - 1 - l))
            out += "node " + t + " " + String(made) + " " + splits[l] + " " + side + " " + side + "\n"
            made += 1
            if l + 1 < depth:
                levels.append(l + 1)
                levels.append(l + 1)
        for p in range(n_leaves):  # small-loop(the tree's leaves)
            for d in range(free):  # small-loop(the free classes)
                out += "leaf " + t + " " + String(p * free + d) + " "
                if d == k:
                    out += leaves[at[p] * free + d] + "\n"
                else:
                    out += zero + "\n"
        for p in range(len(weights)):  # small-loop(the tree's leaves)
            out += "weight " + t + " " + String(p) + " " + _f64_token(weights[at[p]]) + "\n"
    # the last class's tree: its score is pinned at 0, one leaf of 0
    var last = String(stage * classes + free)
    out += "ntree " + last + " nodes 0 dim " + String(free) + held
    for d in range(free):  # small-loop(the free classes)
        out += "leaf " + last + " " + String(d) + " " + zero + "\n"
    if len(weights) > 0:
        out += "weight " + last + " 0 " + _f64_token(total) + "\n"
    return out^


def gbdt_text_class_stages(text: String, classes: Int) raises -> String:
    """(audit w707a) A MultiClass model of one symmetric tree a stage as the model of one tree per class a stage that
    gives every row the same scores after every stage: class k's tree has the shared splits and the shared tree's column
    k in its own column, zeros in the others; the last class's is one leaf of zeros. A warm fit whose new stages grow
    one tree per class keeps its stages in this form (one model text holds one kind of tree). One pass over the text,
    once per such fit."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var out = String(capacity_bytes=n * classes)
    var stage = -1
    var splits = List[String]()
    var leaves = List[String]()
    var weights = List[Float64]()
    var start = 0
    while start < n:
        var end = start
        while end < n and bytes[end] != 10:
            end += 1
        var stop = min(end + 1, n)
        var head = String(text[byte=start:_word_end(text, start, end)])
        if head == "tree" or head == "loss":
            # the records of one tree end where the next, or the losses, begin
            if stage >= 0:
                out += _class_stage_records(stage, classes, splits, leaves, weights)
                splits = List[String]()
                leaves = List[String]()
                weights = List[Float64]()
            stage = stage + 1 if head == "tree" else -1
            if head == "tree":
                var fields = _fields(String(text[byte=start:end]))  # tree <t> depth <d> dim <k> weights <w>
                if _int(_field(fields, 5)) != classes - 1:
                    raise Error("mojolearn: a kept stage of " + String(classes) + " classes has " + String(classes - 1)
                        + " columns; the state is damaged")
            else:
                out += String(text[byte=start:stop])
        elif head == "split":
            var fields = _fields(String(text[byte=start:end]))
            if len(fields) != 5:
                raise Error("NotImplementedError: a warm start continues a model of numeric columns only; this model "
                    + "holds a one-hot split")
            splits.append(fields[3] + " " + fields[4])
        elif head == "leaf":
            var fields = _fields(String(text[byte=start:end]))
            leaves.append(_field(fields, 3))
        elif head == "weight":
            var fields = _fields(String(text[byte=start:end]))
            weights.append(Float64(_f32_of_token(_field(fields, 3))))
        elif head == "trees":
            out += "trees " + String(gbdt_text_tree_count(text) * classes) + "\n"
        else:
            out += String(text[byte=start:stop])
        start = stop
    if stage >= 0:
        out += _class_stage_records(stage, classes, splits, leaves, weights)
    return out^


def gbdt_text_join(kept: String, added: String) raises -> String:
    """The model of a warm fit: `kept`'s header with the tree and loss counts summed, its trees, `added`'s trees and
    losses numbered after them, and the loss records last, as the writer puts them (gbdt/models/model_text.mojo). One
    pass over each text, once per warm fit. Records other than numeric features, trees and losses are refused: the warm
    trainers take no other model."""
    var trees = gbdt_text_tree_count(kept)
    var more = gbdt_text_tree_count(added)
    var losses = 0
    var more_losses = 0
    var tail = String("")
    var bytes_added = added.as_bytes()
    var n_added = len(bytes_added)
    var grown = String(capacity_bytes=n_added)
    var start = 0
    while start < n_added:
        var end = start
        while end < n_added and bytes_added[end] != 10:
            end += 1
        var stop = min(end + 1, n_added)
        var head = String(added[byte=start:_word_end(added, start, end)])
        if head == "loss":
            more_losses += 1  # numbered below, once the kept count is known
        elif head == "ntree" or head == "node" or head == "tree" or head == "split" or head == "leaf" or head == "weight":
            grown += _shifted(added, start, stop, end, trees)
        start = stop
    var bytes = kept.as_bytes()
    var n = len(bytes)
    var out = String(capacity_bytes=n + n_added)
    start = 0
    while start < n:
        var end = start
        while end < n and bytes[end] != 10:
            end += 1
        var stop = min(end + 1, n)
        var head = String(kept[byte=start:_word_end(kept, start, end)])
        if head == "loss":
            losses += 1
            tail += String(kept[byte=start:stop])
        elif head == "trees":
            out += "trees " + String(trees + more) + "\n"
        elif head == "losses":
            out += "losses " + String(_int(_field(_fields(String(kept[byte=start:end])), 1)) + more_losses) + "\n"
        elif (head == "ntree" or head == "node" or head == "tree" or head == "split" or head == "leaf"
                or head == "weight" or head == "#" or head == "format" or head == "features" or head == "bias"
                or head == "feature"):
            out += String(kept[byte=start:stop])
        else:
            raise Error("NotImplementedError: a warm start continues a model of numeric columns only; this model holds "
                + "a '" + head + "' record")
        start = stop
    out += grown
    out += tail
    start = 0
    while start < n_added:
        var end = start
        while end < n_added and bytes_added[end] != 10:
            end += 1
        var stop = min(end + 1, n_added)
        if String(added[byte=start:_word_end(added, start, end)]) == "loss":
            out += _shifted(added, start, stop, end, losses)
        start = stop
    return out^


def gbdt_text_leaf_nodes(text: String, leaf_node: List[Int32], leaf_offsets: List[Int32], dim: Int,
                         one_column: Bool = False) raises -> String:
    """The model text with every leaf value replaced by its leaf's node in `gbdt_decision_trees`' layout (a float32
    holding the whole number exactly: nodes stay below 2**24) and the bias record dropped: a per-tree capture of this
    text's predict is `apply` (gbdt/gbdt_member.mojo `_apply_leaves`). `one_column` (lane w707, a model of one tree per
    class per stage): the trees' `dim` columns become one, so the capture is one node a tree. One pass over the text."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var out = String(capacity_bytes=n)
    var start = 0
    while start < n:
        var end = start
        while end < n and bytes[end] != 10 and bytes[end] != 13:
            end += 1
        var stop = end
        if stop < n and bytes[stop] == 13:
            stop += 1
        if stop < n and bytes[stop] == 10:
            stop += 1
        var fields = _fields(String(text[byte=start:end]))
        if len(fields) >= 4 and fields[0] == "leaf":
            var t = _int(fields[1])
            var i = _int(fields[2])
            if t < 0 or t + 1 >= len(leaf_offsets):
                raise Error("mojolearn: invalid leaf record in model text")
            var at = Int(leaf_offsets[t]) + i // dim
            if at >= Int(leaf_offsets[t + 1]):
                raise Error("mojolearn: invalid leaf record in model text")
            if one_column and i % dim != 0:
                start = stop
                continue
            var node = Float32(Int(leaf_node[at]))
            out += "leaf " + fields[1] + " " + String(i // dim if one_column else i) + " " + _f32_token(node)
            out += String(text[byte=end:stop])
        elif one_column and len(fields) >= 8 and fields[0] == "ntree":
            # ntree <t> nodes <n> dim <k> weights <w>
            out += ("ntree " + fields[1] + " nodes " + fields[3] + " dim 1 weights " + fields[7]
                + String(text[byte=end:stop]))
        elif len(fields) >= 1 and fields[0] == "bias":
            pass
        else:
            out += String(text[byte=start:stop])
        start = stop
    return out^
