# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""CatBoost JSON split dictionary and apply-time categorical projections.

The JSON writer enumerates binary features in float-border, one-hot-value,
then CTR-border order. One projected column serves every split on a CTR.
Saved counts and priors become lookup values once at load; rows only hash
their projection and look it up. See CatBoost's json_model_helpers.cpp,
ctr_provider.h, online_ctr.h and static_ctr_provider.cpp.
"""
from std.memory import bitcast
from checks.numerics import identical_div, identical_mul, ftz
from core.admission_table import TABLE_INFO_WORDS, table_refusal
from xtrees.catboost_hash import cb_numeric_key, cb_hash_key, cb_code_hash, CB_INVALID_HASH
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize
from gbdt.models.hash import calc_hash, cat_hash_chain_element
from xtrees.tree_import_json import JsonDoc, J_ARR, J_OBJ, J_STR
from xtrees.catboost_split import catboost_gt

comptime _FLOAT = 0
comptime _ONEHOT = 1
comptime _CTR = 2
comptime _RAW_CAT = 0
comptime _FLOAT_GT = 1
comptime _CAT_EQ = 2
comptime _FLOAT_GT_NAN_TRUE = 3
comptime _OCCUPIED = UInt64(1) << 32
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


def _need(doc: JsonDoc, obj: Int, name: String) raises -> Int:
    var i = doc.get(obj, name)
    if i < 0:
        raise Error("ValueError: CatBoost JSON model: missing '" + name + "'")
    return i


def _array(doc: JsonDoc, obj: Int, name: String) raises -> Int:
    var i = doc.get(obj, name)
    if i >= 0 and Int(doc.kind[i]) != J_ARR:
        raise Error("ValueError: CatBoost JSON model: expected an array for '" + name + "'")
    return i


def _hash_key(doc: JsonDoc, i: Int) raises -> UInt64:
    # Hashes are decimal *strings*, often beyond exact float64 and signed int64.
    if i < 0 or Int(doc.kind[i]) != J_STR or doc.a[i] == doc.b[i]:
        raise Error("ValueError: CatBoost CTR table: expected an unsigned decimal hash string")
    var bytes = doc.text.as_bytes()
    var key = UInt64(0)
    for p in range(doc.a[i], doc.b[i]):  # small-loop(decimal digits)
        var c = bytes[p]
        if c < 48 or c > 57 or key > UInt64(1844674407370955161) or (
            key == UInt64(1844674407370955161) and c > 53
        ):
            raise Error("ValueError: CatBoost CTR table: invalid uint64 hash")
        key = key * 10 + UInt64(c - 48)
    return key


def _integer(doc: JsonDoc, i: Int, name: String) raises -> Int:
    var v = doc.integer(i)
    if v < -2147483648 or v > 2147483647:
        raise Error("ValueError: CatBoost JSON model: " + name + " exceeds int32")
    return v


def _count(doc: JsonDoc, i: Int) raises -> Int:
    var v = _integer(doc, i, "count")
    if v < 0:
        raise Error("ValueError: CatBoost CTR table: negative count")
    return v


def _fp_word(v: Float32) -> UInt64:
    return UInt64(bitcast[DType.uint32](v))


def _word_fp(v: UInt64) -> Float32:
    return bitcast[DType.float32](UInt32(v))


def _calc(good: Float32, total: Float32, pn: Float32, pd: Float32, shift: Float32, scale: Float32) -> Float32:
    var ratio = identical_div(ftz(good + pn), ftz(total + pd))
    return identical_mul(ftz(ratio + shift), scale)


def cb_table_value(good: Int, total: Int, pn: Float32, pd: Float32, shift: Float32, scale: Float32) -> Float32:
    """A category statistic's value from its counts: ((good + pn) / (total + pd) + shift) * scale."""
    return _calc(Float32(good), Float32(total), pn, pd, shift, scale)


def _bucket_put(mut words: List[UInt64], first_bucket: Int, size: Int, key: UInt64, value: Float32) raises:
    """`key`'s value into its table of `size` buckets (a power of two), by linear probing. Once per saved bucket."""
    var mask = size - 1
    var bucket = Int(key & UInt64(mask))
    var at = first_bucket + bucket * 2
    while words[at + 1] != 0:  # driver-loop(hash collisions at load)
        if words[at] == key:
            raise Error("ValueError: duplicate hash in CatBoost CTR table")
        bucket = (bucket + 1) & mask
        at = first_bucket + bucket * 2
    words[at] = key
    words[at + 1] = _OCCUPIED | _fp_word(value)


struct CodeProjection(Movable):
    """The operands of one prepared column over dense category codes, in the order they are chained
    (`CatBoostFeatures.add_code_table`): a category's code, whether it is a given code, or whether an input column is
    above a border."""
    var words: List[UInt64]
    var is_code: List[Bool]

    def __init__(out self):
        self.words = List[UInt64]()
        self.is_code = List[Bool]()

    def _add(mut self, op: Int, index: Int, arg: UInt64):
        self.words.append(UInt64(op))
        self.words.append(UInt64(index))
        self.words.append(arg)
        self.is_code.append(op == _RAW_CAT)

    def category(mut self, ordinal: Int):
        self._add(_RAW_CAT, ordinal, 0)

    def equals(mut self, ordinal: Int, code: Int):
        self._add(_CAT_EQ, ordinal, UInt64(code))

    def above(mut self, column: Int, border: Float32, nan_above: Bool):
        self._add(_FLOAT_GT_NAN_TRUE if nan_above else _FLOAT_GT, column, _fp_word(border))

    def key(self, operands: List[Int]) -> UInt64:
        """The key of one table entry from its operands' values, as `_cb_lookup_ctr` chains a row's."""
        var hash = UInt64(0)
        for i in range(len(operands)):  # small-loop(a projection's few operands)
            hash = calc_hash(hash, cat_hash_chain_element(UInt32(operands[i])) if self.is_code[i] else UInt64(operands[i]))
        return hash


struct CatBoostFeatures(Movable):
    var raw_width: Int
    var feature_names: List[String]
    var categories: List[Int32]  # ordinal of raw categorical feature -> flat input index
    var descriptors: List[Int32]  # projected column -> offset into words
    var words: List[UInt64]
    # Model's binary feature dictionary; validates split_index and the
    # readable split metadata against each other at import.
    var columns: List[Int32]
    var borders: List[Float32]
    var nan_right: List[Bool]
    var kinds: List[Int]
    var indices: List[Int]
    var values: List[Int]
    # Lane w1060: the plan of this library's own GradientBoosting (xtrees/tree_import.mojo `_gbdt_projection`). codes:
    # the categorical columns hold dense codes, each its own word in the place of a hash (`cb_code_hash`). Projected
    # column c is credited to the input columns credit[credit_off[c] .. credit_off[c + 1]); no words for a CatBoost
    # file, whose rule `cb_column_combination` reads from the projection.
    var codes: Bool
    var credit_off: List[Int32]
    var credit: List[Int32]

    def __init__(out self):
        self.raw_width = 0
        self.feature_names = List[String]()
        self.categories = List[Int32]()
        self.descriptors = List[Int32]()
        self.words = List[UInt64]()
        self.columns = List[Int32]()
        self.borders = List[Float32]()
        self.nan_right = List[Bool]()
        self.kinds = List[Int]()
        self.indices = List[Int]()
        self.values = List[Int]()
        self.codes = False
        self.credit_off = List[Int32]()
        self.credit = List[Int32]()

    def width(self) -> Int:
        return self.raw_width + len(self.descriptors)

    def add_code_table(mut self, parts: CodeProjection, keys: List[UInt64], values: List[Float32], empty: Float32,
                       credit: List[Int]) raises -> Int:
        """One prepared column of a plan of dense codes: the row's operands `parts` chained as a CatBoost projection's
        are, and the value at that key, `empty` where `keys` holds none. Returns the column. Once per load."""
        var size = 1
        while size < 2 * len(keys):  # driver-loop(hash table size at load)
            size *= 2
        var start = len(self.words)
        var col = self.start_projection()
        if len(self.credit_off) == 0:
            self.credit_off.append(0)
        var first_bucket = start + 4 + len(parts.words)
        self.words.append(UInt64(_CTR))
        self.words.append(UInt64(first_bucket))
        self.words.append(UInt64(size - 1))
        self.words.append(_fp_word(empty))
        for w in range(len(parts.words)):  # small-loop(a projection's few operands, three words each)
            self.words.append(parts.words[w])
        self.words.resize(first_bucket + size * 2, UInt64(0))
        for i in range(len(keys)):  # driver-loop(one saved table bucket at load)
            _bucket_put(self.words, first_bucket, size, keys[i], values[i])
        for f in range(len(credit)):  # small-loop(a projection's few input columns)
            self.credit.append(Int32(credit[f]))
        self.credit_off.append(Int32(len(self.credit)))
        return col

    def start_projection(mut self) raises -> Int:
        var col = self.width()
        if col >= 2147483647 or len(self.words) >= 2147483647:
            raise Error("ValueError: CatBoost projection exceeds the int32 forest layout")
        self.descriptors.append(Int32(len(self.words)))
        return col

    def binary(mut self, col: Int, border: Float32, nan_right: Bool, kind: Int, index: Int, value: Int):
        self.columns.append(Int32(col))
        self.borders.append(border)
        self.nan_right.append(nan_right)
        self.kinds.append(kind)
        self.indices.append(index)
        self.values.append(value)

    def split(self, doc: JsonDoc, node: Int) raises -> Tuple[Int, Float32, Bool]:
        var b = doc.integer(_need(doc, node, "split_index"))
        if b < 0 or b >= len(self.columns):
            raise Error("ValueError: CatBoost split_index is outside the saved feature dictionary")
        var kind = doc.string(_need(doc, node, "split_type"))
        var valid = False
        if kind == "FloatFeature" and self.kinds[b] == _FLOAT:
            valid = (doc.integer(_need(doc, node, "float_feature_index")) == self.indices[b]
                     and doc.number32(_need(doc, node, "border")) == self.borders[b])
        elif kind == "OneHotFeature" and self.kinds[b] == _ONEHOT:
            valid = (doc.integer(_need(doc, node, "cat_feature_index")) == self.indices[b]
                     and doc.integer(_need(doc, node, "value")) == self.values[b])
        elif kind == "OnlineCtr" and self.kinds[b] == _CTR:
            valid = (doc.integer(_need(doc, node, "ctr_target_border_idx")) == self.indices[b]
                     and doc.number32(_need(doc, node, "border")) == self.borders[b])
        if not valid:
            raise Error("ValueError: CatBoost split disagrees with its saved binary feature")
        return (Int(self.columns[b]), self.borders[b], self.nan_right[b])


def cb_column_combination(plan: CatBoostFeatures, col: Int) -> List[Int]:
    """The input columns (flat feature indices, ascending, distinct) that CatBoost's ShapValues credits for a split
    on prepared column `col` (lane cxc-catboost): CatBoost's MapBinFeaturesToClasses
    (catboost/libs/fstr/shap_prepared_trees.cpp) gives a float feature its flat index, a one-hot feature its
    categorical feature's flat index, and a CTR the flat indices of its projection's categorical features only
    (`cat_feature_value` elements; the projection's exact-value and float-border elements are not credited). Its
    UnpackInternalShaps (shap_values.cpp) then splits a class's value equally among these columns. Empty for a CTR
    whose projection holds no `cat_feature_value` element (CatBoost would divide by zero there)."""
    var out = List[Int]()
    if col < plan.raw_width:
        out.append(col)
        return out^
    if len(plan.credit_off) > 0:  # a plan of dense codes states its credits
        var c = col - plan.raw_width
        for i in range(Int(plan.credit_off[c]), Int(plan.credit_off[c + 1])):  # small-loop(a projection's few columns)
            out.append(Int(plan.credit[i]))
        return out^
    var at = Int(plan.descriptors[col - plan.raw_width])
    if plan.words[at] == UInt64(_ONEHOT):
        out.append(Int(plan.categories[Int(plan.words[at + 1])]))
        return out^
    var first_bucket = Int(plan.words[at + 1])
    var p = at + 4
    while p < first_bucket:  # small-loop(the projection's components, once per load)
        if Int(plan.words[p]) == _RAW_CAT:
            var flat = Int(plan.categories[Int(plan.words[p + 1])])
            # ascending insert without duplicates (a projection names a categorical feature once)
            var i = 0
            while i < len(out) and out[i] < flat:  # small-loop(a projection's few features)
                i += 1
            if i == len(out) or out[i] != flat:
                out.insert(i, flat)
        p += 3
    return out^


def _components(doc: JsonDoc, ctr: Int, floats: Dict[Int, Int], nan_right: Dict[Int, Bool],
                cats: Dict[Int, Int], mut words: List[UInt64]) raises:
    var arr = _array(doc, ctr, "elements")
    if arr < 0 or doc.count[arr] == 0:
        raise Error("ValueError: CatBoost CTR has no projection")
    var e = doc.first[arr]
    while e >= 0:  # driver-loop(model projection components at load)
        var kind = doc.string(_need(doc, e, "combination_element"))
        var op: Int
        var index: Int
        var arg = UInt64(0)
        if kind == "cat_feature_value" or kind == "cat_feature_exact_value":
            var cat = doc.integer(_need(doc, e, "cat_feature_index"))
            if cat not in cats:
                raise Error("ValueError: CatBoost CTR refers to a missing categorical feature")
            index = cats[cat]
            op = _RAW_CAT
            if kind == "cat_feature_exact_value":
                op = _CAT_EQ
                arg = UInt64(UInt32(_integer(doc, _need(doc, e, "value"), "category hash")))
        elif kind == "float_feature":
            var fi = doc.integer(_need(doc, e, "float_feature_index"))
            if fi not in floats:
                raise Error("ValueError: CatBoost CTR refers to a missing numerical feature")
            index = floats[fi]
            op = _FLOAT_GT_NAN_TRUE if nan_right[fi] else _FLOAT_GT
            arg = _fp_word(doc.number32(_need(doc, e, "border")))
        else:
            raise Error("ValueError: unsupported CatBoost CTR projection " + kind)
        words.append(UInt64(op))
        words.append(UInt64(index))
        words.append(arg)
        e = doc.next[e]


def _ctr(doc: JsonDoc, ctr: Int, tables: Int, floats: Dict[Int, Int], nan_right: Dict[Int, Bool],
         cats: Dict[Int, Int], mut plan: CatBoostFeatures) raises:
    var kind = doc.string(_need(doc, ctr, "ctr_type"))
    var counter = kind == "Counter" or kind == "FeatureFreq"
    var mean = kind == "BinarizedTargetMeanValue" or kind == "FloatTargetMeanValue"
    if not (counter or mean or kind == "Borders" or kind == "Buckets"):
        raise Error("ValueError: unknown CatBoost CTR type " + kind)
    var table = _need(doc, tables, doc.string(_need(doc, ctr, "identifier")))
    var arr = _array(doc, table, "hash_map")
    var stride = doc.integer(_need(doc, table, "hash_stride"))
    var target = doc.integer(_need(doc, ctr, "target_border_idx"))
    if (arr < 0 or stride < 2 or doc.count[arr] % stride != 0 or (counter and stride != 2)
            or (mean and stride != 3) or target < 0 or ((not counter and not mean) and (
            target >= stride - 1 or (kind == "Borders" and target >= stride - 2)))):
        raise Error("ValueError: invalid CatBoost CTR table stride or target border")
    var denominator = _count(doc, _need(doc, table, "counter_denominator")) if counter else 0
    var pn = doc.number32(_need(doc, ctr, "prior_numerator"))
    var pd = doc.number32(_need(doc, ctr, "prior_denomerator"))
    var shift = doc.number32(_need(doc, ctr, "shift"))
    var scale = doc.number32(_need(doc, ctr, "scale"))
    var size = 1
    while size < 2 * (doc.count[arr] // stride):  # driver-loop(hash table size at load)
        size *= 2
    var start = len(plan.words)
    var col = plan.start_projection()
    plan.words.append(UInt64(_CTR))
    plan.words.append(0)  # first bucket, after projection components
    plan.words.append(UInt64(size - 1))
    plan.words.append(_fp_word(_calc(0, Float32(denominator), pn, pd, shift, scale)))
    _components(doc, ctr, floats, nan_right, cats, plan.words)
    var first_bucket = len(plan.words)
    plan.words[start + 1] = UInt64(first_bucket)
    plan.words.resize(first_bucket + size * 2, UInt64(0))
    var p = doc.first[arr]
    while p >= 0:  # driver-loop(one saved CTR bucket at load)
        var key = _hash_key(doc, p)
        p = doc.next[p]
        var good: Float32
        var total: Float32
        if mean:
            good = doc.number32(p)
            p = doc.next[p]
            total = Float32(_count(doc, p))
            p = doc.next[p]
        elif counter:
            good = Float32(_count(doc, p))
            total = Float32(denominator)
            p = doc.next[p]
        else:
            var sum = 0
            var selected = 0
            for c in range(stride - 1):  # driver-loop(target class counts at load)
                var hits = _count(doc, p)
                sum += hits
                if (kind == "Buckets" and c == target) or (kind == "Borders" and c > target):
                    selected += hits
                p = doc.next[p]
            good = Float32(selected)
            total = Float32(sum)
        # The writer may emit an empty TDenseIndexHashView bucket's hash
        # (all ones) together with index zero's statistics. CatBoost's
        # GetIndex never returns that bucket, even for this very hash.
        if key == UInt64.MAX:
            continue
        _bucket_put(plan.words, first_bucket, size, key, _calc(good, total, pn, pd, shift, scale))
    for border in doc.floats32(_need(doc, ctr, "borders")):
        plan.binary(col, border, False, _CTR, target, 0)


def build_catboost_features(doc: JsonDoc) raises -> CatBoostFeatures:
    var info = _need(doc, 0, "features_info")
    if Int(doc.kind[info]) != J_OBJ:
        raise Error("ValueError: invalid CatBoost features_info")
    for unsupported in ["estimated_features", "text_features", "embedding_features"]:
        var arr = _array(doc, info, unsupported)
        if arr >= 0 and doc.count[arr] > 0:
            # by design: CatBoost writes no such JSON (its exporter's words), so the file holds no calcer to evaluate
            raise Error("ValueError: CatBoost JSON model: the file lists " + String(unsupported)
                        + "; CatBoost itself can save a model with text or embedding features only in cbm format")
    var floats = _array(doc, info, "float_features")
    var cats = _array(doc, info, "categorical_features")
    var ctrs = _array(doc, info, "ctrs")
    var tables = doc.get(0, "ctr_data")
    var plan = CatBoostFeatures()
    var flat_by_float = Dict[Int, Int]()
    var nan_right = Dict[Int, Bool]()
    var ordinal_by_cat = Dict[Int, Int]()
    var flat_names = Dict[Int, String]()
    var any_name = False
    for group in range(2):  # small-loop(numerical and categorical feature dictionaries)
        var arr = floats if group == 0 else cats
        var i = doc.first[arr] if arr >= 0 else -1
        while i >= 0:  # driver-loop(saved model features)
            var flat = _integer(doc, _need(doc, i, "flat_feature_index"), "flat feature index")
            var index = _integer(doc, _need(doc, i, "feature_index"), "feature index")
            if flat < 0 or flat == 2147483647 or index < 0 or flat in flat_names:
                raise Error("ValueError: invalid or duplicate CatBoost feature position")
            var name_node = doc.get(i, "feature_id")
            var name = doc.decoded_string(name_node) if name_node >= 0 else String("")
            if name.byte_length() == 0:
                var pool_name = doc.get(i, "feature_name")
                if pool_name >= 0:
                    name = doc.decoded_string(pool_name)
            any_name = any_name or name.byte_length() > 0
            flat_names[flat] = name^
            plan.raw_width = max(plan.raw_width, flat + 1)
            if group == 0:
                if index in flat_by_float:
                    raise Error("ValueError: duplicate CatBoost numerical feature index")
                flat_by_float[index] = flat
                var treatment = doc.string(_need(doc, i, "nan_value_treatment"))
                if treatment != "AsTrue" and treatment != "AsFalse" and treatment != "AsIs":
                    raise Error("ValueError: unknown CatBoost NaN treatment " + treatment)
                nan_right[index] = treatment == "AsTrue" and doc.integer(_need(doc, i, "has_nans")) != 0
                for b in doc.floats32(_need(doc, i, "borders")):
                    plan.binary(flat, b, nan_right[index], _FLOAT, index, 0)
            else:
                if index in ordinal_by_cat:
                    raise Error("ValueError: duplicate CatBoost categorical feature index")
                ordinal_by_cat[index] = len(plan.categories)
                plan.categories.append(Int32(flat))
            i = doc.next[i]
    # DropUnusedFeatures can leave holes in original flat positions. Such
    # an export has no complete list of input names. Avoid allocating a
    # raw-width list from a file that describes only a few distant columns.
    if any_name and len(flat_names) == plan.raw_width:
        for j in range(plan.raw_width):  # driver-loop(feature names)
            plan.feature_names.append(flat_names.get(j, String("")))
    var c = doc.first[cats] if cats >= 0 else -1
    while c >= 0:  # driver-loop(one-hot feature metadata)
        var index = doc.integer(_need(doc, c, "feature_index"))
        for value in doc.ints(_array(doc, c, "values")):
            if value < -2147483648 or value > 2147483647:
                raise Error("ValueError: CatBoost one-hot hash exceeds int32")
            var col = plan.start_projection()
            plan.words.append(UInt64(_ONEHOT))
            plan.words.append(UInt64(ordinal_by_cat[index]))
            plan.words.append(UInt64(UInt32(value)))
            plan.binary(col, 0.5, False, _ONEHOT, index, value)
        c = doc.next[c]
    var t = doc.first[ctrs] if ctrs >= 0 else -1
    while t >= 0:  # driver-loop(each saved CTR definition)
        _ctr(doc, t, tables, flat_by_float, nan_right, ordinal_by_cat, plan)
        t = doc.next[t]
    return plan^


def cb_validate_columns(categories: List[Int32], d: Int, info_addr: Int, keyed: Int,
                        raw_width: Int) raises -> List[Int32]:
    """Map category ordinals to the table's exact keys; validate each column in its declared role."""
    # Every category's flat index is below raw_width (the model's widest
    # flat feature + 1): checked first, so no caller reads X past d.
    if raw_width < 0 or raw_width > d:
        raise Error("ValueError: CatBoost input has too few features")
    var mapping = List[Int32](length=len(categories), fill=Int32(-1))
    if keyed == 0:
        return mapping^
    if keyed < 0 or keyed > d or info_addr == 0:
        raise Error("ValueError: invalid CatBoost category column metadata")
    var used_width = raw_width
    var ordinal = List[Int32](length=used_width, fill=Int32(-1))
    for c in range(len(categories)):  # driver-loop(category metadata)
        ordinal[Int(categories[c])] = Int32(c)
    var info = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=info_addr)
    var previous = -1
    for i in range(keyed):  # driver-loop(input column metadata)
        var p = i * TABLE_INFO_WORDS
        var flat = Int(info[unsafe_offset=p])
        if flat <= previous or flat >= d:
            raise Error("ValueError: CatBoost keyed column indices must be ordered, unique and in range")
        previous = flat
        if flat >= used_width:
            continue
        var c = Int(ordinal[flat])
        var why = p + (4 if c >= 0 else 1)
        if info[unsafe_offset=why] != 0:
            raise Error(table_refusal("X", Int(info[unsafe_offset=why]), Int(info[unsafe_offset=why + 1]), Int(info[unsafe_offset=why + 2]), flat))
        if c >= 0:
            mapping[c] = Int32(i)
    return mapping^


def cb_invalid_category(column: Int, row: Int) -> Error:
    return Error("ValueError: CatBoost categorical feature " + String(column)
                 + " at row " + String(row) + " requires a string or an exact integer;"
                 + " use a keyed input for integers outside the float32 safe range")


def cb_category_hashes[CODES: Bool = False](categories: List[Int32], x_addr: Int, n: Int, d: Int, keys_addr: Int,
                       info_addr: Int, keyed: Int, raw_width: Int) raises -> List[UInt32]:
    """Hashes in category-major order. Strings already carry the original CityHash low 32 bits. CODES (compile
    time): the cells hold dense codes, each its own word (`cb_code_hash`)."""
    if n < 0 or d < 0 or (n > 0 and (x_addr == 0 or (keyed > 0 and keys_addr == 0))):
        raise Error("ValueError: invalid CatBoost prediction input buffers")
    var keyed_at = cb_validate_columns(categories, d, info_addr, keyed, raw_width)
    var cells = n * len(categories)
    var out = List[UInt32](unsafe_uninit_length=cells)
    if cells == 0:
        return out^
    var hashes = _U32P(unsafe_from_address=Int(out.unsafe_ptr()))
    var flat = _I32P(unsafe_from_address=Int(categories.unsafe_ptr()))
    var mapping = _I32P(unsafe_from_address=Int(keyed_at.unsafe_ptr()))
    var x = _F32P(unsafe_from_address=x_addr)
    var keys = _U64P(unsafe_from_address=keys_addr)
    var workers = host_row_tasks(cells, 16 if CODES else 128)  # (a number's decimal digits and their hash a cell)
    var chunk = (cells + workers - 1) // workers
    var bad = List[Int](length=workers, fill=-1)
    var errors = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    def convert(task: Int) {imm mapping, imm keys, imm n, imm x, imm flat, imm d, imm hashes,
                            imm errors, imm cells, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, cells)):
            var c = i // n
            var r = i % n
            var hash: UInt64
            comptime if CODES:
                hash = cb_code_hash(x[unsafe_offset=r * d + Int(flat[unsafe_offset=c])])
            else:
                var k = Int(mapping[unsafe_offset=c])
                var key: UInt64
                if k >= 0:
                    key = keys[unsafe_offset=k * n + r]
                else:
                    key = cb_numeric_key(x[unsafe_offset=r * d + Int(flat[unsafe_offset=c])])
                hash = cb_hash_key(key)
            if hash == CB_INVALID_HASH:
                errors[unsafe_offset=task] = i
                break
            hashes[unsafe_offset=i] = UInt32(hash)
    if workers == 1:
        convert(0)
    else:
        host_parallelize(convert, workers)
    for task in range(workers):  # driver-loop(worker errors)
        if bad[task] >= 0:
            var cell = bad[task]
            raise cb_invalid_category(Int(categories[cell // n]), cell % n)
    _ = len(keyed_at)
    return out^


@always_inline
def _cb_lookup_ctr(at: Int, r: Int, n: Int, d: Int, x: _F32P, hashes: _U32P, words: _U64P) -> Float32:
    var first_bucket = Int(words[unsafe_offset=at + 1])
    var mask = words[unsafe_offset=at + 2]
    var hash = UInt64(0)
    var p = at + 4
    while p < first_bucket:  # small-loop(ordered components of one projection)
        var op = Int(words[unsafe_offset=p])
        var index = Int(words[unsafe_offset=p + 1])
        var arg = words[unsafe_offset=p + 2]
        var part: UInt64
        if op == _RAW_CAT:
            part = cat_hash_chain_element(hashes[unsafe_offset=index * n + r])
        elif op == _CAT_EQ:
            part = UInt64(1) if hashes[unsafe_offset=index * n + r] == UInt32(arg) else UInt64(0)
        else:
            var bits = bitcast[DType.uint32](x[unsafe_offset=r * d + index])
            part = UInt64(1) if catboost_gt(bits, UInt32(arg), op == _FLOAT_GT_NAN_TRUE) else UInt64(0)
        hash = calc_hash(hash, part)
        p += 3
    var bucket = hash & mask
    for _ in range(Int(mask) + 1):  # probe at most once per saved bucket
        var offset = first_bucket + Int(bucket) * 2
        var result = words[unsafe_offset=offset + 1]
        if result == 0:
            return _word_fp(words[unsafe_offset=at + 3])
        if words[unsafe_offset=offset] == hash:
            return _word_fp(result)
        bucket = (bucket + 1) & mask
    return _word_fp(words[unsafe_offset=at + 3])


@always_inline
def cb_project_cell(u: Int, n: Int, d: Int, raw_width: Int, width: Int, x: _F32P, hashes: _U32P,
                    descriptors: _I32P, words: _U64P) -> Float32:
    """One independent prepared cell, shared by host tasks and the GPU launch."""
    var r = u // width
    var col = u % width
    if col < raw_width:
        return x[unsafe_offset=r * d + col]
    var at = Int(descriptors[unsafe_offset=col - raw_width])
    if words[unsafe_offset=at] == UInt64(_ONEHOT):
        var c = Int(words[unsafe_offset=at + 1])
        return Float32(1) if hashes[unsafe_offset=c * n + r] == UInt32(words[unsafe_offset=at + 2]) else Float32(0)
    return _cb_lookup_ctr(at, r, n, d, x, hashes, words)


def cb_project_host(plan: CatBoostFeatures, x_addr: Int, n: Int, d: Int, keys_addr: Int,
                    info_addr: Int, keyed: Int) raises -> List[Float32]:
    if d < plan.raw_width:
        raise Error("ValueError: CatBoost input has too few features")
    var raw_width = plan.raw_width
    var width = plan.width()
    var categories = List[UInt32]()
    if width != raw_width and plan.codes:
        categories = cb_category_hashes[True](plan.categories, x_addr, n, d, 0, 0, 0, raw_width)
    elif width != raw_width:
        categories = cb_category_hashes(plan.categories, x_addr, n, d, keys_addr, info_addr, keyed, raw_width)
    else:
        _ = cb_validate_columns(plan.categories, d, info_addr, keyed, raw_width)
    var cells = n * width
    var result = List[Float32](unsafe_uninit_length=cells)
    if cells == 0:
        return result^
    var hashes = _U32P(unsafe_from_address=Int(categories.unsafe_ptr()))
    var words = _U64P(unsafe_from_address=Int(plan.words.unsafe_ptr()))
    var desc = _I32P(unsafe_from_address=Int(plan.descriptors.unsafe_ptr()))
    var x = _F32P(unsafe_from_address=x_addr)
    var dst = _F32P(unsafe_from_address=Int(result.unsafe_ptr()))
    # (a copy a cell, and a row's prepared columns a hash chain and a table lookup each)
    var workers = host_row_tasks(cells, 4 + 64 * (width - raw_width) // width)
    var chunk = (cells + workers - 1) // workers
    def project(task: Int) {imm chunk, imm cells, imm dst, imm n, imm d, imm raw_width, imm width,
                            imm x, imm hashes, imm desc, imm words}:
        for u in range(task * chunk, min((task + 1) * chunk, cells)):
            dst[unsafe_offset=u] = cb_project_cell(u, n, d, raw_width, width, x, hashes, desc, words)
    if workers == 1:
        project(0)
    else:
        host_parallelize(project, workers)
    _ = categories^
    return result^
