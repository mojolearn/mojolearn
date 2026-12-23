# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE saved-model reader (lane ARCH, wave 6): the archive members a model file
holds (`core/native_archive_read.mojo` `native_archive_read_status`: the ZIP
directory, inflate, CRC, npy headers, text cells) checked against their
format's schema and handed out as typed blocks. Python-free.

Bytes in, typed blocks out: a plan names the member of each stored array by
its index into the decoded member list (a view of the caller's file bytes, or
of the member's own inflated bytes, never copied here), and carries the meta
words, reals and texts the format stores. The adapter
(`bindings/host_archive_native_door.mojo`) opens the file, keeps the decoded
members alive, makes ONE call per format here (two where a CPython step of
the old loader sits between the checks: the GBDT text's UTF-8 decode and the
GBDT binding's model dimension), then builds the estimator and its public
attributes from the plan (PACK).

Every check below is MOVED from the format's old Python-naming builder
(`host_archive_<format>` of the adapter, deleted with its last caller), in
its order and with its words. Where a refusal shows a value through Python's
`repr` (a path, a saved text, a float) the text carries a mark that the
adapter replaces on the failure path only (`host_archive_refusal`): the
reader never formats a Python object. What the old builders read through a
Python object is read from the member's layout here with the same meaning:
`value.ndim` = rank, `value.size` = count, `value.shape` = shape, an int64 /
int32 / float64 element by its C-order index (the old `_archive_exact`
reordered a Fortran member of rank >= 2 to C order before any element read).
"""
from std.memory import bitcast
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_span import ArchiveSpan
from core.native_archive_fields import native_archive_field_index  # lane untangle-front: moved out of glm/ unchanged
from core.native_archive_scalar_text import archive_data_word, archive_bytes_repr, archive_scalar_text
from core.native_archive_unicode import archive_text_equal, archive_text_string
from std.math import isfinite, trunc
from std.builtin.sort import sort
from core.host_finite_scan import host_finite_status
from core.host_archive_native_run import _umap_whole, _umap_real
from core.host_archive_impl import host_archive_mean_f64
from core.host_parallel import host_parallelize  # lane core-audit2: the IVF lists' check across the cores


# ---- refusal marks (the adapter's `host_archive_refusal` replaces them) ----

def archive_mark() -> String:
    """The mark character (U+001F) that opens and closes a placeholder."""
    return chr(31)


def archive_where() -> String:
    """`mojolearn: {path!r}`, the head of the loaders' refusals."""
    return archive_mark() + "W" + archive_mark()


def archive_repr_text(name: String) -> String:
    """`repr()` of the saved text member `name`, as the old loader read it
    (`_archive_string`)."""
    return archive_mark() + "R:" + name + archive_mark()


def archive_text_shown(name: String) -> String:
    """`str()` of the saved text member `name` (`_archive_string`), filled by
    the adapter. A refusal never embeds a saved text raw: a text holding the
    mark character would be read as a placeholder (lane ARCH2)."""
    return archive_mark() + "T:" + name + archive_mark()


def archive_escaped(text: String) -> String:
    """`text` (a refusal carrying file content, e.g. a model-text parse
    error) with each mark character turned into the `U` placeholder, which
    the adapter turns back into the character."""
    return text.replace(archive_mark(), archive_mark() + "U" + archive_mark())


# (`_archive_gbdt_parse` moved to gbdt/native_archive_gbdt_text.mojo, lane split-seams-b; deleted 2026-12-17 with its
# one caller, HostGBDT.from_file's reader)


def archive_repr_float(value: Float64) -> String:
    """`repr()` of a Python float (its bit pattern, filled by the adapter)."""
    return archive_mark() + "F:" + String(Int(bitcast[DType.int64](value))) + archive_mark()


# ---- the plan ----

struct NativeArchivePlan(Movable):
    """Typed blocks of one model file: `blocks` the member index of each stored
    array the format names (-1: absent optional member), `ints` / `reals` the
    format's words, `texts` its decoded texts, `flags` format-local bits. The
    meaning of each slot is the format's (the ARCHIVE_* constants below)."""
    var blocks: List[Int]
    var ints: List[Int]
    var reals: List[Float64]
    var texts: List[String]
    var flags: Int
    # 32-bit words a format lays out for PACK (SVC one-vs-one: support_, n_support_, dual_coef_ bits), held
    # at the width of the array they fill (R1-SAVE: as Int words they took twice the old door's scratch).
    var words: List[UInt32]

    def __init__(out self):
        self.blocks = List[Int]()
        self.ints = List[Int]()
        self.reals = List[Float64]()
        self.texts = List[String]()
        self.flags = 0
        self.words = List[UInt32]()


# ---- member reads with the old builders' meaning ----

def archive_array_dtype(dtype: String) -> Bool:
    """The dtypes a mojolearn Array holds: the archive publishes an Array for
    these, an ndarray (NumPy connected) for every other numeric dtype."""
    return (dtype == "<f4" or dtype == "<f8" or dtype == "<i8" or dtype == "<i4" or dtype == "<u4"
            or dtype == "<u1" or dtype == "<i1" or dtype == "<f2" or dtype == "<u2")


comptime ARCHIVE_INT_MAX = 9223372036854775807


def archive_mul(a: Int, b: Int) -> Int:
    """`a * b` of two saved words, as the old loaders' checks meant it (Python
    ints never wrap), for a product the reader compares with a member's
    element count or dimension: the exact product while it fits an Int, else
    -1, which no count or dimension equals (lane ARCH2: a wrapped product
    could equal a small member's count and admit meta words far larger than
    the stored arrays, which predict then indexes)."""
    if a == 0 or b == 0:
        return 0
    if a == -1:
        return -b if b != -ARCHIVE_INT_MAX - 1 else -1
    var product = a * b
    if product // a != b:
        return -1
    return product


def archive_add(a: Int, b: Int) -> Int:
    """`a + b` of two nonnegative saved words (a sum compared with a count or
    dimension): the exact sum while it fits an Int, else -1 (as `archive_mul`)."""
    if a < 0 or b < 0:
        return a + b if (a < 0) != (b < 0) else -1
    if a > ARCHIVE_INT_MAX - b:
        return -1
    return a + b


def archive_rank(member: NativeArchiveDecoded) -> Int:
    return len(member.layout.shape)


def archive_dtype_shown(member: NativeArchiveDecoded) -> String:
    """The dtype a refusal names (`_archive_dtype_name` of the published value)."""
    if member.layout.kind != 0:
        if member.layout.count == 0:
            return "list"
        return "<U" if member.layout.kind == 1 else "|S"
    return member.layout.dtype


def archive_missing(name: String) -> String:
    return "mojolearn: model file is missing field '" + name + "'"


def archive_member(members: List[NativeArchiveDecoded], name: String) raises -> Int:
    var index = native_archive_field_index(members, name)
    if index < 0:
        raise Error(archive_missing(name))
    return index


def archive_has(members: List[NativeArchiveDecoded], name: String) -> Bool:
    return native_archive_field_index(members, name) >= 0


def archive_exact(members: List[NativeArchiveDecoded], name: String, dtype: String) raises -> Int:
    """`_archive_exact`: the member, numeric and of exactly `dtype`; a cast
    could change bits, so any other dtype is refused, never converted."""
    var index = archive_member(members, name)
    if members[index].layout.kind != 0 or members[index].layout.dtype != dtype:
        raise Error("mojolearn: model field '" + name + "' has dtype " + archive_dtype_shown(members[index])
                    + ", the format stores " + dtype + "; refusing to cast a model file")
    return index


def archive_physical(member: NativeArchiveDecoded, index: Int) -> Int:
    """The storage position of the element at C-order flat `index`."""
    if not member.layout.fortran or len(member.layout.shape) < 2:
        return index
    var remaining = index
    var offset = 0
    var stride = 1
    var rank = len(member.layout.shape)
    var coords = List[Int](length=rank, fill=0)
    for d in range(rank - 1, -1, -1):  # small-loop(rank): the member's dimensions
        var length = member.layout.shape[d]
        coords[d] = remaining % length if length > 0 else 0
        remaining = remaining // length if length > 0 else 0
    for d in range(rank):  # small-loop(rank): Fortran strides, first axis fastest
        offset += coords[d] * stride
        stride *= member.layout.shape[d]
    return offset


def archive_i64(member: NativeArchiveDecoded, index: Int) raises -> Int:
    """Element `index` (C order) of an int64 member (`classical_i64`)."""
    return Int(bitcast[DType.int64](archive_data_word(member.layout.payload, 8 * archive_physical(member, index), 8)))


def archive_i32(member: NativeArchiveDecoded, index: Int) raises -> Int:
    """Element `index` (C order) of an int32 member."""
    var word = archive_data_word(member.layout.payload, 4 * archive_physical(member, index), 4)
    return Int(bitcast[DType.int32](UInt32(word)))


def archive_f64(member: NativeArchiveDecoded, index: Int) raises -> Float64:
    """Element `index` (C order) of a float64 member (`classical_f64`)."""
    return bitcast[DType.float64](archive_data_word(member.layout.payload, 8 * archive_physical(member, index), 8))


def archive_f32(member: NativeArchiveDecoded, index: Int) raises -> Float64:
    """Element `index` (C order) of a float32 member, widened exactly."""
    var word = archive_data_word(member.layout.payload, 4 * archive_physical(member, index), 4)
    return Float64(bitcast[DType.float32](UInt32(word)))


def archive_meta_word(member: NativeArchiveDecoded, index: Int) raises -> Int:
    """`int(meta[index])` of an int64 member, refused past its end as
    `Array.__getitem__` refused it (`host_archive_meta_word`)."""
    var size = member.layout.count
    if index >= size:
        raise Error("IndexError: mojolearn: index " + String(index) + " out of range for axis 0 of size " + String(size))
    return archive_i64(member, index)


def archive_count(members: List[NativeArchiveDecoded], name: String, dtype: String, count: Int,
                  vector: Bool = False) raises -> Int:
    """`host_archive_count`: an exact member of `count` elements (and, with
    `vector`, one dimension)."""
    var index = archive_exact(members, name, dtype)
    if members[index].layout.count != count:
        raise Error("model " + name + " must hold " + String(count) + " fields")
    if vector and archive_rank(members[index]) != 1:
        raise Error("model " + name + " must be a one-dimensional field vector")
    return index


def archive_text_points(members: List[NativeArchiveDecoded], name: String, numpy: Bool,
                        print_mode: Int) raises -> List[UInt32]:
    """The code points of `_archive_string(arrays, name)`: a text member's first
    cell; a numeric member of an Array dtype is refused as not text; a numeric
    member NumPy publishes (any other dtype) reads as `str(value.flat[0])`."""
    var index = archive_member(members, name)
    ref layout = members[index].layout
    if layout.kind == 0 and (archive_array_dtype(layout.dtype) or not numpy):
        raise Error("model string field " + name + " is not text")
    if layout.count == 0:
        raise Error("model string field is empty")
    if layout.kind == 1:
        return members[index].texts[0].points.copy()
    var shown = String("")
    if layout.kind == 2:
        shown = archive_bytes_repr(members[index].texts[0].bytes)
    else:
        shown = archive_scalar_text(layout.payload, layout.dtype, print_mode)
    var bytes = shown.as_bytes()
    var points = List[UInt32](capacity=len(bytes))
    for i in range(len(bytes)):  # small-loop(text): one saved text's bytes
        points.append(UInt32(bytes[i]))
    return points^


def archive_text(members: List[NativeArchiveDecoded], name: String, numpy: Bool, print_mode: Int) raises -> String:
    """`String(_archive_string(arrays, name))`."""
    return archive_text_string(archive_text_points(members, name, numpy, print_mode))


def archive_python_space(point: UInt32) -> Bool:
    """`str.isspace()` of one code point (the characters `str.strip()` removes)."""
    var p = Int(point)
    return ((p >= 9 and p <= 13) or (p >= 28 and p <= 32) or p == 133 or p == 160 or p == 5760
            or (p >= 8192 and p <= 8202) or p == 8232 or p == 8233 or p == 8239 or p == 8287 or p == 12288)


def archive_folded_is(points: List[UInt32], word: String) -> Bool:
    """`text.strip().lower() == word` for an ASCII lower-case `word`: only an
    ASCII letter lowers to one ASCII letter (U+0130 lowers to two code points,
    U+212A to 'k', which no saved word holds)."""
    var first = 0
    var last = len(points)
    while first < last and archive_python_space(points[first]):
        first += 1
    while last > first and archive_python_space(points[last - 1]):
        last -= 1
    var bytes = word.as_bytes()
    if last - first != len(bytes):
        return False
    for i in range(last - first):  # small-loop(word): a saved mode word
        var p = Int(points[first + i])
        if p >= 65 and p <= 90:
            p += 32
        if p != Int(bytes[i]):
            return False
    return True


def archive_class_count(members: List[NativeArchiveDecoded], index: Int, numpy: Bool) raises -> Int:
    """`len(host_archive_class_values(value))` of the saved `classes` member,
    with its refusal: a str is one label, a list flattens, an Array counts
    its elements; bytes and an ndarray are refused."""
    ref layout = members[index].layout
    if layout.kind == 0:
        if not archive_array_dtype(layout.dtype) and numpy:
            raise Error("TypeError: saved class labels must be native archive values")
        return layout.count
    if layout.kind == 1:
        return layout.count
    if layout.count == 0 and len(layout.shape) > 0:
        return 0
    raise Error("TypeError: saved class labels must be native archive values")


def archive_join(values: List[String], separator: String) -> String:
    var result = String("")
    for i in range(len(values)):  # small-loop(values): a fixed name table
        if i:
            result += separator
        result += values[i]
    return result


def archive_utf8_text(member: NativeArchiveDecoded) raises -> String:
    """The UTF-8 bytes of a `<u1` text member as a String (the adapter has
    decoded them with CPython's codec first, so they are valid)."""
    if member.layout.count == 0:
        return String("")
    if member.layout.fortran and len(member.layout.shape) >= 2:
        # The old loader read the text from the C-order copy `_archive_exact` made of such a member.
        var ordered = List[UInt8](capacity=member.layout.count)
        for i in range(member.layout.count):  # small-loop(text): a Fortran-flagged text member only
            ordered.append(UInt8(member.layout.payload.byte(archive_physical(member, i))))
        return String(from_utf8=Span(ordered))
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=member.layout.payload.address),
                     length=member.layout.payload.size)
    return String(from_utf8=bytes)


# ---- forest (RandomForest*, ExtraTrees*, DecisionTree* load; was also HostForest.from_file / host_model) ----

comptime ARCHIVE_FOREST_OFFSETS = 0   # blocks: the five model arrays, then classes, device (-1 absent)
comptime ARCHIVE_FOREST_COLID = 1
comptime ARCHIVE_FOREST_QUESVAL = 2
comptime ARCHIVE_FOREST_LEFT = 3
comptime ARCHIVE_FOREST_LEAVES = 4
comptime ARCHIVE_FOREST_CLASSES = 5
comptime ARCHIVE_FOREST_DEVICE = 6
comptime ARCHIVE_FOREST_FEATURES = 0  # ints: features, trees, outputs, then (extra) depth cap, depth, max features
comptime ARCHIVE_FOREST_TREES = 1
comptime ARCHIVE_FOREST_OUTPUTS = 2
comptime ARCHIVE_FOREST_DEPTH_CAP = 3
comptime ARCHIVE_FOREST_MAX_DEPTH = 4
comptime ARCHIVE_FOREST_MAX_FEATURES = 5
comptime ARCHIVE_MODE_FAST = 1        # flags: the saved numeric_mode, when the format reads one
comptime ARCHIVE_MODE_IDENTICAL = 2


# (native_archive_forest_plan and native_archive_forest_device, HostForest.from_file's and host_model's reader of a
# forest file, deleted 2026-12-17 with those names, audit post091a: load_model reads a forest file through
# native_archive_public_forest_plan below.)


def native_archive_public_forest_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                      class_name: String, layout: String, groves: Bool, extra: Bool) raises -> NativeArchivePlan:
    """`RandomForest*.load` / `ExtraTrees*.load` / `DecisionTree*.load` (the old
    `host_archive_public_forest`, in its order): the saving class, the
    class's layout refusal (`layout`, where the old loader allocated), the
    device text, the groves mode, the five model arrays, the meta words (and
    with `extra` the three extra-trees words) and the class labels' refusal."""
    var plan = NativeArchivePlan()
    var saved = archive_text(members, "estimator", numpy, print_mode)
    if saved != class_name:
        raise Error(archive_where() + " was saved by " + archive_text_shown("estimator") + ", not "
                    + archive_escaped(class_name))
    archive_layout(layout)
    _ = archive_text_points(members, "device", numpy, print_mode)
    if groves:
        var mode = archive_text_points(members, "numeric_mode", numpy, print_mode)
        if archive_folded_is(mode, "fast"):
            plan.flags = ARCHIVE_MODE_FAST
        elif archive_folded_is(mode, "identical"):
            plan.flags = ARCHIVE_MODE_IDENTICAL
        else:
            raise Error("numeric_mode must be fast, identical or None")
    var offsets = archive_exact(members, "offsets", "<i4")
    var colid = archive_exact(members, "colid", "<i4")
    var quesval = archive_exact(members, "quesval", "<f4")
    var left = archive_exact(members, "left_child", "<i4")
    var leaves = archive_exact(members, "leaves", "<f4")
    var meta = archive_exact(members, "meta", "<i8")
    plan.ints = [archive_meta_word(members[meta], 0), archive_meta_word(members[meta], 1),
                 archive_meta_word(members[meta], 2)]
    if extra:
        plan.ints.append(archive_meta_word(members[meta], 3))
        plan.ints.append(archive_meta_word(members[meta], 4))
        plan.ints.append(archive_meta_word(members[meta], 5))
    var classes = native_archive_field_index(members, "classes")
    if classes >= 0:
        _ = archive_class_count(members, classes, numpy)
    plan.blocks = [offsets, colid, quesval, left, leaves, classes, -1]
    return plan^


# ---- gradient boosting (GradientBoosting* load; was also HostGBDT.from_file / host_model) ----

comptime ARCHIVE_GBDT_MODEL = 0       # blocks: model text, meta, bias, then (tail) category map, importances
comptime ARCHIVE_GBDT_META = 1
comptime ARCHIVE_GBDT_BIAS = 2
comptime ARCHIVE_GBDT_CATEGORY_MAP = 3
comptime ARCHIVE_GBDT_IMPORTANCES = 4
comptime ARCHIVE_GBDT_FEATURES = 0    # ints of the public plan: n_features_in_, then (tail) approx_dim, classes, best, stopped
comptime ARCHIVE_GBDT_SAVED_DIM = 1
comptime ARCHIVE_GBDT_CLASSES = 2
comptime ARCHIVE_GBDT_BEST = 3
comptime ARCHIVE_GBDT_STOPPED = 4
comptime ARCHIVE_GBDT_CTR = 4         # flags: the model text holds CTR tables (beside the mode bits)
comptime ARCHIVE_GBDT_IMPORTANCES_NAME = "feature_importances"


def _gbdt_line_start(text: String, word: String) -> Bool:
    return text.startswith(word) or ("\n" + word) in text


def archive_gbdt_ctr(text: String) -> Bool:
    """The model text holds a CTR table (the old loader's six substring tests)."""
    return (_gbdt_line_start(text, "ctr_columns ") or _gbdt_line_start(text, "ctr_table ")
            or _gbdt_line_start(text, "tensor_ctr_registry "))


def _gbdt_optional_tail(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, n_features: Int) raises:
    """The category map (exact int64, optional) and the fit's feature
    importances (exact float64, one per input column, optional), in the old
    loaders' order (`host_archive_category_map`, `host_archive_feature_importances`)."""
    var category = -1
    if archive_has(members, "category_map"):
        category = archive_exact(members, "category_map", "<i8")
    var importances = -1
    if archive_has(members, ARCHIVE_GBDT_IMPORTANCES_NAME):
        importances = archive_exact(members, ARCHIVE_GBDT_IMPORTANCES_NAME, "<f8")
        if members[importances].layout.count != n_features:
            raise Error("the saved feature importances hold " + String(members[importances].layout.count) + " values for "
                        + String(n_features) + " features; the file is corrupt")
    plan.blocks.append(category)
    plan.blocks.append(importances)


# (native_archive_text_check, native_archive_gbdt_plan and gbdt/native_archive_gbdt_text.mojo's
# native_archive_gbdt_text_plan, HostGBDT.from_file's and host_model's reader of a GBDT file, deleted 2026-12-17 with
# those names, audit post091a: load_model reads a GBDT file through native_archive_public_gbdt_plan below.)


def native_archive_public_gbdt_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                    class_name: String, layout: String) raises -> NativeArchivePlan:
    """`GradientBoosting.load` (and its subclasses), first part (the old
    `host_archive_public_gbdt` up to the model text's decode): the saving
    class, the class's layout refusal (`layout`, where the old loader
    allocated), the optional numeric_mode (one string, fast or identical),
    the loss (`texts[0]`) and the model text member. After CPython's decode,
    `native_archive_public_gbdt_meta` reads meta and `n_features_in_`."""
    var plan = NativeArchivePlan()
    var saved = archive_text(members, "estimator", numpy, print_mode)
    if saved != class_name:
        raise Error(archive_where() + " was saved by " + archive_text_shown("estimator") + ", not "
                    + archive_escaped(class_name))
    archive_layout(layout)
    var mode = native_archive_field_index(members, "numeric_mode")
    if mode >= 0:
        # `_one_string`: a str, or a list nested one item deep at every level.
        if members[mode].layout.kind != 1 or members[mode].layout.count != 1:
            raise Error("mojolearn: saved numeric_mode must be one string")
        ref points = members[mode].texts[0].points
        if archive_text_equal(points, "fast"):
            plan.flags = ARCHIVE_MODE_FAST
        elif archive_text_equal(points, "identical"):
            plan.flags = ARCHIVE_MODE_IDENTICAL
        else:
            raise Error("mojolearn: invalid saved numeric_mode " + archive_repr_text("numeric_mode"))
    var loss = archive_text(members, "loss", numpy, print_mode)
    var model = archive_exact(members, "model", "<u1")
    plan.blocks = [model, -1, -1]
    plan.texts = [loss]
    return plan^


def native_archive_public_gbdt_meta(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan) raises:
    """`GradientBoosting.load`, after the model text's decode (the old order:
    the decode's UnicodeDecodeError came before these): meta and its first
    word, `n_features_in_` (`ints[0]`)."""
    var meta = archive_exact(members, "meta", "<i8")
    plan.ints = [archive_meta_word(members[meta], 0)]
    plan.blocks[ARCHIVE_GBDT_META] = meta


def _archive_span_at(raw: ArchiveSpan, at: Int, word: String) raises -> Bool:
    """`word` sits at byte `at` of `raw`."""
    var bytes = word.as_bytes()
    if len(bytes) > raw.size - at:
        return False
    for k in range(len(bytes)):  # small-loop(word): one fixed table name
        if raw.byte(at + k) != Int(bytes[k]):
            return False
    return True


def archive_gbdt_ctr_bytes(raw: ArchiveSpan) raises -> Bool:
    """`archive_gbdt_ctr` over the model text's UTF-8 bytes in place: a line
    of the text starts with one of the three CTR table names (a line start
    is byte 0 or the byte after a newline; the names and the newline are
    ASCII, so the bytes match where the decoded text matches)."""
    for at in range(raw.size):  # small-loop(text): one scan of the saved model text, once per load
        if at == 0 or raw.byte(at - 1) == 10:
            if (_archive_span_at(raw, at, "ctr_columns ") or _archive_span_at(raw, at, "ctr_table ")
                    or _archive_span_at(raw, at, "tensor_ctr_registry ")):
                return True
    return False


def native_archive_public_gbdt_ctr(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan) raises:
    """After the text's decode: whether it holds CTR tables (a CPU binding
    then reads its dimension with the native text reader). One scan of the
    member's bytes in place (lane ARCH2: was a String copy of the whole text
    per load; the old loader copied it too); a Fortran-flagged text member
    is read in its C order, as the old loader read its reordered copy."""
    ref member = members[plan.blocks[ARCHIVE_GBDT_MODEL]]
    var ctr = False
    if member.layout.fortran and len(member.layout.shape) >= 2:
        ctr = archive_gbdt_ctr(archive_utf8_text(member))
    else:
        ctr = archive_gbdt_ctr_bytes(member.layout.payload)
    if ctr:
        plan.flags |= ARCHIVE_GBDT_CTR


# (`native_archive_gbdt_dim(s)`, gbdt/native_archive_gbdt_text.mojo, deleted 2026-12-17 by w463a: the model text is
# parsed once, at the state's import, gbdt/gbdt_member.mojo `_import`)


def native_archive_public_gbdt_tail(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan) raises:
    """`GradientBoosting.load`, second part: the saved approx_dim, the remaining meta words, the bias, the category
    map and the importances. `ints` becomes [n_features_in_, approx_dim, classes, best iteration, stopped early];
    `reals[0]` the bias. (w463a) The model text is not parsed here: the state's one import parses it once and
    proves approx_dim and n_features_in_ against it (gbdt/gbdt_member.mojo `_import`), so a file's load and a raw
    import of a state take the same one check (this reader parsed the text a second time for its dimension)."""
    ref meta = members[plan.blocks[ARCHIVE_GBDT_META]]
    var saved_dim = archive_meta_word(meta, 1)
    var classes = archive_meta_word(meta, 2)
    var best = archive_meta_word(meta, 3)
    var stopped = archive_meta_word(meta, 4)
    var bias = archive_exact(members, "bias", "<f8")
    if members[bias].layout.count < 1:
        raise Error("IndexError: list index out of range")
    plan.blocks[ARCHIVE_GBDT_BIAS] = bias
    plan.reals = [archive_f64(members[bias], 0)]
    var features = plan.ints[ARCHIVE_GBDT_FEATURES]
    plan.ints = [features, saved_dim, classes, best, stopped]
    _gbdt_optional_tail(members, plan, features)


# ---- schema helpers of the classical loaders (moved from the adapter's host_archive_* helpers) ----

def archive_shape_text(shape: List[Int]) -> String:
    """`repr(value.shape)`: a Python tuple of ints."""
    if len(shape) == 1:
        return "(" + String(shape[0]) + ",)"
    var result = String("(")
    for i in range(len(shape)):  # small-loop(rank): one member's dimensions
        if i:
            result += ", "
        result += String(shape[i])
    return result + ")"


def archive_held(members: List[NativeArchiveDecoded], name: String, dtype: String, count: Int) raises -> Int:
    """`host_archive_meta` / `host_archive_held` / `host_archive_fields`: an exact
    member of `count` elements, refused as `{path!r} {name} holds {n} fields,
    {count} are needed`."""
    var index = archive_exact(members, name, dtype)
    if members[index].layout.count != count:
        raise Error(archive_where() + " " + name + " holds " + String(members[index].layout.count)
                    + " fields, " + String(count) + " are needed")
    return index


def archive_sized(members: List[NativeArchiveDecoded], name: String, dtype: String, count: Int,
                  message: String) raises -> Int:
    """`host_archive_sized`: an exact member of `count` elements; any other size
    raises `message`."""
    var index = archive_exact(members, name, dtype)
    if members[index].layout.count != count:
        raise Error(message)
    return index


def archive_matrix(members: List[NativeArchiveDecoded], name: String, dtype: String, rows: Int,
                   cols: Int) raises -> Int:
    """`host_archive_matrix`: a 2-D exact member of shape (rows, cols), refused
    as `{path!r} {name} shape {shape} is not ({rows}, {cols})`."""
    var index = archive_exact(members, name, dtype)
    ref shape = members[index].layout.shape
    if len(shape) != 2 or shape[0] != rows or shape[1] != cols:
        raise Error(archive_where() + " " + name + " shape " + archive_shape_text(shape)
                    + " is not (" + String(rows) + ", " + String(cols) + ")")
    return index


@fieldwise_init
struct ArchiveClass(Copyable, Movable):
    """The loading class as the reader checks it (the adapter's one read of
    the class, UNPACK): the `__name__` of every class of its MRO, and the
    refusal of its instance-layout check (`host_archive_check_layout`; empty
    when admitted). The old loaders made that check when they allocated the
    instance, right after the saving-class check (`host_archive_object`); the
    reader raises it at that point, so a load whose file and class are both
    refused reports the old first refusal (lane ARCH2)."""
    var names: List[String]
    var layout: String


def archive_layout(layout: String) raises:
    """The loading class's layout refusal, where the old loader allocated."""
    if layout.byte_length():
        raise Error(archive_escaped(layout))


def archive_ancestry(members: List[NativeArchiveDecoded], ancestry: ArchiveClass, numpy: Bool,
                     print_mode: Int) raises:
    """`host_archive_object`'s check: the saving class is one of the loading
    class's ancestry (its `__name__`s, the adapter's one read of the class),
    then its layout check (the allocation that followed)."""
    var saved = archive_text(members, "estimator", numpy, print_mode)
    for name in ancestry.names:  # small-loop(ancestry): the loading class's MRO names
        if name == saved:
            archive_layout(ancestry.layout)
            return
    raise Error("model archive estimator does not match its connected class")


def archive_mode(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int) raises -> Int:
    """`host_archive_mode_value`: the saved numeric_mode, fast or identical
    (ARCHIVE_MODE_*), else refused showing its repr."""
    var mode = archive_text_points(members, "numeric_mode", numpy, print_mode)
    if archive_text_equal(mode, "identical"):
        return ARCHIVE_MODE_IDENTICAL
    if archive_text_equal(mode, "fast"):
        return ARCHIVE_MODE_FAST
    raise Error("mojolearn: invalid saved numeric_mode " + archive_repr_text("numeric_mode"))


# ---- coordinate descent (ElasticNet / Lasso load, `mojolearn-cd-1`) ----

comptime ARCHIVE_CD_COEF = 0          # blocks: coef
comptime ARCHIVE_CD_FEATURES = 0      # ints: n_features_in_, fit_intercept, max_iter, n_iter_
comptime ARCHIVE_CD_FIT_INTERCEPT = 1
comptime ARCHIVE_CD_MAX_ITER = 2
comptime ARCHIVE_CD_N_ITER = 3
comptime ARCHIVE_CD_ALPHA = 0         # reals: alpha, l1_ratio, tol, intercept
comptime ARCHIVE_CD_RATIO = 1
comptime ARCHIVE_CD_TOL = 2
comptime ARCHIVE_CD_INTERCEPT = 3


def native_archive_cd_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int, lasso: Bool,
                           ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """ElasticNet.load / Lasso.load (the old `host_archive_cd`, in its order):
    meta (4), hyper (3), Lasso's l1_ratio, the saving class, the mode, coef
    (one per feature), the one intercept."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 4)
    var hyper = archive_held(members, "hyper", "<f8", 3)
    var ratio = archive_f64(members[hyper], 1)
    if lasso and ratio != 1.0:
        raise Error(archive_where() + " carries l1_ratio " + archive_repr_float(ratio) + ", a Lasso is 1.0")
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var nf = archive_i64(members[meta], 0)
    var coef = archive_exact(members, "coef", "<f4")
    if archive_rank(members[coef]) != 1 or members[coef].layout.count != nf:
        raise Error(archive_where() + " coef does not match n_features_in_")
    var intercept = archive_sized(members, "intercept", "<f8", 1, archive_where() + " intercept must hold one value")
    plan.blocks = [coef]
    plan.ints = [nf, archive_i64(members[meta], 1), archive_i64(members[meta], 2), archive_i64(members[meta], 3)]
    plan.reals = [archive_f64(members[hyper], 0), ratio, archive_f64(members[hyper], 2),
                  archive_f64(members[intercept], 0)]
    return plan^


def archive_repr_int_of(value: Float64) -> String:
    """`repr(int(value))` of a finite Python float (filled by the adapter)."""
    return archive_mark() + "I:" + String(Int(bitcast[DType.int64](value))) + archive_mark()


def archive_sorted_table(index: Int) -> String:
    """`repr(sorted(table))` of the adapter's lookup table `index` (filled by
    the adapter on the failure path)."""
    return archive_mark() + "S:" + String(index) + archive_mark()


def archive_table_code(points: List[UInt32], names: List[String], codes: List[Int]) -> Int:
    """The code of a saved name in a connected name -> code table, or -1."""
    var text = archive_text_string(points)
    for i in range(len(names)):  # small-loop(names): a fixed name table
        if names[i] == text:
            return codes[i]
    return -1


# ---- k-means (KMeans load, `mojolearn-kmeans-1`) ----

comptime ARCHIVE_KMEANS_CENTERS = 0   # blocks: centers, labels
comptime ARCHIVE_KMEANS_LABELS = 1
# ints: the nine meta words as saved (k, d, n, n_iter, metric code, init code, max_iter, n_init, random_state)
# reals: the five reals as saved (inertia, sum_scale, weight_scale, tol, oversampling_factor)


def native_archive_kmeans_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                               metric_names: List[String], metric_codes: List[Int], start_names: List[String],
                               start_codes: List[Int], ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """KMeans.load (the old `host_archive_kmeans`, in its order): meta (9) and
    reals (5), a non-empty model, the metric and init names against the
    connected tables (tables 0 and 1 of the refusal marks) and their codes
    against meta, the saving class, the mode, centers (k, d), labels (n)."""
    var plan = NativeArchivePlan()
    var meta = archive_exact(members, "meta", "<i8")
    var reals = archive_exact(members, "reals", "<f8")
    if members[meta].layout.count != 9 or members[reals].layout.count != 5:
        raise Error(archive_where() + " holds " + String(members[meta].layout.count) + " meta fields and "
                    + String(members[reals].layout.count) + " reals, 9 and 5 are needed")
    var k = archive_i64(members[meta], 0)
    var d = archive_i64(members[meta], 1)
    var n = archive_i64(members[meta], 2)
    if k < 1 or d < 1:
        raise Error(archive_where() + " holds an empty model (" + String(k) + " centers of " + String(d) + " features)")
    var metric = archive_text_points(members, "metric", numpy, print_mode)
    var start = archive_text_points(members, "init", numpy, print_mode)
    var metric_code = archive_table_code(metric, metric_names, metric_codes)
    if metric_code < 0 and not _archive_listed(metric, metric_names):
        raise Error(archive_where() + " metric " + archive_repr_text("metric") + " is not one KMeans serves ("
                    + archive_sorted_table(0) + ")")
    if metric_code != archive_i64(members[meta], 4):
        raise Error(archive_where() + " names metric " + archive_repr_text("metric") + " (code " + String(metric_code)
                    + ") but its meta holds code " + String(archive_i64(members[meta], 4)))
    var start_code = archive_table_code(start, start_names, start_codes)
    if start_code < 0 and not _archive_listed(start, start_names):
        raise Error(archive_where() + " init " + archive_repr_text("init") + " is not one KMeans serves ("
                    + archive_sorted_table(1) + ")")
    if start_code != archive_i64(members[meta], 5):
        raise Error(archive_where() + " names init " + archive_repr_text("init") + " (code " + String(start_code)
                    + ") but its meta holds code " + String(archive_i64(members[meta], 5)))
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var centers = archive_exact(members, "centers", "<f4")
    ref shape = members[centers].layout.shape
    if len(shape) != 2 or shape[0] != k or shape[1] != d:
        raise Error(archive_where() + " centers shape " + archive_shape_text(shape) + " is not (" + String(k)
                    + ", " + String(d) + "); the centroid count and the dimensionality disagree")
    var labels = archive_exact(members, "labels", "<i4")
    if archive_rank(members[labels]) != 1 or members[labels].layout.count != n:
        raise Error(archive_where() + " labels hold " + String(members[labels].layout.count) + " values, the fit had "
                    + String(n) + " rows")
    plan.blocks = [centers, labels]
    for i in range(9):  # small-loop(meta): the nine saved meta words
        plan.ints.append(archive_i64(members[meta], i))
    for i in range(5):  # small-loop(reals): the five saved reals
        plan.reals.append(archive_f64(members[reals], i))
    return plan^


# ---- decomposition (PCA / TruncatedSVD load, `mojolearn-pca-1` / `mojolearn-tsvd-1`) ----

comptime ARCHIVE_DECOMP_COMPONENTS = 0   # blocks: components, singular values, then (PCA) mean, variance, ratio
comptime ARCHIVE_DECOMP_SINGULAR = 1
comptime ARCHIVE_DECOMP_MEAN = 2
comptime ARCHIVE_DECOMP_VARIANCE = 3
comptime ARCHIVE_DECOMP_RATIO = 4
# ints: n_components, n_features_in_, then (PCA) n_samples_, whiten; reals (PCA): noise_variance_


def native_archive_decomposition_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int, pca: Bool,
                                      ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """PCA.load / TruncatedSVD.load (the old `host_archive_decomposition`, in
    its order): meta (4 / 2), the saving class, the solver text, the mode,
    components (nc, nf), then PCA's mean, singular values, variances, ratio
    and noise variance, or TruncatedSVD's singular values."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 4 if pca else 2)
    var nc = archive_i64(members[meta], 0)
    var nf = archive_i64(members[meta], 1)
    archive_ancestry(members, ancestry, numpy, print_mode)
    _ = archive_text_points(members, "svd_solver" if pca else "algorithm", numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var components = archive_matrix(members, "components", "<f4", nc, nf)
    plan.ints = [nc, nf]
    if pca:
        var mean = archive_sized(members, "mean", "<f4", nf, archive_where() + " mean_ does not match n_features_in_")
        var singular = archive_sized(members, "singular_values", "<f4", nc,
                                     archive_where() + " singular_values_ does not match n_components_")
        var variance = archive_sized(members, "explained_variance", "<f4", nc,
                                     archive_where() + " explained_variance_ does not match n_components_")
        var ratio = archive_sized(members, "explained_variance_ratio", "<f4", nc,
                                  archive_where() + " explained_variance_ratio_ does not match n_components_")
        var noise = archive_sized(members, "noise_variance", "<f8", 1, archive_where() + " noise_variance must hold one value")
        plan.blocks = [components, singular, mean, variance, ratio]
        plan.reals = [archive_f64(members[noise], 0)]
        plan.ints.append(archive_i64(members[meta], 2))
        plan.ints.append(archive_i64(members[meta], 3))
    else:
        var singular = archive_sized(members, "singular_values", "<f4", nc,
                                     archive_where() + " singular_values does not match n_components_")
        plan.blocks = [components, singular]
    return plan^


def archive_shape_is(members: List[NativeArchiveDecoded], name: String, dtype: String, want: List[Int]) raises -> Int:
    """`host_archive_tuple_shape`: an exact member whose shape is exactly
    `want`, refused as `{path!r} {name} shape {shape} is not {want}`."""
    var index = archive_exact(members, name, dtype)
    ref got = members[index].layout.shape
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(rank): one member's dimensions
            same = same and got[i] == want[i]
    if not same:
        raise Error(archive_where() + " " + name + " shape " + archive_shape_text(got) + " is not "
                    + archive_shape_text(want))
    return index


def archive_dims(a: Int) -> List[Int]:
    var dims = List[Int](length=1, fill=a)
    return dims^


def archive_dims(a: Int, b: Int) -> List[Int]:
    var dims = List[Int](capacity=2)
    dims.append(a)
    dims.append(b)
    return dims^


def _archive_words_i64(member: NativeArchiveDecoded) raises -> List[Int]:
    var words = List[Int](capacity=member.layout.count)
    for i in range(member.layout.count):  # small-loop(meta): a saved meta vector
        words.append(archive_i64(member, i))
    return words^


def _archive_words_f64(member: NativeArchiveDecoded) raises -> List[Float64]:
    var words = List[Float64](capacity=member.layout.count)
    for i in range(member.layout.count):  # small-loop(hyper): a saved real vector
        words.append(archive_f64(member, i))
    return words^


# ---- kernel methods (KernelRidge / Nystroem / RBFSampler load) ----
# kind 0 KernelRidge (blocks x_fit, dual), 1 Nystroem (components, component_indices, normalization,
# eigenvalues, eigenvectors), 2 RBFSampler (random_weights, random_offset); ints = meta, reals = hyper as saved.

def native_archive_kernel_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int, kind: Int,
                               ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """KernelRidge.load / Nystroem.load / RBFSampler.load (the old
    `host_archive_kernel`, in its order): meta, hyper, the saving class, the
    mode, then the arrays with their exact shapes in the loaders' order."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 7 if kind == 0 else (6 if kind == 1 else 3))
    var hyper = archive_held(members, "hyper", "<f8", 2 if kind == 1 else 3)
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = _archive_words_f64(members[hyper])
    if kind == 2:
        var d = plan.ints[0]
        var q = plan.ints[1]
        var weights = archive_shape_is(members, "random_weights", "<f4", archive_dims(d, q))
        var offset = archive_shape_is(members, "random_offset", "<f4", archive_dims(q))
        plan.blocks = [weights, offset]
        return plan^
    var n = plan.ints[0]
    var d = plan.ints[1]
    if kind == 0:
        var t = plan.ints[2]
        var x_fit = archive_shape_is(members, "x_fit", "<f4", archive_dims(n, d))
        var dual = archive_shape_is(members, "dual", "<f4", archive_dims(archive_mul(n, t)))
        plan.blocks = [x_fit, dual]
        return plan^
    var components = archive_shape_is(members, "components", "<f4", archive_dims(n, d))
    var indices = archive_shape_is(members, "component_indices", "<i4", archive_dims(n))
    var normalization = archive_shape_is(members, "normalization", "<f4", archive_dims(n, n))
    var eigenvalues = archive_shape_is(members, "eigenvalues", "<f4", archive_dims(n))
    var eigenvectors = archive_shape_is(members, "eigenvectors", "<f4", archive_dims(n, n))
    plan.blocks = [components, indices, normalization, eigenvalues, eigenvectors]
    return plan^


def archive_vector(members: List[NativeArchiveDecoded], name: String, count: Int) raises -> Int:
    """`host_archive_vector`: a 1-D float32 member of `count` values, refused as
    `{path!r} {name} holds {n} values, {count} are needed`."""
    var index = archive_exact(members, name, "<f4")
    if archive_rank(members[index]) != 1 or members[index].layout.count != count:
        raise Error(archive_where() + " " + name + " holds " + String(members[index].layout.count) + " values, "
                    + String(count) + " are needed")
    return index


def archive_shape_saved(members: List[NativeArchiveDecoded], name: String, dtype: String, want: List[Int]) raises -> Int:
    """`host_archive_shape`: an exact member of shape `want`, refused as
    `model {name} shape does not match saved metadata`."""
    var index = archive_exact(members, name, dtype)
    ref got = members[index].layout.shape
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(rank): one member's dimensions
            same = same and got[i] == want[i]
    if not same:
        raise Error("model " + name + " shape does not match saved metadata")
    return index


# ---- Gaussian mixture (GaussianMixture load, `mojolearn-gmm-1`) ----
# blocks: weights, means, covariances, precisions_cholesky, log_det_chol; ints / reals as saved (6 / 3).

def native_archive_mixture_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """GaussianMixture.load (the old `host_archive_mixture`, in its order)."""
    var plan = NativeArchivePlan()
    var meta = archive_exact(members, "ints", "<i8")
    var reals = archive_exact(members, "reals", "<f8")
    if members[meta].layout.count != 6 or members[reals].layout.count != 3:
        raise Error(archive_where() + " holds " + String(members[meta].layout.count) + " ints and "
                    + String(members[reals].layout.count) + " reals, 6 and 3 are needed")
    var k = archive_i64(members[meta], 0)
    var d = archive_i64(members[meta], 1)
    if k < 1 or d < 1:
        raise Error(archive_where() + " holds an empty model")
    _ = archive_text_points(members, "covariance_type", numpy, print_mode)
    _ = archive_text_points(members, "init_params", numpy, print_mode)
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var weights = archive_vector(members, "weights", k)
    # k, d >= 1 (checked above): an overflowing product is -1, which no count equals.
    var cells = archive_mul(archive_mul(k, d), d)
    var means = archive_vector(members, "means", archive_mul(k, d))
    var covariances = archive_vector(members, "covariances", cells)
    var precisions = archive_vector(members, "precisions_cholesky", cells)
    var log_det = archive_vector(members, "log_det_chol", k)
    plan.blocks = [weights, means, covariances, precisions, log_det]
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = _archive_words_f64(members[reals])
    return plan^


# ---- kernel density (KernelDensity load, `mojolearn-kde-1`) ----
# blocks: x, weights (-1 without); ints: meta as saved; reals: bandwidth.

def native_archive_kde_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                            ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """KernelDensity.load (the old `host_archive_density` kde arm, in its order)."""
    var plan = NativeArchivePlan()
    var meta = archive_count(members, "meta", "<i8", 3, True)
    var parameter = archive_count(members, "bandwidth", "<f8", 1, True)
    var nf = archive_i64(members[meta], 0)
    var n = archive_i64(members[meta], 1)
    _ = archive_text_points(members, "metric", numpy, print_mode)
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var bandwidth = archive_f64(members[parameter], 0)
    if not bandwidth > 0.0:
        raise Error("mojolearn KernelDensity: bandwidth must be positive, got " + archive_repr_float(bandwidth))
    _ = archive_text_points(members, "kernel", numpy, print_mode)
    var x = archive_shape_saved(members, "x", "<f4", archive_dims(n, nf))
    var weights = -1
    if archive_i64(members[meta], 2) != 0:
        weights = archive_shape_saved(members, "weights", "<f4", archive_dims(n))
    elif archive_has(members, "weights"):
        raise Error("KernelDensity archive carries weights its meta says it lacks")
    plan.blocks = [x, weights]
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = [bandwidth]
    return plan^


# ---- DBSCAN load (`mojolearn-dbscan-1`) ----
# blocks: components, core_sample_indices, core_labels, labels; ints: meta as saved; reals: eps.

def native_archive_dbscan_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                               metrics: List[String], ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """DBSCAN.load (the old `host_archive_dbscan`, in its order): meta, eps,
    the metric / algorithm texts, the saving class, the mode, the metric
    against the connected names, the four arrays and their counts."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 3)
    var eps = archive_sized(members, "eps", "<f8", 1, archive_where() + " eps must hold one value")
    var nf = archive_i64(members[meta], 0)
    var n = archive_i64(members[meta], 1)
    var metric = archive_text_points(members, "metric", numpy, print_mode)
    _ = archive_text_points(members, "algorithm", numpy, print_mode)
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    if not _archive_listed(metric, metrics):
        raise Error(archive_where() + " metric " + archive_repr_text("metric") + " is not one DBSCAN serves")
    var components = archive_exact(members, "components", "<f4")
    var indices = archive_exact(members, "core_sample_indices", "<i4")
    var core_labels = archive_exact(members, "core_labels", "<i4")
    var labels = archive_exact(members, "labels", "<i4")
    var nc = members[indices].layout.count
    ref shape = members[components].layout.shape
    if len(shape) != 2 or shape[0] != nc or shape[1] != nf:
        raise Error(archive_where() + " components shape " + archive_shape_text(shape)
                    + " is not (" + String(nc) + ", " + String(nf) + ")")
    if members[core_labels].layout.count != nc or members[labels].layout.count != n:
        raise Error(archive_where() + " core labels or labels do not match the saved counts")
    plan.blocks = [components, indices, core_labels, labels]
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = [archive_f64(members[eps], 0)]
    return plan^


# ---- agglomerative clustering (AgglomerativeClustering load, `mojolearn-agglomerative-1`) ----
# blocks: x, labels; ints: meta as saved (k, nf, n).

def native_archive_agglomerative_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                      metrics: List[String], ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """AgglomerativeClustering.load (the old `host_archive_agglomerative`, in
    its order; the metric refusal is its constructor check's, table 0)."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 3)
    var nf = archive_i64(members[meta], 1)
    var n = archive_i64(members[meta], 2)
    var metric = archive_text_points(members, "metric", numpy, print_mode)
    if not _archive_listed(metric, metrics):
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering: metric=" + archive_repr_text("metric")
                    + " is refused by name; one of " + archive_sorted_table(0) + ". A callable metric is not "
                    + "supported; compute the dissimilarities first and pass them with metric='precomputed'")
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var x = archive_exact(members, "x", "<f4")
    var labels = archive_exact(members, "labels", "<i4")
    ref shape = members[x].layout.shape
    if len(shape) != 2 or shape[0] != n or shape[1] != nf:
        raise Error(archive_where() + " x shape " + archive_shape_text(shape) + " is not (" + String(n) + ", "
                    + String(nf) + ")")
    if members[labels].layout.count != n:
        raise Error(archive_where() + " labels do not match n_leaves_")
    plan.blocks = [x, labels]
    plan.ints = _archive_words_i64(members[meta])
    # lane w695b, THE MERGE TREE (optional members; a file written before them holds none and loads as before):
    # blocks [2] children (<i4, two words a merge) and [3] distances (<f4, one a merge; -1: the fit kept none), ints
    # [3] n_boruvka_rounds_ and [4] n_connected_components_. Present only together with merge_meta
    if native_archive_field_index(members, "merge_meta") >= 0:
        var tree = archive_held(members, "merge_meta", "<i8", 2)
        var children = archive_exact(members, "children", "<i4")
        ref tree_shape = members[children].layout.shape
        if len(tree_shape) != 2 or tree_shape[1] != 2:
            raise Error(archive_where() + " children shape " + archive_shape_text(tree_shape) + " is not (merges, 2)")
        var distances = -1
        if native_archive_field_index(members, "distances") >= 0:
            distances = archive_exact(members, "distances", "<f4")
            if members[distances].layout.count != tree_shape[0]:
                raise Error(archive_where() + " distances do not match the merges")
        plan.blocks.append(children)
        plan.blocks.append(distances)
        plan.ints.append(archive_i64(members[tree], 0))
        plan.ints.append(archive_i64(members[tree], 1))
    return plan^


# ---- logistic regression (LogisticRegression load, `mojolearn-logistic-1`) ----
# blocks: classes, w; ints: n_features_in_, fit_intercept, class count, targets.

def native_archive_logistic_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                 ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """LogisticRegression.load (the old `host_archive_logistic`, in its order):
    meta, the saving class, the mode, the classes (at least two), w against
    n_features_in_, fit_intercept and the class count."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 2)
    var nf = archive_i64(members[meta], 0)
    var intercept = archive_i64(members[meta], 1) != 0
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var classes = native_archive_field_index(members, "classes")
    if classes < 0:
        raise Error(archive_where() + " has no classes member")
    var count = archive_class_count(members, classes, numpy)
    if count < 2:
        raise Error(archive_where() + " must carry at least two classes")
    var targets = 1 if count == 2 else count
    var w = archive_exact(members, "w", "<f4")
    if nf < 0 or archive_rank(members[w]) != 1 or members[w].layout.count != archive_mul(archive_add(nf, 1 if intercept else 0), targets):
        raise Error(archive_where() + " w does not match n_features_in_, fit_intercept and the class count")
    plan.blocks = [classes, w]
    plan.ints = [nf, 1 if intercept else 0, count, targets]
    return plan^


# ---- neighbors (NearestNeighbors / KNeighborsClassifier / KNeighborsRegressor load, `mojolearn-knn-1`;
# RadiusNeighbors load, `mojolearn-radius-1`) ----

def archive_lower(points: List[UInt32]) -> String:
    """`text.lower()` where only its ASCII result matters: A-Z lowered and the
    Kelvin sign (U+212A, which Python lowers to 'k'); any other code point
    is kept (no saved name holds one, so it never matches)."""
    var result = String("")
    for point in points:  # small-loop(text): one saved name
        var p = Int(point)
        if p >= 65 and p <= 90:
            p += 32
        elif p == 8490:
            p = 107
        result += chr(p)
    return result


# `native_archive_knn_plan`: core/native_archive_knn.mojo (lane split-seams-b, moved unchanged: it reads the neighbors
# family's metric tables, which this shared reader does not import)


def native_archive_radius_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                               ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """RadiusNeighbors.load, first part (the old `host_archive_radius` up to the
    constructor's refusals, which the adapter runs on the published fields):
    meta (2), radius and p, the metric / algorithm texts, the saving class,
    the mode. ints: meta; reals: radius, p."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 2)
    var saved_radius = archive_exact(members, "radius", "<f8")
    var saved_p = archive_exact(members, "p", "<f8")
    if members[saved_radius].layout.count != 1 or members[saved_p].layout.count != 1:
        raise Error(archive_where() + " radius and p must hold one value each")
    _ = archive_text_points(members, "metric", numpy, print_mode)
    _ = archive_text_points(members, "algorithm", numpy, print_mode)
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = [archive_f64(members[saved_radius], 0), archive_f64(members[saved_p], 0)]
    return plan^


def native_archive_radius_index(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan) raises:
    """RadiusNeighbors.load, second part: the index of the saved shape, nonempty
    and finite (tested once, here). blocks: index."""
    var nf = plan.ints[0]
    var ns = plan.ints[1]
    var index = archive_exact(members, "index", "<f4")
    ref shape = members[index].layout.shape
    if len(shape) != 2 or shape[0] != ns or shape[1] != nf or ns < 1 or nf < 1:
        raise Error(archive_where() + " index has shape " + archive_shape_text(shape) + ", meta says ("
                    + String(ns) + ", " + String(nf) + ")")
    if host_finite_status(members[index].layout.payload.address, members[index].layout.count) != 0:
        raise Error(archive_where() + " index contains NaN or infinity")
    plan.blocks = [index]


# ---- ARIMA load (`mojolearn-arima-1` / `-2`) ----
# blocks: y, params, x, x0, fx, n_iter, retcode, llf, aic, bic, exog (-1 for format 1);
# ints: meta as saved, then expected k, complexity; flags: mode | ARCHIVE_ARIMA_TREND_NONE | method code << 4.
comptime ARCHIVE_ARIMA_TREND_NONE = 8


def archive_dims(a: Int, b: Int, c: Int) -> List[Int]:
    var dims = archive_dims(a, b)
    dims.append(c)
    return dims^


def _archive_series(members: List[NativeArchiveDecoded], name: String, dtype: String, want: List[Int]) raises -> Int:
    """`host_archive_series_shape`: an exact member of shape `want`, refused as
    `{path!r} {name} has shape {shape}, not {expected}`."""
    var index = archive_exact(members, name, dtype)
    ref got = members[index].layout.shape
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(rank): one member's dimensions
            same = same and got[i] == want[i]
    if not same:
        raise Error(archive_where() + " " + name + " has shape " + archive_shape_text(got) + ", not "
                    + archive_shape_text(want))
    return index


def _arima_order(values: List[Int], label: String) raises:
    """ARIMA `_as_order`'s refusal of a negative saved order entry."""
    for value in values:  # small-loop(order): one order tuple's fixed entries
        if value < 0:
            raise Error("ValueError: mojolearn ARIMA: " + label + " entries must be non-negative integers, got "
                        + archive_shape_text(values))


def native_archive_arima_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int, exog: Bool,
                              ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """ARIMA.load (the old `host_archive_arima`, in its order): the meta size and
    format checks, the constructor's validation, the trend's intercept, the
    saving class, the saved mode, then each array's shape."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 13 if exog else 12)
    var words = _archive_words_i64(members[meta])
    var p = words[0]
    var d = words[1]
    var q = words[2]
    var sp = words[3]
    var sd = words[4]
    var sq = words[5]
    var k = words[7]
    var batch = words[8]
    var n = words[9]
    var nx = words[12] if exog else 0
    if exog and nx < 1:
        raise Error(archive_where() + " is 'mojolearn-arima-2' with n_exog=" + String(nx))
    if batch < 1 or n < 1:
        # (an array of no series has no bytes, whatever its width says: the orders below would be the file's word alone)
        raise Error(archive_where() + " records " + String(batch) + " series of " + String(n) + " observations")
    if not exog and archive_has(members, "exog"):
        raise Error(archive_where() + " is 'mojolearn-arima-1' and holds an exog member")
    var trend = archive_text_points(members, "trend", numpy, print_mode)
    var method = archive_text_points(members, "method", numpy, print_mode)
    var none = archive_text_equal(trend, "none")
    var order = List[Int](capacity=3)
    order.append(p)
    order.append(d)
    order.append(q)
    var seasonal = List[Int](capacity=4)
    seasonal.append(sp)
    seasonal.append(sd)
    seasonal.append(sq)
    seasonal.append(words[6])
    _arima_order(order, "order")
    _arima_order(seasonal, "seasonal_order")
    var expected_k = 0 if d + sd else 1
    if not none:
        var lower = archive_lower(trend)
        if lower == "n" or lower == "c":
            expected_k = 1 if lower == "c" else 0
        elif lower == "t" or lower == "ct":
            raise Error("NotImplementedError: mojolearn ARIMA: trend=" + archive_repr_text("trend")
                        + " is refused. cuML has no time trend (its only switch is fit_intercept), so there is no "
                        + "reference to hold one to; a time trend is a regressor, so pass the time index as an exog "
                        + "column to fit, predict and forecast. This class carries trend=None, 'n' and 'c'; 'c' is "
                        + "cuML's fit_intercept=True")
        else:
            raise Error("NotImplementedError: mojolearn ARIMA: trend=" + archive_repr_text("trend")
                        + " is refused. This class carries None (statsmodels' rule: 'c' when d + D == 0, "
                        + "otherwise 'n'), 'n' and 'c'. A polynomial trend specification is a list of regressors: "
                        + "pass them as exog")
    var method_lower = archive_lower(method)
    var method_code = 1 if method_lower == "ml" else (2 if method_lower == "css" else (3 if method_lower == "css-ml" else 0))
    if method_code == 0:
        raise Error("ValueError: mojolearn ARIMA: unknown method " + archive_repr_text("method")
                    + "; cuML's three are ['css', 'css-ml', 'ml'] and this implementation offers 'ml'")
    if k != expected_k:
        raise Error(archive_where() + " records k=" + String(k) + ", its trend " + archive_repr_text("trend")
                    + " resolves to " + String(expected_k))
    archive_ancestry(members, ancestry, numpy, print_mode)
    var mode = archive_mode(members, numpy, print_mode)
    # Every term is nonnegative here (the order checks above, nx >= 1): an overflowing sum is -1, which no
    # saved dimension equals (it wrapped before, and could match a small file's params with huge orders).
    var complexity = archive_add(archive_add(archive_add(archive_add(archive_add(archive_add(p, q), sp), sq),
                                                         expected_k), 1), nx)
    var y = _archive_series(members, "y", "<f4", archive_dims(batch, n))
    var params = _archive_series(members, "params", "<f4", archive_dims(batch, complexity))
    var x = _archive_series(members, "x", "<f4", archive_dims(batch, complexity))
    var x0 = _archive_series(members, "x0", "<f4", archive_dims(batch, complexity))
    var fx = _archive_series(members, "fx", "<f4", archive_dims(batch))
    var n_iter = _archive_series(members, "n_iter", "<i4", archive_dims(batch))
    var retcode = _archive_series(members, "retcode", "<i4", archive_dims(batch))
    var llf = _archive_series(members, "llf", "<f8", archive_dims(batch))
    var aic = _archive_series(members, "aic", "<f8", archive_dims(batch))
    var bic = _archive_series(members, "bic", "<f8", archive_dims(batch))
    var exog_block = -1
    if exog:
        exog_block = _archive_series(members, "exog", "<f4", archive_dims(batch, n, nx))
    plan.blocks = [y, params, x, x0, fx, n_iter, retcode, llf, aic, bic, exog_block]
    words.append(expected_k)
    words.append(complexity)
    plan.ints = words^
    plan.flags = mode | (ARCHIVE_ARIMA_TREND_NONE if none else 0) | (method_code << 4)
    return plan^


def archive_listed_table(index: Int) -> String:
    """`repr(list(table))` of the adapter's lookup table `index` (filled by the
    adapter on the failure path)."""
    return archive_mark() + "L:" + String(index) + archive_mark()


# ---- spectral clustering (SpectralClustering load, `mojolearn-spectral-1`) ----
# blocks: eigenvalues, eigenvectors, diag, centroids, labels, x (-1 unless affinity 'nearest_neighbors');
# ints: meta as saved; reals: eigen_tol.

def native_archive_spectral_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                 affinities: List[String], ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """SpectralClustering.load (the old `host_archive_spectral`, in its order,
    `_validate_params` included; the affinity names are table 0)."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 8)
    var words = _archive_words_i64(members[meta])
    var clusters = words[0]
    var k = words[1]
    var neighbors = words[2]
    var starts = words[3]
    var seed = words[4]
    var seed_none = words[5] != 0
    var n = words[6]
    var nf = words[7]
    var tolerance = archive_sized(members, "eigen_tol", "<f8", 1, archive_where() + " eigen_tol must hold one value")
    var tol = archive_f64(members[tolerance], 0)
    var affinity = archive_text_points(members, "affinity", numpy, print_mode)
    if not _archive_listed(affinity, affinities):
        raise Error("mojolearn SpectralClustering: affinity=" + archive_repr_text("affinity")
                    + " is refused; it must be one of " + archive_listed_table(0)
                    + ". A callable or another kernel name builds the affinity outside every identity column.")
    if archive_text_equal(affinity, "rbf") or archive_text_equal(affinity, "precomputed_nearest_neighbors"):
        raise Error("NotImplementedError: mojolearn SpectralClustering: prediction_data with affinity="
                    + archive_repr_text("affinity") + " is refused; predict on new rows supports the "
                    + "'nearest_neighbors' and 'precomputed' affinities only, so pass one of them")
    if not tol > 0.0:
        raise Error("mojolearn SpectralClustering: eigen_tol must be positive, got "
                    + archive_repr_float(tol)
                    + "; 0 turns off the eigensolver's convergence test (1e-05 is the default)")
    if not seed_none and (seed < 0 or seed >= 4294967296):
        raise Error("mojolearn SpectralClustering: random_state must satisfy 0 <= random_state < 2**32, got "
                    + String(seed) + " (cuML's check_random_seed refuses the same range)")
    if clusters < 1:
        raise Error("mojolearn SpectralClustering: n_clusters must be at least 1")
    if starts < 1:
        raise Error("mojolearn SpectralClustering: n_init must be at least 1")
    if neighbors < 1:
        raise Error("mojolearn SpectralClustering: n_neighbors must be at least 1")
    if k < 1:
        raise Error("mojolearn SpectralClustering: n_components must be at least 1, or None to follow n_clusters")
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var values = archive_exact(members, "eigenvalues", "<f4")
    var vectors = archive_exact(members, "eigenvectors", "<f4")
    var diag = archive_exact(members, "diag", "<f4")
    var centroids = archive_exact(members, "centroids", "<f4")
    var labels = archive_exact(members, "labels", "<i4")
    ref vs = members[vectors].layout.shape
    ref cs = members[centroids].layout.shape
    if (members[values].layout.count != k or len(vs) != 2 or vs[0] != n or vs[1] != k
            or members[diag].layout.count != n or len(cs) != 2 or cs[0] != clusters or cs[1] != k
            or members[labels].layout.count != n):
        raise Error(archive_where() + " prediction data shapes do not match n_train=" + String(n) + ", n_components="
                    + String(k) + ", n_clusters=" + String(clusters))
    var x = -1
    if archive_text_equal(affinity, "nearest_neighbors"):
        x = archive_matrix(members, "x", "<f4", n, nf)
    plan.blocks = [values, vectors, diag, centroids, labels, x]
    plan.ints = words^
    plan.reals = [tol]
    return plan^


# ---- Gaussian process regressor (GaussianProcessRegressor load, `mojolearn-gp-1`) ----
# blocks: X_train, L, alpha, kinds, params, ls_len, ls; ints / reals as saved (4 / 4), then n.

def native_archive_gpr_plan(members: List[NativeArchiveDecoded]) raises -> NativeArchivePlan:
    """GaussianProcessRegressor.load, first part (the old `host_archive_gpr`,
    in its order): ints / reals (4 / 4), X_train, L and alpha, the postfix
    kernel spec and its length-scale table. The adapter then builds the saved
    kernel object (PACK, with its own refusals), and `native_archive_gpr_class`
    checks the saving class and the mode, as the old loader ordered them."""
    var plan = NativeArchivePlan()
    var ints = archive_exact(members, "ints", "<i8")
    var reals = archive_exact(members, "reals", "<f8")
    if members[ints].layout.count != 4 or members[reals].layout.count != 4:
        raise Error(archive_where() + " holds " + String(members[ints].layout.count) + " ints and "
                    + String(members[reals].layout.count) + " reals, 4 and 4 are needed")
    var words = _archive_words_i64(members[ints])
    var d = words[0]
    var n_ls = words[3]
    var x = archive_exact(members, "X_train", "<f4")
    ref xs = members[x].layout.shape
    if len(xs) != 2 or xs[1] != d or xs[0] < 1:
        raise Error(archive_where() + " X_train has shape " + archive_shape_text(xs) + ", ints say " + String(d) + " features")
    var n = xs[0]
    var factor = archive_exact(members, "L", "<f4")
    var dual = archive_exact(members, "alpha", "<f4")
    # alpha: (n,), or (n, T) of a model of several targets, whose means and deviations are then y_stats (2, T)
    ref ds = members[dual].layout.shape
    var many = len(ds) == 2 and ds[1] > 1
    if members[factor].layout.count != archive_mul(n, n) or (len(ds) != 1 and not many) or ds[0] != n:
        raise Error(archive_where() + " L or alpha does not match " + String(n) + " training rows")
    var kinds = archive_exact(members, "kinds", "<i4")
    var params = archive_exact(members, "params", "<f8")
    var lengths = archive_exact(members, "ls_len", "<i4")
    var scales = archive_exact(members, "ls", "<f8")
    var count = members[kinds].layout.count
    if count != members[params].layout.count or count != members[lengths].layout.count or count < 1:
        raise Error(archive_where() + " carries a malformed kernel spec")
    var total = 0
    for i in range(count):  # driver-loop: saved postfix kernel node metadata
        var length = archive_i32(members[lengths], i)
        if length < 0:  # (none negative and the sum n_ls: every node's scales lie inside the table)
            raise Error(archive_where() + " carries a malformed kernel spec")
        total += length
    if total != n_ls or members[scales].layout.count != max(n_ls, 1):
        raise Error(archive_where() + " length scale table does not match its node lengths")
    plan.blocks = [x, factor, dual, kinds, params, lengths, scales]
    if many:
        plan.blocks.append(archive_held(members, "y_stats", "<f8", 2 * ds[1]))
    words.append(n)
    plan.ints = words^
    plan.reals = _archive_words_f64(members[reals])
    return plan^


def native_archive_gpr_class(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, numpy: Bool,
                             print_mode: Int, ancestry: ArchiveClass) raises:
    """GaussianProcessRegressor.load, second part (after the saved kernel
    object): the saving class (with the layout check) and the saved mode."""
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)


# ---- isolation forest (IsolationForest load `mojolearn-iforest-1` / `-2`) ----
# ints: the eleven saved ints; reals: the four saved reals; blocks: x, or the five forest members.
# (native_archive_iforest_plan, host_model's reader of an IsolationForest file, had no caller left; deleted
# 2026-12-17 with host_model, audit post091a.)


def native_archive_public_iforest_plan(members: List[NativeArchiveDecoded]) raises -> NativeArchivePlan:
    """IsolationForest.load, first part (the old `host_archive_public_iforest`
    up to the constructor's checks, which the adapter runs on the published
    knobs): ints (11) and reals (4), the knob modes."""
    var plan = NativeArchivePlan()
    var ints = archive_exact(members, "ints", "<i8")
    var reals = archive_exact(members, "reals", "<f8")
    if members[ints].layout.count != 11 or members[reals].layout.count != 4:
        raise Error(archive_where() + " holds " + String(members[ints].layout.count) + " ints and "
                    + String(members[reals].layout.count) + " reals, 11 and 4 are needed")
    var words = _archive_words_i64(members[ints])
    if (words[1] < 0 or words[1] > 2 or words[4] < 0 or words[4] > 1
            or words[8] < 0 or words[8] > 1 or words[6] < 0 or words[6] > 1):
        raise Error(archive_where() + " carries an unknown knob mode")
    plan.ints = words^
    plan.reals = _archive_words_f64(members[reals])
    return plan^


def native_archive_public_iforest_tail(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, numpy: Bool,
                                       print_mode: Int, forest: Bool) raises:
    """IsolationForest.load, second part: the saved mode, then the fitted
    forest (`forest`, format 2: five flat members whose lengths agree with
    n_estimators) or the training matrix (format 1)."""
    plan.flags = archive_mode(members, numpy, print_mode)
    var trees = plan.ints[0]
    var nf = plan.ints[9]
    var resolved = plan.ints[10]
    if forest:
        if nf < 1 or resolved < 1:
            raise Error(archive_where() + " carries " + String(nf) + " features and max_samples_ " + String(resolved))
        var names: List[String] = ["tree_offsets", "node_feature", "node_threshold", "node_left", "node_right"]
        var types: List[String] = ["<i4", "<i4", "<f4", "<i4", "<i4"]
        var parts = List[Int]()
        for i in range(5):  # driver-loop: over the five fixed forest members
            var part = archive_exact(members, names[i], types[i])
            if archive_rank(members[part]) != 1:
                raise Error(archive_where() + " " + names[i] + " must be one-dimensional")
            parts.append(part)
        var total = members[parts[1]].layout.count
        if members[parts[0]].layout.count != trees + 1 or total < trees:
            raise Error(archive_where() + " tree_offsets holds " + String(members[parts[0]].layout.count) + " words for "
                        + String(trees) + " trees")
        for i in range(2, 5):  # driver-loop: over the fixed node members
            if members[parts[i]].layout.count != total:
                raise Error(archive_where() + " " + names[i] + " holds " + String(members[parts[i]].layout.count)
                            + " nodes, node_feature " + String(total))
        plan.blocks = parts^
        # lane w695b: the fit's row count (optional member fit_rows <i8 [n]; a file written before it holds none),
        # appended as ints[11] when held and at least 1
        if native_archive_field_index(members, "fit_rows") >= 0:
            var rows = archive_i64(members[archive_held(members, "fit_rows", "<i8", 1)], 0)
            if rows < 1 or rows > 2147483647:  # (estimators_samples_ draws int32 row numbers over them)
                raise Error(archive_where() + " fit_rows holds " + String(rows) + ", not a row count")
            plan.ints.append(rows)
        return
    var x = archive_exact(members, "x", "<f4")
    ref xs = members[x].layout.shape
    if len(xs) != 2 or xs[1] != nf or xs[0] < 1:
        raise Error(archive_where() + " x has shape " + archive_shape_text(xs) + ", meta says "
                    + String(nf) + " features")
    plan.blocks = [x]


def _archive_listed(points: List[UInt32], names: List[String]) -> Bool:
    var text = archive_text_string(points)
    for name in names:  # small-loop(names): a fixed name table
        if name == text:
            return True
    return False


# ---- Gaussian process classifier (GaussianProcessClassifier load, `mojolearn.gpc.v1`; lane ARCH2) ----
# blocks: kinds, kparams, ls_len, ls, then (tail) x, classes, y, L, pi, wsr, lml, n_iter, nb.
# ints: the six meta words, the node kinds (nodes), the node lengths (nodes), then (tail) n_iter and nb (n_est each).
# reals: the node parameters (nodes, float32 widened), the scale table (float32 widened), then (tail) lml (n_est)
# and, multiclass only, its mean (Array.sum's ascending binary64 reduction / n_est, as before).
comptime ARCHIVE_GPC_KINDS = 0
comptime ARCHIVE_GPC_PARAMS = 1
comptime ARCHIVE_GPC_LENGTHS = 2
comptime ARCHIVE_GPC_SCALES = 3
comptime ARCHIVE_GPC_X = 4
comptime ARCHIVE_GPC_CLASSES = 5
comptime ARCHIVE_GPC_Y = 6
comptime ARCHIVE_GPC_L = 7
comptime ARCHIVE_GPC_PI = 8
comptime ARCHIVE_GPC_WSR = 9


def native_archive_gpc_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int) raises -> NativeArchivePlan:
    """GaussianProcessClassifier.load, first part (the old `host_archive_gpc`,
    in its order): the saved mode, meta (6), the four kernel arrays, and
    their agreement (`GPArchiveKernelPlan.valid`: one parameter and one
    length per node, the lengths summing to meta's scale count). The words
    are read byte-wise from the members in place (the old plan made typed
    loads at the published Arrays' addresses; a stored member's words sit at
    the raw file offset, not aligned in general). The adapter then builds the
    saved kernel object from the plan (PACK) and calls the tail."""
    var plan = NativeArchivePlan()
    plan.flags = archive_mode(members, numpy, print_mode)
    var meta = archive_held(members, "meta", "<i8", 6)
    var kinds = archive_exact(members, "kinds", "<i4")
    var parameters = archive_exact(members, "kparams", "<f4")
    var lengths = archive_exact(members, "ls_len", "<i4")
    var scales = archive_exact(members, "ls", "<f4")
    plan.ints = _archive_words_i64(members[meta])
    var nodes = members[kinds].layout.count
    var parameter_count = members[parameters].layout.count
    var length_count = members[lengths].layout.count
    var total = 0
    for i in range(length_count):  # driver-loop: saved postfix node metadata, same validation order
        var length = archive_i32(members[lengths], i)
        if length < 0:  # (none negative and the sum meta's: every node's scales lie inside the table, checked below)
            raise Error(archive_where() + " kernel arrays disagree with each other")
        total += length
    if nodes < 1 or parameter_count != nodes or length_count != nodes or total != plan.ints[4] or members[scales].layout.count < total:
        raise Error(archive_where() + " kernel arrays disagree with each other")
    for i in range(nodes):  # driver-loop: saved postfix node kinds
        plan.ints.append(archive_i32(members[kinds], i))
    for i in range(nodes):  # driver-loop: saved postfix node lengths
        plan.ints.append(archive_i32(members[lengths], i))
    for i in range(nodes):  # driver-loop: saved postfix node parameters
        plan.reals.append(archive_f32(members[parameters], i))
    for i in range(members[scales].layout.count):  # driver-loop: the saved length-scale table
        plan.reals.append(archive_f32(members[scales], i))
    plan.blocks = [kinds, parameters, lengths, scales]
    return plan^


def _archive_gpc_rows(members: List[NativeArchiveDecoded], name: String, dtype: String, count: Int,
                      width: Int) raises -> Int:
    """`host_archive_gpc_rows`: a (count, width) block, or a (count,) vector
    when width is 0, refused as `{path!r} {name} has shape {shape}`."""
    var want = archive_dims(count)
    if width != 0:
        want.append(width)
    var index = archive_exact(members, name, dtype)
    ref got = members[index].layout.shape
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(rank): one member's dimensions
            same = same and got[i] == want[i]
    if not same:
        raise Error(archive_where() + " " + name + " has shape " + archive_shape_text(got))
    return index


def native_archive_gpc_tail(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, numpy: Bool,
                            print_mode: Int, ancestry: ArchiveClass) raises:
    """GaussianProcessClassifier.load, second part (after the saved kernel
    object): max_iter_predict, the saving class (with the layout check), x
    against meta, the classes and the binary-fit count, then the seven
    per-fit blocks with their shapes, and the per-fit scalars."""
    var n_train = plan.ints[0]
    var n_features = plan.ints[1]
    var n_est = plan.ints[2]
    var max_iter = plan.ints[3]
    var n_classes = plan.ints[5]
    if max_iter < 1:
        raise Error("mojolearn GaussianProcessClassifier: max_iter_predict must be at least 1, got " + String(max_iter))
    archive_ancestry(members, ancestry, numpy, print_mode)
    var x = archive_exact(members, "x", "<f4")
    ref xs = members[x].layout.shape
    if len(xs) != 2 or xs[0] != n_train or xs[1] != n_features:
        raise Error(archive_where() + " x has shape " + archive_shape_text(xs) + ", meta says ("
                    + String(n_train) + ", " + String(n_features) + ")")
    var classes = native_archive_field_index(members, "classes")
    if classes < 0:
        raise Error(archive_where() + " has no classes member")
    var count = archive_class_count(members, classes, numpy)
    var want = 1 if n_classes == 2 else n_classes
    if count != n_classes or n_classes < 2 or n_est != want:
        raise Error(archive_where() + " holds " + String(count) + " classes and " + String(n_est)
                    + " binary fits for n_classes " + String(n_classes))
    var n = n_train
    var ys = _archive_gpc_rows(members, "y", "<f4", n_est, n)
    var factors = _archive_gpc_rows(members, "L", "<f4", n_est, archive_mul(n, n))
    var pis = _archive_gpc_rows(members, "pi", "<f4", n_est, n)
    var wsrs = _archive_gpc_rows(members, "wsr", "<f4", n_est, n)
    var likelihoods = _archive_gpc_rows(members, "lml", "<f8", n_est, 0)
    var iterations = _archive_gpc_rows(members, "n_iter", "<i8", n_est, 0)
    var panels = _archive_gpc_rows(members, "nb", "<i8", n_est, 0)
    for i in range(n_est):  # driver-loop: saved per-class Laplace scalars
        plan.ints.append(archive_i64(members[iterations], i))
    for i in range(n_est):  # driver-loop: saved per-class Laplace scalars
        plan.ints.append(archive_i64(members[panels], i))
    var lml = List[Float64](capacity=n_est)
    for i in range(n_est):  # driver-loop: saved per-class Laplace scalars
        lml.append(archive_f64(members[likelihoods], i))
        plan.reals.append(lml[i])
    if n_classes != 2:
        # Array.sum's ascending binary64 reduction over the saved values (as the old loader summed the
        # published Array), over an owned aligned copy of the n_est words.
        plan.reals.append(host_archive_mean_f64(Int(lml.unsafe_ptr()), n_est))
        _ = lml^
    plan.blocks.append(x)
    plan.blocks.append(classes)
    plan.blocks.append(ys)
    plan.blocks.append(factors)
    plan.blocks.append(pis)
    plan.blocks.append(wsrs)


# ---- UMAP load (`mojolearn-umap-2`, which loads `-1` too; lane ARCH2, graph members audit w530-t16a) ----
# blocks: training, embedding. ints: the seven meta words, then the metric code and the config's n_epochs (0 when
# automatic). reals: the six saved controls (float32 widened), then extras' four words as read (code, p, a, b; the
# defaults -1, 2, 0, 0 without the member), then the validated p, a, b. flags: the saved mode (ARCHIVE_MODE_*) and
# the ARCHIVE_UMAP_* bits.
comptime ARCHIVE_UMAP_HAVE_A = 4
comptime ARCHIVE_UMAP_HAVE_B = 8
comptime ARCHIVE_UMAP_MINKOWSKI_KWDS = 16
comptime ARCHIVE_UMAP_INIT_ARRAY = 32     # the saved init is 'array', published as 'spectral'
comptime ARCHIVE_UMAP_TRAINING = 0
comptime ARCHIVE_UMAP_EMBEDDING = 1
# audit w530-t16a (`mojolearn-umap-2`): the optional graph members' slots of `blocks` (-1 when absent)
comptime ARCHIVE_UMAP_GRAPH = 2
comptime ARCHIVE_UMAP_GRAPH_TARGET = 3
comptime ARCHIVE_UMAP_GRAPH_INDPTR = 4
comptime ARCHIVE_UMAP_GRAPH_INDICES = 5
comptime ARCHIVE_UMAP_GRAPH_DATA = 6


def _archive_umap_repr(value: Float64) -> String:
    return archive_repr_float(value)


def native_archive_umap_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                             metric_names: List[String], metric_codes: List[Int],
                             ancestry: ArchiveClass, version: Int) raises -> NativeArchivePlan:
    """UMAP.load (the old `host_archive_umap`, in its order and words): the
    vector sizes, the init / extras / metric reads, `int(extras[0])`, the
    constructor's validation of the saved controls (`UMAP._parameters`, then
    `_extras`; the metric names are the connected table, refusal table 0),
    the saving class, the saved mode, the config round trip, then the
    training and embedding shapes; then (`version` 2, `mojolearn-umap-2`) the
    optional graph members' shapes."""
    var plan = NativeArchivePlan()
    var meta = archive_exact(members, "meta", "<i8")
    var controls = archive_exact(members, "controls", "<f4")
    if members[meta].layout.count != 7 or members[controls].layout.count != 6:
        raise Error(archive_where() + " holds " + String(members[meta].layout.count) + " meta and "
                    + String(members[controls].layout.count) + " control fields; 7 and 6 are needed")
    var words = _archive_words_i64(members[meta])
    var neighbors = words[0]
    var components = words[1]
    var epochs = words[2]
    var seed = words[3]
    var negatives = words[4]
    var automatic_epochs = words[5] != 0
    var saved = List[Float64](capacity=6)
    for i in range(6):  # small-loop(controls): the six saved float32 controls
        saved.append(archive_f32(members[controls], i))
    var initialization = archive_text_points(members, "init", numpy, print_mode)
    var extras_code = Float64(-1.0)
    var power_saved = Float64(2.0)
    var a_saved = Float64(0.0)
    var b_saved = Float64(0.0)
    var extras = native_archive_field_index(members, "extras")
    if extras >= 0:
        extras = archive_exact(members, "extras", "<f8")
        if members[extras].layout.count != 4:
            raise Error(archive_where() + " holds " + String(members[extras].layout.count) + " extras; 4 are needed")
        extras_code = archive_f64(members[extras], 0)
        power_saved = archive_f64(members[extras], 1)
        a_saved = archive_f64(members[extras], 2)
        b_saved = archive_f64(members[extras], 3)
    var metric = archive_text_points(members, "metric", numpy, print_mode)
    # int(extras[0]), as the loader's constructor arguments evaluated it.
    if extras_code != extras_code:
        raise Error("ValueError: cannot convert float NaN to integer")
    if not isfinite(extras_code):
        raise Error("OverflowError: cannot convert float infinity to integer")
    # int() truncates toward zero; the truncated value compared with small codes needs no Int conversion.
    var saved_code = trunc(extras_code)
    var minkowski_kwds = saved_code == 9.0
    var init_array = archive_text_equal(initialization, "array")
    var have_a = a_saved > 0
    var have_b = b_saved > 0
    # The constructor's validation (`UMAP._parameters`, then `_extras`).
    _ = _umap_whole(neighbors, "n_neighbors", 2, ARCHIVE_INT_MAX)
    _ = _umap_whole(components, "n_components", 1, 32)
    var config_epochs = 0 if automatic_epochs else _umap_whole(epochs, "n_epochs", 1, ARCHIVE_INT_MAX)
    _ = _umap_whole(seed, "random_state", 0, ARCHIVE_INT_MAX)
    var min_dist = _umap_real(saved[0], "min_dist")
    var spread = _umap_real(saved[1], "spread")
    var mix = _umap_real(saved[2], "set_op_mix_ratio")
    var connectivity = _umap_real(saved[3], "local_connectivity")
    var rate = _umap_real(saved[4], "learning_rate")
    var repulsion = _umap_real(saved[5], "repulsion_strength")
    _ = _umap_whole(negatives, "negative_sample_rate", 0, 2147483647)
    if rate <= 0:
        raise Error("ValueError: UMAP learning_rate must be positive")
    if repulsion < 0:
        raise Error("ValueError: UMAP repulsion_strength must be nonnegative")
    if not (min_dist >= 0 and min_dist <= spread) or spread <= 0:
        raise Error("ValueError: UMAP requires 0 <= min_dist <= spread and spread > 0")
    if not (mix >= 0 and mix <= 1):
        raise Error("ValueError: UMAP set_op_mix_ratio must be in [0, 1]")
    if connectivity < 0:
        raise Error("ValueError: UMAP local_connectivity must be >= 0")
    var code = archive_table_code(metric, metric_names, metric_codes)
    if code < 0 and not _archive_listed(metric, metric_names):
        raise Error("ValueError: UMAP metric=" + archive_repr_text("metric") + " is not supported; the kNN computes "
                    + archive_sorted_table(0) + " (a callable, and every other name, is refused by name)")
    var power = Float64(2.0)
    if code == 9:
        power = _umap_real(power_saved if minkowski_kwds else Float64(2.0), "metric_kwds['p']")
        if not power > 0:
            raise Error("ValueError: UMAP minkowski p must be positive")
    elif minkowski_kwds:
        raise Error("ValueError: UMAP metric_kwds ['p'] are not used by metric=" + archive_repr_text("metric"))
    if have_a != have_b:
        raise Error("ValueError: UMAP a and b must be given together")
    var a = Float64(0.0)
    var b = Float64(0.0)
    if have_a:
        a = _umap_real(a_saved, "a")
        b = _umap_real(b_saved, "b")
        if not (a > 0 and b > 0):
            raise Error("ValueError: UMAP a and b must be positive")
    # 'multi_component' last, as the constructor's chain (bindings/umap_parameters_native_door.mojo
    # `umap_extras_fields`): a model saved with it loads; the three released names test what they did.
    if (not init_array and not archive_text_equal(initialization, "spectral")
            and not archive_text_equal(initialization, "random") and not archive_text_equal(initialization, "pca")
            and not archive_text_equal(initialization, "multi_component")):
        raise Error("ValueError: UMAP init=" + archive_repr_text("init")
                    + " must be 'spectral', 'multi_component', 'random', 'pca' or an array")
    archive_ancestry(members, ancestry, numpy, print_mode)
    var mode = archive_mode(members, numpy, print_mode)
    # The config round trip: (neighbors, components, n_epochs, the six controls, seed, negatives, code, p, a, b)
    # validated against the same fields as saved (Python's tuple equality, element by element).
    var same = (config_epochs == epochs and min_dist == saved[0] and spread == saved[1] and mix == saved[2]
                and connectivity == saved[3] and rate == saved[4] and repulsion == saved[5]
                and Float64(code) == saved_code and power == power_saved and a == a_saved and b == b_saved)
    if not same:
        var head = "(" + String(neighbors) + ", " + String(components) + ", "
        var saved_text = (head + String(epochs) + ", " + _archive_umap_repr(saved[0]) + ", " + _archive_umap_repr(saved[1])
                          + ", " + _archive_umap_repr(saved[2]) + ", " + _archive_umap_repr(saved[3]) + ", " + String(seed)
                          + ", " + _archive_umap_repr(saved[4]) + ", " + _archive_umap_repr(saved[5]) + ", "
                          + String(negatives) + ", " + archive_repr_int_of(extras_code) + ", "
                          + _archive_umap_repr(power_saved) + ", " + _archive_umap_repr(a_saved) + ", "
                          + _archive_umap_repr(b_saved) + ")")
        var config_text = (head + String(config_epochs) + ", " + _archive_umap_repr(min_dist) + ", "
                           + _archive_umap_repr(spread) + ", " + _archive_umap_repr(mix) + ", "
                           + _archive_umap_repr(connectivity) + ", " + String(seed) + ", " + _archive_umap_repr(rate)
                           + ", " + _archive_umap_repr(repulsion) + ", " + String(negatives) + ", " + String(code)
                           + ", " + _archive_umap_repr(power) + ", " + _archive_umap_repr(a) + ", "
                           + _archive_umap_repr(b) + ")")
        raise Error(archive_where() + " controls " + saved_text + " do not survive validation as " + config_text)
    var training = archive_exact(members, "training", "<f4")
    var embedding = archive_exact(members, "embedding", "<f4")
    ref ts = members[training].layout.shape
    ref es = members[embedding].layout.shape
    if len(ts) != 2 or len(es) != 2 or es[0] != ts[0] or es[1] != components:
        raise Error(archive_where() + " training " + archive_shape_text(ts) + " and embedding "
                    + archive_shape_text(es) + " do not agree with n_components=" + String(components))
    plan.blocks = [training, embedding]
    # audit w530-t16a (`mojolearn-umap-2`): blocks 2 .. 6, the optional graph members, -1 when absent (a `-1` file
    # holds none): `graph` <f8 (5) THE GRAPH RECORD with `graph_target` <f4 (n, dims) when its kind (word 1) is not 0,
    # or a supplied graph's `graph_indptr` <i8 (n + 1), `graph_indices` <i4 and `graph_data` <f4 (indptr[n] each)
    var n_rows = ts[0]
    var graph_names: List[String] = ["graph", "graph_target", "graph_indptr", "graph_indices", "graph_data"]
    var graph_dtypes: List[String] = ["<f8", "<f4", "<i8", "<i4", "<f4"]
    for i in range(len(graph_names)):  # small-loop(five): the optional graph members
        if version < 2 or not archive_has(members, graph_names[i]):
            plan.blocks.append(-1)
        else:
            plan.blocks.append(archive_exact(members, graph_names[i], graph_dtypes[i]))
    var gb = plan.blocks.copy()  # seven member indices, read below while `plan` is still being filled
    if gb[ARCHIVE_UMAP_GRAPH] >= 0:
        ref record = members[gb[ARCHIVE_UMAP_GRAPH]]
        if archive_rank(record) != 1 or record.layout.count != 5 or gb[ARCHIVE_UMAP_GRAPH_INDPTR] >= 0:
            raise Error(archive_where() + " graph holds " + String(record.layout.count)
                        + " words beside a supplied graph's; 5 alone are needed")
        var kind = archive_f64(record, 1)
        var dims = 1 if kind == 1.0 else Int(archive_f64(record, 2))
        if kind != 0.0 and kind != 1.0 and kind != 2.0:
            raise Error(archive_where() + " graph's target kind is " + String(kind) + "; 0, 1 or 2 are read")
        if (kind == 0.0) != (gb[ARCHIVE_UMAP_GRAPH_TARGET] < 0):
            raise Error(archive_where() + " graph_target is held exactly when the graph's target kind is not 0")
        if kind != 0.0:
            ref held = members[gb[ARCHIVE_UMAP_GRAPH_TARGET]].layout.shape
            if len(held) != 2 or held[0] != n_rows or held[1] != dims:
                raise Error(archive_where() + " graph_target has shape " + archive_shape_text(held) + ", "
                            + String(n_rows) + " x " + String(dims) + " are needed")
    elif gb[ARCHIVE_UMAP_GRAPH_TARGET] >= 0:
        raise Error(archive_where() + " graph_target is held without its graph")
    var csr_held = ((1 if gb[ARCHIVE_UMAP_GRAPH_INDPTR] >= 0 else 0) + (1 if gb[ARCHIVE_UMAP_GRAPH_INDICES] >= 0 else 0)
                    + (1 if gb[ARCHIVE_UMAP_GRAPH_DATA] >= 0 else 0))
    if csr_held != 0:
        if csr_held != 3:
            raise Error(archive_where() + " holds " + String(csr_held) + " of graph_'s three members")
        ref indptr = members[gb[ARCHIVE_UMAP_GRAPH_INDPTR]]
        if archive_rank(indptr) != 1 or indptr.layout.count != n_rows + 1:
            raise Error(archive_where() + " graph_indptr holds " + String(indptr.layout.count) + " values, "
                        + String(n_rows + 1) + " are needed")
        var nnz = archive_i64(indptr, n_rows)
        if archive_i64(indptr, 0) != 0 or nnz < 0:
            raise Error(archive_where() + " graph_indptr does not run from 0 to an edge count")
        if (members[gb[ARCHIVE_UMAP_GRAPH_INDICES]].layout.count != nnz
                or members[gb[ARCHIVE_UMAP_GRAPH_DATA]].layout.count != nnz):
            raise Error(archive_where() + " graph_indices and graph_data hold other than graph_indptr's "
                        + String(nnz) + " edges")
    words.append(code)
    words.append(config_epochs)
    plan.ints = words^
    plan.reals = saved^
    plan.reals.append(extras_code)
    plan.reals.append(power_saved)
    plan.reals.append(a_saved)
    plan.reals.append(b_saved)
    plan.reals.append(power)
    plan.reals.append(a)
    plan.reals.append(b)
    plan.flags = (mode | (ARCHIVE_UMAP_HAVE_A if have_a else 0) | (ARCHIVE_UMAP_HAVE_B if have_b else 0)
                  | (ARCHIVE_UMAP_MINKOWSKI_KWDS if minkowski_kwds else 0) | (ARCHIVE_UMAP_INIT_ARRAY if init_array else 0))
    return plan^


# ---- SVC / SVR load (`mojolearn-svc-1` / `mojolearn-svr-1`; lane ARCH2) ----
# ints: the saved meta words, then (tail) the variable segments whose starts the ARCHIVE_SVM_AT_* slots of `blocks`
# hold. reals: the saved hyper words, then coef0 (SVC poly / sigmoid) or degree, coef0 (SVR), then the tail's
# segments. blocks: the ARCHIVE_SVM_* member slots (-1 when absent) and the segment starts.
comptime ARCHIVE_SVM_POLY = 4            # flags: the kernel reads coef0 (and SVR's degree) from the file
comptime ARCHIVE_SVM_OVO = 8             # a multiclass SVC file (pair machines)
comptime ARCHIVE_SVM_BREAK_TIES = 16     # the saved break_ties word is nonzero
comptime ARCHIVE_SVM_OVR = 32            # the saved decision shape is not 'ovo'
comptime ARCHIVE_SVM_DUAL = 0            # blocks: binary members
comptime ARCHIVE_SVM_VECTORS = 1
comptime ARCHIVE_SVM_SUPPORT = 2
comptime ARCHIVE_SVM_INTERCEPT = 3
comptime ARCHIVE_SVM_CLASSES = 4
comptime ARCHIVE_SVM_PROB = 5            # prob_ab (SVC; -1 without)
comptime ARCHIVE_SVM_PAIR_B = 6          # the pair members (multiclass SVC)
comptime ARCHIVE_SVM_PAIR_SUPPORT = 7
comptime ARCHIVE_SVM_PAIR_DUAL = 8
comptime ARCHIVE_SVM_PAIR_SV = 9
comptime ARCHIVE_SVM_AT_PROB = 10        # reals: prob_ab's words
comptime ARCHIVE_SVM_AT_LABELS = 11      # reals: the two solver labels (binary SVC)
comptime ARCHIVE_SVM_AT_PAIRS = 12       # ints: per pair, its row count and iteration count
comptime ARCHIVE_SVM_AT_BIAS = 13        # reals: per pair, its saved bias (float32 widened, as the old loader read it)
comptime ARCHIVE_SVM_AT_LAYOUT = 14      # words: support_ (n_SV), n_support_ (k), dual_coef_ ((k - 1) * n_SV float32 bits)
comptime ARCHIVE_SVM_N_SV = 15
comptime ARCHIVE_SVM_TOTAL = 16          # the pair machines' total row count
comptime ARCHIVE_SVM_K = 17              # the class count (multiclass SVC)
comptime ARCHIVE_SVM_CLASSES_MISSING = "KeyError:classes"   # the mark of `arrays["classes"]`'s KeyError


def native_archive_svm_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                            classifier: Bool) raises -> NativeArchivePlan:
    """SVC.load / SVR.load, first part (the old `host_archive_svm`, in its
    order and words): meta (6 / 5) and hyper (4 / 5), the gamma and kernel
    texts, and for kernel 'poly' / 'sigmoid' the saved coef0 (SVC) or degree
    and coef0 (SVR). The adapter then converts gamma / degree to their
    Python values (`float()` / `int()`, with their own refusals, as before)."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 6 if classifier else 5)
    var hyper = archive_held(members, "hyper", "<f8", 4 if classifier else 5)
    _ = archive_text_points(members, "gamma", numpy, print_mode)
    var kernel = archive_text(members, "kernel", numpy, print_mode)
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = _archive_words_f64(members[hyper])
    if kernel == "poly" or kernel == "sigmoid":
        plan.flags = ARCHIVE_SVM_POLY
        if classifier:
            var saved = archive_exact(members, "coef0", "<f8")
            if members[saved].layout.count != 1:
                raise Error(archive_where() + " coef0 must hold one float64")
            plan.reals.append(archive_f64(members[saved], 0))
        else:
            var saved = archive_exact(members, "kernel_params", "<f8")
            if members[saved].layout.count != 2:
                raise Error(archive_where() + " kernel_params must hold degree and coef0")
            plan.reals.append(archive_f64(members[saved], 0))
            plan.reals.append(archive_f64(members[saved], 1))
    plan.blocks = List[Int](length=18, fill=-1)
    return plan^


def native_archive_svm_class(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, numpy: Bool,
                             print_mode: Int, ancestry: ArchiveClass) raises:
    """SVC.load / SVR.load, second part (after the constructor values): the
    saving class (with the layout check) and the saved mode."""
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags |= archive_mode(members, numpy, print_mode)


def _archive_svm_support_check(member: NativeArchiveDecoded, count: Int, columns: Int) raises:
    """`_svm_impl._check_support_bounds`: a saved kernel='precomputed' support
    index must name one of the model's `columns` training columns; the first
    one outside is named (`host_archive_support_check`, moved)."""
    for i in range(count):  # driver-loop: load-time validation of the saved support indices
        var row = archive_i32(member, i)
        if row < 0 or row >= columns:
            raise Error(archive_where() + " kernel='precomputed' support index " + String(row)
                        + " is outside the model's " + String(columns) + " columns")


def _archive_svm_block(offset: Int, count: Int, size: Int) raises:
    """`host_archive_slice_words`'s bound: a pair's block inside its member."""
    if offset < 0 or count < 0 or offset > size or count > size - offset:
        raise Error("saved model block lies outside its archive array")


def native_archive_svm_tail(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, numpy: Bool,
                            print_mode: Int, classifier: Bool, precomputed: Bool) raises:
    """SVC.load / SVR.load, last part (after the constructor's
    `_validate_params`, which the adapter runs on the published values, as
    before): SVC's calibration pairs, then either the multiclass pair
    machines (`SVC._load_ovo` with `_set_ovo`'s one-vs-one layout) or the
    binary model's arrays, the labels and the two classes. `precomputed` is
    the validated kernel name `_hp_kernel == 'precomputed'` (the pair path's
    test); the binary path tests the saved kernel text, as before."""
    var nf = plan.ints[0]
    var n = plan.ints[1]
    if classifier:
        var prob = native_archive_field_index(members, "prob_ab")
        if prob >= 0:
            prob = archive_exact(members, "prob_ab", "<f8")
            if archive_rank(members[prob]) != 1:
                raise Error(archive_where() + " prob_ab must be a vector")
            plan.blocks[ARCHIVE_SVM_PROB] = prob
            plan.blocks[ARCHIVE_SVM_AT_PROB] = len(plan.reals)
            for i in range(members[prob].layout.count):  # driver-loop: saved per-pair calibration coefficients
                plan.reals.append(archive_f64(members[prob], i))
        if archive_has(members, "pair_meta"):
            _archive_svm_ovo(members, plan, numpy, print_mode, nf, precomputed)
            return
    var dual = archive_matrix(members, "dual_coef", "<f4", 1, n)
    var vectors = archive_matrix(members, "support_vectors", "<f4", n, nf)
    var support = archive_exact(members, "support", "<i4")
    if archive_rank(members[support]) != 1 or members[support].layout.count != n:
        raise Error(archive_where() + " support does not match n_support_")
    if archive_text(members, "kernel", numpy, print_mode) == "precomputed":
        _archive_svm_support_check(members[support], n, nf)
    var intercept = archive_exact(members, "intercept", "<f4")
    if archive_rank(members[intercept]) != 1 or members[intercept].layout.count != 1:
        raise Error(archive_where() + " intercept must hold one float32")
    if classifier:
        var labels = archive_exact(members, "labels", "<f8")
        if members[labels].layout.count != 2:
            raise Error(archive_where() + " labels must hold the two solver labels")
        plan.blocks[ARCHIVE_SVM_AT_LABELS] = len(plan.reals)
        plan.reals.append(archive_f64(members[labels], 0))
        plan.reals.append(archive_f64(members[labels], 1))
        var classes = native_archive_field_index(members, "classes")
        if classes < 0:
            raise Error(archive_mark() + ARCHIVE_SVM_CLASSES_MISSING + archive_mark())
        if archive_class_count(members, classes, numpy) != 2:
            raise Error(archive_where() + " must carry exactly two classes")
        plan.blocks[ARCHIVE_SVM_CLASSES] = classes
    plan.blocks[ARCHIVE_SVM_DUAL] = dual
    plan.blocks[ARCHIVE_SVM_VECTORS] = vectors
    plan.blocks[ARCHIVE_SVM_SUPPORT] = support
    plan.blocks[ARCHIVE_SVM_INTERCEPT] = intercept


def _archive_svm_ovo(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, numpy: Bool, print_mode: Int,
                     features: Int, precomputed: Bool) raises:
    """`SVC._load_ovo` (the old `host_archive_svm_ovo`, in its order and
    words): the classes, pair_meta for k (k - 1) / 2 pairs, the pair members
    and their sizes (the totals wrap as the old Int arithmetic did; every
    block read is bounded separately), each pair's classes, row count and
    int32 iteration count, the decision shape and break_ties, then
    `_set_ovo`'s layout (`host_archive_svc_layout`, moved): the support rows'
    bound, class-major support_, n_support_ and dual_coef_, as 32-bit words in
    `plan.words`. Words are read byte-wise in place; dual_coef_ keeps the
    saved float32 bits (negated)."""
    var classes = native_archive_field_index(members, "classes")
    if classes < 0:
        raise Error(archive_mark() + ARCHIVE_SVM_CLASSES_MISSING + archive_mark())
    var k = archive_class_count(members, classes, numpy)
    var pair_count = archive_mul(k, k - 1) // 2
    var meta = archive_exact(members, "pair_meta", "<i8")
    if k < 3 or members[meta].layout.count != archive_mul(4, pair_count):
        raise Error(archive_where() + " pair_meta does not hold " + String(pair_count) + " pairs")
    var bias = archive_exact(members, "pair_b", "<f4")
    var support = archive_exact(members, "pair_support", "<i4")
    var support_count = members[support].layout.count
    if precomputed:
        _archive_svm_support_check(members[support], support_count, features)
    var dual = archive_exact(members, "pair_dual", "<f4")
    var vectors = archive_exact(members, "pair_sv", "<f4")
    var total = 0
    for q in range(pair_count):  # driver-loop: saved one-vs-one class machines
        total += archive_i64(members[meta], 4 * q + 2)
    if (members[bias].layout.count != pair_count or support_count != total or members[dual].layout.count != total
            or members[vectors].layout.count != archive_mul(total, features)):
        raise Error(archive_where() + " pair arrays do not match pair_meta")
    plan.blocks[ARCHIVE_SVM_AT_PAIRS] = len(plan.ints)
    plan.blocks[ARCHIVE_SVM_AT_BIAS] = len(plan.reals)
    var offset = 0
    var q = 0
    for i in range(k):  # driver-loop: saved one-vs-one class machines
        for j in range(i + 1, k):  # driver-loop: saved one-vs-one class machines
            var pi = archive_i64(members[meta], 4 * q)
            var pj = archive_i64(members[meta], 4 * q + 1)
            var rows = archive_i64(members[meta], 4 * q + 2)
            var iterations = archive_i64(members[meta], 4 * q + 3)
            if pi != i or pj != j:
                raise Error(archive_where() + " pair " + String(q) + " is (" + String(pi) + ", " + String(pj)
                            + "), not (" + String(i) + ", " + String(j) + ")")
            if rows < 0 or rows > total - offset:
                raise Error(archive_where() + " pair arrays do not match pair_meta")
            if iterations < -2147483648 or iterations > 2147483647:
                raise Error("OverflowError: saved SVC pair iteration count does not fit int32")
            # The old per-pair copies' bounds (dual, vectors, support), each against its own member.
            _archive_svm_block(offset, rows, members[dual].layout.count)
            _archive_svm_block(archive_mul(offset, features), archive_mul(rows, features), members[vectors].layout.count)
            _archive_svm_block(offset, rows, support_count)
            plan.ints.append(rows)
            plan.ints.append(iterations)
            plan.reals.append(archive_f32(members[bias], q))
            offset += rows
            q += 1
    var shape = archive_text(members, "shape", numpy, print_mode)
    var ties = archive_exact(members, "break_ties", "<i8")
    if members[ties].layout.count < 1:
        raise Error(archive_where() + " break_ties holds no value")
    if shape != "ovo":
        plan.flags |= ARCHIVE_SVM_OVR
    if archive_i64(members[ties], 0) != 0:
        plan.flags |= ARCHIVE_SVM_BREAK_TIES
    # `_set_ovo`: the layout `fit` builds: every support row once, class-major and ascending within its class. The rows
    # are the file's numbers (training row ids, up to int32), so the tables are kept over the DISTINCT rows, which the
    # members hold, never over the greatest one.
    var support_rows = List[Int](capacity=total)
    for e in range(total):  # driver-loop: load-time read of the saved support rows
        var r = archive_i32(members[support], e)
        if r < 0:
            raise Error("saved precomputed support index is outside the model columns")
        support_rows.append(r)
    var distinct = support_rows.copy()
    sort(distinct)
    var bound = 0
    for e in range(total):  # driver-loop: the sorted rows, each kept once
        if bound == 0 or distinct[e] != distinct[bound - 1]:
            distinct[bound] = distinct[e]
            bound += 1
    for e in range(total):  # driver-loop: each support row as its place among the distinct ones (a binary search)
        var low = 0
        var high = bound - 1
        while low < high:  # small-loop(one binary search)
            var middle = (low + high) // 2
            if distinct[middle] < support_rows[e]:
                low = middle + 1
            else:
                high = middle
        support_rows[e] = low
    var side_of = List[Int](length=max(1, bound), fill=0)  # every distinct row is written below
    offset = 0
    q = 0
    var at = plan.blocks[ARCHIVE_SVM_AT_PAIRS]
    for i in range(k):  # driver-loop: saved one-vs-one class machines
        for j in range(i + 1, k):  # driver-loop: saved one-vs-one class machines
            var m = plan.ints[at + 2 * q]
            for e in range(m):  # driver-loop: load-time layout of one saved pair's support rows
                side_of[support_rows[offset + e]] = i if archive_f32(members[dual], offset + e) < 0.0 else j
            offset += m
            q += 1
    var counts = List[Int](length=k, fill=0)
    for r in range(bound):  # driver-loop: load-time count of each class's support rows
        counts[side_of[r]] += 1
    var next_of = List[Int](length=k, fill=0)
    for c in range(1, k):  # small-loop(classes): where each class's support rows begin
        next_of[c] = next_of[c - 1] + counts[c - 1]
    var column_of = List[Int](length=max(1, bound), fill=0)
    var n_sv = bound
    # The layout straight into `plan.words` (R1-SAVE): support_ (n_SV), n_support_ (k), dual_coef_ ((k - 1) n_SV
    # float32 bits), each a 32-bit word as the old door's scratch arrays held them; no Int lists beside it.
    plan.words = List[UInt32](length=n_sv, fill=UInt32(0))
    for r in range(bound):  # driver-loop: load-time layout, rows ascending within their class
        var column = next_of[side_of[r]]
        next_of[side_of[r]] = column + 1
        column_of[r] = column
        plan.words[column] = UInt32(distinct[r])   # a saved int32 row >= 0: it fits
    for c in range(k):  # small-loop(classes): n_support_ after support_
        plan.words.append(UInt32(counts[c]))
    var at_cells = len(plan.words)
    plan.words.resize(at_cells + (k - 1) * n_sv, UInt32(0))   # dual_coef_ float32 bits; +0.0 where no pair writes
    offset = 0
    q = 0
    for i in range(k):  # driver-loop: saved one-vs-one class machines
        for j in range(i + 1, k):  # driver-loop: saved one-vs-one class machines
            var m = plan.ints[at + 2 * q]
            for e in range(m):  # driver-loop: load-time layout of one saved pair's dual coefficients
                var word = UInt32(archive_data_word(members[dual].layout.payload, 4 * archive_physical(members[dual], offset + e), 4))
                var row = (j - 1) if bitcast[DType.float32](word) < Float32(0.0) else i
                # `-d`: the sign bit flipped, every other bit kept (NaN payloads included).
                plan.words[at_cells + row * n_sv + column_of[support_rows[offset + e]]] = word ^ UInt32(0x80000000)
            offset += m
            q += 1
    plan.blocks[ARCHIVE_SVM_AT_LAYOUT] = 0   # `plan.words` from its first word
    plan.flags |= ARCHIVE_SVM_OVO
    plan.blocks[ARCHIVE_SVM_N_SV] = n_sv
    plan.blocks[ARCHIVE_SVM_TOTAL] = total
    plan.blocks[ARCHIVE_SVM_K] = k
    plan.blocks[ARCHIVE_SVM_CLASSES] = classes
    plan.blocks[ARCHIVE_SVM_PAIR_B] = bias
    plan.blocks[ARCHIVE_SVM_PAIR_SUPPORT] = support
    plan.blocks[ARCHIVE_SVM_PAIR_DUAL] = dual
    plan.blocks[ARCHIVE_SVM_PAIR_SV] = vectors


# ---- the last five formats (lane IVF, wave 6): Embedding, ExponentialSmoothing, IVFIndex, the x_ann indexes,
# HDBSCAN. Each moved from its old builder in bindings/host_archive_native_door.mojo (file:line at d3d5ebf6e1)
# with its refusals in their order and words; every count, product and offset is checked before a read.

# Embedding load (`mojolearn-embedding-1`, old `host_archive_embedding` :428-464).
# blocks: weight; ints: num_embeddings, embedding_dim, padding_idx as published (-1: None); texts: none.

def native_archive_embedding_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                  ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """meta (3, one dimension), its bounds, the plan word, weight (v, d), then the saving class and the mode
    (the old `host_archive_object` / `host_archive_mode` came after the weight was read)."""
    var plan = NativeArchivePlan()
    var meta = archive_count(members, "meta", "<i8", 3, True)
    var v = archive_i64(members[meta], 0)
    var d = archive_i64(members[meta], 1)
    var pad = archive_i64(members[meta], 2)
    if v < 1 or d < 1:
        raise Error("Embedding dimensions must be positive")
    if pad != -1 and (pad < -v or pad >= v):
        raise Error("Embedding padding_idx is outside the vocabulary")
    var word = archive_text_points(members, "plan", numpy, print_mode)
    if not archive_text_equal(word, "auto") and not archive_text_equal(word, "scan") and not archive_text_equal(word, "sort"):
        raise Error("Embedding plan must be auto, scan or sort")
    var weight = archive_shape_saved(members, "weight", "<f4", archive_dims(v, d))
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    plan.blocks = [weight]
    plan.ints = [v, d, -1 if pad == -1 else (v + pad if pad < 0 else pad)]
    return plan^


# ExponentialSmoothing load (`mojolearn-holtwinters-1`, old `host_archive_holtwinters` :816-880).
# blocks: components, sse, alpha, beta, gamma, n_iter, criterion; ints: n, ts_num, seasonal_periods,
# start_periods, rows (n - seasonal_periods), components length, then ARCHIVE_HW_INITIALIZATION when an
# `initialization_method` member is saved (else 0: the old default 'heuristic'); reals: eps.
comptime ARCHIVE_HW_INITIALIZATION = 1


def native_archive_holtwinters_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                    ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """meta (4), eps (one value), the two texts and the constructor's refusals of them, the saving class, the
    mode, the n / ts_num / seasonal_periods check, the components and the six per-series vectors."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 4)
    var n = archive_i64(members[meta], 0)
    var batch = archive_i64(members[meta], 1)
    var period = archive_i64(members[meta], 2)
    var start = archive_i64(members[meta], 3)
    var eps = archive_exact(members, "eps", "<f8")
    if members[eps].layout.count != 1:
        raise Error(archive_where() + " eps holds " + String(members[eps].layout.count) + " values, 1 is needed")
    var saved_init = archive_has(members, "initialization_method")
    var initialization = List[UInt32]()
    if saved_init:
        initialization = archive_text_points(members, "initialization_method", numpy, print_mode)
    var seasonal = archive_text_points(members, "seasonal", numpy, print_mode)
    if (not archive_text_equal(seasonal, "additive") and not archive_text_equal(seasonal, "add")
            and not archive_text_equal(seasonal, "multiplicative") and not archive_text_equal(seasonal, "mul")):
        raise Error("ValueError: mojolearn ExponentialSmoothing: seasonal=" + archive_repr_text("seasonal")
                    + " is refused; it must be 'additive'/'add' or 'multiplicative'/'mul'")
    if saved_init and (not archive_text_equal(initialization, "estimated")
            and not archive_text_equal(initialization, "heuristic") and not archive_text_equal(initialization, "cuml")):
        raise Error("ValueError: mojolearn ExponentialSmoothing: initialization_method="
                    + archive_repr_text("initialization_method")
                    + " is refused; it must be 'estimated' (the default), 'heuristic' or 'cuml'")
    archive_ancestry(members, ancestry, numpy, print_mode)
    var mode = archive_mode(members, numpy, print_mode)
    if batch < 1 or n <= period:
        raise Error(archive_where() + " records n=" + String(n) + ", ts_num=" + String(batch)
                    + ", seasonal_periods=" + String(period))
    var rows = n - period
    # n > period: rows >= 1. The products are exact or -1 (matches no shape: the old Python ints never wrapped).
    var cl = archive_mul(rows, batch)
    # the three component blocks, then the in-sample head (2 * seasonal_periods x ts_num: the predictions at t < 2 *
    # seasonal_periods, holtwinters/impl/tsa/holtwinters_params.mojo `hw_packed_len`); a file without the head (the
    # layout before 2026-12-15) is refused by its shape
    var blocks3 = archive_mul(3, cl) if cl >= 0 else -1
    var head = archive_mul(2 * period, batch)
    var packed = blocks3 + head if blocks3 >= 0 and head >= 0 else -1
    # a file of the older layout (the three blocks only) says what to do: its start state is not in the file, so
    # the in-sample predictions before 2 * seasonal_periods cannot be rebuilt from it; the model is fitted again
    var older = archive_exact(members, "components", "<f4")
    if blocks3 >= 0 and members[older].layout.count == blocks3 and head > 0:
        raise Error(archive_where() + " was saved by an earlier version of ExponentialSmoothing, whose model file "
                    + "does not keep the in-sample predictions before 2 * seasonal_periods; fit the model again "
                    + "on its series and save it again")
    var comps = _archive_series(members, "components", "<f4", archive_dims(packed))
    var sse = _archive_series(members, "sse", "<f4", archive_dims(batch))
    var alpha = _archive_series(members, "alpha", "<f4", archive_dims(batch))
    var beta = _archive_series(members, "beta", "<f4", archive_dims(batch))
    var gamma = _archive_series(members, "gamma", "<f4", archive_dims(batch))
    var n_iter = _archive_series(members, "n_iter", "<i4", archive_dims(batch))
    var criterion = _archive_series(members, "criterion", "<i4", archive_dims(batch))
    plan.blocks = [comps, sse, alpha, beta, gamma, n_iter, criterion]
    plan.ints = [n, batch, period, start, rows, cl, ARCHIVE_HW_INITIALIZATION if saved_init else 0]
    plan.reals = [archive_f64(members[eps], 0)]
    plan.flags = mode
    return plan^


# IVFIndex load (`mojolearn-ivf-flat-1`, old `host_archive_ivf` :883-910). blocks: centers, center_norms,
# list_offsets, list_indices, list_data; ints: meta as saved (n_rows, dim, n_lists, metric, n_probes,
# n_neighbors, kmeans_n_iters, random_state).

def native_archive_ivf_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                            ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """meta (8, one dimension), the metric code, the saving class, the mode, the five arrays' shapes."""
    var plan = NativeArchivePlan()
    var meta = archive_count(members, "meta", "<i8", 8, True)
    var n = archive_i64(members[meta], 0)
    var d = archive_i64(members[meta], 1)
    var lists = archive_i64(members[meta], 2)
    var metric = archive_i64(members[meta], 3)
    if metric != 0 and metric != 1:
        raise Error("unsupported saved IVF metric code")
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var centers = archive_shape_saved(members, "centers", "<f4", archive_dims(lists, d))
    var norms = archive_shape_saved(members, "center_norms", "<f4", archive_dims(lists))
    var offsets = archive_shape_saved(members, "list_offsets", "<i4", archive_dims(archive_add(lists, 1)))
    var indices = archive_shape_saved(members, "list_indices", "<i4", archive_dims(n))
    var data = archive_shape_saved(members, "list_data", "<f4", archive_dims(n, d))
    _ivf_lists_ordered(members[offsets], members[indices], n, lists)
    plan.blocks = [centers, norms, offsets, indices, data]
    plan.ints = _archive_words_i64(members[meta])
    return plan^


def _ivf_lists_ordered(offsets: NativeArchiveDecoded, indices: NativeArchiveDecoded, n: Int, lists: Int) raises:
    """Lane core9 (checks-a gap oR258): the saved lists are the build's: list_offsets runs from 0 to n_rows without
    going back, each list's row ids ascend (the build visits rows in ascending order, ivf/checks/sabotage_layout.mojo;
    the search's merge emits ascending ids from it), and every row id in [0, n_rows) is stored once. A file whose
    list_indices were swapped or repeated loaded and searched before (the old host search refused it). Once per load:
    one pass over the ids (int32 words, the count of rows the load reads anyway) and a byte per row.
    Lane core-audit2: the lists are checked across the host's cores (they are independent: each list's ids in range
    and ascending), and a row stored twice ACROSS lists is found without a shared test: every list ascends, every id is
    in [0, n) and the lists hold n ids in all, so a repeated row leaves another row in no list (a parallel scan of the
    marks). Was one serial pass through the raising word reader, tagged as a driver loop."""
    var starts = List[Int](capacity=lists + 1)
    for l in range(lists + 1):  # small-loop(the saved lists' offsets: the index's structure, sqrt-sized, once per load)
        starts.append(archive_i32(offsets, l))
    if starts[0] != 0 or starts[lists] != n:
        raise Error("ValueError: model list_offsets does not run from 0 to the saved rows")
    for l in range(lists):  # small-loop(the saved lists' offsets, once per load)
        if starts[l + 1] < starts[l] or starts[l + 1] > n:
            raise Error("ValueError: model list_offsets goes back at IVF list " + String(l))
    if n <= 0:
        return
    var raw = indices.layout.payload.copy()  # (ArchiveSpan is not implicitly copyable)
    if indices.layout.fortran and len(indices.layout.shape) >= 2:
        raise Error("ValueError: model list_indices is not one vector of row ids")
    if raw.size < 4 * n:
        raise Error("ValueError: model list_indices holds fewer than the saved " + String(n) + " rows")
    var seen = List[UInt8](length=n, fill=UInt8(0))
    var units = (lists + _IVF_LIST_CHUNK - 1) // _IVF_LIST_CHUNK
    var bad = List[Int](length=3 * max(units, 1), fill=-1)  # per task: the list, why (0 outside, 1 order), the row
    var at_src = raw.address
    var at_starts = Int(starts.unsafe_ptr())
    var at_seen = Int(seen.unsafe_ptr())
    var at_bad = Int(bad.unsafe_ptr())

    def task(unit: Int) {imm at_src, imm at_starts, imm at_seen, imm at_bad, imm n, imm lists}:
        var s = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_starts)
        var b = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at_src)
        var mark = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at_seen)
        var refused = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_bad)
        for l in range(unit * _IVF_LIST_CHUNK, min(lists, (unit + 1) * _IVF_LIST_CHUNK)):  # native data loop (this task's lists)
            var last = -1
            for k in range(s[l], s[l + 1]):  # native data loop (one list's row ids)
                var p = 4 * k
                # "<i4": little-endian int32, read byte by byte (any host byte order, any alignment)
                var word = Int(b[p]) | (Int(b[p + 1]) << 8) | (Int(b[p + 2]) << 16) | (Int(b[p + 3]) << 24)
                var row = word - 4294967296 if word >= 2147483648 else word
                var why = -1
                if row < 0 or row >= n:
                    why = 0
                elif row <= last:
                    why = 1
                if why >= 0:
                    refused[3 * unit] = l
                    refused[3 * unit + 1] = why
                    refused[3 * unit + 2] = row
                    return
                mark[row] = 1  # (a row in two lists: both write 1; found below by the row left unmarked)
                last = row

    host_parallelize(task, units, n)
    _ = len(starts)  # read through its address by every task above
    for u in range(units):  # small-loop(the check's tasks: the first refusal in list order)
        if bad[3 * u] >= 0:
            if bad[3 * u + 1] == 0:
                raise Error("ValueError: model list_indices holds row " + String(bad[3 * u + 2]) + " outside the saved "
                    + String(n) + " rows")
            raise Error("ValueError: model list_indices is not ascending within IVF list " + String(bad[3 * u]))
    _ = len(bad)
    var scans = (n + _IVF_ROW_CHUNK - 1) // _IVF_ROW_CHUNK
    var unmarked = List[Int](length=scans, fill=-1)  # per task: its first row in no list
    var at_unmarked = Int(unmarked.unsafe_ptr())

    def scan(unit: Int) {imm at_seen, imm at_unmarked, imm n}:
        var mark = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at_seen)
        var first = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_unmarked)
        for r in range(unit * _IVF_ROW_CHUNK, min(n, (unit + 1) * _IVF_ROW_CHUNK)):  # native data loop (this task's rows)
            if mark[r] == 0:
                first[unit] = r
                return

    host_parallelize(scan, scans, n)
    _ = len(seen)  # read and written through its address by the tasks above
    for u in range(scans):  # small-loop(the scan's tasks: the first row in no list)
        if unmarked[u] >= 0:
            raise Error("ValueError: model list_indices stores a row twice (row " + String(unmarked[u]) + " of the saved "
                + String(n) + " rows is in no IVF list)")
    _ = len(unmarked)


#: lane core-audit2: the IVF lists one task of `_ivf_lists_ordered` checks, and the rows one task of its scan reads
comptime _IVF_LIST_CHUNK = 16
comptime _IVF_ROW_CHUNK = 65536


# The x_ann indexes' load (IVFPQIndex, CagraIndex, IVFSQIndex, IVFRaBitQIndex: the context's
# `host_archive_ann_layouts` tags; old `host_archive_ann` :913-959). blocks: the layout's saved arrays in
# its order; ints: the saved parameters, then the fitted sizes.

def native_archive_ann_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                            ancestry: ArchiveClass, class_name: String, parameters: Int, fitted_sizes: Int,
                            saved_members: List[String], saved_dtypes: List[String]) raises -> NativeArchivePlan:
    """params and fitted (exact int64), their counts against the class's layout (`parameters`,
    `fitted_sizes`), the saving class, the mode, then each saved array at its exact dtype, in order."""
    var plan = NativeArchivePlan()
    var params = archive_exact(members, "params", "<i8")
    var fitted = archive_exact(members, "fitted", "<i8")
    if members[params].layout.count != parameters or members[fitted].layout.count != fitted_sizes:
        raise Error(archive_where() + " does not hold " + archive_escaped(class_name) + "'s parameters")
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    plan.ints = _archive_words_i64(members[params])
    for i in range(fitted_sizes):  # small-loop(fitted): the class's saved fitted sizes
        plan.ints.append(archive_i64(members[fitted], i))
    for i in range(len(saved_members)):  # small-loop(saved): the class's saved index arrays
        plan.blocks.append(archive_exact(members, saved_members[i], saved_dtypes[i]))
    return plan^


# HDBSCAN load (`mojolearn-hdbscan-2` / `-3` / `-4`, old `host_archive_hdbscan` :962-1022). blocks: raw_data, then
# core_distances, labels, parents, lambdas, deaths, selected_clusters, index_into_children, exemplar_idx,
# exemplar_label_offsets, then (`-3`) centroids and medoids or -1, then (`-4`, audit w530-t16a) minimum_spanning_tree
# or -1; ints: the 11 saved ints (12 in `-3`, 13 in `-4`); reals: alpha, cluster_selection_epsilon.

def native_archive_hdbscan_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int,
                                ancestry: ArchiveClass, version: Int) raises -> NativeArchivePlan:
    """ints (11, 12 for `version` 3, 13 for 4) and reals (2), the two texts, the saving class, the mode, raw_data's
    shape, the nine arrays' sizes (the old loader's words and order), the two optional store_centers arrays and the
    optional gen_min_span_tree tree."""
    var plan = NativeArchivePlan()
    var meta = archive_exact(members, "ints", "<i8")
    var reals = archive_exact(members, "reals", "<f8")
    # lane w520-s3a: `mojolearn-hdbscan-3` adds a twelfth int (store_centers: 0 None, 1 centroid, 2 medoid, 3 both)
    # and the optional `centroids` / `medoids` members; a `-2` file holds eleven and neither
    # audit w530-t16a: `mojolearn-hdbscan-4` adds a thirteenth int (gen_min_span_tree: 0 False, 1 True) and the
    # optional `minimum_spanning_tree` member
    var n_ints = 13 if version >= 4 else (12 if version >= 3 else 11)
    if members[meta].layout.count != n_ints or members[reals].layout.count != 2:
        raise Error(archive_where() + " holds " + String(members[meta].layout.count) + " ints and "
                    + String(members[reals].layout.count) + " reals, " + String(n_ints) + " and 2 are needed")
    var d = archive_i64(members[meta], 0)
    var selected = archive_i64(members[meta], 1)
    var condensed = archive_i64(members[meta], 4)
    var edges = archive_i64(members[meta], 5)
    var exemplars = archive_i64(members[meta], 10)
    _ = archive_text_points(members, "metric", numpy, print_mode)
    _ = archive_text_points(members, "cluster_selection_method", numpy, print_mode)
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    var raw = archive_exact(members, "raw_data", "<f4")
    ref shape = members[raw].layout.shape
    if len(shape) != 2 or shape[1] != d or shape[0] < 2:
        raise Error(archive_where() + " raw_data has shape " + archive_shape_text(shape) + ", ints say "
                    + String(d) + " features")
    var n = shape[0]
    var names: List[String] = ["core_distances", "labels", "parents", "lambdas", "deaths", "selected_clusters",
                               "index_into_children", "exemplar_idx", "exemplar_label_offsets"]
    var dtypes: List[String] = ["<f4", "<i4", "<i4", "<f4", "<f4", "<i4", "<i4", "<i4", "<i4"]
    var sizes: List[Int] = [n, n, edges, edges, condensed, max(selected, 1), archive_add(edges, 1),
                            max(exemplars, 1), archive_add(selected, 1)]
    plan.blocks = [raw]
    for i in range(len(names)):  # small-loop(nine): the saved fitted and prediction-data arrays
        var index = archive_exact(members, names[i], dtypes[i])
        if archive_rank(members[index]) != 1 or members[index].layout.count != sizes[i]:
            raise Error(archive_where() + " " + names[i] + " holds " + String(members[index].layout.count)
                        + " values, " + String(sizes[i]) + " are needed")
        plan.blocks.append(index)
    # lane w520-s3a: blocks 10 and 11, store_centers' centroids / medoids (n_clusters_ x n_features_in_ <f4), -1 when
    # the file holds none (a `-2` file, or a fit that did not ask it or found no cluster)
    var centers: List[String] = ["centroids", "medoids"]
    for i in range(2):  # small-loop(two): the optional store_centers members
        if version < 3 or not archive_has(members, centers[i]):
            plan.blocks.append(-1)
            continue
        var index = archive_exact(members, centers[i], "<f4")
        ref held = members[index].layout.shape
        if len(held) != 2 or held[0] != selected or held[1] != d:
            raise Error(archive_where() + " " + centers[i] + " has shape " + archive_shape_text(held) + ", ints say "
                        + String(selected) + " clusters of " + String(d) + " features")
        plan.blocks.append(index)
    # audit w530-t16a: block 12, gen_min_span_tree's tree ((rows - 1) x 3 <f8), -1 when the file holds none (a `-3`
    # file or older, or a fit that did not ask it); held exactly when the thirteenth int says gen_min_span_tree True
    var tree = -1
    if version >= 4 and archive_has(members, "minimum_spanning_tree"):
        tree = archive_exact(members, "minimum_spanning_tree", "<f8")
        ref held = members[tree].layout.shape
        if len(held) != 2 or held[0] != n - 1 or held[1] != 3:
            raise Error(archive_where() + " minimum_spanning_tree has shape " + archive_shape_text(held) + ", "
                        + String(n - 1) + " x 3 are needed")
    if version >= 4 and (tree >= 0) != (archive_i64(members[meta], 12) == 1):
        raise Error(archive_where() + " holds a minimum_spanning_tree exactly when gen_min_span_tree is True")
    plan.blocks.append(tree)
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = [archive_f64(members[reals], 0), archive_f64(members[reals], 1)]
    return plan^
