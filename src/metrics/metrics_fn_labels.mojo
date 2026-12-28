# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABEL STEP OF THE METRICS' TYPED FUNCTION ENTRY (lane P3-F1B FN-METRICS-REST, 2026-12-06): the work the Python
metrics doors do on labels between their UNPACK and the family program, moved into core, Python-free, for
core/metrics_fn_entry.mojo and its op files (core/metrics_fn_cls.mojo, core/metrics_fn_cluster.mojo,
core/metrics_fn_scores.mojo). One body: the classes come from THE core encoder (core/member_labels.mojo
`member_labels_encode`, numeric labels and W1b's TEXT labels), and every rule below is the doors' rule in their
words (file:line at each function):

  fn_lab        `mx_encode` / `mc_labels` (bindings/metrics_exp_common_unpack.mojo:324-358,
                bindings/mcls_common_unpack.mojo:518-559): the sorted distinct classes (integers by value, TEXT in
                code-point order, as `sorted(set(...))`) and one int32 code per row; whole numbers in a float array are those
                integers (lane w935a), another float refused as `mx_list_labels` refuses floats.
  fn_pair_of    `mx_pair` / `mc_pair` (metrics_exp_common_unpack.mojo:436-461, mcls_classify_door.mojo:110-141): both
                vectors, the kind check, the INT32 row bound, the weights' refusals, the sorted UNION of the classes
                (`mx_union_sorted`) and each side's class -> union table.
  fn_selected   `mx_selected` / `mc_selected` (metrics_exp_common_unpack.mojo:361-371): the caller's `labels` (an
                array of the targets' kind, in its order) or the union.
  fn_order      `mx_label_order` / `mc_extend_order`: the chosen labels, then every present one not among them.
  fn_codes      the per-row codes in an order: one class -> index table (classes long), then ONE PARALLEL PASS over
                the rows (`fn_mapped`, the host's workers; never a serial row loop).
  fn_pos_label  `mx_list_labels([pos_label], "pos_label")` and its kind check: an int (int slot) or a TEXT value (the
                lent bytes of a str pos_label).

THE CLASS LIST (`FnClasses`): integers (Int64) or TEXT values (UTF-8 bytes, NUL-ended), one kind per list, compared
as Python compares them (integers by value; str by code point, which is UTF-8 byte order). Refusal texts print a
list as Python's `str(list)` (`fn_list_text`: "[0, 2]", "['a', 'b']").

CARE: once per call: each encoder pass (the doors'), a merge of two sorted class lists (classes long), one table per
vector (classes long) and one parallel row pass per vector. Nothing per row is serial; nothing is kept between calls
(no state: a second library in the process holds no shared copy of anything).
"""
from std.memory import bitcast, unsafe_memcpy
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MemberLabels, member_labels_encode, MEMBER_LABELS_TEXT
from core.label_storage_impl import LABELS_CONTINUOUS_WORDS  # lane owed-core: a continuous side is caught by its text
from core.label_storage_impl import label_float_target_refusal, LABELS_FLOAT_NONFINITE  # owed-core audit: NaN after
from core.admitted_refusals import admitted_finite_wording  # a fraction (the encoder's non-finite words)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from metrics.metric_lent import metric_check_weights  # core/reg_check_weights.mojo's rule, of host or lent weights
from core.native_string import unsafe_string_from_utf8_cstr
from core.admitted_ids import admitted_narrow_i32

#: The doors' float-label refusal tail (`mx_list_labels` / `mc_label_list`).
comptime FN_FLOAT_LABELS = " must contain only strings or only integers; floating labels, missing labels and mixed types are unsupported"
#: The doors' INT32 row bound (`MC_INT32_MAX`).
comptime FN_INT32_MAX = 2147483647
#: pos_label None (the schema's union packs None as this Int64).
comptime FN_NONE = -9223372036854775808


struct FnClasses(Copyable, Movable):
    """A list of labels of one kind (module note): `ints` for integers, or `starts` / `lens` into `bytes` (each value
    followed by a NUL) for TEXT."""
    var text: Bool
    var ints: List[Int64]
    var starts: List[Int]
    var lens: List[Int]
    var bytes: List[UInt8]

    def __init__(out self, text: Bool):
        self.text = text
        self.ints = List[Int64]()
        self.starts = List[Int]()
        self.lens = List[Int]()
        self.bytes = List[UInt8]()

    def count(self) -> Int:
        return len(self.starts) if self.text else len(self.ints)

    def append_int(mut self, v: Int64):
        self.ints.append(v)

    def append_text(mut self, src: Int, length: Int):
        """One TEXT value of `length` bytes at `src` (not NUL-ended there)."""
        self.starts.append(len(self.bytes))
        self.lens.append(length)
        var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        for b in range(length):  # small-loop(the bytes of one label value)
            self.bytes.append(p[unsafe_offset=b])
        self.bytes.append(UInt8(0))

    def append_from(mut self, other: FnClasses, i: Int):
        """Label `i` of `other` (the same kind)."""
        if self.text:
            self.append_text(Int(other.bytes.unsafe_ptr()) + other.starts[i], other.lens[i])
        else:
            self.ints.append(other.ints[i])

    def cmp(self, i: Int, other: FnClasses, j: Int) -> Int:
        """-1, 0 or 1 as label `i` of self compares with label `j` of `other` (Python's order)."""
        if not self.text:
            var a = self.ints[i]
            var b = other.ints[j]
            return -1 if a < b else (1 if a > b else 0)
        var la = self.lens[i]
        var lb = other.lens[j]
        var sa = self.starts[i]
        var sb = other.starts[j]
        for q in range(min(la, lb)):  # small-loop(the bytes of two label values)
            var x = self.bytes[sa + q]
            var y = other.bytes[sb + q]
            if x != y:
                return -1 if x < y else 1
        return -1 if la < lb else (1 if la > lb else 0)

    def find(self, other: FnClasses, j: Int) -> Int:
        """The index of label `j` of `other` in this SORTED list, -1 when absent (binary search)."""
        var lo = 0
        var hi = self.count()
        while lo < hi:  # small-loop(binary search over the classes)
            var mid = (lo + hi) // 2
            var c = self.cmp(mid, other, j)
            if c == 0:
                return mid
            if c < 0:
                lo = mid + 1
            else:
                hi = mid
        return -1

    def item_text(self, i: Int, quoted: Bool) -> String:
        """Label `i` as Python prints it: str(int); a str's repr (`quoted`) or the str itself."""
        if not self.text:
            return String(self.ints[i])
        # the stored value is NUL-ended (`append_text`)
        var body = unsafe_string_from_utf8_cstr(self.bytes.unsafe_ptr().unsafe_offset(self.starts[i]))
        if not quoted:
            return body^
        # repr of a str: single quotes unless it holds a single quote and no double quote (Python's choice); the
        # backslash, the chosen quote and \n \r \t escaped as repr escapes them (audit-p3-f1b: the quote and the
        # three controls were printed raw; other non-printable characters stay raw: DOUBT in the RESULT)
        var double = body.find("'") >= 0 and body.find("\"") < 0
        var q = String("\"") if double else String("'")
        var escaped = body.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        if not double:
            escaped = escaped.replace("'", "\\'")
        return q + escaped + q


def fn_list_text(c: FnClasses) -> String:
    """`str(list)` of the labels: "[0, 2]" or "['a', 'b']". Refusal and warning texts only."""
    var text = String("[")
    for i in range(c.count()):  # small-loop(the labels, refusal text only)
        text += (", " if i > 0 else "") + c.item_text(i, True)
    return text + "]"


def fn_classes_of(labels: MemberLabels) -> FnClasses:
    """The encoder's classes (core/member_labels.mojo) as a class list."""
    if labels.is_text():
        var c = FnClasses(True)
        var base = Int(labels.text.unsafe_ptr())
        for i in range(labels.count()):  # small-loop(the distinct classes)
            var start = Int(labels.words[i])
            var end = start
            while labels.text[end] != 0:  # small-loop(the bytes of one class)
                end += 1
            c.append_text(base + start, end - start)
        _ = len(labels.text)  # read through `base` above
        return c^
    var c = FnClasses(False)
    for i in range(labels.count()):  # small-loop(the distinct classes)
        c.append_int(bitcast[DType.int64](labels.words[i]))
    return c^


def fn_text_values(address: Int, n: Int) -> FnClasses:
    """`n` TEXT values packed at `address` (each NUL-ended, one after the other: the C form of a TEXT array), in
    their order (a `labels` / `target_names` list; small)."""
    var c = FnClasses(True)
    var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var at = 0
    for _ in range(n):  # small-loop(the caller's label list)
        var end = at
        while p[unsafe_offset=end] != 0:  # small-loop(the bytes of one value)
            end += 1
        c.append_text(address + at, end - at)
        at = end + 1
    return c^


# ---- the rows: one parallel pass


def fn_mapped(codes: List[Int32], table: List[Int32]) -> List[Int32]:
    """dst[r] = table[codes[r]] for every row, split over the host's workers (Care: never a serial row loop). Once
    per vector per call."""
    var n = len(codes)
    var dst = List[Int32](unsafe_uninit_length=max(n, 1))  # every row is written below
    var src = Int(codes.unsafe_ptr())
    var tab = Int(table.unsafe_ptr())
    var at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * 4)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm src, imm tab, imm at, imm n, imm chunk}:
        var cs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)
        var ts = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=tab)
        var ds = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for r in range(lo, hi):  # native input marshaling: this task's rows
            ds[unsafe_offset=r] = ts[unsafe_offset=Int(cs[unsafe_offset=r])]

    if n > 0:
        if tasks <= 1:
            _rows(0)
        else:
            host_parallelize(_rows, tasks)
    _ = len(codes)  # read through `src` above
    _ = len(table)  # read through `tab` above
    return dst^


# ---- one label vector


struct FnLab(Movable):
    """One label vector after the label step: its classes (sorted) and one int32 code per row into them. `slot` >= 0 (lane
    w911, metrics/metrics_fn_lent.mojo `fn_lab_of`): the vector was lent on the device and its codes are the words of that
    slot of the resident store; `codes` is then one word whose address names them to a run (MetricKeptInputs) and is
    never read."""
    var classes: FnClasses
    var codes: List[Int32]
    var n: Int
    var slot: Int

    def __init__(out self, var classes: FnClasses, var codes: List[Int32], n: Int):
        self.classes = classes^
        self.codes = codes^
        self.n = n
        self.slot = -1

    def __init__(out self, var classes: FnClasses, n: Int, slot: Int):
        self.classes = classes^
        self.codes = List[Int32](length=1, fill=Int32(0))
        self.n = n
        self.slot = slot


def fn_lab(address: Int, dtype: Int, n: Int, name: String) raises -> FnLab:
    """`mx_encode(values, name)` / `mc_labels` (module note) of `n` labels at `address` of MEMBER dtype `dtype`
    (int32, int64 or TEXT; lane w935a: a float vector of whole numbers of int32 is those labels, as scikit-learn's
    `type_of_target` reads it; a fraction, a NaN or an infinity is refused in `mx_list_labels`' words), in its order: no
    label, then the dtype."""
    if n < 1:
        raise Error("ValueError: " + name + " must contain at least one label")
    if dtype == MEMBER_F32 or dtype == MEMBER_F64:
        var words = List[Int32](unsafe_uninit_length=n)  # every word is written by the pass, or the call is refused
        var whole: Bool
        if dtype == MEMBER_F32:
            whole = _whole_i32[DType.float32](address, n, Int(words.unsafe_ptr()))
        else:
            whole = _whole_i32[DType.float64](address, n, Int(words.unsafe_ptr()))
        if not whole:
            raise Error("TypeError: " + name + FN_FLOAT_LABELS)
        var codes = List[Int32]()
        var labels = member_labels_encode(MemberMatrix(Int(words.unsafe_ptr()), n, 1, MEMBER_I32), name, codes)
        _ = len(words)  # read through its address above
        return FnLab(fn_classes_of(labels), codes^, n)
    if dtype != MEMBER_I32 and dtype != MEMBER_I64 and dtype != MEMBER_LABELS_TEXT:
        raise Error("TypeError: " + name + " of dtype code " + String(dtype) + " is not accepted (int32, int64 and "
            + "TEXT labels are)")
    var codes = List[Int32]()
    var labels = member_labels_encode(MemberMatrix(address, n, 1, dtype), name, codes)
    return FnLab(fn_classes_of(labels), codes^, n)


@always_inline
def fn_float_key(v: Float64) -> Int64:
    """THE ORDER KEY OF A NUMBER LABEL compared as NumPy compares a float array (lane fix-round2): Int64 keys whose
    signed order is the float order (the float64 bits; a negative value's magnitude bits flipped, so a larger magnitude
    sorts lower), -0.0 the key of 0.0 (equal labels, as `y_true == y_pred` finds them). Distinct floats, distinct keys."""
    var x = 0.0 if v == 0.0 else v
    var b = bitcast[DType.int64](x)
    return b if b >= 0 else b ^ Int64(0x7FFFFFFFFFFFFFFF)


def fn_lab_number(address: Int, dtype: Int, n: Int, name: String, mut continuous: Bool) raises -> FnLab:
    """A label vector of NUMBERS for a metric that serves float labels (accuracy_score; lane fix-round2: scikit-learn
    takes float labels there, the doors' `mx_list_labels` refused them): `n` labels of MEMBER dtype float32, float64,
    int32 or int64 encoded by THE core encoder (core/member_labels.mojo `member_labels_encode`, the classifiers' rule:
    NaN / infinity refused in its words), the classes as their float order keys (`fn_float_key`: an int label is its
    float64 value, as NumPy compares an int array with a float one), so the two sides' union is the float union. TEXT
    goes to `fn_lab`. Once per vector per call: the encoder pass (the doors' own cost) and one key per class.
    A NON-INTEGRAL float side (lane owed-core, 2026-12-10; fix-round2-AUDIT doubt): scikit-learn's `type_of_target`
    calls it "continuous" and `_check_targets` refuses the PAIR in its own words, which name both sides' types
    (`fn_refuse_target_types`); the encoder's classifier words ("Unknown label type: continuous. Maybe you are trying
    to fit a classifier ...") were the wrong refusal for a metric. Such a side sets `continuous` and answers no classes
    and no codes (its `n` only, for the length rule): the encoder's own check finds it (no second pass), and its
    refusal is caught by its one-source text (core/label_storage_impl.mojo LABELS_CONTINUOUS_WORDS)."""
    continuous = False
    if n < 1:
        raise Error("ValueError: " + name + " must contain at least one label")
    if dtype == MEMBER_LABELS_TEXT:
        return fn_lab(address, dtype, n, name)
    if dtype != MEMBER_F32 and dtype != MEMBER_F64 and dtype != MEMBER_I32 and dtype != MEMBER_I64:
        raise Error("TypeError: " + name + " of dtype code " + String(dtype) + " is not accepted (float32, float64, "
            + "int32, int64 and TEXT labels are)")
    try:
        var codes = List[Int32]()
        var labels = member_labels_encode(MemberMatrix(address, n, 1, dtype), name, codes)
        var c = FnClasses(False)
        var floats = labels.dtype == MEMBER_F64
        for i in range(labels.count()):  # small-loop(the distinct classes)
            var v = bitcast[DType.float64](labels.words[i]) if floats else Float64(bitcast[DType.int64](labels.words[i]))
            c.append_int(fn_float_key(v))
        return FnLab(c^, codes^, n)
    except error:
        if String(error) != String(LABELS_CONTINUOUS_WORDS):
            raise error^
    # owed-core audit: the encoder stops at the FIRST refused label, so [0.5, NaN] reached here as continuous; scikit-
    # learn's `type_of_target` runs `_assert_all_finite` on any non-integral float side, so a NaN / infinity ANYWHERE
    # is refused before a type is named. One finite pass, on this refusal path only, in the encoder's own words.
    var shape: List[Int] = [n]
    var strides: List[Int] = [8 if dtype == MEMBER_F64 else 4]
    if label_float_target_refusal(address, dtype == MEMBER_F64, shape, strides, integral=False) == LABELS_FLOAT_NONFINITE:
        raise Error("ValueError: " + admitted_finite_wording(name, "y"))
    continuous = True
    return FnLab(FnClasses(False), List[Int32](), n)


def fn_target_type(lab: FnLab, continuous: Bool) -> String:
    """scikit-learn's `type_of_target` name of one 1-D label side (lane owed-core): "continuous" for non-integral
    floats (`fn_lab_number`'s `continuous`), else "binary" for at most two distinct values, "multiclass" above."""
    if continuous:
        return String("continuous")
    return String("binary") if lab.classes.count() <= 2 else String("multiclass")


def fn_refuse_target_types(true: FnLab, t_continuous: Bool, pred: FnLab, p_continuous: Bool) raises:
    """scikit-learn's `_check_targets` on two 1-D sides (lane owed-core, 2026-12-10), in its words: both continuous ->
    "continuous is not supported"; one continuous -> "Classification metrics can't handle a mix of <true> and <pred>
    targets" (binary and multiclass together are multiclass, served). Called after the length rule, as scikit-learn's
    `check_consistent_length` runs first. Two compares on the served path; the names are built only to refuse."""
    if not t_continuous and not p_continuous:
        return
    if t_continuous and p_continuous:
        raise Error("ValueError: continuous is not supported")
    raise Error("ValueError: Classification metrics can't handle a mix of " + fn_target_type(true, t_continuous)
                + " and " + fn_target_type(pred, p_continuous) + " targets")


def fn_refuse_multilabel(cols: Int, name: String, caller: String) raises:
    """`mx_refuse_multilabel` (metrics_exp_common_unpack.mojo:210-215): a 2-D label array of more than one
    column (`cols`: the array's second extent, 1 for a vector or a column). A TEXT array's second extent is its
    byte count (THE ONE LIST "TEXT array input"): its callers pass 1 for it (`fn_label_cols`)."""
    if cols > 1:
        raise Error("NotImplementedError: mojolearn " + caller + ": " + name
                    + " is 2-D; multilabel-indicator targets are not implemented; "
                    + "pass binary or multiclass 1-D labels")


def fn_label_cols(cols: Int, dtype: Int) -> Int:
    """A label array's columns as Python's shape gives them: a TEXT array (rows values, its second extent the byte
    count) is one-dimensional."""
    return 1 if dtype == MEMBER_LABELS_TEXT else cols


def fn_refuse_rank2(rank: Int, dtype: Int, name: String) raises:
    """`mx_list_labels` / `mc_label_list`'s rank rule (metrics_exp_common_unpack.mojo:225-226,
    mcls_common_unpack.mojo:323-325): a label vector given as a matrix (an (n, 1) column included; the multilabel
    refusal ran first for more columns) is refused in their words. A TEXT array is one-dimensional."""
    if rank == 2 and dtype != MEMBER_LABELS_TEXT:
        raise Error("ValueError: " + name + " must be one-dimensional single-label data")


# ---- the pair


struct FnPair(Movable):
    """`_pair`'s (true, pred, present, w): both vectors, the sorted union of their classes (`present`) and each
    side's class -> union index table."""
    var true: FnLab
    var pred: FnLab
    var present: FnClasses
    var t_union: List[Int32]
    var p_union: List[Int32]
    var w: Int

    def __init__(out self, var true: FnLab, var pred: FnLab, var present: FnClasses, var t_union: List[Int32],
                 var p_union: List[Int32], w: Int):
        self.true = true^
        self.pred = pred^
        self.present = present^
        self.t_union = t_union^
        self.p_union = p_union^
        self.w = w

    def kind_text(self) -> Bool:
        return self.present.text

    def lent(self) -> Bool:
        """A side or the weights were lent on the device (lane w911): the run reads them from their slots."""
        return self.true.slot >= 0 or self.pred.slot >= 0 or self.w < 0


def fn_union(a: FnClasses, b: FnClasses, mut a_map: List[Int32], mut b_map: List[Int32]) -> FnClasses:
    """`sorted(set(a) | set(b))` of two sorted class lists (a merge, classes long) and each list's index table."""
    var res = FnClasses(a.text)
    a_map = List[Int32](capacity=max(a.count(), 1))
    b_map = List[Int32](capacity=max(b.count(), 1))
    var i = 0
    var j = 0
    while i < a.count() or j < b.count():  # small-loop(the merge of two class lists)
        var c: Int
        if i >= a.count():
            c = 1
        elif j >= b.count():
            c = -1
        else:
            c = a.cmp(i, b, j)
        var at = Int32(res.count())
        if c <= 0:
            res.append_from(a, i)
            a_map.append(at)
            i += 1
            if c == 0:
                b_map.append(at)
                j += 1
        else:
            res.append_from(b, j)
            b_map.append(at)
            j += 1
    return res^


def fn_pair_of(var true: FnLab, var pred: FnLab, w: Int, caller: String) raises -> FnPair:
    """`mx_pair_encoded` (metrics_exp_common_unpack.mojo:445-461) of two vectors already encoded: the lengths, the
    kind check, the INT32 row bound, the weights' refusals, the union (audit-p3-f1b: classification_report encodes
    both, reads labels / target_names / zero_division, then pairs them, in the door's order)."""
    var n = true.n
    if n != pred.n:
        if caller.byte_length() == 0:
            raise Error("ValueError: y_true and y_pred lengths differ")
        raise Error("ValueError: mojolearn " + caller + ": y_true and y_pred lengths differ")
    # `caller` "": `mc_classification_pair`'s plain words (bindings/mcls_classify_door.mojo:144-155)
    if true.classes.text != pred.classes.text:
        if caller.byte_length() == 0:
            raise Error("TypeError: y_true and y_pred must use the same label type")
        raise Error("TypeError: mojolearn " + caller + ": y_true and y_pred must use the same label type")
    if n > FN_INT32_MAX:
        if caller.byte_length() == 0:
            raise Error("ValueError: classification counts require at most INT32_MAX rows")
        raise Error("ValueError: mojolearn " + caller + ": at most INT32_MAX rows")
    if w != 0:
        metric_check_weights(w, n, caller)
    var t_union = List[Int32]()
    var p_union = List[Int32]()
    var present = fn_union(true.classes, pred.classes, t_union, p_union)
    return FnPair(true^, pred^, present^, t_union^, p_union^, w)


# ---- the label lists of a call


def fn_given_labels(address: Int, dtype: Int, count: Int, name: String) raises -> FnClasses:
    """A label list the caller lends (`labels=`, `[pos_label]`): `mx_list_labels(values, name)`'s refusals (empty,
    then a float dtype) and its values in their order (int32 / int64 numbers or TEXT)."""
    if count < 1:
        raise Error("ValueError: " + name + " must contain at least one label")
    if dtype == MEMBER_F32 or dtype == MEMBER_F64:
        raise Error("TypeError: " + name + FN_FLOAT_LABELS)
    if dtype == MEMBER_LABELS_TEXT:
        return fn_text_values(address, count)
    var c = FnClasses(False)
    if dtype == MEMBER_I32:
        var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # small-loop(the caller's label list)
            c.append_int(Int64(p[unsafe_offset=i]))
    elif dtype == MEMBER_I64:
        var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # small-loop(the caller's label list)
            c.append_int(p[unsafe_offset=i])
    else:
        raise Error("TypeError: " + name + " of dtype code " + String(dtype) + " is not accepted (int32, int64 and "
            + "TEXT labels are)")
    return c^


def _sorted_index(c: FnClasses) -> List[Int]:
    """The indices of `c` in sorted label order (a bottom-up merge sort: labels long, log passes)."""
    var m = c.count()
    var idx = List[Int](capacity=max(m, 1))
    for i in range(m):  # small-loop(the caller's label list)
        idx.append(i)
    var tmp = List[Int](length=max(m, 1), fill=0)
    var width = 1
    while width < m:  # small-loop(the merge passes: log2 of the list's length)
        var lo = 0
        while lo < m:  # small-loop(the runs of one pass)
            var mid = min(lo + width, m)
            var hi = min(lo + 2 * width, m)
            var i = lo
            var j = mid
            var k = lo
            while i < mid or j < hi:  # small-loop(one merge)
                if j >= hi or (i < mid and c.cmp(idx[i], c, idx[j]) <= 0):
                    tmp[k] = idx[i]
                    i += 1
                else:
                    tmp[k] = idx[j]
                    j += 1
                k += 1
            lo = hi
        for q in range(m):  # small-loop(the pass's copy back)
            idx[q] = tmp[q]
        width *= 2
    return idx^


def fn_sorted(c: FnClasses) -> FnClasses:
    """`sorted(c)` (labels long: a merge sort of indices, then one copy)."""
    var idx = _sorted_index(c)
    var res = FnClasses(c.text)
    for q in range(c.count()):  # small-loop(the labels in sorted order)
        res.append_from(c, idx[q])
    return res^


def fn_is_sorted(c: FnClasses) -> Bool:
    """`c == sorted(c)`."""
    for q in range(1, c.count()):  # small-loop(the labels' neighbours)
        if c.cmp(q - 1, c, q) > 0:
            return False
    return True


def fn_missing(present: FnClasses, classes: FnClasses) -> Bool:
    """`bool(set(present) - set(classes))`: a present label (sorted list) not among `classes` (any order)."""
    if present.text != classes.text:
        return present.count() > 0
    var seen = List[Bool](length=max(present.count(), 1), fill=False)
    var hits = 0
    for j in range(classes.count()):  # small-loop(the classes: their places among the present labels)
        var at = present.find(classes, j)
        if at >= 0 and not seen[at]:
            seen[at] = True
            hits += 1
    return hits != present.count()


def fn_unique(c: FnClasses) -> Bool:
    """`len(set(c)) == len(c)`."""
    var idx = _sorted_index(c)
    for q in range(1, c.count()):  # small-loop(the sorted labels' neighbours)
        if c.cmp(idx[q - 1], c, idx[q]) == 0:
            return False
    return True


def fn_selected(labels_at: Int, labels_dtype: Int, labels_count: Int, text: Bool,
                present: FnClasses) raises -> FnClasses:
    """`mx_selected(labels, kind, observed)` (metrics_exp_common_unpack.mojo:361-371; mcls_common_unpack.mojo:599-609
    in the same words): None (address 0) is the observed labels; else the caller's list, its kind the targets', its
    labels unique."""
    if labels_at == 0:
        return present.copy()
    var given = fn_given_labels(labels_at, labels_dtype, labels_count, "labels")
    if given.text != text:
        raise Error("TypeError: labels must use the same type as the targets")
    if not fn_unique(given):
        raise Error("ValueError: labels must be unique")
    return given^


def fn_order(chosen: FnClasses, present: FnClasses, mut rank: List[Int32]) -> FnClasses:
    """`mx_label_order(chosen, present)` / `mc_extend_order` (metrics_exp_common_unpack.mojo:176-180): `chosen`,
    then every label of the SORTED `present` not among them. `rank[i]` is present label i's index in the order."""
    var order = chosen.copy()
    rank = List[Int32](length=max(present.count(), 1), fill=Int32(-1))
    for j in range(chosen.count()):  # small-loop(the chosen labels: their places among the present ones)
        var at = present.find(chosen, j)
        if at >= 0:
            rank[at] = Int32(j)
    for i in range(present.count()):  # small-loop(the present labels after the chosen ones)
        if rank[i] < 0:
            rank[i] = Int32(order.count())
            order.append_from(present, i)
    return order^


def fn_index_in(order: FnClasses, present: FnClasses) -> List[Int32]:
    """For each label of the SORTED `present`, its index in `order` (-1: not there): `index.get(v, -1)` over an
    order that need not hold every present label (`mx_codes`)."""
    var rank = List[Int32](length=max(present.count(), 1), fill=Int32(-1))
    for j in range(order.count()):  # small-loop(the order's labels)
        var at = present.find(order, j)
        if at >= 0:
            rank[at] = Int32(j)
    return rank^


def fn_compose(side: List[Int32], rank: List[Int32]) -> List[Int32]:
    """class -> union -> order: one table, the side's classes long."""
    var table = List[Int32](capacity=max(len(side), 1))
    for c in range(len(side)):  # small-loop(the side's classes)
        table.append(rank[Int(side[c])])
    return table^


def fn_pair_codes(pair: FnPair, rank: List[Int32], mut t: List[Int32], mut p: List[Int32]):
    """Both vectors' rows in the order whose union rank is `rank` (`mx_codes` of each side): one table per side,
    one parallel row pass per side."""
    t = fn_mapped(pair.true.codes, fn_compose(pair.t_union, rank))
    p = fn_mapped(pair.pred.codes, fn_compose(pair.p_union, rank))


def fn_pos_label(pos_int: Int, text_at: Int, text_length: Int) -> FnClasses:
    """The one-label list `[pos_label]` (`mx_list_labels([pos_label], "pos_label")`; its float refusal is the
    schema's): a TEXT value when the caller lent a str (`text_at` != 0), else the int word."""
    if text_at != 0:
        var c = FnClasses(True)
        c.append_text(text_at, text_length)
        return c^
    var c = FnClasses(False)
    c.append_int(Int64(pos_int))
    return c^


def fn_binary_set(c: FnClasses) -> Bool:
    """`classes in ([0], [1], [-1], [0, 1], [-1, 1])` for integer labels (`mx_pos_label_ok`); False for TEXT."""
    if c.text:
        return False
    var k = c.count()
    if k == 1:
        var v = c.ints[0]
        return v == 0 or v == 1 or v == -1
    if k == 2:
        return (c.ints[0] == 0 or c.ints[0] == -1) and c.ints[1] == 1
    return False


def fn_curve_pos(classes: FnClasses, given: Bool, pos_int: Int, text_at: Int, text_length: Int) raises -> FnClasses:
    """THE pos_label RULE OF THE BINARY CURVES (`mx_pos_label`, scikit-learn's `_check_pos_label_consistency`), one body
    for roc_curve, det_curve, ranking_report, precision_recall_curve's options route (metrics/metrics_fn_entry.mojo,
    metrics/metrics_fn_scores.mojo), confusion_matrix_at_thresholds and calibration_curve (lane w550-a6:
    metrics/metrics_fn_thresholds.mojo; the three copies the entries held are folded here, the same words): None
    (`given` False) takes 1 for the integer classes [0], [1], [-1], [0, 1] or [-1, 1], refused in its words otherwise;
    a given label (`fn_pos_label`: the int word or the lent str) must be of y_true's kind. Once per call."""
    if not given:
        if not fn_binary_set(classes):
            var shown = fn_list_text(classes)  # "[0, 2]", which scikit-learn prints as a set
            raise Error("ValueError: y_true takes value in {" + String(shown[byte=1 : shown.byte_length() - 1])
                        + "} and pos_label is not specified: "
                        + "either make y_true take value in {0, 1} or {-1, 1} or pass pos_label explicitly.")
        var one = FnClasses(False)
        one.append_int(1)
        return one^
    var pos = fn_pos_label(pos_int, text_at, text_length)
    if pos.text != classes.text:
        raise Error("ValueError: pos_label must use the same type as y_true")
    return pos^


def fn_flag_table(classes: FnClasses, pos: FnClasses) -> List[Int32]:
    """1 for the class equal to the one label of `pos`, else 0 (`mx_map_eq` / `mc_map_equal`); classes long."""
    var table = List[Int32](capacity=max(classes.count(), 1))
    for c in range(classes.count()):  # small-loop(the classes)
        table.append(Int32(1) if classes.text == pos.text and classes.cmp(c, pos, 0) == 0 else Int32(0))
    return table^


# ---- raw int32 labels (the cuML-backed entries: accuracy's default, the cluster table)


def fn_i32_range_text(name: String) -> String:
    """The refusal of int64 labels outside int32 (host labels here, lent ones in metrics/metrics_fn_lent.mojo)."""
    return ("ValueError: mojolearn metrics: " + name + " does not fit in int32; labels are read "
            + "as 32-bit integers, so relabel them to values in [-2**31, 2**31)")


def fn_i32_shape(n: Int, cols: Int, name: String) raises:
    """`mc_i32_1d`'s shape rule: a vector or an (n, 1) column, not empty."""
    if cols > 1:
        raise Error("ValueError: mojolearn metrics: " + name + " must be 1-D, got shape (" + String(n) + ", " + String(cols) + ")")
    if n == 0:
        raise Error("ValueError: mojolearn metrics: " + name + " is empty")


def fn_i32_labels(address: Int, dtype: Int, n: Int, cols: Int, name: String, mut held: List[Int32]) raises -> Int:
    """`mc_i32_1d(x, name)` (bindings/mcls_common_unpack.mojo:643-687): a vector or an (n, 1) column (`cols` the
    array's second extent), not empty, integer labels that fit int32, read in place (int32) or narrowed once in
    parallel (int64, core/admitted_ids.mojo `admitted_narrow_i32`). Lane w935a: whole numbers in a float array are those
    labels (`_whole_i32`) and TEXT labels their codes in sorted order (`fn_lab`), as scikit-learn's cluster metrics
    encode both (LabelEncoder, numpy.unique); each caller reads a vector's partition alone, never one vector's values
    against another's (accuracy_score's float and TEXT sides take their own routes before this). A float that is no
    whole number of int32 is refused. Answers the int32 words' address (`held` keeps a copy made here alive)."""
    fn_i32_shape(n, cols, name)
    if dtype == MEMBER_I32:
        return address
    if dtype == MEMBER_I64:
        held = List[Int32](unsafe_uninit_length=max(n, 1))  # every word is written by the narrowing
        if not admitted_narrow_i32(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address), n,
                                   MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))):
            raise Error(fn_i32_range_text(name))
        return Int(held.unsafe_ptr())
    if dtype == MEMBER_LABELS_TEXT:
        var lab = fn_lab(address, dtype, n, name)
        swap(held, lab.codes)
        return Int(held.unsafe_ptr())
    if dtype != MEMBER_F32 and dtype != MEMBER_F64:
        raise Error("ValueError: mojolearn metrics: " + name + " must be an integer label array, got dtype code "
                    + String(dtype) + "; the ported kernels take int32 labels")
    held = List[Int32](unsafe_uninit_length=max(n, 1))  # every word is written by the pass, or the call is refused
    var whole: Bool
    if dtype == MEMBER_F32:
        whole = _whole_i32[DType.float32](address, n, Int(held.unsafe_ptr()))
    else:
        whole = _whole_i32[DType.float64](address, n, Int(held.unsafe_ptr()))
    if not whole:
        raise Error("ValueError: mojolearn metrics: " + name + " must be an integer label array, got "
                    + ("<f4" if dtype == MEMBER_F32 else "<f8") + " with a value that is no whole number of int32; "
                    + "the ported kernels take int32 labels")
    return Int(held.unsafe_ptr())


def _whole_i32[T: DType](address: Int, n: Int, dst: Int) -> Bool:
    """The `n` float labels at `address` as int32 words at `dst`; False when one is no whole number of int32 (a NaN or an
    infinity is none). Once per float label vector per call, split over the host's workers."""
    var tasks = host_predict_task_count_work(n, n * 4)
    var chunk = host_predict_chunk(n, tasks)
    var refused = List[UInt8](length=max(tasks, 1), fill=UInt8(0))
    var flags = Int(refused.unsafe_ptr())

    def _rows(t: Int) {imm address, imm n, imm dst, imm chunk, imm flags}:
        var src = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address)
        var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var fits = True
        for r in range(lo, hi):  # native input marshaling: this task's rows
            var v = Float64(src[unsafe_offset=r])
            if v >= -2147483648.0 and v <= 2147483647.0 and Float64(Int(v)) == v:
                words[unsafe_offset=r] = Int32(Int(v))
            else:
                fits = False
        if not fits:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=flags)[unsafe_offset=t] = UInt8(1)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    for t in range(len(refused)):  # small-loop(the workers' tasks)
        if refused[t] != UInt8(0):
            return False
    return True
