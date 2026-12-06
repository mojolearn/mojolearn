# SPDX-License-Identifier: Apache-2.0
"""THE LABELS OF A CLASSIFIER'S PARTIAL FIT (lane P3 M-MLPSEQ, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 2.2: "MLPClassifier
.partial_fit; LSTMClassifier, GRUClassifier, RNNClassifier .partial_fit: `classes=` ... the member keeps the class
table from the first call"). No Python: the Python doors' rules, moved into core so every adapter reaches the same
body (ONE BODY: the Python doors switch to it in the Python pass, C_LIBRARY_PASS3_SPEC.md 7.4).

A partial fit codes every batch against the classes of the FIRST call, never against the batch's own labels (a batch
encoded alone would give another batch's codes other meanings). Two rules, the estimator's schema chooses:

  * the partial_fit method TAKES `classes=` (MLPClassifier; bindings/member_mlp_boundary_door.mojo `xseq_mlp`
    :843-868): the first call (no class table kept) needs it ("ValueError: classes must be provided on the first
    MLPClassifier.partial_fit call"); the table is the encoder's classes of `classes` (sorted, unique); a later call
    that gives it again must give the same classes ("ValueError: classes must match the first partial_fit call",
    Python's list equality of the class keys: 0 == 0.0, so numeric classes compare by value) and keeps the first
    table; y is coded against the table.
  * the partial_fit takes no `classes` (the recurrent classifiers; bindings/member_rnn_boundary_door.mojo `_rnn_fit_op`
    :761-770 over bindings/xseq_neural_native_door.mojo `_rnn_target` / `_codes_against`): the first call's own
    labels fix the table (encoded as a fit encodes them); a later call codes y against it.
In both, a label of y that is not in the table is refused in the doors' words (`_codes_against` :520-523: "ValueError:
y holds the label <repr>, which is not one of the fitted classes <repr(classes_)>").

THE C FORM OF `classes=` (a partial_fit keyword of mojolearn_member_fit, read by name from the fit keywords): an
ARRAY or NUMBERS value (numbers: their float64 values; when y holds integer labels and every class is whole, the
classes are int64, as np.unique of an int y gives them), or a TEXT value holding TEXT labels joined by "\\x1f" (the
unit separator, as a DICT's text keys travel: capi/mojolearn_core.h MOJOLEARN_VALUE_DICT) for a TEXT y; None (or
absent) is not given.

COST (Care): once per partial_fit call, never per row in a serial loop: the classes' encoding (a handful of values),
one table compare, the lookup of y's labels (member_labels_codes: split over the host's workers) and one scan of the
codes for a missing label, split over the host's workers too. Only on the refusal path is the batch encoded alone,
so the refusal names the first missing label in the encoder's sorted order, as the door's loop over its own classes
names it (lane AUDIT-P3-M-MLPSEQ: it named the first missing ROW's label), and the classes are printed as NumPy
prints that array (core/numpy_array_repr.mojo: padding, wrapping, the dtype word). A continued call copies the kept
table (a handful of words) for the record. Nothing per epoch, per batch or per step.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT, member_labels_encode, member_labels_codes
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_TEXT,
)
from core.member_schema_text import schema_float_repr, schema_repr_text
from core.numpy_array_repr import numpy_int_array_repr, numpy_float_array_repr, numpy_text_array_repr

comptime _LAYOUT_MASK = 255
comptime _UNIT_SEPARATOR = 31


def member_partial_labels(kept: List[MemberLabels], takes_classes: Bool, fit_keys: List[String],
                          fit_values: List[SchemaValue], y: MemberMatrix, est: String,
                          mut codes: List[Int32]) raises -> MemberLabels:
    """The class table of this partial fit (module note) and y's codes against it into `codes` (sized here).
    `kept`: the state's record labels (empty: no labelled fit yet); `takes_classes`: the estimator's partial_fit
    takes `classes=` (its schema method lists the keyword "classes": `member_partial_takes_classes`). The caller
    keeps the returned table for the record (the same classes on a continued call)."""
    var given = -1
    for k in range(len(fit_keys)):  # small-loop(the partial_fit keywords: a handful, once per call)
        if fit_keys[k] == "classes" and fit_values[k].kind != SCHEMA_VALUE_NONE:
            given = k
    var continuing = len(kept) > 0
    var table: MemberLabels
    if takes_classes:
        if not continuing and given < 0:
            raise Error("ValueError: classes must be provided on the first " + est + ".partial_fit call")
        if given >= 0:
            var fresh = _classes_table(fit_values[given], y, est)
            if continuing:
                if not _same_classes(fresh, kept[0]):
                    raise Error("ValueError: classes must match the first partial_fit call")
                table = kept[0].copy()
            else:
                table = fresh^
        else:
            table = kept[0].copy()
    else:
        if given >= 0:
            # the recurrent partial_fit has no `classes` argument (Python: "partial_fit() got an unexpected keyword
            # argument 'classes'"); the schema refuses an unknown keyword before this, this is the guard
            raise Error("TypeError: " + est + ".partial_fit() got an unexpected keyword argument 'classes'")
        if not continuing:
            # the first call's own labels fix the classes, encoded as a fit encodes them
            return member_labels_encode(y, est, codes)
        table = kept[0].copy()
    member_labels_codes(table, y, est, codes)
    if _first_missing(codes) >= 0:
        _refuse_missing(table, y, est, takes_classes)
    return table^


def member_partial_takes_classes(e: SchemaEstimator) -> Bool:
    """The estimator's partial_fit method takes the keyword `classes` (core/schema/mlp.json MLPClassifier.partial_fit
    "params"). One pass over the methods and that method's keywords, once per partial_fit on labels."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods)
        if e.methods[i].name != "partial_fit":
            continue
        for k in range(len(e.methods[i].params)):  # small-loop(the partial_fit keywords)
            if e.methods[i].params[k].name == "classes":
                return True
    return False


def member_partial_classes_refused(fit_keys: List[String], fit_values: List[SchemaValue]) raises:
    """A partial fit on class CODES (classes = the class count) given `classes=` as well: refused in words, never
    ignored (the codes carry their count; `classes=` goes with labels). One pass over the keywords."""
    for k in range(len(fit_keys)):  # small-loop(the partial_fit keywords)
        if fit_keys[k] == "classes" and fit_values[k].kind != SCHEMA_VALUE_NONE:
            raise Error("TypeError: mojolearn core C API: classes= goes with labels (classes = "
                + "MOJOLEARN_CLASSES_LABELS); a partial fit on class codes gives their count instead")


def _classes_table(value: SchemaValue, y: MemberMatrix, est: String) raises -> MemberLabels:
    """The encoder's classes of the `classes=` value (module note: THE C FORM). Once per call."""
    var scratch = List[Int32]()
    if value.kind == SCHEMA_VALUE_TEXT:
        # TEXT labels joined by the unit separator, as NUL-ended values in one buffer (the TEXT y form)
        var bytes = value.text.as_bytes()
        var packed = List[UInt8](capacity=len(bytes) + 1)
        var count = 1
        for b in range(len(bytes)):  # small-loop(the bytes of the classes argument)
            if Int(bytes[b]) == _UNIT_SEPARATOR:
                packed.append(UInt8(0))
                count += 1
            else:
                packed.append(bytes[b])
        packed.append(UInt8(0))
        var text_view = MemberMatrix(Int(packed.unsafe_ptr()), count, 1, MEMBER_LABELS_TEXT)
        var text_table = member_labels_encode(text_view, est, scratch)
        _ = len(packed)  # read through the view above
        return text_table^
    if value.kind != SCHEMA_VALUE_ARRAY and value.kind != SCHEMA_VALUE_NUMBERS:
        raise Error("TypeError: mojolearn core C API: " + est + ".partial_fit takes classes= as an array of labels "
            + "(or TEXT labels joined by '\\x1f'), not a value of kind " + String(value.kind))
    var n = len(value.numbers)
    if n == 0:
        raise Error("ValueError: y is empty")  # the door's label encoder's words for an empty label array
    var y_dtype = y.dtype & _LAYOUT_MASK
    var whole = y_dtype == MEMBER_I32 or y_dtype == MEMBER_I64
    if whole:
        for i in range(n):  # small-loop(the classes argument: a handful of values)
            var v = value.numbers[i]
            if not (v == v) or v != Float64(Int(v)) or v < -9.2e18 or v > 9.2e18:
                whole = False
    if whole:
        var ints = List[Int64](capacity=n)
        for i in range(n):  # small-loop(the classes argument)
            ints.append(Int64(Int(value.numbers[i])))
        var int_table = member_labels_encode(MemberMatrix(Int(ints.unsafe_ptr()), n, 1, MEMBER_I64), est, scratch)
        _ = len(ints)  # read through the view above
        return int_table^
    var floats = value.numbers.copy()
    var float_table = member_labels_encode(MemberMatrix(Int(floats.unsafe_ptr()), n, 1, MEMBER_F64), est, scratch)
    _ = len(floats)  # read through the view above
    return float_table^


def _number_at(labels: MemberLabels, c: Int) -> Float64:
    """Class c of a numeric table as a float64 (int64 words or float64 bit patterns)."""
    if labels.dtype == MEMBER_I64:
        return Float64(Int(Int64(labels.words[c])))
    return bitcast[DType.float64](labels.words[c])


def _utf8(bytes: List[UInt8]) raises -> String:
    """The UTF-8 text of `bytes` (one label, its NUL left out). Once per refusal."""
    if len(bytes) == 0:
        return String("")
    var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr())),
                    length=len(bytes))
    var text = String(from_utf8=span)
    _ = len(bytes)  # read through the span above
    return text


def _same_classes(a: MemberLabels, b: MemberLabels) -> Bool:
    """Python's list equality of the two class key lists (module note): TEXT by bytes, numbers by value."""
    if a.count() != b.count() or a.is_text() != b.is_text():
        return False
    if a.is_text():
        if len(a.text) != len(b.text):
            return False
        for i in range(len(a.text)):  # small-loop(the bytes of the classes, once per call that gives them)
            if a.text[i] != b.text[i]:
                return False
        return True
    for c in range(a.count()):  # small-loop(the classes, once per call that gives them)
        if _number_at(a, c) != _number_at(b, c):
            return False
    return True


def _first_missing(codes: List[Int32]) -> Int:
    """The first row whose code is -1 (a label the table does not hold), -1 for none; split over the host's
    workers (each task its first miss, the lowest wins)."""
    var n = len(codes)
    if n == 0:
        return -1
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var firsts = List[Int](length=tasks, fill=-1)
    var src = codes.unsafe_ptr()
    var fp = firsts.unsafe_ptr()

    def task(t: Int) {imm src, imm fp, imm n, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native input marshaling: this task's codes
            if src[i] < 0:
                fp[t] = i
                return

    if tasks <= 1:
        task(0)
    else:
        host_parallelize(task, tasks)
    var first = -1
    for t in range(tasks):  # worker summaries after the join, not a data pass
        if firsts[t] >= 0 and (first < 0 or firsts[t] < first):
            first = firsts[t]
    _ = len(codes)  # read through `src` above
    return first


def _text_at(labels: MemberLabels, c: Int) raises -> String:
    """TEXT class c as a String (its bytes without the NUL). Refusal texts only."""
    var one = labels.text_item(c)
    _ = one.pop()  # its NUL
    return _utf8(one)


def _equal_class(a: MemberLabels, i: Int, b: MemberLabels, j: Int) raises -> Bool:
    """Python's == of class i of `a` and class j of `b` as the door's dict lookup tests it (1 == 1.0; a str never
    equals a number). Refusal path only."""
    if a.is_text() or b.is_text():
        if not (a.is_text() and b.is_text()):
            return False
        return _text_at(a, i) == _text_at(b, j)
    return _number_at(a, i) == _number_at(b, j)


def _class_repr(labels: MemberLabels, c: Int) raises -> String:
    """Python's repr of class c as `tolist()` gives it (the door's `_repr(own[j])`): an int, a float (a float32 y's
    label widened, as tolist widens it) or a str."""
    if labels.is_text():
        return schema_repr_text(_text_at(labels, c))
    if labels.dtype == MEMBER_I64:
        return String(Int(Int64(labels.words[c])))
    return schema_float_repr(_number_at(labels, c))


def _classes_repr(labels: MemberLabels, y_dtype: Int, from_classes: Bool) raises -> String:
    """NumPy's repr of the fitted classes (the door's `_repr(classes_)`, core/numpy_array_repr.mojo). The classes
    array keeps the dtype of what it was encoded from (bindings/neural_labels_native_pack.mojo: the labels' own
    dtype): `classes=` (`from_classes`, a list of numbers: int64 or float64, no dtype word), else y's (an int32 y
    prints ", dtype=int32", a float32 y its float32 digits and ", dtype=float32"); TEXT classes a '<U<w>' str array.
    Once per refusal."""
    var n = labels.count()
    if labels.is_text():
        var texts = List[String](capacity=n)
        for c in range(n):  # small-loop(the classes, once per refusal)
            texts.append(_text_at(labels, c))
        return numpy_text_array_repr(texts)
    if labels.dtype == MEMBER_I64:
        var ints = List[Int64](capacity=n)
        for c in range(n):  # small-loop(the classes, once per refusal)
            ints.append(Int64(labels.words[c]))
        var int_word = String("dtype=int32") if (not from_classes and y_dtype == MEMBER_I32) else String("")
        return numpy_int_array_repr(ints, int_word)
    var floats = List[Float64](capacity=n)
    for c in range(n):  # small-loop(the classes, once per refusal)
        floats.append(_number_at(labels, c))
    return numpy_float_array_repr(floats, not from_classes and y_dtype == MEMBER_F32)


def _refuse_missing(table: MemberLabels, y: MemberMatrix, est: String, from_classes: Bool) raises:
    """THE DOOR'S REFUSAL of a batch label outside the classes (bindings/xseq_neural_native_door.mojo `_codes_against`
    :499-523): the batch's own distinct labels in the encoder's (sorted) order, each looked up among the classes; the
    FIRST missing one in that order is named (not the first missing row: lane AUDIT-P3-M-MLPSEQ, the row order named
    another label when two were missing). Once per refusal: the batch encoded alone, its classes compared. Raises."""
    var scratch = List[Int32]()
    var batch = member_labels_encode(y, est, scratch)
    for k in range(batch.count()):  # small-loop(the batch's distinct labels, once per refusal)
        var found = False
        for c in range(table.count()):  # small-loop(the classes)
            if _equal_class(batch, k, table, c):
                found = True
                break
        if not found:
            raise Error("ValueError: y holds the label " + _class_repr(batch, k) + ", which is not one of the fitted "
                + "classes " + _classes_repr(table, y.dtype & _LAYOUT_MASK, from_classes))
    # every distinct label is a class yet a code was -1: the lookup and the table disagree (never expected)
    raise Error("RuntimeError: mojolearn core: " + est + ".partial_fit could not code a label of y among its classes "
        + _classes_repr(table, y.dtype & _LAYOUT_MASK, from_classes))
