# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABELS OF A CLASSIFIER'S PARTIAL FIT, ONCE, IN CORE (lane M-NB and lane P3 M-MLPSEQ, 2026-12-06; merged into ONE
file by lane W1C-CORE, orchestrator's decision (j) and audit-p3-m-mlpseq's MERGE NOTE; C_LIBRARY_PASS3_SPEC.md 2.2:
"partial_fit of GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB, MLPClassifier; LSTMClassifier,
GRUClassifier, RNNClassifier: `classes=` has no C form"). Python-free.

A partial fit codes EVERY batch against the classes of the FIRST call, never against the batch's own labels (a batch
encoded alone would give another batch's codes other meanings). Two rules, the estimator's schema chooses:

  * the partial_fit method TAKES `classes=` (its input "classes:labels[k]?", SCHEMA_INPUT_CLASSES: the five naive
    Bayes classes and MLPClassifier): the first call must give it; a later call may repeat it only unchanged; the
    table is the encoder's classes of `classes` (sorted, unique); y is coded against it. Two entries with their
    doors' words: `member_partial_classes_codes` (the naive Bayes door, bindings/prep_classify_common_door.mojo:656
    `partial_codes` / :594 `partial_walk`) and `member_partial_labels` with `takes_classes` (MLPClassifier,
    bindings/member_mlp_boundary_door.mojo `xseq_mlp` :843-868);
  * the partial_fit takes no `classes` (the recurrent classifiers; bindings/member_rnn_boundary_door.mojo
    `_rnn_fit_op` :761-770 over bindings/xseq_neural_native_door.mojo `_rnn_target` / `_codes_against`): the first
    call's own labels fix the table (encoded as a fit encodes them); a later call codes y against it
    (`member_partial_labels` without `takes_classes`).

THE C FORM OF `classes=`. It travels as the partial_fit method's KEYWORD `classes` (mojolearn_member_fit's keywords:
no new argument), with y the caller's labels (`classes` = MOJOLEARN_CLASSES_LABELS, numeric or TEXT as for a fit).
The host door takes it out of the keywords (`member_partial_classes_split`) ONLY for a partial_fit whose schema lists
the input (`member_partial_takes_classes`); any other estimator's reader refuses `classes` as an unexpected keyword,
as Python does. Its value:
    - MOJOLEARN_VALUE_INTEGERS (decision (c): `SchemaValue.exact`, the int64 elements): exact integer classes;
    - MOJOLEARN_VALUE_ARRAY or _NUMBERS: numeric labels (float64 elements; integral values with an integer y are
      kept as integers, so classes_ has y's kind, as numpy's unique of an int array; a non-integral or non-finite
      value is refused by the encoder in the Python door's words; with an integer y, a whole value of magnitude
      2**53 or more is refused in words, since a float64 element cannot say which int64 the caller meant (AUDIT
      M-NB); the exact form is the INTEGERS value);
    - MOJOLEARN_VALUE_TEXT: text labels, the values joined by "\\x1f" (the unit separator, the form of a DICT's text
      keys and of a named estimator list);
    - MOJOLEARN_VALUE_NONE (or the keyword left out): not given.
Class CODES with their count (classes > 0) keep their path unchanged (nothing here runs); a `classes` keyword given
with codes is refused in words, never ignored (`member_partial_classes_refused`).

ONE BODY (audit-p3-m-mlpseq MERGE NOTE): one reading of the classes value (`_given_view`, with NB's 2**53 bound),
one exact equality (`_equal` / `_same`, Python's `int == float`), one detection of an unknown label (`_unknown_count`,
row tasks), one repr of a class (`_repr`); two TEXT front-ends only, each its door's words (`_refuse_batch` the naive
Bayes door's Python list of sorted reprs, `_refuse_missing` the neural door's one label and NumPy array).

Cost: per partial_fit call, ONE binary search per label over the K classes (core/member_labels.mojo
`member_labels_codes`, split over the host's row tasks) and one pass counting the unknown codes (row tasks too); the
first call also encodes `classes` (K values). Nothing is copied per step: a later call reads the record's table in
place and keeps it; a later call that repeats `classes` unchanged pays K compares against that table (`_given_is`: no
encode, sort or allocation; AUDIT M-NB). The refusal paths (once, then the call raises) encode the batch to name its
unknown labels, as the doors' walks do.
"""
from std.memory import bitcast
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import (
    MemberLabels, MEMBER_LABELS_TEXT, member_labels_encode, member_labels_codes, MEMBER_LABELS_ANY_NUMBER,
    member_labels_indicator, member_labels_codes_columns,  # w520-s2-audit: MultiOutputClassifier.partial_fit (`member_partial_classes_outputs`)
)
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_INPUT_CLASSES,
)
from core.member_schema_text import schema_repr_text, schema_float_repr
from core.numpy_array_repr import numpy_int_array_repr, numpy_float_array_repr, numpy_text_array_repr
from core.numpy_array_repr import numpy_float_array_str, numpy_int_array_str, numpy_shown, numpy_str_layout
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: The partial_fit keyword that carries scikit-learn's `classes=` on the C path (module note).
comptime MEMBER_PARTIAL_CLASSES_KEY = "classes"
#: The separator of TEXT classes inside the one TEXT value (module note).
comptime _UNIT_SEPARATOR = UInt8(31)
comptime _TWO_53 = 9007199254740992.0
comptime _LAYOUT_MASK = 255

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


# ---- the schema marker and the keyword


def member_partial_takes_classes(e: SchemaEstimator) -> Bool:
    """The estimator's partial_fit lists the `classes` input (SCHEMA_INPUT_CLASSES, "classes:labels[k]?": the ONE
    marker of both rules; audit-p3-m-mlpseq MERGE NOTE). One pass over the estimator's methods, once per partial_fit
    that names `classes` or runs on labels."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods)
        if e.methods[i].name == "partial_fit":
            return (e.methods[i].inputs & SCHEMA_INPUT_CLASSES) != 0
    return False


def member_partial_classes_named(fit_keys: List[String]) -> Bool:
    """Whether the partial_fit keywords name `classes`. One pass over the call's keywords (a handful), once per
    partial_fit call given keywords; a call without keywords pays the empty loop."""
    for k in range(len(fit_keys)):  # small-loop(the call's keyword names)
        if fit_keys[k] == MEMBER_PARTIAL_CLASSES_KEY:
            return True
    return False


def member_partial_classes_split(fit_keys: List[String], fit_values: List[SchemaValue], mut rest_keys: List[String],
                                 mut rest_values: List[SchemaValue], mut given: List[SchemaValue]):
    """The partial_fit keywords without `classes` into `rest_keys` / `rest_values` (the caller's order kept), and
    the `classes` value into `given` (one entry; the last when a caller repeats it, as a dict keeps the last). Once per
    partial_fit call that names `classes` of an estimator whose partial_fit takes it; a copy of the handful of keyword
    values."""
    for k in range(len(fit_keys)):  # small-loop(the call's keyword names)
        if fit_keys[k] == MEMBER_PARTIAL_CLASSES_KEY:
            given.clear()
            given.append(fit_values[k].copy())
        else:
            rest_keys.append(fit_keys[k].copy())
            rest_values.append(fit_values[k].copy())


def member_partial_classes_refused(given: List[SchemaValue], est: String) raises:
    """A partial fit on class CODES (classes = the class count) given `classes=` as well: refused in words, never
    ignored (the codes carry their count; `classes=` goes with labels). One length test on every other call."""
    if len(given) > 0 and given[0].kind != SCHEMA_VALUE_NONE:
        raise Error("TypeError: mojolearn core C API: " + est + ".partial_fit reads classes= with labels (classes = "
            + "MOJOLEARN_CLASSES_LABELS); class codes carry their class count")


# ---- the classes value (one reading for both rules)


def _given_view(value: SchemaValue, y_dtype: Int, est: String, mut ints: List[Int64], mut text: List[UInt8],
                empty_text: String, makes_table: Bool = True) raises -> MemberMatrix:
    """The `classes` value as a label vector the encoder reads (module note): an INTEGERS value's exact int64
    elements (`value.exact`, decision (c)); an ARRAY / NUMBERS value's float64 elements (as int64 when y is integral
    and every element is a whole number within 2**53: `ints`); or a TEXT value's "\\x1f"-joined values repacked
    NUL-ended (`text`). `empty_text`: the door's refusal of an empty classes value. Once per partial_fit call that
    gives `classes`."""
    if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_NUMBERS:
        var n = len(value.numbers)
        if n < 1 and len(value.exact) < 1:
            # np.unique of an empty classes gives none: the door's encoder refuses a target with no label
            raise Error(empty_text)
        if len(value.exact) > 0:
            # an exact int64 array (MOJOLEARN_VALUE_INTEGERS, decision (c)): the caller's integers as they are, any
            # magnitude (the 2**53 refusal below is for a float64 value only)
            ints = value.exact.copy()
            return MemberMatrix(Int(ints.unsafe_ptr()), len(ints), 1, MEMBER_I64)
        var integral = y_dtype == MEMBER_I32 or y_dtype == MEMBER_I64
        if integral:
            for i in range(n):  # small-loop(the given classes, once per call that gives them)
                var v = value.numbers[i]
                if not makes_table and v - v == 0.0 and (v >= _TWO_53 or v <= -_TWO_53):
                    # w49-native (job 0104 parity_a tail4 row 17): a LATER call's classes only compared with the
                    # fitted ones (`_same`: Python's list ==, exact between int and float, `_int_float_equal`), never
                    # made the table, so nothing is rounded into a class: kept as float64 and compared, refused in the
                    # doors' "must match" words when they differ (was this magnitude refusal, which only the FIRST
                    # call's table needs)
                    integral = False
                    continue
                if v - v == 0.0 and (v >= _TWO_53 or v <= -_TWO_53):
                    # AUDIT M-NB (2026-12-06): an integer y's class of magnitude 2**53 or more has no exact float64
                    # form (2**53 + 1 arrives as 2**53): it was kept as a float64 class and every int64 label was
                    # then narrowed to float64 by the lookup (core/member_labels.mojo `_code_at`), so 2**53 + 1 was
                    # coded as the class 2**53. Python's classes= is an exact int array. Refused, never rounded.
                    raise Error("ValueError: mojolearn core C API: " + est + ".partial_fit: classes holds "
                        + schema_float_repr(v) + ", a whole number of magnitude 2**53 or more, which a float64 "
                        + "classes value cannot carry exactly for integer labels: pass classes as an exact integer "
                        + "array (MOJOLEARN_VALUE_INTEGERS)")
                # NaN and the range first: Int(v) is read only for a finite value within 2**53
                var whole = v == v and v > -_TWO_53 and v < _TWO_53 and v == Float64(Int(v))
                if not whole:
                    integral = False  # float classes; the scan goes on for the magnitude refusal above
        if integral:
            ints = List[Int64](capacity=n)
            for i in range(n):  # small-loop(the given classes)
                ints.append(Int64(Int(value.numbers[i])))
            return MemberMatrix(Int(ints.unsafe_ptr()), n, 1, MEMBER_I64)
        return MemberMatrix(Int(value.numbers.unsafe_ptr()), n, 1, MEMBER_F64)
    if value.kind == SCHEMA_VALUE_TEXT:
        var bytes = value.text.as_bytes()
        text = List[UInt8](capacity=len(bytes) + 1)
        var count = 1
        for b in range(len(bytes)):  # small-loop(the bytes of the given TEXT classes, once per call)
            if bytes[b] == _UNIT_SEPARATOR:
                text.append(UInt8(0))
                count += 1
            else:
                text.append(bytes[b])
        text.append(UInt8(0))
        return MemberMatrix(Int(text.unsafe_ptr()), count, 1, MEMBER_LABELS_TEXT)
    raise Error("TypeError: mojolearn core C API: " + est + ".partial_fit takes classes as an INTEGERS, ARRAY or "
        + "NUMBERS value (numeric labels), a TEXT value (text labels joined by the unit separator \\x1f) or NONE")


def _given_table(value: SchemaValue, y_dtype: Int, est: String, empty_text: String,
                 makes_table: Bool) raises -> MemberLabels:
    """The encoder's classes of the `classes` value (`_given_view`, then the one encoder). Once per call that gives
    a classes value the record does not already hold."""
    var ints = List[Int64]()
    var text = List[UInt8]()
    var view = _given_view(value, y_dtype, est, ints, text, empty_text, makes_table)
    var scratch = List[Int32]()
    var encoded = member_labels_encode(view, est, scratch)
    _ = len(ints)  # read through `view` by the encoder above
    _ = len(text)
    return encoded^


def member_labels_given_order(value: SchemaValue, y_dtype: Int, est: String) raises -> MemberLabels:
    """THE CLASSES OF A LABEL TRANSFORMER GIVEN `classes=` (lane parity-large-a; MultiLabelBinarizer, origin/main
    bindings/prep_labels_native_door.mojo:1461-1464 `_mlb_fit`: `_classes = list(classes)`, classes_ the list AS GIVEN,
    neither sorted nor made unique, the fit's y not read for them; its transform's lookup `{c: i for i, c in
    enumerate(classes)}`, a duplicated class answering its LAST index). The value is read as partial_fit's `classes=`
    (`_given_view`: INTEGERS, ARRAY / NUMBERS, or TEXT joined by "\\x1f"). TEXT classes: the given values in their
    order (the TEXT lookup already answers a table index, the last of a duplicate: core/str_labels_table.mojo
    `str_classes`). Numeric classes: the given words in their order plus the encoder's sorted distinct classes and,
    per sorted class, its last given index (core/member_labels.mojo MemberLabels' given-order fields). Once per fit."""
    var ints = List[Int64]()
    var text = List[UInt8]()
    var view = _given_view(value, y_dtype, est, ints, text,
                           "ValueError: mojolearn core: " + est + " classes holds no class; pass classes=None")
    var labels = member_labels_in_order(view, est)
    _ = len(ints)  # read through `view` above
    _ = len(text)
    return labels^


def member_labels_in_order(view: MemberMatrix, est: String) raises -> MemberLabels:
    """Classes AS GIVEN, in their order (`member_labels_given_order`'s body; lane parity-large-a round 2: also the
    restore of a saved label transformer's classes_, core/member_host_door.mojo `member_host_labels_restore`, so a
    MultiLabelBinarizer saved with unsorted given classes keeps their order): `view` n values (int64, float64 or
    NUL-ended TEXT, one after another). Once per fit or restore."""
    var n = view.rows
    if view.dtype == MEMBER_LABELS_TEXT:
        var offsets = List[UInt64](capacity=n)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data)
        var at = 0
        for _ in range(n):  # small-loop(the given classes, once per fit)
            offsets.append(UInt64(at))
            while src[unsafe_offset=at] != 0:  # small-loop(the bytes of one given class)
                at += 1
            at += 1  # its NUL
        var packed = List[UInt8](capacity=at)
        for b in range(at):  # small-loop(the bytes of the given classes, once per fit)
            packed.append(src[unsafe_offset=b])
        return MemberLabels(offsets^, packed^)
    var ranks = List[Int32]()
    var encoded = member_labels_encode(view, est, ranks, MEMBER_LABELS_ANY_NUMBER)
    var k = encoded.count()
    var words = List[UInt64](capacity=n)
    var order = List[Int32](length=k, fill=Int32(0))
    for i in range(n):  # small-loop(the given classes, once per fit): as given; each sorted class's last index
        var r = Int(ranks[i])
        words.append(encoded.words[r])
        order[r] = Int32(i)
    var dtype = encoded.dtype
    var sorted_words = encoded.words.copy()
    return MemberLabels(dtype, words^, sorted_words^, order^)


def member_labels_given_value(keys: List[String], values: List[SchemaValue]) -> Int:
    """The index of a non-None construction value `classes` among a state's named values (-1: not given or None).
    A scan of the state's few named values, once per fit of a label transformer only."""
    for i in range(len(keys)):  # small-loop(the state's named values)
        if keys[i] == MEMBER_PARTIAL_CLASSES_KEY and values[i].kind != SCHEMA_VALUE_NONE:
            return i
    return -1


# ---- one class: its text, its repr, its equality


def _text_of(labels: MemberLabels, c: Int) raises -> String:
    """TEXT class c as a String (its bytes without the NUL). Refusal texts only."""
    var start = Int(labels.words[c])
    var stop = Int(labels.words[c + 1]) - 1 if c + 1 < labels.count() else len(labels.text) - 1
    if stop <= start:
        return String("")
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(labels.text.unsafe_ptr())
                     + start), length=stop - start)
    var result = String(from_utf8=bytes)
    _ = len(labels.text)  # read through `bytes` above
    return result


def _number_at(labels: MemberLabels, c: Int) -> Float64:
    """Class c of a numeric table as a float64 (int64 words or float64 bit patterns). Refusal texts only."""
    if labels.dtype == MEMBER_I64:
        return Float64(Int(Int64(labels.words[c])))
    return bitcast[DType.float64](labels.words[c])


def _repr(labels: MemberLabels, c: Int) raises -> String:
    """Python's repr of class c as the doors' classes lists hold it (core/member_labels.mojo: int64 words are Python
    ints, float64 words Python floats, TEXT values Python str). Refusal texts only."""
    if labels.is_text():
        return schema_repr_text(_text_of(labels, c))
    if labels.dtype == MEMBER_I64:
        return String(Int(_I64P(unsafe_from_address=labels.address())[unsafe_offset=c]))
    return schema_float_repr(_F64P(unsafe_from_address=labels.address())[unsafe_offset=c])


def _list_str(labels: MemberLabels) raises -> String:
    """Python's str of the naive Bayes door's classes list ("[0, 1, 2]", "[0.0, 1.5]", "['a', 'b']": bindings/
    prep_classify_common_door.mojo:60 `cls_str`). Refusal texts only."""
    var shown = String("[")
    for c in range(labels.count()):  # small-loop(the classes, once per refusal)
        if c > 0:
            shown += ", "
        shown += _repr(labels, c)
    return shown + "]"


def _int_float_equal(whole: Int64, v: Float64) -> Bool:
    """Python's exact `int == float` (AUDIT M-NB: was the int widened to float64, so 2**53 + 1 == 2**53.0 held)."""
    if not (v == v and v >= -9223372036854775808.0 and v < 9223372036854775808.0):
        return False  # NaN, infinity, or beyond every int64
    if v != Float64(Int(v)):
        return False  # not a whole number
    return Int64(Int(v)) == whole


def _equal(a: MemberLabels, i: Int, b: MemberLabels, j: Int) raises -> Bool:
    """Python's == of class i of `a` and class j of `b` (1 == 1.0, exactly; a str never equals a number)."""
    if a.is_text() or b.is_text():
        if not (a.is_text() and b.is_text()):
            return False
        return _text_of(a, i) == _text_of(b, j)
    if a.dtype == MEMBER_I64 and b.dtype == MEMBER_I64:
        return _I64P(unsafe_from_address=a.address())[unsafe_offset=i] == _I64P(unsafe_from_address=b.address())[unsafe_offset=j]
    if a.dtype == MEMBER_I64:
        return _int_float_equal(_I64P(unsafe_from_address=a.address())[unsafe_offset=i], _F64P(unsafe_from_address=b.address())[unsafe_offset=j])
    if b.dtype == MEMBER_I64:
        return _int_float_equal(_I64P(unsafe_from_address=b.address())[unsafe_offset=j], _F64P(unsafe_from_address=a.address())[unsafe_offset=i])
    return _F64P(unsafe_from_address=a.address())[unsafe_offset=i] == _F64P(unsafe_from_address=b.address())[unsafe_offset=j]


def _classes_str(labels: MemberLabels) raises -> String:
    """NumPy's str of the classes ("[0 1 2]", "[0. 1.]", "['a' 'b']"), as an f-string of scikit-learn's prints
    `classes_`. Refusal texts only."""
    var n = labels.count()
    if labels.is_text():
        var at = numpy_shown(n)
        var words = List[String](capacity=len(at))
        for i in range(len(at)):  # small-loop(the shown classes, once per refusal)
            words.append(_repr(labels, at[i]))
        return numpy_str_layout(words, n)
    if labels.dtype == MEMBER_I64:
        var ints = List[Int64](capacity=n)
        for c in range(n):  # small-loop(the classes, once per refusal)
            ints.append(Int64(labels.words[c]))
        return numpy_int_array_str(ints)
    var floats = List[Float64](capacity=n)
    for c in range(n):  # small-loop(the classes, once per refusal)
        floats.append(_number_at(labels, c))
    return numpy_float_array_str(floats, False)


def member_warm_same_classes(fitted: MemberLabels, given: MemberLabels) raises:
    """MLPClassifier(warm_start=True)'s fit after a fit, and its every partial_fit (scikit-learn's `_validate_input`, its
    words): y must hold exactly the classes of the model, both lists in the encoder's order. Once per such call, before
    anything changes."""
    var same = fitted.count() == given.count()
    var c = 0
    while same and c < fitted.count():  # small-loop(the classes, once per warm fit)
        same = _equal(fitted, c, given, c)
        c += 1
    if not same:
        raise Error("ValueError: warm_start can only be used where `y` has the same classes as in the previous call to "
            + "fit. Previously got " + _classes_str(fitted) + ", `y` has " + _classes_str(given))


def _given_is(value: SchemaValue, table: MemberLabels) -> Bool:
    """Whether a LATER call's `classes` value is the record's classes value by value, in order (AUDIT M-NB, the
    per-step cost: scikit-learn's callers commonly pass the same classes on every partial_fit; each such call
    encoded them, sorting and allocating K labels, only to find them equal). The table is sorted and distinct, so a
    value equal to it element by element encodes to it: `list(given) == list(classes_)` holds without the encoder.
    K compares, no allocation, once per batch that repeats `classes`; False sends the call to the encoder and the
    doors' comparison (`_same`), which decide it in the doors' words. An int64 table takes only whole values within
    2**53 here (beyond, the encoder's refusal in `_given_view` decides), or the exact INTEGERS elements."""
    if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_NUMBERS:
        if table.is_text():
            return False
        if len(value.exact) > 0:
            if table.dtype != MEMBER_I64 or len(value.exact) != table.count():
                return False
            for c in range(table.count()):  # small-loop(the classes, once per batch that repeats them)
                if _I64P(unsafe_from_address=table.address())[unsafe_offset=c] != value.exact[c]:
                    return False
            return True
        if len(value.numbers) != table.count():
            return False
        var int_table = table.dtype == MEMBER_I64
        for c in range(table.count()):  # small-loop(the classes, once per batch that repeats them)
            var v = value.numbers[c]
            if int_table:
                if not (v > -_TWO_53 and v < _TWO_53) or not _int_float_equal(
                        _I64P(unsafe_from_address=table.address())[unsafe_offset=c], v):
                    return False
            elif _F64P(unsafe_from_address=table.address())[unsafe_offset=c] != v:
                return False
        return True
    if value.kind == SCHEMA_VALUE_TEXT:
        if not table.is_text() or table.count() < 1:
            return False
        var bytes = value.text.as_bytes()
        var count = table.count()
        var c = 0
        var at = Int(table.words[0])
        for b in range(len(bytes)):  # small-loop(the bytes of the given TEXT classes, once per batch)
            if bytes[b] == _UNIT_SEPARATOR:
                if table.text[at] != 0 or c + 1 >= count:
                    return False  # class c is longer than the value, or the value names more classes
                c += 1
                at = Int(table.words[c])
            else:
                if table.text[at] == 0 or table.text[at] != bytes[b]:
                    return False
                at += 1
        return c == count - 1 and table.text[at] == 0
    return False


def _same(a: MemberLabels, b: MemberLabels) raises -> Bool:
    """`list(a) == list(b)` (both doors' test: NB's :666, MLP's "classes must match"). Once per later call that
    gives a differing `classes`."""
    if a.count() != b.count():
        return False
    for c in range(a.count()):  # small-loop(the classes, once per call that repeats them)
        if not _equal(a, c, b, c):
            return False
    return True


def _unknown_count(codes: List[Int32]) -> Int:
    """The codes of -1 (a label outside the classes, core/member_labels.mojo `member_labels_codes`), counted over the
    host's row tasks. Once per partial_fit call on labels."""
    var n = len(codes)
    if n == 0:
        return 0
    var at = Int(codes.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var counts = List[Int](length=max(tasks, 1), fill=0)
    var counted = Int(counts.unsafe_ptr())

    def _rows(t: Int) {imm at, imm counted, imm n, imm chunk}:
        var cs = _I32P(unsafe_from_address=at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var found = 0
        for r in range(lo, hi):  # native input marshaling: this task's codes
            if cs[unsafe_offset=r] < 0:
                found += 1
        _IntP(unsafe_from_address=counted)[unsafe_offset=t] = found

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    var total = 0
    for t in range(len(counts)):  # small-loop(the row tasks' counts)
        total += counts[t]
    _ = len(codes)  # read through `at` above
    return total


# ---- the naive Bayes door's rule and words


def _refuse_batch(table: MemberLabels, y: MemberMatrix, rows: Int, est: String) raises:
    """THE NAIVE BAYES DOOR'S WALK on a batch that cannot be coded (bindings/prep_classify_common_door.mojo:594
    `partial_walk`): the batch encoded alone (the encoder's refusals first: a NaN, a continuous label), then its row
    count, then its labels outside the classes named, sorted by their repr as the door sorts them. Raises always."""
    var batch_codes = List[Int32]()
    var batch = member_labels_encode(y, est, batch_codes)
    if len(batch_codes) != rows:
        raise Error("mojolearn: X and y have different numbers of rows")
    var bad = List[String]()
    for k in range(batch.count()):  # small-loop(the batch's distinct labels, once per refusal)
        var found = False
        for c in range(table.count()):  # small-loop(the classes)
            if _equal(batch, k, table, c):
                found = True
                break
        if not found:
            bad.append(_repr(batch, k))
    # sorted(set(reprs)): the batch's classes are distinct, so their reprs are; Python sorts str by code point (the
    # UTF-8 byte order)
    for i in range(1, len(bad)):  # small-loop(the unknown labels: an insertion sort, once per refusal)
        var j = i
        while j > 0 and bad[j] < bad[j - 1]:  # small-loop(one insertion)
            var held = bad[j].copy()
            bad[j] = bad[j - 1].copy()
            bad[j - 1] = held^
            j -= 1
    var named = String("[")
    for i in range(len(bad)):  # small-loop(the unknown labels)
        if i > 0:
            named += ", "
        named += schema_repr_text(bad[i])
    named += "]"
    if len(bad) == 0:
        # every distinct label is a class yet a code was -1: the table and the lookup disagree (never expected)
        raise Error("RuntimeError: mojolearn core: " + est + ".partial_fit could not code a label of y among its "
            + "classes " + _list_str(table))
    raise Error("mojolearn: The target label(s) " + named + " in y do not exist in the initial classes "
        + _list_str(table))


def _codes(table: MemberLabels, y: MemberMatrix, rows: Int, est: String, mut codes: List[Int32]) raises:
    """The batch's int32 codes among `table` into `codes`: the lookup over row tasks, then the unknown count; a
    batch of another kind of label (text against numbers), of another row count, or with a label outside the classes
    goes to the naive Bayes door's walk, which refuses it in its words."""
    var text_y = (y.dtype & _LAYOUT_MASK) == MEMBER_LABELS_TEXT
    # no y goes to the walk too (AUDIT M-NB): its encoder says the door's "requires y to be passed" (the lookup's
    # shape check said "fits one target column")
    if text_y != table.is_text() or not y.given() or y.rows * y.cols != rows:
        _refuse_batch(table, y, rows, est)
    member_labels_codes(table, y, est, codes)
    if _unknown_count(codes) > 0:
        _refuse_batch(table, y, rows, est)


def member_partial_classes_codes(known: List[MemberLabels], given: List[SchemaValue], y: MemberMatrix, rows: Int,
                                 est: String, mut codes: List[Int32], mut table: List[MemberLabels]) raises -> Int:
    """A naive Bayes PARTIAL_FIT on labels (module note), the door's `partial_codes` in its order: `known` the
    record's classes (`MemberSchemaRecord.labels`: empty before the first labelled fit or partial fit), `given` the
    `classes` keyword (`member_partial_classes_split`; empty or NONE: not given), `y` the batch's labels, `rows` X's
    rows. Writes one int32 code per row into `codes` and, on the FIRST call only, the encoded classes into `table`
    (for the record: the caller keeps it as a fit's labels); a later call leaves `table` empty and the record's classes
    stand. Returns the class count (the member's `call.classes`). Refusals, in the door's words:
      - a first call without classes: "mojolearn: classes must be passed on the first call to partial_fit.";
      - classes that differ from the first call's: "mojolearn: `classes=[...]` is not the same as on last call to
        partial_fit, was: [...]";
      - a batch label outside the classes: "mojolearn: The target label(s) [...] in y do not exist in the initial
        classes [...]"."""
    member_partial_classes_table(known, given, y.dtype & _LAYOUT_MASK, est, table)
    if len(known) == 0:
        _codes(table[0], y, rows, est, codes)
        return table[0].count()
    _codes(known[0], y, rows, est, codes)
    return known[0].count()


def member_partial_classes_table(known: List[MemberLabels], given: List[SchemaValue], y_dtype: Int, est: String,
                                 mut table: List[MemberLabels]) raises:
    """The classes of `member_partial_classes_codes`, its first half (a batch whose labels lie in a device slot is coded
    against them there: core/member_partial_there.mojo): the first call's into `table`, a later call's `classes` held
    against the record's. `y_dtype`: the element type of the batch's labels."""
    var first = len(known) == 0
    var has = len(given) > 0 and given[0].kind != SCHEMA_VALUE_NONE
    if first and not has:
        raise Error("mojolearn: classes must be passed on the first call to partial_fit.")
    if has and not first and _given_is(given[0], known[0]):
        pass  # the record's classes repeated as they are (AUDIT M-NB): nothing encoded, sorted or allocated
    elif has:
        var encoded = _given_table(given[0], y_dtype, est,
                                   "ValueError: mojolearn: " + est + ".partial_fit: classes holds no label", first)
        if not first:
            if not _same(encoded, known[0]):
                raise Error("mojolearn: `classes=" + _list_str(encoded) + "` is not the same as on last call to "
                    + "partial_fit, was: " + _list_str(known[0]))
        else:
            table.append(encoded^)


# ---- the neural doors' rule and words (MLPClassifier's classes=, the recurrent classifiers' first labels)


def _classes_repr(labels: MemberLabels, y_dtype: Int, from_classes: Bool) raises -> String:
    """NumPy's repr of the fitted classes (the neural door's `_repr(classes_)`, core/numpy_array_repr.mojo). The
    classes array keeps the dtype of what it was encoded from (bindings/neural_labels_native_pack.mojo: the labels'
    own dtype): `classes=` (`from_classes`, a list of numbers: int64 or float64, no dtype word), else y's (an int32 y
    prints ", dtype=int32", a float32 y its float32 digits and ", dtype=float32"); TEXT classes a '<U<w>' str array.
    Once per refusal."""
    var n = labels.count()
    if labels.is_text():
        var texts = List[String](capacity=n)
        for c in range(n):  # small-loop(the classes, once per refusal)
            texts.append(_text_of(labels, c))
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
    """THE NEURAL DOOR'S REFUSAL of a batch label outside the classes (bindings/xseq_neural_native_door.mojo
    `_codes_against` :499-523): the batch's own distinct labels in the encoder's (sorted) order, each looked up among
    the classes; the FIRST missing one in that order is named (not the first missing row: lane AUDIT-P3-M-MLPSEQ).
    Once per refusal: the batch encoded alone, its classes compared. Raises."""
    var scratch = List[Int32]()
    var batch = member_labels_encode(y, est, scratch)
    for k in range(batch.count()):  # small-loop(the batch's distinct labels, once per refusal)
        var found = False
        for c in range(table.count()):  # small-loop(the classes)
            if _equal(batch, k, table, c):
                found = True
                break
        if not found:
            raise Error("ValueError: y holds the label " + _repr(batch, k) + ", which is not one of the fitted "
                + "classes " + _classes_repr(table, y.dtype & _LAYOUT_MASK, from_classes))
    # every distinct label is a class yet a code was -1: the lookup and the table disagree (never expected)
    raise Error("RuntimeError: mojolearn core: " + est + ".partial_fit could not code a label of y among its classes "
        + _classes_repr(table, y.dtype & _LAYOUT_MASK, from_classes))


def member_partial_labels(known: List[MemberLabels], takes_classes: Bool, given: List[SchemaValue], y: MemberMatrix,
                          est: String, mut codes: List[Int32], mut table: List[MemberLabels],
                          warm: Bool = False) raises -> Int:
    """A neural classifier's PARTIAL_FIT on labels (module note): `known` the record's classes (empty: no labelled
    fit yet); `takes_classes` the partial_fit takes `classes=` (MLPClassifier: `member_partial_takes_classes`);
    `warm`: MLPClassifier(warm_start=True), whose every batch, the first one too, must hold exactly the classes, as in
    scikit-learn (`_validate_input`: "1 1 1 check compat warm_start"; without the flag a batch may hold any of them);
    one encode of y a call, for such a model only;
    `given` its value (`member_partial_classes_split`; empty: not given). y's codes against the table go into `codes`
    (sized here); the FIRST call's table goes into `table` (the caller keeps it for the record; a later call leaves it
    empty: the record's table is read in place, never copied per step). Returns the class count."""
    var first = len(known) == 0
    if takes_classes:
        member_partial_labels_table(known, given, y.dtype & _LAYOUT_MASK, est, table)
    elif first:
        # the first call's own labels fix the classes, encoded as a fit encodes them
        table.append(member_labels_encode(y, est, codes))
        return table[0].count()
    if warm and (y.cols <= 1 or y.rows == 1):  # (a y of several columns is refused by the coding below, in its words)
        var held = member_labels_encode(y, est, codes)
        if first:
            member_warm_same_classes(table[0], held)
        else:
            member_warm_same_classes(known[0], held)
    var count: Int
    if first:
        member_labels_codes(table[0], y, est, codes)
        if _unknown_count(codes) > 0:
            _refuse_missing(table[0], y, est, takes_classes)
        count = table[0].count()
    else:
        member_labels_codes(known[0], y, est, codes)
        if _unknown_count(codes) > 0:
            _refuse_missing(known[0], y, est, takes_classes)
        count = known[0].count()
    return count


def member_partial_labels_table(known: List[MemberLabels], given: List[SchemaValue], y_dtype: Int, est: String,
                                mut table: List[MemberLabels]) raises:
    """The classes of `member_partial_labels` with `takes_classes`, its first half (core/member_partial_there.mojo codes a
    batch in a device slot against them): the first call's into `table`, a later call's `classes` held against the
    record's."""
    var has = len(given) > 0 and given[0].kind != SCHEMA_VALUE_NONE
    var first = len(known) == 0
    if first and not has:
        raise Error("ValueError: classes must be provided on the first " + est + ".partial_fit call")
    if has and not (not first and _given_is(given[0], known[0])):
        var fresh = _given_table(given[0], y_dtype, est, "ValueError: y is empty", first)
        if not first:
            if not _same(fresh, known[0]):
                raise Error("ValueError: classes must match the first partial_fit call")
        else:
            table.append(fresh^)


def member_partial_indicator(known: List[MemberLabels], given: List[SchemaValue], y: MemberMatrix, est: String,
                             mut codes: List[Int32], mut table: List[MemberLabels], takes_classes: Bool = True) raises -> Int:
    """`member_partial_labels` for a y that is a multilabel indicator (scikit-learn's MLPClassifier.partial_fit): the
    classes of such a y are its column indices, each of which must be in `classes=` of the first call. More classes than y
    has columns are taken, as scikit-learn takes them: classes_ is what was given and the network has one output a column
    (every later batch has the same columns: training/mlp_member.mojo). `codes` the batch's 0 / 1 truth, rows x columns.
    Returns the columns. The prediction's 0 / 1 words are read off the first two classes, so the column indices come first
    in the sorted classes (a negative or a fractional class before them is refused). `takes_classes` False (the recurrent
    classifiers, whose partial_fit has no `classes=`): the first call's columns are the classes."""
    if takes_classes or len(known) > 0 or (len(given) > 0 and given[0].kind != SCHEMA_VALUE_NONE):
        member_partial_labels_table(known, given, y.dtype & _LAYOUT_MASK, est, table)
    var columns = member_labels_indicator(y, est, codes)
    return member_partial_indicator_places(known, columns, est, table)


def member_partial_indicator_places(known: List[MemberLabels], columns: MemberLabels, est: String,
                                    mut table: List[MemberLabels]) raises -> Int:
    """The end of `member_partial_indicator`, of a batch whose truth is made (core/member_partial_there.mojo makes one in a
    device slot): its label indices `columns` among the classes, the record's or the first call's in `table` (none there:
    they are the classes)."""
    var first = len(known) == 0
    if first and len(table) == 0:
        table.append(columns.copy())
        return table[0].count()
    var held = table[0].copy() if first else known[0].copy()  # (a handful of words: one a label)
    var inside = 0  # the column indices found among the classes
    var leading = 0  # those at their own place
    for c in range(columns.count()):  # small-loop(the labels, once per partial_fit call on an indicator)
        for k in range(held.count()):  # small-loop(the classes)
            if _equal(columns, c, held, k):
                inside += 1
                leading += 1 if k == c else 0
    if inside != columns.count():
        raise Error("ValueError: `y` has classes not in `self.classes_`. `self.classes_` has " + _classes_str(held)
            + ". 'y' has " + _classes_str(columns) + ".")
    if leading != inside:
        raise Error("NotImplementedError: " + est + ".partial_fit on a label indicator takes classes that begin with the "
            + "column numbers 0 .. " + String(columns.count() - 1) + ", got " + _classes_str(held))
    return columns.count()


# ---- MultiOutputClassifier's rule (w520-s2-audit)


def member_partial_classes_outputs(known: List[MemberLabels], given: List[SchemaValue], y: MemberMatrix, rows: Int,
                                   est: String, mut codes: List[Int32], mut table: List[MemberLabels],
                                   mut counts: List[Int]) raises:
    """MultiOutputClassifier.partial_fit on labels (w520-s2-audit; scikit-learn 1.9.1 sklearn/multioutput.py
    `_MultiOutputEstimator.partial_fit`): `y` rows x outputs labels (a vector: one output), `known` the record's
    classes, one table per output (empty before the first call), `given` the `classes` keyword. The first call needs
    `classes` (scikit-learn's words); its table becomes every output's classes (the one difference from scikit-learn,
    whose `classes` is one array per output; the docstring says so) and goes into `table` for the record. A later call
    codes each output against its own table; a `classes` given again must equal it. Writes the int32 codes rows x
    outputs into `codes` and each output's class count into `counts` (`MemberCall.class_counts`). A label outside its
    output's classes is refused. Once per partial_fit call: one encode of `classes`, one coding pass per output."""
    var outputs = y.cols if (y.rows != 1 or rows == 1) else 1
    if outputs < 1:
        outputs = 1
    member_partial_outputs_table(known, given, y.dtype & _LAYOUT_MASK, outputs, est, table, counts)
    if len(known) == 0:
        if outputs == 1:
            member_labels_codes(table[0], y, est, codes)
        else:
            member_labels_codes_columns(table, y, est, codes)
    elif outputs == 1:
        member_labels_codes(known[0], y, est, codes)
    else:
        member_labels_codes_columns(known, y, est, codes)
    if _unknown_count(codes) > 0:
        raise Error("ValueError: mojolearn: " + est + ".partial_fit: y holds a label that is not among the classes "
            + "of its output (the classes given on the first call)")


def member_partial_outputs_table(known: List[MemberLabels], given: List[SchemaValue], y_dtype: Int, outputs: Int,
                                 est: String, mut table: List[MemberLabels], mut counts: List[Int]) raises:
    """The classes of `member_partial_classes_outputs`, its first half (core/member_partial_there.mojo codes a batch in a
    device slot against them): the first call's into `table`, one an output, and each output's count into `counts`."""
    var has = len(given) > 0 and given[0].kind != SCHEMA_VALUE_NONE
    var first = len(known) == 0
    if first and not has:
        raise Error("ValueError: classes must be passed on the first call to partial_fit.")
    if not first and len(known) != outputs:
        raise Error("ValueError: mojolearn: " + est + ".partial_fit was given y of " + String(outputs)
            + " outputs where the first call had " + String(len(known)))
    if has:
        var encoded = _given_table(given[0], y_dtype, est,
                                   "ValueError: mojolearn: " + est + ".partial_fit: classes holds no label", first)
        if first:
            for _ in range(outputs):  # small-loop(the outputs, once per first call)
                table.append(encoded.copy())
        else:
            for j in range(outputs):  # small-loop(the outputs)
                if not _same(encoded, known[j]):
                    raise Error("mojolearn: `classes=" + _list_str(encoded) + "` is not the same as on last call to "
                        + "partial_fit, was: " + _list_str(known[j]))
    counts = List[Int](capacity=outputs)
    for j in range(outputs):  # small-loop(the outputs' class counts)
        counts.append(table[j].count() if first else known[j].count())
