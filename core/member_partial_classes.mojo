# SPDX-License-Identifier: Apache-2.0
"""PARTIAL_FIT'S `classes=` IN CORE (lane M-NB, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 2.2: "partial_fit of GaussianNB,
MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB ... `classes=` has no C form"). Python-free.

scikit-learn's incremental classifiers take `partial_fit(X, y, classes=None, sample_weight=None)`: the classes of
EVERY batch are fixed by the first call, which must name them; a later call may repeat them only unchanged; a batch
label outside them is refused. The Python door does this in its UNPACK (bindings/prep_classify_common_door.mojo:656
`partial_codes`, :594 `partial_walk`); the C path refused labels in a partial fit (core/member_host_door.mojo
`_fit_steps`: "a partial fit takes y as class codes"). This module is that logic, once, in core, so a C caller (and
every adapter generated over it) passes its LABELS and the classes as Python's caller does:

  THE C FORM. `classes` travels as the partial_fit method's KEYWORD `classes` (mojolearn_member_fit's n_keywords /
  keywords / kinds / numbers / integers / texts / tuples: no new argument, no ABI change), with y the caller's labels
  (`classes` = MOJOLEARN_CLASSES_LABELS, numeric or TEXT as for a fit). Its value:
    - MOJOLEARN_VALUE_ARRAY or _NUMBERS: numeric labels (float64 elements; integral values with an integer y are
      kept as integers, so classes_ has y's kind, as numpy's unique of an int array; a non-integral or non-finite
      value is refused by the encoder in the Python door's words; with an integer y, a whole value of magnitude
      2**53 or more is refused in words, since a float64 element cannot say which int64 the caller meant (AUDIT
      M-NB: it was kept as a float class and int64 labels were narrowed against it). The kind of `classes` itself
      is not carried (a float64 element): classes_ takes y's kind, where Python takes the classes array's own;
      owed with the exact int64 array value (ANDREW'S CALL in the audit's RESULT);
    - MOJOLEARN_VALUE_TEXT: text labels, the values joined by "\\x1f" (the unit separator, the form of a DICT's text
      keys and of a named estimator list: a TEXT value is one NUL-ended string);
    - MOJOLEARN_VALUE_NONE (or the keyword left out): not given.
  The schema keeps the input "classes:labels[k]?" (SCHEMA_INPUT_CLASSES, the manifest's positional order X, y,
  classes): an adapter whose method signature takes `classes` positionally passes it as this keyword.
  Class CODES with their count (classes > 0) keep their path unchanged (no keyword read, nothing here runs).

  member_partial_classes_split(keys, values, ...)   the `classes` keyword taken out of the partial_fit keywords
                                                    (the schema's reader sees the others only), once per call;
  member_partial_classes_codes(known, given, y, ...) the class table (the first call's encoded `classes`, else the
                                                    record's `labels[0]`), the batch's int32 codes against it, and
                                                    the door's three refusals in its words.

Cost: per partial_fit call, ONE binary search per label over the K classes (core/member_labels.mojo
`member_labels_codes`, split over the host's row tasks) and one pass counting the unknown codes (row tasks too); the
first call also encodes `classes` (K values). Nothing is copied per step: a later call reads the record's table in
place and keeps it (no classes_ copy); a later call that repeats `classes` unchanged pays K compares against that
table (`_given_is`: no encode, sort or allocation; AUDIT M-NB), and only a differing one is encoded to be judged
in the door's words. The refusal paths (once, then the call raises) encode the batch to name its
unknown labels, as the door's walk does.
"""
from core.member_abi import MemberMatrix, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT, member_labels_encode, member_labels_codes
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_repr_text, schema_float_repr
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: The partial_fit keyword that carries scikit-learn's `classes=` on the C path (module note).
comptime MEMBER_PARTIAL_CLASSES_KEY = "classes"
#: The separator of TEXT classes inside the one TEXT value (module note).
comptime _UNIT_SEPARATOR = UInt8(31)
comptime _TWO_53 = 9007199254740992.0

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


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
    partial_fit call that names `classes` (`member_partial_classes_named`); a copy of the handful of keyword values."""
    for k in range(len(fit_keys)):  # small-loop(the call's keyword names)
        if fit_keys[k] == MEMBER_PARTIAL_CLASSES_KEY:
            given.clear()
            given.append(fit_values[k].copy())
        else:
            rest_keys.append(fit_keys[k].copy())
            rest_values.append(fit_values[k].copy())


def _given_view(value: SchemaValue, y_dtype: Int, est: String, mut ints: List[Int64],
                mut text: List[UInt8]) raises -> MemberMatrix:
    """The `classes` value as a label vector the encoder reads (module note): an ARRAY / NUMBERS value's float64
    elements (as int64 when y is integral and every element is a whole number within 2**53: `ints`), or a TEXT value's
    "\\x1f"-joined values repacked NUL-ended (`text`). Once per partial_fit call that gives `classes`."""
    if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_NUMBERS:
        var n = len(value.numbers)
        if n < 1:
            # np.unique of an empty classes gives none: the door's encoder refuses a target with no label
            raise Error("ValueError: mojolearn: " + est + ".partial_fit: classes holds no label")
        var integral = y_dtype == MEMBER_I32 or y_dtype == MEMBER_I64
        if integral:
            for i in range(n):  # small-loop(the given classes, once per call that gives them)
                var v = value.numbers[i]
                if v - v == 0.0 and (v >= _TWO_53 or v <= -_TWO_53):
                    # AUDIT M-NB (2026-12-06): an integer y's class of magnitude 2**53 or more has no exact float64
                    # form (2**53 + 1 arrives as 2**53): it was kept as a float64 class and every int64 label was
                    # then narrowed to float64 by the lookup (core/member_labels.mojo `_code_at`), so 2**53 + 1 was
                    # coded as the class 2**53. Python's classes= is an exact int array. Refused, never rounded.
                    raise Error("ValueError: mojolearn core C API: " + est + ".partial_fit: classes holds "
                        + schema_float_repr(v) + ", a whole number of magnitude 2**53 or more, which a float64 "
                        + "classes value cannot carry exactly for integer labels (owed: an exact int64 array value "
                        + "in the C ABI); pass y as class codes with their class count for such labels")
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
    raise Error("TypeError: mojolearn core C API: " + est + ".partial_fit takes classes as an ARRAY or NUMBERS value "
        + "(numeric labels), a TEXT value (text labels joined by the unit separator \\x1f) or NONE")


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


def _repr(labels: MemberLabels, c: Int) raises -> String:
    """Python's repr of class c as the door's classes list holds it (core/member_labels.mojo: int64 words are Python
    ints, float64 words Python floats, TEXT values Python str). Refusal texts only."""
    if labels.is_text():
        return schema_repr_text(_text_of(labels, c))
    if labels.dtype == MEMBER_I64:
        return String(Int(_I64P(unsafe_from_address=labels.address())[c]))
    return schema_float_repr(_F64P(unsafe_from_address=labels.address())[c])


def _list_str(labels: MemberLabels) raises -> String:
    """Python's str of the door's classes list ("[0, 1, 2]", "[0.0, 1.5]", "['a', 'b']": bindings/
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
        return _I64P(unsafe_from_address=a.address())[i] == _I64P(unsafe_from_address=b.address())[j]
    if a.dtype == MEMBER_I64:
        return _int_float_equal(_I64P(unsafe_from_address=a.address())[i], _F64P(unsafe_from_address=b.address())[j])
    if b.dtype == MEMBER_I64:
        return _int_float_equal(_I64P(unsafe_from_address=b.address())[j], _F64P(unsafe_from_address=a.address())[i])
    return _F64P(unsafe_from_address=a.address())[i] == _F64P(unsafe_from_address=b.address())[j]


def _given_is(value: SchemaValue, table: MemberLabels) -> Bool:
    """Whether a LATER call's `classes` value is the record's classes value by value, in order (AUDIT M-NB, the
    per-step cost: scikit-learn's callers commonly pass the same classes on every partial_fit; each such call
    encoded them, sorting and allocating K labels, only to find them equal). The table is sorted and distinct, so a
    value equal to it element by element encodes to it: `list(given) == list(classes_)` holds without the encoder.
    K compares, no allocation, once per batch that repeats `classes`; False sends the call to the encoder and the
    door's comparison (`_same`), which decide it in the door's words. An int64 table takes only whole values within
    2**53 here (beyond, the encoder's refusal in `_given_view` decides)."""
    if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_NUMBERS:
        if table.is_text() or len(value.numbers) != table.count():
            return False
        var int_table = table.dtype == MEMBER_I64
        for c in range(table.count()):  # small-loop(the classes, once per batch that repeats them)
            var v = value.numbers[c]
            if int_table:
                if not (v > -_TWO_53 and v < _TWO_53) or not _int_float_equal(
                        _I64P(unsafe_from_address=table.address())[c], v):
                    return False
            elif _F64P(unsafe_from_address=table.address())[c] != v:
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
    """`list(a) == list(b)` (the door's test at :666). Once per later call that gives `classes`."""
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
            if cs[r] < 0:
                found += 1
        _IntP(unsafe_from_address=counted)[t] = found

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    var total = 0
    for t in range(len(counts)):  # small-loop(the row tasks' counts)
        total += counts[t]
    _ = len(codes)  # read through `at` above
    return total


def _refuse_batch(table: MemberLabels, y: MemberMatrix, rows: Int, est: String) raises:
    """THE DOOR'S WALK on a batch that cannot be coded (bindings/prep_classify_common_door.mojo:594 `partial_walk`):
    the batch encoded alone (the encoder's refusals first: a NaN, a continuous label), then its row count, then its
    labels outside the classes named, sorted by their repr as the door sorts them. Raises always."""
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
    goes to the door's walk, which refuses it in its words."""
    var text_y = (y.dtype & 255) == MEMBER_LABELS_TEXT
    # no y goes to the walk too (AUDIT M-NB): its encoder says the door's "requires y to be passed" (the lookup's
    # shape check said "fits one target column")
    if text_y != table.is_text() or not y.given() or y.rows * y.cols != rows:
        _refuse_batch(table, y, rows, est)
    member_labels_codes(table, y, est, codes)
    if _unknown_count(codes) > 0:
        _refuse_batch(table, y, rows, est)


def member_partial_classes_codes(known: List[MemberLabels], given: List[SchemaValue], y: MemberMatrix, rows: Int,
                                 est: String, mut codes: List[Int32], mut table: List[MemberLabels]) raises -> Int:
    """A PARTIAL_FIT on labels (module note), the door's `partial_codes` in its order: `known` the record's classes
    (`MemberSchemaRecord.labels`: empty before the first labelled fit or partial fit), `given` the `classes` keyword
    (`member_partial_classes_split`; empty or NONE: not given), `y` the batch's labels, `rows` X's rows. Writes one
    int32 code per row into `codes` and, on the FIRST call only, the encoded classes into `table` (for the record:
    the caller keeps it as a fit's labels); a later call leaves `table` empty and the record's classes stand.
    Returns the class count (the member's `call.classes`). Refusals, in the door's words:
      - a first call without classes: "mojolearn: classes must be passed on the first call to partial_fit.";
      - classes that differ from the first call's: "mojolearn: `classes=[...]` is not the same as on last call to
        partial_fit, was: [...]";
      - a batch label outside the classes: "mojolearn: The target label(s) [...] in y do not exist in the initial
        classes [...]"."""
    var first = len(known) == 0
    var has = len(given) > 0 and given[0].kind != SCHEMA_VALUE_NONE
    if first and not has:
        raise Error("mojolearn: classes must be passed on the first call to partial_fit.")
    if has and not first and _given_is(given[0], known[0]):
        pass  # the record's classes repeated as they are (AUDIT M-NB): nothing encoded, sorted or allocated
    elif has:
        var ints = List[Int64]()
        var text = List[UInt8]()
        var view = _given_view(given[0], y.dtype & 255, est, ints, text)
        var classes_codes = List[Int32]()
        var encoded = member_labels_encode(view, est, classes_codes)
        _ = len(ints)  # read through `view` by the encoder above
        _ = len(text)
        if not first:
            if not _same(encoded, known[0]):
                raise Error("mojolearn: `classes=" + _list_str(encoded) + "` is not the same as on last call to "
                    + "partial_fit, was: " + _list_str(known[0]))
        else:
            table.append(encoded^)
    if first:
        _codes(table[0], y, rows, est, codes)
        return table[0].count()
    _codes(known[0], y, rows, est, codes)
    return known[0].count()
