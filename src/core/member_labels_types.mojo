# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASS LABELS OF ONE FIT AS A VALUE, WITHOUT THE ENCODERS (lane w57-decls, 2026-12-13): `MemberLabels`, the
struct every unit's state record carries (core/member_schema_state.mojo `MemberSchemaRecord.labels`), its small
accessors, and the label words a caller's request and an archive name (`MEMBER_CLASSES_LABELS`,
`MEMBER_CLASSES_GIVEN`, `MEMBER_LABELS_TEXT`, the two TEXT marker bytes). Python-free.

Moved unchanged out of core/member_labels.mojo, which keeps every encoder, decoder and lookup (and the module note on
what the labels are). That module imports the host label kernels (core/labels_native_host.mojo and what it reaches);
a unit that only CARRIES labels (holds the record, names a word) imports this module and compiles none of them.
core/member_labels.mojo imports every name back, so an importer of that module finds them where they were. The
struct's fields, their order and its three constructors are as they were: a store that holds a `MemberLabels` holds
the same layout.

What this module imports is the floor of the type and must stay so: core/member_abi.mojo (a dtype word) and
core/str_labels_table.mojo (the str-label table TEXT classes keep their lookup in, built once per fit or
restore by the constructor below). It imports no encoder, no kernel provider and no schema module.
"""
from core.member_dtypes import MEMBER_I32
from core.str_labels_table import StrTable, StrClasses, str_classes

#: `call.classes` of a FIT (and of a SCORE) through core/member_host_door.mojo: y holds the caller's labels
#: (float32, float64, int32 or int64 numbers, or TEXT), which the core encodes (capi MOJOLEARN_CLASSES_LABELS mirrors it).
comptime MEMBER_CLASSES_LABELS = -1

#: `call.classes` of a FIT given y AS THE CALLER HOLDS IT (lane core-labels-out, docs/plans/NOT_IN_CORE_2026-12-07.md
#: row 4; capi MOJOLEARN_CLASSES_GIVEN): the core decides y's role from the fit method's schema inputs, as every
#: adapter decided it (python_capi `_fit`'s y routing): a y "as given" (SCHEMA_INPUT_Y_RAW) reaches the member as it
#: is; a method of class codes that takes labels encodes them (MEMBER_CLASSES_LABELS); a method of class codes that
#: takes no labels refuses them in the old adapter's NotImplementedError words; any other y is TARGETS, an integer
#: y cast once with the float ones (core/member_present.mojo `member_present_y_role`). No adapter routes y.
comptime MEMBER_CLASSES_GIVEN = -2

#: The dtype word of TEXT labels (lane P3-W1B): UTF-8 values each followed by a NUL byte, packed in one buffer. The
#: same number as core/member_schema_types.mojo SCHEMA_DTYPE_TEXT and capi MOJOLEARN_DTYPE_TEXT (5); kept here so this
#: module imports no schema module (tools/ops/check_capi_header.py compares the three).
comptime MEMBER_LABELS_TEXT = 5

#: lane w14-core item 1 (scikit-learn: predict answers labels in the dtype of classes_, as fitted): or-ed into a TEXT y's
#: dtype word of a FIT (capi MOJOLEARN_TEXT_OBJECTS): the caller's labels are OBJECTS (Python's object array, a pandas
#: object column); without it TEXT labels are a fixed-width text array (NumPy's '<U', a list of str laid out by
#: np.asarray). Taken off by core/member_present.mojo `member_present_take_text_objects` beside MEMBER_Y_MATRIX before
#: anything reads the word; the record keeps it in `y_dtype` (saved and restored with it), so classes_ and every label
#: answer carry the form (`member_present_text_form`). Free beside the y word's layout bits 256 .. 16384.
#: Here, not in core/member_present.mojo (lane w755): core/archive_member_common.mojo, in every library that saves a
#: model, wanted this one word, and through that module compiled every attribute reader (core/member_schema_run.mojo)
comptime MEMBER_TEXT_OBJECTS = 32768


struct MemberLabels(Copyable, Movable):
    """The sorted classes of one fit: `count` words, int64 values (`dtype` MEMBER_I64) or float64 bit patterns
    (`dtype` MEMBER_F64); or TEXT classes (`dtype` MEMBER_LABELS_TEXT): `text` the classes' UTF-8 bytes, each
    followed by a NUL, in class order, and `words[c]` the byte offset of class c in `text`."""
    var dtype: Int
    var words: List[UInt64]
    var text: List[UInt8]
    # TEXT classes' lookup form, built ONCE when the classes are made (once per fit or restore; audit-p3-m-prep SN4:
    # every score / label transform built it again from `text`): the str-label table and its sorted lookup. Empty
    # (no allocation) for numeric classes
    var lookup_table: StrTable
    var lookup: StrClasses
    # NUMERIC CLASSES IN A GIVEN ORDER (lane parity-large-a; MultiLabelBinarizer(classes=[...]), origin/main
    # bindings/prep_labels_native_door.mojo:1461-1464 `_mlb_fit`: classes_ is the caller's list as given, unsorted,
    # duplicates kept): `words` the classes in that order (what `classes_` answers and every decode reads), `sorted_words`
    # their distinct values in the encoder's order (the binary search of a lookup) and `order[r]` the given index the
    # sorted class r answers (a duplicated class its LAST index, as `{c: i for i, c in enumerate(classes)}`). Both EMPTY
    # (no allocation) for the encoder's own sorted classes: every lookup then pays one length test
    var sorted_words: List[UInt64]
    var order: List[Int32]

    def __init__(out self, dtype: Int, var words: List[UInt64]):
        self.dtype = dtype
        self.words = words^
        self.text = List[UInt8]()
        self.lookup_table = StrTable()
        self.lookup = StrClasses(List[Int](), List[Int]())
        self.sorted_words = List[UInt64]()
        self.order = List[Int32]()

    def __init__(out self, dtype: Int, var words: List[UInt64], var sorted_words: List[UInt64], var order: List[Int32]):
        """Numeric classes in a GIVEN order (the field note above): `words` as given, `sorted_words` the distinct
        values sorted, `order` each sorted class's given index."""
        self.dtype = dtype
        self.words = words^
        self.text = List[UInt8]()
        self.lookup_table = StrTable()
        self.lookup = StrClasses(List[Int](), List[Int]())
        self.sorted_words = sorted_words^
        self.order = order^

    def __init__(out self, var offsets: List[UInt64], var text: List[UInt8]):
        """TEXT classes: `offsets[c]` the first byte of class c in `text` (NUL-ended values, class order); their
        lookup form is built here, once."""
        self.dtype = MEMBER_LABELS_TEXT
        self.words = offsets^
        self.text = text^
        var table = StrTable()
        var total = 0
        _ = _text_scan(Int(self.text.unsafe_ptr()), len(self.words), table, total)  # the fit's classes: never missing
        self.lookup = str_classes(table, len(self.words))
        self.lookup_table = table^
        self.sorted_words = List[UInt64]()
        self.order = List[Int32]()

    def count(self) -> Int:
        return len(self.words)

    def address(self) -> Int:
        return Int(self.words.unsafe_ptr())

    def is_text(self) -> Bool:
        return self.dtype == MEMBER_LABELS_TEXT

    def output_dtype(self) -> Int:
        """The dtype a PREDICT of this fit answers (mojolearn_member_outputs): the labels' own for numbers; for TEXT
        classes the class index (int32), which the adapter maps through `classes_`."""
        return MEMBER_I32 if self.dtype == MEMBER_LABELS_TEXT else self.dtype

    def text_bytes(self) -> List[UInt8]:
        """The TEXT classes, each followed by a NUL, as `classes_` answers them (a copy, once per read)."""
        return self.text.copy()

    def text_item(self, c: Int) -> List[UInt8]:
        """TEXT class c's bytes and its NUL (one item of `classes_`; a copy, once per read)."""
        var start = Int(self.words[c])
        var stop = Int(self.words[c + 1]) if c + 1 < len(self.words) else len(self.text)
        var one = List[UInt8](capacity=stop - start)
        for b in range(start, stop):  # small-loop(the bytes of one class, once per item read)
            one.append(self.text[b])
        return one^


#: lane core9 (thin6-g2b R4, ABI word approved by the orchestrator): A MISSING TEXT LABEL (R's NA_character_, a
#: MATLAB missing string, Python's None among str labels) travels as the one byte 0xFF and its NUL: a byte that never
#: occurs in valid UTF-8, so no label can be mistaken for it (capi/mojolearn_core.h MOJOLEARN_TEXT_NA)
comptime MEMBER_LABELS_TEXT_NA = 255
#: core-owed-a (2026-12-11; the adapter audit cxa-adapters-a): A NON-STR VALUE AMONG TEXT LABELS (Python's 3 among
#: str labels, a number in an R list of strings) travels as the one byte 0xFE (never a byte of valid UTF-8, as 0xFF),
#: then optionally the value's type name in UTF-8 (Python's "int"), then its NUL (capi/mojolearn_core.h
#: MOJOLEARN_TEXT_MIXED). It was sent as the missing label, so the refusal named NoneType for an int; the core now
#: refuses it in np.unique's words with the named type ("'<' not supported between instances of 'int' and 'str'";
#: the words themselves are core/member_labels.mojo's, beside the refusal that raises them)
comptime MEMBER_LABELS_TEXT_MIXED = 254


def _text_scan(address: Int, n: Int, mut table: StrTable, mut total: Int) -> Int:
    """The `n` NUL-ended UTF-8 values packed at `address` as a str-label table (each value's BYTES as its points: for
    valid UTF-8 their order is the code-point order and their equality the str equality, core/member_labels.mojo's
    module note). `total`
    receives the packed length in bytes (every value and its NUL). The byte offset of the first value that is the missing
    label or a non-str value (MEMBER_LABELS_TEXT_NA alone, or MEMBER_LABELS_TEXT_MIXED first: core-owed-a), -1 when
    none is (one compare per value, in the scan). Serial by nature: a value starts where the previous one's NUL ends, so the
    boundaries are found by one scan of the bytes; the encode and lookup that follow run over the host's cores."""
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    table.starts = List[Int](capacity=n)
    table.lengths = List[Int](capacity=n)
    var at = 0
    var flagged = -1
    for _ in range(n):  # native input marshaling: one scan over the packed values (boundaries are sequential)
        var start = len(table.points)
        if flagged < 0 and ((Int(src[unsafe_offset=at]) == MEMBER_LABELS_TEXT_NA and src[unsafe_offset=at + 1] == 0)
                            or Int(src[unsafe_offset=at]) == MEMBER_LABELS_TEXT_MIXED):
            flagged = at
        while src[unsafe_offset=at] != 0:  # native input marshaling: the bytes of one value
            table.points.append(UInt32(src[unsafe_offset=at]))
            at += 1
        at += 1  # the value's NUL
        table.starts.append(start)
        table.lengths.append(len(table.points) - start)
    total = at
    return flagged
