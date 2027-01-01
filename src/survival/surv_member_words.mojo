# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SURVIVAL AND SURVX MEMBERS' SHARED WORDS (lane N-SURV, pass 3 wave 1, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 5.1, 7.1 row N-SURV): what survival/survival_member.mojo (family 44) and survx/survx_member.mojo
(family 45) both read, Python-free, typed values only.

    SURV_AS_GIVEN                       the capability bits of every survival / survx kind that reads X and y AS GIVEN
                                        (core/member_abi.mojo MEMBER_X_AS_GIVEN | MEMBER_Y_AS_GIVEN, the ONE mechanism
                                        "this member reads X / y as given, uncast": the door neither casts nor admits
                                        them; audit-p3-n-surv, replacing the lane's per-family float64 cast in the door,
                                        its SHARED NEED R1-2). RandomSurvivalForest does not take it: it reads the
                                        door's float32 rows as its Python door does (`_opt_admit(..., "<f4")`)
    surv_cast_f64(view, held)           THE FLOAT64 INPUT READ of such a member: a caller's float32 / float64 / int32 /
                                        int64 view, row- or column-major (MEMBER_LAYOUT_COLUMN_MAJOR), as dense
                                        row-major float64, ONCE, over row tasks: the Python doors' `admit_family_f64`
                                        (an exact widening); a float64 row-major view is read as it is, NO COPY. The
                                        survival doors compute in float64: the door's float32 cast would have changed
                                        the caller's values (and so the event times' ties) against the Python path
    SurvOptions                         a method's option words (the schema's keyword packs): the fixed words, then the
                                        count_tail arrays appended in the method's parameter order (a TEXT value's
                                        bytes too: its count word is minus the byte count, SurvTail.text)
    surv_vec_check(p, n, who, name)     a float64 input's finite test in the Python door's words (bindings/
                                        survival_unpack.mojo `_vec`)
    surv_encode_labels(values, n)       numeric labels (strata, cluster) as sorted classes and int32 codes: THE label
                                        encoder of the Python door's `classical_encode_labels` numeric path
                                        (core/labels_prepare.mojo `labels_prepare_targets`), across the host's cores
    surv_encode_tail(tail, who)         an array keyword's labels, numbers or TEXT (the C API's TEXTS value, packed by
                                        core/member_schema.mojo `_list` as its bytes, audit-p3-n-split R1-6): TEXT
                                        labels by THE str-label encoder (core/member_labels.mojo
                                        `member_labels_encode_text`, the Python door's `_str_unique_native`)
    surv_text_tail(tail)                a TEXT keyword's values as NUL-ended UTF-8 bytes (label, ci_labels), kept by
                                        the state and read as a TEXT attribute
    surv_fit_options_hook               the schema hook of `fit_options` (a dict): its keys and values into option
                                        words, NEVER raising (the member raises in the door's order and name: the
                                        error code word below)

THE fit_options WORDS (from the hook's pack word k): [k] 0 not given (None), 1 given and accepted, 2 an unknown key, 3 a
value not positive; Cox form (CoxPHFitter, FineGrayFitter, CauseSpecificCoxFitter): [k+1] step_size, [k+2] precision,
[k+3] r_precision, [k+4] max_steps; AFT form (the four AFT fitters): [k+1] precision, [k+2] r_precision, [k+3]
max_steps. A missing key keeps lifelines' default (bindings/survival_cox_door.mojo `_option`, survx/aft_run.mojo).

Serial by nature: the option walk and the hook are per call; the cast and the encoder split over the host's cores.
"""
from std.memory import bitcast, unsafe_memcpy
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_given import MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN
from core.member_labels import member_labels_encode_text, MEMBER_LABELS_TEXT
from core.native_string import unsafe_string_from_utf8_cstr
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_finite_scan import host_all_finite_f64
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT
from core.member_schema_text import schema_word_put

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime I64P = MutPointer[Int64, MutUntrackedOrigin]

#: core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR (the value; not imported: a member imports no door)
comptime SURV_LAYOUT_COLUMN_MAJOR = 256

#: the AS GIVEN capability of a float64 survival / survx kind (module note); RandomSurvivalForest has none
comptime SURV_AS_GIVEN = MEMBER_X_AS_GIVEN | MEMBER_Y_AS_GIVEN

comptime SURV_OPTIONS_NONE = 0
comptime SURV_OPTIONS_GIVEN = 1
comptime SURV_OPTIONS_BAD_KEY = 2
comptime SURV_OPTIONS_NOT_POSITIVE = 3


def surv_cast_f64(view: MemberMatrix, mut held: List[Float64]) raises -> MemberMatrix:
    """`view` as dense row-major float64 (module note). Not given: returned as it is. A dense float64 row-major view:
    returned as it is (no copy). Anything else is cast once into `held` (sized here), over row tasks; a dtype that is
    not a number the core reads is refused in words. The caller names `held` again after the member call. Once per
    fit / read of a member that reads its inputs as given (SURV_AS_GIVEN)."""
    if not view.given() or view.cols <= 0 or view.rows <= 0:
        return view
    var dtype = view.dtype & (SURV_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (view.dtype & SURV_LAYOUT_COLUMN_MAJOR) != 0 and view.rows > 1 and view.cols > 1
    var item = 0
    if dtype == MEMBER_F32 or dtype == MEMBER_I32:
        item = 4
    elif dtype == MEMBER_F64 or dtype == MEMBER_I64:
        item = 8
    else:
        raise Error("TypeError: mojolearn core: an input of dtype " + String(dtype) + " is not cast by the core "
            + "(float32, float64, int32 and int64 are)")
    if dtype == MEMBER_F64 and not column_major and view.stride == view.cols and view.offset == 0:
        var same = view
        same.dtype = MEMBER_F64
        return same
    var rows = view.rows
    var cols = view.cols
    held = List[Float64](unsafe_uninit_length=rows * cols)
    var first = view.data + view.offset * view.stride * item
    var s0 = item if column_major else view.stride * item
    var s1 = rows * item if column_major else item
    var dst = F64P(unsafe_from_address=Int(held.unsafe_ptr()))
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    # lane care-survival: the dtype is chosen once per task (a typed loop per dtype), not per element
    def cast(unit: Int) {imm first, imm s0, imm s1, imm rows, imm cols, imm dtype, imm dst, imm chunk}:
        var lo = unit * chunk
        var hi = min((unit + 1) * chunk, rows)
        if dtype == MEMBER_F64:
            _cast_rows[DType.float64](first, s0, s1, lo, hi, cols, dst)
        elif dtype == MEMBER_F32:
            _cast_rows[DType.float32](first, s0, s1, lo, hi, cols, dst)
        elif dtype == MEMBER_I32:
            _cast_rows[DType.int32](first, s0, s1, lo, hi, cols, dst)
        else:
            _cast_rows[DType.int64](first, s0, s1, lo, hi, cols, dst)

    host_parallelize(cast, tasks)
    return MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F64)


@always_inline
def _cast_rows[dt: DType](first: Int, s0: Int, s1: Int, lo: Int, hi: Int, cols: Int, dst: F64P):
    """Rows lo .. hi-1 of a strided `dt` view at `first` (byte strides s0 per row, s1 per column) into dense
    row-major float64 (`surv_cast_f64`'s task body, one dtype)."""
    for i in range(lo, hi):  # this task's rows
        for j in range(cols):  # the row's columns
            var at = first + i * s0 + j * s1
            dst[unsafe_offset=i * cols + j] = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=at)[].cast[
                DType.float64]()


def surv_vec_check(p: F64P, n: Int, who: String, name: String) raises:
    """A float64 input's finite test (bindings/survival_unpack.mojo `_vec`'s words), over the host's cores."""
    if n > 0 and not host_all_finite_f64(p, n):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


#: THE ARRAY KEYWORD FORM (every array parameter of families 44 / 45, constructor or method keyword): a union whose
#: forms write its FORM word f (0 None, 1 an array, 2 a scalar where Python's `_vec(..., scalar_ok=True)` takes one,
#: its value in the param's VALUE word) and whose array is packed by the param's own `count_tail` (its count word
#: c, the elements appended after the fixed words). The forms' words are written BEFORE the param's own pack
#: (core/member_schema.mojo `_union`), and the FIRST array param of a method writes its form word at the method's
#: HIGHEST fixed index, so every fixed word exists before any array is appended: no later word lands on an element.
#: The arrays are the LAST words, in the parameter order; `SurvOptions.begin` finds their start from their counts.
comptime SURV_FORM_NONE = 0
comptime SURV_FORM_ARRAY = 1
comptime SURV_FORM_SCALAR = 2


struct SurvTail(ImplicitlyCopyable, Movable):
    """One array keyword of a call: its form (SURV_FORM_*), its float64 words and their count (a scalar: one word,
    the param's value word). `text`: the words are the UTF-8 bytes of a TEXT value (one byte a word, the values
    joined by chr(31): core/member_schema.mojo `_list`, audit-p3-n-split R1-6), `count` their byte count."""
    var form: Int
    var address: Int
    var count: Int
    var text: Bool

    def __init__(out self, form: Int, address: Int, count: Int, text: Bool = False):
        self.form = form
        self.address = address
        self.count = count
        self.text = text

    def given(self) -> Bool:
        return self.form != SURV_FORM_NONE

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


struct SurvOptions(Movable):
    """A method's option words (call.params / call.param_count with MEMBER_FIT_OPTIONS), or the NEW words of a
    state: fixed words, then the arrays (module note at SURV_FORM_NONE). Read once per call; a call without option
    words reads zeros (every array None, every scalar its zero word)."""
    var words: Int
    var count: Int
    var next: Int

    def __init__(out self, words: Int, count: Int):
        self.words = words
        self.count = count
        self.next = count

    def word(self, at: Int) -> Float64:
        if self.words == 0 or at < 0 or at >= self.count:
            return 0.0
        return F64P(unsafe_from_address=self.words)[unsafe_offset=at]

    def flag(self, at: Int) -> Bool:
        return self.word(at) != 0.0

    def begin(mut self, count_words: List[Int]) raises:
        """Where the arrays start: the last (sum of the arrays' counts) words. `count_words` every array param's
        count word, in the parameter order (a None or a scalar has a count of 0)."""
        var total = 0
        for c in range(len(count_words)):  # small-loop(the array params of one method: a handful)
            total += abs(Int(self.word(count_words[c])))  # a TEXT value's count word is minus its byte count
        if total > self.count:
            raise Error("RuntimeError: mojolearn core: a survival call's option words hold " + String(self.count)
                + " words for arrays of " + String(total))
        self.next = self.count - total

    def tail(mut self, form_at: Int, count_at: Int, value_at: Int) raises -> SurvTail:
        """The next array param (its form word, its count word, its scalar's value word or -1), in the parameter
        order, after `begin`. Every array param is read in order, whatever its form."""
        var form = Int(self.word(form_at))
        if form == SURV_FORM_SCALAR:
            if value_at < 0 or value_at >= self.count:
                raise Error("RuntimeError: mojolearn core: a survival call's scalar has no value word")
            return SurvTail(form, self.words + 8 * value_at, 1)
        if form != SURV_FORM_ARRAY:
            return SurvTail(SURV_FORM_NONE, 0, 0)
        var n = Int(self.word(count_at))
        var text = n < 0  # a TEXT value: its bytes, the count word minus their count
        if text:
            n = -n
        if self.next + n > self.count:
            raise Error("RuntimeError: mojolearn core: a survival call's option words end before its array of "
                + String(n) + " values")
        var address = self.words + 8 * self.next
        self.next += n
        return SurvTail(form, address, n, text)


struct SurvLabels(Movable):
    """Labels encoded: the sorted classes (float64 numbers, or TEXT: `text` the classes' UTF-8 bytes each followed by
    a NUL, `offsets[c]` the first byte of class c), one int32 code per value and the value count `n`."""
    var classes: List[Float64]
    var codes: List[Int32]
    var text: List[UInt8]
    var offsets: List[Int]
    var n: Int

    def __init__(out self, var classes: List[Float64], var codes: List[Int32], n: Int):
        self.classes = classes^
        self.codes = codes^
        self.text = List[UInt8]()
        self.offsets = List[Int]()
        self.n = n

    def __init__(out self, var text: List[UInt8], var offsets: List[Int], var codes: List[Int32], n: Int):
        self.classes = List[Float64]()
        self.codes = codes^
        self.text = text^
        self.offsets = offsets^
        self.n = n

    def is_text(self) -> Bool:
        return len(self.offsets) > 0

    def count(self) -> Int:
        """The class count."""
        return len(self.offsets) if self.is_text() else len(self.classes)

    def text_class(self, c: Int) -> String:
        """TEXT class c as a str (its bytes up to its NUL)."""
        return unsafe_string_from_utf8_cstr(self.text.unsafe_ptr().unsafe_offset(self.offsets[c]))  # NUL-ended in `text`

    def same_text(self, c: Int, other: List[UInt8], other_start: Int) -> Bool:
        """Whether TEXT class c equals the NUL-ended value at `other_start` of `other` (byte for byte: the str
        equality of UTF-8)."""
        var a = self.offsets[c]
        var b = other_start
        while True:  # small-loop(the bytes of one label)
            if self.text[a] != other[b]:
                return False
            if self.text[a] == 0:
                return True
            a += 1
            b += 1


def surv_encode_labels(values: F64P, n: Int) raises -> SurvLabels:
    """The classes (np.unique order) and codes of n float64 labels: the encoder of the Python door's numeric label
    path (core/labels_prepare.mojo, the float64 code), split over the host's cores inside."""
    var codes = List[Int32](unsafe_uninit_length=max(n, 1))
    var wide = List[UInt64](unsafe_uninit_length=max(n, 1))
    var classes = List[Float64]()
    if n < 1:
        return SurvLabels(classes^, List[Int32](), 0)
    var request = LabelsPrepareRequest(Int(values), Int(wide.unsafe_ptr()), Int(codes.unsafe_ptr()), 0, 1, n, 0, 0)
    var k = labels_prepare_targets[LabelsHostKernels](request)
    if k < 1:
        raise Error("RuntimeError: mojolearn core: the label encoder returned " + String(k) + " classes")
    for c in range(k):  # small-loop(the distinct labels, once per fit)
        classes.append(bitcast[DType.float64](wide[c]))
    _ = len(wide)
    return SurvLabels(classes^, codes^, n)


def surv_text_tail(t: SurvTail) -> Tuple[List[UInt8], Int]:
    """A TEXT keyword's values (its bytes, the values joined by chr(31): SurvTail.text) as NUL-ended UTF-8 values
    packed back to back (the TEXT form of core/member_labels.mojo and of a TEXT attribute) and their count. Serial by
    nature: one pass over the bytes, whose separators decide the values; once per fit."""
    var src = t.ptr()
    var packed = List[UInt8](capacity=t.count + 1)
    var values = 1 if t.count > 0 else 0
    for k in range(t.count):  # native input marshaling: the bytes of one TEXT value (separators are sequential)
        var b = Int(src[unsafe_offset=k])
        if b == 31:
            packed.append(UInt8(0))
            values += 1
        else:
            packed.append(UInt8(b))
    if t.count > 0:
        packed.append(UInt8(0))
    return (packed^, values)


def surv_label_text(fit_label: SurvTail, ctor_label: SurvTail, default: String) -> List[UInt8]:
    """label_ as one NUL-ended TEXT value: the fit's label, else the constructor's, else `default` (the Python doors'
    rule: bindings/survival_native_door.mojo:127-131, bindings/survx_aj_door.mojo:98-100). Once per fit."""
    if fit_label.given():
        return surv_text_tail(fit_label)[0].copy()
    if ctor_label.given():
        return surv_text_tail(ctor_label)[0].copy()
    var raw = default.as_bytes()
    var dst = List[UInt8](capacity=len(raw) + 1)
    for k in range(len(raw)):  # small-loop(the bytes of the default label, once per fit)
        dst.append(raw[k])
    dst.append(UInt8(0))
    return dst^


def surv_encode_tail(t: SurvTail, who: String) raises -> SurvLabels:
    """The labels of an array keyword (strata, cluster): numbers by `surv_encode_labels`; TEXT (SurvTail.text) by THE
    str-label encoder, core/member_labels.mojo `member_labels_encode_text` (the Python door's `classical_encode_labels`
    str path: the classes in code-point order, one int32 code per label). Once per fit / read given such a keyword."""
    if not t.text:
        return surv_encode_labels(t.ptr(), t.count)
    var made = surv_text_tail(t)
    var packed = made[0].copy()
    var values = made[1]
    if values < 1:
        return SurvLabels(List[Float64](), List[Int32](), 0)
    var codes = List[Int32]()
    var labels = member_labels_encode_text(MemberMatrix(Int(packed.unsafe_ptr()), values, 1, MEMBER_LABELS_TEXT),
                                           who, codes)
    _ = len(packed)  # read through its address above
    var offsets = List[Int](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the distinct labels, once per fit)
        offsets.append(Int(labels.words[c]))
    return SurvLabels(labels.text.copy(), offsets^, codes^, values)


def _aft_estimator(name: String) -> Bool:
    return (name == "WeibullAFTFitter" or name == "ExponentialAFTFitter" or name == "LogNormalAFTFitter"
            or name == "LogLogisticAFTFitter")


def surv_fit_options_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """`fit_options` (a dict or None; its kind is refused before by the param's kind texts): the module note's words
    from the param's pack word. Never raises (`validate` is not read): the member refuses an unknown key or a value
    not positive in the door's order and name (bindings/survival_cox_door.mojo:308-322, survx/aft_run.mojo
    `aft_check_option_key` / `aft_check_options`). Once per fit given the keyword."""
    var k = e.params[at].index
    var aft = _aft_estimator(e.name)
    # lifelines' defaults (bindings/survival_cox_door.mojo:304-307; survx/aft_run.mojo AFT_*)
    var step_size = 0.95
    var precision = 1.0e-7
    var r_precision = 1.0e-9
    var max_steps = 500.0
    # read in place (care-trees-stats: the whole SchemaValue, then each key, were copied)
    ref value = finals[at]
    if value.kind != SCHEMA_VALUE_DICT:
        schema_word_put(words, k, Float64(SURV_OPTIONS_NONE))
        return
    var code = SURV_OPTIONS_GIVEN
    for q in range(len(value.keys)):  # small-loop(the caller's fit_options keys)
        ref key = value.keys[q]
        var x = value.numbers[q] if q < len(value.numbers) else 0.0
        if key == "step_size" and not aft:
            step_size = x
        elif key == "precision":
            precision = x
        elif key == "r_precision":
            r_precision = x
        elif key == "max_steps":
            max_steps = x
        else:
            code = SURV_OPTIONS_BAD_KEY
    var steps = Float64(Int(max_steps)) if max_steps == max_steps and abs(max_steps) < 9.0e15 else 0.0
    if code == SURV_OPTIONS_GIVEN and not (step_size > 0.0 and precision > 0.0 and r_precision > 0.0
                                           and steps >= 1.0):
        code = SURV_OPTIONS_NOT_POSITIVE
    schema_word_put(words, k, Float64(code))
    if aft:
        schema_word_put(words, k + 1, precision)
        schema_word_put(words, k + 2, r_precision)
        schema_word_put(words, k + 3, steps)
    else:
        schema_word_put(words, k + 1, step_size)
        schema_word_put(words, k + 2, precision)
        schema_word_put(words, k + 3, r_precision)
        schema_word_put(words, k + 4, steps)


def surv_tv_fit_options_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                             validate: Bool) raises:
    """CoxTimeVaryingFitter.fit's `fit_options` (a dict or None): the Cox form's five words, a key that is not given
    as -1 (the member then reads the keyword of its name: step_size, precision, r_precision, max_steps, whose
    defaults are lifelines' for this fitter). r_precision may be 0, as that keyword. Never raises, as
    `surv_fit_options_hook`."""
    var k = e.params[at].index
    var given: List[Float64] = [-1.0, -1.0, -1.0, -1.0]
    ref value = finals[at]
    var code = SURV_OPTIONS_NONE
    if value.kind == SCHEMA_VALUE_DICT:
        code = SURV_OPTIONS_GIVEN
        for q in range(len(value.keys)):  # small-loop(the caller's fit_options keys)
            ref key = value.keys[q]
            var x = value.numbers[q] if q < len(value.numbers) else 0.0
            var slot = -1
            if key == "step_size":
                slot = 0
            elif key == "precision":
                slot = 1
            elif key == "r_precision":
                slot = 2
            elif key == "max_steps":
                slot = 3
                x = Float64(Int(x)) if x == x and abs(x) < 9.0e15 else 0.0
            if slot < 0:
                code = SURV_OPTIONS_BAD_KEY
                continue
            if code == SURV_OPTIONS_GIVEN and not (x > 0.0 or (slot == 2 and x == 0.0)):
                code = SURV_OPTIONS_NOT_POSITIVE
            given[slot] = x
    schema_word_put(words, k, Float64(code))
    for q in range(4):  # small-loop(the four options)
        schema_word_put(words, k + 1 + q, given[q])


def surv_fit_options_refuse(code: Int, who: String, aft: Bool) raises:
    """The door's refusal of a fit_options word the hook marked (its words, its estimator name)."""
    if code == SURV_OPTIONS_BAD_KEY:
        if aft:
            raise Error("ValueError: " + who + ": fit_options accepts precision, r_precision and max_steps")
        raise Error("ValueError: " + who + ": fit_options accepts step_size, precision, r_precision and max_steps")
    if code == SURV_OPTIONS_NOT_POSITIVE:
        raise Error("ValueError: " + who + ": fit_options values must be positive")


def surv_take(var values: List[Float64], n: Int) -> List[Float64]:
    """The first n words of a call's own output buffer (sized max(n, 1)) as the RESULT the state keeps: the buffer
    itself, cut to n (no copy; lane care-survival: every read copied its output, n or n x times words, per call)."""
    if n <= 0:
        return List[Float64]()
    values.resize(n, 0.0)
    return values^


def surv_copy(src: F64P, n: Int) -> List[Float64]:
    """n float64 words copied into a list the state owns (one memcpy)."""
    var out = List[Float64](length=max(n, 0), fill=0.0)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^
