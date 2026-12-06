# SPDX-License-Identifier: Apache-2.0
"""THE SURVIVAL AND SURVX MEMBERS' SHARED WORDS (lane N-SURV, pass 3 wave 1, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 5.1, 7.1 row N-SURV): what survival/survival_member.mojo (family 44) and survx/survx_member.mojo
(family 45) both read, Python-free, typed values only.

    surv_reads_f64(family, kind)        the estimators whose inputs are float64 (every one but RandomSurvivalForest,
                                        which reads float32 rows as its Python door does)
    surv_cast_f64(view, held)           THE FLOAT64 INPUT CAST: a caller's float32 / float64 / int32 / int64 view, row-
                                        or column-major (MEMBER_LAYOUT_COLUMN_MAJOR), as dense row-major float64, ONCE,
                                        over row tasks: the Python doors' `admit_family_f64` (an exact widening; a
                                        float64 row-major view is read as it is, no copy). core/member_host_door.mojo
                                        calls it for these families in place of the float32 cast (RESULT SHARED NEED
                                        R1-2): the survival doors compute in float64, so a float32 cast would change
                                        the bits against the Python path on the same column
    SurvOptions                         a method's option words (the schema's keyword packs): the fixed words, then the
                                        count_tail arrays appended in the method's parameter order
    surv_vec_check(p, n, who, name)     a float64 input's finite test in the Python door's words (bindings/
                                        survival_unpack.mojo `_vec`)
    surv_encode_labels(values, n)       numeric labels (strata, cluster) as sorted classes and int32 codes: THE label
                                        encoder of the Python door's `classical_encode_labels` numeric path
                                        (core/labels_prepare.mojo `labels_prepare_targets`), across the host's cores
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
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_families import MEMBER_FAMILY_SURVIVAL, MEMBER_FAMILY_SURVX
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

#: core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR (the value; not imported: the door imports this file)
comptime SURV_LAYOUT_COLUMN_MAJOR = 256
#: survx/survx_member.mojo SURVX_KIND_RSF (the one survx kind whose rows are float32)
comptime SURV_RSF_KIND = 7

comptime SURV_OPTIONS_NONE = 0
comptime SURV_OPTIONS_GIVEN = 1
comptime SURV_OPTIONS_BAD_KEY = 2
comptime SURV_OPTIONS_NOT_POSITIVE = 3


def surv_reads_f64(family: Int, kind: Int) -> Bool:
    """The estimators of families 44 / 45 whose inputs the core casts to float64 (module note). One compare for
    every other family."""
    if family == MEMBER_FAMILY_SURVIVAL:
        return True
    return family == MEMBER_FAMILY_SURVX and kind != SURV_RSF_KIND


def surv_cast_f64(view: MemberMatrix, mut held: List[Float64]) raises -> MemberMatrix:
    """`view` as dense row-major float64 (module note). Not given: returned as it is. A dense float64 row-major view:
    returned as it is (no copy). Anything else is cast once into `held` (sized here), over row tasks; a dtype that is
    not a number the core reads is refused in words. The caller names `held` again after the member call."""
    if not view.given() or view.cols <= 0:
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

    def cast(unit: Int) {imm first, imm s0, imm s1, imm rows, imm cols, imm dtype, imm dst, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # this task's rows
            for j in range(cols):  # the row's columns
                var at = first + i * s0 + j * s1
                var x: Float64
                if dtype == MEMBER_F64:
                    x = F64P(unsafe_from_address=at)[]
                elif dtype == MEMBER_F32:
                    x = Float64(F32P(unsafe_from_address=at)[])
                elif dtype == MEMBER_I32:
                    x = Float64(I32P(unsafe_from_address=at)[])
                else:
                    x = Float64(I64P(unsafe_from_address=at)[])
                dst[i * cols + j] = x

    host_parallelize(cast, tasks)
    return MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F64)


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
    the param's value word)."""
    var form: Int
    var address: Int
    var count: Int

    def __init__(out self, form: Int, address: Int, count: Int):
        self.form = form
        self.address = address
        self.count = count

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
        return F64P(unsafe_from_address=self.words)[at]

    def flag(self, at: Int) -> Bool:
        return self.word(at) != 0.0

    def begin(mut self, count_words: List[Int]) raises:
        """Where the arrays start: the last (sum of the arrays' counts) words. `count_words` every array param's
        count word, in the parameter order (a None or a scalar has a count of 0)."""
        var total = 0
        for c in range(len(count_words)):  # small-loop(the array params of one method: a handful)
            total += Int(self.word(count_words[c]))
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
        if self.next + n > self.count:
            raise Error("RuntimeError: mojolearn core: a survival call's option words end before its array of "
                + String(n) + " values")
        var address = self.words + 8 * self.next
        self.next += n
        return SurvTail(form, address, n)


struct SurvLabels(Movable):
    """Numeric labels encoded: the sorted classes (float64) and one int32 code per value."""
    var classes: List[Float64]
    var codes: List[Int32]

    def __init__(out self, var classes: List[Float64], var codes: List[Int32]):
        self.classes = classes^
        self.codes = codes^


def surv_encode_labels(values: F64P, n: Int) raises -> SurvLabels:
    """The classes (np.unique order) and codes of n float64 labels: the encoder of the Python door's numeric label
    path (core/labels_prepare.mojo, the float64 code), split over the host's cores inside."""
    var codes = List[Int32](unsafe_uninit_length=max(n, 1))
    var wide = List[UInt64](unsafe_uninit_length=max(n, 1))
    var classes = List[Float64]()
    if n < 1:
        return SurvLabels(classes^, List[Int32]())
    var request = LabelsPrepareRequest(Int(values), Int(wide.unsafe_ptr()), Int(codes.unsafe_ptr()), 0, 1, n, 0, 0)
    var k = labels_prepare_targets[LabelsHostKernels](request)
    if k < 1:
        raise Error("RuntimeError: mojolearn core: the label encoder returned " + String(k) + " classes")
    for c in range(k):  # small-loop(the distinct labels, once per fit)
        classes.append(bitcast[DType.float64](wide[c]))
    _ = len(wide)
    return SurvLabels(classes^, codes^)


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
    var value = finals[at].copy()
    if value.kind != SCHEMA_VALUE_DICT:
        schema_word_put(words, k, Float64(SURV_OPTIONS_NONE))
        return
    var code = SURV_OPTIONS_GIVEN
    for q in range(len(value.keys)):  # small-loop(the caller's fit_options keys)
        var key = value.keys[q].copy()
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


def surv_fit_options_refuse(code: Int, who: String, aft: Bool) raises:
    """The door's refusal of a fit_options word the hook marked (its words, its estimator name)."""
    if code == SURV_OPTIONS_BAD_KEY:
        if aft:
            raise Error("ValueError: " + who + ": fit_options accepts precision, r_precision and max_steps")
        raise Error("ValueError: " + who + ": fit_options accepts step_size, precision, r_precision and max_steps")
    if code == SURV_OPTIONS_NOT_POSITIVE:
        raise Error("ValueError: " + who + ": fit_options values must be positive")


def surv_copy(src: F64P, n: Int) -> List[Float64]:
    """n float64 words copied into a list the state owns (one memcpy)."""
    var out = List[Float64](length=max(n, 0), fill=0.0)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^
