# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The pieces lane nested-meta (2026-12-09) added so a META estimator hands a nested estimator what its standalone calls
hand it, each checked on the core function every META kind reaches, in a process with no adapter; each names its
fail-proof edit (the edit that makes the case fail).

    test_call_options          a nested non-fit call carries the plan's call-stage words (core/member_abi.mojo
                               `member_call_options` / `member_call_staged`): MEMBER_FIT_OPTIONS and the words by
                               address; a plan without keeps the plan's NEW words. Fail-proof: drop the flag.
    test_fit_lent              a nested fit lends the plan's lent words (MEMBER_SEEDS_LENT, eval_x or y by slot) and
                               its class-weight table (MEMBER_CW_GIVEN in y_given); a plan whose words no entry holds
                               lends nothing. Fail-proof: lend `call.y` for an eval_x slot.
    test_cw_codes              a class_weight dict over the codes 0 .. k-1 (core/member_plan_cw.mojo): numeric keys
                               weigh their code, the rest 1.0, all-one when every weight is 1, a str key or an absent
                               code refused in scikit-learn's words listing the unweighted codes. Fail-proof: match
                               keys to codes + 1.
    test_cw_held               (nested-meta AUDIT C / H) a lacking fold's held codes weigh as their codes; the refusal
                               names the held classes (as codes, or as a labels fit's printed labels).
    test_cw_plan_tables        (AUDIT H) the plan-level bodies: the option table, the GIVEN table over held codes, an
                               IterativeImputer step's table over its class values and its refusal words.
    test_cw_keyed_by_labels    (audit w1092b) a dict keyed by labels, numbers and texts, matched to the fit's codes once.
    test_cw_shorter_table      (audit w1092b) a fold's shorter table over a longer one.
    test_cw_option_table       the tree families' table after their class_weight option word: [k, all-one, weights],
                               as core/member_host_door.mojo `_class_weight_table` writes it. Fail-proof: write the
                               table at the option word itself.
    test_own_words_round_trip  an IterativeImputer owner's copy of its estimator's words (core/member_plan_own.mojo):
                               fit words, flags (int64 bits, a high bit included), call words, lent shape and words
                               come back bit for bit; an owner made with none reads none. Fail-proof: write the flags
                               as a float of their value.
    test_lent_words_outlive_the_source  THE EXPORT LIFETIME of the lent words (ensemble/ensemble_member.mojo
                               `meta_plan_lend`, `meta_plan_clone`): a deep copy of a META plan entry names ITS OWN
                               copy of each nested plan's lent words; releasing the source first leaves the copy's
                               words readable and equal; releasing the copy after is safe (no double free). Cases
                               across entries run in parallel (one entry pair per worker). Fail-proof: skip
                               `_plan_lent_point` in `_plan_clone_one` (the copy then names the source's words).
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from core.host_parallel import host_parallelize
from core.abi.abi_core import MemberPlan, MemberCall, MemberMatrix, member_call_of, MEMBER_FIT_OPTIONS, MEMBER_CW_GIVEN
from core.abi.abi_nested import (
    member_call_options, member_call_staged, member_fit_lent, MEMBER_SEEDS_LENT, MEMBER_LENT_EVAL_X, MEMBER_LENT_Y,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64  # lane core-owed-f: the GIVEN table's reading dtype
from core.member_families import MEMBER_FAMILY_KERNEL_SVM  # lane core-owed-f: a float64 GIVEN reader
from core.member_plan_cw import member_plan_cw_spec, member_plan_cw_codes, member_plan_cw_option_table
from core.member_plan_cw import member_plan_cw_held  # nested-meta AUDIT C
from core.member_plan_cw import (  # nested-meta AUDIT H
    member_plan_cw_dict, member_plan_cw_table, member_plan_cw_narrow, member_plan_cw_values,
)
from core.abi.abi_nested import MEMBER_CW_FORM_OPTION, MEMBER_CW_FORM_GIVEN  # nested-meta AUDIT H
from core.member_plan_own import member_plan_own_words, member_plan_own_read
from core.nan_canon import nan_f64
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_DICT
from core.member_schema_types import SCHEMA_DICT_NAMES  # lane w80-r-adapter
from ensemble.ensemble_member import (
    meta_plan_mint_with, meta_plan_lend, meta_plan_clone, meta_plan_release, _plan_lookup, _PlanSlotPtr,
)


def test_call_options() raises:
    var plan = MemberPlan()
    plan.params = [1.0, 2.0, 3.0]
    var plain = member_call_staged(plan, 0)
    require((plain.flags & MEMBER_FIT_OPTIONS) == 0, "a plan without call words hands none")
    require(plain.params == Int(plan.params.unsafe_ptr()) and plain.param_count == 3, "its NEW words stay")
    plan.call_options = [10.0, 4096.0]
    var staged = member_call_staged(plan, 0)
    require((staged.flags & MEMBER_FIT_OPTIONS) != 0, "a nested non-fit call carries MEMBER_FIT_OPTIONS")
    require(staged.params == Int(plan.call_options.unsafe_ptr()) and staged.param_count == 2,
            "the call words by address, no copy")
    var forwarded = member_call_of(plan, 0)
    forwarded.flags = 7  # a meta forwarding its caller's flags sets them first
    member_call_options(plan, forwarded)
    require(forwarded.flags == (7 | MEMBER_FIT_OPTIONS), "the words are added after the forwarded flags")


def test_fit_lent() raises:
    var words: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var plan = MemberPlan()
    plan.lent = Int(words.unsafe_ptr())
    plan.lent_rows = 2
    plan.lent_cols = 3
    plan.lent_slot = MEMBER_LENT_EVAL_X
    var call = MemberCall(plan.route)
    member_fit_lent(plan, call)
    require((call.flags & MEMBER_SEEDS_LENT) != 0, "lent words set MEMBER_SEEDS_LENT")
    require(call.eval_x.data == Int(words.unsafe_ptr()) and call.eval_x.rows == 2 and call.eval_x.cols == 3,
            "a supervised estimator's lent words go to eval_x, in their shape")
    require(not call.y.given(), "and not to y")
    plan.lent_slot = MEMBER_LENT_Y
    var unsupervised = MemberCall(plan.route)
    member_fit_lent(plan, unsupervised)
    require(unsupervised.y.data == Int(words.unsafe_ptr()), "an unsupervised estimator's go to y")
    plan.lent = 0
    var orphan = MemberCall(plan.route)
    member_fit_lent(plan, orphan)
    require((orphan.flags & MEMBER_SEEDS_LENT) == 0, "words no entry holds are never lent as a null view")
    var cw = MemberPlan()
    cw.cw_given.set([2.0, 0.5], False)
    var weighted = MemberCall(cw.route)
    member_fit_lent(cw, weighted)
    require((weighted.flags & MEMBER_CW_GIVEN) != 0 and weighted.y_given.rows == 2
            and weighted.y_given.dtype == MEMBER_F32, "the class-weight table is lent (float32 reader)")
    # lane core-owed-f: a float64 reader (SVC) takes the dict's own floats, as its standalone fit (was float32 only).
    # Fail-proof: narrow in `MemberCwGiven.set` for `wide` too.
    var wide = MemberPlan()
    wide.cw_given.set([0.1, 3.0], True)
    var wide_call = MemberCall(wide.route)
    member_fit_lent(wide, wide_call)
    require((wide_call.flags & MEMBER_CW_GIVEN) != 0 and wide_call.y_given.dtype == MEMBER_F64
            and wide.cw_given.weight(0) == 0.1, "a float64 reader's table is lent as float64, unrounded")
    _ = len(words)


def _dict(var numbers: List[Float64], var keys: List[String]) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_DICT, 0.0, String(""))
    v.numbers = numbers^
    v.keys = keys^
    return v^


def test_cw_codes() raises:
    var spec = member_plan_cw_spec(_dict([0.0, 1.0, 2.0, 0.5], List[String]()))
    var all_one = True
    var w = member_plan_cw_codes(spec, 3, all_one)
    require(len(w) == 3 and w[0] == 2.0 and w[1] == 0.5 and w[2] == 1.0, "keys weigh their codes, the rest 1.0")
    require(not all_one, "not all one")
    var ones = member_plan_cw_spec(_dict([0.0, 1.0, 1.0, 1.0], List[String]()))
    _ = member_plan_cw_codes(ones, 2, all_one)
    require(all_one, "every weight 1: all one")
    var extra = member_plan_cw_spec(_dict([0.0, 1.0, 7.0, 2.0, 3.0, 4.0], List[String]()))
    var full = member_plan_cw_codes(extra, 2, all_one)
    require(full[0] == 2.0 and full[1] == 3.0, "an extra key is ignored when every code is weighted")
    var absent = member_plan_cw_spec(_dict([5.0, 2.0], List[String]()))
    var said = String("")
    try:
        _ = member_plan_cw_codes(absent, 2, all_one)
    except error:
        said = String(error)
    require(said == "ValueError: The classes, [0, 1], are not in class_weight", "scikit-learn's absent-key words")
    var text = member_plan_cw_spec(_dict([2.0], ["a"]))
    said = String("")
    try:
        _ = member_plan_cw_codes(text, 2, all_one)
    except error:
        said = String(error)
    require(said == "ValueError: The classes, [0, 1], are not in class_weight", "a str key names no code")
    # lane w64-r-classweight (wave54 C1): a str key that spells a number names that code (R's named list, a MATLAB
    # struct's fields and a Julia Dict{String} key carry a numeric label only as text). Fail-proof: count every str key
    # as naming no code in `member_plan_cw_spec` (then the absent-key words above are said).
    # lane w80-r-adapter: only a dict of the language's NAMES does (an R named list, marked SCHEMA_DICT_NAMES at the
    # boundary); the same keys as a Python dict's str keys name no code (scikit-learn's lookup, its absent-key words).
    # Fail-proof: drop the mark's test in `member_plan_cw_spec` (then the str dict below is matched, not refused).
    var named = _dict([2.0, 0.5], ["0", "1.0"])
    named.integer = SCHEMA_DICT_NAMES
    var spelled = member_plan_cw_spec(named)
    var by_text = member_plan_cw_codes(spelled, 2, all_one)
    require(len(by_text) == 2 and by_text[0] == 2.0 and by_text[1] == 0.5, "a name spelling a code weighs it")
    var chosen = member_plan_cw_spec(_dict([2.0, 0.5], ["0", "1.0"]))
    said = String("")
    try:
        _ = member_plan_cw_codes(chosen, 2, all_one)
    except error:
        said = String(error)
    require(said == "ValueError: The classes, [0, 1], are not in class_weight",
            "a str key the caller chose names no code, even one spelling it")


def test_cw_held() raises:
    # nested-meta AUDIT C: a stack fold that lacks code 1 of three is re-coded onto its held codes [0, 2]; re-coded
    # class 1 weighs as code 2. Fail-proof: read the dict over the re-coded 0 .. h-1 (`member_plan_cw_codes(spec, 2)`).
    var spec = member_plan_cw_spec(_dict([0.0, 1.0, 2.0, 2.0, 5.0, 7.0], List[String]()))
    var held: List[Int32] = [0, 2]
    var all_one = True
    var w = member_plan_cw_held(spec, held, List[String](), all_one)
    require(len(w) == 2 and w[0] == 2.0 and w[1] == 7.0, "re-coded class c' weighs as its held code")
    require(not all_one, "not all one")
    var partial = member_plan_cw_spec(_dict([1.0, 3.0], List[String]()))
    var said = String("")
    try:
        _ = member_plan_cw_held(partial, held, List[String](), all_one)
    except error:
        said = String(error)
    require(said == "ValueError: The classes, [0, 2], are not in class_weight",
            "the absent-key rule over the held codes, listed as the codes")
    # AUDIT H: a labels fit's spec names its classes as scikit-learn prints them (MemberPlan.cw_names)
    var printed: List[String] = ["'a'", "'b'", "'c'"]
    said = String("")
    try:
        _ = member_plan_cw_held(partial, held, printed, all_one)
    except error:
        said = String(error)
    require(said == "ValueError: The classes, ['a', 'c'], are not in class_weight", "the labels, not the codes")


def test_cw_plan_tables() raises:
    # nested-meta AUDIT H: the plan-level bodies every META kind calls (core/member_plan_cw.mojo). Fail-proof: write
    # the GIVEN table for an OPTION plan in `member_plan_cw_write`.
    var plan = MemberPlan()
    plan.cw_form = MEMBER_CW_FORM_OPTION
    plan.cw_word = 1
    plan.fit_options = [0.0, 2.0]
    plan.cw_keys = member_plan_cw_spec(_dict([1.0, 4.0], List[String]()))
    require(member_plan_cw_dict(plan), "an OPTION plan has a dict")
    member_plan_cw_table(plan, 2)
    require(len(plan.fit_options) == 6 and plan.fit_options[2] == 2.0 and plan.fit_options[5] == 4.0,
            "the option table over the codes")
    require(plan.cw_given.count() == 0, "no GIVEN words for an OPTION plan")
    var given = MemberPlan()
    given.cw_form = MEMBER_CW_FORM_GIVEN
    given.cw_keys = member_plan_cw_spec(_dict([1.0, 4.0], List[String]()))
    var held: List[Int32] = [1, 2]
    member_plan_cw_narrow(given, held)
    require(given.cw_given.count() == 2 and given.cw_given.weight(0) == 4.0 and given.cw_given.weight(1) == 1.0,
            "the GIVEN table over a lacking fold's held codes")
    # lane core-owed-f: a nested SVC's table is float64, its standalone fit's words (0.1 is not a float32 value)
    var svc = MemberPlan()
    svc.family = MEMBER_FAMILY_KERNEL_SVM
    svc.cw_form = MEMBER_CW_FORM_GIVEN
    svc.cw_keys = member_plan_cw_spec(_dict([0.0, 0.1], List[String]()))
    member_plan_cw_table(svc, 2)
    require(len(svc.cw_given.wide) == 2 and svc.cw_given.weight(0) == 0.1 and svc.cw_given.weight(1) == 1.0,
            "a nested SVC's GIVEN table is float64")
    # an IterativeImputer step: the dict keyed by the target's VALUES
    var step = MemberPlan()
    step.cw_form = MEMBER_CW_FORM_GIVEN
    step.cw_keys = member_plan_cw_spec(_dict([10.0, 3.0], List[String]()))
    var values: List[Float64] = [-0.25, 10.0, 10.25]
    member_plan_cw_values(step, values, 3)
    require(step.cw_given.count() == 3 and step.cw_given.weight(1) == 3.0 and step.cw_given.weight(0) == 1.0,
            "a value's weight")
    var absent = MemberPlan()
    absent.cw_form = MEMBER_CW_FORM_GIVEN
    absent.cw_keys = member_plan_cw_spec(_dict([7.0, 3.0], List[String]()))
    var said = String("")
    try:
        member_plan_cw_values(absent, values, 3)
    except error:
        said = String(error)
    require(said == "ValueError: The classes, [-0.25, 10, 10.25], are not in class_weight",
            "scikit-learn's words over the step's values (an integral value as an int)")
    require(not member_plan_cw_dict(MemberPlan()), "a plan without a dict")


def _given_plan(var numbers: List[Float64], var keys: List[String]) -> MemberPlan:
    var plan = MemberPlan()
    plan.cw_form = MEMBER_CW_FORM_GIVEN
    plan.cw_keys = member_plan_cw_spec(_dict(numbers^, keys^))
    return plan^


def test_cw_keyed_by_labels() raises:
    # audit w1092b: a dict is keyed by the labels of the y its estimator is fitted on. Fail-proof: return at once from
    # `member_plan_cw_rekey` (the arm w1092b-class-dict-read-by-code).
    var one_two: List[Float64] = [1.0, 2.0]
    var numbered = _given_plan([1.0, 5.0], List[String]())
    member_plan_cw_values(numbered, one_two, 2)
    require(numbered.cw_given.count() == 2 and numbered.cw_given.weight(0) == 5.0 and numbered.cw_given.weight(1) == 1.0,
            "{1: 5} over the labels 1, 2 weighs code 0")
    member_plan_cw_values(numbered, one_two, 2)
    require(numbered.cw_given.weight(0) == 5.0 and numbered.cw_given.weight(1) == 1.0, "matched once, not twice")
    # the texts 'a' and 'b', as core/label_values.mojo tells them: [a NaN, 2 texts, one character each, 97, 98]
    var texts: List[Float64] = [nan_f64(), 2.0, 1.0, 1.0, 97.0, 98.0]
    var spelled = _given_plan([5.0], ["b"])
    member_plan_cw_values(spelled, texts, 2)
    require(spelled.cw_given.weight(0) == 1.0 and spelled.cw_given.weight(1) == 5.0, "{'b': 5} weighs code 1")
    # a number names no text: scikit-learn's words, with the labels as Python prints them
    var said = String("")
    try:
        var number = _given_plan([1.0, 5.0], List[String]())
        member_plan_cw_values(number, texts, 2)
    except error:
        said = String(error)
    require(said == "ValueError: The classes, ['a', 'b'], are not in class_weight", "a number names no text")
    # a fold that lacks the label 1 of 1, 2, 3 keeps the others' weights
    var three: List[Float64] = [1.0, 2.0, 3.0]
    var folded = _given_plan([1.0, 2.0, 3.0, 4.0, 2.0, 0.5], List[String]())
    member_plan_cw_values(folded, three, 3)
    member_plan_cw_narrow(folded, [1, 2])
    require(folded.cw_given.count() == 2 and folded.cw_given.weight(0) == 2.0 and folded.cw_given.weight(1) == 0.5,
            "the held labels' weights")


def test_cw_shorter_table() raises:
    # audit w1092b: a fold's shorter table over a longer one leaves no weight behind it (a tree reads the count of
    # monotonic_cst at word 8). Fail-proof: drop the loop over the longer table's other classes.
    var options: List[Float64] = [0.0, 2.0]
    var five: List[Float64] = [2.0, 3.0, 4.0, 5.0, 6.0]
    member_plan_cw_option_table(options, 1, five, False)
    require(len(options) == 9 and options[8] == 6.0, "five weights from word 4")
    var three: List[Float64] = [2.0, 3.0, 4.0]
    member_plan_cw_option_table(options, 1, three, False)
    require(len(options) == 9 and options[2] == 3.0 and options[6] == 4.0, "three weights")
    require(options[7] == 0.0 and options[8] == 0.0, "and nothing after them")


def test_cw_option_table() raises:
    var options: List[Float64] = [0.0, 2.0]
    var weights: List[Float64] = [2.0, 0.5, 1.0]
    member_plan_cw_option_table(options, 1, weights, False)
    require(len(options) == 7, "the table after the word: k, all-one, k weights")
    require(options[1] == 2.0 and options[2] == 3.0 and options[3] == 0.0, "the word kept, then k and all-one")
    require(options[4] == 2.0 and options[5] == 0.5 and options[6] == 1.0, "the weights in class order")


def test_own_words_round_trip() raises:
    var plan = MemberPlan()
    plan.fit_options = [0.0, 2.0, 3.0]
    plan.fit_flags = (1 << 62) | 5
    plan.call_options = [10.0]
    plan.lent_rows = 1
    plan.lent_cols = 3
    plan.lent_slot = MEMBER_LENT_EVAL_X
    plan.cw_form = MEMBER_CW_FORM_GIVEN  # nested-meta AUDIT H: the class_weight block
    plan.cw_word = -1
    plan.cw_keys = [0.0, 1.0, 10.0, 3.0]
    var aux: List[Float32] = [0.1, -2.5, 3.0e-7]
    var words: List[Float64] = [9.0]  # an owner's own words before
    member_plan_own_words(plan, aux, words)
    var back = MemberPlan()
    var got = List[Float32]()
    var end = member_plan_own_read(words, 1, back, got)
    require(end == len(words), "every word read")
    require(back.fit_options == plan.fit_options and back.fit_flags == plan.fit_flags, "fit words and flags")
    require(back.call_options == plan.call_options, "call words")
    require(back.lent_rows == 1 and back.lent_cols == 3 and back.lent_slot == MEMBER_LENT_EVAL_X, "the lent shape")
    require(back.cw_form == MEMBER_CW_FORM_GIVEN and back.cw_word == -1 and back.cw_keys == plan.cw_keys,
            "the class_weight block (AUDIT H)")
    for k in range(len(aux)):  # small-loop(three words)
        require(bitcast[DType.uint32](got[k]) == bitcast[DType.uint32](aux[k]), "the lent words bit for bit")
    var none = MemberPlan()
    var empty = List[Float32]()
    require(member_plan_own_read(words, len(words), none, empty) == len(words) and len(none.fit_options) == 0,
            "an owner made with none reads none")


def _lent_of(handle: Int, u: Int) raises -> Int:
    return _PlanSlotPtr(unsafe_from_address=_plan_lookup(handle))[].plans[u].lent


def test_lent_words_outlive_the_source() raises:
    comptime cases = 4
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())

    def one_case(c: Int) {imm failed_at}:
        try:
            var plan = MemberPlan()
            plan.lent_rows = 1
            plan.lent_cols = 2 + c
            plan.lent_slot = MEMBER_LENT_EVAL_X
            plan.lent_index = 1
            var plans: List[MemberPlan] = [plan^]
            var source = meta_plan_mint_with(plans^, List[Float64](), List[Int](), [0], List[Float64](),
                                             List[List[Int32]](), List[List[Int32]]())
            var words = List[Float32](capacity=2 + c)
            for k in range(2 + c):  # small-loop(a case's few words)
                words.append(Float32(c * 10 + k))
            var lent = List[List[Float32]]()
            lent.append(words^)
            meta_plan_lend(source, lent^)
            var copy = meta_plan_clone(source)
            var at_source = _lent_of(source, 0)
            var at_copy = _lent_of(copy, 0)
            meta_plan_release(source)  # the META freed while its copy (an export's entry) lives
            var ok = at_copy != 0 and at_copy != at_source
            var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at_copy)
            for k in range(2 + c):  # small-loop(a case's few words)
                ok = ok and p[k] == Float32(c * 10 + k)
            meta_plan_release(copy)
            if not ok:
                MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = UInt8(1)
        except:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = UInt8(2)

    host_parallelize(one_case, cases)
    for c in range(cases):  # small-loop(the cases' verdicts)
        require(failed[c] == UInt8(0), "case " + String(c) + ": a copy's lent words are its own and outlive the source")
    _ = len(failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
