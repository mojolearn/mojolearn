# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed class-weight validation and existing Float64-to-Float32 publication."""
from std.math import isfinite
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk


def class_weight_text_key(text: String, mut whole: Int64, mut is_whole: Bool, mut ok: Bool) -> Float64:
    """The number a class_weight dict's TEXT key spells, for a fit whose classes are NUMBERS (lane w64-r-classweight,
    wave54 C1). R's only map is a named list or vector, a MATLAB struct's field names and a Julia Dict{String} key are
    text too, so `class_weight = list("0" = 1, "1" = 2)` reaches the core with the keys "0" and "1": the key names the
    numeric class whose number it spells ("3", "+3", "3.0", "3e0" name 3 and 3.0, as the numeric key 3 does), admitted
    here once for every language. (Lane w80-r-adapter: asked only for a dict of R's NAMES, SCHEMA_DICT_NAMES; a str
    key of a language that has numeric keys, Python, Julia, MATLAB, names no numeric class, as scikit-learn.) Audit
    w64a-keys-runner: the key is read EXACTLY, never rounded, so it names a class only when its decimal value IS that
    class's value: the grammar is [+-] digits [. digits] [(e|E) [+-] digits] (at least one mantissa digit; no space,
    no hex, no 'nan' / 'inf', nothing else); a whole value of int64's range is `whole` (`is_whole`; an int64 class
    compares exactly, past 2^53 too; a float class only when it is that integer exactly); a fractional value is
    returned only when it is a double exactly (its decimal mantissa divisible by 5^d, d its decimal places, and the
    quotient below 2^53), else it names no class (was: the stdlib's `atof`, whose rounded value matched a class the
    key does not spell, e.g. "4503599627370497.5" named 4503599627370498). `ok` is False for a text that spells no
    number or no exact value: it names no class (scikit-learn's absent-key words when a class is then left
    unweighted). Text classes keep exact text matching (the caller never asks then). One pass over a key's few bytes;
    called once per (key, class) pair of a fit given a text-keyed dict only."""
    ok = False
    is_whole = False
    whole = 0
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    var negative = False
    if i < n and (b[i] == 43 or b[i] == 45):  # + -
        negative = b[i] == 45
        i += 1
    var mant = UInt64(0)  # the significant digits (leading zeros dropped, trailing zeros held in `zeros`)
    var sig = 0  # digits folded into `mant`
    var zeros = 0  # zeros after the last nonzero digit, not folded
    var digits = 0  # mantissa digits read
    var places = 0  # digits after the point
    var point = False
    while i < n:  # small-loop(one key's mantissa bytes)
        var c = b[i]
        if c == 46:  # .
            if point:
                return 0.0
            point = True
            i += 1
            continue
        if c < 48 or c > 57:
            break
        digits += 1
        if point:
            places += 1
        if c == 48:
            if sig > 0:
                zeros += 1
        else:
            if sig + zeros + 1 > 19:  # past 19 significant digits: no int64 and no exact double spelled this way
                return 0.0
            for _ in range(zeros):  # small-loop(the held zeros, at most 18)
                mant = mant * 10
            mant = mant * 10 + UInt64(Int(c) - 48)
            sig += zeros + 1
            zeros = 0
        i += 1
    if digits == 0:
        return 0.0
    var e10 = 0
    if i < n and (b[i] == 101 or b[i] == 69):  # e E
        i += 1
        var e_negative = False
        if i < n and (b[i] == 43 or b[i] == 45):
            e_negative = b[i] == 45
            i += 1
        var e_digits = 0
        while i < n and b[i] >= 48 and b[i] <= 57:  # small-loop(one key's exponent bytes)
            if e10 < 100000:  # past it the value is no int64 and no exact double either way
                e10 = e10 * 10 + (Int(b[i]) - 48)
            e_digits += 1
            i += 1
        if e_digits == 0:
            return 0.0
        if e_negative:
            e10 = -e10
    if i != n:
        return 0.0
    if mant == 0:
        is_whole = True
        ok = True
        return 0.0
    e10 += zeros - places  # value = mant * 10^e10
    if e10 >= 0:
        var v = mant
        for _ in range(e10):  # small-loop(the exponent: at most 19 rounds before the int64 bound stops it)
            if v > UInt64(922337203685477580):  # v * 10 would pass int64's largest value
                return 0.0
            v = v * 10
        if v > UInt64(9223372036854775807):
            return 0.0
        whole = v.cast[DType.int64]()
        if negative:
            whole = -whole
        is_whole = True
        ok = True
        return whole.cast[DType.float64]()
    var d = -e10
    if d > 27:  # 5^28 exceeds any 19-digit mantissa: not a double exactly
        return 0.0
    var p5 = UInt64(1)
    for _ in range(d):  # small-loop(the decimal places, at most 27)
        p5 = p5 * 5
    if mant % p5 != 0:
        return 0.0
    var q = mant // p5
    if q >= UInt64(9007199254740992):  # past 2^53: not a double exactly
        return 0.0
    var value = q.cast[DType.float64]()
    for _ in range(d):  # small-loop(the decimal places: an exact halving each)
        value = value * 0.5
    ok = True
    return -value if negative else value


def class_weight_kind(kind: Int) raises:
    if kind != 3 and kind != 4:
        raise Error("class weights must be finite nonnegative real numbers")


def class_weight_dict_refused(unknown_keys: Int, unweighted_classes: Int) -> Bool:
    """The one absent-key rule of a class_weight dict, for every door and
    member: scikit-learn 1.9.1 compute_class_weight (utils/class_weight.py
    101-120) refuses a dict naming a label absent from y only when some class
    of y is also left unweighted by it. A dict that weights every class of y
    may name extra labels; they are ignored. `unknown_keys`: the dict's keys
    that name no class of y; `unweighted_classes`: y's classes the dict does
    not name."""
    return unknown_keys > 0 and unweighted_classes > 0


def class_weight_absent_words(listed: String) -> String:
    """scikit-learn 1.9.1's words for a dict that `class_weight_dict_refused`
    refuses (sklearn/utils/class_weight.py:116-120, compute_class_weight):
    `listed` is the printed list of y's classes the dict leaves unweighted,
    `np.array(unweighted_classes).tolist()` (lane mf-gate6: the one body of
    these words for every door and member)."""
    return "The classes, " + listed + ", are not in class_weight"


def class_weight_absent_values(unweighted: List[Float64]) -> String:
    """`class_weight_absent_words` over numeric classes (a member step whose
    classes are its target's values, x_prep/iterimp_run.mojo): scikit-learn
    lists `int(c)` per class (class_weight.py:105-106), so an integral class
    prints as an integer ("[0, 2]"). The classes reaching here are integral
    (a continuous target is refused before); one beyond the int64 range
    prints as its float."""
    var listed = String("[")
    for i in range(len(unweighted)):  # driver-loop: over the unweighted classes (refusal words only)
        if i > 0:
            listed += ", "
        var c = unweighted[i]
        if c > -9.2e18 and c < 9.2e18:
            listed += String(Int(c))
        else:
            listed += String(c)
    listed += "]"
    return class_weight_absent_words(listed)


def class_weight_value(value: Float64) raises:
    if not isfinite(value) or value < 0:
        raise Error("class weights must be finite nonnegative real numbers")


struct ClassWeightInputs(Movable):
    var values: List[Float64]
    var all_one: Bool

    def __init__(out self):
        self.values = List[Float64]()
        self.all_one = True

    def append(mut self, value: Float64, exact_one: Bool) raises:
        # UNPACK calls this after each exact scalar conversion. Checking here
        # preserves the earlier invalid-value error over a later conversion
        # error. No Python object or scalar comparison enters this native state.
        class_weight_value(value)
        self.append_validated(value, exact_one)

    def append_validated(mut self, value: Float64, exact_one: Bool):
        self.values.append(value)
        self.all_one = self.all_one and exact_one


struct ClassWeightPlan(Movable):
    var all_one: Bool
    var words: List[Float32]

    def __init__(out self, all_one: Bool, var words: List[Float32]):
        self.all_one = all_one
        self.words = words^


def class_weight_all_one(values: List[Float64]) raises -> Bool:
    var count = len(values)
    var tasks = host_predict_task_count_work(max(1, count), max(1, count) * 3)
    var chunk = host_predict_chunk(max(1, count), tasks)
    var bad = List[Int](length=tasks, fill=0)
    var units = List[Int](length=tasks, fill=1)
    var source = values.unsafe_ptr()
    var bp = bad.unsafe_ptr()
    var up = units.unsafe_ptr()
    def task(worker: Int) {imm source, imm bp, imm up, imm count, imm chunk}:
        var valid = True
        var all_one = True
        for i in range(worker * chunk, min((worker + 1) * chunk, count)):
            var value = source[unsafe_offset=i]
            valid = valid and isfinite(value) and value >= 0
            all_one = all_one and value == 1
        bp[unsafe_offset=worker] = Int(not valid)
        up[unsafe_offset=worker] = Int(all_one)
    host_parallelize(task, tasks)
    var all_one = True
    for worker in range(tasks):  # fixed worker summaries after the join
        if bad[worker]:
            raise Error("class weights must be finite nonnegative real numbers")
        all_one = all_one and units[worker] != 0
    _ = values
    return all_one


def class_weight_plan(values: List[Float64], all_one: Bool) raises -> ClassWeightPlan:
    # Exact source equality was captured at admission. Extended precision
    # 1+epsilon may round to Float64/Float32 1 while still requiring row weights.
    if all_one:
        return ClassWeightPlan(True, List[Float32]())
    var count = len(values)
    var words = List[Float32](unsafe_uninit_length=count)
    var tasks = host_predict_task_count_work(max(1, count), max(1, count) * 4)
    var chunk = host_predict_chunk(max(1, count), tasks)
    var bad = List[Int](length=tasks, fill=0)
    var positive = List[Int](length=tasks, fill=0)
    var source = values.unsafe_ptr()
    var dst = words.unsafe_ptr()
    var bp = bad.unsafe_ptr()
    var pp = positive.unsafe_ptr()
    def task(worker: Int) {imm source, imm dst, imm bp, imm pp, imm count, imm chunk}:
        var failed = False
        var has_positive = False
        for i in range(worker * chunk, min((worker + 1) * chunk, count)):
            var value = source[unsafe_offset=i]
            var narrowed = Float32(value)
            failed = failed or not isfinite(narrowed) or (value > 0 and narrowed == 0)
            dst[unsafe_offset=i] = narrowed
            has_positive = has_positive or narrowed > 0
        bp[unsafe_offset=worker] = Int(failed)
        pp[unsafe_offset=worker] = Int(has_positive)
    host_parallelize(task, tasks)
    var has_positive = False
    for worker in range(tasks):  # worker summaries, not a serial data pass
        if bad[worker]:
            raise Error("class weights must remain finite and nonzero when positive in Float32")
        has_positive = has_positive or positive[worker] != 0
    if not has_positive:
        raise Error("class weights must have positive total")
    _ = values
    return ClassWeightPlan(False, words^)


# Moved verbatim from bindings/class_weight_rows_run.mojo (lane bindings-inline, 2026-11-22).
# RUN of the class-weight row plan (bindings/class_weight_rows_boundary.mojo):
# the typed plan built from admitted per-class weights, which the door runs with
# the GIL released. No Python import (tools/python_free_dirs.sh). Lane
# rs-shared-infra-b (2026-11-12): moved word for word; one weight per class,
# nothing to split across cores.

def class_weight_rows_plan(mut inputs: ClassWeightInputs, balanced: Bool) raises -> ClassWeightPlan:
    """`class_weight_plan_admitted`'s GIL-released step: for "balanced" the
    all-one flag of the computed ratios, then the per-class plan."""
    if balanced:
        inputs.all_one = class_weight_all_one(inputs.values)
    return class_weight_plan(inputs.values, inputs.all_one)
