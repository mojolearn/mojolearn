# SPDX-License-Identifier: Apache-2.0
"""Typed class-weight validation and existing Float64-to-Float32 publication."""
from std.math import isfinite
from std.collections.string import atof
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk


def class_weight_text_key(text: String, mut whole: Int64, mut is_whole: Bool, mut ok: Bool) -> Float64:
    """The number a class_weight dict's TEXT key spells, for a fit whose classes are NUMBERS (lane w64-r-classweight,
    wave54 C1). R's only map is a named list or vector, a MATLAB struct's field names and a Julia Dict{String} key are
    text too, so `class_weight = list("0" = 1, "1" = 2)` reaches the core with the keys "0" and "1": the key names the
    numeric class whose number it spells ("3" names 3 and 3.0, as the numeric key 3 does), admitted here once for every
    language. An optional sign then decimal digits is an exact integer (`is_whole`, `whole`: an int64 class compares
    exactly, past 2^53 too); any other spelling of a decimal or exponent number is read by the stdlib's correctly
    rounded `atof`. `ok` is False for a text that spells no number: it names no class (scikit-learn's absent-key words
    when a class is then left unweighted). Text classes keep exact text matching (the caller never asks then). One
    pass over a key's few bytes; called once per (key, class) pair of a fit given a text-keyed dict only."""
    ok = False
    is_whole = False
    whole = 0
    var b = text.as_bytes()
    var n = len(b)
    if n == 0:
        return 0.0
    var negative = b[0] == 45
    var lo = 1 if (b[0] == 43 or b[0] == 45) else 0
    if lo == n:
        return 0.0
    var digits_only = True
    for i in range(lo, n):  # small-loop(one key's bytes)
        var c = b[i]
        if c >= 48 and c <= 57:
            continue
        digits_only = False
        if not (c == 46 or c == 101 or c == 69 or c == 43 or c == 45):  # . e E + -: atof's number spellings
            return 0.0
    if digits_only and n - lo <= 18:  # 18 digits: below int64's bound, no overflow
        var v = Int64(0)
        for i in range(lo, n):  # small-loop(one key's digits)
            v = v * 10 + Int64(Int(b[i]) - 48)
        whole = -v if negative else v
        is_whole = True
        ok = True
        return Float64(whole)
    try:
        var value = atof(text)
        ok = True
        return value
    except:
        return 0.0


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
            var value = source[i]
            valid = valid and isfinite(value) and value >= 0
            all_one = all_one and value == 1
        bp[worker] = Int(not valid)
        up[worker] = Int(all_one)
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
            var value = source[i]
            var narrowed = Float32(value)
            failed = failed or not isfinite(narrowed) or (value > 0 and narrowed == 0)
            dst[i] = narrowed
            has_positive = has_positive or narrowed > 0
        bp[worker] = Int(failed)
        pp[worker] = Int(has_positive)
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
