# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What the optimize family's typed function entries share (lane w730: moved out of optimize/optimize_fn_entry.mojo,
words unchanged, when the scalar and least-squares functions got files of their own): the options dict (S-DICT: keys +
numbers), a UserObjective's plan, a caller's shape, and the one-variable program. Python-free; no state; each once per
call."""
from std.memory import unsafe_memcpy
from core.fn_f5_shared import (
    f5_count, f5_lent, F5IntPtr, F5FloatPtr, f5_rank_shape, f5_addr, f5_field, f5_mint,
)
from core.device_lent import lent_home  # lane w1318: args given as a tensor on the device
from core.device_write import on_device
from core.host_ran import HOST_RAN_REPORTS
from core.lent_options import LentOptions, lent_options
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append, result_ran_on_cpu
from core.result_store import ResultArray
from core.member_state_entry import member_state_find
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots
from bayes.bayes_schema import (
    BAYES_USER_HEAD, bayes_program_is_kept, bayes_program_kept, bayes_program_record, bayes_program_record_plan,
)
from autograd.program_literals import ProgramLiterals
from optimize.lent_parts import I_ARGS_COUNT, I_ARGS_THERE, LentParts, S_ARGS_COUNT, S_ARGS_THERE
from usermodel.lower import (
    UmRecord, um_bind_last_inputs, um_file_name, um_lower_file_wide, um_plan_header, um_record_value,
)
from usermodel.words import UH_OUTN

#: core/member_param_tree.mojo SCHEMA_VALUE_TREE (restated: the record tuple of a UserObjective's program)
comptime _PROGRAM_TREE = 16

#: the request's options dict (optimize/optimize_fn_entry.mojo's module note)
comptime A_OPT_VALUES = 8
comptime A_OPT_KEYS = 9
comptime I_OPT_COUNT = 82
comptime I_OPT_KEYS = 83
comptime I_EXTENTS = 8
#: args (`opt_args`) in every request but minimize's own (whose args_0 to args_2 are arrays 1, 2 and a number): the address,
#: the float of a single number, and the shape's first int in the optimize table and in the search table
comptime A_ARGS = 7
comptime F_ARGS = 15
comptime I_ARGS = 63
comptime S_ARGS = 95
#: the same words of a second one: fmin_cobyla's consargs, in its own request and in the one it makes of minimize
comptime A_RULE_ARGS = 6
comptime F_RULE_ARGS = 13
comptime I_RULE_ARGS = 40


def opt_where(name: String) -> String:
    return "mojolearn.optimize." + name


def opt_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Array k's shape as the caller gave it (rank int k, extents from int 8 + 8 k)."""
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


# ---------------------------------------------------------------- the RESULT's fields


def opt_put(name: String, src: List[Float32], at: Int, shape: List[Int]) -> ResultArray:
    """A float32 field of `shape`: src's words from `at` on."""
    var f = f5_field(name, MEMBER_F32, shape, False)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))
    var count = 1
    for k in range(len(shape)):  # small-loop(the field's axes)
        count *= shape[k]
    unsafe_memcpy(dest=dst, src=src.unsafe_ptr().unsafe_offset(at), count=count)  # PACK: the field's words
    return f^


def opt_put_one(name: String, v: Float32) -> ResultArray:
    var f = f5_field(name, MEMBER_F32, List[Int](), False)
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))[unsafe_offset=0] = v
    return f^


def opt_put_int(name: String, v: Int) -> ResultArray:
    var f = f5_field(name, MEMBER_I32, List[Int](), False)
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))[unsafe_offset=0] = Int32(v)
    return f^


def opt_put_flag(name: String, v: Bool) -> ResultArray:
    var f = f5_field(name, MEMBER_U8, List[Int](), True)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))[unsafe_offset=0] = UInt8(1) if v else UInt8(0)
    return f^


def opt_put_column(name: String, src: List[Float32], first: Int, step: Int, shape: List[Int], flag: Bool) -> ResultArray:
    """One whole number a problem (int32), or one flag (`flag`: a byte), src's words first, first + step, ..."""
    var count = 1
    for k in range(len(shape)):  # small-loop(the field's axes)
        count *= shape[k]
    var f = f5_field(name, MEMBER_U8 if flag else MEMBER_I32, shape, True)
    var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))
    for k in range(count):  # PACK: the problems
        var v = Int(src[first + k * step])
        if flag:
            bytes[unsafe_offset=k] = UInt8(1) if v != 0 else UInt8(0)
        else:
            words[unsafe_offset=k] = Int32(v)
    return f^


def opt_ran_on_cpu(mut fields: List[ResultArray], why: String):
    """The call's body ran on the CPU: `why`, one clause (core/result_array.mojo THE WHERE-IT-RAN WORD). Nothing in a CPU
    library, which runs every call there."""
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(fields, why)


def opt_mint_noted(var fields: List[ResultArray], notices: List[String], category: Int, result: Int,
                   ran: String = "") raises:
    """The RESULT with the call's notices, all of one category, then `ran`: where a data-sized part of the call ran
    (core/host_ran.mojo's words; empty: nothing to say), a user notice."""
    var categories = List[Int](length=len(notices), fill=category)
    if ran.byte_length() > 0:
        var texts = notices.copy()
        texts.append(ran)
        categories.append(MEMBER_NOTICE_CATEGORY_USER)
        result_notices_append(fields, texts, categories)
    elif len(notices) > 0:
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- the options dicts (S-DICT: keys + numbers)


#: the dict itself: core/lent_options.mojo, the one reader
comptime OptOptions = LentOptions


def opt_options(a: F5IntPtr, q: F5IntPtr, count_at: Int = I_OPT_COUNT, keys_at: Int = I_OPT_KEYS) raises -> OptOptions:
    """The lent dict (S-DICT): `count` numbers at address 8, their keys joined by chr(31) at address 9. `count_at`,
    `keys_at`: the ints that hold the two lengths (least_squares, whose 82 and 83 are taken, gives its own)."""
    return lent_options(a[unsafe_offset=A_OPT_VALUES], a[unsafe_offset=A_OPT_KEYS], q[unsafe_offset=count_at], q[unsafe_offset=keys_at])


def opt_int(v: Float64, what: String, where: String) raises -> Int:
    """The door's `_opt_int` over a C number: a fraction (or NaN) is not an int (the C value has no int kind)."""
    if not (v == v) or Float64(Int(v)) != v:
        raise Error("TypeError: " + where + ": " + what + " must be an int, got float")
    return Int(v)


def opt_unknown(v: OptOptions, known: List[String]) -> String:
    """SciPy's notice of the options its method does not take (scipy/optimize/_optimize.py:176-182
    `_check_unknown_options`: "Unknown solver options: k1, k2", an OptimizeWarning), "" when every key is known. Once
    per call, only when a key was not found (the method's few keys against the caller's few)."""
    var text = String("")
    for k in range(len(v.keys)):  # small-loop(the caller's option keys: a handful)
        var found = False
        for j in range(len(known)):  # small-loop(the method's option keys: a dozen)
            if v.keys[k] == known[j]:
                found = True
                break
        if not found:
            text += (", " if text.byte_length() > 0 else "") + v.keys[k]
    return ("Unknown solver options: " + text) if text.byte_length() > 0 else String("")


# ---------------------------------------------------------------- a UserObjective's plan


def opt_objective_plan(handle: Int, where: String, wrong: String) raises -> List[Float32]:
    """The plan of a UserObjective SPECIFICATION state (lane misc-a, 2026-12-07; core/schema/optimize_objective.json):
    its construction ran the program hook (bayes/bayes_schema.mojo `bayes_program_hook`: usermodel/lower.mojo
    `um_lower_file` of the saved program's path, the plan packed after the BAYES_USER_HEAD head words, its float32 word
    count at word 1), so the plan is read back from the state's NEW words, never lowered twice. A program the hook
    could not lower (its stage is fit, as Python's UserObjective holds its argument and minimize lowers it) packs no
    plan: it is lowered here, so the loader's own words are raised, as the door raises them at minimize. Another
    state is refused in the parameter's words. Once per call (a copy of the plan's words). `wrong`: those words (the
    parameter that gave the state: user_objective, or fun as Python's minimize(UserObjective(...), x0); parity-api
    audit, 2026-12-09: a state given as fun was refused in user_objective's words)."""
    var wide = ProgramLiterals()
    return opt_objective_plan_wide(handle, where, wrong, wide)


def opt_objective_plan_wide(handle: Int, where: String, wrong: String,
                            mut wide: ProgramLiterals) raises -> List[Float32]:
    """`opt_objective_plan`, and in `wide` the plan's words that float32 rounded with their numbers, for a 64-bit
    evaluation (usermodel/lower.mojo `um_widen_plan`): behind the plan in the state's words."""
    var plan = List[Float32]()
    if opt_objective_packed(handle, plan, wide):
        return plan^
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        raise Error("TypeError: " + where + ": " + wrong + " (got " + record.name + ")")
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] == "program" and record.values[k].kind == SCHEMA_VALUE_TEXT:
            return um_lower_file_wide(record.values[k].text, wide)  # the loader's refusal in its words
        if record.keys[k] == "program" and record.values[k].kind == _PROGRAM_TREE:
            # the record tuple as a TREE (lane parity-large-a): the lowering's refusal in its words
            return bayes_program_record_plan(record.values[k], record.name, wide)
    raise Error("TypeError: " + where + ": the UserObjective names no saved program (pass the path a program was "
                + "saved to: mojolearn.ops Program.save)")


def opt_objective_packed(handle: Int, mut plan: List[Float32], mut wide: ProgramLiterals) raises -> Bool:
    """WHICH EVALUATOR A PROGRAM TAKES, read where its plan is read (audit w1253a): True, with the plan (and `wide`, as
    `opt_objective_plan_wide`), where the UserObjective's construction packed one, which it does of every program the point
    evaluator runs. False, and nothing written, for any other handle (0: none): the caller then asks whether the program calls
    functions of the library (optimize/asked_programs.mojo, asked_run.mojo, points_asked_plan.mojo), or lets
    `opt_objective_plan` refuse it. So a call with an ordinary program makes the ONE state lookup it made before a program
    could call the library, and no other. Once per program and call."""
    if handle == 0:
        return False
    var entry = member_state_find(handle)
    ref record = entry[].record
    ref w = record.words
    var count = Int(w[1]) if len(w) > 1 else 0
    if record.name != "UserObjective" or count < 1 or len(w) < BAYES_USER_HEAD + member_words_f32_slots(count):
        return False
    var at = BAYES_USER_HEAD + member_words_f32_slots(count)
    var rounded = Int(w[at]) if len(w) > at else 0
    if len(w) > at + 2 * rounded:
        for k in range(rounded):  # admission: the numbers float32 rounded, once per call
            wide.at.append(Int(w[at + 1 + 2 * k]))
            wide.value.append(w[at + 2 + 2 * k])
    plan = member_words_take_f32(Int(w.unsafe_ptr()), BAYES_USER_HEAD, count)
    return True


def opt_objective_record(handle: Int, where: String, wrong: String) raises -> UmRecord:
    """The record of a UserObjective's program itself, for a call that lowers it at several input lengths
    (usermodel/lower.mojo `um_lower_record_sized`; lane w864), out of the state's words: the program was admitted at the
    objective's construction and its file is not read again (audit w865). A program that could not be lowered there packed
    nothing: it is read where it was named, so that the loader's or the lowering's own words refuse it. Once per call."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        raise Error("TypeError: " + where + ": " + wrong + " (got " + record.name + ")")
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] != "program":
            continue
        ref named = record.values[k]
        var kept = bayes_program_is_kept(record.words)
        if named.kind == SCHEMA_VALUE_TEXT:
            if kept:
                return bayes_program_kept(record.words, um_file_name(named.text))
            return um_record_value(named.text, named.texts)  # (lane w883: a path, or [form, path])
        if named.kind == _PROGRAM_TREE:
            if kept:
                return bayes_program_kept(record.words, record.name + ": the program record")
            return bayes_program_record(named, record.name)
    raise Error("TypeError: " + where + ": the UserObjective names no saved program (pass the path a program was "
                + "saved to: mojolearn.ops Program.save)")


def opt_args(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, word: Int, address: Int = A_ARGS,
             number: Int = F_ARGS) raises -> List[Float32]:
    """scipy's args as every optimizer and root finder packs them (lane w829): int `word` the shape of the numbers at
    `address` (its rank, the extents after it; the numbers are float64, one behind another), or -1 and one number at float
    `number`; no address: none. Of a call that gave them as a tensor on the device (`opt_args_there`) they come home here,
    once, counted: a function that reads them there asks `opt_args_behind`."""
    var there = opt_args_there(q, word)
    if there > 0:
        return lent_home(a[unsafe_offset=address], there)
    var args = List[Float32]()
    if q[unsafe_offset=word] < 0:
        args.append(Float32(f[unsafe_offset=number]))
        return args^
    if a[unsafe_offset=address] == 0:
        return args^
    var given = f5_lent[DType.float64](a[unsafe_offset=address], f5_count(f5_rank_shape(q, word, word + 1)))
    for k in range(len(given)):  # admission: args' numbers, as float32 programs read them
        args.append(Float32(given[k]))
    return args^


@always_inline
def opt_args_there(q: F5IntPtr, word: Int) -> Int:
    """How many numbers of args lie on the device, float32 at the address their host words would have (lane w1318); 0: none do.
    `word` as `opt_args`'; a constraint program's own args are never lent. One bit test a call."""
    if word == S_ARGS and on_device(q[unsafe_offset=S_ARGS_THERE]):
        return q[unsafe_offset=S_ARGS_COUNT]
    if word == I_ARGS and on_device(q[unsafe_offset=I_ARGS_THERE]):
        return q[unsafe_offset=I_ARGS_COUNT]
    return 0


def opt_args_behind(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, word: Int, mut parts: LentParts) raises -> List[Float32]:
    """`opt_args` for a run that reads args where they lie (lane w1318): of numbers on the device the list holds none, and
    `parts` says where they are (`LentParts.behind`)."""
    var there = opt_args_there(q, word)
    if there == 0:
        return opt_args(a, q, f, word)
    var args = List[Float32]()
    _ = parts.behind(args, a[unsafe_offset=A_ARGS], there)
    return args^


def opt_with_args_laid(var plan: List[Float32], args: List[Float32], where: String, mut parts: LentParts) raises -> List[Float32]:
    """`opt_with_args` for a plan that a run puts whole into a block of its own (lane w1318): of args on the device (`parts`,
    `opt_args_behind`'s) the plan holds zeros in their places, which `parts` then counts from the plan's first word."""
    if not parts.any():
        return opt_with_args(plan^, args, where)
    var bound = opt_with_args(plan^, args, where, parts.room)
    for k in range(len(parts.at)):  # small-loop(the args on the device: one or two)
        parts.at[k] += len(bound) - len(args)  # a bound program's last words are its args (usermodel/lower.mojo)
    return parts.whole(bound)


def opt_with_args(var plan: List[Float32], args: List[Float32], where: String, behind: Int = 0) raises -> List[Float32]:
    """The plan of a program that takes the variables, then args: args' numbers are its last inputs and become its
    constants (usermodel/lower.mojo `um_bind_last_inputs`), so every solver sees a program of the variables alone. Once
    per program and call. `behind` (lane w996): so many of args' numbers lie on a device and are not in `args`, nor in
    the plan's list; the run copies them into their places (optimize/device.mojo `_up_bound`)."""
    if len(args) == 0 and behind == 0:
        return plan^
    return um_bind_last_inputs(plan, args, where, behind)


def opt_one_value(plan: List[Float32], where: String, what: String) raises:
    """Refuse a program whose output is not ONE value (a residual or model vector) where a function's value is
    needed. One compare per call."""
    var count = um_plan_header(plan, UH_OUTN)
    if count != 1:
        raise Error("ValueError: " + where + ": the program of " + what + " answers " + String(count) + " values; it "
                    + "must answer one")
