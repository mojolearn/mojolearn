# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LOWERED PROGRAM IN AN ARRAY OF WHOLE NUMBERS, AND A PLAN WRITTEN BY HAND (lane w1325): what the families whose objects hold a
caller's program (an odr.Model, an infer.Model or guide, a manifoldopt.Problem) and those that write a program of their own (odr's
ready models, the neural controlled equation) each wrote for themselves.

A PACKED PROGRAM is its plan (usermodel/words.mojo), a word for each float32 word's bits, and then the numbers that float32 rounded
(autograd/program_literals.mojo), three words each: the float word's index, the float64's low half, its high half. W, the array's own
word (uint32, int32 or int64), holds 32 bits of either; the counts of both stand where the family's head has them.

A PLAN BY HAND: `plan_begun` with the inputs' sizes, `plan_instruction` for each instruction in order, `plan_ended` with the answer.

Whether a program is too large for one thread is optimize/program_work.mojo `program_wide`; an evaluation inside a launch, its
reverse sweep and its products are usermodel/eval.mojo.

Host, once an object or a call. No state: a second binary compiling this file holds nothing."""
from std.memory import bitcast
from autograd.program_literals import ProgramLiterals
from usermodel.arith import int_word
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS, UH_VERSION, UH_WORDS,
    UI_WORDS, UM_MAGIC, UM_VERSION, uh_in_size, uh_in_slot,
)


# ---------------------------------------------------------------- numbers in words of 32 bits


def number_put[W: DType](mut words: List[Scalar[W]], value: Float64):
    """A float64 number behind `words`, two words: its low half, then its high."""
    var bits = bitcast[DType.uint64](value)
    words.append((bits & UInt64(0xFFFFFFFF)).cast[DType.uint32]().cast[W]())
    words.append((bits >> UInt64(32)).cast[DType.uint32]().cast[W]())


def number_at[W: DType](words: List[Scalar[W]], at: Int) -> Float64:
    """The number `number_put` wrote as words `at` and `at` + 1."""
    var low = words[at].cast[DType.uint32]().cast[DType.uint64]()
    var high = words[at + 1].cast[DType.uint32]().cast[DType.uint64]()
    return bitcast[DType.float64](low | (high << UInt64(32)))


# ---------------------------------------------------------------- whole numbers and texts in uint32 words (moved from sindy/library.mojo,
# unchanged, by lane S13a: an object of words of any family holds them: mojolearn.sindy's, integrate's equation systems)


def pack_whole(mut fields: List[UInt32], value: Int):
    """A whole number of any sign, two words."""
    var bits = bitcast[DType.uint64](Int64(value))
    fields.append((bits & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
    fields.append((bits >> UInt64(32)).cast[DType.uint32]())


def unpack_whole(words: List[UInt32], at: Int) -> Int:
    return Int(bitcast[DType.int64](words[at].cast[DType.uint64]() | (words[at + 1].cast[DType.uint64]() << UInt64(32))))


def pack_text(mut fields: List[UInt32], text: String):
    """The bytes of a text, a word each, behind their count."""
    var bytes = text.as_bytes()
    fields.append(UInt32(len(bytes)))
    for k in range(len(bytes)):  # small-loop(one name's bytes)
        fields.append(UInt32(bytes[k]))


def unpack_text(words: List[UInt32], mut at: Int) raises -> String:
    """The text whose count is word `at`, which then is the word behind it; the caller has checked that its words are there."""
    var count = Int(words[at])
    at += 1
    var bytes = List[UInt8](capacity=count)
    for k in range(count):  # small-loop(one name's bytes)
        bytes.append(words[at + k].cast[DType.uint8]())
    at += count
    return String(from_utf8=Span(bytes))


# ---------------------------------------------------------------- a packed program


def plan_put[W: DType](mut words: List[Scalar[W]], plan: List[Float32]):
    """The plan's words behind `words`, as their bits."""
    words.reserve(len(words) + len(plan))
    for e in range(len(plan)):  # admission: a program's words, once an object
        words.append(bitcast[DType.uint32](plan[e]).cast[W]())


def plan_taken[W: DType](words: List[Scalar[W]], at: Int, count: Int) -> List[Float32]:
    """The plan of `count` words that begins at word `at`; the caller has checked that they are there."""
    var plan = List[Float32](capacity=count)
    for e in range(count):  # admission: a program's words, once a call
        plan.append(bitcast[DType.float32](words[at + e].cast[DType.uint32]()))
    return plan^


def literals_put[W: DType](mut words: List[Scalar[W]], literals: ProgramLiterals):
    """The numbers float32 rounded behind `words`, LITERAL_WORDS each."""
    for e in range(len(literals.at)):  # small-loop(the numbers float32 rounded)
        words.append(UInt32(literals.at[e]).cast[W]())
        number_put[W](words, literals.value[e])


#: the words of one number that float32 rounded
comptime LITERAL_WORDS = 3


def literals_taken[W: DType](words: List[Scalar[W]], at: Int, count: Int) -> ProgramLiterals:
    """The `count` such numbers that begin at word `at`; the caller has checked that their words are there."""
    var literals = ProgramLiterals()
    for e in range(count):  # small-loop(the numbers float32 rounded)
        literals.at.append(Int(words[at + LITERAL_WORDS * e].cast[DType.uint32]()))
        literals.value.append(number_at[W](words, at + LITERAL_WORDS * e + 1))
    return literals^


# ---------------------------------------------------------------- a plan by hand


def plan_begun(sizes: List[Int], mut slots: List[Int]) -> List[Float32]:
    """A plan of inputs of `sizes` words, one behind another, and no instruction yet. `slots`: where each lies, then where they end."""
    var plan = List[Float32](length=UH_WORDS + 2 * len(sizes), fill=Float32(0))
    var at = 0
    for k in range(len(sizes)):  # small-loop(the program's inputs)
        plan[uh_in_size(k)] = int_word(sizes[k])
        plan[uh_in_slot(k)] = int_word(at)
        slots.append(at)
        at += sizes[k]
    slots.append(at)
    plan[UH_MAGIC] = int_word(UM_MAGIC)
    plan[UH_VERSION] = int_word(UM_VERSION)
    plan[UH_D] = int_word(at)
    plan[UH_NIN] = int_word(len(sizes))
    plan[UH_INST] = int_word(len(plan))
    return plan^


def plan_instruction(mut plan: List[Float32], op: Int, dst: Int, a: Int, b: Int, rows: Int, cols: Int, k: Int, sar: Int, sac: Int, sbr: Int,
                     sbc: Int, f: Float32 = 0.0):
    """One instruction, rows x cols words from scratch word `dst` on (usermodel/words.mojo UI_*, in their order)."""
    comptime assert UI_WORDS == 12, "the words written below"
    var words: List[Int] = [op, dst, a, b, rows, cols, k, sar, sac, sbr, sbc]
    for e in range(len(words)):  # small-loop(an instruction's integers)
        plan.append(int_word(words[e]))
    plan.append(f)


def plan_ended(mut plan: List[Float32], values: Int, slots: Int, rows: Int, cols: Int, constants: List[Float32]):
    """The plan's answer, rows x cols words from scratch word `values` on; `slots` the scratch of an evaluation."""
    plan[UH_NINST] = int_word((len(plan) - um_plan_header(plan, UH_INST)) // UI_WORDS)
    plan[UH_SLOTS] = int_word(slots)
    plan[UH_CONST] = int_word(len(plan))
    plan[UH_NCONST] = int_word(len(constants))
    plan[UH_OUT] = int_word(values)
    plan[UH_OUTN] = int_word(rows * cols)
    plan[UH_OUT_ROWS] = int_word(rows)
    plan[UH_OUT_COLS] = int_word(cols)
    plan.extend(constants.copy())
