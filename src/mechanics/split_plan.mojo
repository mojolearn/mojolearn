# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHETHER AN ENERGY IS T(t, p) + V(t, q), read from its program's plan, and the two parts as plans of their own.

A value of the plan is one of: of neither q nor p (0), of q (1), of p (2), a sum of a part of q and a part of p (3), anything else (4). A sum, a
difference, a product with a value of neither, a reduction and a matrix product with one keep a sum a sum; every other operation on a sum, and
every other operation that joins q and p, makes a 4. The energy is separable where its value is no 4: a property of how it is written, so
log(exp(q) exp(p)) is not seen to be one.

THE PARTS (`split_without`). dV/dq needs no value of p alone: each enters the energy by sums, whose derivatives read no value. So the plan of V
is the energy's without the instructions of class 2, its answer wrong by T and its derivatives in q, the second ones and those in args as well,
right. The values those instructions would have written are any finite numbers; their TANGENTS, which a factor of a sum of the two parts reads (H = k (T + V),
in k), are 0 in a direction of q alone, so a part's second derivatives have a scratch of their own that holds 0 there (mechanics/words.mojo `hp_work`).
T's likewise.

Host, once a call: a pass over a small program's instructions. No state."""
from optimize.stepper_field import stepper_int
from usermodel.arith import word_int
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_CONST, UH_INST, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_A, UI_B, UI_C, UI_DST, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS,
    UO_ADD, UO_COPY, UO_DETACH, UO_DIV, UO_MATMUL, UO_MUL, UO_REDUCE, UO_SCALE, UO_SUB, um_is_binary, um_is_unary,
)

comptime OF_Q = 1
comptime OF_P = 2
comptime OF_BOTH = 3
comptime OF_MIXED = 4


def _word(plan: List[Float32], at: Int) -> Int:
    return word_int(plan[at])


def _read(slots: List[Int], ref_at: Int, rows: Int, row_step: Int, cols: Int, col_step: Int) -> Int:
    """The class of the words an operand reads: rows x cols of them from `ref_at` on."""
    if ref_at < 0:
        return 0  # (a constant)
    var made = 0
    for i in range(rows if row_step != 0 else 1):  # admission: one operand's words, once a call
        for j in range(cols if col_step != 0 else 1):  # admission: as above
            var own = slots[ref_at + i * row_step + j * col_step]
            if own == OF_MIXED:
                return OF_MIXED
            made |= own
    return made


def _product(a: Int, b: Int) -> Int:
    if a == 0:
        return b
    if b == 0 or (a == b and a != OF_BOTH):
        return a
    return OF_MIXED


def split_classes(plan: List[Float32], n: Int, mut classes: List[Int]) -> Int:
    """The class of each instruction's values into `classes`; that of the energy. The plan's inputs are t, q (n), p (n) and args."""
    var slots = List[Int](length=um_plan_header(plan, UH_SLOTS), fill=0)
    for i in range(n):  # admission: the state
        slots[1 + i] = OF_Q
        slots[1 + n + i] = OF_P
    var first = um_plan_header(plan, UH_INST)
    for s in range(um_plan_header(plan, UH_NINST)):  # admission: a small program's instructions, once a call
        var w = first + s * UI_WORDS
        var op = _word(plan, w + UI_OP)
        var rows = _word(plan, w + UI_R)
        var cols = _word(plan, w + UI_C)
        var k = _word(plan, w + UI_K)
        var made: Int
        if um_is_binary(op):
            var a = _read(slots, _word(plan, w + UI_A), rows, _word(plan, w + UI_SAR), cols, _word(plan, w + UI_SAC))
            var b = _read(slots, _word(plan, w + UI_B), rows, _word(plan, w + UI_SBR), cols, _word(plan, w + UI_SBC))
            if op == UO_ADD or op == UO_SUB:
                made = OF_MIXED if a == OF_MIXED or b == OF_MIXED else a | b
            elif op == UO_MUL or (op == UO_DIV and b == 0):
                made = _product(a, b)
            else:
                made = a | b if a != OF_MIXED and b != OF_MIXED else OF_MIXED
                if made == OF_BOTH:
                    made = OF_MIXED
        elif um_is_unary(op):
            made = _read(slots, _word(plan, w + UI_A), rows, _word(plan, w + UI_SAR), cols, _word(plan, w + UI_SAC))
            if made == OF_BOTH and op != UO_SCALE and op != UO_COPY and op != UO_DETACH:
                made = OF_MIXED
        elif op == UO_REDUCE:
            made = _read(slots, _word(plan, w + UI_A), rows, _word(plan, w + UI_SAR), k, _word(plan, w + UI_SAC))
            cols = 1
        else:  # UO_MATMUL
            var a = _read(slots, _word(plan, w + UI_A), rows, _word(plan, w + UI_SAR), k, _word(plan, w + UI_SAC))
            var b = _read(slots, _word(plan, w + UI_B), k, _word(plan, w + UI_SBR), cols, _word(plan, w + UI_SBC))
            made = _product(a, b)
        classes.append(made)
        var dst = _word(plan, w + UI_DST)
        for e in range(rows * cols):  # admission: one result's words
            slots[dst + e] = made
    return _read(slots, um_plan_header(plan, UH_OUT), 1, 0, um_plan_header(plan, UH_OUTN), 1)


def split_without[W: DType, //](plan: List[Scalar[W]], classes: List[Int], left: Int) -> List[Scalar[W]]:
    """The plan without the instructions whose values are of class `left` (module note THE PARTS). W: the word of the solve, in which the plan
    stands (usermodel/lower.mojo `um_widen_plan` keeps every word's place)."""
    var first = word_int[W](plan[UH_INST])
    var count = word_int[W](plan[UH_NINST])
    var made = List[Scalar[W]](capacity=len(plan))
    for e in range(first):  # admission: the header and the inputs
        made.append(plan[e])
    var kept = 0
    for s in range(count):  # admission: a small program's instructions, once a call
        if classes[s] == left:
            continue
        kept += 1
        for e in range(UI_WORDS):  # small-loop(an instruction's words)
            made.append(plan[first + s * UI_WORDS + e])
    made[UH_NINST] = stepper_int[W](kept)
    made[UH_CONST] = stepper_int[W](len(made))
    for e in range(word_int[W](plan[UH_CONST]), len(plan)):  # admission: the program's constants
        made.append(plan[e])
    return made^
