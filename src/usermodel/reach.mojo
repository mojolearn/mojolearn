# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW FAR AN INSTRUCTION READS (lane S9): for host code that gives a plan's values other places (usermodel/point.mojo,
odr/observation.mojo) or cuts a plan in launches (usermodel/stages.mojo). A reference names a value's first word, or, since a program
may slice and concatenate (usermodel/lower.mojo THE LANGUAGE), a word inside it; and what is read from it on may be several values that
lie one behind another. Only what is moved whole may be read so. Once a plan; no state."""
from usermodel.arith import word_int
from usermodel.words import (
    UI_C, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UO_MATMUL, UO_REDUCE,
)


def um_operand_reach[W: DType = DType.float32](plan: List[Scalar[W]], w: Int, second: Bool) -> Int:
    """The words from its first one on that the instruction at word w of a plan reads of its operand A (`second`: of B)."""
    var op = word_int[W](plan[w + UI_OP])
    var rows = word_int[W](plan[w + UI_R])
    var cols = word_int[W](plan[w + UI_C])
    var terms = word_int[W](plan[w + UI_K])
    if second:
        var by_row = word_int[W](plan[w + UI_SBR])
        var by_col = word_int[W](plan[w + UI_SBC])
        return ((terms if op == UO_MATMUL else rows) - 1) * by_row + (cols - 1) * by_col + 1
    var along = terms if op == UO_MATMUL or op == UO_REDUCE else cols
    return (rows - 1) * word_int[W](plan[w + UI_SAR]) + (along - 1) * word_int[W](plan[w + UI_SAC]) + 1


def um_value_at(firsts: List[Int], sizes: List[Int], whole: List[Bool], word: Int, reach: Int) -> Int:
    """Which value of a plan (its first word, its words, whether it is moved whole, in the order of the words) holds scratch word
    `word`: one that is not whole at its first word alone, and a whole one only where the `reach` words from `word` on lie in it
    and in whole ones right behind it. -1: none does."""
    for t in range(len(firsts)):  # small-loop(the program's values, once an operand)
        if not (word >= firsts[t] and word < firsts[t] + sizes[t]):
            continue
        if not whole[t]:
            return t if word == firsts[t] else -1
        var held = firsts[t] + sizes[t]
        var next = t + 1
        while held < word + reach:  # small-loop(the values behind it)
            if next >= len(firsts) or not whole[next] or firsts[next] != held:
                return -1
            held += sizes[next]
            next += 1
        return t
    return -1
