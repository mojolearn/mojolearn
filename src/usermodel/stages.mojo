# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE LARGE EVALUATION OF A SAVED PROGRAM CUT IN LAUNCHES (lane w1188; the analysis was optimize/program_over.mojo's, for
64-bit words alone): what a caller whose evaluation is no single thread's runs, a thread an element.

A STAGE is a run of instructions that write as many elements each and read one another's own elements only, so one launch
runs them all, each thread its own element of every one (usermodel/eval.mojo `um_forward_element`). A SUM OF MORE THAN
UM_RUN TERMS (a reduction, a matrix product) is a stage of its own: a thread a run of UM_RUN terms (`um_sum_terms`), then
the runs' sums summed the same way, in runs, until one is left. How a sum is cut depends on the number of its terms alone,
so its order is the same on every column.

Host code, once a program; W the plan's word (usermodel/words.mojo). Used by the ndimage functions of a caller's program
(optimize/program_over.mojo) and by the linear operators (operators/steps.mojo). State: none."""
from usermodel.arith import word_int
from usermodel.reach import um_operand_reach
from usermodel.words import (
    UH_INST, UH_NINST, UI_A, UI_B, UI_C, UI_DST, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UO_MATMUL,
    UO_REDUCE, um_is_binary,
)

#: The terms one thread sums, and the most words of an evaluation that is one thread's: about the work of a launch's own
#: cost, so an evaluation of fewer words gains nothing from launches of its own, and no sum inside it is long.
comptime UM_RUN = 4096


@always_inline
def um_runs(terms: Int) -> Int:
    """The runs of a sum of `terms`."""
    return (terms + UM_RUN - 1) // UM_RUN


@fieldwise_init
struct UmStage(ImplicitlyCopyable, Movable):
    """`count` instructions of a program from `first` on, each writing `elements` words from `into` on (the first one's), and an
    element's operations. `terms` above 0: one long sum, of that many terms an element."""
    var first: Int
    var count: Int
    var elements: Int
    var into: Int
    var work: Int
    var terms: Int


def _own_element[W: DType](plans: List[Scalar[W]], w: Int, rows_step: Int, cols_step: Int) -> Bool:
    """Whether element e of what the instruction at word w writes reads element e of the operand of those two steps."""
    return ((word_int[W](plans[w + UI_R]) == 1 or word_int[W](plans[w + rows_step]) == word_int[W](plans[w + UI_C]))
            and (word_int[W](plans[w + UI_C]) == 1 or word_int[W](plans[w + cols_step]) == 1))


def _clear_of[W: DType](plans: List[Scalar[W]], w: Int, second: Bool, into: Int, elements: Int, sums: Bool) -> Bool:
    """Whether operand A (`second`: B) of the instruction at word w reads, of the words that a stage writes from `into` on, this thread's
    own alone. A slice may begin inside a value, and then its element e is another thread's; and a slice of a concatenation may begin in a
    value made before the stage and end in one the stage is writing (audit S9a)."""
    var at = word_int[W](plans[w + (UI_B if second else UI_A)])
    if at < 0:
        return True  # (a constant)
    if at < into:
        return at + um_operand_reach[W](plans, w, second) <= into
    return (not sums and (at - into) % elements == 0
            and _own_element[W](plans, w, UI_SBR if second else UI_SAR, UI_SBC if second else UI_SAC))


def _follows[W: DType](plans: List[Scalar[W]], w: Int, into: Int, elements: Int) -> Bool:
    """Whether the instruction at word w can run in the threads of the stage that writes the words from `into` on, `elements` an
    instruction (the lowering gives each instruction the words after the last one's): of those it reads its own element, and sums
    none."""
    var op = word_int[W](plans[w + UI_OP])
    var sums = op == UO_REDUCE or op == UO_MATMUL
    if not _clear_of[W](plans, w, False, into, elements, sums):
        return False
    return not (um_is_binary(op) or op == UO_MATMUL) or _clear_of[W](plans, w, True, into, elements, sums)


def um_stages[W: DType](plans: List[Scalar[W]], plan_at: Int) -> List[UmStage]:
    """The stages of the plan that begins at word `plan_at` of `plans`."""
    var found = List[UmStage]()
    var at = plan_at + word_int[W](plans[plan_at + UH_INST])
    for s in range(word_int[W](plans[plan_at + UH_NINST])):  # small-loop(the program's instructions)
        var w = at + s * UI_WORDS
        var elements = word_int[W](plans[w + UI_R]) * word_int[W](plans[w + UI_C])
        var terms = word_int[W](plans[w + UI_K])  # (0 but for a sum)
        var last = len(found) - 1
        if terms > UM_RUN:
            found.append(UmStage(s, 1, elements, word_int[W](plans[w + UI_DST]), 0, terms))
        elif (last >= 0 and found[last].terms == 0 and found[last].elements == elements
              and _follows[W](plans, w, found[last].into, elements)):
            found[last].count += 1
            found[last].work += 8 + 2 * terms
        else:
            found.append(UmStage(s, 1, elements, word_int[W](plans[w + UI_DST]), 8 + 2 * terms, 0))
    return found^


def um_spare(stages: List[UmStage]) -> Int:
    """The words an evaluation needs beside its own: the runs' sums of its longest sum."""
    var most = 0
    for s in range(len(stages)):  # small-loop(the program's stages)
        var own = 0
        var terms = stages[s].terms
        while terms > UM_RUN:  # small-loop(the levels of a sum: at most three)
            terms = um_runs(terms)
            own += stages[s].elements * terms
        most = max(most, own)
    return most
