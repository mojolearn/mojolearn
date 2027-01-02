# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The user-model PLAN (lane nf-usermodels, 2026-12-01): the layout of the float32 words that a lowered user model
occupies, shared word for word by the lowering (usermodel/lower.mojo, host, once per call), the evaluator
(usermodel/eval.mojo, every column) and the families that run it (bayes/usermodel_body.mojo, optimize/
usermodel_objective.mojo, seqmc/usermodel_pf.mojo).

THE MODEL LANGUAGE is the autograd captured program (`mojolearn.ops.Session.capture`, autograd/program.mojo), in the
record form `program_words` writes and `Program.save` stores (a CKPT_SECTION_PROGRAM checkpoint): the program's
INPUTS are the model's unknowns (the sampled parameters, the minimized variables, a filter's state), its PARAMETERS
(session tensors it reads that are not inputs) are the model's data, and its one OUTPUT is the log density, the
objective, or the new state. Nothing of the user's Python runs: the program is an exported graph (AGENTS.md
"Exported graph boundary"). The lowering turns the record into the plan below; the evaluator runs it in ONE thread
(one chain, one problem, one particle), forward for the value and backward (reverse mode) for the gradient.

A PLAN is one float32 buffer. Integer words are int32 bit patterns stored through `bitcast` (exact). The same plan for a
binary64 evaluation (usermodel/lower.mojo `um_widen_plan`) is one buffer of 64-bit words, word for word at the same
places: the integers int64, the immediates and the constants float64 bit patterns, a number that float32 rounded the one
it was rounded from.

    header  UH_* (UH_WORDS words)
    inputs  UH_NIN pairs (word count, scratch reference), at word UH_WORDS (`uh_in_size`, `uh_in_slot`)
    insts   n_inst instructions of UI_WORDS words each, at word UH_INST
    consts  the program's parameters (the data) and its `full` constants, at word UH_CONST

A VALUE REFERENCE (an instruction's operand or destination) is an Int: r >= 0 names scratch word r of the
evaluation's value region; r < 0 names constant word (-r - 1). Every scratch value is contiguous, row-major. The
scratch of one evaluation is 2 S words (UH_SLOTS = S): values [0, S), their adjoints [S, 2 S).

AN INSTRUCTION writes the contiguous R x C (or R) result at UI_DST from operands A and B read with strides:
element (i, j) of A is A[i * SAR + j * SAC] (a stride 0 broadcasts), B likewise.
"""

comptime UM_MAGIC = 0x554D5031  # "UMP1"
comptime UM_VERSION = 2  # 2: the inputs are a table of any length after the header (1: four slots inside it)

# ---- header words
comptime UH_MAGIC = 0
comptime UH_VERSION = 1
comptime UH_NINST = 2
comptime UH_SLOTS = 3
comptime UH_D = 4           # the unknowns' total word count (the sum of the inputs' counts)
comptime UH_NIN = 5         # the inputs
comptime UH_INST = 6        # the first instruction word
comptime UH_CONST = 7       # the first constant word
comptime UH_NCONST = 8
comptime UH_OUT = 9         # the output's reference
comptime UH_OUTN = 10       # the output's word count
comptime UH_OUT_ROWS = 11
comptime UH_OUT_COLS = 12
comptime UH_WORDS = 13


# ---- the inputs' table, right after the header: two words an input (UH_NIN of them)
@always_inline
def uh_in_size(k: Int) -> Int:
    """The plan word holding input k's word count."""
    return UH_WORDS + 2 * k


@always_inline
def uh_in_slot(k: Int) -> Int:
    """The plan word holding input k's scratch reference."""
    return UH_WORDS + 2 * k + 1


# ---- instruction words
comptime UI_OP = 0
comptime UI_DST = 1
comptime UI_A = 2
comptime UI_B = 3
comptime UI_R = 4
comptime UI_C = 5
comptime UI_K = 6
comptime UI_SAR = 7
comptime UI_SAC = 8
comptime UI_SBR = 9
comptime UI_SBC = 10
comptime UI_F = 11          # a float immediate (the float word itself, not a bit pattern)
comptime UI_WORDS = 12

# ---- operations. Binary elementwise: dst(i, j) = A(i, j) op B(i, j).
comptime UO_ADD = 1
comptime UO_SUB = 2
comptime UO_MUL = 3
comptime UO_DIV = 4
comptime UO_POW = 5         # A ** B
comptime UO_MIN = 6         # PINNED: A when A <= B (a tie takes A), else B; a NaN operand gives the other rule's pick
comptime UO_MAX = 7         # PINNED: A when A >= B (a tie takes A), else B
# Unary elementwise: dst(i, j) = f(A(i, j)); F is the immediate where the operation takes one.
comptime UO_POWF = 10       # A ** F
comptime UO_SCALE = 11      # A * F
comptime UO_EXP = 12
comptime UO_LOG = 13
comptime UO_SQRT = 14
comptime UO_SIGMOID = 15
comptime UO_TANH = 16
comptime UO_SOFTPLUS = 17
comptime UO_ABS = 18
comptime UO_SIN = 19
comptime UO_COS = 20
comptime UO_RECIP = 21
comptime UO_RELU = 22       # PINNED: A when A > 0, else 0 (a zero and a NaN give 0); the gradient flows when A > 0
comptime UO_ERF = 23
comptime UO_COPY = 24       # a strided copy (transpose); the gradient flows back
comptime UO_DETACH = 25     # a strided copy; no gradient flows back
# Reduction: dst(t) = sum over k < K of A[t * SAR + k * SAC], t < R, in the fold order of usermodel/arith.mojo.
comptime UO_REDUCE = 30
# Matrix product: dst(i, j) = sum over k < K of A[i * SAR + k * SAC] * B[k * SBR + j * SBC] (the same fold order).
comptime UO_MATMUL = 40
# NEW OPERATIONS ARE NUMBERED BEHIND THE LAST ONE, never between: a plan is kept beyond the call that made it (an operator's array,
# operators/words.mojo, holds its plans and is saved with them), so a number that changed its meaning would be run as another operation.
# More of two values (lane w1474: usermodel/elementary.mojo). A comparison is 1 where it holds, else 0; a NaN is
# equal to nothing. No gradient flows through what is compared, nor through the condition C of a choice.
comptime UO_LT = 41         # A < B
comptime UO_LE = 42         # A <= B
comptime UO_EQ = 43         # A == B
comptime UO_NE = 44         # A != B
# PINNED: a choice C ? A : B is two of these and a sum. What is not chosen is -0, which changes no number it is added to, a -0 included.
comptime UO_PICK = 45       # B where A is not 0, else -0
comptime UO_SKIP = 46       # B where A is 0, else -0
# More of one value (lane w1474: usermodel/elementary.mojo), in core/elementary_words.mojo's order (EW_*).
comptime UO_LOG1P = 47      # log(1 + A)
comptime UO_EXPM1 = 48      # exp(A) - 1
comptime UO_ARCTAN = 49
comptime UO_ARCSIN = 50     # a NaN outside [-1, 1]
comptime UO_TAN = 51
#: the last operation (usermodel/point.mojo UP_POINT lies above it)
comptime UO_LAST = 51


# (two compares an answer for the older operations, as when each kind was one run of numbers)
@always_inline
def um_is_binary(op: Int) -> Bool:
    if op <= UO_MAX:
        return op >= UO_ADD
    return op > UO_MATMUL and op <= UO_SKIP


@always_inline
def um_is_unary(op: Int) -> Bool:
    if op <= UO_DETACH:
        return op >= UO_POWF
    return op > UO_SKIP and op <= UO_LAST
