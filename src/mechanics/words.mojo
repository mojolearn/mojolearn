# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF ONE SOLVE of a Hamiltonian system, a leaf: the call's ints (HP_*, then the steps of each interval), its float block (the time of
the start, then the parts the ints place), a trajectory's workspace (W_*, HP_AT_*) and its ints (HI_*, then the pivots).

An INTERVAL lies between two times of the answer and is cut into equal steps. Times are float32 times since the start.

THE TABLE of a method with s stages (`HP_TABLE`), every number a share of the step:
  explicit   kicks a_0 .. a_s, drifts b_1 .. b_s, the time of each kick, the time of each drift
  implicit   the s substeps' lengths, the times of their middles"""
from pkpd.bodies import FPtr, IPtr

# ---------------------------------------------------------------- the call's ints
comptime HP_N = 0            # the components of q, and of p
comptime HP_K = 1            # args' numbers
comptime HP_IMPLICIT = 2
comptime HP_STAGES = 3
comptime HP_V = 4            # the plan whose gradient in q the kicks read (of an implicit method, the whole energy's)
comptime HP_T = 5            # and that whose gradient in p the drifts read
comptime HP_SLOTS = 6        # the scratch words of one evaluation's values
comptime HP_INTERVALS = 7
comptime HP_SINCE = 8        # the times of the answer
comptime HP_STEP = 9         # an interval's step
comptime HP_TABLE = 10
comptime HP_Y_EACH = 11      # 1: a row a trajectory
comptime HP_K_EACH = 12
comptime HP_LAUNCH = 13      # the steps one launch takes of a trajectory
comptime HP_KEEP = 14        # the rows of 2 n words kept for the gradient
comptime HP_PULL = 15        # 1: a gradient follows
comptime HP_REVERSIBLE = 16  # 1: the steps are undone, none is kept
# where a workspace holds what (`hp_layout`)
comptime HP_AT_Y = 17        # 2 n: the state
comptime HP_AT_HELD = 18     # 2 n: the force at q (n), or the field at the last middle
comptime HP_AT_SCR = 19      # the evaluation: HP_SLOTS values, as many adjoints
comptime HP_AT_WORK = 20     # a second derivative's scratch, as many; of an explicit method's gradient V's and behind it T's (`hp_work`)
comptime HP_AT_DIR = 21      # a direction in the program's inputs
comptime HP_AT_PROD = 22     # and the Hessian's product with it
comptime HP_AT_MAT = 23      # implicit: (2 n)^2
comptime HP_AT_INV = 24
comptime HP_AT_MID = 25      # 2 n: the state in the middle of a substep
comptime HP_AT_Z = 26        # 2 n: from a substep's start to its middle
comptime HP_AT_RES = 27      # 2 n
comptime HP_AT_LAM = 28      # 2 n: the gradient in the state
comptime HP_AT_THETA = 29    # HP_K
comptime HP_WORDS = 30
comptime HP_TURNS = 31       # implicit: the most turns of one substep's iteration
comptime HP_LEN = 32

comptime HC_T0 = 0
comptime HC_TOL = 1          # implicit: the share of the middle by which a turn that ends the iteration may move it
comptime HC_HEAD = 2

# ---------------------------------------------------------------- the head of a workspace
comptime W_FACTORED = 0      # the substep whose matrix is inverted in HP_AT_INV; 0: none is
comptime W_PENDING = 1       # backward: the share of the step after's first kick that has not reached the gradient
comptime W_LEN = 2

# ---------------------------------------------------------------- a trajectory's ints
comptime HI_STATE = 0
comptime HI_INTERVAL = 1
comptime HI_INSIDE = 2       # the steps of the interval behind the state
comptime HI_TAKEN = 3
comptime HI_HELD = 4         # 1: HP_AT_HELD is the force at the state; backward, the scratch is its evaluation
comptime HI_LEN = 5          # then 2 n pivots of an implicit method

comptime HD_RUNNING = 0
comptime HD_DONE = 1
comptime HD_FAILED = 2
comptime HD_PULLED = 3

#: the steps one launch takes of a trajectory: it bounds a launch's time and changes no word of the answer
comptime HD_LAUNCH = 256
comptime HD_MOST_WORDS = 2147483647


@always_inline
def hp(spec: IPtr, k: Int) -> Int:
    return Int(spec[unsafe_offset=k])


@always_inline
def hp_steps(spec: IPtr, interval: Int) -> Int:
    return Int(spec[unsafe_offset=HP_LEN + interval])


@always_inline
def hp_wide(spec: IPtr) -> Int:
    """The ints from one trajectory's to the next one's."""
    return HI_LEN + 2 * hp(spec, HP_N) * hp(spec, HP_IMPLICIT)


@always_inline
def hp_work(spec: IPtr, drifts: Int) -> Int:
    """Where the second derivatives of V (drifts 0) or of T (1) have their scratch. Each part has its own: the plan of a part lacks the other's
    instructions (mechanics/split_plan.mojo), and a sum's tangent reads the words they would have written, which have to be 0 and stay it."""
    return hp(spec, HP_AT_WORK) + drifts * 2 * hp(spec, HP_SLOTS)


def hp_layout(mut p: List[Int]):
    """Every HP_AT_* word and HP_WORDS from the sizes: once a call."""
    var both = 2 * p[HP_N]
    var slots = 2 * p[HP_SLOTS]
    var inputs = 1 + both + p[HP_K]
    var implicit = p[HP_IMPLICIT]
    var pulls = 1 if p[HP_PULL] != 0 else 0
    var curved = max(implicit, pulls)  # second derivatives are read
    var works = curved + pulls * (1 - implicit)  # (of an explicit method, of V and of T)
    var sizes: List[Int] = [
        both, both, slots, works * slots, curved * inputs, curved * inputs,                       # Y, HELD, SCR, WORK, DIR, PROD
        implicit * both * both, implicit * both * both, implicit * both, implicit * both, implicit * both,  # MAT, INV, MID, Z, RES
        pulls * both, pulls * p[HP_K],                                                             # LAM, THETA
    ]
    var at = W_LEN
    for k in range(len(sizes)):  # small-loop(the parts of a workspace)
        p[HP_AT_Y + k] = at
        at += sizes[k]
    p[HP_WORDS] = at
