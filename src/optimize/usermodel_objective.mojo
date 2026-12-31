# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The user-defined objective of `mojolearn.optimize.minimize` (lane nf-usermodels, 2026-12-01): OBJ_USER, an
objective the caller states as a program (usermodel/words.mojo), minimized by the same L-BFGS and Nelder-Mead bodies
as the built-in families (optimize/min_body.mojo). The hook in optimize/objective_body.mojo `opt_objective` calls
`user_objective`; L-BFGS's gradient is the plan's reverse sweep
(usermodel/eval.mojo).

THE PROBLEM'S WORDS (optimize/words.mojo MW_*):
    MW_OBJECTIVE  OBJ_USER
    A             the plan (one block shared by every problem of a batch: MW_SA = 0; many starts x0 at once)
    b             not read (the door passes a live stand-in; no words are uploaded)
    MW_M          the plan's scratch words 2 S: `opt_min_scratch` reserves max(m, 1) words for the objective's
                  `tmp`, which is the evaluation's scratch, so every problem has its own
The program's inputs are the variables in order (their words concatenated: n in total); its one output is the
objective. Module state: none.
"""
from optimize.linalg_body import PF
from optimize.words import MW_OBJECTIVE, MW_SA, MW_SB
from usermodel.asked import ask_value_grad
from usermodel.eval import um_value, um_value_grad, um_hessian_product, um_plan_words, um_scratch_words, um_header
from usermodel.arith import ufp
from usermodel.words import UH_D

comptime OBJ_USER = 4
#: lane w1245: an objective whose program calls the library: A is the problem's TAPE and b its ask STATE
#: (usermodel/asked.mojo), one of each a problem. The operation runs the kernel whose body was instantiated with the
#: asking evaluator (`opt_objective[True]`), which reads no kind; a kernel of the other instance never meets this word
comptime OBJ_ASKED = 5
#: an info row's status words of a run that ended at an evaluation its tape had no answer for (the point is in the
#: row's x, the ask's kind in its iteration word), and of one that asked another point than its tape recorded
comptime MIN_STATUS_ASKED = 64
comptime MIN_STATUS_DIVERGED = 65


@always_inline
def asked_objective(tape: PF, state: PF, x: PF, g: PF, want_grad: Bool) -> Float32:
    """THE objective of a program that calls the library, at x: the answer its tape holds for this evaluation, or zeros
    (usermodel/asked.mojo `ask_value_grad`)."""
    return ask_value_grad(tape, state, x, g, want_grad)


@always_inline
def user_objective(plan: PF, x: PF, g: PF, want_grad: Bool, scr: PF) -> Float32:
    """THE objective of a user program at x; with `want_grad`, its gradient into g (n words). `scr` holds the plan's
    2 S scratch words; without `want_grad` nothing but `scr` is written (Nelder-Mead passes g = scr)."""
    if want_grad:
        return um_value_grad(plan, scr, x, g)
    return um_value(plan, scr, x)


@always_inline
def user_hessian_product(plan: PF, state: PF, v: PF, hv: PF, work: PF):
    """hv = H v at the point whose `user_objective` with its gradient left `state` (the 2 S scratch words, only
    read); `work` 2 S words of the caller's."""
    um_hessian_product(plan, state, work, v, hv)


def user_data_words(p: List[Int], plan_addr: Int, built_in: Int) -> Int:
    """The words of A one problem reads: the plan's for OBJ_USER (read at its HOST address), else `built_in`. OBJ_ASKED
    (lanes w1245, w1252): the tape's, which the rounds state as A's stride (one tape a problem, usermodel/asked.mojo):
    a tape lies where the operation runs, device words on a GPU library, so nothing is read at its address here (one
    host compare more a call for a program's objective, none for a built-in one)."""
    if p[MW_OBJECTIVE] >= OBJ_USER:
        if p[MW_OBJECTIVE] == OBJ_ASKED:
            return p[MW_SA]
        return um_plan_words(ufp(plan_addr))
    return built_in


def user_rhs_words(p: List[Int], built_in: Int) -> Int:
    """The words of b one problem reads: none for OBJ_USER, else `built_in`. OBJ_ASKED (lane w1245): the problem's ask
    state (one host compare more a call for a built-in objective)."""
    if p[MW_OBJECTIVE] == OBJ_USER:
        return 0
    if p[MW_OBJECTIVE] == OBJ_ASKED:
        return p[MW_SB]  # (a state a problem, its words the stride: optimize/asked_run.mojo sizes it by the method)
    return built_in


def user_variables(plan_addr: Int) -> Int:
    """The variables' word count of the plan at a host address."""
    return um_header(ufp(plan_addr), UH_D)


def user_scratch(plan_addr: Int) -> Int:
    """The scratch words (2 S) of the plan at a host address: the problem's MW_M."""
    return um_scratch_words(ufp(plan_addr))
