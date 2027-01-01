# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT EVERY STEPPER DOES WITH THE CALLER'S FUNCTION INSIDE A KERNEL, ONCE: a saved program of (t, y, *args) whose inputs
hold the first words of its scratch in that order (usermodel/lower.mojo lays them first; optimize/stepper_call.mojo
`stepper_checked` admits the program and puts t first). Read by the ordinary differential equations (optimize/ivp_body.mojo:
the right-hand side, its Jacobian, the events) and the stochastic ones (sde/step_body.mojo: drift and diffusion). A solver of
equations with a delay or an algebraic part gives its further arguments behind y in the same way.

The step itself, its error control and its interpolant are each solver's own: they are not the same operation.

CARE: every function is inlined where the solver's own lines stood: a load of 1 + n words, one forward sweep. args are
loaded once a trajectory: no instruction of a program writes an input's words. No state, no allocation.

THE WORD W is the evaluator's (usermodel/eval.mojo): float32, the default, or a binary64 in 64 bits, over the plan that
`um_widen_plan` makes (lane S10). A caller of float64 names it in brackets."""
from core.width_words import uge, ugt, ule, ult, unum
from usermodel.arith import int_word, int_word64
from usermodel.eval import um_forward, um_header, um_ref
from usermodel.words import UH_OUT


@always_inline
def stepper_int[W: DType](v: Int) -> Scalar[W]:
    """An integer among the words of a request or a record, by its bits (`word_int` reads it)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](int_word64(v))
    else:
        return rebind[Scalar[W]](int_word(v))


@always_inline
def stepper_load[W: DType = DType.float32](scr: MutPointer[Scalar[W], MutAnyOrigin], n: Int, t: Scalar[W], y: MutPointer[Scalar[W], MutAnyOrigin]):
    """The time and the state into the program's first two inputs."""
    scr[unsafe_offset=0] = t
    for i in range(n):
        scr[unsafe_offset=1 + i] = y[unsafe_offset=i]


@always_inline
def stepper_args[W: DType = DType.float32](scr: MutPointer[Scalar[W], MutAnyOrigin], n: Int, args: MutPointer[Scalar[W], MutAnyOrigin],
                                           count: Int):
    """args' numbers into the program's inputs behind t and y: once a trajectory."""
    for k in range(count):
        scr[unsafe_offset=1 + n + k] = args[unsafe_offset=k]


@always_inline
def stepper_value[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin], n: Int,
                                            t: Scalar[W], y: MutPointer[Scalar[W], MutAnyOrigin]) -> MutPointer[Scalar[W], MutAnyOrigin]:
    """The program's answer at (t, y), where it lies: in `scr`, or among the plan's constants."""
    stepper_load[W](scr, n, t, y)
    um_forward[W](plan, scr)
    return um_ref[W](plan, scr, um_header[W](plan, UH_OUT))


@always_inline
def stepper_crossed[W: DType = DType.float32](before: Scalar[W], after: Scalar[W], sign: Scalar[W]) -> Bool:
    """Whether an event's value crossed zero over a step in the direction asked (scipy's `find_active_events` for one event;
    a NaN crosses nothing)."""
    var zero = unum[W, 0.0]()
    var up = ule(before, zero) and uge(after, zero)
    var down = uge(before, zero) and ule(after, zero)
    if ugt(sign, zero):
        return up
    if ult(sign, zero):
        return down
    return up or down
