# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT EVERY STEPPER DOES WITH THE CALLER'S FUNCTION INSIDE A KERNEL, ONCE: a saved program of (t, y, *args) whose inputs
hold the first words of its scratch in that order (usermodel/lower.mojo lays them first; optimize/stepper_call.mojo
`stepper_program` admits the program and puts t first). Read by the ordinary differential equations (optimize/ivp_body.mojo:
the right-hand side, its Jacobian, the events) and the stochastic ones (sde/step_body.mojo: drift and diffusion). A solver of
equations with a delay or an algebraic part gives its further arguments behind y in the same way.

The step itself, its error control and its interpolant are each solver's own: they are not the same operation.

CARE: every function is inlined where the solver's own lines stood: a load of 1 + n words, one forward sweep. args are
loaded once a trajectory: no instruction of a program writes an input's words. No state, no allocation."""
from usermodel.arith import UF32P
from usermodel.eval import um_forward, um_header, um_ref
from usermodel.words import UH_OUT


@always_inline
def stepper_load(scr: UF32P, n: Int, t: Float32, y: UF32P):
    """The time and the state into the program's first two inputs."""
    scr[unsafe_offset=0] = t
    for i in range(n):
        scr[unsafe_offset=1 + i] = y[unsafe_offset=i]


@always_inline
def stepper_args(scr: UF32P, n: Int, args: UF32P, count: Int):
    """args' numbers into the program's inputs behind t and y: once a trajectory."""
    for k in range(count):
        scr[unsafe_offset=1 + n + k] = args[unsafe_offset=k]


@always_inline
def stepper_value(plan: UF32P, scr: UF32P, n: Int, t: Float32, y: UF32P) -> UF32P:
    """The program's answer at (t, y), where it lies: in `scr`, or among the plan's constants."""
    stepper_load(scr, n, t, y)
    um_forward(plan, scr)
    return um_ref(plan, scr, um_header(plan, UH_OUT))


@always_inline
def stepper_crossed(before: Float32, after: Float32, sign: Float32) -> Bool:
    """Whether an event's value crossed zero over a step in the direction asked (scipy's `find_active_events` for one event;
    a NaN crosses nothing)."""
    var up = before <= Float32(0) and after >= Float32(0)
    var down = before >= Float32(0) and after <= Float32(0)
    if sign > Float32(0):
        return up
    if sign < Float32(0):
        return down
    return up or down
