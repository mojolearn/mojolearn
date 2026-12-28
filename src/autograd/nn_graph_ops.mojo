# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEURAL-OPERATOR FAMILY'S STEP AS AN EXEC OPERATION (lane nf-leftovers-2, 2026-12-02): codes 7720..7729.
#
# The graph and spectral layer kinds of Sequential (autograd/nn_graph_kinds.mojo, codes 100..104) run the programs
# `mojolearn.neuralops` runs (neuralops/no_plan.mojo builds them) through the model's executor: every point step is
# ONE launch of OP_NGK_STEP over the step's elements, whose element body is neuralops/no_body.mojo `no_step_point`,
# the body the neuralops device kernel and host chunks call (AGENTS.md "One body per operation"; no second copy of
# any arithmetic). HostExec and DeviceExec both reach it through sequence/dispatch.mojo, so the host column and
# every GPU write the words `mojolearn.neuralops` writes.
#
# The argument slots (the step's words, neuralops/no_plan.mojo NoStep):
#   p0 .. p4   the five float32 buffers
#   p5 .. p8   the four int32 buffers (int32 words in float32-sized storage of the executor; read raw, never through
#              ftz, which would erase the small indices: they are subnormal as floats)
#   i0 .. i7   the eight size words n0 .. n7
#   i8         the step's code (NO_LINEAR, NO_AGG, ..)
#   f0, f1     the two coefficient words c0, c1
from core.f32_pointer import FP
from sequence.ops import Args
from neuralops.no_body import NoPtr, NoIPtr, no_step_point

comptime OP_NGK_STEP = 7720
comptime OP_NGK_FIRST = 7720
comptime OP_NGK_LAST = 7729


@always_inline
def _f32(p: FP) -> NoPtr:
    return p.unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _i32(p: FP) -> NoIPtr:
    return p.unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def op_ngk_step(t: Int, a: Args):
    """Element t of one neuralops step (the slots above)."""
    # POINTERS STAY POINTERS (2026-12-17): the slots are recast, never turned into an address and back. A Metal kernel
    # that makes a pointer from an integer reads zeros: every graph and spectral layer of an Apple GPU model answered
    # zeros (NVIDIA and AMD read them), the same trap as multi_output_objective.mojo `codes`
    no_step_point(
        a.i8, t, _f32(a.p0), _f32(a.p1), _f32(a.p2), _f32(a.p3), _f32(a.p4),
        _i32(a.p5), _i32(a.p6), _i32(a.p7), _i32(a.p8),
        a.i0, a.i1, a.i2, a.i3, a.i4, a.i5, a.i6, a.i7, a.f0, a.f1,
    )


@always_inline
def apply_nn_graph[OP: Int](t: Int, a: Args):
    comptime if OP == OP_NGK_STEP:
        op_ngk_step(t, a)
