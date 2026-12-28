# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two launches of a mixture-of-experts block that read hidden_act, each picked once a launch: 'silu' takes the
fused operation as it was, another activation the same body compiled for the code in `a.i8` (sequence/moe_act.mojo)."""
from autograd.kernels.moe import OP_MOEB_DGU, OP_MOEB_DGU_ACT, OP_MOEB_HIDDEN_ACT
from sequence.exec_trait import Exec
from sequence.moe_act_words import MOE_ACT_SILU
from sequence.ops import Args, OP_MOE_HIDDEN


def moe_launch_hidden[E: Exec](mut ex: E, var a: Args, n: Int, act: Int) raises:
    """h = hidden_act(gate) * up over `n` (pair, feature) cells, `a` OP_MOE_HIDDEN's arguments."""
    if act == MOE_ACT_SILU:
        ex.launch[OP_MOE_HIDDEN](a, n)
    else:
        a.i8 = act
        ex.launch[OP_MOEB_HIDDEN_ACT](a, n)


def moe_launch_dgu[E: Exec](mut ex: E, var a: Args, n: Int, act: Int) raises:
    """The gradients of gate and up over `n` (pair, feature) cells, `a` OP_MOEB_DGU's arguments."""
    if act == MOE_ACT_SILU:
        ex.launch[OP_MOEB_DGU](a, n)
    else:
        a.i8 = act
        ex.launch[OP_MOEB_DGU_ACT](a, n)
