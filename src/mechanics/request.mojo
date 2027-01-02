# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of the table "mojolearn.mechanics.functions.v1" (core/schema/functions/mechanics.json), a leaf.

  addresses 0 the states, 1 args or a network's weights, 2 the given gradient, 3 that in an energy, 5 the targets (float32; of solve_hamiltonian float64 too); 4 the times (float64)
  ints      k array k's rank, 8 + 8 k .. its extents, 64 + k its dtype word (cde/request.mojo's places, whose readers are called), then MI_*
  floats    MF_*"""
from cde.request import given_there
from core.fn_f5_shared import F5IntPtr

comptime MECH_FN_ADDRESSES = 6
comptime MECH_FN_INTS = 92
comptime MECH_FN_FLOATS = 5

comptime MA_Y = 0
comptime MA_ARGS = 1
comptime MA_GIVEN = 2
comptime MA_GIVEN_ENERGY = 3
comptime MA_T = 4
comptime MA_TARGETS = 5

comptime MI_WORD = 70            # solve_hamiltonian's dtype: 0 None, 1 'float32', 2 'float64' (lane S10c)
comptime MI_HAMILTONIAN = 71
comptime MI_METHOD = 72          # MECH_*
comptime MI_ORDER_GIVEN = 73
comptime MI_ORDER = 74
comptime MI_STEP_GIVEN = 75
comptime MI_REVERSIBLE = 76      # 0 'discrete', 1 'reversible'
comptime MI_DIMENSION = 77       # a network's sizes
comptime MI_WIDTH = 78
comptime MI_LAYERS = 79
comptime MI_ACTIVATION = 80      # ACT_* (mechanics/network.mojo)
comptime MI_SEPARABLE = 81
comptime MI_EPOCHS = 82
comptime MI_BATCH_GIVEN = 83
comptime MI_BATCH = 84
comptime MI_SEED_GIVEN = 85
comptime MI_SEED = 86
comptime MI_ANSWERS_THERE = 87
comptime MI_WITH_DATA = 88       # 1: the gradients in the states and the targets too
comptime MI_TURNS_GIVEN = 89    # the implicit midpoint's iteration
comptime MI_TURNS = 90
comptime MI_TOL_GIVEN = 91

comptime MF_STEP = 0
comptime MF_RATE = 1
comptime MF_DECAY = 2
comptime MF_TOL = 3
comptime MF_MASS = 4            # a Lagrangian's: that of the term beside its network

#: the methods as the schema writes them
comptime MECH_EULER = 0
comptime MECH_LEAPFROG = 1
comptime MECH_RUTH3 = 2
comptime MECH_MIDPOINT = 3


def mech_there(a: F5IntPtr, q: F5IntPtr) -> Bool:
    """Whether one of the call's arrays lies on the device: then its answers stay there."""
    var arrays: List[Int] = [MA_Y, MA_ARGS, MA_GIVEN, MA_GIVEN_ENERGY, MA_TARGETS]
    for k in range(len(arrays)):  # small-loop(the arrays)
        if given_there(a, q, arrays[k]):
            return True
    return False
