# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of the table "mojolearn.coupling.functions.v2" (core/schema/functions/coupling.json), and the words of its settings. Leaf; no
state.

  addresses   array k at k, the two transfers at A_TO_FIRST and A_TO_SECOND (sparse descriptors or dense float32 numbers), the path at T_PATH, the
              participants' matrices, likewise sparse or dense, from A_MATRICES on: first_linear, first_mass, second_linear, second_mass
  ints        of array k its dtype word at 10 k, its rank at 10 k + 1, its extents from 10 k + 2 on; then the I_* below
  floats      F_*"""

# ---- arrays
comptime A_Y0 = 0
comptime A_ARGS = 1
comptime A_READ0 = 2
comptime A_GRAD_Y = 3
comptime A_GRAD_INTERFACE = 4
comptime A_T = 5
comptime A_POINTS = 6
comptime A_CELLS = 7
comptime A_TO_POINTS = 8
comptime A_TO_CELLS = 9
comptime A_GRAD = 10
comptime A_TO_FIRST = 11
comptime A_TO_SECOND = 12
comptime T_PATH = 13
comptime A_MATRICES = 14
comptime COUPLING_ADDRESSES = 18

# ---- whole numbers
comptime I_TO_FIRST = 110  # a transfer's rows, columns, dtype word and rank
comptime I_TO_SECOND = 114
comptime I_FIRST = 118  # the programs' handles
comptime I_SECOND = 119
comptime I_SPLIT_GIVEN = 120
comptime I_SPLIT = 121  # n_first
comptime I_FIRST_KIND = 122
comptime I_SECOND_KIND = 123
comptime I_FIRST_SUBSTEPS = 124
comptime I_SECOND_SUBSTEPS = 125
comptime I_METHOD = 126
comptime I_SCHEME = 127
comptime I_WAVEFORM = 128
comptime I_ACCELERATION = 129
comptime I_HISTORY = 130
comptime I_MOST = 131
comptime I_PATH = 132
comptime I_TRANSFER = 133  # transfer_matrix' method
comptime I_LUMPED = 134
comptime I_OUTSIDE = 135
comptime I_TRANSFER_GRADIENTS = 136
comptime I_JOINED_SECOND = 137  # coupled_program's n_second and n_args
comptime I_JOINED_ARGS = 138
comptime I_JOINED_KIND = 139  # coupled_program's kind, gdim (0: none given) and part
comptime I_JOINED_GDIM = 140
comptime I_JOINED_PART = 141
comptime I_MATRICES = 142  # of the matrix at A_MATRICES + k its rows, columns, dtype word and rank, from I_MATRICES + 4 k on
comptime I_MATRIX_GRADIENTS = 158
comptime COUPLING_INTS = 159

comptime F_RELAXATION = 0
comptime F_RTOL = 1
comptime F_ATOL = 2
comptime F_FILTER = 3  # filter_limit
comptime COUPLING_FLOATS = 4

# ---- what a participant's program answers
comptime KIND_RATE = 0
comptime KIND_STEP = 1
comptime KIND_FORM = 2  # a weak form at a point (coupled_program alone: its kind 'form')
comptime KIND_IMPLICIT = 3  # 'linearly-implicit': f of M u' = L u + f, its matrices beside it

comptime JOINED_RATE = 0
comptime JOINED_FORM = 1
comptime PART_WHOLE = 0
comptime PART_DIAGONAL = 1

comptime METHOD_EULER = 0
comptime METHOD_MIDPOINT = 1
comptime METHOD_RK4 = 2

comptime SCHEME_SERIAL_EXPLICIT = 0
comptime SCHEME_PARALLEL_EXPLICIT = 1
comptime SCHEME_SERIAL_IMPLICIT = 2
comptime SCHEME_PARALLEL_IMPLICIT = 3
comptime SCHEME_LIE = 4
comptime SCHEME_STRANG = 5

comptime WAVE_CONSTANT = 0
comptime WAVE_LINEAR = 1

comptime ACCEL_CONSTANT = 0
comptime ACCEL_AITKEN = 1
comptime ACCEL_IQN = 2

comptime MOST_HISTORY = 8

comptime TRANSFER_LINEAR = 0
comptime TRANSFER_PROJECTION = 1


@always_inline
def scheme_splits(scheme: Int) -> Bool:
    """Whether both programs advance one state (operator splitting)."""
    return scheme >= SCHEME_LIE


@always_inline
def scheme_iterates(scheme: Int) -> Bool:
    return scheme == SCHEME_SERIAL_IMPLICIT or scheme == SCHEME_PARALLEL_IMPLICIT


@always_inline
def scheme_parallel(scheme: Int) -> Bool:
    return scheme == SCHEME_PARALLEL_EXPLICIT or scheme == SCHEME_PARALLEL_IMPLICIT
