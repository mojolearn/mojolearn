# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The words of variational assimilation (assimilation/variational_run.mojo): its launches beside the family's (assimilation/words.mojo, whose numbers end
below 64), and the numbers kept of a window and of a linear system. No import, no state."""

# ---- the launches (assimilation/variational_cells.mojo)
comptime VC_PUSH = 64         # a program's tangent
comptime VC_CURVE = 65        # its adjoint, differentiated along a direction
comptime VC_APART = 66        # two points either side, for a program whose second derivative is refused
comptime VC_DOT = 67          # runs of the products of two rows
comptime VC_COST = 68         # a window's cost
comptime VC_OPEN = 69         # a window before its first step
comptime VC_JUDGE = 70        # whether it goes on
comptime VC_LENGTH = 71       # the length 1 of a step
comptime VC_MOVE = 72         # the control a length along a step
comptime VC_TRY = 73          # whether the length lowers the cost
comptime VC_TAKE = 74         # the step taken
comptime VC_CG_OPEN = 75      # the conjugate gradients of a system: its start
comptime VC_CG_LENGTH = 76
comptime VC_CG_ALONG = 77
comptime VC_CG_SHARE = 78
comptime VC_CG_TURN = 79
# ---- and of a weak-constraint window by blocks (assimilation/variational_chain_cells.mojo), one behind another
comptime VC_CHAIN_EYES = 80      # the columns where the segments start
comptime VC_CHAIN_SHARE = 81     # a segment's part of the matrix and of the right side
comptime VC_CHAIN_MERGE = 82
comptime VC_CHAIN_ROOT = 83
comptime VC_CHAIN_BACK = 84
comptime VC_CHAIN_CONTROL = 85   # the control out of the states

# ---- the whole numbers those launches read, raw words at a header; behind them the segments' first steps, and the steps of a window
comptime HC_ONE = 0           # n
comptime HC_W = 1             # the windows
comptime HC_S = 2             # the segments
comptime HC_WIDTH = 3         # an observation's whitened numbers
comptime HC_WIDE_B = 4        # 1: B^-1 is a matrix, 0: a number each
comptime HC_WIDE_Q = 5
comptime HC_BACK_B = 6        # the places of B^-1 and Q^-1
comptime HC_BACK_Q = 7
comptime HC_COLUMNS = 8       # of the columns, by step
comptime HC_SEEN = 9          # of their whitened observations
comptime HC_SLOPES = 10
comptime HC_WEIGHED = 11
comptime HC_RIGHT = 12        # of the right sides
comptime HC_WINDOWS = 13      # of the windows' numbers
comptime HC_LEN = 14

#: the products one unit of VC_DOT adds up: a longer row is added up by runs side by side, then the runs in order
comptime DOT_RUN = 4096

# ---- a window's numbers (float64; the flags and the counts too)
comptime WS_COST = 0
comptime WS_PRIOR = 1         # the background's (and the model errors') part of it
comptime WS_TRIED = 2         # the same two of the control being tried
comptime WS_TRIED_PRIOR = 3
comptime WS_SLOPE = 4         # the gradient's square
comptime WS_FIRST = 5         # and what it was at the background
comptime WS_LENGTH = 6
comptime WS_ON = 7            # 1: it goes on
comptime WS_LEFT = 8          # 1: no length has lowered its cost yet
comptime WS_STATUS = 9        # VS_*
comptime WS_STEPS = 10
comptime WS_INNER = 11
comptime WS_LEN = 12

comptime VS_SETTLED = 0
comptime VS_MOST = 1          # max_iter steps were not enough
comptime VS_LEVEL = 2         # no length along the step lowers the cost

# ---- a linear system's
comptime CS_RHO = 0
comptime CS_LIMIT = 1
comptime CS_LENGTH = 2
comptime CS_SHARE = 3
comptime CS_ON = 4
comptime CS_STEPS = 5
comptime CS_BENT = 6          # 1: a direction along which the matrix is not positive
comptime CS_LEN = 7

# ---- the methods
comptime VM_INCREMENTAL = 0   # Gauss and Newton's: the model and the observation linearized, a quadratic cost a step
comptime VM_NEWTON = 1        # the cost's own second derivative
