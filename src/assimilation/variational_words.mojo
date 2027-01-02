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
