# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS of the method of lines: the request of its entry (mol/mol_entry.mojo; core/schema/functions/pde_lines.json) and the codes of a
boundary and of a scheme. No import, no state."""

# ---- the request. Array k: its dtype at int 10 k, its rank at 10 k + 1, its extents from 10 k + 2 on
comptime A_X = 0        # the nodes along x; y and z behind it
comptime A_BOUNDS = 3
comptime A_VALUES = 4
comptime A_COEFFICIENTS = 5
comptime T_TERMS = 6
comptime T_FLUX_TERMS = 7
comptime T_BOUNDARY = 8
comptime T_PATH = 9
comptime MOL_ADDRESSES = 10

comptime I_TERMS = 60          # a list of str: its bytes, then how many
comptime I_TERMS_COUNT = 61
comptime I_FLUX_TERMS = 62
comptime I_FLUX_TERMS_COUNT = 63
comptime I_BOUNDARY = 64
comptime I_BOUNDARY_COUNT = 65
comptime I_PATH = 66
comptime I_PROGRAM = 67        # a UserObjective's handle, 0 none
comptime I_FLUX = 68
comptime I_BOUNDARY_PROGRAM = 69
comptime I_SCHEME = 70
comptime I_ORDER = 71
comptime I_COMPONENTS = 72
comptime I_SPEED_GIVEN = 73
comptime I_WORD = 74            # method_of_lines' dtype: 0 None, 1 'float32', 2 'float64' (lane S10c)
comptime MOL_INTS = 75

comptime F_SPEED = 0
comptime MOL_FLOATS = 1

# ---- what holds at an end of an axis
comptime END_PERIODIC = 0
comptime END_DIRICHLET = 1     # u = g
comptime END_NEUMANN = 2       # du/dn = g, n outward
comptime END_ROBIN = 3         # du/dn + coefficient u = g
comptime END_OPEN = 4          # nothing: the polynomial through the nodes nearest to it goes on

# ---- how a one-sided derivative and a flux are made
comptime SCHEME_CENTRAL = 0
comptime SCHEME_UPWIND = 1     # the one node upstream
comptime SCHEME_UPWIND3 = 2    # third order, one node more upstream than down
comptime SCHEME_WENO5 = 3      # Jiang and Shu's

comptime MOL_MOST_AXES = 3
#: the highest derivative a term asks
comptime MOL_MOST_DERIVATIVE = 4
#: the most accurate centred stencils
comptime MOL_MOST_ORDER = 8
