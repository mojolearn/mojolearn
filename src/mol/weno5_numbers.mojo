# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NUMBERS OF THE FIFTH-ORDER WEIGHTED ESSENTIALLY NON-OSCILLATORY SCHEME, G.-S. Jiang and C.-W. Shu, J. Comput. Phys. 126 (1996) 202: a leaf without an
import, read by the two forms of the scheme: pde.method_of_lines writes it as operations of a saved program (mol/build.mojo), pde.finite_volume takes it in a
kernel of cells with its derivatives (flow/fluxes.mojo). State: none."""

#: the shares of the three parabolas, from the one farthest upstream, by which they add up to the fifth-order value
comptime WENO5_SHARE_FAR = 0.1
comptime WENO5_SHARE_MIDDLE = 0.6
comptime WENO5_SHARE_AHEAD = 0.3
#: a parabola's roughness: this times its bend's square and this times its slope's
comptime WENO5_BEND = 13.0 / 12.0
comptime WENO5_SLOPE = 0.25
#: what keeps a weight finite where the parabola is a line: share / (this + roughness)^2
comptime WENO5_LEAST = 1.0e-6
