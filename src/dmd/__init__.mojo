# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Dynamic mode decomposition (lane w1293, 2026-12-31): modes that each move by one complex exponential, found in snapshots of a
system: cells.mojo (the powers, the forced recurrence), steps.mojo (factors, eigenvectors, amplitudes on the kit), fit.mojo (the
linear fits), forced.mojo (with control), levels.mojo (multi-resolution), exponents.mojo (the exponents by variable projection),
dmd_fn_entry.mojo (the table), rules_dmd.mojo (the derivatives of what is made of a fit, and the family's rows), rules_fits.mojo (those of
the fits), rule_parts.mojo (their steps). Reduced models from snapshots (lane S20): reduced.mojo (the basis, the projection, operator
inference, the interpolation's rows), rules_reduced.mojo (their derivatives); the model as a program is sindy/reduced.mojo's."""
