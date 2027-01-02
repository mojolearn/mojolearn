# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The method of lines: a partial differential equation stated as saved programs over the values and the derivatives of its unknowns on a
structured grid, made into one saved program u' = F(t, u, args) that the library's integrators take, and the places its Jacobian fills.
docs/families/mol.md has the mathematics."""
