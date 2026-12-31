# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ALGEBRAIC MULTIGRID (lane w1204, 2026-12-31): setup_cells.mojo and setup.mojo make a hierarchy, whose cycle is a linear
operator (operators/words.mojo ON_CYCLE, run by operators/steps.mojo); solve.mojo iterates on it; multigrid_fn_entry.mojo has
the public functions of sparse.linalg over both, rules_multigrid.mojo the gradient of a solve; laplacian_cycle.mojo the cycle that
preconditions the spectral estimators' eigen_solver='amg', which they ask for through seam_laplacian_cycle.mojo."""
