# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LINEAR OPERATORS (lane w1188, 2026-12-30): sparse.linalg's LinearOperator, matrix-free. words.mojo is what one is,
steps.mojo and cells.mojo its product, device.mojo and host_run.mojo the two columns, operator_fn_entry.mojo the public
functions. The first five are leaves: the Krylov solvers and the eigensolvers (spectral/) run an operator through them."""
