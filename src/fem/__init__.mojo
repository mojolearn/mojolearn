# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Finite elements over meshes given as arrays (docs/families/fem.md): reference.mojo the cells, their Lagrange elements and
quadrature rules; cells.mojo one item of every step, one body for the host and every GPU; run.mojo the steps of a call over the
arena and the sort, scan and merge of the sparse constructors (formats/sparse_make_run.mojo); program.mojo a caller's saved
program at the quadrature points; fem_entry.mojo the functions over a mesh and its named forms; rules_fem.mojo the gradients.
A form given as programs of u and grad u: form_words.mojo its words and steps, form_cells.mojo one item of each, form_program.mojo the
program's sweeps, form_run.mojo the steps of a call, form_entry.mojo its functions. table_entry.mojo is the entry of all of them."""
