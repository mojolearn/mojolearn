# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPARSE MATRIX TYPES (lane w1238, 2026-12-31): csr, csc, coo, bsr, dia, dok and lil as scipy.sparse has them.
array_body.mojo the steps of one item, array_elementary.mojo the functions of one number, array_run.mojo the plans of an
operation over them, array_product.mojo the product with a dense block in each format's own kernel, array_entry.mojo the functions
the types' methods are, rules_sparse_arrays.mojo their gradients in the stored values. The conversions are
formats/sparse_make_run.mojo's, one body with the constructors'."""
