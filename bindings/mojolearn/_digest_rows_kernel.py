# SPDX-License-Identifier: Apache-2.0
"""The kernel methods' rows of the class-name tables: the digest fields
(`_digest_fields`, which holds the mechanism and says what each table means)
and the application-subclass validation sets (`_sk_validate`). Entered once,
at the import of `kernel_methods`; moved verbatim from those two files (lane
py-tables-1, 2026-11-28)."""
from . import _digest_fields, _sk_validate

EXTRA_BY_NAME = {
    # kernel methods: the kernel's parameters and seed as fitted (bindings/kernel_methods_boundary_pack.mojo)
    "KernelRidge": ("_kernel_params", "_squeeze"),
    "Nystroem": ("_kernel_params",),
    "RBFSampler": ("_params",),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME)
# `input_tags.sparse = True` (an exact densifying copy) and the X finiteness scan here (`_sk_validate`)
_sk_validate.rows(accepts_sparse="KernelRidge Nystroem RBFSampler".split(), scans_x_here=("RBFSampler",))
