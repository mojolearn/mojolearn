# SPDX-License-Identifier: Apache-2.0
"""The kernel methods' rows of the digest field tables (`_digest_fields`, which
holds the mechanism and says what each table means). Entered once, at the
import of `kernel_methods`; moved verbatim from `_digest_fields.py` (lane
py-tables-1, 2026-11-28)."""
from . import _digest_fields

EXTRA_BY_NAME = {
    # kernel methods: the kernel's parameters and seed as fitted (bindings/kernel_methods_boundary_pack.mojo)
    "KernelRidge": ("_kernel_params", "_squeeze"),
    "Nystroem": ("_kernel_params",),
    "RBFSampler": ("_params",),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME)
