# SPDX-License-Identifier: Apache-2.0
"""The copulas' rows of the digest field tables (`_digest_fields`, which holds
the mechanism and says what each table means). Entered once, at the import of
`mcrisk` (lane cov-nf-b, 2026-12-01).

A copula has no fit: its answers (`rvs`, `pdf`, `logpdf`, `cdf`) are decided by
its parameters alone, so its `digest_` hashes them, by name: `k_dim` and the
ones the family sets (`corr` for the Gaussian and Student t copulas, `df` for
the Student t, `theta` for the Archimedean three; a parameter left None is
passed over). Not hashed: `device` and `numeric_mode` (where it runs, not what
it answers; `fast` is refused by the walk). Nothing is a training record, and
no call writes state: `rvs` reads its `random_state` per call, so `digest_`
never moves across a call."""
from . import _digest_fields

EXTRA_BY_NAME = {
    "_Copula": ("k_dim", "corr", "theta", "df"),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME)
