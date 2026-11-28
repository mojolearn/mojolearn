# SPDX-License-Identifier: Apache-2.0
"""The tree family's rows of the digest field tables (`_digest_fields`, which
holds the mechanism and says what each table means). Entered once, at the
import of `_gbdt_adapters`; moved verbatim from `_digest_fields.py` (lane
py-tables-1, 2026-11-28). The rows of `_expansion_trees`' classes stay in
`_digest_fields.py` until that module (lane py-algo-a's) imports this one."""
from . import _digest_fields

EXTRA_BY_NAME = {
    "_GBDTAdapter": ("_learner_",),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME)
