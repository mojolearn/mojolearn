# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The multi-device drivers' mode rule in a `fast` library (the estimator's `devices`). Moved unchanged out of the
deleted parallel/parallel_classical_fn_entry.mojo (was parallel/parallel_classical_fn_entry_fast.mojo; lane w520-d2
renamed it with its one importer, parallel/parallel_devices_entry.mojo, which names it only inside its
`comptime if MEMBER_ROUTE_MODE != 1` branches: `MEMBER_ROUTE_MODE` is the kernel form, 1 in every identical build and
in a fast-rows build). Imports only the two core modules the words come from, never parallel/parallel_devices_entry.mojo."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_route_rule import MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT


def _fast_word(mode: SchemaValue, refusal: String) raises:
    """fast-refusals (2026-12-07): a `fast` library's mode rule for every driver: absent, or exactly 'fast' (this
    library's own word). The IDENTICAL-only rule existed for the bit contract, which `fast` does not carry; the
    driver's multi-device step itself refuses in plain words where `fast` has no kernel for it (cholesky, solver,
    svm, hierarchy, gbdt, the pinned Gram outputs). A model worded 'identical' belongs to the identical library."""
    if mode.kind == SCHEMA_VALUE_NONE:
        return
    if mode.kind == SCHEMA_VALUE_TEXT and mode.text == "fast":
        return
    if mode.kind == SCHEMA_VALUE_TEXT and mode.text == "identical":
        raise Error(String(MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT))
    raise Error("ValueError: " + refusal)
