# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed parts of the model-agnostic explainer door (RUN): the explainer name and the rows-per-chunk budget."""


#: xtrees/agnostic.mojo AGN_BUDGET: synthetic words per explainer chunk.
comptime _AGN_BUDGET = 1 << 25


def _name(permutation: Bool) -> String:
    return "PermutationExplainer" if permutation else "KernelExplainer"


# The per-binary switch-bit cache (`_SwitchFacts` / `_SWITCH_FACTS`, "MojolearnTreesAgnosticSwitchFactsV2") deleted
# 2026-12-05 by audit lane ATB second run: the door reads the word through the typed glue (XT_FAST_SWITCHES), one
# indirect call returning a constant, so there is no boxed answer left to cache.


def _chunk(per_row: Int, n: Int) -> Int:
    """Rows per chunk: as many as keep a chunk's synthetic matrix under the
    budget (xtrees/agnostic.mojo AGN_BUDGET words), at least one."""
    return max(1, min(n, _AGN_BUDGET // max(1, per_row)))
