# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_trees.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names, each call made through the trees unit's entry (core/split_unit.mojo
SPLIT_OP_SEAM; capi/split/unit_trees.mojo answers with the direct call). Imports no trees member."""


def seam_explain_publish_late() raises:
    """Nothing here: the unit that holds the Explain family (capi/split/unit_explain.mojo since lane w981; the trees
    unit before) publishes Explain's member entry at its HELLO, before any route or load of it."""
    pass
