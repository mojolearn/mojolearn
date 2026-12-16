# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_lm_tok.mojo IN A SPLIT BUILD (lane split-build round 2; staged over it by tools/ops/capi_split.py): the
adoption through the language unit's entry (SEAM_TOK_STATE_MINT). Once per adopted tokenizer state output."""
from core.split_unit import split_unit_seam, SEAM_TOK_STATE_MINT
from core.split_unit_names import SPLIT_UNIT_LMTOK


def seam_tok_state_mint(kind: Int, member_handle: Int) raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [kind, member_handle]
    return split_unit_seam(SPLIT_UNIT_LMTOK, SEAM_TOK_STATE_MINT, addresses, ints^)
