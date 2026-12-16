# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE OPS' ONE CALL INTO THE TOKENIZER (lane split-build round 2, 2026-12-08): core/member_state_ops.mojo adopts
a pending tokenizer slot as a state. In the single library the direct call, inlined (the same code as before). A split
build stages capi/split/front/core/seam_lm_tok.mojo over it: the call through the language unit's entry
(core/split_unit.mojo SEAM_TOK_STATE_MINT). Once per adopted tokenizer state output."""
from tokenizer.corpus_entry import tok_state_mint


@always_inline
def seam_tok_state_mint(kind: Int, member_handle: Int) raises -> Int:
    """tokenizer/corpus_entry.mojo `tok_state_mint` (once per adopted tokenizer state)."""
    return tok_state_mint(kind, member_handle)
