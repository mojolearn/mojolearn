# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HELD-STATES BLOCK (leftovers2, 2026-12-07): the one block name by which a member that holds other C STATES
(handles of the C state table, each with its own record: the conformal classes' fitted copies, family CONFORMAL 55)
hands them to the model file's walk (core/member_meta_archive.mojo, form 2: each held state saved as a whole NAMED node,
its class, settings, labels and its own walk, and made back by name and imported at the load).

EXPORT by index answers it as an int64 1 x m block of the handles (0: none there); IMPORT takes the NEW handles the
load made, in the same order, and the member OWNS them after a successful import (on a refusal the caller frees them).
A meta-estimator's nested member states (not C states: no record) keep META_BLOCK_NESTED (core/ensemble_member.mojo).
No state; constants only. The numbers sit far above every family's own block names (MEMBER_BLOCK_FAMILY + 0 .. 4127).

THE SAVED PARTS (lane w776): how a member whose state is more than its settings, and that no fit made (a neural block
and its weights, a decode state and session, an optimizer's moments, a causal language model, a byte language model
trainer, a cross-vendor BatchFeed / Worker), hands its WHOLE state to a save. Its state blob held its settings alone, so
the loaded state had none of it and nothing said so.
  EXPORT of MEMBER_BLOCK_SAVED + i   part i of the state (0 .. out_cols - 1; `call.out_cols` the part count), a host view
      the state owns until its next part 0, MEMBER_SAVED_RELEASE or free. Part 0 is asked first and gathers what the others
      need (a device state comes down once, there). Text is MEMBER_U8 bytes, each value NUL-ended. `call.block` is
      left as asked: the part is imported under that name.
  EXPORT of MEMBER_BLOCK_SAVED with MEMBER_SAVED_ASK   `call.out_cols` 1 when the state holds more than its settings, else
      0; nothing gathered.
  EXPORT of MEMBER_BLOCK_SAVED with MEMBER_SAVED_RELEASE   the save is over: copies made for it are dropped.
  IMPORT of MEMBER_BLOCK_SAVED + i   part i (borrowed for the call: copied in), in order, the last with
      MEMBER_IMPORT_DONE, which checks the whole and takes it; the state was made by name from the saved settings, or by
  NEW with MEMBER_NEW_BLANK   an empty state of the kind in word 0, filled by the import (a state a method answered:
      `allocate_state`, `CausalLM.load`, `block`: it has no settings to be made from). It is never called before that.

MEMBER_HELD_CARRY (audit r8-core, 2026-12-10): or-ed into the EXPORT flags of a set_params CARRY (core/member_host_params
.mojo `member_host_carry_fit`, `_set_plain`; only a member that holds C states is handed it). On the walk it answers
every held state the fit uses as OWNED by the walk, a construction copy included (a prefit estimator_), so the new state
takes the very fitted state the old one used (scikit-learn keeps the fitted estimator_ after set_params until the next
fit); with META_EXPORT_RELEASE on the held block the old state lets go of those copies too. The plain save walk never
carries it, so the model file is unchanged.
"""
from core.member_abi import MEMBER_BLOCK_FAMILY

comptime MEMBER_BLOCK_HELD = MEMBER_BLOCK_FAMILY + 8191
comptime MEMBER_HELD_CARRY = 2097152  # 2^21: above META_EXPORT_RELEASE (2^20) and every member's export flag
#: THE SAVED PARTS (module note): the first part's block name (parts follow it: above MEMBER_BLOCK_HELD), the two export
#: flags and the NEW flag
comptime MEMBER_BLOCK_SAVED = MEMBER_BLOCK_FAMILY + 16384
comptime MEMBER_SAVED_ASK = 4194304  # 2^22
comptime MEMBER_SAVED_RELEASE = 8388608  # 2^23
comptime MEMBER_NEW_BLANK = 16777216  # 2^24 (above MEMBER_NEW_LOADED)
