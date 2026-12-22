# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HELD-STATES BLOCK (leftovers2, 2026-12-07): the one block name by which a member that holds other C STATES
(handles of the C state table, each with its own record: the conformal classes' fitted copies, family CONFORMAL 55)
hands them to the model file's walk (core/member_meta_archive.mojo, form 2: each held state saved as a whole NAMED node,
its class, settings, labels and its own walk, and made back by name and imported at the load).

EXPORT by index answers it as an int64 1 x m block of the handles (0: none there); IMPORT takes the NEW handles the
load made, in the same order, and the member OWNS them after a successful import (on a refusal the caller frees them).
A meta-estimator's nested member states (not C states: no record) keep META_BLOCK_NESTED (core/ensemble_member.mojo).
No state; two constants. The number sits far above every family's own block names (MEMBER_BLOCK_FAMILY + 0 .. 4127).

MEMBER_HELD_CARRY (audit r8-core, 2026-12-10): or-ed into the EXPORT flags of a set_params CARRY (core/member_host_params
.mojo `member_host_carry_fit`, `_set_plain`; only a member that holds C states is handed it). On the walk it answers
every held state the fit uses as OWNED by the walk, a construction copy included (a prefit estimator_), so the new state
takes the very fitted state the old one used (scikit-learn keeps the fitted estimator_ after set_params until the next
fit); with META_EXPORT_RELEASE on the held block the old state lets go of those copies too. The plain save walk never
carries it, so the model file is unchanged. (Lane w665, 2026-12-23: the forests' carry is handed it too, the Forest
and ExtraTrees families, which hold no C state: on their walk it adds the split gains after every other block,
ensemble/forest_member_run.mojo FM_BLOCK_SPLIT_GAINS, so a set_params of n_estimators keeps every tree's gains for a
warm fit's feature_importances_.)
"""
from core.member_abi import MEMBER_BLOCK_FAMILY

comptime MEMBER_BLOCK_HELD = MEMBER_BLOCK_FAMILY + 8191
comptime MEMBER_HELD_CARRY = 2097152  # 2^21: above META_EXPORT_RELEASE (2^20) and every member's export flag
