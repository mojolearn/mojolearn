# SPDX-License-Identifier: Apache-2.0
"""THE HELD-STATES BLOCK (leftovers2, 2026-12-07): the one block name by which a member that holds other C STATES
(handles of the C state table, each with its own record: the conformal classes' fitted copies, family CONFORMAL 55)
hands them to the model file's walk (core/member_meta_archive.mojo, form 2: each held state saved as a whole NAMED node,
its class, settings, labels and its own walk, and made back by name and imported at the load).

EXPORT by index answers it as an int64 1 x m block of the handles (0: none there); IMPORT takes the NEW handles the
load made, in the same order, and the member OWNS them after a successful import (on a refusal the caller frees them).
A meta-estimator's nested member states (not C states: no record) keep META_BLOCK_NESTED (core/ensemble_member.mojo).
No state; one constant. The number sits far above every family's own block names (MEMBER_BLOCK_FAMILY + 0 .. 4127).
"""
from core.member_abi import MEMBER_BLOCK_FAMILY

comptime MEMBER_BLOCK_HELD = MEMBER_BLOCK_FAMILY + 8191
