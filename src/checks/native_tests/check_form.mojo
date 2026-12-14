# SPDX-License-Identifier: Apache-2.0
"""THE FORM A CHECK PROGRAM WAS COMPILED IN (lane w72-w25, 2026-12-14): one comptime word a check reads when an
assertion holds only where the families it reaches are compiled into the program itself.

`CHECK_UNIT_FRONT` is False in the checkout: a program compiled against src/ (the whole-core form,
tools/ops/native_testsuite.sh NC_TS_FORM=core, or `plan` line `form <id> core`) holds every family it reaches. The
check tree (tools/ops/check_overlay.py `stage_tree`, THE UNIT FRONT FOR CHECKS) writes this module over with the word
True: a program compiled against it reaches the other families through the front's resolver and seams, which run them
in the BUILT unit libraries. Instrumentation the units are built without (core/resident_upload_count.mojo, compiled
only under -D MOJOLEARN_RESIDENT_UPLOAD_COUNT=1, the device column's check define; the units never take it, AGENTS.md
"No refactor adds cost on a hot path") counts nothing there, so such a program cannot see a unit's notes.

A check that reads this word and the counters is planned in the unit front on the device column like every other check
(tools/ops/native_testsuite_groups.py `whole_core_reason`); where the word is True it prints its counter assertion as
NOT ASSERTED instead of asserting on zeros. Nothing in the product imports this module.
"""

#: True only in the check tree (tools/ops/check_overlay.py CHECK_FORM_MODULE writes it); False in the checkout.
comptime CHECK_UNIT_FRONT = False
