# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GP MEMBER'S ONE-CLASS FIT FLAG WORDS (lane untangle3, 2026-12-09: SPLIT out of gaussian_process/gp_member.mojo
with their statements unchanged; that module imports them back). The Parallel family's GPC class split
(parallel/parallel_devices_shard.mojo `devices_fit_gpc`, GaussianProcessClassifier(devices=...).fit; was the deleted
parallel/parallel_fn_entry.mojo `_fit_gpc`) sets the flag on the Gp member's FIT call, so it names these words, not the
Gp member. Words only: no import, no state (untangle2-meta-RESULT OWED: meta -> kernel 1)."""

#: THE ONE-CLASS FIT FORM (lane p1b2, 2026-12-07; parallel_gaussian_process.fit_gaussian_process_classifier's class
#: split, core/parallel_fn_entry.mojo `_fit_gpc`): a classifier FIT with this family-local flag (bit 2^46, read by this
#: member only: core/member_abi.mojo THE FIT FLAG TABLE) fits ONLY the binary fits [c0, c1) of its one-vs-rest set (the
#: old door's worker fit per class column, bindings/parallel_shard_native_door.mojo GPC_CLASS_FIT), `call.value` =
#: c0 * GP_CLASS_RANGE_SPAN + c1, on the codes (`call.classes` the whole class count k). Its state holds c1 - c0 fits
#: (`members`, `columns` the range's class columns): it is exported and joined by the driver, never queried. Each binary
#: fit is its own class column's, so the joined state equals the plain fit. 0 (every other caller): every fit.
#: (hand-numbers, 2026-12-08: was 2^48, the bit core/forest_member_run.mojo FM_FLAG_TREE_START holds, and
#: core/parallel_fn_entry.mojo sets both in one file's member calls; 2^46 is no shared value and no other flag of
#: that file. Never both in one call: `_fit_gpc` calls a Gp member, the tree-start fit a forest member.)
comptime GP_FIT_CLASS_RANGE = 70368744177664  # 2^46
comptime GP_CLASS_RANGE_SPAN = 1048576
