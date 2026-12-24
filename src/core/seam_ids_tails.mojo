# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE w822 (2026-12-24), in its range 750-759 (740-749 is lane w57-trainer's, core/seam_ids_w57.mojo): the
ids the distributions' units answer under core/split_unit.mojo SPLIT_OP_SEAM for one another's compiled loops. A leaf: no
imports, so each single form, its split form and the answering unit root read the same words. Words only.

THE RULE: an entry's code address is asked ONCE per entry per process and section; an entry is called once per answered array of
a public call, or once per summary step of a distribution object, a step that stands in no search. What an object's search
repeats is compiled into the objects' own unit (core/dist_method_loop.mojo) and crosses no seam."""

# ---- core/seam_tails.mojo (the units tails, tailsmore, tailslast), core/seam_dists.mojo (dists, distsmore, distslast) and
# ---- core/seam_law_objects.mojo (laws)
#: no addresses; ints after the id [which entry, LAW_ENTRY_*]; the answer word is the entry's code address
#: (core/seam_ids_prep.mojo `prep_entry_of` makes the pointer of it).
comptime SEAM_LAW_ENTRY = 750

#: core/special_tails_host.mojo `dist_method_host_v1` of the unit's range (the CPU column)
comptime LAW_ENTRY_METHOD_HOST = 0
#: core/special_tails_device.mojo `dist_method_device_v1` (a GPU column)
comptime LAW_ENTRY_METHOD_DEVICE = 1
#: core/stats_dist_host.mojo `dist_summary_host_v1` (the CPU column)
comptime LAW_ENTRY_SUMMARY_HOST = 2
#: core/stats_dist_device.mojo `dist_summary_launch_v1` (a GPU column)
comptime LAW_ENTRY_SUMMARY_DEVICE = 3
#: core/dist_law_host.mojo `dist_law_host_v1` (the CPU column)
comptime LAW_ENTRY_OBJECTS_HOST = 4
#: core/dist_law_device.mojo `dist_law_device_v1` (a GPU column)
comptime LAW_ENTRY_OBJECTS_DEVICE = 5
#: the entries kept for the process (the objects' stands in a function's plan)
comptime LAW_ENTRY_KEPT = 4

#: the operation word of the method entries: TAILS_METHOD_STRIDE d + m, d a distribution and m a method of
#: core/special_tails_eval.mojo (ST_CDF .. ST_RVS)
comptime TAILS_METHOD_STRIDE = 16
