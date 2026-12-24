# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE w822 (2026-12-24), in its range 750-759: the ids the `tails` unit answers under
core/split_unit.mojo SPLIT_OP_SEAM for the `dists` unit's use of the distributions' method loops. A leaf: no imports, so
core/seam_tails.mojo, its split form and the answering unit root read the same words. Words only.

THE RULE: the entry's code address is asked ONCE per entry per process and section; what runs through it is a whole loop
or launch over an array (one distribution, one method, n elements), never an element."""

# ---- core/seam_tails.mojo (the tails unit)
#: no addresses; ints after the id [which entry, TAILS_ENTRY_*]; the answer word is the entry's code address
#: (core/seam_ids_prep.mojo `prep_entry_of` makes the pointer of it).
comptime SEAM_TAILS_ENTRY = 750

#: core/special_tails_host.mojo `dist_method_host_v1` (the CPU column)
comptime TAILS_ENTRY_METHOD_HOST = 0
#: core/special_tails_device.mojo `dist_method_device_v1` (a GPU column)
comptime TAILS_ENTRY_METHOD_DEVICE = 1
#: core/special_tails_device.mojo `dist_launch_device_v1` (a GPU column)
comptime TAILS_ENTRY_LAUNCH_DEVICE = 2
comptime TAILS_ENTRY_COUNT = 3

#: the operation word of the three entries: TAILS_METHOD_STRIDE d + m, d a distribution and m a method of
#: core/special_tails_eval.mojo (ST_CDF .. ST_RVS)
comptime TAILS_METHOD_STRIDE = 16
