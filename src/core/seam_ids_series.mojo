# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE w860 (2026-12-25), in its range 760-769 (750-759 is lane w822's, core/seam_ids_tails.mojo): what the
units cut out of the series unit ask of one another under core/split_unit.mojo SPLIT_OP_SEAM. A leaf: no imports, so each
single form, its split form and the answering unit root read the same words. Words only. Each is one call per answered array
of a public call; none stands in a loop over elements."""

# ---- core/seam_special_groups.mojo: a kernel of the elementwise special functions that runs in a family's group
# (core/special_group_run.mojo `special_group_run`), asked by core/special_elem_entry.mojo `_run`; answered by the unit
# specialmore (groups 1 .. SPECIAL_GROUPS_LATER - 1) and the unit speciallast (the rest), on every column.
#: addresses [the caller's SpecialCall (core/special_elem_call.mojo), the caller's List[Int] of the second, third and fourth
#: results' addresses]; ints after the id [the first result's address, the word of the caller's `out` (0: not device memory)];
#: no answer word.
comptime SEAM_SPECIAL_GROUP = 760

#: the first group (core/special_elem_eval.mojo `sx_group`) of the unit speciallast: lane w766's families are below it (the
#: elliptic integrals .. Mathieu's, the spheroidal and the parabolic cylinder functions), lane w792's from it on (the
#: functions of a complex argument, the zeros and sequences, the inverses in a parameter, the noncentral distributions)
comptime SPECIAL_GROUPS_LATER = 13

# ---- image/seam_ndi.mojo: a rank filter's program (image/ndi_ranked_run.mojo), asked by scipy.signal's order_filter, medfilt
# and medfilt2d (signal/samples_fn_entry.mojo) once a call; answered by the image unit on every column.
#: addresses [the caller's array, its NdiProgram (image/ndi_program.mojo), the answer's array] (host); ints after the id
#: [1 float32 words / 0 float64 words]; no answer word.
comptime SEAM_NDI_RANKED = 761
