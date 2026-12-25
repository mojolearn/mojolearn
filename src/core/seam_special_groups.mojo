# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ELEMENTWISE SPECIAL FUNCTIONS' FAMILIES, ASKED BY THEIR ENTRY (lane w860, 2026-12-25): core/special_elem_entry.mojo
admits every call and runs the kernels of their own; a kernel of a family's group (core/special_elem_eval.mojo `sx_group`) is
run by core/special_group_run.mojo, named here by the half of the groups it stands in. In the single library the function here
is that call.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/core/seam_special_groups.mojo over this file: the same name,
one call of the unit that compiles the half (specialmore, speciallast).

COST (Care): once per answered call (kelvin_zeros, whose eight results are eight runs, and jnjnp_zeros, two: once a run); a run
walks a whole result."""
from core.seam_ids_series import SPECIAL_GROUPS_LATER
from core.special_elem_call import SpecialCall
from core.special_elem_eval import SX_GROUPS
from core.special_group_run import special_group_run


@always_inline
def seam_special_group[DEVICE: Bool](call: SpecialCall, group: Int, dst0: Int, rest: List[Int], out_word: Int) raises:
    """The call's kernel, one of group `group`, on the column DEVICE names; `rest` the addresses of the second, third and
    fourth results (0: none); `out_word` the dtype word of the caller's `out` (0: host memory)."""
    if group < SPECIAL_GROUPS_LATER:
        special_group_run[DEVICE, 1, SPECIAL_GROUPS_LATER - 1](call, dst0, rest, out_word)
    else:
        special_group_run[DEVICE, SPECIAL_GROUPS_LATER, SX_GROUPS - 1](call, dst0, rest, out_word)
