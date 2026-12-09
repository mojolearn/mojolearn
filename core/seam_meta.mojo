# SPDX-License-Identifier: Apache-2.0
"""THE FRONT'S CALLS INTO THE META FAMILIES (lane split-seams-a, round 3, 2026-12-08; the form of core/seam_neural.mojo):
the places the core's shared code (core/core_verify.mojo, ...) calls a meta member's own body. In the single library
they are these direct calls, inlined (@always_inline: the same code as before, no call added). A split build stages
capi/split/front/core/seam_meta.mojo over this file: the same names, each call made through the meta unit's entry
(core/split_unit.mojo SPLIT_OP_SEAM; ids in core/seam_ids_a.mojo), so the front compiles no meta member.

Each is called once per lane run, construction or admission (each wrapper says which); none is on a fit's, a
predict's or a step's path.
"""
from core.cross_vendor_member import cross_vendor_port_word


@always_inline
def seam_cross_vendor_port_word(handle: Int) raises -> Int:
    """core/cross_vendor_member.mojo `cross_vendor_port_word` (once per loopback verify lane run)."""
    return cross_vendor_port_word(handle)
