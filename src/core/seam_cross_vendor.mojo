# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE VERIFY'S CALL INTO THE CROSS_VENDOR MEMBER (lane split-seams-a, round 3, 2026-12-08; the form of
core/seam_neural.mojo): the loopback verify lane's peer polls a Coordinator's `bound_port` word, whose address
core/cross_vendor_member.mojo `cross_vendor_port_word` gives. In the single library a direct call, inlined
(@always_inline: no call added). A split build stages capi/split/front/core/seam_cross_vendor.mojo over this file: the
same name through the meta unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; id core/seam_ids_a.mojo), so the front
compiles no cross_vendor member, byte LM trainer or tokenizer. Once per loopback verify lane run."""
from training.cross_vendor_member import cross_vendor_port_word


@always_inline
def seam_cross_vendor_port_word(handle: Int) raises -> Int:
    """core/cross_vendor_member.mojo `cross_vendor_port_word` (once per loopback verify lane run)."""
    return cross_vendor_port_word(handle)
