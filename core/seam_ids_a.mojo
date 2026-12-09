# SPDX-License-Identifier: Apache-2.0
"""SEAM IDS of the front's calls into the meta and trees units (lane split-seams-a, round 3, 2026-12-08; range 20-59 of
core/split_unit.mojo SPLIT_OP_SEAM). One light module both forms of each seam module and the unit roots import: the
single form (core/seam_meta.mojo, core/seam_trees.mojo) makes the direct call, the split form
(capi/split/front/core/seam_*.mojo, staged over it) sends the id to the unit, and the unit root answers it. Words only:
no import."""

#: core/seam_meta.mojo `seam_cross_vendor_port_word`: addresses [answer Int]; ints [handle].
comptime SEAM_CROSS_VENDOR_PORT_WORD = 20
