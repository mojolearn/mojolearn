# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREES GLUE ENTRY, HANDED OUT (lane untangle2-meta, 2026-12-09). The META plan's second route and the
model-selection store entries (model_selection/msel_route_entries.mojo `meta_route_glue`) name the x_trees glue
(xtrees/glue_runs.mojo `x_trees_glue_v1`); every META call of the glue afterwards is one indirect call through the
EntryRef that holds it (xtrees/glue_calls.mojo).

In the single library the function here is the entry itself, inlined (@always_inline: the same value the rows named
before, no call added). A split build stages capi/split/front/xtrees/seam_trees_glue.mojo over this file: the same
name, asking the explain unit (capi/split/unit_explain.mojo answers SEAM_TREES_GLUE with the address of its own compiled
glue) once per process and section, so the meta unit and the model-selection users compile no glue.

COST (Care): called once per META construction (`meta_route`), once per `meta_route_entries` (once per META /
model-selection public operation) and once per AdaBoost construction of a fast library; never per call of a member,
per fold row or per iteration. Ids: core/seam_ids_meta.mojo.
"""
from core.native_descriptor_abi import NativeDescriptorCall
# the id the split form and the trees unit use (imported here too so both read the same leaf)
from core.seam_ids_meta import SEAM_TREES_GLUE
from xtrees.glue_runs import x_trees_glue_v1


@always_inline
def seam_trees_glue() raises -> NativeDescriptorCall:
    """xtrees/glue_runs.mojo `x_trees_glue_v1` (this library's column and mode's compile of the glue)."""
    return x_trees_glue_v1
