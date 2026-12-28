# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""xtrees/seam_trees_glue.mojo IN A SPLIT BUILD (lane untangle2-meta, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "xtrees/seam_trees_glue.mojo", for the front and every unit): the same name, the x_trees
glue's code address asked of the explain unit (capi/split/unit_explain.mojo answers SEAM_TREES_GLUE with the address of
its own compiled `x_trees_glue_v1`; the trees unit's until lane w981, 2026-12-28, gave the glue a unit with the Explain
family, the family whose route's own entry it is). Once per META construction / model-selection operation, and once
per route of a Forest, Tree, ExtraTrees, Dart or Explain state (the rows name the glue through this seam); the
address is asked of the unit once per process and section (`SplitTreesGlue`, the SplitProbEntries form of
capi/split/front/gaussian_process/seam_prob.mojo), afterwards one acquire load. The EntryRef the META plan keeps points
into the explain unit's code, which is never closed. Imports no trees module."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTION, SPLIT_SECTIONS
from core.split_unit_names import SPLIT_UNIT_EXPLAIN
from core.seam_ids_meta import SEAM_TREES_GLUE


struct SplitTreesGlue(Defaultable, Movable):
    """The explain unit's glue address per section (core/split_unit.mojo SPLIT_SECTION): `entries[section]`, 0 until the
    first answer (written with a release store, read with an acquire load; two first askers store the same address).
    A META construction asking again is one acquire load, not a unit call with two request lists."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitTreesGlue, "MojolearnSplitTreesGlueV1", 1]


def seam_trees_glue() raises -> NativeDescriptorCall:
    """The explain unit's `x_trees_glue_v1` as a thin C function (core/split_unit.mojo `_entry_of`'s form): asked of the
    unit at its first use on this section, kept in `SplitTreesGlue`; afterwards one acquire load."""
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(SPLIT_SECTION)
    var word = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if word == 0:
        var addresses = List[Int]()
        var ints = List[Int]()
        word = split_unit_seam(SPLIT_UNIT_EXPLAIN, SEAM_TREES_GLUE, addresses, ints^)
        if word == 0:
            raise Error("RuntimeError: mojolearn core: the explain unit answered no x_trees glue")
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(word))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
