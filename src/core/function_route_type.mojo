# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTION ROUTE'S TYPE (lane w55-fn-verify-tables, 2026-12-13; moved unchanged, statement for statement, out of
core/function_call.mojo): `FunctionRoute`, what a route row answers for one entry table on this library's column.

WHY ITS OWN FILE. Every function rows file (`*/function_rows_*.mojo`) and the split library's function seam
(core/split_unit_fn.mojo) need this one struct and nothing else of the generic function call; defined in
core/function_call.mojo it put that module (3,800 lines, the schema reader, the admission and result modules it
imports) into the closure of every unit that holds function rows. This module imports the entry reference and the
descriptor call only. core/function_call.mojo imports the struct from here, so `from core.function_call import
FunctionRoute` still names the same type. No state.
"""
from core.entry_table import EntryRef, entry_ref_unresolved
from core.native_descriptor_abi import NativeDescriptorCall


struct FunctionRoute(Copyable, Movable):
    """What a route row answers for one entry table on this library's column (core/function_route.mojo): the
    entry (resolved once: its compiled-in pointer and layout word; GIL-free marked when the entry releases a GIL),
    the COMPANION entries the request names by address (the x_metrics program entry of a metrics entry: slot
    `companion_slot[k]` receives the address of `companion_call[k]`, which lives as long as the plan), and the
    route's own words OR-ed into int slots (`or_slot[k] |= or_value[k]`: the metrics range flags of the column).
    `served` False: the column has no kernel for it, refused in `refusal`'s words, which name the library that
    serves it."""
    var entry: EntryRef
    var companion_slot: List[Int]
    var companion_call: List[NativeDescriptorCall]
    var or_slot: List[Int]
    var or_value: List[Int]
    var served: Bool
    # the function runs OTHER public calls of the library (the verify commands: every lane's calls) and no device work of
    # its own: it holds no device-work lock across them (core/function_call.mojo, the plan's `work`)
    var runs_calls: Bool
    var refusal: String

    def __init__(out self, entry: EntryRef):
        self.entry = entry
        self.companion_slot = List[Int]()
        self.companion_call = List[NativeDescriptorCall]()
        self.or_slot = List[Int]()
        self.or_value = List[Int]()
        self.served = True
        self.runs_calls = False
        self.refusal = String("")

    @staticmethod
    def refused(var text: String) -> Self:
        # `-> Self`: the tree's form of a static constructor (as the deleted core/device_rows_door_run.mojo had it,
        # recoverable at fb7dc9295a)
        var route = FunctionRoute(entry_ref_unresolved())
        route.served = False
        route.refusal = text^
        return route^

    def companion(mut self, slot: Int, call: NativeDescriptorCall):
        """Address slot `slot` of every request receives the address of `call` (kept with the plan)."""
        self.companion_slot.append(slot)
        self.companion_call.append(call)

    def or_word(mut self, slot: Int, value: Int):
        """Int slot `slot` of every request is OR-ed with `value` (after the params are packed)."""
        self.or_slot.append(slot)
        self.or_value.append(value)
