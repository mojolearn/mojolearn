# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The split C library's FUNCTION-route forms (lane split-build round 3, 2026-12-08): asking a unit for a function
table's route (the front's form of core/function_route_rows.mojo) and a unit writing it. Moved out of
core/split_unit.mojo, which every unit imports: only the units that hold function rows and the front import this
module. FunctionRoute is core/function_route_type.mojo (wave 55, lane w55-fn-verify-tables: it was defined in
core/function_call.mojo, whose 3,800 lines and the host door they reach came into 13 unit roots through this import)."""
from core.entry_table import entry_ref_call
from core.function_route_type import FunctionRoute
from core.split_unit import split_unit_entry, SPLIT_OP_FN_ROUTE


def split_unit_function_route(unit: Int, table: String) raises -> FunctionRoute:
    """The function table's route from its unit's rows (once per function per process, at its plan)."""
    var name = table
    var route = FunctionRoute.refused(String(""))
    var addresses: List[Int] = [Int(UnsafePointer(to=name)), Int(UnsafePointer(to=route))]
    var ints = List[Int]()
    var floats = List[Float64]()
    _ = entry_ref_call(split_unit_entry(unit), SPLIT_OP_FN_ROUTE, addresses, ints, floats)
    _ = name
    return route^


def split_put_function_route(address: Int, var route: FunctionRoute):
    """Set the caller's FunctionRoute at `address` (FN_ROUTE)."""
    MutPointer[FunctionRoute, MutUntrackedOrigin](unsafe_from_address=address)[] = route^
