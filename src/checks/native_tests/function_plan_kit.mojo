# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE FUNCTION'S PLAN WITHOUT THE WHOLE FUNCTION ROUTE (lane w40-heavy-import, 2026-12-12; helper module, no `main`).

core/function_route.mojo `function_plan_at` builds a function's plan at its first use with the route of its table
from core/function_route_rows.mojo `function_rows_route`, which imports EVERY function family's rows file and entry.
A check that reached `function_plan_at`, `function_sizes` or `function_run` therefore compiled the whole function
route into its program (job 0101: thin5_core_check 3,836 s and 25.4 GB alone; core12_check and thin6_core_check in
programs of 25.3 and 25.2 GB), for checks of the core's own steps over one or two functions. The plan here is the
same `function_plan_make` over the same generated schema (core/function_schema_table.mojo) that `_plan_build` makes:

  schema_plan(path)          the plan with NO route (a refused one): for a step that reads the schema only
                             (`_nest_outputs`, `function_admit_lists`, `function_list_none_items`, ...)
  routed_plan(path, route)   the plan with the route the CHECK names: its table's own rows file
                             (`fn_<lane>_route(function_table(path))`), so the program compiles that rows file's
                             families only; the steps over it are `function_run`'s body (`function_call_body`, without
                             the process lock: a check's one thread) and `function_sizes`' body
                             (`plan_sizes`: `_function_sizes_of`, the path `function_sizes` takes for plain views)
  function_table(path)       the table name its rows file serves

What is not here: `_plan_build`'s column refusal and the once-per-process setup (core/process_setup.mojo: the AMD
memory bound), which the checks using this kit do not reach (host column, no device), and the plan cache (each
call makes its plan; a check makes a handful)."""
from core.function_call import FunctionPlan, FunctionRoute, FunctionView, function_plan_make, function_call_body
from core.function_schema_table import function_schema_params, function_schema_layout
from core.function_route import function_find, FunctionPlanPtr, _function_sizes_of
from core.member_schema_types import SchemaValue


def function_table(path: String) raises -> String:
    """The rows table of the function at `path` ("mojolearn.bayes.functions.v1")."""
    var layout = function_schema_layout(function_find(path))
    return layout.table.copy()


def schema_plan(path: String) raises -> FunctionPlan:
    """Function `path`'s plan with no route: its schema params and layout only."""
    var id = function_find(path)
    return function_plan_make(id, function_schema_params(id), function_schema_layout(id),
                              FunctionRoute.refused(String("checks/native_tests/function_plan_kit.mojo: a schema-only "
                                                           + "plan has no route")))


def routed_plan(path: String, var route: FunctionRoute) raises -> FunctionPlan:
    """Function `path`'s plan with `route` (its table's rows file's, named by the check)."""
    var id = function_find(path)
    return function_plan_make(id, function_schema_params(id), function_schema_layout(id), route^)


def plan_run(plan: FunctionPlan, keys: List[String], values: List[SchemaValue], array_keys: List[String],
             arrays: List[FunctionView], dsts: List[FunctionView]) raises -> Int:
    """`function_run`'s call body over `plan` (no values out): the RESULT handle, 0 when the call keeps none."""
    return function_call_body(plan, keys, values, array_keys, arrays, dsts, 0, 0)


def plan_sizes(mut plan: FunctionPlan, keys: List[String], values: List[SchemaValue], array_keys: List[String],
               arrays: List[FunctionView]) raises -> List[Int]:
    """`function_sizes`' body over `plan` for plain views (no strided descriptor, no TEXT vector, no TEXT labels)."""
    var at = FunctionPlanPtr(unsafe_from_address=Int(UnsafePointer(to=plan)))
    var sizes = _function_sizes_of(at, keys, values, array_keys, arrays)
    _ = plan.layout.table.byte_length()  # read through `at` during the call (AGENTS.md part 6)
    return sizes^
