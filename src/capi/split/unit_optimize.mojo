# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPTIMIZERS' UNIT of the split C library (lane w860, 2026-12-25: out of the stats unit; core/split_unit.mojo): the function
tables of optimize (minimize's methods, least squares, scalar roots, linear programs, scipy.integrate's differential equations)
and portfolio (functions and CVaR), whose bodies are the optimizers' own. It answers the statistics' transport problems, and
for the optsearch unit one whole run of its functions and the address of its operation table (optimize/seam_inner.mojo). No
member family. Exports `mjunit_optimize_v1` only.

This root imports optimize/inner_run.mojo DIRECTLY (never optimize/seam_inner.mojo, whose split form calls this unit)."""
from core.function_schema_rows_optimize import function_schema_rows_optimize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.seam_ids_series import SEAM_OPTIMIZE_INNER, SEAM_OPTIMIZE_TABLE
# audit w769: wasserstein_distance_nd's linear program (optimize/seam_transport.mojo), by linprog's own run
from core.seam_ids_u3 import SEAM_TRANSPORT_LP
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_code_of, split_int, split_not_here, split_put_result,
    split_table_at, split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_OPTIMIZE
from optimize.function_rows_optimize import fn_optimize_route_serves, fn_optimize_route
from optimize.host.native import optimize_native_v1 as optimize_table_host_v1
from optimize.inner_run import optimize_inner_run
from optimize.native import optimize_native_v1 as optimize_table_device_v1
from optimize.transport_lp import transport_optimum
from portfolio.function_rows_new_finance import fn_new_finance_route_serves, fn_new_finance_route


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and
    addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_TRANSPORT_LP:  # audit w769: once per wasserstein_distance_nd call
        transport_optimum(split_int(aa, na, 0), split_int(aa, na, 1), split_int(pp, np, 1), split_int(pp, np, 2),
                          split_int(aa, na, 2))
        return
    if seam == SEAM_OPTIMIZE_INNER:  # once per call of an older name or of a global search that polishes
        optimize_inner_run(split_int(pp, np, 1), split_int(aa, na, 0), split_int(aa, na, 1), split_int(aa, na, 2),
                           split_int(aa, na, 3))
        return
    if seam == SEAM_OPTIMIZE_TABLE:  # once per function plan of the optsearch unit
        var into = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            into[] = split_code_of(optimize_table_host_v1)
        else:
            into[] = split_code_of(optimize_table_device_v1)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # last: twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_optimize(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("optimize", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_optimize_route_serves(table[]):
        split_put_function_route(route_at, fn_optimize_route(table[]))
    elif fn_new_finance_route_serves(table[]):
        split_put_function_route(route_at, fn_new_finance_route(table[]))
    else:
        raise split_not_here("optimize", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_OPTIMIZE, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_optimize(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_ivp(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_portfolio(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("optimize", "operation " + String(operation) + " (it holds no member family)")


# lanes w1110b, w1110d: the derivative rules of optimize, of the initial value problems and of the portfolios live with them
# (optimize/rule_rows_optimize.mojo, rule_rows_ivp.mojo, portfolio/rule_rows_portfolio.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from optimize.rule_rows_ivp import rule_rows_ivp
from optimize.rule_rows_optimize import rule_rows_optimize
from portfolio.rule_rows_portfolio import rule_rows_portfolio


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_optimize_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
