# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A solver's node of the step record (lane w1224; autograd/solver_node.mojo): the one stride rule, what a striding
backward keeps and makes again WITH AND WITHOUT CHECKPOINTS, the families' rows, and the node the planner reads from a
function node's own words. Host words alone; every number below is worked by hand here.

THE STRIDE. solver_root(c) is the least k with k k >= c: 1 -> 1, 9 -> 3, 10 -> 4, 16 -> 4, 17 -> 5. solver_keep(S, every,
default): the caller's `every` cut to S; else the root from nine steps on for a family whose default is the root, 1 under
nine, and 1 for a family whose default is every state.

THE PEAK, a heat solve of S = 100 steps (width 1, the window's two fields beside the segment's):
  k = 10 (the root)   segments ceil(100 / 10) = 10; kept 10 fields; window 10 + 2 = 12; held 22; steps made again
                      100 - 10 = 90; of a 64-point field 22 * 64 = 1408 words
  k = 1 (every state) segments 100; kept 100; window 1 + 2 = 3; held 103, which is `retained_all`; none made again;
                      6592 words: the stride holds 22 of 103
  the wave (pairs)    k = 10: kept 2 * 10 = 20, held 32; every state: 2 * 100 + 1 + 2 = 203
  nothing walked      (no gradient that reads a state is asked) one segment of all 100 steps; kept 1; window 1 + 2 = 3;
                      held 4; none made again
  no step (S = 0)     one segment, kept 1, window 3
A path of an SDE of 100 steps, k = 10: solver_segments(100, 10) + 1 = 11 kept states and a window of 10: 21 of 101.

THE NODE. The words of a function node are [1, 0, 0, the path's bytes' count, the bytes, the arguments' count, the
arguments' JSON bytes] (autograd/function_node_words.mojo `fn_words_of`). pde.heat with "steps": 100: the root, 10, and 22
fields held; the same node off every gradient's way: nothing kept; "steps": 4: every state (under nine); a step count given
as a tensor: the family's rule when it runs. A key inside a nested object or a string value is not the node's own.
sde.sdeint: the count is the run's; checkpoint_every stands, else every state. integrate.solve_ivp: a row a step, but with
adjoint='continuous' or method 'BDF' / 'LSODA' the answered states alone. optimize and sparse.linalg: the answer alone. A
function that is no solver, and words that are no function node: no row."""
from std.testing import TestSuite
from autograd.function_node_words import fn_node_words
from autograd.solver_node import (
    SolverStates, SolverNode, solver_root, solver_keep, solver_segments, solver_row, solver_node_of, SOLVER_NO_ROW,
    SOLVER_HOLDS_ANSWER, SOLVER_HOLDS_INTERVALS, SOLVER_HOLDS_STEPS, SOLVER_HOLDS_STRIDE, SOLVER_DEFAULT_ALL,
    SOLVER_DEFAULT_ROOT, SOLVER_KEEP_NOTHING, SOLVER_KEEP_AT_RUN, SOLVER_LEAST, SOLVER_FUNCTION_CODE,
)
from checks.native_tests.testsuite_cases import check_cases, require

comptime SOLVER_NODE_CASES = 4


def _same(got: Int, want: Int, label: String) raises:
    require(got == want, label + ": " + String(got) + ", expected " + String(want))


def _node(name: String, arguments: String, flows: Bool) -> SolverNode:
    var words = fn_node_words(name, arguments)
    return solver_node_of(words, 0, len(words), flows)


def _strides() raises:
    _same(solver_root(0), 1, "root(0)")
    _same(solver_root(1), 1, "root(1)")
    _same(solver_root(9), 3, "root(9)")
    _same(solver_root(10), 4, "root(10)")
    _same(solver_root(16), 4, "root(16)")
    _same(solver_root(17), 5, "root(17)")
    _same(SOLVER_LEAST, 9, "the least count a stride is taken for")
    _same(solver_keep(8, 0, SOLVER_DEFAULT_ROOT), 1, "eight steps, the root rule")
    _same(solver_keep(9, 0, SOLVER_DEFAULT_ROOT), 3, "nine steps, the root rule")
    _same(solver_keep(100, 0, SOLVER_DEFAULT_ROOT), 10, "a hundred steps, the root rule")
    _same(solver_keep(100, 0, SOLVER_DEFAULT_ALL), 1, "a hundred steps, every state by default")
    _same(solver_keep(100, 7, SOLVER_DEFAULT_ROOT), 7, "the caller's seven")
    _same(solver_keep(100, 7, SOLVER_DEFAULT_ALL), 7, "the caller's seven, every state by default")
    _same(solver_keep(5, 9, SOLVER_DEFAULT_ALL), 5, "a stride past the last step")
    _same(solver_keep(0, 3, SOLVER_DEFAULT_ROOT), 1, "no step")
    _same(solver_segments(100, 10), 10, "segments of 100 by 10")
    _same(solver_segments(101, 10), 11, "segments of 101 by 10")
    _same(solver_segments(0, 1), 1, "segments of no step")


def _peaks() raises:
    var strided = SolverStates(100, 10, 1, 2, True)
    _same(strided.segments(), 10, "heat, k 10: segments")
    _same(strided.stride(), 10, "heat, k 10: a segment's steps")
    _same(strided.kept(), 10, "heat, k 10: kept")
    _same(strided.window(), 12, "heat, k 10: window")
    _same(strided.held(), 22, "heat, k 10: held")
    _same(strided.again(), 90, "heat, k 10: steps made again")
    _same(strided.retained_all(), 103, "heat: every state")
    _same(strided.peak_words(64), 1408, "heat, k 10: words of a 64-point field")
    var every = SolverStates(100, 1, 1, 2, True)
    _same(every.segments(), 100, "heat, k 1: segments")
    _same(every.kept(), 100, "heat, k 1: kept")
    _same(every.window(), 3, "heat, k 1: window")
    _same(every.held(), 103, "heat, k 1: held")
    _same(every.held(), every.retained_all(), "heat, k 1: held is every state")
    _same(every.again(), 0, "heat, k 1: steps made again")
    _same(every.peak_words(64), 6592, "heat, k 1: words of a 64-point field")
    require(strided.held() < every.held(), "the stride holds fewer fields than every state")
    var pairs = SolverStates(100, 10, 2, 2, True)
    _same(pairs.kept(), 20, "wave, k 10: kept")
    _same(pairs.held(), 32, "wave, k 10: held")
    _same(pairs.retained_all(), 203, "wave: every state")
    var still = SolverStates(100, 10, 1, 2, False)
    _same(still.segments(), 1, "nothing walked: segments")
    _same(still.stride(), 100, "nothing walked: the one segment's steps")
    _same(still.kept(), 1, "nothing walked: kept")
    _same(still.window(), 3, "nothing walked: window")
    _same(still.held(), 4, "nothing walked: held")
    _same(still.again(), 0, "nothing walked: steps made again")
    var none = SolverStates(0, 1, 1, 2, True)
    _same(none.segments(), 1, "no step: segments")
    _same(none.kept(), 1, "no step: kept")
    _same(none.window(), 3, "no step: window")
    # a path of an SDE of 100 steps (101 states), as sde/words.mojo `sd_place` counts it
    _same(solver_segments(100, 10) + 1 + 10, 21, "an SDE path, k 10: states held")
    _same(solver_segments(100, 1) + 1, 101, "an SDE path, every state")


def _rows() raises:
    _same(solver_row("pde.heat").holds, SOLVER_HOLDS_STRIDE, "pde.heat")
    _same(solver_row("pde.heat").unsaid, SOLVER_DEFAULT_ROOT, "pde.heat's default")
    _same(solver_row("pde.wave").width, 2, "pde.wave keeps pairs")
    _same(solver_row("pde.advection").lead, 2, "pde.advection's window")
    _same(solver_row("pde.shallow_water").holds, SOLVER_HOLDS_STEPS, "pde.shallow_water")
    _same(solver_row("pde.spectral_heat").holds, SOLVER_HOLDS_ANSWER, "pde.spectral_heat")
    _same(solver_row("sde.sdeint").holds, SOLVER_HOLDS_STRIDE, "sde.sdeint")
    _same(solver_row("sde.sdeint").unsaid, SOLVER_DEFAULT_ALL, "sde.sdeint's default")
    _same(solver_row("integrate.solve_ivp").holds, SOLVER_HOLDS_STEPS, "integrate.solve_ivp")
    _same(solver_row("integrate.odeint").holds, SOLVER_HOLDS_INTERVALS, "integrate.odeint")
    _same(solver_row("dae.solve_dae").holds, SOLVER_HOLDS_STEPS, "dae.solve_dae")
    _same(solver_row("dde.solve_dde").holds, SOLVER_HOLDS_STEPS, "dde.solve_dde")
    _same(solver_row("cde.cdeint").holds, SOLVER_HOLDS_STEPS, "cde.cdeint")
    _same(solver_row("dae.consistent_initial_conditions").holds, SOLVER_HOLDS_ANSWER, "the consistent start")
    _same(solver_row("sparse.linalg.cg").holds, SOLVER_HOLDS_ANSWER, "sparse.linalg.cg")
    _same(solver_row("optimize.minimize").holds, SOLVER_HOLDS_ANSWER, "optimize.minimize")
    _same(solver_row("linalg.solve").holds, SOLVER_NO_ROW, "linalg.solve")
    _same(SOLVER_FUNCTION_CODE, 310, "a function node's code")


def _nodes() raises:
    var heat = _node("pde.heat", "{\"u0\": {\"@input\": 0}, \"diffusivity\": {\"@value\": 1}, \"dt\": 0.25, \"steps\": 100}",
                     True)
    _same(heat.holds, SOLVER_HOLDS_STRIDE, "heat: holds")
    _same(heat.interior, 100, "heat: interior")
    _same(heat.keep, 10, "heat: keep")
    _same(heat.states().held(), 22, "heat: fields held")
    _same(heat.states().retained_all(), 103, "heat: fields of every state")
    var off = _node("pde.heat", "{\"u0\": {\"@input\": 0}, \"diffusivity\": {\"@value\": 1}, \"dt\": 0.25, \"steps\": 100}",
                    False)
    _same(off.holds, SOLVER_HOLDS_STRIDE, "heat off the way: holds")
    _same(off.interior, 0, "heat off the way: interior")
    _same(off.keep, SOLVER_KEEP_NOTHING, "heat off the way: keep")
    var short = _node("pde.wave", "{\"u0\": {\"@input\": 0}, \"speed\": 1.0, \"dt\": 0.5, \"steps\": 4}", True)
    _same(short.interior, 4, "wave of four steps: interior")
    _same(short.keep, 1, "wave of four steps: keep")
    _same(short.width, 2, "wave of four steps: width")
    var last = _node("pde.heat", "{\"steps\":16}", True)
    _same(last.interior, 16, "steps as the last member: interior")
    _same(last.keep, 4, "steps as the last member: keep")
    var nested = _node("pde.heat", "{\"note\": {\"steps\": 5}, \"name\": \"steps\", \"list\": [\"steps\", 3], \"steps\": 16}",
                       True)
    _same(nested.interior, 16, "a nested key and a string value are not the node's own: interior")
    var given = _node("pde.heat", "{\"steps\": {\"@value\": 2}, \"dt\": 0.25}", True)
    _same(given.interior, -1, "a step count given as a tensor: interior")
    _same(given.keep, SOLVER_KEEP_AT_RUN, "a step count given as a tensor: keep")
    var paths = _node("sde.sdeint", "{\"f\": \"f.prog\", \"g\": \"g.prog\", \"ts\": {\"@input\": 1}, \"checkpoint_every\": 8}",
                      True)
    _same(paths.holds, SOLVER_HOLDS_STRIDE, "sdeint: holds")
    _same(paths.interior, -1, "sdeint: interior")
    _same(paths.keep, 8, "sdeint with checkpoint_every: keep")
    var plain = _node("sde.sdeint", "{\"f\": \"f.prog\", \"g\": \"g.prog\", \"checkpoint_every\": null}", True)
    _same(plain.keep, 1, "sdeint without checkpoint_every: keep")
    var explicit = _node("integrate.solve_ivp", "{\"fun\": \"f.prog\", \"method\": \"RK45\"}", True)
    _same(explicit.holds, SOLVER_HOLDS_STEPS, "solve_ivp RK45: holds")
    _same(explicit.interior, -1, "solve_ivp RK45: interior")
    _same(explicit.keep, 1, "solve_ivp RK45: keep")
    var driven = _node("cde.cdeint", "{\"func\": \"f.prog\", \"adjoint\": \"continuous\"}", True)
    _same(driven.holds, SOLVER_HOLDS_INTERVALS, "cdeint continuous: holds")
    var named = _node("cde.cdeint", "{\"func\": \"f.prog\", \"adjoint\": true}", True)
    _same(named.holds, SOLVER_HOLDS_INTERVALS, "cdeint adjoint true: holds")
    var taken = _node("cde.cdeint", "{\"func\": \"f.prog\", \"adjoint\": false}", True)
    _same(taken.holds, SOLVER_HOLDS_STEPS, "cdeint adjoint false: holds")
    var stiff = _node("integrate.solve_ivp", "{\"fun\": \"f.prog\", \"method\": \"BDF\"}", True)
    _same(stiff.holds, SOLVER_HOLDS_INTERVALS, "solve_ivp BDF: holds")
    _same(stiff.interior, 0, "solve_ivp BDF: interior")
    var asked = _node("integrate.solve_ivp", "{\"adjoint\": \"continuous\", \"method\": \"RK45\"}", True)
    _same(asked.holds, SOLVER_HOLDS_INTERVALS, "solve_ivp, the continuous adjoint asked: holds")
    # lane w1446 (lanes S11a's and S6a's tasks): a member written as null is not given; a sparse pattern, a preconditioner or M
    # say one large state; the two solves of mechanics keep a state a step, and none with the reversible adjoint
    var unsaid = _node("integrate.solve_ivp", "{\"fun\": \"f.prog\", \"method\": \"Radau\", \"linear\": null, \"mass\": null}", True)
    _same(unsaid.holds, SOLVER_HOLDS_STEPS, "solve_ivp Radau, linear and mass null: holds")
    var spread = _node("integrate.solve_ivp", "{\"fun\": \"f.prog\", \"method\": \"Radau\", \"jac_sparsity\": {\"@sparse\": \"csr\", "
                       + "\"data\": {\"@input\": 1}}}", True)
    _same(spread.holds, SOLVER_HOLDS_INTERVALS, "solve_ivp Radau, a sparse jac_sparsity: holds")
    var dense = _node("integrate.solve_ivp", "{\"fun\": \"f.prog\", \"method\": \"Radau\", \"jac_sparsity\": {\"@input\": 1}}", True)
    _same(dense.holds, SOLVER_HOLDS_STEPS, "solve_ivp Radau, a dense jac_sparsity: holds")
    var eased = _node("integrate.solve_ivp", "{\"fun\": \"f.prog\", \"method\": \"Radau\", \"preconditioner\": \"jacobi\"}", True)
    _same(eased.holds, SOLVER_HOLDS_INTERVALS, "solve_ivp Radau, a preconditioner: holds")
    _same(solver_row("mechanics.solve_hamiltonian").holds, SOLVER_HOLDS_STEPS, "mechanics.solve_hamiltonian")
    _same(solver_row("mechanics.hamiltonian_nn_solve").holds, SOLVER_HOLDS_STEPS, "mechanics.hamiltonian_nn_solve")
    var swung = _node("mechanics.solve_hamiltonian", "{\"hamiltonian\": \"h.prog\", \"adjoint\": \"discrete\"}", True)
    _same(swung.holds, SOLVER_HOLDS_STEPS, "solve_hamiltonian, the discrete adjoint: holds")
    _same(swung.interior, -1, "solve_hamiltonian, the discrete adjoint: interior")
    var undone = _node("mechanics.hamiltonian_nn_solve", "{\"adjoint\": \"reversible\"}", True)
    _same(undone.holds, SOLVER_HOLDS_INTERVALS, "hamiltonian_nn_solve, the reversible adjoint: holds")
    _same(undone.interior, 0, "hamiltonian_nn_solve, the reversible adjoint: interior")
    var least = _node("optimize.minimize", "{\"fun\": \"f.prog\"}", True)
    _same(least.holds, SOLVER_HOLDS_ANSWER, "optimize.minimize: holds")
    _same(least.interior, 0, "optimize.minimize: interior")
    _same(least.keep, 1, "optimize.minimize: keep")
    _same(_node("linalg.solve", "{\"a\": {\"@input\": 0}}", True).holds, SOLVER_NO_ROW, "linalg.solve: no row")
    var few: List[Int] = [1, 0, 0]
    _same(solver_node_of(few, 0, len(few), True).holds, SOLVER_NO_ROW, "words that are no function node")


def run_solver_node_case(which: Int) raises:
    if which == 0:
        _strides()
    elif which == 1:
        _peaks()
    elif which == 2:
        _rows()
    else:
        _nodes()


def test_solver_nodes() raises:
    def one_case(which: Int) raises:
        run_solver_node_case(which)
    check_cases("solver_nodes", SOLVER_NODE_CASES, one_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
