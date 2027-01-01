# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""njev OF A TRUST-REGION SOLVE WHOSE HESSIAN PRODUCTS STOP BEING EXACT IN ITS MIDDLE (audit w1430 of lane w1418;
src/optimize/trust_body.mojo `exact_now`, `exact_nhev`). Where the replay of an objective that calls the library refuses a
second derivative, the rounds clear the tape's word and the products are differences of two gradients from there on. njev then
takes two gradients for each of THOSE products and none for the exact ones before them. No verify test reaches it (a rule whose
guard fails only at a later iterate has no fixture that is worked by hand), so the rounds are played here: the body is run again
and again on one tape, as optimize/asked_search.mojo runs it, and this file answers what it asks.

THE PROBLEM, BY HAND. f(x) = x^2 / 2 of one variable from x = 3, first and largest radius 1, gtol 1/100, method trust-ncg. Each
iteration takes one product along the gradient (the minimum is no nearer than the radius, so the step is cut to length 1) and one
along the step: 2 products and 1 trial point. x goes 3, 2, 1, 0: three iterations, nfev = 1 + 3 = 4, nhev = 6.
  every product exact            njev = nfev = 4
  every product a difference     njev = 4 + 2 * 6 = 16
  refused in iteration 2         iteration 1's two products were exact and the other four are differences: 4 + 2 * 4 = 12, whether
                                 the refusal meets the iteration's first product or its second (the iteration is made again)

WHAT A FAULT CHANGES: arm w1430-fallback-counts-all (every product of a solve that fell back is counted as two gradients): 16 for
12. Light: a few dozen runs of a body of one variable. Serial: one solve, each run begins where the last one ended."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from optimize.difference_body import DIFF_EXACT, HOW_EXACT
from optimize.linalg_body import PF
from optimize.min_methods_body import opt_method_saved_words
from optimize.trust_body import opt_trust_region, opt_trust_scratch
from optimize.usermodel_objective import OBJ_ASKED
from optimize.words import (
    MIN_TRUST_NCG, MM_SUCCESS, XF_ETA, XF_GTOL, XF_LEN, XF_MAX_RADIUS, XF_RADIUS, XI_ITER, XI_LEN, XI_NFEV, XI_NHEV, XI_NJEV,
    XI_STATUS,
)
from usermodel.arith import int_word, word_int
from usermodel.asked import (
    ASK_PENDING, ASK_RUNNING, ASK_VALUE_GRAD, AS_KIND, AT_ANSWERED, AT_SECOND, ask_pending, ask_pending_row, ask_row_at,
    ask_run_begins, ask_state_words, ask_tape_begin,
)
from usermodel.asked_vector import ASK_SECOND
from usermodel.words import UH_WORDS

comptime _N = 1
#: the answer's words of a row: a value and a gradient, or a product and a value
comptime _ANSWER = 2
comptime _ROWS = 16
#: the most runs of the body: 3 iterations of at most 5 evaluations, each asked once more after a refusal, and the first point
comptime _RUNS = 64


struct _Count(Copyable, Movable):
    """What a solve answered: its end, its counters, its x and the exact products this file answered."""
    var status: Int
    var iterations: Int
    var nfev: Int
    var njev: Int
    var nhev: Int
    var x: Float32
    var answered: Int

    def __init__(out self):
        self.status = -1
        self.iterations = -1
        self.nfev = -1
        self.njev = -1
        self.nhev = -1
        self.x = Float32(0)
        self.answered = 0


def _solve(refused_at: Int) raises -> _Count:
    """The solve of the module's note, its rounds played: the exact product number `refused_at` (from 0) is refused, and no
    product is exact from there on; -1: none is refused."""
    var tape = ask_tape_begin(_N, 1, _ANSWER, _ROWS, True)
    var state = List[Float32](length=ask_state_words(_N, opt_method_saved_words(_N, True)), fill=Float32(0))
    var settings = List[Float32](length=XF_LEN, fill=Float32(0))
    settings[XF_GTOL] = Float32(0.01)
    settings[XF_RADIUS] = Float32(1)
    settings[XF_MAX_RADIUS] = Float32(1)
    settings[XF_ETA] = Float32(0.15)
    var scratch = List[Float32](length=opt_trust_scratch(_N, 1), fill=Float32(0))
    var x = List[Float32](length=_N, fill=Float32(0))
    var jac = List[Float32](length=_N, fill=Float32(0))
    var hess = List[Float32](length=_N * _N, fill=Float32(0))
    var info = List[Float32](length=XI_LEN, fill=Float32(0))
    var tape_at = PF(unsafe_from_address=Int(tape.unsafe_ptr()))
    var state_at = PF(unsafe_from_address=Int(state.unsafe_ptr()))
    var settings_at = PF(unsafe_from_address=Int(settings.unsafe_ptr()))
    var scratch_at = PF(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var x_at = PF(unsafe_from_address=Int(x.unsafe_ptr()))
    var jac_at = PF(unsafe_from_address=Int(jac.unsafe_ptr()))
    var hess_at = PF(unsafe_from_address=Int(hess.unsafe_ptr()))
    var info_at = PF(unsafe_from_address=Int(info.unsafe_ptr()))
    var found = _Count()
    var ended = False
    for _ in range(_RUNS):  # small-loop(the rounds of one solve, in their order)
        x[0] = Float32(3)
        ask_run_begins(state_at)
        opt_trust_region[MIN_TRUST_NCG, HOW_EXACT, True](
            x_at, _N, OBJ_ASKED, tape_at, state_at, 1, Float32(0), 20, 20, True, settings_at, scratch_at, jac_at, hess_at,
            info_at, DIFF_EXACT, settings_at)
        var said = ask_pending(state_at)
        if said != ASK_PENDING:
            require(said == ASK_RUNNING, "a run asked another point than the run before it")
            ended = True
            break
        var row = ask_row_at(_N, _ANSWER, ask_pending_row(state_at))
        var point = tape[row + 1]
        var direction = tape[row + 2]
        var kind = word_int(state[AS_KIND])
        if kind == ASK_SECOND:
            if found.answered == refused_at:
                # what optimize/asked_search.mojo `_no_second` writes: no product is exact from here on, and this iteration's
                # rows are spent
                tape[UH_WORDS + AT_SECOND] = int_word(0)
                tape[UH_WORDS + AT_ANSWERED] = int_word(0)
                continue
            found.answered += 1
            tape[row + 3] = direction  # (the second derivative is 1)
            tape[row + 4] = Float32(0.5) * point * point
        else:
            require(kind == ASK_VALUE_GRAD, "the method asks a value with its gradient, or a product")
            tape[row + 3] = Float32(0.5) * point * point
            tape[row + 4] = point
    require(ended, "the solve ends within its rounds")
    found.status = Int(info[XI_STATUS])
    found.iterations = Int(info[XI_ITER])
    found.nfev = Int(info[XI_NFEV])
    found.njev = Int(info[XI_NJEV])
    found.nhev = Int(info[XI_NHEV])
    found.x = x[0]
    # (every list an address was read from is named behind the last run)
    _ = len(tape) + len(state) + len(settings) + len(scratch) + len(x) + len(jac) + len(hess) + len(info)
    return found^


def _require_path(got: _Count, where: String) raises:
    """What does not depend on how a product was taken: three steps of length 1, six products, four values."""
    require(got.status == MM_SUCCESS, where + ": the solve ends in success, got status " + String(got.status))
    require(got.iterations == 3, where + ": 3 iterations, got " + String(got.iterations))
    require(got.nfev == 4, where + ": nfev is 4, got " + String(got.nfev))
    require(got.nhev == 6, where + ": nhev is 6, got " + String(got.nhev))
    require(got.x < Float32(0.01) and got.x > Float32(-0.01), where + ": the minimum is 0, got " + String(got.x))


def test_exact_products_are_no_gradients() raises:
    var got = _solve(-1)
    _require_path(got, "every product exact")
    require(got.answered == 6, "six exact products were answered, got " + String(got.answered))
    require(got.njev == 4, "every product exact: njev is nfev, 4, got " + String(got.njev))


def test_a_refusal_at_the_start_differences_every_product() raises:
    var got = _solve(0)
    _require_path(got, "refused at once")
    require(got.njev == 16, "every product a difference: njev is 4 + 2 * 6 = 16, got " + String(got.njev))


def test_a_refusal_in_the_middle_counts_the_products_behind_it_alone() raises:
    for refused_at in range(2, 4):  # small-loop(iteration 2's first product, then its second)
        var got = _solve(refused_at)
        var where = String("refused at product ") + String(refused_at)
        _require_path(got, where)
        require(got.njev == 12, where + ": iteration 1's two products were exact: njev is 4 + 2 * 4 = 12, got "
                + String(got.njev))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
