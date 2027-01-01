# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The minimum-CVaR functions' entry "mojolearn.portfolio.cvar.v1" (lane new-finance, 2026-12-06; the frontier and
the convergence refusal: audit-new-finance): one Python-free `NativeDescriptorCall` per column for the public
functions `portfolio.min_cvar`, `portfolio.cvar_efficient_return`, `portfolio.cvar_efficient_risk` (PyPortfolioOpt's
`EfficientCVaR.min_cvar`, `.efficient_return(target_return)`, `.efficient_risk(target_cvar)`) and
`portfolio.cvar_efficient_frontier` (efficient_return at each of m target returns, in ONE batch;
core/schema/functions/portfolio_cvar.json describes each).

The entry does what a door would do between UNPACK and the portfolio table: it expands `weight_bounds` into the
per-asset bound blocks, resolves `market_neutral` against `budget`, writes the plan words of operation 3
(portfolio/words.mojo CW_* / CF_*) and runs the table's operation on its column (`portfolio_cvar_host` or
`portfolio_cvar_device`, named at compile time by DEVICE, as covariance/fn_entry.mojo names its transport), then
hands the info rows' words to the caller's outputs. The arithmetic is portfolio/cvar_body.mojo's.

THE FRONTIER IS ONE BATCH (audit-new-finance; AGENTS.md hard rule: no serial loop over independent units): its m
portfolios share the scenarios, mu, bounds and linear rows (stride 0) and differ in the target (stride 1), so the
table runs them as one batch: across the host's cores (`portfolio_cvar_host`'s tasks), one device thread each, or, for
programs above the cost rule, one after another with every device thread on each (portfolio/device.mojo).

NO APPROXIMATE PORTFOLIO (audit-new-finance): PDLP proves nothing about infeasibility; a program that does not meet
its termination test within max_iter iterations (an unreachable target, too few iterations, too tight a tolerance)
is REFUSED in words naming the portfolio, never returned as an approximate answer. `status_val` of a returned
portfolio is therefore always 1 (PS_SOLVED); it is kept as an output for the result object's shape.

THE REQUEST (descriptor layout; every word borrowed until return):
  addresses (PORTFOLIO_CVAR_ADDRESSES): 0 returns (T x n float32, scenario rows), 1 mu (n float32; 0 none), 2
    weight_bounds (float64 words, their count in int 3: 2 = one (lower, upper) pair for every asset, 2n = n pairs,
    asset by asset), 3 A_ub (k x n float32; 0 none), 4 b_ub (k float32; 0 none), 5 the weights out (m x n float32),
    6 expected_return, 7 cvar, 8 var (m float64 each), 9 status_val, 10 iterations (m int64 each), 11
    budget_residual, 12 bound_residual, 13 target_residual, 14 linear_residual (m float64 each), 15 the frontier's
    target returns (m float32; operation 3 only); an output address 0 is not written. m is 1 for operations 0-2.
  ints (PORTFOLIO_CVAR_INTS): 0 T, 1 n, 2 k (rows of A_ub and the length of b_ub: the schema binds both to one
    symbol), 3 the weight_bounds count, 4 max_iter, 5 market_neutral (0 / 1), 6 m (operation 3: the targets),
    7 .. 11 the dtype words of returns, mu, A_ub, b_ub and the target returns: with core/device_write.mojo's device bit
    the array is read where it lies on the device (audit w913c, lane w923), and the weights are answered there, a field of
    the RESULT this entry then mints, unless the caller gave them a place (address 5); the scalars are the host's
  floats (PORTFOLIO_CVAR_FLOATS): 0 beta, 1 the target (target_return / target_cvar; operations 1 and 2), 2 budget,
    3 eps_abs, 4 eps_rel
"""
from std.memory import unsafe_memcpy
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_f5_shared import f5_mint
from core.member_dtypes import MEMBER_F32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from portfolio.words import (
    CW_N, CW_BATCH, CW_METHOD, CW_T, CW_HAS_MU, CW_HAS_TARGET, CW_K, CW_SR, CW_SMU, CW_SLO, CW_SHI, CW_STARGET, CW_SA,
    CW_SB, CW_MAX_ITER, CW_LENT, CW_LEN, CF_BETA, CF_BUDGET, CF_EPS_ABS, CF_EPS_REL, CF_LEN, CM_MIN_CVAR, CM_MAX_RETURN,
    CI_STATUS, CI_ITER, CI_RETURN, CI_CVAR, CI_VAR, CI_BUDGET_RES, CI_BOUND_RES, CI_TARGET_RES, CI_LINEAR_RES, CI_LEN,
    PS_SOLVED, portfolio_native_words, PF_OP_CVAR,
)
from portfolio.host.host import portfolio_cvar_host
from portfolio.device import portfolio_cvar_device

comptime PORTFOLIO_CVAR_ABI = "mojolearn.portfolio.cvar.v1"
comptime PORTFOLIO_CVAR_OPERATIONS = "0 min_cvar -;1 cvar_efficient_return target_return;2 cvar_efficient_risk target_cvar;3 cvar_efficient_frontier target_returns"
comptime PORTFOLIO_CVAR_OPERATION_COUNT = 4
comptime PORTFOLIO_CVAR_ADDRESSES = 16
comptime PORTFOLIO_CVAR_INTS = 12
comptime PORTFOLIO_CVAR_FLOATS = 5

comptime CVAR_FN_MIN = 0
comptime CVAR_FN_RETURN = 1
comptime CVAR_FN_RISK = 2
comptime CVAR_FN_FRONTIER = 3

comptime _I = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _put(a: _I, slot: Int, b: Int, value: Float64):
    if a[unsafe_offset=slot]:
        _F64P(unsafe_from_address=a[unsafe_offset=slot])[unsafe_offset=b] = value


def _put_int(a: _I, slot: Int, b: Int, value: Int):
    if a[unsafe_offset=slot]:
        _I64P(unsafe_from_address=a[unsafe_offset=slot])[unsafe_offset=b] = Int64(value)


def _name(operation: Int) -> String:
    if operation == CVAR_FN_MIN:
        return String("min_cvar")
    if operation == CVAR_FN_RETURN:
        return String("cvar_efficient_return")
    if operation == CVAR_FN_RISK:
        return String("cvar_efficient_risk")
    return String("cvar_efficient_frontier")


def _operation[DEVICE: Bool](operation: Int, a: _I, p: _I, f: _F64P, result: Int) raises:
    var T = p[unsafe_offset=0]
    var n = p[unsafe_offset=1]
    var k = p[unsafe_offset=2]
    var nb = p[unsafe_offset=3]
    var where = _name(operation)
    var frontier = operation == CVAR_FN_FRONTIER
    var m = p[unsafe_offset=6] if frontier else 1
    if T < 1 or n < 1:
        raise Error("ValueError: " + where + ": returns must hold at least one scenario of at least one asset")
    if frontier and (m < 1 or a[unsafe_offset=15] == 0):
        raise Error("ValueError: " + where + ": target_returns must hold at least one target return")
    if (k > 0) != (a[unsafe_offset=3] != 0) or (k > 0) != (a[unsafe_offset=4] != 0):
        raise Error("ValueError: " + where + ": A_ub and b_ub are given together, A_ub with b_ub's length rows")
    if operation != CVAR_FN_MIN and a[unsafe_offset=1] == 0:
        raise Error("ValueError: " + where + ": expected_returns (mu) are required")
    var beta = f[unsafe_offset=0]
    if not (beta > 0.0 and beta < 1.0):
        raise Error("ValueError: " + where + ": beta must be in (0, 1), got " + String(beta))
    var budget = f[unsafe_offset=2]
    if p[unsafe_offset=5] != 0:
        if budget != 1.0:
            raise Error("ValueError: " + where + ": market_neutral=True sets the weights' sum to 0; do not give a "
                        + "budget beside it")
        budget = 0.0
    # weight_bounds: one (lower, upper) pair for every asset, or n pairs asset by asset (PyPortfolioOpt's two forms)
    if nb != 2 and nb != 2 * n:
        raise Error("ValueError: " + where + ": weight_bounds must be one (lower, upper) pair or one pair per asset, "
                    + "got " + String(nb) + " numbers for " + String(n) + " assets")
    var wb = _F64P(unsafe_from_address=a[unsafe_offset=2])
    var lo = List[Float32](length=n, fill=Float32(0))
    var hi = List[Float32](length=n, fill=Float32(0))
    for j in range(n):  # small-loop(over the assets: the bound blocks, once per call)
        var at = 0 if nb == 2 else 2 * j
        lo[j] = Float32(wb[unsafe_offset=at])
        hi[j] = Float32(wb[unsafe_offset=at + 1])
        if wb[unsafe_offset=at] != wb[unsafe_offset=at] or wb[unsafe_offset=at + 1] != wb[unsafe_offset=at + 1]:
            raise Error("ValueError: " + where + ": a weight bound is NaN")
        if wb[unsafe_offset=at] > wb[unsafe_offset=at + 1]:
            raise Error("ValueError: " + where + ": lower bound " + String(wb[unsafe_offset=at]) + " exceeds the upper bound "
                        + String(wb[unsafe_offset=at + 1]))
    var target = List[Float32](length=1, fill=Float32(f[unsafe_offset=1]))
    # the table's addresses 0, 1, 5, 6 and 4 (portfolio/words.mojo CW_LENT)
    var lent = ((1 if on_device(p[unsafe_offset=7]) else 0) | (1 << 1 if on_device(p[unsafe_offset=8]) else 0)
                | (1 << 5 if on_device(p[unsafe_offset=9]) else 0) | (1 << 6 if on_device(p[unsafe_offset=10]) else 0)
                | (1 << 4 if frontier and on_device(p[unsafe_offset=11]) else 0))
    # an array lent on the device and no destination of the caller's: the weights stay there (its address 7)
    var there = LentAnswers(lent != 0 and a[unsafe_offset=5] == 0)
    var w = List[Float32](length=1 if there.there else m * n, fill=Float32(0))
    var w_at = there.alloc(4 * m * n) if there.there else Int(w.unsafe_ptr())
    if there.there:
        lent |= 1 << 7
    var info = List[Float32](length=m * CI_LEN, fill=Float32(0))
    var one = List[Float32](length=1, fill=Float32(0))
    var words = List[Int](length=CW_LEN, fill=0)
    words[CW_N] = n
    words[CW_BATCH] = m
    words[CW_METHOD] = CM_MAX_RETURN if operation == CVAR_FN_RISK else CM_MIN_CVAR
    words[CW_T] = T
    words[CW_HAS_MU] = 1 if a[unsafe_offset=1] != 0 else 0
    words[CW_HAS_TARGET] = 0 if operation == CVAR_FN_MIN else 1
    words[CW_K] = k
    words[CW_MAX_ITER] = p[unsafe_offset=4]
    # every stride 0 (the scenarios, mu, bounds and linear rows are shared by the batch) except the frontier's
    # targets (stride 1: portfolio b reads target b)
    words[CW_SR] = 0
    words[CW_SMU] = 0
    words[CW_SLO] = 0
    words[CW_SHI] = 0
    words[CW_STARGET] = 1 if frontier else 0
    words[CW_SA] = 0
    words[CW_SB] = 0
    words[CW_LENT] = lent
    var floats = List[Float64](length=CF_LEN, fill=0.0)
    floats[CF_BETA] = beta
    floats[CF_BUDGET] = budget
    floats[CF_EPS_ABS] = f[unsafe_offset=3]
    floats[CF_EPS_REL] = f[unsafe_offset=4]
    var live = Int(one.unsafe_ptr())
    var targets = a[unsafe_offset=15] if frontier else Int(target.unsafe_ptr())
    var addrs: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1] if a[unsafe_offset=1] else live, Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()),
                            targets, a[unsafe_offset=3] if a[unsafe_offset=3] else live, a[unsafe_offset=4] if a[unsafe_offset=4] else live,
                            w_at, Int(info.unsafe_ptr())]
    portfolio_native_words(PF_OP_CVAR, addrs, words, floats)
    comptime if DEVICE:
        portfolio_cvar_device(addrs, words, floats)
    else:
        portfolio_cvar_host(addrs, words, floats)
    # no approximate portfolio: every portfolio of the batch met PDLP's termination test, or the call is refused
    for b in range(m):  # small-loop(over the batch's portfolios: their status words, once per call)
        if Int(info[b * CI_LEN + CI_STATUS]) != PS_SOLVED:
            var which = String("") if not frontier else (" (target_returns[" + String(b) + "])")
            raise Error("ValueError: " + where + ": the solver did not reach its tolerances (eps_abs=" + String(f[unsafe_offset=3])
                        + ", eps_rel=" + String(f[unsafe_offset=4]) + ") within max_iter=" + String(p[unsafe_offset=4]) + " iterations" + which
                        + ": the constraints may be infeasible (a target the bounds and budget cannot reach), or "
                        + "raise max_iter; no approximate portfolio is returned")
    if a[unsafe_offset=5]:
        # care-functions: one block copy of the batch's weights (was an element loop over m * n words with a bounds-
        # checked list read each)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=a[unsafe_offset=5]), src=_F32P(unsafe_from_address=Int(w.unsafe_ptr())),
                      count=m * n)
    for b in range(m):  # small-loop(over the batch's info rows: the scalar outputs)
        var row = b * CI_LEN
        _put(a, 6, b, Float64(info[row + CI_RETURN]))
        _put(a, 7, b, Float64(info[row + CI_CVAR]))
        _put(a, 8, b, Float64(info[row + CI_VAR]))
        _put_int(a, 9, b, Int(info[row + CI_STATUS]))
        _put_int(a, 10, b, Int(info[row + CI_ITER]))
        _put(a, 11, b, Float64(info[row + CI_BUDGET_RES]))
        _put(a, 12, b, Float64(info[row + CI_BOUND_RES]))
        _put(a, 13, b, Float64(info[row + CI_TARGET_RES]))
        _put(a, 14, b, Float64(info[row + CI_LINEAR_RES]))
    # the table read these through `addrs`: named after the run (AGENTS.md part 6)
    _ = len(lo)
    _ = len(hi)
    _ = len(target)
    _ = len(one)
    _ = len(w)
    _ = len(info)
    if there.there:
        var shape: List[Int] = [n]
        if frontier:
            shape = [m, n]
        var fields = List[ResultArray]()
        fields.append(there.field(0, String("weights"), MEMBER_F32, shape))
        f5_mint(fields^, result)


def portfolio_cvar_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.portfolio.cvar.v1" on the column DEVICE names (module note)."""
    try:
        if (na != PORTFOLIO_CVAR_ADDRESSES or np != PORTFOLIO_CVAR_INTS or nf != PORTFOLIO_CVAR_FLOATS or not aa
                or not pp or not ff or not result):
            raise Error("RuntimeError: portfolio CVaR entry: the request layout differs")
        if operation < 0 or operation >= PORTFOLIO_CVAR_OPERATION_COUNT:
            raise Error("RuntimeError: portfolio CVaR entry: unknown operation " + String(operation))
        _I(unsafe_from_address=result)[] = 0
        _operation[DEVICE](operation, _I(unsafe_from_address=aa), _I(unsafe_from_address=pp),
                           _F64P(unsafe_from_address=ff), result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
