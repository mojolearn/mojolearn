# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The minimum-CVaR functions' entry "mojolearn.portfolio.cvar.v1" (lane new-finance, 2026-12-06): one Python-free
`NativeDescriptorCall` per column for the public functions `portfolio.min_cvar`, `portfolio.cvar_efficient_return`
and `portfolio.cvar_efficient_risk` (PyPortfolioOpt's `EfficientCVaR.min_cvar`, `.efficient_return(target_return)`,
`.efficient_risk(target_cvar)`; core/schema/functions/portfolio_cvar.json describes each).

The entry does what a door would do between UNPACK and the portfolio table: it expands `weight_bounds` into the
per-asset bound blocks, resolves `market_neutral` against `budget`, writes the plan words of operation 3
(portfolio/words.mojo CW_* / CF_*) and runs the table's operation on its column (`portfolio_cvar_host` or
`portfolio_cvar_device`, named at compile time by DEVICE, as covariance/fn_entry.mojo names its transport), then
hands the info row's words to the caller's scalar outputs. The arithmetic is portfolio/cvar_body.mojo's.

THE REQUEST (descriptor layout; every word borrowed until return):
  addresses (PORTFOLIO_CVAR_ADDRESSES): 0 returns (T x n float32, scenario rows), 1 mu (n float32; 0 none), 2
    weight_bounds (float64 words, their count in int 3: 2 = one (lower, upper) pair for every asset, 2n = n pairs,
    asset by asset), 3 A_ub (k x n float32; 0 none), 4 b_ub (k float32; 0 none), 5 the weights out (n float32),
    6 expected_return, 7 cvar, 8 var (float64 each), 9 status_val, 10 iterations (int64 each), 11 budget_residual,
    12 bound_residual, 13 target_residual, 14 linear_residual (float64 each); an output address 0 is not written
  ints (PORTFOLIO_CVAR_INTS): 0 T, 1 n, 2 k (rows of A_ub and the length of b_ub: the schema binds both to one
    symbol), 3 the weight_bounds count, 4 max_iter, 5 market_neutral (0 / 1)
  floats (PORTFOLIO_CVAR_FLOATS): 0 beta, 1 the target (target_return / target_cvar), 2 budget, 3 eps_abs, 4 eps_rel
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from portfolio.words import (
    CW_N, CW_BATCH, CW_METHOD, CW_T, CW_HAS_MU, CW_HAS_TARGET, CW_K, CW_SR, CW_SMU, CW_SLO, CW_SHI, CW_STARGET, CW_SA,
    CW_SB, CW_MAX_ITER, CW_LEN, CF_BETA, CF_BUDGET, CF_EPS_ABS, CF_EPS_REL, CF_LEN, CM_MIN_CVAR, CM_MAX_RETURN,
    CI_STATUS, CI_ITER, CI_RETURN, CI_CVAR, CI_VAR, CI_BUDGET_RES, CI_BOUND_RES, CI_TARGET_RES, CI_LINEAR_RES, CI_LEN,
    portfolio_native_words, PF_OP_CVAR,
)
from portfolio.host.host import portfolio_cvar_host
from portfolio.device import portfolio_cvar_device

comptime PORTFOLIO_CVAR_ABI = "mojolearn.portfolio.cvar.v1"
comptime PORTFOLIO_CVAR_OPERATIONS = "0 min_cvar -;1 cvar_efficient_return target_return;2 cvar_efficient_risk target_cvar"
comptime PORTFOLIO_CVAR_OPERATION_COUNT = 3
comptime PORTFOLIO_CVAR_ADDRESSES = 15
comptime PORTFOLIO_CVAR_INTS = 6
comptime PORTFOLIO_CVAR_FLOATS = 5

comptime CVAR_FN_MIN = 0
comptime CVAR_FN_RETURN = 1
comptime CVAR_FN_RISK = 2

comptime _I = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _put(a: _I, slot: Int, value: Float64):
    if a[slot]:
        _F64P(unsafe_from_address=a[slot])[0] = value


def _put_int(a: _I, slot: Int, value: Int):
    if a[slot]:
        _I64P(unsafe_from_address=a[slot])[0] = Int64(value)


def _operation[DEVICE: Bool](operation: Int, a: _I, p: _I, f: _F64P) raises:
    var T = p[0]
    var n = p[1]
    var k = p[2]
    var nb = p[3]
    var where = String("min_cvar") if operation == CVAR_FN_MIN else (
        String("cvar_efficient_return") if operation == CVAR_FN_RETURN else String("cvar_efficient_risk"))
    if T < 1 or n < 1:
        raise Error("ValueError: " + where + ": returns must hold at least one scenario of at least one asset")
    if (k > 0) != (a[3] != 0) or (k > 0) != (a[4] != 0):
        raise Error("ValueError: " + where + ": A_ub and b_ub are given together, A_ub with b_ub's length rows")
    if operation != CVAR_FN_MIN and a[1] == 0:
        raise Error("ValueError: " + where + ": expected_returns (mu) are required")
    var beta = f[0]
    if not (beta > 0.0 and beta < 1.0):
        raise Error("ValueError: " + where + ": beta must be in (0, 1), got " + String(beta))
    var budget = f[2]
    if p[5] != 0:
        if budget != 1.0:
            raise Error("ValueError: " + where + ": market_neutral=True sets the weights' sum to 0; do not give a "
                        + "budget beside it")
        budget = 0.0
    # weight_bounds: one (lower, upper) pair for every asset, or n pairs asset by asset (PyPortfolioOpt's two forms)
    if nb != 2 and nb != 2 * n:
        raise Error("ValueError: " + where + ": weight_bounds must be one (lower, upper) pair or one pair per asset, "
                    + "got " + String(nb) + " numbers for " + String(n) + " assets")
    var wb = _F64P(unsafe_from_address=a[2])
    var lo = List[Float32](length=n, fill=Float32(0))
    var hi = List[Float32](length=n, fill=Float32(0))
    for j in range(n):  # small-loop(over the assets: the bound blocks, once per call)
        var at = 0 if nb == 2 else 2 * j
        lo[j] = Float32(wb[at])
        hi[j] = Float32(wb[at + 1])
        if wb[at] != wb[at] or wb[at + 1] != wb[at + 1]:
            raise Error("ValueError: " + where + ": a weight bound is NaN")
        if wb[at] > wb[at + 1]:
            raise Error("ValueError: " + where + ": lower bound " + String(wb[at]) + " exceeds the upper bound "
                        + String(wb[at + 1]))
    var target = List[Float32](length=1, fill=Float32(f[1]))
    var w = List[Float32](length=n, fill=Float32(0))
    var info = List[Float32](length=CI_LEN, fill=Float32(0))
    var one = List[Float32](length=1, fill=Float32(0))
    var words = List[Int](length=CW_LEN, fill=0)
    words[CW_N] = n
    words[CW_BATCH] = 1
    words[CW_METHOD] = CM_MAX_RETURN if operation == CVAR_FN_RISK else CM_MIN_CVAR
    words[CW_T] = T
    words[CW_HAS_MU] = 1 if a[1] != 0 else 0
    words[CW_HAS_TARGET] = 0 if operation == CVAR_FN_MIN else 1
    words[CW_K] = k
    words[CW_MAX_ITER] = p[4]
    # every stride: one portfolio (the batch is the table's; a C call is one portfolio)
    words[CW_SR] = 0
    words[CW_SMU] = 0
    words[CW_SLO] = 0
    words[CW_SHI] = 0
    words[CW_STARGET] = 0
    words[CW_SA] = 0
    words[CW_SB] = 0
    var floats = List[Float64](length=CF_LEN, fill=0.0)
    floats[CF_BETA] = beta
    floats[CF_BUDGET] = budget
    floats[CF_EPS_ABS] = f[3]
    floats[CF_EPS_REL] = f[4]
    var live = Int(one.unsafe_ptr())
    var addrs: List[Int] = [a[0], a[1] if a[1] else live, Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()),
                            Int(target.unsafe_ptr()), a[3] if a[3] else live, a[4] if a[4] else live,
                            Int(w.unsafe_ptr()), Int(info.unsafe_ptr())]
    portfolio_native_words(PF_OP_CVAR, addrs, words, floats)
    comptime if DEVICE:
        portfolio_cvar_device(addrs, words, floats)
    else:
        portfolio_cvar_host(addrs, words, floats)
    if a[5]:
        var dst = _F32P(unsafe_from_address=a[5])
        for j in range(n):  # small-loop(over the assets: the weights out)
            dst[j] = w[j]
    _put(a, 6, Float64(info[CI_RETURN]))
    _put(a, 7, Float64(info[CI_CVAR]))
    _put(a, 8, Float64(info[CI_VAR]))
    _put_int(a, 9, Int(info[CI_STATUS]))
    _put_int(a, 10, Int(info[CI_ITER]))
    _put(a, 11, Float64(info[CI_BUDGET_RES]))
    _put(a, 12, Float64(info[CI_BOUND_RES]))
    _put(a, 13, Float64(info[CI_TARGET_RES]))
    _put(a, 14, Float64(info[CI_LINEAR_RES]))
    # the table read these through `addrs`: named after the run (AGENTS.md part 6)
    _ = len(lo)
    _ = len(hi)
    _ = len(target)
    _ = len(one)
    _ = len(w)
    _ = len(info)


def portfolio_cvar_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.portfolio.cvar.v1" on the column DEVICE names (module note)."""
    try:
        if (na != PORTFOLIO_CVAR_ADDRESSES or np != PORTFOLIO_CVAR_INTS or nf != PORTFOLIO_CVAR_FLOATS or not aa
                or not pp or not ff or not result):
            raise Error("RuntimeError: portfolio CVaR entry: the request layout differs")
        if operation < 0 or operation >= PORTFOLIO_CVAR_OPERATION_COUNT:
            raise Error("RuntimeError: portfolio CVaR entry: unknown operation " + String(operation))
        _operation[DEVICE](operation, _I(unsafe_from_address=aa), _I(unsafe_from_address=pp),
                           _F64P(unsafe_from_address=ff))
        _I(unsafe_from_address=result)[] = 0
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
