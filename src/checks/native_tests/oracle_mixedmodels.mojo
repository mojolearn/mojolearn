# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GEE, MixedLM and MixedGLM against their pinned fixtures (lane oracle-G4b, 2026-12-04).

checks/oracle_fixtures/mixedmodels/ holds one file per estimator (written once, offline, by tools/oracle/gen_mixed.py;
each file names its reference and version: statsmodels for GEE and MixedLM, a float64 transcription of the
documented Laplace objective for MixedGLM, whose reference lme4 is not in the environment). Each case runs through
the host image's typed operations table (mixedmodels/host/native.mojo `mixedmodels_native_operation`, the RUN the
public door hands its words to) with the door's defaults: GEE from zero coefficients, ddof_scale = the number of
coefficients, update_dep, scaling 1, no time / offset / exposure (the rows are in time order within each group);
MixedLM and MixedGLM with maxiter 1000, xatol 1e-6, fatol 1e-8 and a column of ones as the random design when the
fixture gives none. The derived outputs are the door's: bse = sqrt(diag(cov)), MixedLM llf = -objective / 2,
MixedGLM llf = -objective / 2 - sum log y!. The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_mixedmodels.mojo
"""
from std.math import sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from mixedmodels.plan import (
    MM_NATIVE_OP_GEE_FIT, MM_NATIVE_OP_LMM_FIT, MM_NATIVE_OP_GLMM_FIT, GA_LEN, GW_LEN, GA_Y, GA_X, GA_OFF, GA_CODES,
    GA_TIME, GA_BETA0, GA_PARAMS, GA_ROBUST, GA_NAIVE, GA_MU, GA_RESID, GA_SCALARS, GA_COUNTS, GA_EXPOSURE, GW_N,
    GW_P, GW_GROUPS, GW_FAMILY, GW_COV, GW_UPDATE_DEP, GW_MAXITER, GW_DDOF, GW_HAS_TIME, GW_HAS_OFFSET,
    GW_HAS_EXPOSURE, GW_START, GW_DEP_EVERY, LA_LEN, LW_LEN, LA_Y, LA_X, LA_Z, LA_CODES, LA_FE, LA_COV, LA_COV_RE, LA_RE, LA_FITTED,
    LA_RESID, LA_THETA, LA_SCALARS, LA_COUNTS, LW_N, LW_P, LW_Q, LW_GROUPS, LW_REML, LW_MAXITER, GLW_FAMILY,
)
from mixedmodels.host.native import mixedmodels_native_operation

#: GEE, MixedGLM, MixedLM
comptime MIXEDMODELS_ORACLE_FILES = 3
#: the public fit's defaults (bindings/mojolearn/mixedmodels.py MixedLM.fit / MixedGLM.fit)
comptime _MM_MAXITER = 1000
comptime _MM_XATOL = 1e-6
comptime _MM_FATOL = 1e-8


def _codes(c: OracleCase, slot: Int, n: Int, mut groups: Int) raises -> List[Int32]:
    """The fixture's integer group labels (0 .. groups - 1, float64 words) as the door's int32 codes."""
    var out = List[Int32](length=n, fill=Int32(0))
    groups = 0
    for i in range(n):  # driver-loop: over the rows' labels (admission of the fixture's words)
        var v = Int(c.ins[slot].wide[i])
        out[i] = Int32(v)
        if v + 1 > groups:
            groups = v + 1
    return out^


def _sqrt_diag(cov: List[Float64], p: Int) -> List[Float64]:
    var out = List[Float64](length=p, fill=0.0)
    for k in range(p):  # small-loop(coefficients)
        out[k] = sqrt(cov[k * p + k])
    return out^


def _gee(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("ROWS", 1)
    var p = c.word("COLS", 1)
    var groups = 0
    var codes = _codes(c, 2, n, groups)
    var y = c.ins[0].wide.copy()
    var x = c.ins[1].wide.copy()
    var dummy: List[Float64] = [0.0]
    var beta0 = List[Float64](length=p, fill=0.0)
    var params = List[Float64](length=p, fill=0.0)
    var robust = List[Float64](length=p * p, fill=0.0)
    var naive = List[Float64](length=p * p, fill=0.0)
    var mu = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var scalars = List[Float64](length=3, fill=0.0)
    var counts = List[Int](length=2, fill=0)
    var a = List[Int](length=GA_LEN, fill=0)
    a[GA_Y] = Int(y.unsafe_ptr())
    a[GA_X] = Int(x.unsafe_ptr())
    a[GA_OFF] = Int(dummy.unsafe_ptr())
    a[GA_CODES] = Int(codes.unsafe_ptr())
    a[GA_TIME] = Int(dummy.unsafe_ptr())
    a[GA_BETA0] = Int(beta0.unsafe_ptr())
    a[GA_PARAMS] = Int(params.unsafe_ptr())
    a[GA_ROBUST] = Int(robust.unsafe_ptr())
    a[GA_NAIVE] = Int(naive.unsafe_ptr())
    a[GA_MU] = Int(mu.unsafe_ptr())
    a[GA_RESID] = Int(resid.unsafe_ptr())
    a[GA_SCALARS] = Int(scalars.unsafe_ptr())
    a[GA_COUNTS] = Int(counts.unsafe_ptr())
    a[GA_EXPOSURE] = Int(dummy.unsafe_ptr())
    var w = List[Int](length=GW_LEN, fill=0)
    w[GW_N] = n
    w[GW_P] = p
    w[GW_GROUPS] = groups
    w[GW_FAMILY] = c.word("FAMILY", 0)
    w[GW_COV] = c.word("COV", 0)
    w[GW_UPDATE_DEP] = 1
    w[GW_MAXITER] = c.word("MAXITER", 60)
    w[GW_DDOF] = p
    w[GW_HAS_TIME] = 0
    w[GW_HAS_OFFSET] = 0
    w[GW_HAS_EXPOSURE] = 0
    w[GW_START] = 1 if w[GW_FAMILY] != 0 else 0  # as the member asks it without start_params
    w[GW_DEP_EVERY] = 1
    var f: List[Float64] = [c.real("CTOL", 1e-6), 1.0]
    _ = mixedmodels_native_operation(MM_NATIVE_OP_GEE_FIT, a, w, f)
    # every buffer the addresses name stays alive through the call above
    _ = len(y) + len(x) + len(dummy) + len(codes) + len(beta0) + len(mu) + len(resid) + len(counts)
    var out = List[List[Float64]]()
    out.append(params.copy())
    out.append(_sqrt_diag(robust, p))
    out.append(naive.copy())
    var scale: List[Float64] = [scalars[0]]
    out.append(scale^)
    var alpha: List[Float64] = [scalars[1]]
    out.append(alpha^)
    return out^


def _mixed(c: OracleCase, glm: Bool) raises -> List[List[Float64]]:
    """MixedLM (glm False) or MixedGLM (glm True): the LMM_FIT / GLMM_FIT layouts are the same."""
    var n = c.word("ROWS", 1)
    var p = c.word("COLS", 1)
    var q = c.word("RE_COLS", 1)
    var groups = 0
    var codes = _codes(c, 2, n, groups)
    var y = c.ins[0].wide.copy()
    var x = c.ins[1].wide.copy()
    var z = List[Float64](length=n, fill=1.0)  # the door's random intercept when exog_re is None
    if len(c.ins) > 3:
        z = c.ins[3].wide.copy()
    require(len(z) == n * q, c.label() + ": the random design has " + String(len(z)) + " words")
    var fe = List[Float64](length=p, fill=0.0)
    # MixedLM: the covariance of the packed parameters, the fixed effects first; MixedGLM: the fixed effects' alone
    var packed = p if glm else p + (q * (q + 1)) // 2
    var cov = List[Float64](length=packed * packed, fill=0.0)
    var cov_re = List[Float64](length=q * q, fill=0.0)
    var re = List[Float64](length=groups * q, fill=0.0)
    var fitted = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var theta = List[Float64](length=(q * (q + 1)) // 2, fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    var counts = List[Int](length=3, fill=0)
    var a = List[Int](length=LA_LEN, fill=0)
    a[LA_Y] = Int(y.unsafe_ptr())
    a[LA_X] = Int(x.unsafe_ptr())
    a[LA_Z] = Int(z.unsafe_ptr())
    a[LA_CODES] = Int(codes.unsafe_ptr())
    a[LA_FE] = Int(fe.unsafe_ptr())
    a[LA_COV] = Int(cov.unsafe_ptr())
    a[LA_COV_RE] = Int(cov_re.unsafe_ptr())
    a[LA_RE] = Int(re.unsafe_ptr())
    a[LA_FITTED] = Int(fitted.unsafe_ptr())
    a[LA_RESID] = Int(resid.unsafe_ptr())
    a[LA_THETA] = Int(theta.unsafe_ptr())
    a[LA_SCALARS] = Int(scalars.unsafe_ptr())
    a[LA_COUNTS] = Int(counts.unsafe_ptr())
    var w = List[Int](length=LW_LEN, fill=0)
    w[LW_N] = n
    w[LW_P] = p
    w[LW_Q] = q
    w[LW_GROUPS] = groups
    if glm:
        w[GLW_FAMILY] = c.word("FAMILY", 1)
    else:
        w[LW_REML] = c.word("REML", 1)
    w[LW_MAXITER] = _MM_MAXITER
    var f: List[Float64] = [_MM_XATOL, _MM_FATOL]
    _ = mixedmodels_native_operation(MM_NATIVE_OP_GLMM_FIT if glm else MM_NATIVE_OP_LMM_FIT, a, w, f)
    # every buffer the addresses name stays alive through the call above
    _ = len(y) + len(x) + len(z) + len(codes) + len(re) + len(fitted) + len(resid) + len(theta) + len(counts)
    var out = List[List[Float64]]()
    out.append(fe.copy())
    out.append(cov_re.copy())
    if glm:
        var llf: List[Float64] = [-0.5 * scalars[0] - scalars[1]]
        out.append(llf^)
        return out^
    var scale: List[Float64] = [scalars[0]]
    out.append(scale^)
    var bse = _sqrt_diag(cov, packed)
    bse.resize(p, 0.0)
    out.append(bse^)
    var llf: List[Float64] = [-0.5 * scalars[1]]
    out.append(llf^)
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "GEE_FIT":
        return _gee(c)
    if c.op == "MIXEDLM_FIT":
        return _mixed(c, False)
    if c.op == "MIXEDGLM_FIT":
        return _mixed(c, True)
    raise Error("unknown mixed-models operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _mixed_file(unit: Int) raises:
    var paths = oracle_index("mixedmodels")
    var fx = oracle_read(paths[unit], "mixedmodels")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one estimator's cases (each one fit)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_mixedmodels_oracle() raises:
    var n = len(oracle_index("mixedmodels"))
    require(n == MIXEDMODELS_ORACLE_FILES, "src/checks/oracle_fixtures/mixedmodels/INDEX lists " + String(n)
            + " files, expected " + String(MIXEDMODELS_ORACLE_FILES))
    check_cases("mixedmodels oracle", n, _mixed_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
