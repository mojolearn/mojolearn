# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The preprocessing family against its pinned reference fixtures (lane oracle-G5, 2026-12-04).

`rankdata`, `f_classif`, `chi2`, `f_regression`, `r_regression`, `MinMaxScaler`, `StandardScaler`, `RobustScaler`,
`MaxAbsScaler`, `Normalizer`, `Binarizer`, `PolynomialFeatures`, `QuantileTransformer`, `PowerTransformer` and
`SimpleImputer`, `ks_2samp`, `population_stability_index` and `characteristic_stability_index` each have one file under checks/oracle_fixtures/prep/ (written once, offline, by
tools/oracle/gen_prep.py from scikit-learn 1.9.1 and SciPy 1.18.1; the file names the reference and its version; the
family's words are in its docstring). Each case runs the native entry the public door hands the admitted words to:

    rankdata                 bindings/prep_rankdata_run.mojo `rankdata_stages` (the door
                             bindings/prep_rankdata_native_door.mojo), nan_policy 'raise' refused from the ranked
                             count word as the door does
    f_classif, chi2          bindings/prep_encode_select_run.mojo `score_classif_stage` (the door's
                             `_scores_classif`), chi2's non-negative refusal from its one count word
    f_regression, r_regression  `score_pearson_stage` (the door's `_pearson`)
    ks_2samp                 the scorecard table's SC_OP_KS through the host table entry (the door
                             bindings/prep_scorecard_native_door.mojo `_ks_2samp`)
    the stability indices    the scorecard table's SC_OP_PSI (the door's `_stability`); with given edges
                             against the closed form, and the invariant PSI(x, x) = 0 for the quantile and uniform
                             edges the body takes from the sample
    the classes              their members on the host column's x_prep transport (x_prep/prep_member.mojo
                             `prep_member_v2`, preprocessing/scaler_member.mojo `scaler_member_v2`, through
                             checks/native_tests/py2mojo_host_members.mojo `HostMember`): the members run the doors'
                             own programs and kernels with the parameter words the public UNPACK writes

The score programs run twice per case, on the identical image's blocked family bits and on the plain stages (the two
routes the door picks between by the image), against the one expectation. The files are independent units across the
host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_prep.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from checks.native_tests.prep_enc_host import enc_host_run
from checks.native_tests.py2mojo_host_members import HostMember, MEMBER_PREP, MEMBER_SCALER, host_idn_fam
from core.abi.abi_core import MEMBER_OP_INVERSE_TRANSFORM
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_rankdata_run import rankdata_stages, RD_PROPAGATE, RD_OMIT, RD_RAISE
from x_prep.prep_encode_select_run import ScoreClassif, ScorePearson, score_classif_stage, score_pearson_stage
from x_prep.sc_prep import SP_RD_AVERAGE, SP_RD_MIN, SP_RD_MAX, SP_RD_DENSE, SP_RD_ORDINAL
from x_prep.blocked import IDN_STATS_BLOCKED, IDN_CLASS_ONEPASS
from x_prep.select_blocked import IDN_SELECT_BLOCKED
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_prep.scorecard_table import SC_OP_KS, SC_OP_PSI
from x_prep.host.scorecard_host import scorecard_ops_host_v1
from x_prep.scorecard import (
    SC_KS_OI, SC_KS_OF, SC_PSI_QUANTILE, SC_PSI_UNIFORM, SC_PSI_GIVEN, sc_psi_oi_stride, sc_psi_of_stride,
)

#: One file per public name of the family.
comptime PREP_ORACLE_FILES = 18
#: The doors' refusals (bindings/prep_rankdata_native_door.mojo, bindings/prep_encode_native_door.mojo).
comptime _NAN_REFUSAL = "ValueError: The input contains nan values"
comptime _CHI2_REFUSAL = "mojolearn: Input X must be non-negative."


def _words(arena: List[Float32], at: Int, count: Int) -> List[Float64]:
    var out = List[Float64](length=count, fill=0.0)
    for i in range(count):  # driver-loop: over one output block's words (a widening copy)
        out[i] = Float64(arena[at + i])
    return out^


def _rd_method(w: Int) raises -> Int:
    if w == 0:
        return SP_RD_AVERAGE
    if w == 1:
        return SP_RD_MIN
    if w == 2:
        return SP_RD_MAX
    if w == 3:
        return SP_RD_DENSE
    if w == 4:
        return SP_RD_ORDINAL
    raise Error("unknown METHOD word " + String(w))


def _rd_policy(w: Int) raises -> Int:
    if w == 0:
        return RD_PROPAGATE
    if w == 1:
        return RD_OMIT
    if w == 2:
        return RD_RAISE
    raise Error("unknown POLICY word " + String(w))


def _rankdata(c: OracleCase) raises -> List[List[Float64]]:
    """rankdata (the door's `prep_rankdata_call` RUN)."""
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var total = rows * cols
    var owners = List[List[Float32]]()
    owners.append(c.ins[0].words.copy())
    var prog = EncProgram(True)
    var xo = enc_input(prog, total, 0)
    var plan = rankdata_stages(prog, xo, rows, cols, c.word("BY_COLUMN", 0) != 0, _rd_method(c.word("METHOD", 0)),
                               _rd_policy(c.word("POLICY", 0)), True)  # (the float64 ranks: read as pairs below)
    var arena = enc_host_run(prog, owners)
    if plan.total >= 0 and Int(bitcast[DType.int32](arena[plan.total])) < total:
        raise Error(_NAN_REFUSAL)
    var out = List[List[Float64]]()
    # lane w656: the ranks are float64 word pairs (low, high: x_prep/sc_prep.mojo `_put_rank`)
    var ranks = List[Float64](length=total, fill=0.0)
    for i in range(total):  # driver-loop: over the output block's ranks (two words each)
        var lo = UInt64(bitcast[DType.uint32](arena[plan.out + 2 * i]))
        var hi = UInt64(bitcast[DType.uint32](arena[plan.out + 2 * i + 1]))
        ranks[i] = bitcast[DType.float64]((hi << UInt64(32)) | lo)
    out.append(ranks^)
    return out^


def _codes(c: OracleCase, slot: Int) -> List[Float32]:
    """The class codes (stored as float32 values 0..K-1) as the int32 words of the door's codes record."""
    var values = c.ins[slot].words.copy()
    var words = List[Float32](length=max(len(values), 1), fill=0)
    for i in range(len(values)):  # driver-loop: over the class codes (a word conversion of the fixture)
        words[i] = bitcast[DType.float32](Int32(Int(values[i])))
    return words^


def _classif(c: OracleCase, blocked: Bool) raises -> List[List[Float64]]:
    """f_classif / chi2 (the door's `prep_encode_scores_call`) on one route."""
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var chi = c.word("CHI", 0) != 0
    var prog = EncProgram(False)
    var plan = score_classif_stage(prog, ScoreClassif(n, d, 0, 1, n, c.word("K", 1), chi,
        blocked and IDN_STATS_BLOCKED, blocked and IDN_CLASS_ONEPASS, blocked and IDN_SELECT_BLOCKED))
    var owners = List[List[Float32]]()
    owners.append(c.ins[0].words.copy())
    owners.append(_codes(c, 1))
    var arena = enc_host_run(prog, owners)
    if chi and Int(bitcast[DType.int32](arena[plan.extra])) != 0:
        raise Error(_CHI2_REFUSAL)
    var out = List[List[Float64]]()
    out.append(_words(arena, plan.scores, d))
    out.append(_words(arena, plan.pvalues, d))
    return out^


def _pearson(c: OracleCase, blocked: Bool) raises -> List[List[Float64]]:
    """f_regression / r_regression (the door's `prep_encode_scores_call`) on one route."""
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var prog = EncProgram(False)
    var plan = score_pearson_stage(prog, ScorePearson(n, d, 0, 1, c.word("CENTER", 1) != 0,
        c.word("FORCE_FINITE", 1) != 0, blocked and IDN_SELECT_BLOCKED))
    var owners = List[List[Float32]]()
    owners.append(c.ins[0].words.copy())
    owners.append(c.ins[1].words.copy())
    var arena = enc_host_run(prog, owners)
    var out = List[List[Float64]]()
    if c.word("R_ONLY", 0) != 0:
        out.append(_words(arena, plan.extra, d))
    else:
        out.append(_words(arena, plan.scores, d))
        out.append(_words(arena, plan.pvalues, d))
    return out^


def _member(c: OracleCase) raises -> List[List[Float64]]:
    """A class's member: NEW with the UNPACK's parameter words, FIT on slot 1, the asked fitted blocks, the transform
    of slot 2 and the inverse of that transform."""
    var params = c.ins[0].wide.copy()
    var at = c.word("FAM_AT", -1)
    if at >= 0:
        var bit = c.word("FAM_BIT", 0)
        var fam = host_idn_fam()
        if bit == 0:
            params[at] = Float64(fam)
        else:
            params[at] = 1.0 if (fam & bit) != 0 else 0.0
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var m = c.word("M", 0)
    var blocks = c.word("BLOCKS", 0)
    var member = HostMember(MEMBER_SCALER if c.word("MEMBER", 0) == 1 else MEMBER_PREP, params^)
    var out = List[List[Float64]]()
    try:
        if c.word("WEIGHTED", 0) != 0:
            member.fit_with(c.ins[1].words, n, d, c.ins[3].words)
        else:
            member.fit(c.ins[1].words, n, d)
        for k in range(1, 16):  # small-loop(the fitted block indices a case may ask for)
            if (blocks & (1 << k)) != 0:
                out.append(widen(member.block(k)))
        if c.word("TRANSFORM", 0) != 0:
            var z = member.transform(c.ins[2].words, m)
            out.append(widen(z))
            if c.word("INV", 0) != 0:
                out.append(widen(member.apply(MEMBER_OP_INVERSE_TRANSFORM, z, m)))
    finally:
        member.free()
    return out^


def _ks(c: OracleCase) raises -> List[List[Float64]]:
    """ks_2samp: the door's (`_ks_2samp`) table call SC_OP_KS through the host table entry; the word codes are the
    table's (ALTERNATIVE: SC_KS_TWO_SIDED 0, LESS 1, GREATER 2; METHOD: SC_KS_AUTO 0, EXACT 1, ASYMP 2)."""
    var d = c.word("D", 1)
    var a = c.ins[0].words.copy()
    var b = c.ins[1].words.copy()
    var outi = List[Int32](length=d * SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=d * SC_KS_OF, fill=Float32(0))
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var addrs: List[Int] = [Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr())]
    var ints: List[Int] = [c.word("N1", 0), c.word("N2", 0), d, c.word("ALTERNATIVE", 0), c.word("METHOD", 0), 0, 0, 0]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, SC_OP_KS, addrs, ints, floats)
    _ = len(a)
    _ = len(b)
    var stat = List[Float64](length=d, fill=0.0)
    var pv = List[Float64](length=d, fill=0.0)
    var loc = List[Float64](length=d, fill=0.0)
    var sign = List[Float64](length=d, fill=0.0)
    for j in range(d):  # small-loop(columns: the door's result words)
        stat[j] = Float64(outf[j * SC_KS_OF])
        pv[j] = Float64(outf[j * SC_KS_OF + 1])
        loc[j] = Float64(outf[j * SC_KS_OF + 2])
        sign[j] = Float64(Int(outi[j * SC_KS_OI]))
    var out = List[List[Float64]]()
    out.append(stat^)
    out.append(pv^)
    out.append(loc^)
    out.append(sign^)
    return out^


def _psi(c: OracleCase) raises -> List[List[Float64]]:
    """population_stability_index / characteristic_stability_index: the door's (`_stability`) table call SC_OP_PSI
    through the host table entry and its status refusal; the index per column, then the expected and the actual
    counts of the bins and the missing row per column."""
    var d = c.word("D", 1)
    var nb = c.word("NB", 10)
    var mw = c.word("METHOD", 0)
    var method = SC_PSI_QUANTILE if mw == 0 else (SC_PSI_UNIFORM if mw == 1 else SC_PSI_GIVEN)
    var e = c.ins[0].words.copy()
    var a = c.ins[1].words.copy()
    var given = c.ins[2].words.copy()
    var soi = sc_psi_oi_stride(nb)
    var sof = sc_psi_of_stride(nb)
    var outi = List[Int32](length=d * soi, fill=Int32(0))
    var outf = List[Float32](length=d * sof, fill=Float32(0))
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var addrs: List[Int] = [Int(e.unsafe_ptr()), Int(a.unsafe_ptr()), Int(given.unsafe_ptr()), Int(outi.unsafe_ptr()),
                            Int(outf.unsafe_ptr())]
    var ints: List[Int] = [c.word("NE", 0), c.word("NA", 0), d, nb, method, c.word("NGIVEN", 0)]
    var floats: List[Float64] = [c.real("EPS", 1e-4)]
    _ = native_descriptor_call(entry, SC_OP_PSI, addrs, ints, floats)
    _ = len(e)
    _ = len(a)
    _ = len(given)
    for j in range(d):  # small-loop(columns: the status words, as the door reads them)
        if Int(outi[j * soi + 1]) != 0:
            raise Error("ValueError: population_stability_index: bins edges must be strictly increasing")
    var psi = List[Float64](length=d, fill=0.0)
    var ec = List[Float64](length=d * (nb + 1), fill=0.0)
    var ac = List[Float64](length=d * (nb + 1), fill=0.0)
    for j in range(d):  # small-loop(columns: the door's result words)
        psi[j] = Float64(outf[j * sof])
        for r in range(nb + 1):  # small-loop(the bins and the missing row)
            ec[j * (nb + 1) + r] = Float64(Int(outi[j * soi + 2 + r]))
            ac[j * (nb + 1) + r] = Float64(Int(outi[j * soi + 2 + (nb + 1) + r]))
    var out = List[List[Float64]]()
    out.append(psi^)
    out.append(ec^)
    out.append(ac^)
    return out^


def _run(c: OracleCase, blocked: Bool) raises -> List[List[Float64]]:
    if c.op == "PREP_OP_RANKDATA":
        return _rankdata(c)
    if c.op == "PREP_OP_CLASSIF":
        return _classif(c, blocked)
    if c.op == "PREP_OP_PEARSON":
        return _pearson(c, blocked)
    if c.op == "PREP_OP_MEMBER":
        return _member(c)
    if c.op == "PREP_OP_KS":
        return _ks(c)
    if c.op == "PREP_OP_PSI":
        return _psi(c)
    raise Error("unknown preprocessing operation " + c.op)


def _run_case(c: OracleCase, blocked: Bool) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c, blocked)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _prep_file(unit: Int) raises:
    """Every case of the unit-th fixture (the score programs on both routes); one error naming each failing case."""
    var paths = oracle_index("prep")
    var fx = oracle_read(paths[unit], "prep")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one native call per route)
        var two_routes = fx.cases[k].op == "PREP_OP_CLASSIF" or fx.cases[k].op == "PREP_OP_PEARSON"
        for route in range(2 if two_routes else 1):  # small-loop(the blocked route, then the plain stages)
            try:
                _run_case(fx.cases[k], route == 0)
            except e:
                var tag = String("") if route == 0 else String("[plain stages] ")
                failures += "\n      " + tag + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_prep_oracle() raises:
    var n = len(oracle_index("prep"))
    require(n == PREP_ORACLE_FILES, "src/checks/oracle_fixtures/prep/INDEX lists " + String(n) + " files, expected "
            + String(PREP_ORACLE_FILES) + " (one per public name)")
    check_cases("prep oracle", n, _prep_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
