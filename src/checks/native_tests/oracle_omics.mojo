# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The single-cell count transformers against their pinned fixtures (lane oracle-G3, 2026-12-04).

`Log1pTransformer`, `ArcsinhTransformer` and `TotalCountNormalizer` each have one file under
checks/oracle_fixtures/omics/ (written once, offline, by tools/oracle/gen_omics.py from the documented formulas of
Scanpy's pp.log1p / pp.normalize_total and the cytometry arcsinh in float64; the file names its reference). A case
gives a dense C-order X and the estimator's parameters as words; this check builds the program the door builds
(bindings/prep_scprep_native_door.mojo, through bindings/prep_scprep_run.mojo `log1p_stage`, `asinh_stage`,
`rowtotal_fit_stage`, `rowtotal_apply_stage`), runs it on the host column (checks/native_tests/prep_enc_host.mojo
`enc_host_run`, the units x_prep/sc_prep.mojo every column runs) and compares the values, and for
TotalCountNormalizer the fitted target_sum_ (the median word when target_sum is None) and excluded_. The files are
independent units across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_omics.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.prep_scprep_run import (
    SpInput, RowTotalFit, RowTotalApply, rowtotal_fit_stage, rowtotal_apply_stage, log1p_stage, asinh_stage,
)
from checks.native_tests.prep_enc_host import enc_host_run
from checks.native_tests.prep_cls_host import arena_words

comptime OMICS_ORACLE_FILES = 3


def _dense(n: Int, d: Int) -> SpInput:
    return SpInput(n, d, False, 0, -1, -1, -1, 0)


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var out = List[List[Float64]]()
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var owners = List[List[Float32]]()
    owners.append(c.ins[0].words.copy())
    if c.op == "SC_LOG1P" or c.op == "SC_ASINH":
        var prog = EncProgram(True)
        var o: Int
        if c.op == "SC_LOG1P":
            o = log1p_stage(prog, _dense(n, d), c.real("BASE", 1.0), c.word("HAS_BASE", 0) != 0, False)
        else:
            o = asinh_stage(prog, _dense(n, d), c.real("COFACTOR", 5.0), c.word("INVERSE", 0) != 0, False)
        var arena = enc_host_run(prog, owners)
        out.append(widen(arena_words(arena, o, n * d)))
        return out^
    if c.op == "SC_ROWTOTAL":
        var has_cols = c.has_word("COLS_COUNT")
        var n_cols = c.word("COLS_COUNT", 0)
        var cols_owner = -1
        if has_cols:
            var idx = List[Float32](length=max(n_cols, 1), fill=0)
            for i in range(n_cols):  # small-loop(the case's column indices, as the door's int32 words)
                idx[i] = bitcast[DType.float32](Int32(c.word("C" + String(i), 0)))
            owners.append(idx^)
            cols_owner = len(owners) - 1
        var median = c.word("HAS_TARGET", 0) == 0
        var fit = EncProgram(True)
        var plan = rowtotal_fit_stage(fit, RowTotalFit(_dense(n, d), cols_owner, n_cols if has_cols else 0,
                                                       c.word("RULE", 0) != 0, c.real("MAX_FRACTION", 0.05), median))
        var fitted = enc_host_run(fit, owners)
        var target = c.real("TARGET", 0.0)
        if median:
            target = Float64(fitted[plan.median])
        var excl = arena_words(fitted, plan.excl, d)
        var apply_owners = List[List[Float32]]()
        apply_owners.append(c.ins[0].words.copy())
        apply_owners.append(excl.copy())
        var prog = EncProgram(True)
        var o = rowtotal_apply_stage(prog, RowTotalApply(_dense(n, d), 1, target, False))
        var arena = enc_host_run(prog, apply_owners)
        out.append(widen(arena_words(arena, o, n * d)))
        var t: List[Float64] = [target]
        out.append(t^)
        out.append(widen(excl))
        return out^
    raise Error("unknown omics operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _omics_file(unit: Int) raises:
    var paths = oracle_index("omics")
    var fx = oracle_read(paths[unit], "omics")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one program over its values)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_omics_oracle() raises:
    var n = len(oracle_index("omics"))
    require(n == OMICS_ORACLE_FILES, "src/checks/oracle_fixtures/omics/INDEX lists " + String(n) + " files, expected "
            + String(OMICS_ORACLE_FILES))
    check_cases("omics oracle", n, _omics_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
