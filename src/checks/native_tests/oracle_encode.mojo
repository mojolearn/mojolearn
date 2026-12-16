# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The category encoders against their pinned reference fixtures (lane oracle-G5b, 2026-12-04).

`OrdinalEncoder`, `OneHotEncoder` and `LabelEncoder` each have one file under checks/oracle_fixtures/encode/ (written
once, offline, by tools/oracle/gen_encode.py from scikit-learn 1.9.1; the family's words are in its docstring). Each
case runs the typed programs the doors build, on the host column:

    OrdinalEncoder, OneHotEncoder   prep_enc_cats_host.mojo `fit_auto`, `ordinal_transform`, `ordinal_inverse`,
                                    `onehot_transform`, `onehot_inverse` (the requests of
                                    bindings/prep_encode_native_door.mojo `_ordinal_*`, `_onehot_*`), the drops of
                                    bindings/prep_encode_onehot_run.mojo `onehot_auto_drops`, the door's transform
                                    refusal from the per-column unknown counts
    LabelEncoder                    prep_labels_host.mojo `label_fit`, then bindings/prep_labels_prog_run.mojo
                                    `lab_transform_stage` and `lab_inverse_stage` (the label door's requests), the
                                    door's unseen-label refusal from the per-chunk flags

Everything is exact. Each file is an independent unit across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_encode.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.prep_encode_cats_run import CatAuto
from x_prep.prep_encode_onehot_run import onehot_auto_drops, OH_DROP_NONE, OH_DROP_FIRST, OH_DROP_IF_BINARY
from x_prep.prep_labels_prog_run import LabelWords, LabelCats, lab_transform_stage, lab_inverse_stage
from checks.native_tests.prep_enc_host import enc_host_run
from checks.native_tests.prep_cls_host import arena_codes
from checks.native_tests.prep_enc_cats_host import (
    fit_auto, no_groups, ordinal_transform, ordinal_inverse, onehot_transform, onehot_inverse, no_strict,
)
from checks.native_tests.prep_labels_host import word64, label_fit

#: One file per public name of the family.
comptime ENCODE_ORACLE_FILES = 3
# core/prep_labels_prog_run.mojo `_lab_spec` kinds: <f4, <i4
comptime _KIND_F32 = 0
comptime _KIND_I32 = 1


def _sizes(c: CatAuto) -> List[Float64]:
    var out = List[Float64](length=c.d, fill=0.0)
    for j in range(c.d):  # small-loop(oracle: the category counts)
        out[j] = Float64(c.sizes[j])
    return out^


def _categories(c: CatAuto) -> List[Float64]:
    """categories_ concatenated in column order (the record's first sizes[j] words of row j)."""
    var out = List[Float64]()
    for j in range(c.d):  # small-loop(oracle: the columns)
        for i in range(c.sizes[j]):  # small-loop(oracle: one column's categories)
            out.append(Float64(c.block[j * c.kmax + i]))
    return out^


def _refuse_unknown(unknown: List[Float32], who: String) raises:
    """The door's transform refusal (handle_unknown='error'): a column holding a value outside its categories."""
    for j in range(len(unknown)):  # small-loop(oracle: the per-column unknown counts)
        if unknown[j] > 0:
            raise Error("mojolearn: " + who + " found unknown categories in column(s) " + String(j)
                        + " during transform")


def _no_bad(flags: List[Float32], what: String) raises:
    require(flags[0] == 0, what + ": inverse_transform refused " + String(flags[0]) + " rows")


def _ordinal(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var m = c.word("M", 0)
    var use = c.word("USE_UNKNOWN", 0) != 0
    var uv = c.real("UNKNOWN_VALUE", 0.0)
    var missing = c.real("MISSING_VALUE", 0.0)
    var cats = fit_auto(c.ins[0].words, n, d)
    var held = ordinal_transform(cats, c.ins[1].words, m, False, no_groups(d), use, uv, missing)
    if not use:
        _refuse_unknown(held.unknown, "OrdinalEncoder")
    var out = List[List[Float64]]()
    out.append(_sizes(cats))
    out.append(_categories(cats))
    var t = ordinal_transform(cats, c.ins[0].words, n, False, no_groups(d), use, uv, missing)
    out.append(widen(t.words))
    var back = ordinal_inverse(cats, t.words, n, False, no_groups(d), missing, use, uv)
    _no_bad(back.unknown, "ordinal")
    out.append(widen(back.words))
    out.append(widen(held.words))
    if use:
        var backh = ordinal_inverse(cats, held.words, m, False, no_groups(d), missing, use, uv)
        _no_bad(backh.unknown, "ordinal held-out")
        out.append(widen(backh.words))
    return out^


def _onehot(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var m = c.word("M", 0)
    var dw = c.word("DROP", 0)
    var ignore = c.word("IGNORE", 0) != 0
    var cats = fit_auto(c.ins[0].words, n, d)
    var drops = onehot_auto_drops(cats.sizes, OH_DROP_NONE if dw == 0 else (OH_DROP_FIRST if dw == 1
        else OH_DROP_IF_BINARY))
    var held = onehot_transform(cats, c.ins[1].words, m, False, no_groups(d), False, drops)
    if not ignore:
        _refuse_unknown(held.unknown, "OneHotEncoder")
    var strict = no_strict(d, not ignore)
    var out = List[List[Float64]]()
    out.append(_sizes(cats))
    var t = onehot_transform(cats, c.ins[0].words, n, False, no_groups(d), False, drops)
    out.append(widen(t.words))
    var back = onehot_inverse(cats, t.words, n, False, no_groups(d), drops, strict)
    _no_bad(back.unknown, "onehot")
    out.append(widen(back.words))
    if ignore:
        out.append(widen(held.words))
        var backh = onehot_inverse(cats, held.words, m, False, no_groups(d), drops, strict)
        _no_bad(backh.unknown, "onehot held-out")
        out.append(widen(backh.words))
    return out^


def _transform_labels(y: List[Float32], n: Int, classes: List[Float32]) raises -> List[Int32]:
    """LabelEncoder.transform: each label's index among the classes; the door's refusal on an unseen label."""
    var K = len(classes)
    var prog = EncProgram(False)
    var plan = lab_transform_stage(prog, LabelWords(_KIND_F32, n, n, 0), LabelCats(1, K, K), False)
    var owners = List[List[Float32]]()
    owners.append(y.copy())
    owners.append(classes.copy())
    var arena = enc_host_run(prog, owners)
    for k in range(plan.chunks):  # small-loop(oracle: the per-chunk unknown flags)
        if arena[plan.neg + k] != 0:
            raise Error("mojolearn: y contains previously unseen labels")
    return arena_codes(arena, plan.codes, n)


def _label(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var y = c.ins[0].words.copy()
    var classes = label_fit(y, _KIND_F32, n, n)
    _ = _transform_labels(c.ins[1].words, c.word("M", 0), classes)
    var codes = _transform_labels(y, n, classes)
    var K = len(classes)
    var inv = EncProgram(False)
    var gather = lab_inverse_stage(inv, LabelWords(_KIND_I32, n, n, 0), LabelCats(1, K, K), False)
    var words = List[Float32](length=n, fill=0)
    var code_values = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(oracle: the codes as int32 words)
        words[i] = bitcast[DType.float32](codes[i])
        code_values[i] = Float64(Int(codes[i]))
    var owners = List[List[Float32]]()
    owners.append(words^)
    owners.append(classes.copy())
    var back = enc_host_run(inv, owners)
    require(back[gather.bad] == 0, "inverse_transform found a code outside the classes")
    var labels = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(oracle: the gathered class words, float64 bits)
        labels[i] = bitcast[DType.float64](word64(back, gather.words + 2 * i))
    var out = List[List[Float64]]()
    out.append(widen(classes))
    out.append(code_values^)
    out.append(labels^)
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "ENC_OP_ORDINAL":
        return _ordinal(c)
    if c.op == "ENC_OP_ONEHOT":
        return _onehot(c)
    if c.op == "ENC_OP_LABEL":
        return _label(c)
    raise Error("unknown encode operation " + c.op)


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


def _encode_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("encode")
    var fx = oracle_read(paths[unit], "encode")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a few native programs)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_encode_oracle() raises:
    var n = len(oracle_index("encode"))
    require(n == ENCODE_ORACLE_FILES, "src/checks/oracle_fixtures/encode/INDEX lists " + String(n) + " files, expected "
            + String(ENCODE_ORACLE_FILES) + " (one per public name)")
    check_cases("encode oracle", n, _encode_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
