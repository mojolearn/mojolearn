# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE ITERATIVEIMPUTER SAVE NATIVE CHECK (lane iterimp-save, 2026-12-10): a fitted IterativeImputer saved by the core
bodies the C library calls (core/member_meta_archive.mojo `meta_state_bytes` / `meta_state_load`, the state blob every
adapter's pickle, copy and deepcopy holds; `meta_model_file_bytes` / `meta_model_load`, the model file) and loaded back
transforms to the saved state's bits (x_prep/meta_iterimp_owner.mojo section THE SAVE), on the host column:

  supplied Ridge, state blob     IterativeImputer(estimator=Ridge(), max_iter=3, random_state=0): the restored state is
                                 a fitted IterativeImputer whose transform is word for word the saved state's
  supplied Ridge, model file     the same through the model file ("mojolearn-meta-1"); a copy cut short is refused in
                                 words (nothing read past the bytes)
  ridge posterior, state blob    IterativeImputer(sample_posterior=True, n_nearest_features=2, max_iter=2,
                                 random_state=7) (the built-in Bayesian ridge: its packed step and posterior words, its
                                 neighbour draws) saved BEFORE its first transform: the restored state's first
                                 transform equals the saved state's first transform (the generator word and the
                                 posterior step travel as they were at the save)
  ridge posterior, model file    the same through the model file, saved AFTER one transform: the loaded state's
                                 transform equals the saved state's second transform

Input: the 10 x 3 of capi/tests/smoke_p3select.h sel_iterimp_case (x0 = i + 1, x1 = 7 i mod 5, x2 = x0 + x1; NaN at
(1, 0), (4, 2), (7, 2)). Every expectation is the library's own answer before the save: nothing is computed here.
PARALLEL PLAN: the four cases are independent units across the host cores (`check_cases`), each with its own states.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.member_abi import MemberCall, MemberMatrix, member_call, MEMBER_OP_TRANSFORM, MEMBER_F32
from core.member_schema import schema_find
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_state_ops import (
    member_state_new_named, member_state_free, member_state_nested_of, member_state_fit,
)
from core.member_state_table import member_state_find, member_state_mint
from core.member_host_door import MemberNamed
from core.member_host_params import member_host_class
from core.member_schema_state import MemberSchemaRecord
from core.member_meta_archive import meta_state_bytes, meta_state_load, meta_model_file_bytes, meta_model_load
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT

#: any C API version word: the blob only has to carry back what it was given
comptime _ABI = 13
comptime N = 10
comptime D = 3


def _x() -> List[Float32]:
    var nan = Float32(0.0) / Float32(0.0)
    var x: List[Float32] = [
        1.0, 0.0, 1.0, nan, 2.0, 4.0, 3.0, 4.0, 7.0, 4.0, 1.0, 5.0, 5.0, 3.0, nan,
        6.0, 0.0, 6.0, 7.0, 2.0, 9.0, 8.0, 4.0, nan, 9.0, 1.0, 10.0, 10.0, 3.0, 13.0,
    ]
    return x^


def _int(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def _imputer(supplied: Bool) raises -> Int:
    """A fitted IterativeImputer state: with `supplied`, estimator=Ridge(), max_iter=3, random_state=0 (the Ridge
    state freed after: the imputer holds its own copy); else the built-in ridge with sample_posterior=True,
    n_nearest_features=2, max_iter=2, random_state=7."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    var ridge = 0
    if supplied:
        ridge = member_state_new_named(schema_find(String("Ridge")), List[String](), List[SchemaValue]())
        var est = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(ridge), Int64(ridge), String(""))
        est.handles.append(Int64(ridge))
        est.nested.append(member_state_nested_of(Int64(ridge)))
        keys.append(String("estimator"))
        values.append(est^)
        keys.append(String("max_iter"))
        values.append(_int(3))
        keys.append(String("random_state"))
        values.append(_int(0))
    else:
        keys.append(String("sample_posterior"))
        values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, Int64(1), String("")))
        keys.append(String("n_nearest_features"))
        values.append(_int(2))
        keys.append(String("max_iter"))
        values.append(_int(2))
        keys.append(String("random_state"))
        values.append(_int(7))
    var imp = 0
    try:
        imp = member_state_new_named(schema_find(String("IterativeImputer")), keys, values)
    finally:
        if ridge != 0:
            member_state_free(member_state_find(ridge)[].family, ridge)
    var x = _x()
    try:
        var entry = member_state_find(imp)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32)
        member_state_fit(entry, fit, 0, N, D, List[String](), List[SchemaValue]())
        _ = len(x)  # read by the fit through its address
    except error:
        member_state_free(member_state_find(imp)[].family, imp)
        raise error^
    return imp


def _transform(handle: Int) raises -> List[Float32]:
    """The state's transform of the 10 x 3, as its float32 words (one call to its member, the C entry's body)."""
    var x = _x()
    var out = List[Float32](length=N * D, fill=Float32(0.0))
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32)
    call.dst = MemberMatrix(Int(out.unsafe_ptr()), N, D, MEMBER_F32)
    _ = member_call(entry[].plan.member, MEMBER_OP_TRANSFORM, call)
    _ = len(x)  # read by the transform through its address
    return out^


def _same(label: String, want: List[Float32], got: List[Float32]) raises:
    """Word for word (the bits, NaN never expected: an imputer's output is finite here)."""
    require(len(want) == len(got), label + ": " + String(len(got)) + " words, expected " + String(len(want)))
    for k in range(len(want)):  # small-loop(oracle: one 10 x 3 result)
        require(want[k] == want[k], label + ": the saved state's word " + String(k) + " is NaN")
        require(got[k] == want[k], label + ": word " + String(k) + " is " + String(got[k]) + ", the saved state "
            + "answered " + String(want[k]))


def _mint(var made: MemberNamed) raises -> Int:
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint(made.plan.copy(), made.state, record^)


def _save(handle: Int, blob: Bool) raises -> List[UInt8]:
    var entry = member_state_find(handle)
    if blob:
        return meta_state_bytes(entry[].plan, entry[].record, entry[].state, _ABI)
    return meta_model_file_bytes(entry[].plan, entry[].record, entry[].state)


def _load(bytes: List[UInt8], blob: Bool) raises -> Int:
    var made: MemberNamed
    if blob:
        made = meta_state_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT, String("IterativeImputer"),
                               _ABI)
    else:
        made = meta_model_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
    _ = len(bytes)  # read in place by the load
    return _mint(made^)


def save_case(unit: Int) raises:
    """Unit 0 / 1: supplied Ridge through the state blob / the model file. Unit 2 / 3: the built-in ridge with
    sample_posterior through the state blob (saved before the first transform) / the model file (saved after it)."""
    var supplied = unit < 2
    var blob = unit % 2 == 0
    var label = (String("IterativeImputer(") + ("estimator=Ridge()" if supplied else "sample_posterior=True") + ") "
        + ("state blob" if blob else "model file"))
    var imp = _imputer(supplied)
    var back = 0
    try:
        var want = List[Float32]()
        var bytes = List[UInt8]()
        if supplied:
            want = _transform(imp)
            bytes = _save(imp, blob)
        elif blob:
            bytes = _save(imp, blob)  # before the first transform: the generator word as the fit left it
            want = _transform(imp)
        else:
            _ = _transform(imp)
            bytes = _save(imp, blob)  # after one transform: its generator word and posterior step moved
            want = _transform(imp)
        back = _load(bytes, blob)
        require(member_host_class(member_state_find(back)[].record) == "IterativeImputer", label + ": the class")
        require(member_state_find(back)[].record.fitted, label + ": the loaded state is fitted")
        _same(label, want, _transform(back))
        if not blob and supplied:
            # a model file cut short is refused in words before a read past its bytes
            var short = List[UInt8]()
            for k in range(len(bytes) - 8):  # small-loop(the file's bytes but its last word)
                short.append(bytes[k])
            var refused = False
            try:
                var h = _load(short, False)
                member_state_free(member_state_find(h)[].family, h)
            except:
                refused = True
            require(refused, label + ": a model file cut short was loaded")
    finally:
        member_state_free(member_state_find(imp)[].family, imp)
        if back != 0:
            member_state_free(member_state_find(back)[].family, back)


def test_iterimp_save_round_trips() raises:
    check_cases("iterimp_save", 4, save_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
