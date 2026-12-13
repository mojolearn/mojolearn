# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/iterimp_save_check.mojo, which made, fitted, saved
# and loaded through the core bodies in place (core/member_state_ops.mojo, core/member_meta_archive.mojo), so the
# program compiled the whole member route (2,970 s, 21.6 GB alone, job 0101). Every step is now the C entry those
# bodies serve (the Mojo adapter's Member): mojolearn_state_save / _state_load (`meta_state_save_into` over
# `meta_state_bytes` / `meta_state_load`), mojolearn_model_save / _model_load_as (the model file), the fit and the
# transform. Same four cases and assertions; "the loaded state is fitted" is read as its n_features_in_ (3), which an
# unfitted state refuses. The cases run each on its own pthread (testsuite_base.mojo `check_cases_threads`; w51-native:
# on the runtime's pool they hung, job 0105: the process lock's waiters blocked pool workers the library's split needed).
"""THE ITERATIVEIMPUTER SAVE NATIVE CHECK (lane iterimp-save, 2026-12-10): a fitted IterativeImputer saved by the C
library's entries (the state blob every adapter's pickle, copy and deepcopy holds; the model file) and loaded back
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
PARALLEL PLAN: the four cases are independent units, each on its own pthread with its own states.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_threads, require
from mojo_api.member import Member
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_OP_TRANSFORM, MEMBER_F32, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL
from native.parity_b_common import state_blob_fitted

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


def _imputer(supplied: Bool) raises -> Member:
    """A fitted IterativeImputer: with `supplied`, estimator=Ridge(), max_iter=3, random_state=0 (the Ridge freed after
    the construction: the imputer holds its own copy); else the built-in ridge with sample_posterior=True,
    n_nearest_features=2, max_iter=2, random_state=7."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    if supplied:
        var ridge = Member(String("Ridge"), List[String](), List[SchemaValue]())
        keys.append(String("estimator"))
        values.append(ridge.estimator_value())
        keys.append(String("max_iter"))
        values.append(_int(3))
        keys.append(String("random_state"))
        values.append(_int(0))
        var made = Member(String("IterativeImputer"), keys^, values^)
        _ = ridge.handle  # the Ridge freed only after the construction that names it
        var x = _x()
        made.fit(MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32), MemberMatrix(), MemberMatrix(), 0)
        _ = len(x)  # read by the fit through its address
        return made^
    keys.append(String("sample_posterior"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, Int64(1), String("")))
    keys.append(String("n_nearest_features"))
    values.append(_int(2))
    keys.append(String("max_iter"))
    values.append(_int(2))
    keys.append(String("random_state"))
    values.append(_int(7))
    var made = Member(String("IterativeImputer"), keys^, values^)
    var x = _x()
    made.fit(MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32), MemberMatrix(), MemberMatrix(), 0)
    _ = len(x)
    return made^


def _transform(mut model: Member) raises -> List[Float32]:
    """The state's transform of the 10 x 3, as its float32 words (one C call)."""
    var x = _x()
    var out = List[Float32](length=N * D, fill=Float32(0.0))
    _ = model.apply(MEMBER_OP_TRANSFORM, MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32),
                    MemberMatrix(Int(out.unsafe_ptr()), N, D, MEMBER_F32))
    _ = len(x)  # read by the transform through its address
    return out^


def _same(label: String, want: List[Float32], got: List[Float32]) raises:
    """Word for word (the bits, NaN never expected: an imputer's output is finite here)."""
    require(len(want) == len(got), label + ": " + String(len(got)) + " words, expected " + String(len(want)))
    for k in range(len(want)):  # small-loop(oracle: one 10 x 3 result)
        require(want[k] == want[k], label + ": the saved state's word " + String(k) + " is NaN")
        require(got[k] == want[k], label + ": word " + String(k) + " is " + String(got[k]) + ", the saved state "
            + "answered " + String(want[k]))


def _save(model: Member, blob: Bool) raises -> List[UInt8]:
    if blob:
        return model.state_save()
    return model.save()


def _load(bytes: List[UInt8], blob: Bool) raises -> Member:
    if blob:
        return Member.state_load(bytes, String("IterativeImputer"))
    return Member.load(bytes)


def save_case(unit: Int) raises:
    """Unit 0 / 1: supplied Ridge through the state blob / the model file. Unit 2 / 3: the built-in ridge with
    sample_posterior through the state blob (saved before the first transform) / the model file (saved after it)."""
    var supplied = unit < 2
    var blob = unit % 2 == 0
    var label = (String("IterativeImputer(") + ("estimator=Ridge()" if supplied else "sample_posterior=True") + ") "
        + ("state blob" if blob else "model file"))
    var imp = _imputer(supplied)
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
    var back = _load(bytes, blob)
    require(back.estimator() == "IterativeImputer", label + ": the class")
    # the record's fitted flag, as the in-place check read `record.fitted` (the fitted word of the loaded state's own
    # blob; lane w41-audit), and its fitted width
    require(state_blob_fitted(back.state_save()), label + ": the loaded state is fitted (its record's fitted flag)")
    var features = back.attribute_as_f64(String("n_features_in_"))
    require(len(features) == 1 and features[0] == Float64(D), label + ": the loaded state is fitted (n_features_in_)")
    _same(label, want, _transform(back))
    if not blob and supplied:
        # a model file cut short is refused in words before a read past its bytes
        var short = List[UInt8]()
        for k in range(len(bytes) - 8):  # small-loop(the file's bytes but its last word)
            short.append(bytes[k])
        var refused = False
        try:
            var h = Member.load(short)
            _ = h.handle
        except:
            refused = True
        require(refused, label + ": a model file cut short was loaded")
    _ = imp.handle  # both states freed here (their Members' last use)
    _ = back.handle


def _save_case_unit(unit: Int, context: Int) raises:
    """`save_case` as a `ThreadBody` (checks/native_tests/testsuite_base.mojo); no context."""
    save_case(unit)


def test_iterimp_save_round_trips() raises:
    check_cases_threads("iterimp_save", 4, _save_case_unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
