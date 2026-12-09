# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native check of model_sha256, the one model digest (core/model_sha256.mojo; audit deleted-api-audit P2, 2026-12-09).

  - the digest of a fitted Ridge is the SHA-256 of the bytes its model file holds: the bytes mojolearn_model_save's
    two-call protocol writes (core/member_meta_archive.mojo `meta_model_save_into`), hashed here by core/sha256.mojo;
  - it is 64 lowercase hex digits and the same on a second ask (nothing kept, nothing drifts);
  - it changes when a weight changes: the same Ridge refitted on other targets answers another digest, and a file
    with one byte flipped hashes to another digest (a tampered file is told apart);
  - a state never fitted is refused (the save's own words), never hashed.

Modelled on checks/native_tests/c_smoke_fixes_check.mojo (`_made`, a state made by name and fitted through
`member_state_fit`, the core steps the C entries run). Light fixture: six rows, one feature. One construction per
test; nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import SchemaValue
from core.member_state_ops import member_state_new_named, member_state_free, member_state_fit
from core.member_state_table import member_state_find
from core.member_meta_archive import meta_model_save_into
from core.sha256 import sha256_hex
from core.model_sha256 import model_sha256_hex


def _made(name: String) raises -> Int:
    """Schema estimator `name` made by name with its defaults (core/core_verify.mojo `_made`'s core step)."""
    var index = schema_find(name)
    require(index >= 0, "no estimator named " + name + " in the core schema")
    return member_state_new_named(index, List[String](), List[SchemaValue]())


def _fit(handle: Int, x: List[Float32], y: List[Float32]) raises:
    """One fit of `handle` on the rows `x` (one feature) and targets `y`, the core steps of mojolearn_estimator_fit."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), len(x), 1, MEMBER_F32)
    call.y = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32)
    call.weights = MemberMatrix()
    call.classes = 0
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, 0, len(x), 1, List[String](), List[SchemaValue]())
    _ = len(x)  # read through the fit's views
    _ = len(y)


def _file_bytes(handle: Int) raises -> List[UInt8]:
    """The model file as mojolearn_model_save writes it: the sizing call, then the copy into a buffer of that length."""
    var entry = member_state_find(handle)
    var n = meta_model_save_into(entry[].plan, entry[].record, entry[].state, 0, 0)
    require(n > 0, "a fitted Ridge writes a model file")
    var buf = List[UInt8](length=n, fill=UInt8(0))
    var copied = meta_model_save_into(entry[].plan, entry[].record, entry[].state, Int(buf.unsafe_ptr()), n)
    require(copied == n, "the copy call writes the sized length")
    return buf^


def _digest(handle: Int) raises -> String:
    var entry = member_state_find(handle)
    return model_sha256_hex(entry[].plan, entry[].record, entry[].state)


def test_model_sha256_is_the_file_digest() raises:
    var family = schema_estimator_ref(schema_find(String("Ridge")))[].family
    var model = _made(String("Ridge"))
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    var y2: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 9.5]
    var first = String("")
    var again = String("")
    var of_file = String("")
    var tampered = String("")
    var refit = String("")
    try:
        _fit(model, x, y)
        first = _digest(model)
        again = _digest(model)
        var file = _file_bytes(model)
        of_file = sha256_hex(file)
        file[len(file) // 2] = file[len(file) // 2] ^ UInt8(1)  # one bit of the middle byte flipped
        tampered = sha256_hex(file)
        _fit(model, x, y2)
        refit = _digest(model)
    except error:
        member_state_free(family, model)
        raise error^
    member_state_free(family, model)
    require(first.byte_length() == 64, "model_sha256 is 64 hex digits, got " + String(first.byte_length()))
    require(first == again, "model_sha256 is the same on a second ask")
    require(first == of_file, "model_sha256 " + first + " is the SHA-256 of the saved file's bytes " + of_file)
    require(tampered != of_file, "a file with one flipped bit hashes to another digest")
    require(refit != first, "a refit on other targets (another weight) changes model_sha256")


def test_model_sha256_refuses_an_unfitted_state() raises:
    var family = schema_estimator_ref(schema_find(String("Ridge")))[].family
    var model = _made(String("Ridge"))
    var refused = False
    try:
        _ = _digest(model)
    except:
        refused = True
    member_state_free(family, model)
    require(refused, "an unfitted state's model_sha256 is refused (the save's words), never hashed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
