# SPDX-License-Identifier: Apache-2.0
"""THE MODEL-FILE STEPS OF THE LINKED model_sha256 AND verify --check MODEL CHECKS (lane w40-heavy-import, 2026-12-12;
helper module, no `main`). Both checks were core-compiled (checks/native_tests/model_sha256_check.mojo and
verify_check_model_check.mojo) and made, fitted and saved their Ridge through the core's member code in place
(core/member_state_ops.mojo), so each program compiled the whole member route (job 0101: trees_41 3,583 s and trees_1
5,125 s, about 21.7 GB). Here every step is a C entry of the built library, reached by the Mojo adapter:

  ridge_fitted / ridge_refit  Ridge() made by name and fitted on one float32 feature (mojolearn_member_call_named's fit)
  model_digest                model_sha256 read as the reserved TEXT attribute (mojolearn_estimator_attribute:
                              core/model_sha256.mojo `model_sha256_read`, the SHA-256 of the state's model file bytes)
  Member.save                 the model file as mojolearn_model_save's two-call protocol writes it
  check_model_report          verification.check_model(path, sha256=...) (mojolearn_function_call; recipe/check_model_entry.mojo
                              `_check_model`): its JSON report, or its refusal raised in the core's words. Step 1 hashes
                              the file's bytes with core/sha256.mojo: a digest given and different is the TAMPERED report
                              (its "file_sha256" the file's SHA-256, "exit" 1, nothing run); a matching digest goes on to
                              step 2, which without --inputs is refused ("needs --inputs FILE"): the integrity step passed.

The SHA-256 of a file is the core's (the TAMPERED report's "file_sha256"): a linked program compiles no core module, so
the hash a core-compiled check computed itself (core/sha256.mojo) is read from the command that computes it. Files live
in $TMPDIR for the test only."""
from std.os import getenv, remove
from std.ffi import external_call
from mojo_api.member import Member
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, SCHEMA_VALUE_TEXT
from mojo_api.functions import function_id, function_call, FunctionArray

#: a digest no file of these checks has (64 zeros)
comptime OTHER_DIGEST = "0000000000000000000000000000000000000000000000000000000000000000"


def ridge_refit(mut model: Member, x: List[Float32], y: List[Float32]) raises:
    """One fit of `model` on the rows `x` (one feature) and float32 targets `y`."""
    model.fit(MemberMatrix(Int(x.unsafe_ptr()), len(x), 1, MEMBER_F32),
              MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32), MemberMatrix(), 0)
    _ = len(x)  # read through the fit's views (AGENTS.md part 6)
    _ = len(y)


def ridge_unfitted() raises -> Member:
    """Ridge() made by name with its defaults."""
    return Member(String("Ridge"), List[String](), List[SchemaValue]())


def ridge_fitted(x: List[Float32], y: List[Float32]) raises -> Member:
    var model = ridge_unfitted()
    ridge_refit(model, x, y)
    return model^


def model_digest(model: Member) raises -> String:
    """The state's model_sha256 (64 lowercase hex digits), refused in the save's words for an unfitted state."""
    return model.attribute_text(String("model_sha256"))


def temp_path(name: String) -> String:
    var base = getenv("TMPDIR", "/tmp")
    return base + "/mojolearn-linked-model-" + String(external_call["getpid", Int32]()) + "-" + name + ".mlmodel"


def write_file(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span(bytes))


def drop_file(path: String):
    try:
        remove(path)
    except:
        pass


def check_model_report(path: String, sha256: String) raises -> String:
    """verification.check_model(path, sha256=sha256)'s JSON report (its output "value"), or its refusal raised."""
    var keys: List[String] = [String("path"), String("sha256")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path.copy()))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, sha256.copy()))
    var no_arrays = List[FunctionArray]()  # (function_call borrows its arrays `mut`: a named list)
    var out = function_call(function_id(String("verification.check_model")), keys, values, List[String](),
                            no_arrays)
    var k = out.index(String("value"))
    if k < 0 or not out.present[k]:
        raise Error("verification.check_model answered no report")
    if len(out.texts[k]) > 0:
        return out.texts[k][0].copy()
    var bytes = List[UInt8](capacity=len(out.values[k]))
    for i in range(len(out.values[k])):  # small-loop(the report's bytes, a few hundred)
        var b = Int(out.values[k][i])
        if b == 0:
            break
        bytes.append(UInt8(b))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def report_file_sha(report: String) raises -> String:
    """The "file_sha256" of a TAMPERED report (64 hex digits)."""
    var key = String("\"file_sha256\": \"")
    var at = report.find(key)
    if at < 0:
        raise Error("the report names no file_sha256: " + report)
    var start = at + key.byte_length()
    var bytes = report.as_bytes()
    var out = List[UInt8]()
    var i = start
    while i < len(bytes) and bytes[i] != UInt8(ord('"')):  # small-loop(the 64 digits)
        out.append(bytes[i])
        i += 1
    return String(StringSlice(unsafe_from_utf8=Span(out)))


def integrity_passes(path: String, sha256: String) raises -> Bool:
    """Step 1 passed for `sha256`: the command went on to step 2 and refused there for the missing --inputs (nothing
    else may refuse it). Any report means it stopped before step 2: with no --inputs the only report the command
    answers is step 1's TAMPERED one (recipe/check_model_entry.mojo `_check_model`), so a report is a failure here, as
    the in-place check's `report.byte_length() == 0` required (lane w41-audit: was "no TAMPERED in the report", which
    passed any other report)."""
    try:
        _ = check_model_report(path, sha256)
        return False
    except error:
        return String(error).find("needs --inputs FILE") >= 0


def upper_hex(text: String) -> String:
    var out = String("")
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the 64 digits)
        var c = Int(view[i])
        out += chr(c - 32 if c >= 97 and c <= 122 else c)
    return out^
