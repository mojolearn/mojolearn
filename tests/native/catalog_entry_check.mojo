# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""models.verify_catalog_entry CALLED BY ITS PUBLIC NAME WITH AN ANSWER THAT SUCCEEDS (2026-12-16; before, the
replay held its refusal case only, capi/tests/function_conformance_lm3.json). The catalog's MNIST-12 entry
(src/transformer/model_catalog_data.mojo "mnist-12") over the artifact the package commits
(python_capi/mojolearn_capi/models/mnist-12-opset13.onnx, 26 kB, the catalog's converted_sha256) and the catalog's own
check input (tests/custom_models/inputs/catalog_mnist_12.f32, pinned by tests/custom_models/gen_catalog_input.py: NumPy's
default_rng(0) normals; an absent file fails this check, it is never skipped).

Every value of the report is derived here, not read back from the library alone:
  - input_digest is the catalog's recorded 8014bf117b718b39 and the first 16 hex digits of the input's SHA-256;
  - source.sha256 is the artifact file's SHA-256 (this check's own codec);
  - digest is the first 16 hex digits of the SHA-256 of the output that import_model(artifact) answers when run on the
    same input (Program.run: another public path to the same model);
  - match is null when no digest is recorded for this version and mode, else whether digest equals expected.
Every option once: numeric_mode 'identical' and 'fast' (one mode rule: an identical library answers 'fast' with its
identical kernels, the same digest) and 'deterministic' refused; device 'cpu' the same digest and 'gpu' refused on
this CPU library; cache accepted and changing nothing (its documented meaning); source given as the GraphIR
importers.onnx.read made of the artifact: the same digest; no source at all: the packaged file, the same digest.
Refused: an unknown name, no source for a model the package does not ship (resnet18), another input (its digest
differs from the catalog's).

Not here: the five other catalog networks (megabytes; their files come from the dataset store at the release, where
tests/native/release_pretrained.mojo runs them) and a GPU column's run (the release's GPU gate).
Light: one 26 kB model, one 784-value input; the calls are serial (one call at a time per process).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw
from native.parity_c_common import Block, kw_text, put_handle
from native.parity_c_common2 import fn_state, prog_run, prog_out, free_all
from native.parity_a_files import read_bytes, sha256_hex
from native.parity_a_public import has, adopt_output
from native.release_common import require_file
from mojo_api.functions import function_id, function_call, FunctionArray
from mojo_api.member import named_text
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import MEMBER_F32

comptime ARTIFACT = "python_capi/mojolearn_capi/models/mnist-12-opset13.onnx"
comptime INPUT = "tests/custom_models/inputs/catalog_mnist_12.f32"
comptime RECORDED_INPUT_DIGEST = "8014bf117b718b39"


def _input_values(data: List[UInt8]) -> List[Float32]:
    var n = len(data) // 4
    var out = List[Float32](length=n, fill=0.0)
    var p = data.unsafe_ptr().unsafe_bitcast[Float32]()
    for i in range(n):  # small-loop(784 values)
        out[i] = p[i]
    _ = len(data)
    return out^


def _report(kw: Kw, values: List[Float32]) raises -> String:
    """verify_catalog_entry(**kw, inputs=[the (1, 1, 28, 28) input])'s JSON report, or its refusal raised."""
    var keys: List[String] = [String("inputs")]
    var arrays = List[FunctionArray]()
    var shape: List[Int] = [1, 1, 28, 28]
    arrays.append(FunctionArray.f32(values.copy(), 1, len(values)).with_shape(shape))
    var out = function_call(function_id(String("models.verify_catalog_entry")), kw.keys, kw.values, keys, arrays)
    var k = out.index(String("value"))
    require(k >= 0 and out.present[k], "verify_catalog_entry answered no report")
    if len(out.texts[k]) > 0:
        return out.texts[k][0].copy()
    var bytes = List[UInt8](capacity=len(out.values[k]))
    for i in range(len(out.values[k])):  # small-loop(the report's bytes)
        var b = Int(out.values[k][i])
        if b == 0:
            break
        bytes.append(UInt8(b))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _refusal(kw: Kw, values: List[Float32]) -> String:
    try:
        _ = _report(kw, values)
    except error:
        return String(error)
    return String("")


def _value(text: String, key: String, start: Int = 0) -> String:
    var k = String('"') + key + '": "'
    var at = text.find(k, max(start, 0))
    if at < 0:
        return String("")
    var bytes = text.as_bytes()
    var i = at + k.byte_length()
    var j = i
    while j < len(bytes) and bytes[j] != UInt8(34):  # small-loop(one value's bytes)
        j += 1
    return String(text[byte=i:j])


def _entry_kw(source: String) -> Kw:
    var kw = kw_text("name", "mnist-12")
    kw.put_text("source", source)
    return kw^


def test_catalog_entry_by_name() raises:
    require_file(String(INPUT))  # absent: write it with tests/custom_models/gen_catalog_input.py
    require_file(String(ARTIFACT))
    var data = read_bytes(String(INPUT))
    require(len(data) == 784 * 4, String(INPUT) + " holds " + String(len(data)) + " bytes, not 3136")
    require(String(sha256_hex(data)[byte=0:16]) == RECORDED_INPUT_DIGEST, String(INPUT)
            + " is not the catalog's check input")
    var values = _input_values(data)
    var artifact_sha = sha256_hex(read_bytes(String(ARTIFACT)))
    # the derived digest: import_model(artifact) run on the same input
    var expected = String("")
    var held = List[Int]()
    try:
        var program = fn_state(String("import_model"), kw_text("source", String(ARTIFACT)), String("program"))
        held.append(program)
        var block = Block()
        var shape: List[Int] = [1, 1, 28, 28]
        block.raw(data, MEMBER_F32, shape)
        expected = String(sha256_hex(prog_out(prog_run(program, block), 0))[byte=0:16])
    finally:
        free_all(held)
    var plain = _report(_entry_kw(String(ARTIFACT)), values)
    require(_value(plain, String("input_digest")) == RECORDED_INPUT_DIGEST, "input_digest: " + plain)
    require(_value(plain, String("sha256"), plain.find('"source"')) == artifact_sha, "source.sha256: " + plain)
    var digest = _value(plain, String("digest"))
    require(digest == expected, "the report's digest " + digest + " is not the imported program's " + expected)
    var recorded = _value(plain, String("expected"))
    if recorded.byte_length() == 0:
        require(has(plain, '"match": null'), "no digest is recorded, yet match is not null: " + plain)
    else:
        require(has(plain, '"match": true') == (recorded == digest), "match does not say digest == expected: " + plain)
    # every option once
    var modes: List[String] = ["identical", "fast"]
    for m in range(2):  # small-loop(the two modes)
        var kw = _entry_kw(String(ARTIFACT))
        kw.put_text("numeric_mode", modes[m])
        require(_value(_report(kw, values), String("digest")) == digest, "numeric_mode='" + modes[m] + "' moved it")
    var det = _entry_kw(String(ARTIFACT))
    det.put_text("numeric_mode", "deterministic")
    require(_refusal(det, values).byte_length() > 0, "numeric_mode='deterministic' (retired) was accepted")
    var cpu = _entry_kw(String(ARTIFACT))
    cpu.put_text("device", "cpu")
    cpu.put_text("cache", "/nowhere")  # accepted for call compatibility: the artifact is supplied directly
    require(_value(_report(cpu, values), String("digest")) == digest, "device='cpu' or cache moved the digest")
    var gpu = _entry_kw(String(ARTIFACT))
    gpu.put_text("device", "gpu")
    require(_refusal(gpu, values).byte_length() > 0, "device='gpu' on the CPU library was accepted")
    var read_keys: List[String] = [String("path")]
    var read_values = List[SchemaValue]()
    read_values.append(named_text(String(ARTIFACT)))
    var answer = function_call(function_id(String("importers.onnx.read")), read_keys, read_values, List[String](),
                               List[FunctionArray]())
    var graph = adopt_output(answer, String("graph"))
    var by_graph = kw_text("name", "mnist-12")
    put_handle(by_graph, String("source"), graph.handle)
    require(_value(_report(by_graph, values), String("digest")) == digest, "the GraphIR source gave another digest")
    _ = graph.handle  # the graph lives through the call that names its handle (AGENTS.md part 6)
    # no source: the packaged file of the catalog's own entry (f1581478ff), which is this artifact
    var packaged = _report(kw_text("name", "mnist-12"), values)
    require(_value(packaged, String("digest")) == digest, "no source (the packaged file) gave another digest")
    require(_value(packaged, String("sha256"), packaged.find('"source"')) == artifact_sha,
            "no source: another file's source.sha256: " + packaged)
    # refusals
    require(has(_refusal(kw_text("name", "resnet18"), values), "for a model the package does not ship"),
            "a catalog model the package does not ship was accepted without a source")
    var unknown = kw_text("name", "no-such-model")
    unknown.put_text("source", String(ARTIFACT))
    require(_refusal(unknown, values).byte_length() > 0, "an unknown catalog name was accepted")
    var other = values.copy()
    other[0] = other[0] + 1.0
    require(has(_refusal(_entry_kw(String(ARTIFACT)), other), "check input digest differs"),
            "another input was accepted as the catalog's check input")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
