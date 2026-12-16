# SPDX-License-Identifier: Apache-2.0
"""THE SIX PRETRAINED NETWORKS THROUGH THE C FUNCTIONS (2026-12-15; suite module, no `main`: the release check
tests/native/release_pretrained_check.mojo runs it). It replaces the pretrained tier of the custom-model evidence tool
(tools/ops/custom_model_evidence.py `run --tier pretrained` and `compare`, deleted with this change): the six networks
of the paper's Appendix C.4 (MNIST-12, MobileNet V3 Small, ResNet-18, ResNet-50, SmolLM2-135M, SqueezeNet 1.1) give the
same output digests on fixed inputs on every column. For each, on the linked column's library:

  THE FILE: the prepared ONNX file named by tests/custom_models/cases.json "pretrained".<id>.prepared.file, in the
    models directory (MOJOLEARN_PRETRAINED_DIR, default $HOME/.cache/mojolearn-evidence/custom_models), whose SHA-256 is
    the table's pinned prepared.sha256. The files are never committed: at the release they come from the dataset store
    (tools/dataset_store.sh pull models/custom_models/<file>, the keys named there), where they were put once after
    tests/custom_models/export_pretrained.py prepared them from the pinned published sources (the table's files: URL and
    SHA-256). An absent file, an unpinned SHA-256 (null) or a different one fails the check (red, never skipped).
  THE RUN: import_model(file) (with the table's `shapes` where it gives them: ResNet-50's data 1 x 3 x 224 x 224),
    numeric_mode identical, run on the fixed input of the table (tests/custom_models/inputs/: image_mnist,
    image_imagenet, token_ids_32, raw little-endian words); the first output's SHA-256
  THE SAVE (the old tool's case "save": cases.json `pretrained_resnet18`, `"save": true`): the imported program saved with
    its sidecar (Program.save(path, verify=True)), the core's verify_model run on the saved file against that sidecar:
    the comparison must be MATCH, and its output digest is the `<id>.sidecar_output` digest. With the reference below
    (the same output digest on every column) this stands for the old peer case "saved on one column, reloaded on
    another" (cases.json claim saved_nvidia_reloads_apple), which needed two machines in one run
  THE SAME BITS ON EVERY COLUMN: each digest equals the CPU column's recorded reference
    (tests/native/fixtures/release_references/pretrained.tsv; tests/native/release_common.mojo THE RECORDED REFERENCE),
    the old compare's rule (two digests among the columns' cells was a failure). A same-bits reference, not
    correctness evidence. The old tool kept no outside answer for these networks (it compared the columns with each
    other, never with the original framework's output), so none is compared here either

The models run one after another, each freed before the next: the largest (SmolLM2-135M) took 2.5 GB of device memory
in the 0.8.54 record and the old table's estimate is 4,000 MB of host memory (cases.json mem_mb); the check's estimate is
that one model's, about 4 GB. Running them side by side would add their memory for a check that runs once a release.
"""
from std.os import getenv
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures
from native.parity_c_common import Block, kw_text
from native.parity_c_common2 import fn_state, fn_fields, prog_run, prog_out, prog_save, free_all, text_of
from native.parity_a_files import read_bytes, scratch_dir, drop_dir
from native.release_common import read_text, require_file, digest_bytes, Digests, compare_with_reference
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I64

comptime PRETRAINED_CASES = "tests/custom_models/cases.json"
comptime PRETRAINED_INPUTS = "tests/custom_models/inputs"
comptime PRETRAINED_DIR_ENV = "MOJOLEARN_PRETRAINED_DIR"


def pretrained_ids() -> List[String]:
    var ids: List[String] = ["mnist_12", "mobilenet_v3_small", "resnet18", "resnet50", "smollm2_135m", "squeezenet1_1"]
    return ids^


def models_dir() -> String:
    """MOJOLEARN_PRETRAINED_DIR, else $HOME/.cache/mojolearn-evidence/custom_models (the old tool's default)."""
    var given = String(getenv(PRETRAINED_DIR_ENV))
    if given.byte_length() > 0:
        return given^
    return String(getenv("HOME", "/tmp")) + "/.cache/mojolearn-evidence/custom_models"


def _value_after(text: String, start: Int, key: String) raises -> String:
    """The value of the first `"key": ` at or after `start`: a string's text, "" for null, else the raw token up to
    the next comma or closing brace."""
    var at = text.find("\"" + key + "\": ", start)
    require(at >= 0, String(PRETRAINED_CASES) + ": no " + key + " after byte " + String(start))
    var v = at + key.byte_length() + 4
    # (a slice is copied into a String before it is compared with a literal: the compiler refused `!=` on the slice at
    # line 118, cpc1-0015; these two are the same form)
    if String(text[byte=v:v + 4]) == "null":
        return String("")
    if String(text[byte=v:v + 1]) == "\"":
        var end = text.find("\"", v + 1)
        return String(text[byte=v + 1:end])
    var stop = text.find(",", v)
    var brace = text.find("}", v)
    if stop < 0 or (brace >= 0 and brace < stop):
        stop = brace
    return String(String(text[byte=v:stop]).strip())


def _ints_after(text: String, start: Int, key: String) raises -> List[Int]:
    """The integer array `"key": [...]` at or after `start`."""
    var at = text.find("\"" + key + "\": [", start)
    require(at >= 0, String(PRETRAINED_CASES) + ": no array " + key + " after byte " + String(start))
    var first = text.find("[", at) + 1
    var last = text.find("]", first)
    var body = String(text[byte=first:last])
    var parts = body.split(",")
    var acc = List[Int]()
    for i in range(len(parts)):  # small-loop(a shape: four dimensions at most)
        var word = String(String(parts[i]).strip())
        if word.byte_length() > 0:
            acc.append(Int(atol(word)))
    return acc^


struct PretrainedCase(Movable):
    """One network's row of the "pretrained" table, as the check reads it."""
    var id: String
    var file: String
    var sha256: String
    var input: String
    var shape: List[Int]
    var dtype: String
    var data_shape: List[Int]  # the `shapes` table's "data" dims (ResNet-50), empty when null

    def __init__(out self, text: String, id: String) raises:
        var table = text.find("\"pretrained\": {")
        require(table >= 0, String(PRETRAINED_CASES) + " has no pretrained table")
        var at = text.find("\"" + id + "\": {", table)
        require(at >= 0, String(PRETRAINED_CASES) + " has no pretrained " + id)
        var prepared = text.find("\"prepared\": {", at)
        require(prepared >= 0, String(PRETRAINED_CASES) + ": " + id + " has no prepared entry")
        self.id = id.copy()
        self.file = _value_after(text, prepared, String("file"))
        self.sha256 = _value_after(text, prepared, String("sha256"))
        self.input = _value_after(text, prepared, String("input"))
        self.shape = _ints_after(text, prepared, String("input_shape"))
        self.dtype = _value_after(text, prepared, String("input_dtype"))
        var shapes_at = text.find("\"shapes\": ", prepared)
        if shapes_at >= 0 and String(text[byte=shapes_at + 10:shapes_at + 14]) != "null":
            self.data_shape = _ints_after(text, shapes_at, String("data"))
        else:
            self.data_shape = List[Int]()


def _input_block(c: PretrainedCase) raises -> Block:
    """The fixed input of the table (tests/custom_models/inputs/<file>: raw little-endian words of its shape)."""
    var ext = String(".f32") if c.dtype == "F32" else String(".i64")
    require(c.dtype == "F32" or c.dtype == "I64", c.id + ": input dtype " + c.dtype + " is neither F32 nor I64")
    var path = String(PRETRAINED_INPUTS) + "/" + c.input + ext
    require_file(path)  # absent: refused in words
    var data = read_bytes(path)
    var count = 1
    for k in range(len(c.shape)):  # small-loop(the input's rank)
        count *= c.shape[k]
    var width = 4 if c.dtype == "F32" else 8
    require(len(data) == count * width, path + " holds " + String(len(data)) + " bytes, not " + String(count * width))
    var block = Block()
    block.raw(data, MEMBER_F32 if c.dtype == "F32" else MEMBER_I64, c.shape)
    return block^


def _saves(text: String, id: String) -> Bool:
    """True when the case `pretrained_<id>` of cases.json carries `"save": true` (on its one line)."""
    var at = text.find("\"id\": \"pretrained_" + id + "\"")
    if at < 0:
        return False
    var end = text.find("\n", at)
    if end < 0:
        end = text.byte_length()
    return String(text[byte=at:end]).find("\"save\": true") >= 0


def _saved_and_verified(program: Int, id: String, mut got: Digests) raises:
    """THE SAVE (module note): the imported program saved with its sidecar, verify_model run on the file; the
    comparison must be MATCH and its first output digest goes into `got` as `<id>.sidecar_output`."""
    var directory = scratch_dir(String("release-pretrained-") + id)
    try:
        var path = directory + "/" + id + ".program"
        prog_save(program, path, True)
        require_file(path + ".verify.json")  # the sidecar the save writes beside the file
        var fields = fn_fields(String("verify_model"), kw_text(String("path"), path))
        require(len(fields) > 0, id + ": verify_model answered nothing")
        # its one output is U8 data holding the JSON text (src/core/schema/functions/model_verify.json "outputs": no
        # NUL ends it), so it is read by `text_of` (TEXT or UTF-8 bytes); `texts_of` reads NUL-ended TEXT only and would
        # have answered no text
        var report = text_of(fields[0])
        require(report.byte_length() > 0, id + ": verify_model answered no text")
        var at = report.find("\"comparison\":")
        require(at >= 0, id + ": verify_model compared nothing (no sidecar read beside " + path + ")")
        var v = report.find("\"verdict\":", at)
        require(v >= 0, id + ": verify_model's comparison holds no verdict")
        var verdict = String(report[byte=v + 10:min(v + 20, report.byte_length())])
        require(verdict.startswith("\"MATCH\""), id + ": the saved program's replay against its own sidecar is "
                + verdict + " (verify_model)")
        var d = report.find("\"digest\":\"", at)
        require(d >= 0, id + ": verify_model's comparison holds no output digest")
        var end = report.find("\"", d + 10)
        require(end > d + 10, id + ": verify_model's output digest is not closed")
        got.put(id + ".sidecar_output", String(report[byte=d + 10:end]))
        print("release pretrained " + id + ": saved, verify_model MATCH against its sidecar")
    finally:
        drop_dir(directory)


def check_pretrained_model(id: String, mut got: Digests) raises:
    """One network (module note THE FILE, THE RUN, THE SAVE): its output digest into `got` as `<id>.output0`."""
    var text = read_text(String(PRETRAINED_CASES))
    var c = PretrainedCase(text, id)
    require(c.sha256.byte_length() == 64, id + ": the prepared file's SHA-256 is not pinned in " + String(PRETRAINED_CASES)
            + " (null): prepare it with tests/custom_models/export_pretrained.py from the pinned sources, pin it, and put "
            + "it in the dataset store")
    var path = models_dir() + "/" + c.file
    require_file(path)  # absent: refused in words (the release pulls it from the dataset store)
    var actual = digest_bytes(read_bytes(path))
    require(actual == c.sha256, path + " is not the pinned prepared file: SHA-256 " + actual + ", pinned " + c.sha256)
    var kw = Kw()
    kw.put_text(String("source"), path)
    kw.put_text(String("numeric_mode"), String("identical"))
    if len(c.data_shape) > 0:
        var names = List[String]()
        var dims = List[Float64]()
        for k in range(len(c.data_shape)):  # small-loop(four dimensions)
            names.append(String("data.") + String(k))
            dims.append(Float64(c.data_shape[k]))
        kw.put_dict(String("shapes"), names, dims^)
    var held = List[Int]()
    try:
        var program = fn_state(String("import_model"), kw, String("program"))
        held.append(program)
        var block = _input_block(c)
        var output = prog_out(prog_run(program, block), 0)
        require(len(output) > 0, id + ": the imported network answered an empty output")
        got.put(id + ".output0", digest_bytes(output))
        print("release pretrained " + id + ": " + String(len(output)) + " output bytes, prepared file " + c.sha256)
        if _saves(text, id):
            _saved_and_verified(program, id, got)
    finally:
        free_all(held)


def check_pretrained() raises:
    """The six networks (each named in the one raised error when it fails), then THE SAME BITS ON EVERY COLUMN."""
    var failures = Failures()
    var got = Digests()
    var ids = pretrained_ids()
    for k in range(len(ids)):  # small-loop(six networks, one after another: module note)
        failures.ran += 1
        try:
            check_pretrained_model(ids[k], got)
        except error:
            failures.note(ids[k], error)
    failures.raise_if_any(String("release pretrained"))
    compare_with_reference(String("pretrained"), got,
                           String("the six pretrained networks (tests/native/release_pretrained.mojo): the SHA-256 "
                                  + "of each one's first output on its fixed input"))


def run_checks() raises:
    check_pretrained()
