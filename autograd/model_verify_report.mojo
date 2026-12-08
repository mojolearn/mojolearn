# SPDX-License-Identifier: Apache-2.0
"""THE MODEL VERIFICATION REPORT AND ITS COMPARISON, ONE BODY (lane custom-evidence, 2026-12-07; Andrew: everything
behind the C interface; the paper's custom-model evidence regenerated from the core).

A report (format "mojolearn-model-verify/1") says which model ran (the file's SHA-256, its kind and description
hash), on which inputs (each input's shape, dtype and FNV-1a64 digest) and what came out (each output's shape and
digest). Three writers produced it before this file, each with its own copy of the text:
  - autograd/program_save.mojo `program_save_verified` (Program.save's sidecar, the core's),
  - sequence/sequential_member.mojo `_save_path` (Sequential.save_checkpoint / export's sidecar, the core's),
  - bindings/sequential_checkpoint_door.mojo `_sidecar` (the Python door's Sequential sidecar).
All three now call `verify_report_text`; the verifier (core/model_verify_entry.mojo, `verify-model` through C) calls
it too, so a sidecar and the report it is compared with are written by the same function.

`verify_compare_text` is Python's `compare` (the old bindings/mojolearn/_verify_model.py at 838ad63a2e, moved here: the Python door
calls this body through the x_sequence binding, `verify_compare_py`): each output MATCH or DIFFER against the
expected report, and the notes that make the whole comparison DIFFER (another model file, another description,
other inputs, another probe graph, another output count). Its words are Python's, character for character.

CARE: verification tooling, once per save or per verify-model call: a few hundred bytes of text built and parsed
once. Nothing here is on a product path or inside a loop of one (the loops are over a model's inputs and outputs:
driver loops over model structure). No state. Host only (cpu-route: verification text over host digests).
"""
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_NUMBER, JSON_NULL, json_parse, json_member, json_kind,
    json_count, json_item, json_string,
)
from sequence.sequential_checkpoint_run import _quote

#: autograd/model_verify.mojo's report format word (FORMAT of the old bindings/mojolearn/_verify_model.py, at 838ad63a2e)
comptime VERIFY_REPORT_FORMAT = "mojolearn-model-verify/1"
#: the verdict words
comptime VERIFY_MATCH = "MATCH"
comptime VERIFY_DIFFER = "DIFFER"


struct VerifyGiven(Movable):
    """The inputs of a verify-model run read from a file (Python's `--inputs FILE.npz`), in the model's input order:
    each array's name, host address (borrowed: the caller keeps the decoded file alive across the run), element kind
    (core/cast_in.mojo CAST_KIND_*), item size, shape, NumPy dtype name (the report's "dtype") and byte count. Empty
    (`count() == 0`): the report's seeded inputs."""

    var path: String
    var names: List[String]
    var addresses: List[Int]
    var kinds: List[Int]
    var itemsizes: List[Int]
    var shapes: List[List[Int]]
    var dtypes: List[String]
    var nbytes: List[Int]

    def __init__(out self):
        self.path = String("")
        self.names = List[String]()
        self.addresses = List[Int]()
        self.kinds = List[Int]()
        self.itemsizes = List[Int]()
        self.shapes = List[List[Int]]()
        self.dtypes = List[String]()
        self.nbytes = List[Int]()

    def count(self) -> Int:
        return len(self.names)

    def refuse_count(self, n: Int) raises:
        """Python's `_load_inputs` refusal when the file holds another number of arrays than the model takes."""
        if self.count() != n:
            raise Error("ValueError: " + self.path + " holds " + String(self.count()) + " arrays; the model takes "
                        + String(n) + " inputs")


def verify_report_text(
    version: String, mode: String, vendor: String, platform: String, execution_device: String,
    file_name: String, kind: String, sha256: String, nbytes: Int, description_hash: String,
    source: String, seed: Int, graph_json: String, inputs_json: String, outputs_json: String,
) -> String:
    """One report as JSON text, ending in a newline (the sidecar's bytes). `inputs_json` / `outputs_json` are the
    entries of the two arrays without their brackets (`verify_array_entry`); `graph_json` is "" or the probe
    graph's member with its leading comma; `execution_device` "" leaves the member out (a sidecar written at save:
    the bytes the three earlier writers wrote); `source` is "seeded" (then `seed` is written) or "file"."""
    var report = String("{\"format\":") + _quote(String(VERIFY_REPORT_FORMAT)) + ",\"install\":{\"mojolearn_version\":"
    report += _quote(version) + ",\"numeric_mode\":" + _quote(mode)
    report += ",\"vendor\":" + _quote(vendor) + ",\"device\":" + _quote(vendor + " native executor")
    report += ",\"platform\":" + _quote(platform)
    if execution_device.byte_length() > 0:
        report += ",\"execution_device\":" + _quote(execution_device)
    report += "},\"model\":{\"file\":" + _quote(file_name) + ",\"kind\":" + _quote(kind)
    report += ",\"sha256\":" + _quote(sha256) + ",\"bytes\":" + String(nbytes)
    report += ",\"description_hash\":" + _quote(description_hash) + "},\"input_source\":" + _quote(source)
    if source == "seeded":
        report += ",\"seed\":" + String(seed)
    report += graph_json
    report += ",\"inputs\":[" + inputs_json + "],\"outputs\":[" + outputs_json + "]}\n"
    return report^


def verify_array_entry(name: String, shape: List[Int], dtype: String, id_range: Int, digest: String) -> String:
    """One entry of a report's inputs or outputs: name, shape, dtype ("" leaves it out: an output), the id range
    of a seeded id input (0 leaves it out) and the digest, in the order the sidecar writers wrote them."""
    var entry = String("{\"name\":") + _quote(name) + ",\"shape\":["
    for k in range(len(shape)):  # driver-loop: over one array's shape words (model structure)
        if k > 0:
            entry += ","
        entry += String(shape[k])
    entry += "]"
    if dtype.byte_length() > 0:
        entry += ",\"dtype\":" + _quote(dtype)
    if id_range > 0:
        entry += ",\"id_range\":" + String(id_range)
    entry += ",\"digest\":" + _quote(digest) + "}"
    return entry^


# ---------------------------------------------------------------- the comparison (Python's `compare`)


def _parse(text: String, mut doc: JsonDoc, what: String) raises -> Int:
    var raw = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one report, once per comparison)
        raw.append(view[i])
    try:
        return json_parse(doc, raw)
    except:
        raise Error("ValueError: the " + what + " is not JSON")


def _same(da: JsonDoc, a: Int, db: JsonDoc, b: Int) -> Bool:
    """Python's `==` of two parsed JSON values (an absent member is None): objects by their members whatever their
    order, arrays element by element, numbers by value where both are integers (Python's 3 == 3), else by token."""
    var ka = json_kind(da, a)
    var kb = json_kind(db, b)
    if ka != kb:
        return False
    if ka == JSON_OBJECT:
        if len(da.names[a]) != len(db.names[b]):
            return False
        for i in range(len(da.names[a])):  # small-loop(the members of one report object)
            if not _same(da, da.kids[a][i], db, json_member(db, b, da.names[a][i])):
                return False
        return True
    if ka == JSON_ARRAY:
        if json_count(da, a) != json_count(db, b):
            return False
        for i in range(json_count(da, a)):  # small-loop(the elements of one report array: a shape's words)
            if not _same(da, json_item(da, a, i), db, json_item(db, b, i)):
                return False
        return True
    if ka == JSON_STRING or ka == JSON_NUMBER:
        return da.text[a] == db.text[b]
    return True  # null, true, false: the kind is the value


def _text_or_none(doc: JsonDoc, node: Int) -> String:
    """Python's `str(value)` of a report member that should be a string: the string, "None" when absent or null,
    else the member's token."""
    if node < 0 or json_kind(doc, node) == JSON_NULL:
        return String("None")
    if json_kind(doc, node) == JSON_STRING:
        return json_string(doc, node)
    return doc.text[node].copy()


def _head16(text: String) -> String:
    """Python's `text[:16]` (the report's hex digests are ASCII)."""
    var view = text.as_bytes()
    if len(view) <= 16:
        return text.copy()
    var bytes = List[UInt8]()
    for i in range(16):  # small-loop(16 hex digits)
        bytes.append(view[i])
    return String(unsafe_from_utf8=bytes^)


def _py_repr(text: String) -> String:
    """Python's `repr` of a str, as the notes use it (`{name!r}`): single quotes, unless the text holds a single
    quote and no double quote; backslashes and the chosen quote escaped."""
    var single = text.find("'") >= 0
    var double = text.find("\"") >= 0
    var escaped = text.replace("\\", "\\\\")
    if single and not double:
        return "\"" + escaped + "\""
    return "'" + escaped.replace("'", "\\'") + "'"


def _member_or_empty(doc: JsonDoc, node: Int, name: String) -> Int:
    """Python's `d.get(name)` of a report object (-1: absent, read as None)."""
    if node < 0 or json_kind(doc, node) != JSON_OBJECT:
        return -1
    return json_member(doc, node, name)


def verify_compare_text(report: String, expect: String, expected_from: String) raises -> String:
    """Python's `compare(report, expect)` as JSON text: {"expected": <expected_from, or null when "">, "verdict":
    "MATCH" or "DIFFER", "outputs": [{"name", "digest", "expected", "verdict"}], "notes": [...]}: the --json
    payload's `comparison` member. The verdict is MATCH only when the model file, every input, the probe graph and
    every output are the expected ones. Refused (Python's ValueError words) when the expected report is not a
    model-verify report."""
    var dr = JsonDoc()
    var de = JsonDoc()
    var r = _parse(report, dr, "report")
    var e = _parse(expect, de, "expected report")
    if not (json_kind(de, e) == JSON_OBJECT and _text_or_none(de, json_member(de, e, "format")) == VERIFY_REPORT_FORMAT
            and json_kind(de, json_member(de, e, "format")) == JSON_STRING):
        raise Error("ValueError: the expected report is not a " + String(VERIFY_REPORT_FORMAT) + " report")
    var notes = List[String]()
    var m = json_member(dr, r, "model")
    var em = json_member(de, e, "model")
    var sha = _text_or_none(dr, _member_or_empty(dr, m, "sha256"))
    var esha = _text_or_none(de, _member_or_empty(de, em, "sha256"))
    if json_kind(de, _member_or_empty(de, em, "sha256")) != JSON_STRING or sha != esha:
        notes.append("the model file differs from the expected report's (sha256 " + _head16(sha) + "... vs "
                     + _head16(esha) + "...)")
    if not _same(dr, _member_or_empty(dr, m, "description_hash"), de, _member_or_empty(de, em, "description_hash")):
        notes.append("the model description differs from the expected report's")
    var ins = json_member(dr, r, "inputs")
    var eins = json_member(de, e, "inputs")
    var n_in = json_count(dr, ins)
    var n_ein = json_count(de, eins) if json_kind(de, eins) == JSON_ARRAY else 0
    if n_in != n_ein:
        notes.append("the model takes " + String(n_in) + " inputs; the expected report has " + String(n_ein))
    for k in range(min(n_in, n_ein)):  # driver-loop: over the model's inputs (model structure)
        var a = json_item(dr, ins, k)
        var b = json_item(de, eins, k)
        if (not _same(dr, json_member(dr, a, "shape"), de, _member_or_empty(de, b, "shape"))
                or not _same(dr, json_member(dr, a, "dtype"), de, _member_or_empty(de, b, "dtype"))
                or not _same(dr, json_member(dr, a, "digest"), de, _member_or_empty(de, b, "digest"))):
            notes.append("input " + _py_repr(json_string(dr, json_member(dr, a, "name")))
                         + " differs from the expected report's")
    if not _same(dr, json_member(dr, r, "graph"), de, json_member(de, e, "graph")):
        notes.append("the probe graph differs from the expected report's")
    var outs = json_member(dr, r, "outputs")
    var eouts = json_member(de, e, "outputs")
    var n_out = json_count(dr, outs)
    var n_eout = json_count(de, eouts) if json_kind(de, eouts) == JSON_ARRAY else 0
    if n_out != n_eout:
        notes.append("the model has " + String(n_out) + " outputs; the expected report has " + String(n_eout))
    var rows = String("[")
    var all_match = True
    for k in range(n_out):  # driver-loop: over the model's outputs (model structure)
        var y = json_item(dr, outs, k)
        var b = json_item(de, eouts, k) if k < n_eout else -1
        var same = (_same(dr, json_member(dr, y, "shape"), de, _member_or_empty(de, b, "shape"))
                    and _same(dr, json_member(dr, y, "digest"), de, _member_or_empty(de, b, "digest")))
        if not same:
            all_match = False
        var expected_node = _member_or_empty(de, b, "digest")
        var expected = String("null")
        if json_kind(de, expected_node) == JSON_STRING:
            expected = _quote(json_string(de, expected_node))
        elif expected_node >= 0 and json_kind(de, expected_node) != JSON_NULL:
            expected = de.text[expected_node].copy()
        if k > 0:
            rows += ","
        rows += ("{\"name\":" + _quote(json_string(dr, json_member(dr, y, "name"))) + ",\"digest\":"
                 + _quote(json_string(dr, json_member(dr, y, "digest"))) + ",\"expected\":" + expected
                 + ",\"verdict\":" + _quote(String(VERIFY_MATCH) if same else String(VERIFY_DIFFER)) + "}")
    rows += "]"
    var verdict = String(VERIFY_MATCH) if (len(notes) == 0 and all_match) else String(VERIFY_DIFFER)
    var text = String("{\"expected\":")
    text += _quote(expected_from) if expected_from.byte_length() > 0 else String("null")
    text += ",\"verdict\":" + _quote(verdict) + ",\"outputs\":" + rows + ",\"notes\":["
    for k in range(len(notes)):  # small-loop(the comparison's notes: at most a few per input)
        if k > 0:
            text += ","
        text += _quote(notes[k])
    text += "]}"
    return text^


def verify_payload_text(report: String, comparison: String) -> String:
    """The --json payload: the report's members, then `comparison` ("" leaves it out). `report` ends "}\\n"."""
    var body = report.strip()
    if comparison.byte_length() == 0:
        return String(body)
    var view = String(body)
    # drop the report's closing brace, append the comparison member, close again
    var bytes = List[UInt8]()
    var raw = view.as_bytes()
    for i in range(len(raw) - 1):  # small-loop(the bytes of one report)
        bytes.append(raw[i])
    return String(unsafe_from_utf8=bytes^) + ",\"comparison\":" + comparison + "}"
