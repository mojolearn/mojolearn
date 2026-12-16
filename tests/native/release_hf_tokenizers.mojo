# SPDX-License-Identifier: Apache-2.0
"""PUBLIC HUGGING FACE TOKENIZER.JSON FILES AGAINST HUGGING FACE'S OWN IDS, THROUGH THE C FUNCTIONS (2026-12-16; suite
module, no `main`: the release check tests/native/release_hf_tokenizers_check.mojo runs it). The table is
tests/custom_models/hf_tokenizers.json; for each model of its "models", on the linked column's library:

  THE FILE: "file" in the models directory (MOJOLEARN_PRETRAINED_DIR, default $HOME/.cache/mojolearn-evidence/
    custom_models, as tests/native/release_pretrained.mojo), its SHA-256 the table's pinned "sha256". The files are
    never committed: at the release they come from the dataset store (tools/dataset_store.sh pull
    models/custom_models/<file>), where they were put once from the pinned URL. An absent file, an unpinned SHA-256
    (null) or a different one fails the check (red, never skipped).
  THE IDS: Tokenizer.from_pretrained(file), then for every case encode(text, add_special_tokens False;
    allow_special left at its default, True, as a Hugging Face user calls it) must give exactly the case's ids for that model: the ids Hugging Face's library gave
    (tokenizers 0.22.2, the table's "reference"). Correctness evidence from an outside answer, not a same-bits
    reference: every column must give these ids.
  THE TEXT BACK: decode(ids) must give the text again, or the case's "decoded_<model>" where Hugging Face's decode
    differs (the NFC normalizer composes what the text decomposed).

Light: two tokenizers (about 2 MB each), 31 short texts; one model after another, each freed before the next.
"""
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, ResultArray
from native.parity_c_common import Block, field_at, kw_text, ints1, call0
from native.parity_c_common2 import method_call, text_field, i64_bytes
from native.parity_a_files import read_bytes
from native.release_common import read_text, require_file, digest_bytes, column_name
from native.release_pretrained import models_dir
from mojo_api.values import MemberMatrix
from mojo_api.capi_extern import MEMBER_I64

comptime HF_TOKENIZER_CASES = "tests/custom_models/hf_tokenizers.json"


def hf_tokenizer_ids() -> List[String]:
    var ids: List[String] = ["smollm2_135m", "mamba_130m_hf"]
    return ids^


def _hex(c: Int) raises -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    if c >= 65 and c <= 70:
        return c - 55
    raise Error(String(HF_TOKENIZER_CASES) + ": a \\u escape holds a byte that is no hex digit")


def _json_string_at(text: String, quote: Int) raises -> Tuple[String, Int]:
    """The JSON string whose opening quote is at byte `quote`: its value (escapes \\n \\t \\r \\" \\\\ \\/ and
    \\uXXXX of the Basic Multilingual Plane; other characters as UTF-8 bytes) and the byte after its closing quote."""
    var b = text.as_bytes()
    var acc = String("")
    var run = quote + 1  # the start of a run of plain bytes
    var i = quote + 1
    while i < len(b):  # small-loop(one short text)
        var c = Int(b[i])
        if c == 0x22:
            acc += String(text[byte=run:i])
            return (acc^, i + 1)
        if c == 0x5C:
            acc += String(text[byte=run:i])
            var e = Int(b[i + 1])
            if e == 0x6E:
                acc += "\n"
            elif e == 0x74:
                acc += "\t"
            elif e == 0x72:
                acc += "\r"
            elif e == 0x22 or e == 0x5C or e == 0x2F:
                acc += chr(e)
            elif e == 0x75:
                var cp = (_hex(Int(b[i + 2])) << 12) | (_hex(Int(b[i + 3])) << 8) | (_hex(Int(b[i + 4])) << 4) | _hex(Int(b[i + 5]))
                acc += chr(cp)
                i += 4
            else:
                raise Error(String(HF_TOKENIZER_CASES) + ": an escape it does not read at byte " + String(i))
            i += 2
            run = i
            continue
        i += 1
    raise Error(String(HF_TOKENIZER_CASES) + ": a string is not closed")


def _value_text(text: String, start: Int, stop: Int, key: String) raises -> String:
    """The string value of `"key": "..."` between `start` and `stop`; "" when the key is absent there; refused
    when it is null and the caller needs it (the SHA-256: an unpinned file fails the check)."""
    var at = text.find("\"" + key + "\": ", start)
    if at < 0 or at >= stop:
        return String("")
    var v = at + key.byte_length() + 4
    if String(text[byte=v:v + 4]) == "null":
        return String("")
    require(String(text[byte=v:v + 1]) == "\"", String(HF_TOKENIZER_CASES) + ": " + key + " is not a string")
    return _json_string_at(text, v)[0]


def _ints_between(text: String, start: Int, stop: Int, key: String) raises -> List[Int]:
    """The integer array `"key": [...]` between `start` and `stop` (required)."""
    var at = text.find("\"" + key + "\": [", start)
    require(at >= 0 and at < stop, String(HF_TOKENIZER_CASES) + ": a case has no ids for " + key)
    var first = text.find("[", at) + 1
    var last = text.find("]", first)
    var parts = String(text[byte=first:last]).split(",")
    var acc = List[Int]()
    for i in range(len(parts)):  # small-loop(a case's ids)
        var word = String(String(parts[i]).strip())
        if word.byte_length() > 0:
            acc.append(Int(atol(word)))
    return acc^


def _ids_of(raw: List[UInt8]) -> List[Int]:
    """encode's I64 ids, little-endian words."""
    var out = List[Int](capacity=len(raw) // 8)
    for i in range(len(raw) // 8):  # small-loop(a case's ids)
        var v = 0
        for k in range(8):  # small-loop(eight bytes)
            v |= Int(raw[8 * i + k]) << (8 * k)
        out.append(v)
    return out^


def _shown(ids: List[Int]) -> String:
    var s = String("[")
    for i in range(len(ids)):  # small-loop(a case's ids)
        if i > 0:
            s += ", "
        s += String(ids[i])
    return s + "]"


def check_hf_tokenizer(id: String) raises:
    """One model of the table (module note THE FILE, THE IDS, THE TEXT BACK); every differing case named in the one
    raised error."""
    var table = read_text(String(HF_TOKENIZER_CASES))
    var models = table.find("\"models\": {")
    require(models >= 0, String(HF_TOKENIZER_CASES) + " has no models table")
    var row = table.find("\"" + id + "\": {", models)
    require(row >= 0, String(HF_TOKENIZER_CASES) + " has no model " + id)
    var row_end = table.find("}", row)
    var file = _value_text(table, row, row_end, String("file"))
    var pinned = _value_text(table, row, row_end, String("sha256"))
    require(pinned.byte_length() == 64, id + ": the tokenizer.json's SHA-256 is not pinned in " + String(HF_TOKENIZER_CASES)
            + " (null): fetch it from the table's URL, pin its SHA-256 and put it in the dataset store")
    var path = models_dir() + "/" + file
    require_file(path)
    var actual = digest_bytes(read_bytes(path))
    require(actual == pinned, path + " is not the pinned tokenizer.json: SHA-256 " + actual + ", pinned " + pinned)
    var tok = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", path))
    var wrong = String("")
    var count = 0
    try:
        var at = table.find("\"cases\": [")
        require(at >= 0, String(HF_TOKENIZER_CASES) + " has no cases")
        while True:  # small-loop(the table's cases, about thirty)
            var start = table.find("{\"text\": ", at)
            if start < 0:
                break
            var stop = table.find("\n", start)
            if stop < 0:
                stop = table.byte_length()
            var text = _json_string_at(table, start + 9)[0]
            var want = _ints_between(table, start, stop, id)
            var decoded = _value_text(table, start, stop, String("decoded_") + id)
            if decoded.byte_length() == 0:
                decoded = text.copy()
            var kw = kw_text("text", text)
            kw.put_bool("add_special_tokens", False)
            var fields = call0(tok, String("encode"), kw)
            var f = field_at(fields, String("ids"))
            require(f >= 0, id + ": encode answered no ids")
            var got = _ids_of(fields[f].data)
            var same = len(got) == len(want)
            if same:
                for i in range(len(want)):  # small-loop(a case's ids)
                    if got[i] != want[i]:
                        same = False
            if not same:
                wrong += "\n  case " + String(count) + ": ids " + _shown(got) + ", Hugging Face's " + _shown(want)
            elif len(want) > 0:
                var raw = i64_bytes(want)
                var block = Block()
                block.raw(raw, MEMBER_I64, ints1(len(want)))
                var back = text_field(method_call(tok, String("decode"), MemberMatrix(), MemberMatrix(), Kw(), block,
                                                  False), String("text"))
                if back != decoded:
                    wrong += "\n  case " + String(count) + ": decode gives other text than Hugging Face's"
            count += 1
            at = stop
    finally:
        pb_free(tok)
    require(count > 0, String(HF_TOKENIZER_CASES) + " holds no case")
    require(wrong.byte_length() == 0, id + " on the " + column_name() + " column differs from Hugging Face's ids:"
            + wrong)
    print("release hf tokenizers " + id + ": " + String(count) + " cases equal to Hugging Face's ids")


def check_hf_tokenizers() raises:
    """Every model of the table (each named in the one raised error when it fails)."""
    var failures = Failures()
    var ids = hf_tokenizer_ids()
    for k in range(len(ids)):  # small-loop(the table's models, one after another)
        failures.ran += 1
        try:
            check_hf_tokenizer(ids[k])
        except error:
            failures.note(ids[k], error)
    failures.raise_if_any(String("release hf tokenizers"))


def run_checks() raises:
    check_hf_tokenizers()
