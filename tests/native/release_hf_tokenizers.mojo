# SPDX-License-Identifier: Apache-2.0
"""PUBLIC HUGGING FACE TOKENIZER.JSON FILES AGAINST HUGGING FACE'S OWN IDS, THROUGH THE C FUNCTIONS (2026-12-16; suite
module, no `main`: the release check tests/native/release_hf_tokenizers_check.mojo runs it). The table is
tests/custom_models/hf_tokenizers.json; on the linked column's library:

  THE FILES: the reference answers ("reference" "file", expected.json made with Hugging Face's library) and each model's
    "file", in the models directory (MOJOLEARN_PRETRAINED_DIR, default $HOME/.cache/mojolearn-evidence/custom_models,
    as tests/native/release_pretrained.mojo), each with the table's pinned "sha256". None is committed: at the release
    they come from the dataset store (tools/dataset_store.sh pull models/custom_models/<file>), where they were put
    once from the table's URLs. An absent file, an unpinned SHA-256 (null) or a different one fails the check (red,
    never skipped).
  THE IDS: for every model of the table's "models", Tokenizer.from_pretrained(file), then for every case of that
    model in the reference answers ("cases" -> model -> [{"text", "ids", "decoded"}]) encode(text,
    add_special_tokens False; allow_special at its default, True, as a Hugging Face user calls it) must give exactly
    the case's ids: the ids Hugging Face's library gave (tokenizers 0.22.2). Correctness evidence from an outside
    answer, not a same-bits reference: every column must give these ids.
  THE TEXT BACK: decode(ids) must give the case's "decoded", Hugging Face's decode of the same ids.

Light: thirteen tokenizers (1 to 17 MB each), 31 short texts each; one model after another, each freed before the
next. JSON through the core's own reader (core/native_json_value.mojo).
"""
from checks.native_tests.testsuite_base import require
from core.native_json_value import (
    JsonDoc, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse, json_member, json_count, json_item, json_number_int,
)
from native.parity_b_common import Kw, Failures, pb_new, pb_free, ResultArray
from native.parity_c_common import Block, field_at, kw_text, ints1, call0
from native.parity_c_common2 import method_call, text_field, i64_bytes
from native.parity_a_files import read_bytes
from native.release_common import require_file, digest_bytes, column_name
from native.release_pretrained import models_dir
from mojo_api.values import MemberMatrix
from mojo_api.capi_extern import MEMBER_I64

comptime HF_TOKENIZER_CASES = "tests/custom_models/hf_tokenizers.json"


def _doc(path: String, mut doc: JsonDoc) raises -> Int:
    var root = json_parse(doc, read_bytes(path))
    require(root >= 0 and doc.kind[root] == JSON_OBJECT, path + " is not a JSON object")
    return root


def _text(doc: JsonDoc, node: Int, key: String, where: String) raises -> String:
    """The string member `key` of `node`; "" when absent or null."""
    var v = json_member(doc, node, key)
    if v < 0 or doc.kind[v] != JSON_STRING:
        return String("")
    return doc.text[v].copy()


def _pinned_file(doc: JsonDoc, node: Int, what: String) raises -> String:
    """The path of a table entry's "file" in the models directory, checked against its pinned "sha256"."""
    var file = _text(doc, node, String("file"), what)
    require(file.byte_length() > 0, what + ": no file in " + String(HF_TOKENIZER_CASES))
    var pinned = _text(doc, node, String("sha256"), what)
    require(pinned.byte_length() == 64, what + ": the SHA-256 of " + file + " is not pinned in "
            + String(HF_TOKENIZER_CASES) + " (null): fetch it from the table's URL, pin its SHA-256 and put it in "
            + "the dataset store")
    var path = models_dir() + "/" + file
    require_file(path)
    var actual = digest_bytes(read_bytes(path))
    require(actual == pinned, path + " is not the pinned file: SHA-256 " + actual + ", pinned " + pinned)
    return path^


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


def check_hf_tokenizer(id: String, path: String, ref: JsonDoc, cases: Int) raises:
    """One model (module note THE IDS, THE TEXT BACK) over its `cases` (the reference's array); every differing case
    named in the one raised error."""
    require(cases >= 0 and ref.kind[cases] == JSON_ARRAY, id + ": the reference answers hold no cases for it")
    var tok = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", path))
    var wrong = String("")
    var count = json_count(ref, cases)
    try:
        for c in range(count):  # small-loop(the model's cases, about thirty)
            var entry = json_item(ref, cases, c)
            var text = _text(ref, entry, String("text"), id)
            var decoded = _text(ref, entry, String("decoded"), id)
            var want_node = json_member(ref, entry, String("ids"))
            require(want_node >= 0 and ref.kind[want_node] == JSON_ARRAY, id + ": case " + String(c) + " has no ids")
            var want = List[Int](capacity=json_count(ref, want_node))
            for i in range(json_count(ref, want_node)):  # small-loop(a case's ids)
                want.append(json_number_int(ref, json_item(ref, want_node, i)))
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
                wrong += "\n  case " + String(c) + ": ids " + _shown(got) + ", Hugging Face's " + _shown(want)
            elif len(want) > 0:
                var raw = i64_bytes(want)
                var block = Block()
                block.raw(raw, MEMBER_I64, ints1(len(want)))
                var back = text_field(method_call(tok, String("decode"), MemberMatrix(), MemberMatrix(), Kw(), block,
                                                  False), String("text"))
                if back != decoded:
                    wrong += "\n  case " + String(c) + ": decode gives other text than Hugging Face's"
    finally:
        pb_free(tok)
    require(count > 0, id + ": the reference answers hold no case")
    require(wrong.byte_length() == 0, id + " on the " + column_name() + " column differs from Hugging Face's ids:"
            + wrong)
    print("release hf tokenizers " + id + ": " + String(count) + " cases equal to Hugging Face's ids")


def check_hf_tokenizers() raises:
    """Every model of the table (each named in the one raised error when it fails)."""
    var table = JsonDoc()
    var root = _doc(String(HF_TOKENIZER_CASES), table)
    var reference = json_member(table, root, String("reference"))
    var ref = JsonDoc()
    var ref_root = _doc(_pinned_file(table, reference, String("reference answers")), ref)
    var by_model = json_member(ref, ref_root, String("cases"))
    var models = json_member(table, root, String("models"))
    require(models >= 0 and table.kind[models] == JSON_OBJECT and json_count(table, models) > 0,
            String(HF_TOKENIZER_CASES) + " has no models")
    var failures = Failures()
    for k in range(json_count(table, models)):  # small-loop(the table's models, one after another)
        var id = table.names[models][k].copy()
        failures.ran += 1
        try:
            var path = _pinned_file(table, json_item(table, models, k), id)
            check_hf_tokenizer(id, path, ref, json_member(ref, by_model, id))
        except error:
            failures.note(id, error)
    failures.raise_if_any(String("release hf tokenizers"))


def run_checks() raises:
    check_hf_tokenizers()
