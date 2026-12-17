# SPDX-License-Identifier: Apache-2.0
"""PUBLIC HUGGING FACE TOKENIZER.JSON FILES AGAINST HUGGING FACE'S OWN IDS, THROUGH THE C FUNCTIONS (2026-12-16; suite
module, no `main`: the release check tests/native/release_hf_tokenizers_check.mojo runs it). The table is
tests/custom_models/hf_tokenizers.json; on the linked column's library:

  THE FILES: the reference answers ("reference" and "reference2" "file", made with Hugging Face's library) and each model's
    "file", in the models directory (MOJOLEARN_PRETRAINED_DIR, default $HOME/.cache/mojolearn-evidence/custom_models,
    as tests/native/release_pretrained.mojo), each with the table's pinned "sha256". None is committed: at the release
    they come from the dataset store (tools/dataset_store.sh stage-release, before the job), where they were put
    once from the table's URLs. An absent file, an unpinned SHA-256 (null) or a different one fails the check (red,
    never skipped).
  THE IDS: for every model of the table's "models", Tokenizer.from_pretrained(file), then for every case of that
    model in the reference answers ("cases" -> model -> [{"text", "ids", "decoded"}]) encode(text,
    add_special_tokens False; allow_special at its default, True, as a Hugging Face user calls it) must give exactly
    the case's ids: the ids Hugging Face's library gave (tokenizers 0.22.2). Correctness evidence from an outside
    answer, not a same-bits reference: every column must give these ids.
  THE TEXT BACK: decode(ids) must give the case's "decoded", Hugging Face's decode of the same ids.

  WITH SPECIAL TOKENS: where a case has "ids_special", encode(text, add_special_tokens True) must give them.
Light: thirty-one tokenizers (1 to 17 MB each), 31 or 51 short texts each; one model after another, each freed before
the next. JSON through the core's own reader (core/native_json_value.mojo).
"""
from checks.native_tests.testsuite_base import require
from core.native_json_value import (
    JsonDoc, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse, json_member, json_count, json_item, json_number_int,
)
from native.parity_b_common import Kw, Failures, pb_new, pb_free, ResultArray
from native.parity_c_common import Block, field_at, kw_text, ints1, call0
from native.parity_c_common2 import method_call, text_field, i64_bytes, utf8_bytes
from native.parity_a_files import read_bytes
from native.release_common import require_file, digest_bytes, column_name
from native.release_pretrained import models_dir
from mojo_api.values import MemberMatrix
from mojo_api.capi_extern import MEMBER_I64, MEMBER_U8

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


def _encoded(tok: Int, text: String, special: Bool, id: String) raises -> List[Int]:
    var raw = utf8_bytes(text)
    var nul = False
    for i in range(len(raw)):  # small-loop(a case's bytes)
        if raw[i] == 0:
            nul = True
    var kw = Kw()
    if not nul:
        kw = kw_text("text", text)
    kw.put_bool("add_special_tokens", special)
    var fields: List[ResultArray]
    if nul:  # a C string ends at its NUL: the text goes as its bytes
        var block = Block()
        block.raw(raw, MEMBER_U8, ints1(len(raw)))
        fields = method_call(tok, String("encode"), MemberMatrix(), MemberMatrix(), kw, block, False)
    else:
        fields = call0(tok, String("encode"), kw)
    var f = field_at(fields, String("ids"))
    require(f >= 0, id + ": encode answered no ids")
    return _ids_of(fields[f].data)


def _same_ids(got: List[Int], want: List[Int]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(want)):  # small-loop(a case's ids)
        if got[i] != want[i]:
            return False
    return True


def _case_ids(answers: JsonDoc, entry: Int, key: String, mut ids: List[Int]) raises -> Bool:
    """The case's list of that name; False when it has none."""
    var node = json_member(answers, entry, key)
    if node < 0 or answers.kind[node] != JSON_ARRAY:
        return False
    for i in range(json_count(answers, node)):  # small-loop(a case's ids)
        ids.append(json_number_int(answers, json_item(answers, node, i)))
    return True


def check_hf_tokenizer(id: String, path: String, answers: JsonDoc, cases: Int) raises:
    """One model (module note THE IDS, THE TEXT BACK) over its `cases` (the reference's array); every differing case
    named in the one raised error."""
    require(cases >= 0 and answers.kind[cases] == JSON_ARRAY, id + ": the reference answers hold no cases for it")
    var tok = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", path))
    var wrong = String("")
    var count = json_count(answers, cases)
    try:
        for c in range(count):  # small-loop(the model's cases, about thirty)
            var entry = json_item(answers, cases, c)
            var text = _text(answers, entry, String("text"), id)
            var decoded = _text(answers, entry, String("decoded"), id)
            var want = List[Int]()
            require(_case_ids(answers, entry, String("ids"), want), id + ": case " + String(c) + " has no ids")
            var got = _encoded(tok, text, False, id)
            if not _same_ids(got, want):
                wrong += "\n  case " + String(c) + ": ids " + _shown(got) + ", Hugging Face's " + _shown(want)
            elif len(want) > 0:
                var raw = i64_bytes(want)
                var block = Block()
                block.raw(raw, MEMBER_I64, ints1(len(want)))
                var back = text_field(method_call(tok, String("decode"), MemberMatrix(), MemberMatrix(), Kw(), block,
                                                  False), String("text"))
                if back != decoded:
                    wrong += "\n  case " + String(c) + ": decode gives other text than Hugging Face's"
            var special = List[Int]()
            if _case_ids(answers, entry, String("ids_special"), special):
                got = _encoded(tok, text, True, id)
                if not _same_ids(got, special):
                    wrong += ("\n  case " + String(c) + ": with special tokens " + _shown(got) + ", Hugging Face's "
                              + _shown(special))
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
    var answers = JsonDoc()
    var answers_root = _doc(_pinned_file(table, reference, String("reference answers")), answers)
    var by_model = json_member(answers, answers_root, String("cases"))
    var answers2 = JsonDoc()
    var answers2_root = _doc(_pinned_file(table, json_member(table, root, String("reference2")), String("reference answers 2")), answers2)
    var by_model2 = json_member(answers2, answers2_root, String("cases"))
    var models = json_member(table, root, String("models"))
    require(models >= 0 and table.kind[models] == JSON_OBJECT and json_count(table, models) > 0,
            String(HF_TOKENIZER_CASES) + " has no models")
    var failures = Failures()
    for k in range(json_count(table, models)):  # small-loop(the table's models, one after another)
        var id = table.names[models][k].copy()
        failures.ran += 1
        try:
            var path = _pinned_file(table, json_item(table, models, k), id)
            # every reference that holds the model
            var first = json_member(answers, by_model, id)
            var second = json_member(answers2, by_model2, id)
            require(first >= 0 or second >= 0, id + ": no reference holds it")
            if first >= 0:
                check_hf_tokenizer(id, path, answers, first)
            if second >= 0:
                check_hf_tokenizer(id, path, answers2, second)
        except error:
            failures.note(id, error)
    failures.raise_if_any(String("release hf tokenizers"))


def run_checks() raises:
    check_hf_tokenizers()
