# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`models.Tokenizer` IN CORE (lane lm3b, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.7): the Hugging Face
byte-level BPE tokenizer (bindings/mojolearn/models/tokenizer.py) with its tokenizer.json reading, its template and its
NFC normalization in Mojo, over the core BPE bodies the Python door already calls (tokenizer/vocab.mojo
`VocabTokenizer`, tokenizer/impl/tokenizer_host_shell_impl.mojo).

WHAT THE DOOR DOES AND WHERE IT IS HERE (bindings/tokenizer_public_native_door.mojo):

  door                                         core (this file)
  `vocab_pretrained_public_binding` :1896      `hf_tok_from_pretrained`: the directory / file rule, its refusals
  `vocab_json_public_binding` :1777            `hf_tok_from_json`: the model / decoder / normalizer / pre_tokenizer /
                                               added_tokens / post_processor / tokenizer_config reading, in the door's
                                               order and words, over the core's JSON document
  `_vocab_config_pattern` :1731                `_config_pattern` (the spellings: the core's generated pattern table,
                                               core/import_formats_table.mojo, the rows Python's PATTERNS holds)
  `_table_from_spelled` :1256                  `_table_from_spelled` (SpelledVocab / SpelledMerges filled from JSON)
  `_vocab_settle` :1398, `_vocab_finish` :1463 `_settle`, `_finish`
  `_vocab_init` :1486                          `hf_tok_from_tokens` (the constructor over token and merge bytes)
  `_vocab_encode` :1522 (unicodedata NFC)      `hf_tok_encode` (tokenizer/impl/unicode_nfc.mojo: the core's NFC over
                                               tables generated from the pinned unicodedata)
  `_vocab_decode` :1632, `_vocab_pretokenize`  `hf_tok_decode`, `hf_tok_pretokenize`
  `tokenizer_vocab_fingerprint` :1692          `hf_tok_fingerprint`
  device='gpu' (`_vocab_gpu_load`, encode /    a GPU library's tables uploaded once (tokenizer/gpu/vocab_gpu.mojo), its
  decode on the device)                        encode and decode on the device; the CPU library the host bodies

Typed Mojo, no module state. Cost (AGENTS.md "Care"): the tokenizer.json is read and parsed once per load, the tables
built once; per encode one copy of the text (the door's `_bytes` copies it too), NFC only when the file names it and
the text is not ASCII, one host or device call; per decode one pass. Serial by nature: one file, one text per call.
"""
from std.memory import alloc
from std.os.path import isdir, isfile
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_route_rule import MEMBER_ROUTE_CPU_FORWARD_TEXT  # lane dev-cpu-audit: the shared device words
from core.device_route import DEVICE_GPU_ABSENT_TEXT
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
    json_parse, json_member, json_count, json_item, json_number_int,
)
from core.import_formats_table import import_tokenizer_spelling_row, import_tokenizer_pattern
from tokenizer.encoding import string_bytes
from tokenizer.impl.byte_unicode import codepoint_to_byte
from tokenizer.impl.unicode_class import builtin_unicode_classes, UNICODE_VERSION_PINNED
from tokenizer.impl.unicode_nfc import NfcTables, nfc_tables, nfc_is_ascii, nfc_normalize
from tokenizer.impl.vocab_build import MergeCheck, check_loose, has_loose, pair_tables, table_from_tokens, unspell_error
from tokenizer.impl.tokenizer_host_shell_impl import (
    SpelledVocab, SpelledMerges, SPELLED_OK, SPELLED_BAD_ID, SPELLED_NOT_STR, SPELLED_RAISED, SPELLED_NOT_PAIR,
    SPELLED_NOT_LEVEL, spelled_vocab_tokens, spelled_merges_list, vocab_check_pairs, vocab_encode_ids,
    vocab_decode_ids, vocab_ids_sabotage, vocab_fingerprint_hex, tokenizer_append_bytes,
)
from tokenizer.tokenizer_text import utf8_decode_into, utf8_policy_code, UTF8_POLICY_TEXT
from core.py_str_repr import py_str_repr
from tokenizer.tokenizer_json_repr import _json_value_repr  # lane untangle-nn: the word only, not the member
from tokenizer.vocab import VocabTokenizer, SP_LSTRIP, SP_RSTRIP
from tokenizer.gpu.vocab_gpu import vocab_gpu_load_tokenizer, vocab_gpu_free, vocab_gpu_encode, vocab_gpu_decode
from tokenizer.impl.pretokenize import DIGITS_NONE, DIGITS_INDIVIDUAL, DIGITS_CONTIGUOUS


struct HfTokenizer(Movable):
    """One models.Tokenizer: the BPE tables, its settings (the door's fields), the NFC tables when the file names an NFC
    normalizer, and a GPU library's device tables."""
    var tok: VocabTokenizer
    var pattern: String
    var pattern_code: Int
    var nfc: Bool
    var tables: NfcTables
    var source: String
    var added_names: List[String]
    var added_ids: List[Int]
    var bos_ids: List[Int]
    var eos_ids: List[Int]
    var bos_token_id: Int        # -1: None
    var eos_token_id: Int
    var device: String           # as given: "" (None), "cpu", "gpu"
    var gpu_table: Int
    var n_ranks: Int
    var n_vocab: Int
    var max_bytes: Int
    var trunc_max: Int           # the file's truncation max_length, -1 none
    var trunc_left: Bool         # its direction Left (keep the tail)

    def __init__(out self, var tok: VocabTokenizer):
        self.tok = tok^
        self.pattern = String()
        self.pattern_code = 0
        self.nfc = False
        self.tables = NfcTables()
        self.source = String()
        self.added_names = List[String]()
        self.added_ids = List[Int]()
        self.bos_ids = List[Int]()
        self.eos_ids = List[Int]()
        self.bos_token_id = -1
        self.eos_token_id = -1
        self.device = String()
        self.gpu_table = 0
        self.n_ranks = 0
        self.n_vocab = 0
        self.max_bytes = 0
        self.trunc_max = -1
        self.trunc_left = False


def hf_tok_release(mut t: HfTokenizer):
    """A GPU library's device tables freed (the tokenizer's free; best effort)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if t.gpu_table != 0:
            try:
                vocab_gpu_free(t.gpu_table)
            except:
                pass
            t.gpu_table = 0


struct HfTokSettings(Copyable, Movable):
    """The constructor's eight options (`_vocab_settle`'s `options` tuple)."""
    var pattern: String
    var digits: Int              # tokenizer/impl/pretokenize.mojo DIGITS_*: a Digits step before the cut
    var added_names: List[String]
    var added_ids: List[Int]
    var added_special: List[Bool]  # False: matched in every text (tokenizer.json "special": false)
    var added_strip: List[Int]     # tokenizer/vocab.mojo SP_LSTRIP | SP_RSTRIP per token (tokenizer.json only)
    var normalizer: String       # "" None, else its text
    var bos_ids: List[Int]
    var eos_ids: List[Int]
    var ignore_merges: Bool
    var source: String
    var device: String

    def __init__(out self):
        self.pattern = String()
        self.digits = DIGITS_NONE
        self.added_names = List[String]()
        self.added_ids = List[Int]()
        self.added_special = List[Bool]()
        self.added_strip = List[Int]()
        self.normalizer = String()
        self.bos_ids = List[Int]()
        self.eos_ids = List[Int]()
        self.ignore_merges = False
        self.source = String("<tokens>")
        self.device = String()


def hf_tok_device(device: String) raises:
    """`device=` (the door's `_vocab_device`): None, 'cpu' or 'gpu'; a device another library serves refused naming
    it (one library per column)."""
    if device != "" and device != "cpu" and device != "gpu":
        raise Error("ValueError: device must be 'gpu', 'cpu' or None, got '" + device + "'")
    # lane dev-cpu-audit (2026-12-09, brief item C): the shared words, so device='cpu' on a GPU library is SERVED (the
    # words carry MEMBER_ROUTE_CPU_FORWARD_MARK: the C root forwards a construction, load or function call that
    # refuses in them to the CPU column's library beside it) and 'gpu' on the CPU column is the absent-GPU refusal.
    # Were refusals in words of their own that no C entry forwarded.
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if device == "gpu":
            raise Error(String(DEVICE_GPU_ABSENT_TEXT))
    else:
        if device == "cpu":
            raise Error(String(MEMBER_ROUTE_CPU_FORWARD_TEXT))


def _pattern_code(name: String) raises -> Int:
    """`_vocab_pattern` :1387."""
    if name == "gpt2":
        return 0
    if name == "llama3":
        return 1
    if name == "qwen2":
        return 2
    raise Error("ValueError: tokenizer unknown pattern " + name)


def _settle(s: HfTokSettings) raises:
    """`_vocab_settle` :1398-1435: the device first, the pattern, the normalizer, the added tokens."""
    hf_tok_device(s.device)
    _ = _pattern_code(s.pattern)
    if s.normalizer != "" and s.normalizer != "NFC":
        raise Error("ValueError: tokenizer normalizer must be null or NFC")
    var seen = Dict[Int, Bool]()
    for k in range(len(s.added_names)):  # small-loop(the added tokens: configuration entries)
        if s.added_names[k].byte_length() == 0 or s.added_ids[k] < 0:
            raise Error("ValueError: added token requires nonempty str and nonnegative int")
        if s.added_ids[k] in seen:
            raise Error("ValueError: added tokens share an id")
        seen[s.added_ids[k]] = True


def _finish(var tok: VocabTokenizer, s: HfTokSettings) raises -> HfTokenizer:
    """`_vocab_finish` :1463-1483: the added tokens set, the counts, a GPU library's tables uploaded once."""
    var arena = List[UInt8]()
    var lengths = List[Int]()
    var special = List[Bool](capacity=len(s.added_names))
    for k in range(len(s.added_names)):  # small-loop(the added tokens)
        var b = string_bytes(s.added_names[k])
        lengths.append(len(b))
        tokenizer_append_bytes(arena, b)
        # the constructor's `added` mapping names special tokens; a tokenizer.json gives each token's flag
        special.append(s.added_special[k] if k < len(s.added_special) else True)
    # the constructor's tokens take no whitespace; a tokenizer.json gives each token's lstrip / rstrip
    var strip = s.added_strip.copy() if len(s.added_strip) == len(s.added_names) else List[Int]()
    tok.set_specials(arena, lengths, s.added_ids, special, strip)
    tok.digits = s.digits
    var t = HfTokenizer(tok^)
    t.pattern = s.pattern
    t.pattern_code = _pattern_code(s.pattern)
    t.nfc = s.normalizer == "NFC"
    if t.nfc:
        t.tables = nfc_tables()
    t.source = s.source
    t.added_names = s.added_names.copy()
    t.added_ids = s.added_ids.copy()
    t.bos_ids = s.bos_ids.copy()
    t.eos_ids = s.eos_ids.copy()
    t.device = s.device
    t.n_ranks = t.tok.n_ranks()
    t.n_vocab = t.tok.n_vocab()
    t.max_bytes = t.tok.max_token_bytes()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # device None on a GPU library, or 'gpu': the tables uploaded ONCE (`_vocab_gpu_load`'s words, laid out
        # by tokenizer/gpu/vocab_gpu.mojo `vocab_gpu_load_tokenizer`)
        t.gpu_table = vocab_gpu_load_tokenizer(t.tok)
        if t.gpu_table == 0:
            raise Error("RuntimeError: tokenizer (gpu): the device table was not created")
    return t^


def hf_tok_merge_pairs(items: List[String], sizes: List[Int64], mut lefts: List[List[UInt8]],
                       mut rights: List[List[UInt8]]) raises:
    """`Tokenizer(tokens, merges)`'s merge list across the C ABI (lane lm1b): a BYTES value of 2m items, each pair's
    left then right (Python's list of (bytes, bytes) pairs flattened), split into the pairs' parts in order; an odd
    count is a pair that is not one (the door's `_vocab_init` :1497-1499 words). Once per construction."""
    if len(items) % 2 != 0 or len(sizes) != len(items):
        raise Error("ValueError: tokenizer every merge must be a pair of bytes")
    lefts.reserve(len(items) // 2)
    rights.reserve(len(items) // 2)
    for k in range(len(items)):  # driver-loop: over the merge pairs' items (the model definition, read once)
        var size = Int(sizes[k])
        var item = List[UInt8](capacity=max(size, 1))
        var view = items[k].as_bytes()
        for i in range(size):  # small-loop(the bytes of one merge part)
            item.append(view[i])
        if k % 2 == 0:
            lefts.append(item^)
        else:
            rights.append(item^)


def hf_tok_from_tokens(arena: List[UInt8], lengths: List[Int], lefts: List[List[UInt8]], rights: List[List[UInt8]],
                       s: HfTokSettings) raises -> HfTokenizer:
    """`Tokenizer(tokens, merges, *, pattern, ...)` (`_vocab_init` :1486-1507): the rank-ordered token bytes, the
    merge pairs checked in order, the loose-token rule, then the settings."""
    _settle(s)
    var table = table_from_tokens(arena, lengths)
    var checks = MergeCheck(len(lengths))
    vocab_check_pairs(table, lefts, rights, checks)
    check_loose(table, checks, s.ignore_merges)
    var tok = VocabTokenizer(table^, builtin_unicode_classes(), _pattern_code(s.pattern))
    return _finish(tok^, s)


# ---------------------------------------------------------------- tokenizer.json


def _kind_text(doc: JsonDoc, node: Int) -> String:
    """Python's `String(py_get(d, "type"))`: the text, "None" when absent or null."""
    if node < 0 or doc.kind[node] == JSON_NULL:
        return String("None")
    if doc.kind[node] == JSON_STRING:
        return doc.text[node].copy()
    return doc.text[node].copy()


def _get(doc: JsonDoc, obj: Int, key: String) -> Int:
    if obj < 0 or doc.kind[obj] != JSON_OBJECT:
        return -1
    return json_member(doc, obj, key)


def _truthy(doc: JsonDoc, node: Int) -> Bool:
    """Python truth of a json.loads value."""
    if node < 0:
        return False
    var k = doc.kind[node]
    if k == JSON_NULL or k == JSON_FALSE:
        return False
    if k == JSON_TRUE:
        return True
    if k == JSON_NUMBER:
        var t = doc.text[node]
        return t != "0" and t != "0.0" and t != "-0" and t != "-0.0"
    if k == JSON_STRING:
        return doc.text[node].byte_length() > 0
    return json_count(doc, node) > 0


def _byte_level_options(doc: JsonDoc, step: Int) raises:
    """A ByteLevel pre_tokenizer step's options this reader executes: `add_prefix_space` true (a space put before
    every piece that does not start with one) is refused naming the step, since the cut here does not add it and
    the ids would differ from Hugging Face's."""
    if _truthy(doc, _get(doc, step, "add_prefix_space")):
        raise Error("tokenizer: pre_tokenizer ByteLevel with add_prefix_space true is not supported yet")


def _digits_step(doc: JsonDoc, step: Int, mut s: HfTokSettings) raises:
    """A `Digits` step (before the cut): `individual_digits` true isolates every number codepoint, false keeps runs
    of them (tokenizer/impl/pretokenize.mojo, the Digits step)."""
    var code = DIGITS_INDIVIDUAL if _truthy(doc, _get(doc, step, "individual_digits")) else DIGITS_CONTIGUOUS
    if s.digits != DIGITS_NONE and s.digits != code:
        raise Error("tokenizer: two Digits steps with different individual_digits")
    s.digits = code


def _config_pattern(doc: JsonDoc, pre: Int, mut s: HfTokSettings) raises:
    """`_vocab_config_pattern` :1731-1774: the pre_tokenizer's cut by name (the spellings of the core's table) into
    `s.pattern`, and a Digits step before it into `s.digits`. The steps run in the file's order in Hugging Face's
    library: a Digits step after the cut splits the cut's pieces again (another answer), so it is refused naming
    the step; a ByteLevel step without its regex before a Split maps the bytes before the Split's regex reads
    them (another answer), refused the same way."""
    if pre < 0 or doc.kind[pre] == JSON_NULL:
        raise Error("tokenizer: pre_tokenizer is null; byte-level BPE requires a cut")
    var kind = _kind_text(doc, _get(doc, pre, "type"))
    if kind == "ByteLevel":
        _byte_level_options(doc, pre)
        var use = _get(doc, pre, "use_regex")
        if use < 0 or _truthy(doc, use):
            s.pattern = String("gpt2")
            return
        raise Error("tokenizer: pre_tokenizer ByteLevel with use_regex false alone (no cut) is not supported yet")
    if kind != "Sequence":
        raise Error("tokenizer: pre_tokenizer step " + kind + " is not supported yet")
    var found = String()
    var mapped = False  # a ByteLevel step without its regex came already
    var steps = _get(doc, pre, "pretokenizers")
    var n = json_count(doc, steps) if steps >= 0 else 0
    for i in range(n):  # driver-loop: over pre_tokenizer steps: configuration structure
        var step = json_item(doc, steps, i)
        var t = _kind_text(doc, _get(doc, step, "type"))
        if t == "Digits":
            if found.byte_length() > 0 or mapped:
                raise Error("tokenizer: pre_tokenizer step Digits after the cut is not supported yet")
            _digits_step(doc, step, s)
        elif t == "Split":
            if mapped:
                raise Error("tokenizer: pre_tokenizer Split after a ByteLevel step is not supported yet")
            var pat = _get(doc, step, "pattern")
            var regex = _get(doc, pat, "Regex")
            if pat < 0 or doc.kind[pat] != JSON_OBJECT or regex < 0 or doc.kind[regex] == JSON_NULL:
                raise Error("tokenizer: pre_tokenizer Split with a String pattern is not supported yet (a Regex of "
                            + "the known patterns is)")
            var behavior = _get(doc, step, "behavior")
            if (behavior >= 0 and doc.kind[behavior] != JSON_NULL and _kind_text(doc, behavior) != "Isolated") or _truthy(doc, _get(doc, step, "invert")):
                raise Error("tokenizer: pre_tokenizer Split with behavior " + _kind_text(doc, behavior)
                            + " or invert true is not supported yet (Isolated is)")
            var row = import_tokenizer_spelling_row(doc.text[regex]) if doc.kind[regex] == JSON_STRING else -1
            if row < 0:
                raise Error("tokenizer: pre_tokenizer Split regex " + doc.text[regex] + " is not supported yet")
            var name = import_tokenizer_pattern(row)
            if found.byte_length() > 0 and found != name:
                raise Error("tokenizer: two Split steps with different patterns")
            found = name
        elif t == "ByteLevel":
            _byte_level_options(doc, step)
            var use = _get(doc, step, "use_regex")
            if use < 0 or _truthy(doc, use):
                if found.byte_length() > 0 and found != "gpt2":
                    raise Error("tokenizer: Split followed by ByteLevel use_regex true cuts twice")
                found = String("gpt2")
            mapped = True
        else:
            raise Error("tokenizer: pre_tokenizer step " + t + " is not supported yet")
    if found.byte_length() == 0:
        raise Error("tokenizer: pre_tokenizer Sequence names no cut")
    s.pattern = found^


def _table_from_spelled(doc: JsonDoc, vocab: Int, added_ids: List[Int], merges: Int, ignore_merges: Bool, unk_id: Int,
                        fuse_unk: Bool) raises -> VocabTokenizer:
    """`_table_from_spelled` :1256-1363 over the JSON: `{spelling: id}` and the merge list (`"a b"` strings or
    `[a, b]` pairs); every check in core (impl/vocab_build.mojo, tokenizer_host_shell_impl.mojo), a refusal naming
    the item's Python repr.

    EVERY ID KEEPS ITS PLACE. A vocabulary entry whose id an added token owns (`<|endoftext|>` at 0 in GPT-NeoX's
    file, SmolLM2's seventeen at 0 .. 16) is the added token's: it is left out of the table, and its id stays a HOLE
    (a zero-length entry the lookup never finds; decode renders the added token's content). So is an id the file
    names for no token. Nothing dense is assumed: the table runs to the largest id, the merges keep their ranks
    (= the ids the file gives), and an id past twice the entry count is refused (the table would be mostly holes:
    a guard on the memory it would take, which no public file comes near)."""
    var names = List[String]()
    var nodes = List[Int]()
    # Python's json.loads keeps the LAST value of a repeated key at its FIRST place (lane lm1b, the sweep of the
    # encoder.json fix in tokenizer/tokenizer_member.mojo `tok_tokenizer_from_files`): folded once here at load
    var place = Dict[String, Int]()
    for k in range(json_count(doc, vocab)):  # driver-loop: over vocabulary entries (the model definition, read once)
        ref key = doc.names[vocab][k]
        var seen = place.get(key)
        if seen:
            nodes[seen.value()] = json_item(doc, vocab, k)
        else:
            place[key.copy()] = len(names)
            names.append(key.copy())
            nodes.append(json_item(doc, vocab, k))
    var owned = Dict[Int, Bool]()
    for k in range(len(added_ids)):  # small-loop(the added tokens)
        owned[added_ids[k]] = True
    var inv = codepoint_to_byte()
    var sv = SpelledVocab(len(names))
    var kept_names = List[String](capacity=len(names))
    var kept_nodes = List[Int](capacity=len(names))
    var top = -1
    for k in range(len(names)):  # driver-loop: over vocabulary entries (the model definition, read once)
        var val = nodes[k]
        var is_int = doc.kind[val] == JSON_NUMBER
        var id = -1
        if is_int:
            try:
                id = json_number_int(doc, val)
            except:
                is_int = False
        if is_int and id in owned:
            continue  # the added token's own entry: its id is a hole of the table
        if names[k].byte_length() == 0:
            raise Error("ValueError: the vocabulary's empty spelling (id " + _json_value_repr(doc, val)
                        + ") is not a token")
        if is_int and id > top:
            top = id
        sv.id_is_int.append(is_int)
        sv.ids.append(id)
        sv.key_kind.append(0)
        sv.keys.append(string_bytes(names[k]))
        kept_names.append(names[k].copy())
        kept_nodes.append(val)
    var n = len(kept_names)
    var size = min(max(top + 1, n), 2 * max(n, 1))
    var arena = List[UInt8]()
    var lengths = List[Int](capacity=size)
    var vf = spelled_vocab_tokens(sv, inv, size, arena, lengths)
    if vf.code != SPELLED_OK:
        var key = py_str_repr(kept_names[vf.k])
        if vf.code == SPELLED_BAD_ID:
            raise Error("ValueError: id " + _json_value_repr(doc, kept_nodes[vf.k]) + " of " + key
                        + " is not a unique id in [0, " + String(size) + ")")
        raise Error(unspell_error("spelling " + key, vf.bad))
    var table = table_from_tokens(arena, lengths, True)
    var chk = MergeCheck(size)
    chk.pairs_allowed = True  # Hugging Face merges by merge position: a file whose ids do not rise is read exactly
    var m = json_count(doc, merges) if merges >= 0 else 0
    var sm = SpelledMerges(m)
    for k in range(m):  # driver-loop: over merge entries (the model definition, read once)
        var item = json_item(doc, merges, k)
        var kind = 2
        if doc.kind[item] == JSON_STRING:
            kind = 0
        elif doc.kind[item] == JSON_ARRAY and json_count(doc, item) == 2:
            kind = 1
        sm.kind.append(kind)
        sm.str_kind.append(0)
        sm.text.append(string_bytes(doc.text[item]) if kind == 0 else List[UInt8]())
        for p in range(2):  # small-loop(the pair's two parts)
            var pk = 0
            var pb = List[UInt8]()
            if kind == 1:
                var part = json_item(doc, item, p)
                if doc.kind[part] == JSON_STRING:
                    pb = string_bytes(doc.text[part])
                else:
                    pk = 1
            sm.part_kind.append(pk)
            sm.parts.append(pb^)
    var mf = spelled_merges_list(table, sm, inv, chk)
    if mf.code != SPELLED_OK:
        var item = json_item(doc, merges, mf.k)
        var label = "merge " + String(mf.k)
        if mf.code == SPELLED_NOT_PAIR:
            raise Error("ValueError: " + label + " " + _json_value_repr(doc, item) + " is not a pair")
        if mf.code == SPELLED_NOT_LEVEL:
            raise Error("ValueError: " + label + " names " + _json_value_repr(doc, item) + ", not a byte-level spelling")
        var part = json_item(doc, item, mf.part)
        if mf.code == SPELLED_NOT_STR:
            raise Error("ValueError: " + label + " names " + _json_value_repr(doc, part) + " is not a string")
        raise Error(unspell_error(label + " names " + _json_value_repr(doc, part), mf.bad))
    if not chk.rising or has_loose(table, chk):
        # FacebookAI/roberta-base: its ids are not in merge order, and it holds tokens no merge makes; Llama 3.2
        # makes one token by two merges. Merging by id (with the whole pre-token looked up first) would give other
        # ids than Hugging Face's. The pair rule (tokenizer/impl/ranks.mojo `RankTable.prio`) merges exactly as
        # Hugging Face does: (x, y) only when the list holds it, by its own merge position; the whole pre-token is
        # looked up first only when the file says ignore_merges. A token no merge makes is then reached only that
        # way, as in Hugging Face's library (the former refusal "neither a single byte nor made by a merge" is not
        # needed for this reader).
        pair_tables(chk, table, ignore_merges)
    if table.missing_bytes:
        # a byte with no token: Hugging Face's BPE drops it, or with model.unk_token makes it the unk id (fused by
        # fuse_unk); ranks.mojo `RankTable.missing_bytes`
        if unk_id == -2:
            raise Error("tokenizer: model.unk_token is neither in the vocabulary nor an added token, and a single "
                        + "byte has no token (Hugging Face's encode fails on that byte)")
        table.unk_id = unk_id
        table.fuse_unk = fuse_unk
    return VocabTokenizer(table^, builtin_unicode_classes(), 0)


def _unk_id(doc: JsonDoc, model: Int, vocab: Int, s: HfTokSettings) raises -> Int:
    """model.unk_token's id (-1 for none): its entry in model.vocab, else the added token of that content (Hugging
    Face looks it up in the vocabulary, the added tokens' ids included); -2 for a name the file does not hold, which
    `_table_from_spelled` refuses only when a byte has no token (Hugging Face's encode fails on such a byte)."""
    var node = _get(doc, model, "unk_token")
    if node < 0 or doc.kind[node] != JSON_STRING:
        return -1
    var name = doc.text[node].copy()
    var v = _get(doc, vocab, name)
    if v >= 0 and doc.kind[v] == JSON_NUMBER:
        return json_number_int(doc, v)
    for k in range(len(s.added_names)):  # small-loop(the added tokens)
        if s.added_names[k] == name:
            return s.added_ids[k]
    return -2


def _post_step(doc: JsonDoc, step: Int, mut s: HfTokSettings, mut templated: Bool) raises:
    """One post_processor step. The ids it puts around a text (`add_special_tokens`) go to `s.bos_ids` / `s.eos_ids`:
    TemplateProcessing's `single` template (its SpecialToken items before the Sequence are BOS, after it EOS);
    RobertaProcessing's `cls` before and `sep` after. ByteLevel changes only offsets (`trim_offsets`), never ids.
    Two steps that both add ids are refused (the reader keeps one template)."""
    var kind = _kind_text(doc, _get(doc, step, "type"))
    if kind == "ByteLevel":
        return
    if kind == "TemplateProcessing":
        if templated:
            raise Error("tokenizer: post_processor with two templates is not supported yet")
        templated = True
        var single = _get(doc, step, "single")
        var specials = _get(doc, step, "special_tokens")
        var seen = False
        for i in range(json_count(doc, single) if single >= 0 else 0):  # driver-loop: over post_processor template items
            var item = json_item(doc, single, i)
            if _get(doc, item, "Sequence") >= 0:
                seen = True
            elif _get(doc, item, "SpecialToken") >= 0:
                var name = _get(doc, _get(doc, item, "SpecialToken"), "id")
                var entry = _get(doc, specials, doc.text[name]) if name >= 0 and doc.kind[name] == JSON_STRING else -1
                var ids = _get(doc, entry, "ids")
                if ids < 0 or doc.kind[ids] == JSON_NULL or json_count(doc, ids) == 0:
                    raise Error("tokenizer: post_processor special token has no ids")
                for j in range(json_count(doc, ids)):  # driver-loop: over special token ids: configuration words
                    var v = json_number_int(doc, json_item(doc, ids, j))
                    if seen:
                        s.eos_ids.append(v)
                    else:
                        s.bos_ids.append(v)
            else:
                raise Error("tokenizer: post_processor template must contain Sequence or SpecialToken")
        return
    if kind == "RobertaProcessing":
        if templated:
            raise Error("tokenizer: post_processor with two templates is not supported yet")
        templated = True
        # "cls": ["<s>", 0], "sep": ["</s>", 2]: the single text is cls + A + sep
        for which in range(2):  # small-loop(cls, sep)
            var pair = _get(doc, step, String("cls") if which == 0 else String("sep"))
            if pair < 0 or doc.kind[pair] != JSON_ARRAY or json_count(doc, pair) != 2:
                raise Error("tokenizer: post_processor RobertaProcessing lacks its cls / sep [token, id] pair")
            var v = json_number_int(doc, json_item(doc, pair, 1))
            if which == 0:
                s.bos_ids.append(v)
            else:
                s.eos_ids.append(v)
        return
    raise Error("tokenizer: post_processor step " + kind + " is not supported yet")


def _read_json(path: String, mut doc: JsonDoc) raises -> Int:
    var data = List[UInt8]()
    with open(path, "r") as fh:
        data = fh.read_bytes()
    return json_parse(doc, data)


def hf_tok_from_json(doc: JsonDoc, root: Int, path: String, cfg_doc: JsonDoc, cfg: Int, device: String) raises -> HfTokenizer:
    """`vocab_json_public_binding` :1777-1893 (module note)."""
    hf_tok_device(device)
    if root < 0 or doc.kind[root] != JSON_OBJECT:
        raise Error("tokenizer: not a JSON object")
    var model = _get(doc, root, "model")
    var mtype = _get(doc, model, "type")
    if mtype < 0 or doc.kind[mtype] == JSON_NULL:
        # Older files (openai-community/gpt2, FacebookAI/roberta-base) omit model.type; Hugging Face then reads the
        # first model whose fields fit, and a vocab object with a merges list is BPE's layout
        var v = _get(doc, model, "vocab")
        var mg = _get(doc, model, "merges")
        if v < 0 or doc.kind[v] != JSON_OBJECT or mg < 0 or doc.kind[mg] != JSON_ARRAY:
            raise Error("tokenizer: model.type is absent and the model is not BPE's layout (a vocab object and a "
                        + "merges list); WordPiece and Unigram are not supported")
    elif _kind_text(doc, mtype) != "BPE":
        raise Error("tokenizer: model.type " + _kind_text(doc, mtype)
                    + " is not supported (BPE is; WordPiece and Unigram are other algorithms)")
    if _truthy(doc, _get(doc, model, "dropout")):
        # BPE dropout makes Hugging Face's encode random; refused rather than ignored
        raise Error("tokenizer: model.dropout is not supported (it makes encode random)")
    if _truthy(doc, _get(doc, model, "byte_fallback")):
        raise Error("tokenizer: model.byte_fallback true (SentencePiece-style BPE: Llama 2, Mistral, Gemma) is not "
                    + "supported yet")
    if _truthy(doc, _get(doc, model, "continuing_subword_prefix")) or _truthy(doc, _get(doc, model, "end_of_word_suffix")):
        raise Error("tokenizer: model.continuing_subword_prefix / end_of_word_suffix is not supported yet")
    var dec = _get(doc, root, "decoder")
    if dec >= 0 and doc.kind[dec] != JSON_NULL and _kind_text(doc, _get(doc, dec, "type")) != "ByteLevel":
        raise Error("tokenizer: decoder " + _kind_text(doc, _get(doc, dec, "type"))
                    + " is not supported yet (ByteLevel is)")
    var s = HfTokSettings()
    var norm = _get(doc, root, "normalizer")
    if norm >= 0 and doc.kind[norm] != JSON_NULL:
        var kind = _kind_text(doc, _get(doc, norm, "type"))
        if kind == "NFC":
            s.normalizer = String("NFC")
        elif kind == "Sequence":
            var steps = _get(doc, norm, "normalizers")
            var count = json_count(doc, steps) if steps >= 0 else 0
            # an empty Sequence normalizes nothing (Hugging Face runs no step): the same as null
            for i in range(count):  # small-loop(normalizer steps: configuration structure)
                var step = _kind_text(doc, _get(doc, json_item(doc, steps, i), "type"))
                if step != "NFC":
                    raise Error("tokenizer: normalizer step " + step + " is not supported yet (NFC is)")
            if count > 0:
                s.normalizer = String("NFC")
        else:
            raise Error("tokenizer: normalizer step " + kind + " is not supported yet (NFC is)")
    _config_pattern(doc, _get(doc, root, "pre_tokenizer"), s)
    var entries = _get(doc, root, "added_tokens")
    if entries >= 0 and doc.kind[entries] != JSON_NULL:
        for i in range(json_count(doc, entries)):  # small-loop(added_tokens: configuration entries, not input data)
            var e = json_item(doc, entries, i)
            var content = _get(doc, e, "content")
            var id = _get(doc, e, "id")
            if content < 0 or doc.kind[content] != JSON_STRING or id < 0 or doc.kind[id] != JSON_NUMBER:
                raise Error("tokenizer: added token lacks string content or int id")
            # lstrip / rstrip take the whitespace beside the token into it (tokenizer/vocab.mojo, Hugging Face's
            # find_matches; RoBERTa's <mask> has lstrip); single_word (word edges required) is refused naming it
            if _truthy(doc, _get(doc, e, "single_word")):
                raise Error("tokenizer: added token " + py_str_repr(doc.text[content])
                            + " with single_word true is not supported yet")
            var strip = (SP_LSTRIP if _truthy(doc, _get(doc, e, "lstrip")) else 0) | (
                SP_RSTRIP if _truthy(doc, _get(doc, e, "rstrip")) else 0)
            # "special": false is matched in every text (Hugging Face's added vocabulary); a file without the
            # key keeps the former reading, a special token
            var flag = _get(doc, e, "special")
            var special = flag < 0 or doc.kind[flag] == JSON_NULL or _truthy(doc, flag)
            var value = json_number_int(doc, id)
            var at = -1
            for k in range(len(s.added_names)):  # small-loop(the added tokens so far: a dict's overwrite keeps order)
                if s.added_names[k] == doc.text[content]:
                    at = k
            if at >= 0:
                s.added_ids[at] = value
                s.added_special[at] = special
                s.added_strip[at] = strip
            else:
                s.added_names.append(doc.text[content].copy())
                s.added_ids.append(value)
                s.added_special.append(special)
                s.added_strip.append(strip)
    var vocab = _get(doc, model, "vocab")
    if vocab < 0 or doc.kind[vocab] != JSON_OBJECT:
        raise Error("tokenizer: model.vocab is not an object")
    var merges = _get(doc, model, "merges")
    if merges >= 0 and doc.kind[merges] == JSON_NULL:
        merges = -1
    if merges >= 0 and doc.kind[merges] != JSON_ARRAY:
        raise Error("tokenizer: model.merges is not a list")
    var post = _get(doc, root, "post_processor")
    if post >= 0 and doc.kind[post] != JSON_NULL:
        var kind = _kind_text(doc, _get(doc, post, "type"))
        var templated = False
        if kind == "Sequence":
            # Llama 3: Sequence[ByteLevel, TemplateProcessing]; each step in the file's order
            var steps = _get(doc, post, "processors")
            for i in range(json_count(doc, steps) if steps >= 0 else 0):  # small-loop(post_processor steps)
                _post_step(doc, json_item(doc, steps, i), s, templated)
        else:
            _post_step(doc, post, s, templated)
    if cfg >= 0 and cfg_doc.kind[cfg] == JSON_OBJECT:
        var flag = json_member(cfg_doc, cfg, "add_bos_token")
        if flag >= 0 and cfg_doc.kind[flag] == JSON_FALSE:
            s.bos_ids.clear()
        flag = json_member(cfg_doc, cfg, "add_eos_token")
        if flag >= 0 and cfg_doc.kind[flag] == JSON_FALSE:
            s.eos_ids.clear()
    var ig = _get(doc, model, "ignore_merges")
    if ig >= 0 and doc.kind[ig] != JSON_TRUE and doc.kind[ig] != JSON_FALSE:
        raise Error("TypeError: ignore_merges must be a bool")
    s.ignore_merges = ig >= 0 and doc.kind[ig] == JSON_TRUE
    s.source = path
    s.device = device
    # `vocab_spelled_public_binding`: the settings first, then the table
    _settle(s)
    var tok = _table_from_spelled(doc, vocab, s.added_ids, merges, s.ignore_merges, _unk_id(doc, model, vocab, s),
                                  _truthy(doc, _get(doc, model, "fuse_unk")))
    tok.pattern = _pattern_code(s.pattern)
    var t = _finish(tok^, s)
    # truncation and padding: Hugging Face's encode applies the file's own. Truncation (max_length, direction) is read;
    # padding to a fixed length is refused naming it (BatchLongest pads one text to its own length: nothing)
    var trunc = _get(doc, root, "truncation")
    if trunc >= 0 and doc.kind[trunc] == JSON_OBJECT:
        var ml = _get(doc, trunc, "max_length")
        if ml < 0 or doc.kind[ml] != JSON_NUMBER:
            raise Error("tokenizer: truncation without an int max_length")
        t.trunc_max = json_number_int(doc, ml)
        t.trunc_left = _kind_text(doc, _get(doc, trunc, "direction")) == "Left"
    var pad = _get(doc, root, "padding")
    if pad >= 0 and doc.kind[pad] == JSON_OBJECT:
        var strategy = _get(doc, pad, "strategy")
        if strategy >= 0 and doc.kind[strategy] == JSON_OBJECT:
            raise Error("tokenizer: padding with a Fixed length is not supported yet")
    t.bos_token_id = s.bos_ids[0] if len(s.bos_ids) > 0 else -1
    t.eos_token_id = s.eos_ids[len(s.eos_ids) - 1] if len(s.eos_ids) > 0 else -1
    if cfg >= 0 and cfg_doc.kind[cfg] == JSON_OBJECT:
        for which in range(2):  # small-loop(the two special-token names)
            var key = String("bos_token") if which == 0 else String("eos_token")
            var value = json_member(cfg_doc, cfg, key)
            if value >= 0 and cfg_doc.kind[value] == JSON_OBJECT:
                value = json_member(cfg_doc, value, "content")
            if value >= 0 and cfg_doc.kind[value] == JSON_STRING:
                for k in range(len(t.added_names)):  # small-loop(the added tokens)
                    if t.added_names[k] == cfg_doc.text[value]:
                        if which == 0:
                            t.bos_token_id = t.added_ids[k]
                        else:
                            t.eos_token_id = t.added_ids[k]
    return t^


def _strip_slashes(path: String) -> String:
    # the end past the trailing slashes found first, then ONE slice (no string rebuilt per slash)
    var end = path.byte_length()
    var bytes = path.as_bytes()
    while end > 1 and bytes[end - 1] == UInt8(ord("/")):  # small-loop(the trailing slashes of one path)
        end -= 1
    return String(path[byte=0:end])


def hf_tok_from_pretrained(path: String, device: String) raises -> HfTokenizer:
    """`Tokenizer.from_pretrained(path, *, device)` (`vocab_pretrained_public_binding` :1896-1922)."""
    hf_tok_device(device)
    if path.byte_length() == 0:
        raise Error("ValueError: path must be a non-empty path")
    var filename = path
    var directory = String(".")
    if isdir(path):
        directory = _strip_slashes(path)
        filename = directory + "/tokenizer.json"
        if not isfile(filename):
            if isfile(directory + "/tokenizer.model"):
                raise Error("tokenizer: tokenizer.model without tokenizer.json is a SentencePiece family")
            raise Error("FileNotFoundError: directory holds no tokenizer.json")
    else:
        var cut = -1
        var b = path.as_bytes()
        for i in range(len(b)):  # small-loop(the bytes of one path)
            if b[i] == 47:
                cut = i
        if cut >= 0:
            directory = String(path[byte = 0 : cut]) if cut > 0 else String("/")
    if not isfile(filename):
        raise Error("FileNotFoundError: tokenizer.json does not exist")
    var doc = JsonDoc()
    var root = _read_json(filename, doc)
    var cfg_doc = JsonDoc()
    var cfg = -1
    var config_path = directory + "/tokenizer_config.json"
    if isfile(config_path):
        cfg = _read_json(config_path, cfg_doc)
    return hf_tok_from_json(doc, root, filename, cfg_doc, cfg, device)


# ---------------------------------------------------------------- the methods


def hf_tok_encode(t: HfTokenizer, data: List[UInt8], is_text: Bool, add_special: Bool, allow: Bool) raises -> List[Int]:
    """encode(text, *, add_special_tokens, allow_special) / encode_bytes(data, *, allow_special) (`_vocab_encode`
    :1522-1578): NFC for a text when the file names it, the ids (host or device), the template's ids around them."""
    var ids: List[Int]
    if is_text and t.nfc and not nfc_is_ascii(Span(data)):
        var normalized = nfc_normalize(t.tables, Span(data))
        ids = _encode_bytes(t, normalized, allow)
    else:
        ids = _encode_bytes(t, data, allow)
    var out = List[Int](capacity=len(ids) + len(t.bos_ids) + len(t.eos_ids))
    if add_special:
        out.extend(t.bos_ids.copy())
    if t.trunc_max >= 0:
        # the file's truncation (Hugging Face's encode applies it: state-spaces/mamba-130m-hf names max_length
        # 1024): the text's ids cut to max_length less the template's ids, the head kept (Right) or the tail (Left)
        var room = max(t.trunc_max - ((len(t.bos_ids) + len(t.eos_ids)) if add_special else 0), 0)
        if len(ids) > room:
            var lo = len(ids) - room if t.trunc_left else 0
            for i in range(lo, lo + room):  # (the kept ids, once per call)
                out.append(ids[i])
            ids.clear()
    out.extend(ids^)
    if add_special:
        out.extend(t.eos_ids.copy())
    return out^


def _encode_bytes(t: HfTokenizer, bytes: List[UInt8], allow: Bool) raises -> List[Int]:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return vocab_encode_ids(t.tok, bytes, allow)
    else:
        var n = len(bytes)
        var ids32 = List[Int32](length=max(n, 1), fill=Int32(0))
        var count = vocab_gpu_encode(t.gpu_table, Int(bytes.unsafe_ptr()), n, allow, Int(ids32.unsafe_ptr()))
        if count < 0 or count > n:
            raise Error("RuntimeError: tokenizer (gpu) returned " + String(count) + " ids for " + String(n) + " bytes")
        var ids = List[Int](capacity=count)
        for i in range(count):  # the finished ids widened (the door's PACK step)
            ids.append(Int(ids32[i]))
        _ = len(bytes)
        return vocab_ids_sabotage(ids^)


def hf_tok_decode_bytes(t: HfTokenizer, ids: List[Int]) raises -> List[UInt8]:
    """decode_bytes(ids) (`_vocab_decode` / `_vocab_decode_gpu`): an id outside the vocabulary refused by value and
    position."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return vocab_decode_ids(t.tok, ids)
    else:
        var nids = len(ids)
        var cap = nids * t.max_bytes
        var out = List[UInt8](length=max(cap, 1), fill=UInt8(0))
        var total = vocab_gpu_decode(t.gpu_table, Int(ids.unsafe_ptr()), nids, Int(out.unsafe_ptr()), cap)
        if total < 0:
            var at = -1 - total
            if at >= nids:
                raise Error("RuntimeError: tokenizer (gpu) decode reported position " + String(at))
            raise Error("ValueError: id " + String(ids[at]) + " at position " + String(at) + " is outside [0, "
                        + String(t.n_vocab) + ") and no added token"
                        + (String(" (the vocabulary has no token at that id)") if ids[at] >= 0 and ids[at] < t.n_vocab
                           else String("")))
        if total > cap:
            raise Error("RuntimeError: tokenizer (gpu) decoded " + String(total) + " bytes into room for " + String(cap))
        out.resize(total, UInt8(0))
        _ = len(ids)
        return out^


def hf_tok_decode(t: HfTokenizer, ids: List[Int], errors: String) raises -> List[UInt8]:
    """decode(ids, errors='replace'): the bytes decoded as UTF-8 under the error policy (tokenizer/tokenizer_text.mojo,
    CPython's rules), as UTF-8 text."""
    var policy = utf8_policy_code(errors)
    var raw = hf_tok_decode_bytes(t, ids)
    if policy < 0:
        raise Error(UTF8_POLICY_TEXT)
    var out = List[UInt8](capacity=len(raw))
    utf8_decode_into(Int(raw.unsafe_ptr()), len(raw), policy, out)
    _ = len(raw)
    return out^


def hf_tok_pretokenize(t: HfTokenizer, data: List[UInt8]) raises -> List[Int]:
    """pretokenize(data): the pre-token boundaries (the door's `_vocab_pretokenize`; the C form returns the bytes and
    their m + 1 offsets for the list of bytes Python returns)."""
    return t.tok.pretokenize(data)


def _ids_tuple_text(ids: List[Int]) -> String:
    """Python's str of a tuple of ints."""
    var s = String("(")
    for i in range(len(ids)):  # small-loop(the template's ids)
        if i > 0:
            s += ", "
        s += String(ids[i])
    if len(ids) == 1:
        s += ","
    return s + ")"


def hf_tok_fingerprint(t: HfTokenizer) -> String:
    """`tokenizer_vocab_fingerprint` :1692-1728: the vocabulary's identity stream and the five settings words
    (pattern, normalizer, the Unicode version (+ the normalizer's: the pinned tables'), bos, eos), each str() and a
    newline."""
    var tail = List[UInt8]()
    var version = String(UNICODE_VERSION_PINNED)
    if t.nfc:
        version = version + "/normalizer:" + String(UNICODE_VERSION_PINNED)
    # a Digits step before the cut gives other ids, so it is part of the pattern word (the word is unchanged
    # without one)
    var pattern_word = t.pattern.copy()
    if t.tok.digits == DIGITS_INDIVIDUAL:
        pattern_word += "/digits:individual"
    elif t.tok.digits == DIGITS_CONTIGUOUS:
        pattern_word += "/digits:contiguous"
    if t.trunc_max >= 0:
        # the file's truncation cuts the ids: in the word only when it is set (the word is unchanged without one)
        pattern_word += "/truncation:" + String(t.trunc_max) + (String(":left") if t.trunc_left else String(""))
    var words: List[String] = [pattern_word^, String("NFC") if t.nfc else String("None"), version^,
                               _ids_tuple_text(t.bos_ids), _ids_tuple_text(t.eos_ids)]
    for i in range(5):  # small-loop(the five fingerprint settings)
        tokenizer_append_bytes(tail, string_bytes(words[i]))
        tail.append(10)
    return vocab_fingerprint_hex(t.tok, tail)


def hf_tok_repr(t: HfTokenizer) -> String:
    """repr(Tokenizer) (the door's "vocab_fact" 'repr', bindings/tokenizer_public_native_door.mojo:2178)."""
    return ("Tokenizer(pattern=" + py_str_repr(t.pattern) + ", n_ranks=" + String(t.n_ranks) + ", added="
            + String(len(t.added_names)) + ", source=" + py_str_repr(t.source) + ")")
