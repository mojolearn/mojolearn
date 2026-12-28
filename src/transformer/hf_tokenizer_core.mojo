# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`models.Tokenizer` in the core: a tokenizer.json read and run, with the ids and the text Hugging Face's library
gives (tokenizers 0.22.2).

THE FILE IS A PIPELINE (tokenizer/pipeline.mojo): normalizer steps, the added-token split, pre-tokenizer steps, a
model, a post-processor, decoder steps. `hf_tok_from_json` reads each part with the general reader
(tokenizer/pipeline_json.mojo, tokenizer/post_process.mojo) and the pipeline runs any composition of them. Nothing is
recognized by a model's name, its vocabulary's size or the file's layout as a whole.

THE BYTE-LEVEL BODY (`_byte_level_form`). Some compositions are, step by step, what the byte-level BPE tables compute
(tokenizer/vocab.mojo `VocabTokenizer`, and its GPU kernels tokenizer/gpu/vocab_gpu.mojo): NFC or no normalizer,
Digits steps, one cut whose compiled pattern equals one of the hand-written cuts' (tokenizer/impl/pretokenize.mojo),
the byte alphabet, a BPE model without affixes or byte fallback whose spellings are all in that alphabet, a ByteLevel
decoder, and added tokens whose order of matching cannot matter. Each of these is a property of one step; a file that
has them all runs on the tables (on a GPU library, on the device), every other file on the pipeline (on the host's
cores; on a GPU library a pipeline whose steps after the text cleaning have GPU bodies runs those on the device:
tokenizer/wordpiece_route.mojo). Both give the same ids: src/checks/native_tests/tokenizer_pipeline_check.mojo
compares them.

  `hf_tok_from_pretrained`   the directory / file rule and its refusals
  `hf_tok_from_json`         the reading above, with tokenizer_config.json's special-token settings
  `hf_tok_from_tokens`       the constructor over token and merge bytes
  `hf_tok_encode`, `hf_tok_decode`, `hf_tok_decode_bytes`, `hf_tok_pretokenize`, `hf_tok_fingerprint`

ADDED TOKEN IDS (`_added_ids`). As the library assigns them when it loads a file (tokenizer/serialization.rs reads
`added_tokens` and calls `add_tokens` once with all of them; added_vocabulary.rs `add_tokens`): the counter starts at
the model's `get_vocab_size()` (the number of vocabulary entries, not the largest id + 1); per token in the file's
order, an empty content or one equal in every field to a token already added is passed over, a content the added
tokens or the vocabulary already hold takes that id (`token_to_id`), any other takes the counter, which then moves on.
The file's `id` is only compared and warned about (`received_id != token.id`), never taken. The two agree in every
file the library wrote. In a vocabulary whose ids are not dense the counter can land on a vocabulary token's own id;
the library then gives the added content that id too (decode reads the added token first): the pipeline does the
same, and such a file never runs on the byte-level tables (`_byte_level_form`).

TRUNCATION AND PADDING. The file's own are not read (tokenizer/post_process.mojo: as in transformers they belong to a
call, and encode has no argument for them), so encode answers every id of the text.

Typed Mojo, no module state. Cost (AGENTS.md "Care"): the tokenizer.json is read and parsed once per load, the tables
built once; per encode one copy of the text, NFC only when the file names it and the text is not ASCII, one host or
device call; per decode one pass. Reading is serial by nature (one file); the pipeline splits a text's pieces over the
host's cores.
"""
from std.memory import alloc
from std.os.path import isdir, isfile
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.host_parallel import host_parallelize  # encode_batch / decode_batch: the items across the host's cores
from core.member_route_rule import MEMBER_ROUTE_CPU_FORWARD_TEXT  # lane dev-cpu-audit: the shared device words
from core.device_route import DEVICE_GPU_ABSENT_TEXT
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
    json_parse, json_member, json_count, json_item, json_number_int, json_truthy, json_write,
)
from core.import_formats_table import (
    IMPORT_TOKENIZER_ROWS, import_tokenizer_code, import_tokenizer_pattern, import_tokenizer_row,
    import_tokenizer_spelling, import_tokenizer_spellings,
)
from core.sha256 import sha256_hex
from tokenizer.added_tokens import ContentTrie
from tokenizer.encoding import string_bytes
from tokenizer.impl.byte_unicode import codepoint_to_byte
from tokenizer.impl.ranks import RankTable
from tokenizer.impl.regex import Regex, regex_compile
from tokenizer.impl.unicode_class import UnicodeClasses, builtin_unicode_classes, UNICODE_VERSION_PINNED
from tokenizer.impl.unicode_nfc import NfcTables, nfc_tables, nfc_is_ascii, nfc_normalize
from tokenizer.impl.unicode_steps import StepTables, char_at
from tokenizer.impl.vocab_build import MergeCheck, check_loose, has_loose, pair_tables, table_from_tokens, unspell_error
from tokenizer.impl.tokenizer_host_shell_impl import (
    SpelledVocab, SpelledMerges, SPELLED_OK, SPELLED_BAD_ID, SPELLED_NOT_STR, SPELLED_RAISED, SPELLED_NOT_PAIR,
    SPELLED_NOT_LEVEL, spelled_vocab_tokens, spelled_merges_list, vocab_check_pairs, vocab_encode_ids,
    vocab_decode_ids, vocab_ids_sabotage, vocab_fingerprint_hex, tokenizer_append_bytes,
)
from tokenizer.pipeline import (
    Pipeline, pipeline_close_added, pipeline_decode, pipeline_encode, pipeline_fingerprint, pipeline_pretokenize,
)
from tokenizer.pipeline_json import (
    decoder_from_json, model_from_json, model_kind, normalizer_from_json, pre_from_json, step_flag, step_member,
    step_name,
)
from tokenizer.post_process import PostProcessor, post_encode, post_processor_from_json
from tokenizer.step_types import (
    TextStep, NORM_NFC, PRE_BYTE_LEVEL, PRE_DIGITS, PRE_SPLIT, DEC_BYTE_LEVEL, SPLIT_ISOLATED,
)
from tokenizer.token_model import MODEL_BPE
from tokenizer.tokenizer_text import utf8_decode_into, utf8_policy_code, UTF8_POLICY_TEXT
from core.py_str_repr import py_str_repr
from tokenizer.tokenizer_json_repr import _json_value_repr  # lane untangle-nn: the word only, not the member
from tokenizer.vocab import VocabTokenizer, SP_LSTRIP, SP_RSTRIP, added_white_space
from tokenizer.gpu.vocab_gpu import vocab_gpu_load_tokenizer, vocab_gpu_free, vocab_gpu_encode, vocab_gpu_decode
from tokenizer.wordpiece_route import (
    wordpiece_route_load, wordpiece_route_free, wordpiece_route_encode, wordpiece_route_decodes, wordpiece_route_decode,
)
from tokenizer.impl.pretokenize import DIGITS_NONE, DIGITS_INDIVIDUAL, DIGITS_CONTIGUOUS


struct HfTokenizer(Movable):
    """One models.Tokenizer: the byte-level tables with their settings, the NFC tables when the file names that
    normalizer and a GPU library's device tables, or (`pipe`) the pipeline of a file of any other composition."""
    var tok: VocabTokenizer
    var pipe: Optional[Pipeline]
    var post: PostProcessor
    var simple_post: Bool        # encode's special tokens are bos_ids + the text + eos_ids (else `post` runs)
    var pattern: String
    var pattern_code: Int
    var nfc: Bool
    var normalizer: String       # the attribute: "" None
    var tables: NfcTables
    var source: String
    var added_names: List[String]
    var added_ids: List[Int]
    var special_ids: List[Int]   # the special ones of added_ids, ascending (`hf_tok_without_special`)
    var bos_ids: List[Int]
    var eos_ids: List[Int]
    var bos_token_id: Int        # -1: None
    var eos_token_id: Int
    var device: String           # as given: "" (None), "cpu", "gpu"
    var gpu_table: Int
    var pipe_gpu: Int            # a GPU library's device tables of a pipeline in its device form (wordpiece_route.mojo)
    var n_ranks: Int
    var n_vocab: Int
    var max_bytes: Int

    def __init__(out self, var tok: VocabTokenizer):
        self.tok = tok^
        self.pipe = Optional[Pipeline]()
        self.post = PostProcessor()
        self.simple_post = True
        self.normalizer = String()
        self.pattern = String()
        self.pattern_code = 0
        self.nfc = False
        self.tables = NfcTables()
        self.source = String()
        self.added_names = List[String]()
        self.added_ids = List[Int]()
        self.special_ids = List[Int]()
        self.bos_ids = List[Int]()
        self.eos_ids = List[Int]()
        self.bos_token_id = -1
        self.eos_token_id = -1
        self.device = String()
        self.gpu_table = 0
        self.pipe_gpu = 0
        self.n_ranks = 0
        self.n_vocab = 0
        self.max_bytes = 0


def hf_tok_release(mut t: HfTokenizer):
    """A GPU library's device tables freed (the tokenizer's free; best effort)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if t.gpu_table != 0:
            try:
                vocab_gpu_free(t.gpu_table)
            except:
                pass
            t.gpu_table = 0
        if t.pipe_gpu != 0:
            try:
                wordpiece_route_free(t.pipe_gpu)
            except:
                pass
            t.pipe_gpu = 0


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
    """The code of the cut a `pattern=` name selects: its row of the generated import table
    (core/import_formats_table.mojo), which holds the names and the patterns; this module names none."""
    var row = import_tokenizer_row(name)
    if row < 0:
        raise Error("ValueError: tokenizer unknown pattern " + name)
    return import_tokenizer_code(row)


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


def _special_ids(ids: List[Int], special: List[Bool]) -> List[Int]:
    """The ids of the special added tokens, ascending. Once per load."""
    var out = List[Int]()
    for k in range(len(ids)):  # small-loop(the added tokens)
        if not special[k]:
            continue
        out.append(ids[k])
        var at = len(out) - 1
        while at > 0 and out[at - 1] > out[at]:  # small-loop(into its place: a file lists them ascending)
            var moved = out[at - 1]
            out[at - 1] = out[at]
            out[at] = moved
            at -= 1
    return out^


def _finish(var tok: VocabTokenizer, s: HfTokSettings, ranks_rise: Bool) raises -> HfTokenizer:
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
    t.normalizer = s.normalizer.copy()
    if t.nfc:
        t.tables = nfc_tables()
    t.source = s.source
    t.added_names = s.added_names.copy()
    t.added_ids = s.added_ids.copy()
    t.special_ids = _special_ids(s.added_ids, special)
    t.bos_ids = s.bos_ids.copy()
    t.eos_ids = s.eos_ids.copy()
    t.device = s.device
    t.n_ranks = t.tok.n_ranks()
    t.n_vocab = t.tok.n_vocab()
    t.max_bytes = t.tok.max_token_bytes()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # device None on a GPU library, or 'gpu': the tables uploaded ONCE (`_vocab_gpu_load`'s words, laid out
        # by tokenizer/gpu/vocab_gpu.mojo `vocab_gpu_load_tokenizer`); a table whose merges do not rank above the
        # merges their parts need (`ranks_rise`) is encoded and decoded on the host's cores (gpu_table 0)
        if ranks_rise:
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
        var view = items[k].as_bytes()
        if size < 0 or size > len(view):
            # lane w464 (2026-12-17): one compare per part, at construction: the declared size is held to the
            # part's bytes before the copy below reads them (and before it reserves by it)
            raise Error("ValueError: tokenizer merge part " + String(k) + " declares more bytes than it holds")
        var item = List[UInt8](capacity=max(size, 1))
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
    var rising = tok.ranks.ranks_rise()
    return _finish(tok^, s, rising)


# ---------------------------------------------------------------- tokenizer.json



struct _Entries(Movable):
    """model.vocab's entries: each spelling once, at its first place with its last value (Python's json.loads and the
    library keep the last value of a repeated key)."""
    var names: List[String]
    var nodes: List[Int]
    var place: Dict[String, Int]

    def __init__(out self):
        self.names = List[String]()
        self.nodes = List[Int]()
        self.place = Dict[String, Int]()


def _vocab_entries(doc: JsonDoc, vocab: Int) raises -> _Entries:
    var e = _Entries()
    for k in range(json_count(doc, vocab)):  # driver-loop: over vocabulary entries (the model definition, read once)
        ref key = doc.names[vocab][k]
        var seen = e.place.get(key)
        if seen:
            e.nodes[seen.value()] = json_item(doc, vocab, k)
        else:
            e.place[key.copy()] = len(e.names)
            e.names.append(key.copy())
            e.nodes.append(json_item(doc, vocab, k))
    return e^


struct _Added(Movable):
    """The file's added_tokens, a content listed twice at its first place with its last settings."""
    var names: List[String]
    var file_ids: List[Int]
    var ids: List[Int]
    var special: List[Bool]
    var normalized: List[Bool]
    var lstrip: List[Bool]
    var rstrip: List[Bool]
    var single_word: List[Bool]

    def __init__(out self):
        self.names = List[String]()
        self.file_ids = List[Int]()
        self.ids = List[Int]()
        self.special = List[Bool]()
        self.normalized = List[Bool]()
        self.lstrip = List[Bool]()
        self.rstrip = List[Bool]()
        self.single_word = List[Bool]()


def _read_added(doc: JsonDoc, root: Int) raises -> _Added:
    """A key the file leaves out: `special` true, the others false."""
    var a = _Added()
    var entries = step_member(doc, root, String("added_tokens"))
    if entries < 0:
        return a^
    if doc.kind[entries] != JSON_ARRAY:
        raise Error("tokenizer: added_tokens is not a list")
    var place = Dict[String, Int]()
    for i in range(json_count(doc, entries)):  # small-loop(added_tokens: configuration entries, not input data)
        var e = json_item(doc, entries, i)
        var content = step_member(doc, e, String("content"))
        var id = step_member(doc, e, String("id"))
        if content < 0 or doc.kind[content] != JSON_STRING or id < 0 or doc.kind[id] != JSON_NUMBER:
            raise Error("tokenizer: added token lacks string content or int id")
        ref name = doc.text[content]
        if name.byte_length() == 0:
            continue  # the library adds no empty token
        var at = len(a.names)
        var seen = place.get(name)
        if seen:
            at = seen.value()
        else:
            place[name.copy()] = at
            a.names.append(name.copy())
            a.file_ids.append(0)
            a.special.append(False)
            a.normalized.append(False)
            a.lstrip.append(False)
            a.rstrip.append(False)
            a.single_word.append(False)
        a.file_ids[at] = json_number_int(doc, id)
        a.special[at] = step_flag(doc, e, String("special"), True)
        a.normalized[at] = step_flag(doc, e, String("normalized"), False)
        a.lstrip[at] = step_flag(doc, e, String("lstrip"), False)
        a.rstrip[at] = step_flag(doc, e, String("rstrip"), False)
        a.single_word[at] = step_flag(doc, e, String("single_word"), False)
    return a^


def _added_ids(mut a: _Added, found: List[Int], count: Int):
    """Each added token's id (module note): `found` the vocabulary's id of each content or -1, `count` the
    vocabulary's entries (its distinct spellings)."""
    var next_id = count
    a.ids.clear()
    for k in range(len(a.names)):  # small-loop(the added tokens)
        if found[k] >= 0:
            a.ids.append(found[k])
        else:
            a.ids.append(next_id)
            next_id += 1


def _all_in(text: String, inverse: List[Int]) -> Bool:
    """Whether every character is in the byte alphabet."""
    var b = text.as_bytes()
    var i = 0
    while i < len(b):  # small-loop(one spelling's characters)
        var s = char_at(b, i)
        if s[0] < 0 or s[0] >= len(inverse) or inverse[s[0]] < 0:
            return False
        i += s[1]
    return True


def _can_overlap(trie: ContentTrie, content: Span[UInt8, _]) -> Bool:
    """Whether an occurrence of `content` can share bytes with one of the trie's contents that starts inside it."""
    for start in range(len(content)):  # small-loop(one added token's bytes)
        var node = trie.root[Int(content[start])]
        var i = start + 1
        while node != 0:  # small-loop(one added token's bytes)
            if i == len(content) or trie.token[node] >= 0:
                return True
            var found = trie.edges.get((node << 8) | Int(content[i]))
            node = found.value() if found else 0
            i += 1
    return False


def _added_on_tables(a: _Added, nfc: Bool, inverse: List[Int]) -> Bool:
    """Whether the tables' added-token split and decode (tokenizer/vocab.mojo: one pass over the text for every token,
    the contents decoded as they stand) give what the steps give (tokenizer/added_tokens.mojo: the raw text's tokens
    first, then the normalized text's, the decoder reading every content)."""
    var raw = ContentTrie()
    var after = ContentTrie()
    var rstrips = False
    var leading_space = False
    for k in range(len(a.names)):  # small-loop(the added tokens, at load)
        var b = a.names[k].as_bytes()
        var ascii = nfc_is_ascii(b)
        if a.single_word[k]:
            return False
        if not ascii and (nfc or _all_in(a.names[k], inverse)):
            return False  # NFC, or the decoder's alphabet, may make another text of it
        rstrips = rstrips or a.rstrip[k]
        leading_space = leading_space or added_white_space(char_at(b, 0)[0])
        if a.normalized[k]:
            after.add(b, k)
        else:
            raw.add(b, k)
    if rstrips and leading_space:
        return False  # a token may start in the white space another one takes
    # without allow_special the steps pass over a special token's match whole (the library's encode_special_tokens:
    # its automaton finds the longest token, and a special one is skipped with every place inside it), the tables
    # look for the other tokens at every place: the same only when no other token can start inside a special one
    var plain = ContentTrie()
    for k in range(len(a.names)):  # small-loop(the added tokens, at load)
        if not a.special[k]:
            plain.add(a.names[k].as_bytes(), k)
    if len(plain.token) > 1:
        for k in range(len(a.names)):  # small-loop(the added tokens, at load)
            if a.special[k] and _can_overlap(plain, a.names[k].as_bytes()):
                return False
    if len(raw.token) > 1 and len(after.token) > 1:
        for k in range(len(a.names)):  # small-loop(the added tokens, at load)
            var b = a.names[k].as_bytes()
            if _can_overlap(raw, b) if a.normalized[k] else _can_overlap(after, b):
                return False
    return True


def _merge_makes_added(doc: JsonDoc, merges: Int, a: _Added) -> Bool:
    """Whether the merge list makes or names an added token's content (the tables leave such an entry out, so its merges
    could not be read)."""
    var wanted = Dict[String, Bool]()
    var lengths = Dict[Int, Bool]()
    for k in range(len(a.names)):  # small-loop(the added tokens, at load)
        if a.names[k].byte_length() > 1:
            wanted[a.names[k].copy()] = True
            lengths[a.names[k].byte_length()] = True
    for k in range(json_count(doc, merges) if merges >= 0 else 0):  # driver-loop: over merge entries, once per load
        var item = json_item(doc, merges, k)
        var made: String
        if doc.kind[item] == JSON_STRING:
            if doc.text[item].byte_length() - 1 not in lengths:
                continue
            made = String(doc.text[item].replace(" ", ""))
        elif doc.kind[item] == JSON_ARRAY and json_count(doc, item) == 2:
            ref left = doc.text[json_item(doc, item, 0)]
            ref right = doc.text[json_item(doc, item, 1)]
            if left.byte_length() + right.byte_length() not in lengths:
                continue
            made = left + right
        else:
            continue
        if made in wanted:
            return True
    return False


def _known_cut(regex: Regex, mut tables: StepTables) raises -> String:
    """The name of the hand-written cut whose pattern compiles to the same program, "" for none."""
    for row in range(IMPORT_TOKENIZER_ROWS):  # small-loop(the cuts)
        for k in range(import_tokenizer_spellings(row)):  # small-loop(one cut's spellings)
            if regex.same_program(regex_compile(import_tokenizer_spelling(row, k), tables)):
                return import_tokenizer_pattern(row)
    return String("")


def _cut_on_tables(pre: List[TextStep], mut tables: StepTables, mut s: HfTokSettings) raises -> Bool:
    """Whether the pre-tokenizer is Digits steps of one kind, one known cut and the byte alphabet, in that order: the
    cut's name in `s.pattern`, the Digits step in `s.digits`."""
    var i = 0
    while i < len(pre) and pre[i].kind == PRE_DIGITS:  # small-loop(the file's steps)
        var code = DIGITS_INDIVIDUAL if pre[i].flag_a else DIGITS_CONTIGUOUS
        if s.digits != DIGITS_NONE and s.digits != code:
            return False
        s.digits = code
        i += 1
    var cut = String("")
    if i < len(pre) and pre[i].kind == PRE_SPLIT:
        if pre[i].behavior != SPLIT_ISOLATED or pre[i].flag_a or not pre[i].regex:
            return False
        cut = _known_cut(pre[i].regex.value(), tables)
        if cut.byte_length() == 0:
            return False
        i += 1
    # the last step: the byte alphabet, with its own cut when no other came
    if i + 1 != len(pre) or pre[i].kind != PRE_BYTE_LEVEL or pre[i].flag_a:
        return False
    if pre[i].flag_b:
        if cut.byte_length() > 0:
            return False
        cut = _known_cut(pre[i].regex.value(), tables)
    s.pattern = cut^
    return s.pattern.byte_length() > 0


def _byte_level_form(doc: JsonDoc, model: Int, merges: Int, entries: _Entries, a: _Added, normalizer: List[TextStep],
                     pre: List[TextStep], decoder: List[TextStep], mut tables: StepTables,
                     mut s: HfTokSettings) raises -> Bool:
    """Whether the file's steps are what the byte-level tables compute (module note); its settings in `s`."""
    for i in range(len(normalizer)):  # small-loop(the file's steps)
        if normalizer[i].kind != NORM_NFC:
            return False
    if len(decoder) != 1 or decoder[0].kind != DEC_BYTE_LEVEL:
        return False
    for which in range(2):  # small-loop(the two affixes)
        var affix = step_member(doc, model, String("continuing_subword_prefix") if which == 0 else String(
            "end_of_word_suffix"))
        if affix >= 0 and json_truthy(doc, affix):
            return False
    if step_flag(doc, model, String("byte_fallback"), False):
        return False
    if not _cut_on_tables(pre, tables, s):
        return False
    var inverse = codepoint_to_byte()
    if not _added_on_tables(a, len(normalizer) > 0, inverse):
        return False
    var owned = Dict[Int, Bool]()
    for k in range(len(a.ids)):  # small-loop(the added tokens)
        owned[a.ids[k]] = True
    # an added content the vocabulary lacks whose counted id a vocabulary token has (ids not dense: module note,
    # ADDED TOKEN IDS): the library keeps both on one id, which the tables cannot
    var vocab_ids = Dict[Int, Bool]()
    for k in range(len(entries.nodes)):  # driver-loop: over vocabulary entries (the model definition, read once)
        if doc.kind[entries.nodes[k]] == JSON_NUMBER:
            vocab_ids[json_number_int(doc, entries.nodes[k])] = True
    for k in range(len(a.names)):  # small-loop(the added tokens)
        if not entries.place.get(a.names[k]) and a.ids[k] in vocab_ids:
            return False
    for k in range(len(entries.names)):  # driver-loop: over vocabulary entries (the model definition, read once)
        if not _all_in(entries.names[k], inverse):
            var node = entries.nodes[k]
            if doc.kind[node] != JSON_NUMBER or json_number_int(doc, node) not in owned:
                return False
    if _merge_makes_added(doc, merges, a):
        return False
    s.normalizer = String("NFC") if len(normalizer) > 0 else String()
    return True


def _table_from_spelled(doc: JsonDoc, entries: _Entries, added_ids: List[Int], merges: Int, ignore_merges: Bool,
                        unk_id: Int, fuse_unk: Bool) raises -> VocabTokenizer:
    """The byte-level tables over the vocabulary's entries and the merge list (`"a b"` strings or `[a, b]` pairs);
    every check in core (impl/vocab_build.mojo, tokenizer_host_shell_impl.mojo), a refusal naming the item's Python
    repr.

    EVERY ID KEEPS ITS PLACE. A vocabulary entry whose id an added token owns is the added token's: it is left out of
    the table, and its id stays a HOLE (a zero-length entry the lookup never finds; decode renders the added token's
    content). So is an id the file names for no token. Nothing dense is assumed: the table runs to the largest id, the
    merges keep their ranks (= the ids the file gives), and an id past twice the entry count is refused (the table
    would be mostly holes: a guard on the memory it would take, which no public file comes near)."""
    var owned = Dict[Int, Bool]()
    for k in range(len(added_ids)):  # small-loop(the added tokens)
        owned[added_ids[k]] = True
    var inv = codepoint_to_byte()
    var sv = SpelledVocab(len(entries.names))
    var kept_names = List[String](capacity=len(entries.names))
    var kept_nodes = List[Int](capacity=len(entries.names))
    var top = -1
    for k in range(len(entries.names)):  # driver-loop: over vocabulary entries (the model definition, read once)
        var val = entries.nodes[k]
        var is_int = doc.kind[val] == JSON_NUMBER
        var id = -1
        if is_int:
            try:
                id = json_number_int(doc, val)
            except:
                is_int = False
        if is_int and id in owned:
            continue  # the added token's own entry: its id is a hole of the table
        if is_int and id > top:
            top = id
        if is_int and id >= 0 and entries.names[k].byte_length() == 0:
            continue  # (Whisper's "": no text gives it and it decodes to nothing, which is what a hole does)
        sv.id_is_int.append(is_int)
        sv.ids.append(id)
        sv.key_kind.append(0)
        sv.keys.append(string_bytes(entries.names[k]))
        kept_names.append(entries.names[k].copy())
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
    chk.pairs_allowed = True  # merges go by merge position: a file whose ids do not rise is read exactly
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
        # ids not in merge order, a token no merge makes, or one token two merges make: merging by id (with the whole
        # pre-token looked up first) would give other ids than the library's. The pair rule (tokenizer/impl/ranks.mojo
        # `RankTable.prio`) merges exactly as it does: (x, y) only when the list holds it, by its own merge position;
        # the whole pre-token is looked up first only when the file says ignore_merges. A token no merge makes is then
        # reached only that way.
        pair_tables(chk, table, ignore_merges)
    if table.missing_bytes:
        # a byte with no token is dropped, or with model.unk_token becomes the unk id (fused by fuse_unk):
        # ranks.mojo `RankTable.missing_bytes`
        if unk_id == -2:
            raise Error("tokenizer: model.unk_token is neither in the vocabulary nor an added token, and a single "
                        + "byte has no token (Hugging Face's encode fails on that byte)")
        table.unk_id = unk_id
        table.fuse_unk = fuse_unk
    return VocabTokenizer(table^, builtin_unicode_classes(), 0)


def _unk_id(doc: JsonDoc, model: Int, entries: _Entries, a: _Added) raises -> Int:
    """model.unk_token's id (-1 for none): its entry in model.vocab, else the added token of that content; -2 for a
    name the file does not hold, which `_table_from_spelled` refuses only when a byte has no token."""
    var node = step_member(doc, model, String("unk_token"))
    if node < 0 or doc.kind[node] != JSON_STRING:
        return -1
    var at = entries.place.get(doc.text[node])
    if at and doc.kind[entries.nodes[at.value()]] == JSON_NUMBER:
        return json_number_int(doc, entries.nodes[at.value()])
    for k in range(len(a.names)):  # small-loop(the added tokens)
        if a.names[k] == doc.text[node]:
            return a.ids[k]
    return -2


def _post_settings(doc: JsonDoc, root: Int, cfg_doc: JsonDoc, cfg: Int, mut s: HfTokSettings, mut post: PostProcessor,
                   mut simple: Bool) raises:
    """The post-processor, and the ids it puts around one text in `s.bos_ids` / `s.eos_ids`; tokenizer_config.json's
    add_bos_token / add_eos_token false take the ids before / after the text out. `simple`: those two lists are all it
    does."""
    post = post_processor_from_json(doc, root)  # module note TRUNCATION AND PADDING
    var mark: List[Int] = [-1]
    var around = post_encode(post, mark^, List[Int](), False, True).ids.copy()
    var texts = 0
    for i in range(len(around)):  # small-loop(the special tokens around one text)
        if around[i] < 0:
            texts += 1
        elif texts == 0:
            s.bos_ids.append(around[i])
        else:
            s.eos_ids.append(around[i])
    var plain: List[Int] = [-1]
    var without = post_encode(post, plain^, List[Int](), False, False).ids.copy()
    simple = texts == 1 and len(without) == 1
    if cfg >= 0 and cfg_doc.kind[cfg] == JSON_OBJECT:
        var flag = json_member(cfg_doc, cfg, "add_bos_token")
        var no_bos = flag >= 0 and cfg_doc.kind[flag] == JSON_FALSE
        flag = json_member(cfg_doc, cfg, "add_eos_token")
        var no_eos = flag >= 0 and cfg_doc.kind[flag] == JSON_FALSE
        if (no_bos and len(s.bos_ids) > 0) or (no_eos and len(s.eos_ids) > 0):
            if not simple:
                raise Error("tokenizer: tokenizer_config.json turns off add_bos_token or add_eos_token and the "
                            + "post_processor holds the text more than once, which is not supported")
            if no_bos:
                s.bos_ids.clear()
            if no_eos:
                s.eos_ids.clear()


def _pipeline_of(doc: JsonDoc, root: Int, model: Int, var normalizer: List[TextStep], var pre: List[TextStep],
                 var decoder: List[TextStep], has_decoder: Bool, var tables: StepTables, mut a: _Added) raises -> Pipeline:
    """The file as a pipeline; the added tokens' ids in `a`."""
    var p = Pipeline(model_from_json(doc, model))
    p.normalizer = normalizer^
    p.pre = pre^
    p.decoder = decoder^
    p.has_decoder = has_decoder
    p.tables = tables^
    var found = List[Int](capacity=len(a.names))
    for k in range(len(a.names)):  # small-loop(the added tokens, at load)
        found.append(p.model.vocab.find(a.names[k].as_bytes()))
    _added_ids(a, found, p.model.vocab.count())
    for k in range(len(a.names)):  # small-loop(the added tokens, at load)
        p.added.add(a.names[k].as_bytes(), a.ids[k], a.special[k], a.normalized[k], a.lstrip[k], a.rstrip[k],
                    a.single_word[k])
    pipeline_close_added(p)
    # the steps and the model's options as written: what the fingerprint reads beside the vocabulary and the merges
    var words = List[UInt8]()
    for k in range(json_count(doc, root)):  # small-loop(the file's parts)
        if doc.names[root][k] != "model":
            words.extend(doc.names[root][k].as_bytes())
            json_write(doc, json_item(doc, root, k), words)
    for k in range(json_count(doc, model)):  # small-loop(the model's options)
        if doc.names[model][k] != "vocab" and doc.names[model][k] != "merges":
            words.extend(doc.names[model][k].as_bytes())
            json_write(doc, json_item(doc, model, k), words)
    p.settings = string_bytes(sha256_hex(words))
    return p^


def _pipeline_tokenizer(var p: Pipeline, a: _Added, normalizer_name: String, s: HfTokSettings) raises -> HfTokenizer:
    """The tokenizer whose file runs on the pipeline: the attributes the tables would give."""
    var t = HfTokenizer(VocabTokenizer(RankTable(), UnicodeClasses(), 0))
    t.pattern = String("pipeline")
    t.normalizer = normalizer_name.copy()
    t.source = s.source.copy()
    t.added_names = a.names.copy()
    t.added_ids = a.ids.copy()
    t.special_ids = _special_ids(a.ids, a.special)
    t.bos_ids = s.bos_ids.copy()
    t.eos_ids = s.eos_ids.copy()
    t.device = s.device.copy()
    t.n_ranks = p.model.vocab.count()
    var top = -1
    for k in range(t.n_ranks):  # driver-loop: over vocabulary entries, once per load
        top = max(top, p.model.vocab.ids[k])
    for k in range(len(a.ids)):  # small-loop(the added tokens)
        top = max(top, a.ids[k])
    t.n_vocab = top + 1
    t.max_bytes = p.model.vocab.longest
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # the device form, when the steps after the text cleaning have GPU bodies (0 otherwise: the host's cores)
        t.pipe_gpu = wordpiece_route_load(p)
    t.pipe = p^
    return t^


def _read_json(path: String, mut doc: JsonDoc) raises -> Int:
    var data = List[UInt8]()
    with open(path, "r") as fh:
        data = fh.read_bytes()
    return json_parse(doc, data)


def hf_tok_from_json(doc: JsonDoc, root: Int, path: String, cfg_doc: JsonDoc, cfg: Int, device: String) raises -> HfTokenizer:
    """The tokenizer of a parsed tokenizer.json (module note)."""
    return _from_json(doc, root, path, cfg_doc, cfg, device, True)


def hf_tok_pipeline_from_json(doc: JsonDoc, root: Int, path: String) raises -> HfTokenizer:
    """The same file on the pipeline whatever its steps are: the general body the byte-level one is compared with
    (src/checks/native_tests/tokenizer_pipeline_check.mojo)."""
    var none = JsonDoc()
    return _from_json(doc, root, path, none, -1, String(), False)


def _from_json(doc: JsonDoc, root: Int, path: String, cfg_doc: JsonDoc, cfg: Int, device: String,
               tables_allowed: Bool) raises -> HfTokenizer:
    """`hf_tok_from_json`; `tables_allowed` False: never the byte-level tables."""
    hf_tok_device(device)
    if root < 0 or doc.kind[root] != JSON_OBJECT:
        raise Error("tokenizer: not a JSON object")
    var model = step_member(doc, root, String("model"))
    if model < 0 or doc.kind[model] != JSON_OBJECT:
        raise Error("tokenizer: model is not an object")
    var kind = model_kind(doc, model)
    if step_member(doc, model, String("dropout")) >= 0 and json_truthy(doc, step_member(doc, model, String("dropout"))):
        raise Error("tokenizer: model.dropout is not supported (it makes encode random)")
    var tables = StepTables()
    var normalizer = List[TextStep]()
    var pre = List[TextStep]()
    var decoder = List[TextStep]()
    var norm = step_member(doc, root, String("normalizer"))
    var dec = step_member(doc, root, String("decoder"))
    normalizer_from_json(doc, norm, tables, normalizer)
    pre_from_json(doc, step_member(doc, root, String("pre_tokenizer")), tables, pre)
    decoder_from_json(doc, dec, tables, decoder)
    var added = _read_added(doc, root)
    var s = HfTokSettings()
    var ig = json_member(doc, model, "ignore_merges")
    if ig >= 0 and doc.kind[ig] != JSON_TRUE and doc.kind[ig] != JSON_FALSE and doc.kind[ig] != JSON_NULL:
        raise Error("TypeError: ignore_merges must be a bool")
    s.ignore_merges = ig >= 0 and doc.kind[ig] == JSON_TRUE
    s.source = path
    s.device = device
    var post = PostProcessor()
    var simple = True
    _post_settings(doc, root, cfg_doc, cfg, s, post, simple)
    if kind == MODEL_BPE:
        var vocab = step_member(doc, model, String("vocab"))
        if vocab < 0 or doc.kind[vocab] != JSON_OBJECT:
            raise Error("tokenizer: model.vocab is not an object")
        var merges = step_member(doc, model, String("merges"))
        if merges >= 0 and doc.kind[merges] != JSON_ARRAY:
            raise Error("tokenizer: model.merges is not a list")
        var entries = _vocab_entries(doc, vocab)
        var found = List[Int](capacity=len(added.names))
        for k in range(len(added.names)):  # small-loop(the added tokens, at load)
            var at = entries.place.get(added.names[k])
            var node = entries.nodes[at.value()] if at else -1
            found.append(json_number_int(doc, node) if node >= 0 and doc.kind[node] == JSON_NUMBER else -1)
        _added_ids(added, found, len(entries.names))
        if tables_allowed and _byte_level_form(doc, model, merges, entries, added, normalizer, pre, decoder, tables,
                                               s):
            s.added_names = added.names.copy()
            s.added_ids = added.ids.copy()
            s.added_special = added.special.copy()
            for k in range(len(added.names)):  # small-loop(the added tokens)
                s.added_strip.append((SP_LSTRIP if added.lstrip[k] else 0) | (SP_RSTRIP if added.rstrip[k] else 0))
            _settle(s)
            var tok = _table_from_spelled(doc, entries, s.added_ids, merges, s.ignore_merges,
                                          _unk_id(doc, model, entries, added), step_flag(doc, model, String("fuse_unk"), False))
            # the form's last property, read from the table once: every merge ranks above the merges its parts need
            # (tokenizer/impl/ranks.mojo `ranks_rise`, the bound on the GPU's rounds over a long word); a file
            # without it runs on the pipeline (the heap, n log n, on the host's cores)
            if tok.ranks.ranks_rise():
                tok.pattern = _pattern_code(s.pattern)
                var t = _finish(tok^, s, True)
                return _with_post(t^, post^, simple, cfg_doc, cfg)
    var p = _pipeline_of(doc, root, model, normalizer^, pre^, decoder^, dec >= 0, tables^, added)
    var t = _pipeline_tokenizer(p^, added, step_name(doc, norm) if norm >= 0 else String(), s)
    return _with_post(t^, post^, simple, cfg_doc, cfg)


def _with_post(var t: HfTokenizer, var post: PostProcessor, simple: Bool, cfg_doc: JsonDoc, cfg: Int) raises -> HfTokenizer:
    """The post-processor set, and bos_token_id / eos_token_id: the first id before the text, the last after it, or
    the added token tokenizer_config.json names."""
    t.post = post^
    t.simple_post = simple
    t.bos_token_id = t.bos_ids[0] if len(t.bos_ids) > 0 else -1
    t.eos_token_id = t.eos_ids[len(t.eos_ids) - 1] if len(t.eos_ids) > 0 else -1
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
                raise Error("tokenizer: the directory holds a tokenizer.model and no tokenizer.json; only a "
                            + "tokenizer.json is read")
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


def _nfc_runs(t: HfTokenizer, data: Span[UInt8, _], is_text: Bool) raises -> List[UInt8]:
    """NFC of a text; of encode_bytes' bytes (`is_text` False) over each well-formed stretch, a byte that starts no
    well-formed sequence kept as it stands between them (tokenizer/pipeline.mojo `form_over_valid_runs`, the same
    rule): valid UTF-8 is one stretch, so encode_bytes of a text's bytes is encode of the text."""
    if is_text:
        return nfc_normalize(t.tables, data)
    var made = List[UInt8](capacity=len(data))
    var run = 0
    var i = 0
    while i <= len(data):  # small-loop(one text's characters: one pass, encode_bytes only)
        var bad = False
        var width = 1
        if i < len(data):
            var s = char_at(data, i)
            bad = s[0] < 0
            width = s[1]
        if i == len(data) or bad:
            if i > run:
                made.extend(nfc_normalize(t.tables, data[run:i]))
            if bad:
                made.append(data[i])
            run = i + 1
        i += width
    return made^


def _nfc_text(t: HfTokenizer, data: List[UInt8], allow: Bool, is_text: Bool) raises -> List[UInt8]:
    """The NFC of a text as the pipeline takes it: the added tokens stand in the raw text, so what follows one is
    normalized apart from it (a mark after a token does not compose with the token's last character)."""
    var n = len(data)
    var cut = 0
    var made = List[UInt8]()
    if len(t.tok.sp_id) > 0 and (allow or t.tok.n_always > 0):
        var p = 0
        while p < n:  # small-loop(one text's bytes, only of a text that is not ASCII)
            var r = t.tok._match_at(data, p, n, allow)
            if r < 0:
                p += 1
                continue
            p += t.tok.sp_length[r]
            if p < n and data[p] >= 0x80:
                made.extend(_nfc_runs(t, Span(data)[cut:p], is_text))
                cut = p
    if cut == 0:
        return _nfc_runs(t, Span(data), is_text)
    made.extend(_nfc_runs(t, Span(data)[cut:n], is_text))
    return made^


def hf_tok_encode(t: HfTokenizer, data: List[UInt8], is_text: Bool, add_special: Bool, allow: Bool) raises -> List[Int]:
    """encode(text, *, add_special_tokens, allow_special) / encode_bytes(data, *, allow_special): the ids of the text
    with the post-processor's ids around them. The ids of the tables come from the host or the device, those of the
    pipeline from the host's cores or, in its device form on a GPU library, the device (tokenizer/wordpiece_route.mojo)."""
    var ids: List[Int]
    if t.pipe:
        ids = vocab_ids_sabotage(_pipe_ids(t, data, is_text, allow))
    elif t.nfc and not nfc_is_ascii(Span(data)):
        ids = _encode_bytes(t, _nfc_text(t, data, allow, is_text), allow)
    else:
        ids = _encode_bytes(t, data, allow)
    if not t.simple_post:
        return post_encode(t.post, ids^, List[Int](), False, add_special).ids.copy()
    if not add_special:
        return ids^
    var whole = List[Int](capacity=len(ids) + len(t.bos_ids) + len(t.eos_ids))
    whole.extend(t.bos_ids.copy())
    whole.extend(ids^)
    whole.extend(t.eos_ids.copy())
    return whole^


def _pipe_ids(t: HfTokenizer, data: List[UInt8], is_text: Bool, allow: Bool) raises -> List[Int]:
    """A pipeline's ids: its device form on a GPU library when it has one, else the host's cores."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if t.pipe_gpu != 0:
            return wordpiece_route_encode(t.pipe_gpu, t.pipe.value(), data, is_text, allow)
    return pipeline_encode(t.pipe.value(), data, is_text, allow)


def _pipe_bytes(t: HfTokenizer, ids: List[Int]) raises -> List[UInt8]:
    """A pipeline's decode: on the device when its decoder has a device body there, else the host's cores."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if t.pipe_gpu != 0 and wordpiece_route_decodes(t.pipe_gpu):
            return wordpiece_route_decode(t.pipe_gpu, ids)
    return pipeline_decode(t.pipe.value(), ids)


def _encode_bytes(t: HfTokenizer, bytes: List[UInt8], allow: Bool) raises -> List[Int]:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return vocab_encode_ids(t.tok, bytes, allow)
    else:
        if t.gpu_table == 0:
            return vocab_encode_ids(t.tok, bytes, allow)  # `_finish`: a table the GPU's rounds are not bounded on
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
    """decode_bytes(ids): an id with no token or past the table renders nothing (Hugging Face's decode skips it); a
    negative id refused by value and position."""
    if t.pipe:
        return _pipe_bytes(t, ids)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return vocab_decode_ids(t.tok, ids)
    else:
        if t.gpu_table == 0:
            return vocab_decode_ids(t.tok, ids)  # `_finish`: a table kept on the host
        var nids = len(ids)
        if nids == 0:
            return List[UInt8]()
        var cap = nids * t.max_bytes
        var out = List[UInt8](length=max(cap, 1), fill=UInt8(0))
        var total = vocab_gpu_decode(t.gpu_table, Int(ids.unsafe_ptr()), nids, Int(out.unsafe_ptr()), cap)
        if total < 0:
            var at = -1 - total
            if at >= nids:
                raise Error("RuntimeError: tokenizer (gpu) decode reported position " + String(at))
            # the host's words (tokenizer/vocab.mojo `append_decoded`): only a negative id is refused
            raise Error("ValueError: id " + String(ids[at]) + " at position " + String(at) + " is negative")
        if total > cap:
            raise Error("RuntimeError: tokenizer (gpu) decoded " + String(total) + " bytes into room for " + String(cap))
        out.resize(total, UInt8(0))
        _ = len(ids)
        return out^


def hf_tok_without_special(t: HfTokenizer, ids: List[Int], mut lengths: List[Int], batch: Bool) raises -> List[Int]:
    """The ids of `lengths`' sequences, back to back, less the special added tokens' (Hugging Face's
    decode(skip_special_tokens=True)); `lengths` is brought to what is left. A negative id is refused here, by its place in
    the caller's sequence (`batch`: and the sequence's). Only a call that asks for it runs this."""
    var out = List[Int](capacity=len(ids))
    var at = 0
    for s in range(len(lengths)):  # small-loop(the sequences)
        var before = len(out)
        for i in range(lengths[s]):  # small-loop(one sequence's ids: a bisection each)
            var id = ids[at + i]
            if id < 0:
                var refusal = "ValueError: id " + String(id) + " at position " + String(i) + " is negative"
                raise Error(_at_item(refusal, "sequence", s) if batch else refusal)
            var lo = 0
            var hi = len(t.special_ids)
            while lo < hi:  # small-loop(the bisection)
                var mid = (lo + hi) // 2
                if t.special_ids[mid] < id:
                    lo = mid + 1
                else:
                    hi = mid
            if lo == len(t.special_ids) or t.special_ids[lo] != id:
                out.append(id)
        at += lengths[s]
        lengths[s] = len(out) - before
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


def _at_item(error: String, what: String, k: Int) -> String:
    """A batch item's refusal: the one-call words, then which item (the caller's index from 0)."""
    return error + " (" + what + " " + String(k) + " of the batch)"


def _ids_slice(ids: List[Int], start: Int, stop: Int) -> List[Int]:
    """ids[start:stop] as its own list (one sequence of a batch)."""
    var seq = List[Int](capacity=max(stop - start, 0))
    for i in range(start, stop):  # small-loop(one sequence's ids: the copy the one-call decode takes)
        seq.append(ids[i])
    return seq^


def _batch_on_device(t: HfTokenizer) -> Bool:
    """The tokenizer encodes on the device (a GPU library's tables or a pipeline's device form)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        return t.gpu_table != 0 or t.pipe_gpu != 0


def hf_tok_encode_batch(t: HfTokenizer, texts: List[List[UInt8]], is_text: Bool, add_special: Bool, allow: Bool,
                        mut counts: List[Int]) raises -> List[Int]:
    """encode_batch(texts, *, add_special_tokens, allow_special): every text encoded ALONE (`hf_tok_encode`), the ids
    back to back in the texts' order and each text's id count in `counts`: the same ids as one call per text.

    WHERE IT RUNS. On the host the texts are shared among the cores (`host_parallelize`, one text per item; a long
    text's own split inside `pipeline_encode` runs on the calling worker, core/host_parallel.mojo NESTED REGIONS); the
    ids land in per-text lists and are joined in order, so the cores' order never moves an id. A GPU library's device
    forms take the texts one after the other, each one device encode (`vocab_gpu_encode` / `wordpiece_route_encode`:
    the device's added-token chain and its segments are those of one text, so texts are not joined into one launch).
    A refusal names the text's index; the lowest refused index is the one reported."""
    var n = len(texts)
    var per = List[List[Int]](capacity=n)
    var errors = List[String](capacity=n)
    for _ in range(n):  # small-loop(the batch's texts: one empty slot each)
        per.append(List[Int]())
        errors.append(String())
    if n < 2 or _batch_on_device(t):
        for k in range(n):  # driver-loop: over the caller's texts (each one device encode, or the one text)
            try:
                per[k] = hf_tok_encode(t, texts[k], is_text, add_special, allow)
            except error:
                raise Error(_at_item(String(error), "text", k))
    else:
        var text_bytes = 0
        for k in range(n):  # small-loop(the batch's texts: their bytes)
            text_bytes += len(texts[k])
        var t_at = Pointer(to=t)
        var texts_at = Pointer(to=texts)
        var per_at = Int(per.unsafe_ptr())
        var errors_at = Int(errors.unsafe_ptr())

        def _one(k: Int) {imm t_at, imm texts_at, imm per_at, imm errors_at, imm is_text, imm add_special, imm allow}:
            try:
                var mine = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=per_at).unsafe_offset(k)
                mine[] = hf_tok_encode(t_at[], texts_at[][k], is_text, add_special, allow)
            except error:
                var bad = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at).unsafe_offset(k)
                bad[] = String(error)

        host_parallelize(_one, n, 512 * n + 64 * text_bytes)  # a byte: its cut, its table reads and its share of the merges
        for k in range(n):  # small-loop(the batch's texts: the first refusal, in order)
            if errors[k].byte_length() > 0:
                raise Error(_at_item(errors[k], "text", k))
    counts.clear()
    var total = 0
    for k in range(n):  # small-loop(the batch's texts: the sizes)
        total += len(per[k])
    var ids = List[Int](capacity=total)
    for k in range(n):  # small-loop(the batch's texts: one join in order)
        counts.append(len(per[k]))
        for i in range(len(per[k])):  # small-loop(one text's ids: the join)
            ids.append(per[k][i])
    return ids^


def hf_tok_decode_batch(t: HfTokenizer, ids: List[Int], lengths: List[Int], errors: String,
                        mut sizes: List[Int]) raises -> List[UInt8]:
    """decode_batch(batch, errors='replace'): every id sequence decoded ALONE (`hf_tok_decode`), the texts' UTF-8
    bytes back to back in order and each text's byte count in `sizes`: the same text as one call per sequence.
    `ids` holds the sequences back to back, `lengths` each one's id count. The policy is checked once, before
    anything is decoded. Host: the sequences shared among the cores; a GPU library's device decode: one after the
    other (`hf_tok_encode_batch`'s rule). A refusal names the sequence's index."""
    var n = len(lengths)
    if utf8_policy_code(errors) < 0:
        raise Error(UTF8_POLICY_TEXT)
    var starts = List[Int](capacity=n + 1)
    var at = 0
    for k in range(n):  # small-loop(the batch's sequences: their starts)
        if lengths[k] < 0:
            raise Error("ValueError: decode_batch: sequence " + String(k) + " has a negative length")
        starts.append(at)
        at += lengths[k]
    if at != len(ids):
        raise Error("ValueError: decode_batch: the sequence lengths sum to " + String(at) + ", the ids are "
            + String(len(ids)))
    starts.append(at)
    var per = List[List[UInt8]](capacity=n)
    var bad = List[String](capacity=n)
    for _ in range(n):  # small-loop(the batch's sequences: one empty slot each)
        per.append(List[UInt8]())
        bad.append(String())
    if n < 2 or _batch_on_device(t):
        for k in range(n):  # driver-loop: over the caller's sequences (each one device decode, or the one sequence)
            try:
                per[k] = hf_tok_decode(t, _ids_slice(ids, starts[k], starts[k + 1]), errors)
            except error:
                raise Error(_at_item(String(error), "sequence", k))
    else:
        var t_at = Pointer(to=t)
        var ids_at = Pointer(to=ids)
        var starts_at = starts.unsafe_ptr()
        var per_at = Int(per.unsafe_ptr())
        var bad_at = Int(bad.unsafe_ptr())
        var errors_at = Pointer(to=errors)

        def _one(k: Int) {imm t_at, imm ids_at, imm starts_at, imm per_at, imm bad_at, imm errors_at}:
            try:
                var mine = MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=per_at).unsafe_offset(k)
                mine[] = hf_tok_decode(t_at[], _ids_slice(ids_at[], starts_at[unsafe_offset=k], starts_at[unsafe_offset=k + 1]), errors_at[])
            except error:
                var slot = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=bad_at).unsafe_offset(k)
                slot[] = String(error)

        host_parallelize(_one, n, 512 * n + 64 * len(ids))  # an id: its table read and its few bytes
        for k in range(n):  # small-loop(the batch's sequences: the first refusal, in order)
            if bad[k].byte_length() > 0:
                raise Error(_at_item(bad[k], "sequence", k))
    sizes.clear()
    var total = 0
    for k in range(n):  # small-loop(the batch's sequences: the sizes)
        total += len(per[k])
    var joined = List[UInt8](capacity=max(total, 1))
    for k in range(n):  # small-loop(the batch's sequences: one join in order)
        sizes.append(len(per[k]))
        for i in range(len(per[k])):  # small-loop(one text's bytes: the join)
            joined.append(per[k][i])
    _ = len(starts)
    return joined^


def hf_tok_pretokenize(t: HfTokenizer, mut data: List[UInt8]) raises -> List[Int]:
    """pretokenize(data): the m + 1 offsets of the pre-tokenizer's pieces into `data`, which a pipeline replaces by
    its pieces back to back when its steps rewrite the text (the byte alphabet's characters read back as bytes). The
    normalizer and the added tokens take no part."""
    if t.pipe:
        var offsets = List[Int]()
        data = pipeline_pretokenize(t.pipe.value(), data, offsets)
        return offsets^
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
    newline. A file that runs on the pipeline: the pipeline's identity stream (tokenizer/pipeline.mojo)."""
    if t.pipe:
        var around = _ids_tuple_text(t.bos_ids) + _ids_tuple_text(t.eos_ids) + String(UNICODE_VERSION_PINNED)
        return pipeline_fingerprint(t.pipe.value(), around.as_bytes())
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
