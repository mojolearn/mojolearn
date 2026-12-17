# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A tokenizer pipeline's device form on a GPU library, chosen once per load by properties of its steps
(`wordpiece_device_form`): a WordPiece model, and pre-tokenizer steps each of which has a GPU body
(BertPreTokenizer, WhitespaceSplit, Punctuation in any behavior, Whitespace; none at all is one too). Such a file
encodes as the byte-level BPE files do on a GPU library (tokenizer/gpu/vocab_gpu.mojo): the text cleaning on the
host (the normalizer steps and the added-token matching they need: `pipeline_sections`, as transformer/
hf_tokenizer_core.mojo `_nfc_text` normalizes on the host), the pre-tokenizer and the model on the device
(tokenizer/gpu/wordpiece_gpu.mojo). Its decode runs on the device too when its decoder is the WordPiece step or none
(`WPG_DECODE_*`); another decoder chain decodes on the host's cores, as every other pipeline does.

The device form gives the host pipeline's ids and bytes: the same steps' rules on the same tables
(src/checks/native_tests/wordpiece_gpu_identity.mojo compares the two on every GPU column).

Cost (AGENTS.md "Care"): at load one pass over the vocabulary (the spelling of each id) and the class tables, the
upload once; per encode the host's text cleaning, one copy of its sections into one buffer (a placeholder byte per
added token) and one device call; per decode one device call.
"""
from tokenizer.gpu.bpe_gpu import bpe_gpu_ctx
from tokenizer.gpu.wordpiece_gpu import (
    WPG_WHITE_SPLIT, WPG_PUNCTUATION, WPG_WORDS, WPG_DECODE_HOST, WPG_DECODE_JOIN, WPG_DECODE_WORDPIECE,
    WordPieceGpuTable, wordpiece_gpu_store, wordpiece_gpu_free, wordpiece_gpu_encode, wordpiece_gpu_decode,
    wordpiece_gpu_decodes,
)
from tokenizer.impl.bert_classes_table import BERT_PUNCTUATION_RANGES
from tokenizer.impl.unicode_steps import UC_MARK, UC_ND, UC_PC
from tokenizer.pipeline import Pipeline, pipeline_sections
from tokenizer.step_types import (
    PRE_BERT, PRE_WHITESPACE, PRE_WHITESPACE_SPLIT, PRE_PUNCTUATION, DEC_WORDPIECE, SPLIT_REMOVED, SPLIT_ISOLATED,
)
from tokenizer.token_model import MODEL_WORDPIECE

comptime _CLEANUP = " .|.| ?|?| !|!| ,|,| ' |'| n't|n't| 'm|'m| do not| don't| 's|'s| 've|'ve| 're|'re"
"""tokenizer/wordpiece_decoder.mojo `wordpiece_cleanup`'s eleven (pattern, replacement) pairs in order, '|' between
the texts (no text holds one)."""


def wordpiece_device_form(p: Pipeline) -> Bool:
    """Whether every step after the text cleaning has a GPU body (module note)."""
    if p.model.kind != MODEL_WORDPIECE:
        return False
    for s in range(len(p.pre)):  # small-loop(the pre-tokenizer steps, at load)
        var k = p.pre[s].kind
        if k != PRE_BERT and k != PRE_WHITESPACE and k != PRE_WHITESPACE_SPLIT and k != PRE_PUNCTUATION:
            return False
    return True


def _hex6(view: Span[UInt8, _], at: Int) -> Int:
    var value = 0
    for k in range(6):  # small-loop(the six digits of one code point)
        var c = Int(view[at + k])
        value = value * 16 + (c - 48 if c <= 57 else c - 55)
    return value


def _punct_pairs() -> List[Int]:
    """The crate's punctuation runs (tokenizer/impl/bert_classes_table.mojo) as [first, last] pairs."""
    var view = StaticString(BERT_PUNCTUATION_RANGES).as_bytes()
    var pairs = List[Int](capacity=len(view) // 6)
    for r in range(len(view) // 12):  # small-loop(the class's runs, at load)
        pairs.append(_hex6(view, 12 * r))
        pairs.append(_hex6(view, 12 * r + 6))
    return pairs^


def _union(a: List[Int], b: List[Int]) -> List[Int]:
    """Two ascending [first, last] pair lists as one, overlapping and touching runs merged."""
    var merged = List[Int](capacity=len(a) + len(b))
    var i = 0
    var j = 0
    while i < len(a) or j < len(b):  # small-loop(the runs of two classes, at load)
        var first: Int
        var last: Int
        if j >= len(b) or (i < len(a) and a[i] <= b[j]):
            first = a[i]
            last = a[i + 1]
            i += 2
        else:
            first = b[j]
            last = b[j + 1]
            j += 2
        var m = len(merged)
        if m > 0 and first <= merged[m - 1] + 1:
            merged[m - 1] = max(merged[m - 1], last)
        else:
            merged.append(first)
            merged.append(last)
    return merged^


def wordpiece_route_load(p: Pipeline) raises -> Int:
    """The device tables of a pipeline in its device form, uploaded once: their handle; 0 for any other pipeline."""
    if not wordpiece_device_form(p):
        return 0
    var steps = List[Int]()
    var word = List[Int]()
    for s in range(len(p.pre)):  # small-loop(the pre-tokenizer steps, at load)
        var k = p.pre[s].kind
        if k == PRE_BERT:
            steps.append(WPG_WHITE_SPLIT)
            steps.append(SPLIT_REMOVED)
            steps.append(WPG_PUNCTUATION)
            steps.append(SPLIT_ISOLATED)
        elif k == PRE_WHITESPACE_SPLIT:
            steps.append(WPG_WHITE_SPLIT)
            steps.append(SPLIT_REMOVED)
        elif k == PRE_PUNCTUATION:
            steps.append(WPG_PUNCTUATION)
            steps.append(p.pre[s].behavior)
        else:
            steps.append(WPG_WORDS)
            steps.append(0)
            if len(word) == 0:
                # \w: Alphabetic (the step's property index), every mark, Nd, Pc (Join_Control in the kernel)
                word = _union(p.tables.property_ranges[p.pre[s].number],
                              p.tables.category_ranges(UC_MARK | (1 << UC_ND) | (1 << UC_PC)))
    ref vocab = p.model.vocab
    # each id's spelling: an added token's content first, then the vocabulary's (pipeline.mojo `pipeline_tokens`)
    var top = -1
    for e in range(vocab.count()):  # driver-loop: over vocabulary entries, once per load
        top = max(top, vocab.ids[e])
    for a in range(p.added.count()):  # small-loop(the added tokens, at load)
        top = max(top, p.added.id[a])
    var nspell = top + 1
    var spell_arena = vocab.arena.copy()
    var spell_off = List[Int](length=max(nspell, 1), fill=0)
    var spell_len = List[Int](length=max(nspell, 1), fill=-1)
    for a in range(p.added.count()):  # small-loop(the added tokens, at load)
        var id = p.added.id[a]
        if id >= 0 and p.added.of_id(id) == a:
            spell_off[id] = len(spell_arena)
            spell_len[id] = p.added.length[a]
            var at = p.added.offset[a]
            spell_arena.extend(Span(p.added.arena)[at : at + p.added.length[a]])
    for e in range(vocab.count()):  # driver-loop: over vocabulary entries, once per load
        var id = vocab.ids[e]
        if spell_len[id] < 0 and vocab.entry(id) == e:
            spell_off[id] = vocab.offset[e]
            spell_len[id] = vocab.length[e]
    var mode = WPG_DECODE_HOST
    var dprefix = List[UInt8]()
    var cleanup = False
    if not p.has_decoder:
        mode = WPG_DECODE_JOIN
    elif len(p.decoder) == 1 and p.decoder[0].kind == DEC_WORDPIECE:
        mode = WPG_DECODE_WORDPIECE
        dprefix = p.decoder[0].text.copy()
        cleanup = p.decoder[0].flag_a
    var pat = List[UInt8]()
    var pat_off: List[Int] = [0]
    var texts = StaticString(_CLEANUP).as_bytes()
    for i in range(len(texts)):  # small-loop(the clean-up texts, at load)
        if texts[i] == 124:  # '|'
            pat_off.append(len(pat))
        else:
            pat.append(texts[i])
    pat_off.append(len(pat))
    var table = WordPieceGpuTable(
        bpe_gpu_ctx(), vocab.arena, vocab.offset, vocab.length, vocab.ids, vocab.buckets, vocab.mask, vocab.longest,
        p.model.prefix, p.model.unk_id, p.model.max_chars, _punct_pairs(), word, steps^, spell_arena, spell_off,
        spell_len, mode, dprefix, cleanup, pat, pat_off,
    )
    return wordpiece_gpu_store(table^)


def wordpiece_route_free(handle: Int) raises:
    if handle != 0:
        wordpiece_gpu_free(handle)


def wordpiece_route_encode(handle: Int, p: Pipeline, text: List[UInt8], is_text: Bool, allow_special: Bool) raises -> List[Int]:
    """The text's ids without the post-processor's: the text cleaning on the host, the rest on the device."""
    var sections = pipeline_sections(p, text, is_text, allow_special)
    var n = sections.count()
    var bytes = List[UInt8](capacity=len(sections.text) + n)
    var off = List[Int](capacity=n + 1)
    var fixed = List[Int](capacity=n)
    for k in range(n):  # small-loop(the sections between the added tokens of one text)
        off.append(len(bytes))
        if sections.fixed[k] >= 0:
            bytes.append(0)  # the added token's placeholder byte
            fixed.append(sections.fixed[k])
        else:
            bytes.extend(Span(sections.text)[sections.starts[k] : sections.end(k)])
            fixed.append(-1)
    off.append(len(bytes))
    return wordpiece_gpu_encode(handle, bytes, off, fixed)


def wordpiece_route_decodes(handle: Int) raises -> Bool:
    """Whether the file's decoder has a device body."""
    return wordpiece_gpu_decodes(handle)


def wordpiece_route_decode(handle: Int, ids: List[Int]) raises -> List[UInt8]:
    return wordpiece_gpu_decode(handle, ids)
