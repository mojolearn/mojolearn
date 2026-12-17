# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.models.Tokenizer` on the GPU (tokenizer/gpu/vocab_gpu.mojo, the `device="gpu"` side)
against the host column (tokenizer/vocab.mojo `VocabTokenizer.encode` / `append_decoded`), id for id
and byte for byte, for the GPT-2, Llama 3 and Qwen 2 patterns, with and without the added-token
split (lane vdf2-tokmodel, 2026-11-24).

The vocabulary is the 256 single bytes plus merged tokens (so the per-piece merge runs); the added
tokens overlap on purpose: `<|endoftext|>` and its prefix `<|end`, `<|e`, a self-overlapping `aa`
(`aaaaa`: leftmost first), and a token holding a newline and a space (it cuts whitespace runs and
contractions, so the Llama 3 / Qwen 2 cut must stop at each segment's end). The texts cover the
pre-tokenizer fixture of pretokenize_gpu_identity.mojo plus tokens at the start, the end, adjacent
to each other and inside words; one long text runs many pointer-jumping levels. Decode covers
added ids, rank ids, ids with no token skipped, and the first negative id's position.

tokenizer.json forms (2026-12-16): `aa` is an added token the file marks "special": false, so it
is matched with allow_special False too (the host's `n_always`); the table ends with a HOLE (an
id with no token, `table_from_tokens(..., holes=True)`), which decode skips on both columns (a negative id refused); and
every pattern runs with the Digits step off, isolating each number, and keeping number runs, over
texts with ASCII, Arabic-Indic, superscript, fraction and Bengali numbers, a space before a digit
and digits beside added tokens. Added tokens with lstrip (`<m>`), rstrip (`<r>`, not special) and
both (`<lr>`) take ASCII and non-ASCII whitespace (U+3000, U+00A0, U+2003, U+0085) beside them,
never into the previous token, on both columns."""
from std.testing import TestSuite, assert_equal, assert_true

from tokenizer.encoding import string_bytes
from tokenizer.impl.pretokenize import (
    PATTERN_SPACE_LED, PATTERN_CASELESS_DIGITS3, PATTERN_CASELESS_DIGIT1, DIGITS_NONE, DIGITS_INDIVIDUAL, DIGITS_CONTIGUOUS,
)
from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.impl.vocab_build import table_from_tokens
from tokenizer.vocab import VocabTokenizer
from tokenizer.gpu.vocab_gpu import vocab_gpu_decode, vocab_gpu_encode, vocab_gpu_free, vocab_gpu_load_tokenizer


def _tokenizer(pattern: Int, digits: Int = DIGITS_NONE, drop: Bool = False) raises -> VocabTokenizer:
    """With `drop`, single bytes with no token (holes): 0xC0, 0xC1, 0xF5 .. 0xFF as GPT-NeoX leaves out, and 'x'
    (0x78), 0xC3 (the lead byte of 'é', which stays a token) and the newline, which the texts hold."""
    var arena = List[UInt8]()
    var lengths = List[Int]()
    for b in range(256):
        if drop and (b == 0xC0 or b == 0xC1 or b >= 0xF5 or b == 0x78 or b == 0xC3 or b == 0x0A):
            lengths.append(0)
            continue
        arena.append(UInt8(b))
        lengths.append(1)
    var merged: List[String] = ["th", "he", "the", " t", " the", "in", "ing", " c", "at", " cat", "'s", "ll",
        "er", "aa", "  ", "\n\n", "12", "é", "日本"]
    for i in range(len(merged)):
        var bytes = string_bytes(merged[i])
        for k in range(len(bytes)):
            arena.append(bytes[k])
        lengths.append(len(bytes))
    lengths.append(0)  # a hole: the last id has no token
    var ranks = table_from_tokens(arena, lengths, True)
    var top = ranks.n_tokens()
    var tok = VocabTokenizer(ranks^, builtin_unicode_classes(), pattern)
    tok.digits = digits
    var specials: List[String] = ["<|endoftext|>", "<|end", "<|e", "aa", "\n <sep>", "<m>", "<r>", "<lr>"]
    var special: List[Bool] = [True, True, True, False, True, True, False, True]
    # lstrip (2) on <m>, rstrip (4) on <r> (matched in every text), both on <lr> (tokenizer/vocab.mojo SP_*)
    var strip: List[Int] = [0, 0, 0, 0, 0, 2, 4, 6]
    var sp_arena = List[UInt8]()
    var sp_lengths = List[Int]()
    var sp_ids = List[Int]()
    for i in range(len(specials)):
        var bytes = string_bytes(specials[i])
        for k in range(len(bytes)):
            sp_arena.append(bytes[k])
        sp_lengths.append(len(bytes))
        sp_ids.append(top + 3 + i)
    tok.set_specials(sp_arena, sp_lengths, sp_ids, special, strip)
    return tok^


def _load(tok: VocabTokenizer) raises -> Int:
    return vocab_gpu_load_tokenizer(tok)


def _texts() -> List[List[UInt8]]:
    var texts: List[String] = [
        "the cat's hat, they'll go; we've IT'S ''s 's  's I'M you'Re WE'VE",
        "a  b   c\n\n  in   ",
        "tab\t\tend \t x\r\n",
        "naïve café 日本語 １２３ 12 345 1234567 x9y88z",
        "Hello!!\n\n world...\r\n\r\n  \n  x   \n",
        "<|endoftext|>the cat<|endoftext|><|endoftext|> the<|end <|e<|endof",
        "aaaaa baaab aa",
        "words  \n <sep>  more\n <sep>\n <sep>'s x'\n <sep>ll",
        "end with a token<|endoftext|>",
        "<|e",
        "   ",
        "x",
        "\n",
        " 5",
        "a  5 ",
        "in 2026, 7 of 10 x1y22z333",
        "٣٤٥ arabic ½ ² ৩ 🙂🙂 9🙂",
        "aa1aa22<|endoftext|>3<|e4\n <sep>55",
        "x \t <m>y<m>  <r> 　 z<lr>\n\n<m><r>  ",
        " <m>aa  <m><lr> <lr>  5<r> 9",
    ]
    var out = List[List[UInt8]]()
    for i in range(len(texts)):
        out.append(string_bytes(texts[i]))
    var bad: List[UInt8] = [0x61, 0xFF, 0x20, 0x80, 0x80, 0x62, 0xC3, 0x20, 0xE6, 0x97, 0x20, 0xF0, 0x9F, 0x98]
    out.append(bad^)
    out.append(List[UInt8]())
    return out^


def _check(tok: VocabTokenizer, handle: Int, data: List[UInt8], allow: Bool) raises:
    var host = tok.encode(data, allow)
    var n = len(data)
    var ids = List[Int32](length=max(n, 1), fill=Int32(-1))
    var count = vocab_gpu_encode(handle, Int(data.unsafe_ptr()), n, allow, Int(ids.unsafe_ptr()))
    var what = "pattern " + String(tok.pattern) + ", allow " + String(allow) + ", " + String(n) + " bytes"
    assert_equal(count, len(host), "id count, " + what)
    for i in range(count):
        assert_equal(Int(ids[i]), host[i], "id " + String(i) + ", " + what)
    # decode: the host's bytes for the same ids
    var wide = List[Int](capacity=count)
    for i in range(count):
        wide.append(host[i])
    var expect = List[UInt8]()
    for k in range(len(wide)):
        tok.append_decoded(expect, wide[k], k)
    var cap = max(len(wide) * tok.max_token_bytes(), 1)
    var out = List[UInt8](length=cap, fill=UInt8(0))
    var total = vocab_gpu_decode(handle, Int(wide.unsafe_ptr()), len(wide), Int(out.unsafe_ptr()), cap)
    assert_equal(total, len(expect), "decoded bytes, " + what)
    for i in range(total):
        assert_equal(Int(out[i]), Int(expect[i]), "decoded byte " + String(i) + ", " + what)
    _ = len(ids)
    _ = len(wide)
    _ = len(out)


def test_every_pattern_matches_the_host_column() raises:
    var texts = _texts()
    var patterns: List[Int] = [PATTERN_SPACE_LED, PATTERN_CASELESS_DIGITS3, PATTERN_CASELESS_DIGIT1]
    var digit_modes: List[Int] = [DIGITS_NONE, DIGITS_INDIVIDUAL, DIGITS_CONTIGUOUS]
    for p in range(len(patterns)):
        for d in range(len(digit_modes)):
            var tok = _tokenizer(patterns[p], digit_modes[d])
            var handle = _load(tok)
            for t in range(len(texts)):
                _check(tok, handle, texts[t], False)
                _check(tok, handle, texts[t], True)
            vocab_gpu_free(handle)


def test_a_long_text_matches_the_host_column() raises:
    var texts = _texts()
    var long = List[UInt8]()
    for _ in range(200):
        for t in range(len(texts)):
            for b in range(len(texts[t])):
                long.append(texts[t][b])
    var patterns: List[Int] = [PATTERN_SPACE_LED, PATTERN_CASELESS_DIGITS3, PATTERN_CASELESS_DIGIT1]
    for p in range(len(patterns)):
        var tok = _tokenizer(patterns[p], DIGITS_INDIVIDUAL)
        var handle = _load(tok)
        _check(tok, handle, long, False)
        _check(tok, handle, long, True)
        vocab_gpu_free(handle)


def test_long_whitespace_beside_added_tokens_matches_the_host_column() raises:
    """Runs of thousands of whitespace characters of one to three bytes around tokens that take the whitespace before
    them (`<m>`), after them (`<r>`) or both (`<lr>`): a run is read from scans, never walked by a thread. Beside a run
    cut short by another token, a letter, and the ends of the text; words of more than 512 letters between them."""
    var gaps: List[String] = [" ", chr(0x3000), chr(0xA0) + "\n", "\t " + chr(0x2003)]
    var parts: List[String] = ["the", "<m>", "<r>", "x<lr>", "<m><lr>", "aa", "<r>he"]
    var text = List[UInt8]()
    for g in range(len(gaps)):
        var gap = string_bytes(gaps[g])
        for p in range(len(parts)):
            for _ in range(700 + 100 * p):
                for i in range(len(gap)):
                    text.append(gap[i])
            var part = string_bytes(parts[p])
            for i in range(len(part)):
                text.append(part[i])
        for i in range(900):
            text.append(UInt8(104 if i % 3 == 1 else (101 if i % 3 == 2 else 116)))
    for _ in range(3000):
        text.append(UInt8(0x20))
    var patterns: List[Int] = [PATTERN_SPACE_LED, PATTERN_CASELESS_DIGITS3, PATTERN_CASELESS_DIGIT1]
    for p in range(len(patterns)):
        for d in range(2):
            var tok = _tokenizer(patterns[p], DIGITS_INDIVIDUAL if d == 1 else DIGITS_NONE)
            var handle = _load(tok)
            _check(tok, handle, text, False)
            _check(tok, handle, text, True)
            vocab_gpu_free(handle)


def test_the_pair_rule_matches_the_host_column() raises:
    """THE PAIR RULE (tokenizer/impl/ranks.mojo `RankTable.prio`, a tokenizer.json whose ids do not follow its merges:
    FacebookAI/roberta-base): the merged tokens' merge positions REVERSED against their ids (the later id merges
    first) and each one's left part, with and without the whole lookup first; the GPU's ids equal the host's."""
    # the left part's byte length of each merged token of `_tokenizer`, in its order ("the" = "t" + "he", " the" =
    # " t" + "he", "ing" = "in" + "g", " cat" = " c" + "at", "é" = C3 + A9, "日本" = 日 + 本)
    var lefts: List[Int] = [1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 3]
    var texts = _texts()
    var patterns: List[Int] = [PATTERN_SPACE_LED, PATTERN_CASELESS_DIGIT1]
    for p in range(len(patterns)):
        for whole in range(2):
            var tok = _tokenizer(patterns[p], DIGITS_NONE)
            var n = tok.ranks.n_tokens()
            # per id its merges (CSR): one each, and 'the' (258) made by two, 't' + 'he' and 'th' + 'e' (Llama 3.2's form)
            tok.ranks.pair_start = List[Int](length=n + 1, fill=0)
            tok.ranks.prio = List[Int]()
            tok.ranks.left = List[Int]()
            for id in range(n):
                tok.ranks.pair_start[id] = len(tok.ranks.prio)
                if id >= 256 and id < 256 + len(lefts):
                    tok.ranks.prio.append(len(lefts) - 1 - (id - 256))
                    tok.ranks.left.append(lefts[id - 256])
                    if id == 258:
                        tok.ranks.prio.append(len(lefts) + 3)
                        tok.ranks.left.append(2)
            tok.ranks.pair_start[n] = len(tok.ranks.prio)
            tok.ranks.whole_first = whole == 1
            var handle = _load(tok)
            for t in range(len(texts)):
                _check(tok, handle, texts[t], False)
                _check(tok, handle, texts[t], True)
            vocab_gpu_free(handle)


def test_a_byte_with_no_token_matches_the_host_column() raises:
    """A BYTE WITH NO TOKEN (ranks.mojo `RankTable.missing_bytes`; GPT-NeoX, SmolLM, StarCoder): dropped (the bytes
    either side join), the unk id per byte, one unk id per run; with the id rule and the pair rule; the GPU's ids
    equal the host's."""
    var texts = _texts()
    var unks: List[Int] = [-1, 5, 5]
    for mode in range(3):
        for pairs in range(2):
            var tok = _tokenizer(PATTERN_SPACE_LED, DIGITS_NONE, True)
            assert_true(tok.ranks.missing_bytes, "the table has bytes with no token")
            tok.ranks.unk_id = unks[mode]
            tok.ranks.fuse_unk = mode == 2
            if pairs == 1:
                var n = tok.ranks.n_tokens()
                tok.ranks.pair_start = List[Int](length=n + 1, fill=0)
                for id in range(n):
                    tok.ranks.pair_start[id] = len(tok.ranks.prio)
                    if id >= 256 and tok.ranks.length[id] > 1:
                        tok.ranks.prio.append(n - id)
                        tok.ranks.left.append(1)
                tok.ranks.pair_start[n] = len(tok.ranks.prio)
                tok.ranks.whole_first = False
            var handle = _load(tok)
            for t in range(len(texts)):
                _check(tok, handle, texts[t], False)
                _check(tok, handle, texts[t], True)
            vocab_gpu_free(handle)


def test_decode_skips_ids_with_no_token_and_refuses_a_negative_one() raises:
    """Decode as Hugging Face's: an id with no token (the hole: the last rank id; n_ranks + 1, between the ranks and
    the added ids) or past the table (n_vocab + 9) renders nothing on both columns, so generated ids always decode;
    the first negative id is refused at its position on both."""
    var tok = _tokenizer(PATTERN_SPACE_LED)
    var handle = _load(tok)
    var out = List[UInt8](length=64, fill=UInt8(0))
    var gaps: List[Int] = [5, tok.n_ranks() + 1, 7, tok.n_ranks() - 1, tok.n_vocab() + 9, 8]
    var total = vocab_gpu_decode(handle, Int(gaps.unsafe_ptr()), len(gaps), Int(out.unsafe_ptr()), 64)
    var host = List[UInt8]()
    for k in range(len(gaps)):
        tok.append_decoded(host, gaps[k], k)
    assert_equal(total, 3, "the gaps render nothing on the GPU")
    assert_equal(len(host), 3, "the gaps render nothing on the host")
    for i in range(3):
        assert_equal(Int(out[i]), Int(host[i]), "decoded byte " + String(i))
    var bad: List[Int] = [5, tok.n_vocab() + 9, 7, -3, -1]
    assert_equal(vocab_gpu_decode(handle, Int(bad.unsafe_ptr()), len(bad), Int(out.unsafe_ptr()), 64), -1 - 3,
                 "first negative id position")
    var expect_raises = False
    try:
        var h = List[UInt8]()
        for k in range(len(bad)):
            tok.append_decoded(h, bad[k], k)
    except error:
        expect_raises = String(error) == "ValueError: id -3 at position 3 is negative"
    assert_true(expect_raises, "the host refuses the same id in the same words")
    _ = len(out)
    _ = len(gaps)
    _ = len(bad)
    vocab_gpu_free(handle)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
