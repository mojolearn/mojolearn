# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.tokenizer mojolearn.BpeTokenizer
# oracle-invariant: mojolearn.tokenizer.BpeVocabularyTrainer mojolearn.tokenizer.TrainedBpeVocabulary
"""Byte-level BPE against hand-computed answers, and its round trips (lane oracle-G4c, 2026-12-04).

No reference tokenizer library is in the oracle environment (tiktoken, tokenizers), and Mojolearn ships no
vocabulary, so every expectation here is derived by hand in the comment beside it from the algorithm the public
classes document: GPT-2's pre-tokenizer, then, inside each pre-token, repeatedly merge the adjacent pair whose
concatenation has the lowest rank (tiktoken's byte-pair merge). The native calls are the ones the public door
(bindings/tokenizer_public_native_door.mojo) hands the admitted words to: `table_from_tokens` (from_token_bytes),
`BpeTokenizer.encode_bytes` / `decode_bytes` (encode, decode), `train_bpe` (BpeVocabularyTrainer.train),
`render_ranks` + `parse_rank_table` (TrainedBpeVocabulary.write_ranks, BpeTokenizer(ranks_file)).
(GPT2Tokenizer, the deprecated alias of BpeTokenizer, was deleted by lane w520-d1, plan NO_DUPLICATES T6.)

1. A hand vocabulary: the 256 bytes (id = byte), then 256 "ab", 257 "bc", 258 "abc", 259 " ab"; <|endoftext|> is
   260. Encodings of nine texts, each worked out below.
2. decode(encode(x)) == x byte for byte for seeded random bytes (invalid UTF-8 included) and for text that holds
   the special token with allow_endoftext both ways.
3. Training on a corpus whose merges are worked out by hand: "abab abab cd" gives 256 "ab" (4 occurrences), then
   257 "abab" (2), then stops at min_frequency 2; vocab_size 257 stops after the first merge.
4. Training is a function of the corpus as a multiset of documents: a permuted document list gives the same table.
5. Train, then encode = save (render_ranks), load (parse_rank_table), then encode: the same ids.

    pixi run mojo run -I . checks/native_tests/oracle_tokenizer.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from tokenizer.encoding import BpeTokenizer, string_bytes
from tokenizer.impl.ranks import RankTable, parse_rank_table
from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.impl.vocab_build import table_from_tokens
from tokenizer.train.bpe_train import TrainedVocabulary, train_bpe
from tokenizer.train.emit import render_ranks


def _ids_text(ids: List[Int]) -> String:
    var s = String("[")
    for k in range(len(ids)):  # driver-loop: over the ids (a message)
        if k > 0:
            s += ", "
        s += String(ids[k])
    return s + "]"


def _require_ids(what: String, got: List[Int], want: List[Int]) raises:
    var same = len(got) == len(want)
    if same:
        for k in range(len(got)):  # driver-loop: over the ids
            if got[k] != want[k]:
                same = False
    require(same, what + ": ids " + _ids_text(got) + ", want " + _ids_text(want))


def _hand_tokenizer() raises -> BpeTokenizer:
    var arena = List[UInt8]()
    var lengths = List[Int]()
    for b in range(256):  # driver-loop: over the single bytes, id = byte
        arena.append(UInt8(b))
        lengths.append(1)
    var extra: List[String] = ["ab", "bc", "abc", " ab"]
    for k in range(len(extra)):  # small-loop(the four merged tokens)
        var bytes = string_bytes(extra[k])
        for i in range(len(bytes)):
            arena.append(bytes[i])
        lengths.append(len(bytes))
    return BpeTokenizer(table_from_tokens(arena, lengths), builtin_unicode_classes())


def _encode(tok: BpeTokenizer, text: String, allow: Bool = False) raises -> List[Int]:
    return tok.encode_bytes(string_bytes(text), allow)


def test_bpe_hand_vocabulary() raises:
    var tok = _hand_tokenizer()
    require(tok.n_vocab() == 261, "n_vocab: 260 ranks + <|endoftext|>")
    require(tok.eot_id() == 260, "<|endoftext|> follows the last rank")
    # "abc": a b c -> pairs ab(256) bc(257): merge ab -> [ab c] -> abc(258)
    var w1: List[Int] = [258]
    _require_ids("abc", _encode(tok, "abc"), w1)
    # "bcab": b c a b -> bc(257) ab(256): merge ab -> [b c ab] -> bc -> [bc ab]; "bcab" is no token
    var w2: List[Int] = [257, 256]
    _require_ids("bcab", _encode(tok, "bcab"), w2)
    # " abc" is one pre-token (` ?\p{L}+`): ' ' a b c -> ab -> [' ' ab c]: " ab"(259) vs "abc"(258): abc first
    var w3: List[Int] = [32, 258]
    _require_ids(" abc", _encode(tok, " abc"), w3)
    # " ab": ' ' a b -> ab -> [' ' ab] -> " ab"(259)
    var w4: List[Int] = [259]
    _require_ids(" ab", _encode(tok, " ab"), w4)
    # "ab ab": pre-tokens "ab", " ab"
    var w5: List[Int] = [256, 259]
    _require_ids("ab ab", _encode(tok, "ab ab"), w5)
    # "cba": no pair is a token
    var w6: List[Int] = [99, 98, 97]
    _require_ids("cba", _encode(tok, "cba"), w6)
    # "abcbc": a b c b c -> ab -> [ab c b c]: abc(258), bc(257) -> bc -> [ab c bc] -> abc -> [abc bc]
    var w7: List[Int] = [258, 257]
    _require_ids("abcbc", _encode(tok, "abcbc"), w7)
    # "ab12": pre-tokens "ab" (letters) and "12" (` ?\p{N}+`); no digit pair is a token
    var w8: List[Int] = [256, 49, 50]
    _require_ids("ab12", _encode(tok, "ab12"), w8)
    # the special token: split out only when allowed; the segments are encoded alone
    var w9: List[Int] = [256, 260, 259]
    _require_ids("ab<|endoftext|> ab", _encode(tok, "ab<|endoftext|> ab", True), w9)
    var plain = _encode(tok, "ab<|endoftext|> ab", False)
    for k in range(len(plain)):  # driver-loop: over the ids
        require(plain[k] != 260, "<|endoftext|> is thirteen ordinary characters when not allowed")


def _seeded_bytes(n: Int, seed: UInt64) -> List[UInt8]:
    var out = List[UInt8](length=n, fill=UInt8(0))
    var s = seed
    for i in range(n):  # driver-loop: over the bytes (splitmix64)
        s += 0x9E3779B97F4A7C15
        var z = s
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        z = z ^ (z >> 31)
        out[i] = UInt8(Int(z & 0xFF))
    return out^


def _require_bytes(what: String, got: List[UInt8], want: List[UInt8]) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " bytes, want " + String(len(want)))
    for k in range(len(got)):  # driver-loop: over the bytes
        require(got[k] == want[k], what + ": byte " + String(k) + " differs")


def test_bpe_round_trip() raises:
    var tok = _hand_tokenizer()
    for seed in range(4):  # small-loop(four seeded texts)
        var data = _seeded_bytes(257 + 61 * seed, UInt64(seed + 1))
        _require_bytes("decode(encode(random bytes " + String(seed) + "))",
                       tok.decode_bytes(tok.encode_bytes(data, False)), data)
    var text = string_bytes("ab <|endoftext|>abc\n\n  bc\t<|endoftext|>")
    _require_bytes("decode(encode(allow_endoftext=True))", tok.decode_bytes(tok.encode_bytes(text, True)), text)
    _require_bytes("decode(encode(allow_endoftext=False))", tok.decode_bytes(tok.encode_bytes(text, False)), text)


def _docs(texts: List[String]) -> List[List[UInt8]]:
    var out = List[List[UInt8]]()
    for k in range(len(texts)):  # driver-loop: over the documents
        out.append(string_bytes(texts[k]))
    return out^


def _token(v: TrainedVocabulary, id: Int) raises -> String:
    var b = v.token_bytes(id)
    var s = String("")
    for k in range(len(b)):  # small-loop(a token's bytes)
        s += chr(Int(b[k]))
    return s^


def _table(v: TrainedVocabulary) raises -> RankTable:
    var arena = List[UInt8]()
    var lengths = List[Int]()
    for id in range(v.n_tokens()):  # driver-loop: over the trained tokens
        var b = v.token_bytes(id)
        for k in range(len(b)):
            arena.append(b[k])
        lengths.append(len(b))
    return table_from_tokens(arena, lengths)


def test_bpe_training_by_hand() raises:
    var corpus: List[String] = ["abab abab cd"]
    # pre-tokens "abab", " abab", " cd": ab 4, ba 2, ' a' 1, ' c' 1, cd 1 -> 256 "ab"; then (ab, ab) 2 -> 257 "abab";
    # then every pair occurs once, below min_frequency 2
    var v = train_bpe(_docs(corpus), builtin_unicode_classes(), 300, 2)
    require(v.n_tokens() == 258, "trained tokens: " + String(v.n_tokens()) + ", want 258")
    for b in range(256):  # driver-loop: over the single bytes
        var t = v.token_bytes(b)
        require(len(t) == 1 and Int(t[0]) == b, "token " + String(b) + " is the byte " + String(b))
    require(_token(v, 256) == "ab", "token 256 is 'ab', got '" + _token(v, 256) + "'")
    require(_token(v, 257) == "abab", "token 257 is 'abab', got '" + _token(v, 257) + "'")
    require(v.n_merges() == 2, "two merges")
    var capped = train_bpe(_docs(corpus), builtin_unicode_classes(), 257, 2)
    require(capped.n_tokens() == 257 and _token(capped, 256) == "ab", "vocab_size 257 stops after one merge")
    # train, then encode: "abab" is one token, " abab" two (' ' + abab: " abab" is no token), "ab" one
    var tok = BpeTokenizer(_table(v), builtin_unicode_classes())
    var w: List[Int] = [257, 32, 257, 256]
    var got = _encode(tok, "abab abab")
    got += _encode(tok, "ab")
    _require_ids("trained: 'abab abab' + 'ab'", got, w)


def test_bpe_training_order_free() raises:
    var a: List[String] = ["the cat sat", "on the mat", "the the cat", "mat sat on", "cat cat"]
    var b: List[String] = ["cat cat", "mat sat on", "on the mat", "the cat sat", "the the cat"]
    var va = train_bpe(_docs(a), builtin_unicode_classes(), 280, 1)
    var vb = train_bpe(_docs(b), builtin_unicode_classes(), 280, 1)
    require(va.n_tokens() == vb.n_tokens(), "a permuted corpus trains " + String(vb.n_tokens()) + " tokens, not "
            + String(va.n_tokens()))
    for id in range(va.n_tokens()):  # driver-loop: over the tokens
        require(_token(va, id) == _token(vb, id), "a permuted corpus moves token " + String(id))


def test_bpe_save_load_equals_continue() raises:
    var corpus: List[String] = ["the cat sat on the mat", "the dog sat on the log", "cats and dogs and mats"]
    var v = train_bpe(_docs(corpus), builtin_unicode_classes(), 300, 1)
    var direct = BpeTokenizer(_table(v), builtin_unicode_classes())
    var loaded = BpeTokenizer(parse_rank_table(render_ranks(v), "oracle_tokenizer"), builtin_unicode_classes())
    require(direct.n_vocab() == loaded.n_vocab(), "save/load keeps the vocabulary size")
    var probe: List[String] = ["the cat sat on the mat", "a dog and a log", "mats, cats; dogs!", "\n\t  x"]
    for k in range(len(probe)):  # small-loop(the probe texts)
        _require_ids("save/load: '" + probe[k] + "'", _encode(loaded, probe[k]), _encode(direct, probe[k]))
        _require_bytes("save/load decode", loaded.decode_bytes(_encode(direct, probe[k])), string_bytes(probe[k]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
