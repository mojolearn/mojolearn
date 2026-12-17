# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The identical GPU tokenizer (tokenizer/gpu/bpe_gpu.mojo) against the host column
(tokenizer/encoding.mojo), on a small fixture built for the pre-tokenizer's edge cases (lane
vdf-parallel, 2026-11-24):

* encode: every document alone and the documents as one batch, with allow_endoftext False and
  True: the GPU ids equal the host `encode_bytes` ids, id for id, and each document's count;
* decode: the host ids of every document, from a host buffer AND from a device-resident buffer
  (read in place): the GPU bytes equal the host `decode_bytes` bytes, and the two GPU inputs agree;
* an id outside [0, n_vocab) reports the first offending position;
* training: the GPU trainer's vocabulary (token bytes, merges, n_ties_broken, n_groups) equals the
  host `train_bpe` result on the same documents, at vocabulary sizes 256 to 70000 (above the
  old int32 pair-key limit 46340) and min_frequency 1 to 3; and, on every corpus of
  bpe_train_cases.mojo (ties, `aa` in `aaa`, empty documents, one long word, bytes that are not
  UTF-8), the vocabulary of the plain statement of the algorithm there, with the corpus read whole
  and in parts of a third, and of one byte where it is short;
* counts above 2^32 order the merges (the device holds a count in two 32-bit words);
* long words: a pre-token above 512 bytes is encoded, and one above 4096 bytes trained, by many threads, a part each:
  every vocabulary and word of bpe_encode_cases.mojo against the host's ids, ids worked by hand, a million equal letters,
  and pre-tokens whose hashes all meet.

The fixture covers contractions (`'s`, `'ll`, `IT'S`, `''s`, ` 's`), whitespace runs before words,
at the end and before invalid bytes, tabs and newlines, multi-byte letters and numbers, invalid and
truncated UTF-8, stray continuation bytes, `<|endoftext|>` at the start, the end, twice in a row and
split across documents, and empty documents."""
from std.testing import TestSuite, assert_equal, assert_true
from max.gpu.host import DeviceContext
from checks.native_tests.kit import upload_into

from tokenizer.encoding import BpeTokenizer, string_bytes
from tokenizer.impl.vocab_build import table_from_tokens
from tokenizer.impl.unicode_class import builtin_unicode_classes
from checks.native_tests.bpe_encode_cases import (
    BPE_ENCODE_TABLES, BPE_LONG_WORDS, bpe_encode_table, bpe_long_word, _repeat,
)
from checks.native_tests.bpe_train_cases import (
    BPE_TRAIN_CASES, bpe_train_case, plain_training, require_same_vocabulary, _letters,
)
from tokenizer.impl.pretokenize import PATTERN_SPACE_LED
from tokenizer.impl.ranks import RankTable
from tokenizer.vocab import VocabTokenizer
from tokenizer.fast.bpe_device import BpeMerges
from tokenizer.gpu.bpe_gpu import (
    BpeGpuClasses, BpeGpuTable, bpe_gpu_ctx, bpe_gpu_encode_batch_into, bpe_gpu_decode_batch_into, _p8, _p32, _p64,
)
from tokenizer.gpu.bpe_train_gpu import PART_BYTES, BpeGpuGroups, bpe_gpu_merge, bpe_gpu_train_into, _distinct
from tokenizer.gpu.vocab_gpu import vocab_gpu_decode, vocab_gpu_encode, vocab_gpu_free, vocab_gpu_load_tokenizer
from tokenizer.gpu.bpe_gpu_entry import BpeGpuStatePtr, bpe_gpu_handle_encode, bpe_gpu_handle_free, bpe_gpu_handle_load
from tokenizer.impl.vocab_build import ranks_text
from tokenizer.train.bpe_train import train_bpe


def _tokenizer() raises -> BpeTokenizer:
    var arena = List[UInt8]()
    var lengths = List[Int]()
    for b in range(256):
        arena.append(UInt8(b))
        lengths.append(1)
    var extra: List[String] = ["th", "the", " t", " the", "in", "er", "'s", "ll", "  ", " c", "at", " cat",
                               "é", "\t\t", "\n\n", "12", " 1", "IT", "''"]
    for w in range(len(extra)):
        var bs = string_bytes(extra[w])
        for x in range(len(bs)):
            arena.append(bs[x])
        lengths.append(len(bs))
    return BpeTokenizer(table_from_tokens(arena, lengths), builtin_unicode_classes())


def _documents() -> List[List[UInt8]]:
    var texts: List[String] = [
        "the cat's hat, they'll go; we've IT'S ''s 's  's",
        "a  b   c\n\n  in   ",
        "tab\t\tend \t x\r\n",
        "naïve café 日本語 １２３ 12 345",
        "<|endoftext|>the<|endoftext|><|endoftext|>cat",
        "",
        "   ",
        "end<|endoftext|>",
        "<|endof",
        "text|>tail",
        "x",
    ]
    var docs = List[List[UInt8]]()
    for i in range(len(texts)):
        docs.append(string_bytes(texts[i]))
    # Invalid UTF-8: a lone lead byte, a stray continuation, a truncated 3-byte form, an overlong,
    # a surrogate, spaces before an invalid byte.
    var raw: List[UInt8] = [0x61, 0x20, 0xFF, 0x62, 0x80, 0x80, 0x20, 0x20, 0xC3, 0x20, 0xE2, 0x82, 0x20, 0xC0, 0xAF,
                            0xED, 0xA0, 0x80, 0x27, 0x73, 0xE2, 0x82, 0xAC, 0x31]
    docs.append(raw^)
    return docs^


def _batch(docs: List[List[UInt8]], lo: Int, hi: Int, mut text: List[UInt8], mut offs: List[Int64]):
    text = List[UInt8]()
    offs = List[Int64]()
    offs.append(Int64(0))
    for d in range(lo, hi):
        for k in range(len(docs[d])):
            text.append(docs[d][k])
        offs.append(Int64(len(text)))


def _check_encode(tok: BpeTokenizer, table: BpeGpuTable, docs: List[List[UInt8]], lo: Int, hi: Int, allow: Bool) raises:
    var text = List[UInt8]()
    var offs = List[Int64]()
    _batch(docs, lo, hi, text, offs)
    var n = len(text)
    var ids = List[Int32](length=max(n, 1), fill=Int32(-1))
    var counts = List[Int64](length=max(hi - lo, 1), fill=Int64(-1))
    var total = bpe_gpu_encode_batch_into(table, Int(text.unsafe_ptr()), n, offs, allow, tok.eot_id(),
                                          Int(ids.unsafe_ptr()), Int(counts.unsafe_ptr()))
    _ = text^
    var at = 0
    for d in range(lo, hi):
        var host = tok.encode_bytes(docs[d], allow)
        assert_equal(Int(counts[d - lo]), len(host), "document " + String(d) + " id count, allow=" + String(allow))
        for k in range(len(host)):
            assert_equal(Int(ids[at + k]), host[k], "document " + String(d) + " id " + String(k))
        at += len(host)
    assert_equal(total, at, "total ids")


def test_encode_matches_the_host_column() raises:
    var tok = _tokenizer()
    var table = BpeGpuTable(bpe_gpu_ctx(), tok)
    var docs = _documents()
    for a in range(2):
        var allow = a == 1
        for d in range(len(docs)):
            _check_encode(tok, table, docs, d, d + 1, allow)
        _check_encode(tok, table, docs, 0, len(docs), allow)


def _decode(table: BpeGpuTable, tok: BpeTokenizer, ids: List[Int64], soffs: List[Int64], device: Bool,
            mut out: List[UInt8], mut lens: List[Int64]) raises -> Int:
    var nids = len(ids)
    var cap = nids * 64
    out = List[UInt8](length=max(cap, 1), fill=UInt8(0))
    lens = List[Int64](length=max(len(soffs) - 1, 1), fill=Int64(0))
    if not device:
        return bpe_gpu_decode_batch_into(table, Optional[MutPointer[Int64, MutAnyOrigin]](None), Int(ids.unsafe_ptr()),
            soffs, 64, tok.eot_id(), Int(out.unsafe_ptr()), cap, Int(lens.unsafe_ptr()))
    var ctx = bpe_gpu_ctx()
    var d_ids = ctx.enqueue_create_buffer[DType.int64](max(nids, 1))
    if nids > 0:
        upload_into(ctx, d_ids, ids)
    ctx.synchronize()
    var p = d_ids.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var total = bpe_gpu_decode_batch_into(table, Optional[MutPointer[Int64, MutAnyOrigin]](p), 0, soffs, 64,
        tok.eot_id(), Int(out.unsafe_ptr()), cap, Int(lens.unsafe_ptr()))
    _ = d_ids^
    return total


def test_decode_matches_the_host_column_from_host_and_device_ids() raises:
    var tok = _tokenizer()
    var table = BpeGpuTable(bpe_gpu_ctx(), tok)
    var docs = _documents()
    var ids = List[Int64]()
    var soffs = List[Int64]()
    soffs.append(Int64(0))
    var host_bytes = List[List[UInt8]]()
    for d in range(len(docs)):
        var host = tok.encode_bytes(docs[d], True)
        for k in range(len(host)):
            ids.append(Int64(host[k]))
        soffs.append(Int64(len(ids)))
        host_bytes.append(tok.decode_bytes(host))
    for which in range(2):
        var out = List[UInt8]()
        var lens = List[Int64]()
        var total = _decode(table, tok, ids, soffs, which == 1, out, lens)
        var at = 0
        for d in range(len(docs)):
            assert_equal(Int(lens[d]), len(host_bytes[d]), "sequence " + String(d) + " byte count")
            for k in range(len(host_bytes[d])):
                assert_equal(Int(out[at + k]), Int(host_bytes[d][k]), "sequence " + String(d) + " byte " + String(k))
            at += len(host_bytes[d])
        assert_equal(total, at, "total bytes, device input " + String(which == 1))


def test_decode_reports_the_first_bad_position() raises:
    var tok = _tokenizer()
    var table = BpeGpuTable(bpe_gpu_ctx(), tok)
    var ids: List[Int64] = [1, 2, 3, Int64(tok.n_vocab()), 5, -1]
    var soffs: List[Int64] = [0, 2, 6]
    for which in range(2):
        var out = List[UInt8]()
        var lens = List[Int64]()
        var result = _decode(table, tok, ids, soffs, which == 1, out, lens)
        assert_equal(result, -1 - 3, "first offending global position")


def _check_train(docs: List[List[UInt8]], vocab_size: Int, min_frequency: Int) raises:
    var host = train_bpe(docs, builtin_unicode_classes(), vocab_size, min_frequency)
    var text = List[UInt8]()
    var offs = List[Int64]()
    _batch(docs, 0, len(docs), text, offs)
    var classes = BpeGpuClasses(bpe_gpu_ctx(), builtin_unicode_classes())
    var gpu = bpe_gpu_train_into(classes, Int(text.unsafe_ptr()), len(text), offs, vocab_size, min_frequency)
    _ = text^
    require_same_vocabulary(gpu, host, "vocab " + String(vocab_size) + " minf " + String(min_frequency))


def test_every_training_case_whole_and_in_parts() raises:
    var classes = BpeGpuClasses(bpe_gpu_ctx(), builtin_unicode_classes())
    for c in range(BPE_TRAIN_CASES):  # driver-loop: over the cases (one device: they run one after another)
        var one = bpe_train_case(c)
        var want = plain_training(one)
        var text = List[UInt8]()
        var offs = List[Int64]()
        _batch(one.documents, 0, len(one.documents), text, offs)
        var n = len(text)
        if n == 0:
            text.append(UInt8(0))  # an address to pass; no document reaches it
        var parts: List[Int] = [PART_BYTES, max(n // 3, 1)]
        if n < 400:
            parts.append(1)
        for p in range(len(parts)):  # small-loop(at most three part lengths)
            var got = bpe_gpu_train_into(classes, Int(text.unsafe_ptr()), n, offs, one.vocab_size, one.min_frequency,
                                         parts[p])
            require_same_vocabulary(got, want, one.name + ", parts of " + String(parts[p]))
        _ = len(text)


def test_pre_tokens_whose_hashes_meet_stay_apart() raises:
    """700 pre-tokens of two bytes, each twice, and five long ones (5000 letters: A, A, A with another last byte, A with
    another first byte, A), with every hash cleared to 0: the bytes alone decide. One probe then walks past hundreds of
    slots, over several launches, and the long ones compare their parts in turn. With the hashes as they are: the same."""
    var ctx = bpe_gpu_ctx()
    var arena = List[UInt8]()
    var off = List[Int64]()
    var lens = List[Int32]()
    for _ in range(2):
        for k in range(700):
            off.append(Int64(len(arena)))
            lens.append(Int32(2))
            arena.append(UInt8(k // 256))
            arena.append(UInt8(k % 256))
    for d in range(5):
        off.append(Int64(len(arena)))
        lens.append(Int32(5000))
        for i in range(5000):
            arena.append(UInt8(97 + (i * i + i // 7) % 5))
        if d == 2:
            arena[len(arena) - 1] = UInt8(120)
        elif d == 3:
            arena[len(arena) - 5000] = UInt8(120)
    var m = len(lens)
    var d_arena = ctx.enqueue_create_buffer[DType.uint8](len(arena))
    var d_off = ctx.enqueue_create_buffer[DType.int64](m)
    var d_lens = ctx.enqueue_create_buffer[DType.int32](m)
    upload_into(ctx, d_arena, arena)
    upload_into(ctx, d_off, off)
    upload_into(ctx, d_lens, lens)
    ctx.synchronize()
    for turn in range(2):
        var made = _distinct(ctx, _p8(d_arena), _p64(d_off), _p32(d_lens), _p64(d_off), False, m, True,
                             Int64(0) if turn == 0 else Int64(-1))
        assert_equal(made.n, 703, "distinct pre-tokens, hashes " + ("cleared" if turn == 0 else "whole"))
        assert_equal(made.symbols, 1400 + 3 * 5000, "their bytes")
        var got_len = List[Int32](length=made.n, fill=Int32(0))
        var got_count = List[Int64](length=made.n, fill=Int64(0))
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(got_len.unsafe_ptr())),
                         src_buf=made.lens)
        ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutAnyOrigin](unsafe_from_address=Int(got_count.unsafe_ptr())),
                         src_buf=made.count)
        ctx.synchronize()
        var threes = 0
        var ones = 0
        for g in range(made.n):
            if got_len[g] == Int32(2):
                assert_equal(Int(got_count[g]), 2, "a short pre-token's count")
            elif got_count[g] == Int64(3):
                threes += 1
            else:
                assert_equal(Int(got_count[g]), 1, "a long pre-token's count")
                ones += 1
        assert_true(threes == 1 and ones == 2, "the long pre-tokens' counts are 3, 1 and 1")
        _ = len(got_len)
        _ = len(got_count)


def _check_long(ranks: RankTable, words: List[List[UInt8]], label: String) raises:
    """The words between single spaces in one text: each alone and all together, against the host column."""
    var tok = VocabTokenizer(ranks.copy(), builtin_unicode_classes(), PATTERN_SPACE_LED)
    var handle = vocab_gpu_load_tokenizer(tok)
    var all = List[UInt8]()
    for w in range(len(words) + 1):
        var text = List[UInt8]()
        if w < len(words):
            text = words[w].copy()
            for i in range(len(text)):
                all.append(text[i])
            all.append(UInt8(0x20))
            all.append(UInt8(0x0A))
        else:
            text = all.copy()
        var want = tok.encode(text, False)
        var ids = List[Int32](length=len(text), fill=Int32(-1))
        var count = vocab_gpu_encode(handle, Int(text.unsafe_ptr()), len(text), False, Int(ids.unsafe_ptr()))
        var what = label + ", word " + String(w)
        assert_equal(count, len(want), "id count, " + what)
        for k in range(count):
            assert_equal(Int(ids[k]), want[k], "id " + String(k) + ", " + what)
        # back to bytes: a token longer than one stretch of the decoder too
        var spelled = List[UInt8]()
        for k in range(count):
            tok.append_decoded(spelled, want[k], k)
        var cap = max(len(spelled), 1)
        var bytes = List[UInt8](length=cap, fill=UInt8(0))
        assert_equal(vocab_gpu_decode(handle, Int(want.unsafe_ptr()), count, Int(bytes.unsafe_ptr()), cap), len(spelled),
                     "decoded bytes, " + what)
        for k in range(len(spelled)):
            assert_equal(Int(bytes[k]), Int(spelled[k]), "decoded byte " + String(k) + ", " + what)
        _ = len(text)
        _ = len(ids)
        _ = len(want)
        _ = len(bytes)
    vocab_gpu_free(handle)


def test_long_words_encode_as_on_the_host() raises:
    """A pre-token above 512 bytes is merged in parts of 1024 bytes: every vocabulary of bpe_encode_cases.mojo (ranks that
    do not rise with the merges, the pair rule, bytes with no token, tokens of up to 2048 bytes) on every long word."""
    var words = List[List[UInt8]]()
    for w in range(BPE_LONG_WORDS):
        words.append(bpe_long_word(w))
    for t in range(BPE_ENCODE_TABLES):  # driver-loop: over the vocabularies (one device: they run one after another)
        _check_long(bpe_encode_table(t), words, "vocabulary " + String(t))


def test_ids_of_long_words_worked_by_hand() raises:
    """600 times "cd" in vocabulary 1: "cdc" and "d" in turn (bpe_long_word.mojo); merging every "cd" of a round, the
    fault the round's cut is there for, would give 600 times "cd". 3141 equal letters in vocabulary 7: 2048, 1024, 64, 4
    and 1 of them."""
    var want = List[Int]()
    for k in range(600):
        want.append(256 if k % 2 == 0 else 100)
    for turn in range(2):
        var text = _repeat("cd", 600) if turn == 0 else _repeat("a", 3141)
        if turn == 1:
            want = [266, 265, 261, 257, 97]
        var tok = VocabTokenizer(bpe_encode_table(1 if turn == 0 else 7), builtin_unicode_classes(), PATTERN_SPACE_LED)
        var handle = vocab_gpu_load_tokenizer(tok)
        var ids = List[Int32](length=len(text), fill=Int32(-1))
        var count = vocab_gpu_encode(handle, Int(text.unsafe_ptr()), len(text), False, Int(ids.unsafe_ptr()))
        assert_equal(count, len(want), "ids")
        for k in range(count):
            assert_equal(Int(ids[k]), want[k], "id " + String(k))
        _ = len(text)
        _ = len(ids)
        vocab_gpu_free(handle)


def test_a_table_whose_ranks_do_not_rise_stays_on_the_host() raises:
    """A table whose merges do not rank above the merges their parts need (vocabulary 1 of bpe_encode_cases.mojo,
    tokenizer/impl/ranks.mojo `ranks_rise`) is encoded on the host's cores by the GPU library's entry: the state
    says so at load, so no long word enters the device's rounds, and the ids and counts are the host column's."""
    var tok = BpeTokenizer(bpe_encode_table(1), builtin_unicode_classes())
    var text = ranks_text(tok.ranks)
    var handle = bpe_gpu_handle_load(Int(text.unsafe_ptr()), text.byte_length())
    _ = text.byte_length()
    var state = BpeGpuStatePtr(unsafe_from_address=handle)
    assert_true(not state[].ranks_rise, "the table whose ranks do not rise would enter the device's rounds")
    var docs = List[List[UInt8]]()
    docs.append(_repeat("cd", 3000))
    docs.append(_repeat("ab", 2000))
    docs.append(_letters(5000, 4, 74))
    var all = List[UInt8]()
    var lengths = List[Int64]()
    for d in range(len(docs)):
        all.extend(docs[d].copy())
        lengths.append(Int64(len(docs[d])))
    var ids = List[Int32](length=len(all), fill=Int32(-1))
    var counts = List[Int64](length=len(docs), fill=Int64(-1))
    var total = bpe_gpu_handle_encode(handle, Int(all.unsafe_ptr()), Int(lengths.unsafe_ptr()), Int(ids.unsafe_ptr()),
                                      Int(counts.unsafe_ptr()), len(docs), len(all), len(all), False)
    var at = 0
    for d in range(len(docs)):
        var want = tok.encode_bytes(docs[d], False)
        assert_equal(Int(counts[d]), len(want), "document " + String(d) + ": the count")
        for k in range(len(want)):
            assert_equal(Int(ids[at + k]), want[k], "document " + String(d) + ", id " + String(k))
        at += len(want)
    assert_equal(total, at, "the id total")
    _ = len(all)
    _ = len(lengths)
    _ = len(ids)
    _ = len(counts)
    bpe_gpu_handle_free(handle)


def test_a_million_bytes_without_a_break() raises:
    """One repeated byte and random letters, far past what one thread could merge before a driver stops the launch."""
    var words = List[List[UInt8]]()
    words.append(_repeat("a", 1 << 20))
    words.append(_letters(300000, 4, 71))
    _check_long(bpe_encode_table(7), words, "a million bytes")
    var tok = BpeTokenizer(bpe_encode_table(1), builtin_unicode_classes())
    var table = BpeGpuTable(bpe_gpu_ctx(), tok)
    var docs = List[List[UInt8]]()
    docs.append(_letters(20000, 4, 72))
    docs.append(string_bytes("<|endoftext|>"))
    docs.append(_letters(700, 3, 73))
    _check_encode(tok, table, docs, 0, 3, False)
    _check_encode(tok, table, docs, 0, 3, True)


def test_counts_above_32_bits_order_the_merges() raises:
    """Four distinct pre-tokens with counts no test corpus could hold. By their low 32 bits alone (a, b), counted
    3e9 + 3e9, would be 1705032704 and (c, d) 1; the stated order is (a, b), (c, d), then (ab, x) at 3e9, and
    (e, f) at 1.7e9 is below min_frequency."""
    var ctx = bpe_gpu_ctx()
    var groups = BpeGpuGroups(ctx, 4, 9)
    var bytes: List[UInt8] = [97, 98, 97, 98, 120, 99, 100, 101, 102]
    var off: List[Int64] = [0, 2, 5, 7]
    var lens: List[Int32] = [2, 3, 2, 2]
    var count: List[Int64] = [3000000000, 3000000000, 4294967297, 1700000000]
    upload_into(ctx, groups.arena, bytes)
    upload_into(ctx, groups.off, off)
    upload_into(ctx, groups.lens, lens)
    upload_into(ctx, groups.count, count)
    ctx.synchronize()
    var merges = BpeMerges(2 * 5)
    bpe_gpu_merge(ctx, groups, 300, 2000000000, merges)
    assert_equal(merges.n_merges, 3, "merges")
    assert_equal(merges.n_ties, 0, "ties")
    var want: List[Int32] = [97, 98, 99, 100, 256, 120]
    for k in range(6):
        assert_equal(Int(merges.pairs[k]), Int(want[k]), "merge word " + String(k))


def test_train_matches_the_host_trainer() raises:
    var docs = _documents()
    # More text with repeated words so ties and min_frequency both bite.
    var extra: List[String] = ["the the the cat cat sat on the mat", "that's the cat's hat; the hat's red",
                               "low lower lowest newer wider", "aaaa aaaa bbbb ab ab ab"]
    for i in range(len(extra)):
        docs.append(string_bytes(extra[i]))
    _check_train(docs, 300, 1)
    _check_train(docs, 300, 2)
    _check_train(docs, 270, 3)
    _check_train(docs, 256, 1)
    # Just over the old int32 pair-key limit (46340): the pair is held as two ids at every size.
    _check_train(docs, 46341, 1)
    _check_train(docs, 70000, 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
