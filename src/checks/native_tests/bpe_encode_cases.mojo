# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Vocabularies and long words every BPE encoder is held to, and the plain statement of the algorithm they are compared
with: `bpe_long_word.mojo` runs them through the host encoder, `bpe_gpu_identity.mojo` through the GPU's.

`plain_encode` looks every pair up again before each merge and takes the lowest rank, leftmost first. It shares the rank
table's lookup with the product and nothing else: no heap, no parts, no kept rank."""
from checks.native_tests.bpe_train_cases import _letters, _next
from tokenizer.encoding import string_bytes
from tokenizer.impl.ranks import RankTable
from tokenizer.impl.vocab_build import table_from_tokens

comptime BPE_ENCODE_TABLES = 9
comptime BPE_LONG_WORDS = 10


def _repeat(text: String, times: Int) -> List[UInt8]:
    var one = string_bytes(text)
    var made = List[UInt8](capacity=len(one) * times)
    for _ in range(times):
        for i in range(len(one)):
            made.append(one[i])
    return made^


def _table(tokens: List[List[UInt8]], without_d: Bool) raises -> RankTable:
    """The 256 single bytes, then `tokens`; `without_d` leaves 'd' out (an id with no token)."""
    var arena = List[UInt8]()
    var lengths = List[Int]()
    for b in range(256):
        if without_d and b == 100:
            lengths.append(0)
            continue
        arena.append(UInt8(b))
        lengths.append(1)
    for k in range(len(tokens)):
        for i in range(len(tokens[k])):
            arena.append(tokens[k][i])
        lengths.append(len(tokens[k]))
    return table_from_tokens(arena, lengths, without_d)


def _merge_list(mut table: RankTable, token: List[Int], left: List[Int]) raises:
    """The pair rule: merge number p makes `token[p]` of a left part of `left[p]` bytes."""
    table.prio = List[Int]()
    table.left = List[Int]()
    table.pair_start = List[Int]()
    for id in range(table.n_tokens()):
        table.pair_start.append(len(table.prio))
        for p in range(len(token)):
            if token[p] == id:
                table.prio.append(p)
                table.left.append(left[p])
    table.pair_start.append(len(table.prio))
    table.whole_first = False


def bpe_encode_table(index: Int) raises -> RankTable:
    var texts: List[String] = ["aa", "ab", "cd", "aaaa", "abab", "bcd", "aaaaaaaa", "cdcd", "abcd"]
    if index == 1:
        # ranks that do not rise with the merges: the first "cd" of "cdcd" makes the pair "cdc" of a lower rank, so the scan
        # takes the second c before it comes to the second "cd" ("aa" and "aaa" alike); "abab" comes before the next "ab"
        texts = ["cdc", "abab", "cd", "aaa", "ab", "aa", "bab", "aab", "dab", "aaaaaa"]
    var tokens = List[List[UInt8]]()
    for k in range(len(texts)):
        tokens.append(string_bytes(texts[k]))
    if index <= 1:
        return _table(tokens, False)
    if index == 2 or index == 3:
        # "abab" before "ab", "abcd" made by two merges: "ab" + "cd" and "a" + "bcd"
        var table = _table(tokens, False)
        var token: List[Int] = [260, 257, 256, 258, 261, 259, 264, 264, 263, 262]
        var left: List[Int] = [2, 1, 1, 1, 1, 2, 2, 1, 2, 4]
        _merge_list(table, token, left)
        table.whole_first = index == 3
        return table^
    if index >= 4 and index <= 6:
        # 'd' has no token: dropped, the id 7 for each, one id 7 for each run
        var kept = List[List[UInt8]]()
        for k in range(len(texts)):
            if k != 2 and k != 5 and k != 7 and k != 8:
                kept.append(tokens[k].copy())
        kept.append(string_bytes("bc"))
        var table = _table(kept, True)
        table.unk_id = -1 if index == 4 else 7
        table.fuse_unk = index == 6
        return table^
    if index == 7:
        # tokens of 2 to 2048 equal letters, and "ab": the ones above 512 bytes are found by the ids of their halves
        var doubled = List[List[UInt8]]()
        var n = 2
        while n <= 2048:
            doubled.append(_repeat("a", n))
            n *= 2
        doubled.append(string_bytes("ab"))
        return _table(doubled, False)
    # the pair rule with the whole word looked up first, and tokens of 600 and 1024 letters no merge makes
    tokens.append(_repeat("abcd", 150))
    tokens.append(_repeat("a", 1024))
    var table = _table(tokens, False)
    var token: List[Int] = [257, 258, 256]
    var left: List[Int] = [1, 1, 1]
    _merge_list(table, token, left)
    table.whole_first = True
    return table^


def bpe_long_word(index: Int) -> List[UInt8]:
    """Words of letters without a break, around the sizes where an encoder changes its way: 64 bytes (the host's heap),
    512 (the GPU's parts), 1024 (one part)."""
    if index == 0:
        return _letters(2100, 4, 31)
    if index == 1:
        return _repeat("a", 2049)
    if index == 2:
        var made = _repeat("b", 1)
        var rest = _repeat("ab", 1100)
        for i in range(len(rest)):
            made.append(rest[i])
        return made^
    if index == 3:
        # runs across the edges of the parts
        var made = _letters(3200, 4, 32)
        for edge in range(1, 4):
            for i in range(1024 * edge - 3 * edge, 1024 * edge + 5):
                made[i] = UInt8(97)
        return made^
    if index == 4:
        return _repeat("a", 1024)
    if index == 5:
        return _repeat("abcd", 150)
    if index == 6:
        var made = _repeat("abcd", 150)
        made[599] = UInt8(97)
        return made^
    if index == 7:
        return _repeat("a", 513)
    if index == 8:
        return _letters(65, 4, 33)
    # long runs of the letter some vocabularies have no token for, one of them across an edge
    var made = _letters(2300, 4, 34)
    for i in range(1000, 1060):
        made[i] = UInt8(100)
    for i in range(2290, 2300):
        made[i] = UInt8(100)
    return made^


def _plain_run(ranks: RankTable, data: List[UInt8], mut ids: List[Int]) raises:
    """Every byte of `data` has a token."""
    var cuts = List[Int]()
    for i in range(len(data) + 1):
        cuts.append(i)
    while len(cuts) > 2:
        var best = -1
        var best_rank = 0
        for k in range(len(cuts) - 2):
            var rank = ranks.rank(data, cuts[k], cuts[k + 2] - cuts[k])
            if rank >= 0 and len(ranks.pair_start) > 0:
                var token = rank
                rank = -1
                for q in range(ranks.pair_start[token], ranks.pair_start[token + 1]):
                    if ranks.left[q] == cuts[k + 1] - cuts[k]:
                        rank = ranks.prio[q]
            if rank >= 0 and (best < 0 or rank < best_rank):
                best = k
                best_rank = rank
        if best < 0:
            break
        _ = cuts.pop(best + 1)
    for k in range(len(cuts) - 1):
        ids.append(ranks.rank(data, cuts[k], cuts[k + 1] - cuts[k]))


def plain_encode(ranks: RankTable, word: List[UInt8]) raises -> List[Int]:
    var ids = List[Int]()
    if ranks.whole_first:
        var whole = ranks.rank(word, 0, len(word))
        if whole >= 0:
            ids.append(whole)
            return ids^
    var run = List[UInt8]()
    var missing_before = False
    for i in range(len(word)):
        if ranks.byte_id[Int(word[i])] >= 0:
            run.append(word[i])
            missing_before = False
            continue
        if ranks.unk_id < 0:
            continue
        _plain_run(ranks, run, ids)
        run = List[UInt8]()
        if not (missing_before and ranks.fuse_unk):
            ids.append(ranks.unk_id)
        missing_before = True
    _plain_run(ranks, run, ids)
    return ids^
