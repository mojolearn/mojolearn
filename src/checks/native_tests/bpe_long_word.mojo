# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host BPE encoder on long words (tokenizer/impl/bpe.mojo): a pre-token above SCAN_BYTES keeps its pairs in a heap, and
its ids must be those of the plain scan.

Every vocabulary of checks/native_tests/bpe_encode_cases.mojo (ranks that rise with the merges and ranks that do not, the
pair rule, bytes with no token, tokens of up to 2048 bytes) encodes every long word there, against `plain_encode`; three
answers are worked by hand. One million equal letters and a word of 300 thousand letters are encoded too: with a step for
every pair at every merge they would take hours. The cases are one thread each and run over the host's cores."""
from std.testing import TestSuite

from core.host_parallel import host_parallelize
from checks.native_tests.bpe_encode_cases import (
    BPE_ENCODE_TABLES, BPE_LONG_WORDS, bpe_encode_table, bpe_long_word, plain_encode, _repeat,
)
from checks.native_tests.bpe_train_cases import _letters
from checks.native_tests.testsuite_cases import require
from tokenizer.impl.bpe import bpe_append


def _same(table: Int, word: Int) raises -> Bool:
    var ranks = bpe_encode_table(table)
    var data = bpe_long_word(word)
    var want = plain_encode(ranks, data)
    var got = List[Int]()
    bpe_append(got, ranks, data, 0, len(data))
    if len(got) != len(want):
        return False
    for k in range(len(want)):
        if got[k] != want[k]:
            return False
    return True


def test_every_vocabulary_encodes_every_long_word_as_the_plain_scan() raises:
    var cases = BPE_ENCODE_TABLES * BPE_LONG_WORDS
    var verdict = List[Int](length=cases, fill=0)
    var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(verdict.unsafe_ptr()))

    def _one(which: Int) {imm at}:
        try:
            at[which] = 1 if _same(which // BPE_LONG_WORDS, which % BPE_LONG_WORDS) else 0
        except:
            at[which] = -1

    host_parallelize(_one, cases)
    for k in range(cases):
        require(verdict[k] == 1, "vocabulary " + String(k // BPE_LONG_WORDS) + ", word " + String(k % BPE_LONG_WORDS)
                + (": the ids differ from the plain scan's" if verdict[k] == 0 else ": the encoder raised"))


def _ids(table: Int, data: List[UInt8]) raises -> List[Int]:
    var ids = List[Int]()
    var ranks = bpe_encode_table(table)
    bpe_append(ids, ranks, data, 0, len(data))
    return ids^


def test_ids_worked_by_hand() raises:
    # vocabulary 7: token 255 + k is 2^k letters. 1 + 4 + 64 + 1024 + 2048 = 3141 letters merge from the left: the pairs
    # from the start, so the larger token comes first at every size, and what is left over at a size ends the word
    var ids = _ids(7, _repeat("a", 3141))
    var want: List[Int] = [266, 265, 261, 257, 97]
    require(len(ids) == 5, String(len(ids)) + " ids for 3141 equal letters, want 5")
    for k in range(5):
        require(ids[k] == want[k], "id " + String(k) + " of 3141 equal letters is " + String(ids[k]))
    # vocabulary 1, "ab" 50 times: "ab" merges at 0 and at 2, then "abab" (a lower rank) before the third "ab"
    ids = _ids(1, _repeat("ab", 50))
    require(len(ids) == 25, String(len(ids)) + " ids for 50 times ab, want 25")
    for k in range(25):
        require(ids[k] == 257, "id " + String(k) + " of 50 times ab is " + String(ids[k]))
    # "cd" 50 times: the first "cd" makes "cdc" with the c after it, which leaves a d, and so on: "cdc", "d", 25 times.
    # Every "cd" merged in one step, the fault an encoder working rank by rank could have, would give 50 times "cd"
    ids = _ids(1, _repeat("cd", 50))
    require(len(ids) == 50, String(len(ids)) + " ids for 50 times cd, want 50")
    for k in range(50):
        require(ids[k] == (256 if k % 2 == 0 else 100), "id " + String(k) + " of 50 times cd is " + String(ids[k]))
    # vocabulary 8: the whole word is token 265, though no merge makes it; with another last letter the merges decide
    ids = _ids(8, bpe_long_word(5))
    require(len(ids) == 1 and ids[0] == 265, "the word that is a token is not that token")
    ids = _ids(8, bpe_long_word(6))
    require(len(ids) == 301 and ids[0] == 257 and ids[1] == 258 and ids[299] == 99 and ids[300] == 97,
            "the word that is nearly a token")


def test_a_word_of_a_million_bytes_is_not_quadratic() raises:
    var ids = _ids(7, _repeat("a", 1 << 20))
    require(len(ids) == 512, String(len(ids)) + " ids for 2^20 equal letters, want 512")
    for k in range(len(ids)):
        require(ids[k] == 266, "id " + String(k) + " of 2^20 equal letters is " + String(ids[k]))
    # the ids of a word of mixed letters spell it
    var word = _letters(300000, 4, 71)
    var ranks = bpe_encode_table(0)
    ids = List[Int]()
    bpe_append(ids, ranks, word, 0, len(word))
    var back = List[UInt8]()
    for k in range(len(ids)):
        ranks.append_token_bytes(back, ids[k])
    require(len(back) == len(word), "the ids spell " + String(len(back)) + " bytes")
    for i in range(len(word)):
        require(back[i] == word[i], "byte " + String(i) + " of the word is lost")


def test_ranks_rise_is_read_from_the_merges() raises:
    """tokenizer/impl/ranks.mojo `ranks_rise`, worked by hand on every vocabulary of bpe_encode_cases.mojo. Rise:
    0 ("aaaa" = "aa" + "aa" at 259 > 256, "abcd" = "ab" + "cd" and "a" + "bcd", all below 264), 4 to 6 (the same without
    'd', "bc" at 261), 7 (2^k letters = two halves of a lower id), 8 (three merges of single bytes). Do not: 1 ("cdc"
    at 256 is "cd" + "c", and "cd" is 258), 2 and 3 (the pair rule's merge 0 makes "abab" of "ab" + "ab", and "ab"
    is made by merge 1)."""
    var want: List[Bool] = [True, False, False, False, True, True, True, True, True]
    for t in range(BPE_ENCODE_TABLES):
        require(bpe_encode_table(t).ranks_rise() == want[t], "vocabulary " + String(t) + ": ranks_rise is "
                + String(not want[t]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
