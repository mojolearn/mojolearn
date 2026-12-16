# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host BPE vocabulary trainer (tokenizer/train/bpe_train.mojo) gives one answer however its work is split.

Every corpus of checks/native_tests/bpe_train_cases.mojo is trained with 1, 2 and 7 workers (a count given to the
trainer applies to every stage, so the small corpora reach every parallel stage) and with its documents cut after 1 byte,
after 13 and at the product's length; each vocabulary must be that of `plain_training`, byte for byte, with the same
merges, tie count and number of distinct pre-tokens. The documents in another order, and the reversed tie-break (the
negative control: it must change a corpus that ties) are checked beside it.

The cases run one after another: each one is itself split over the host's cores, and a split inside a split runs on one
thread, which would hide what this check is for."""
from std.testing import TestSuite

from checks.native_tests.bpe_train_cases import (
    BPE_TRAIN_CASES, BpeTrainCase, bpe_train_case, plain_training, require_same_vocabulary,
)
from checks.native_tests.testsuite_cases import require
from tokenizer.encoding import string_bytes
from tokenizer.impl.pretokenize import pretokenize
from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.train.bpe_rule import part_cut
from tokenizer.train.bpe_train import SEGMENT_BYTES, PieceGroups, train_bpe


def test_every_split_gives_the_stated_vocabulary() raises:
    var classes = builtin_unicode_classes()
    var workers: List[Int] = [1, 2, 7]
    var cuts: List[Int] = [1, 13, SEGMENT_BYTES]
    for c in range(BPE_TRAIN_CASES):  # driver-loop: over the cases (module note)
        var one = bpe_train_case(c)
        var want = plain_training(one)
        for w in range(len(workers)):  # small-loop(three worker counts)
            for s in range(len(cuts)):  # small-loop(three cut lengths)
                var got = train_bpe(one.documents, classes, one.vocab_size, one.min_frequency, False, workers[w], cuts[s])
                require_same_vocabulary(got, want, one.name + ", " + String(workers[w]) + " workers, cut after "
                                        + String(cuts[s]))
        var plain = train_bpe(one.documents, classes, one.vocab_size, one.min_frequency)
        require_same_vocabulary(plain, want, one.name + ", the host's own worker count")


def test_the_order_of_documents_does_not_matter() raises:
    var classes = builtin_unicode_classes()
    var one = bpe_train_case(13)
    var turned = BpeTrainCase(one.name, one.vocab_size, one.min_frequency)
    for d in range(len(one.documents)):
        turned.documents.append(one.documents[len(one.documents) - 1 - d].copy())
    var a = train_bpe(one.documents, classes, one.vocab_size, one.min_frequency, False, 7, 13)
    var b = train_bpe(turned.documents, classes, one.vocab_size, one.min_frequency, False, 2, 1)
    require_same_vocabulary(b, a, "documents in reverse order")


def test_the_reversed_tie_break_changes_a_corpus_that_ties() raises:
    var classes = builtin_unicode_classes()
    var one = bpe_train_case(0)
    var right = train_bpe(one.documents, classes, one.vocab_size, one.min_frequency, False, 2)
    var wrong = train_bpe(one.documents, classes, one.vocab_size, one.min_frequency, True, 2)
    require(right.n_ties_broken > 0, "the corpus of ties breaks no tie")
    var same = right.n_merges() == wrong.n_merges()
    for k in range(min(right.n_merges(), wrong.n_merges())):
        if right.merge_left[k] != wrong.merge_left[k] or right.merge_right[k] != wrong.merge_right[k]:
            same = False
    require(not same, "reversing the tie-break changed no merge")


def test_a_document_may_be_cut_where_part_cut_says() raises:
    """The pre-tokens of the two sides of every place `part_cut` answers are the pre-tokens of the whole."""
    var classes = builtin_unicode_classes()
    var texts: List[String] = [
        "we've a  b   c\n\n  in   they'll \n\tIT'S ''s 's  's\r\n x ", "naïve café 日本語 １２３ 12 345   é",
        "x\n\n\ny  z' s", "nospaceinhere",
    ]
    var all = List[List[UInt8]]()
    for t in range(len(texts)):
        all.append(string_bytes(texts[t]))
    var foreign = bpe_train_case(15)
    all.append(foreign.documents[0].copy())
    # sequences cut short by the space after them, a lone continuation byte, a lead byte alone
    var broken: List[UInt8] = [0xE2, 0x82, 0x20, 0x80, 0x20, 0xE3, 0x80, 0x0A, 0xE3, 0x20, 0xF0, 0x9F, 0x98, 0x20, 0xFF,
                               0x0A, 0xC2, 0x20, 0x20, 0x61]
    all.append(broken^)
    for t in range(len(all)):
        var data = all[t].copy()
        var n = len(data)
        var at_text = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
        var whole = pretokenize(data, classes)
        for at in range(1, n):
            var p = part_cut(at_text, at, 0, n)
            require(p >= at and p <= n, "a cut outside the document")
            var head = List[UInt8]()
            var tail = List[UInt8]()
            for i in range(n):
                if i < p:
                    head.append(data[i])
                else:
                    tail.append(data[i])
            var joined = pretokenize(head, classes)
            var rest = pretokenize(tail, classes)
            for k in range(1, len(rest)):
                joined.append(p + rest[k])
            require(len(joined) == len(whole), "text " + String(t) + " cut at " + String(p) + ": "
                    + String(len(joined)) + " boundaries, want " + String(len(whole)))
            for k in range(len(whole)):
                require(joined[k] == whole[k], "text " + String(t) + " cut at " + String(p) + " moves a boundary")
        _ = len(data)


def test_no_cut_falls_after_a_whitespace_character() raises:
    """Every White_Space character of the pinned table before a newline: cutting between them would end a run early. A
    character of several bytes that is none must give the place, or a text in that script could not be cut."""
    var classes = builtin_unicode_classes()
    var seen = 0
    for r in range(len(classes.spaces) // 2):
        for cp in range(classes.spaces[2 * r], classes.spaces[2 * r + 1] + 1):
            var data = string_bytes(String("a") + chr(cp))
            var n = len(data)
            data.append(0x0A)
            data.append(0x62)
            var p = part_cut(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr())), n, 0, n + 2)
            require(p == n + 2, "a cut inside a whitespace run, after character " + String(cp))
            _ = len(data)
            seen += 1
    require(seen == 25, String(seen) + " White_Space characters, want 25")
    var others: List[String] = ["é", "語", "。", "€", chr(0x200B), chr(0x2030)]
    for t in range(len(others)):
        var data = string_bytes(others[t])
        var n = len(data)
        data.append(0x0A)
        data.append(0x62)
        var p = part_cut(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr())), n, 0, n + 2)
        require(p == n, "no cut after " + others[t])
        _ = len(data)


def test_equal_hashes_do_not_join_two_pre_tokens() raises:
    """The set of distinct pre-tokens with every hash forced to one value: the bytes alone decide, also after it grew."""
    var text = List[UInt8]()
    for k in range(700):
        text.append(UInt8(k // 256))
        text.append(UInt8(k % 256))
    var at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(text.unsafe_ptr()))
    var groups = PieceGroups()
    for turn in range(2):
        for k in range(700):
            groups.add(at, 2 * k, 2, UInt64(5), Int64(1 + turn))
    require(groups.n() == 700, String(groups.n()) + " distinct pre-tokens, want 700")
    for k in range(700):
        require(groups.count[k] == 3, "pre-token " + String(k) + " counted " + String(groups.count[k]) + ", want 3")
    _ = len(text)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
