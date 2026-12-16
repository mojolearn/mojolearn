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
from tokenizer.train.bpe_train import SEGMENT_BYTES, train_bpe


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
    for t in range(len(texts)):
        var data = string_bytes(texts[t])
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
