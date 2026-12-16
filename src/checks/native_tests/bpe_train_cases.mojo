# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The corpora every BPE vocabulary trainer is held to, and the plain statement of the algorithm they are compared with.

`bpe_train_parallel.mojo` runs them through the host trainer at several worker counts and splits, and
`bpe_gpu_identity.mojo` through the GPU trainer. The expected answer of a case is `plain_training`: every pre-token
occurrence kept on its own, every pair recounted from nothing before each merge, the pairs sorted and walked in order.
It shares no table, no heap, no grouping and no rule function with the product, so it can disagree with it."""
from std.builtin.sort import sort

from checks.native_tests.testsuite_cases import require
from tokenizer.encoding import string_bytes
from tokenizer.impl.pretokenize import pretokenize
from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.train.bpe_train import TrainedVocabulary, trained_vocab_from_pairs

comptime BPE_TRAIN_CASES = 21


struct BpeTrainCase(Copyable, Movable):
    var name: String
    var documents: List[List[UInt8]]
    var vocab_size: Int
    var min_frequency: Int

    def __init__(out self, name: String, vocab_size: Int, min_frequency: Int):
        self.name = name
        self.documents = List[List[UInt8]]()
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency

    def add(mut self, text: String):
        self.documents.append(string_bytes(text))


def _next(mut state: UInt64) -> Int:
    """splitmix64, its low 31 bits."""
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    z = z ^ (z >> 31)
    return Int(z & 0x7FFFFFFF)


def _letters(count: Int, kinds: Int, seed: UInt64) -> List[UInt8]:
    """`count` letters of the first `kinds` of the alphabet: one pre-token."""
    var state = seed
    var made = List[UInt8](capacity=count)
    for _ in range(count):
        made.append(UInt8(97 + _next(state) % kinds))
    return made^


def _words(count: Int, longest: Int, kinds: Int, seed: UInt64) -> List[UInt8]:
    """`count` words of 1 to `longest` letters over a small alphabet, between spaces, newlines and runs of both."""
    var state = seed
    var made = List[UInt8]()
    for w in range(count):
        for _ in range(1 + _next(state) % longest):
            made.append(UInt8(97 + _next(state) % kinds))
        var gap = _next(state) % 12
        if gap == 0:
            made.append(UInt8(0x0A))
        elif gap == 1:
            made.append(UInt8(0x20))
            made.append(UInt8(0x20))
        elif gap == 2:
            made.append(UInt8(0x2C))
            made.append(UInt8(0x0A))
            made.append(UInt8(0x0A))
        made.append(UInt8(0x20))
    return made^


def bpe_train_case(index: Int) raises -> BpeTrainCase:
    if index == 0:
        # every pair of the first merges ties; the merged tokens tie again
        var c = BpeTrainCase("ties at every stage", 290, 1)
        c.add("ab cd ef gh ab cd ef gh abcd efgh cdab ghef")
        c.add("ba dc fe hg ba dc fe hg")
        return c^
    if index == 1:
        var c = BpeTrainCase("a pair of two equal sides", 280, 1)
        c.add("a aa aaa aaaa aaaaa aaaaaa aaaaaaa")
        c.add("baab baaab baaaab aaab baaa")
        return c^
    if index == 2:
        var c = BpeTrainCase("empty documents among others", 275, 1)
        c.add("")
        c.add("the cat sat on the mat")
        c.add("")
        c.add("")
        c.add("the dog")
        c.add("")
        return c^
    if index == 3:
        var c = BpeTrainCase("only empty documents", 300, 1)
        c.add("")
        c.add("")
        return c^
    if index == 4:
        var c = BpeTrainCase("one long word", 300, 1)
        c.documents.append(_letters(6000, 3, 11))
        return c^
    if index == 5:
        var c = BpeTrainCase("one long word of one letter", 300, 1)
        c.documents.append(_letters(4097, 1, 1))
        return c^
    if index == 6:
        var c = BpeTrainCase("min_frequency stops early", 400, 5)
        c.documents.append(_words(300, 5, 4, 21))
        return c^
    if index == 7:
        # 0xE2 0x82 ends one document and 0xAC starts the next: together they would be one character
        var c = BpeTrainCase("bytes that are not UTF-8", 300, 1)
        var a: List[UInt8] = [0x61, 0x20, 0xFF, 0x62, 0x80, 0x80, 0x20, 0x20, 0xC3, 0x20, 0xE2, 0x82]
        var b: List[UInt8] = [0xAC, 0x20, 0xC0, 0xAF, 0xED, 0xA0, 0x80, 0x27, 0x73, 0xE2, 0x82, 0xAC, 0x31, 0x00, 0x00]
        c.documents.append(a^)
        c.documents.append(b^)
        var state = UInt64(5)
        var noise = List[UInt8]()
        for _ in range(900):
            noise.append(UInt8(_next(state) % 256))
        c.documents.append(noise^)
        return c^
    if index == 8:
        var c = BpeTrainCase("the text of a special token", 290, 1)
        c.add("<|endoftext|>the<|endoftext|><|endoftext|>cat")
        c.add("end<|endoftext|>")
        c.add("<|endof")
        c.add("text|>tail")
        return c^
    if index == 9:
        var c = BpeTrainCase("more merges asked for than pairs", 5000, 1)
        c.add("low lower lowest newer wider")
        return c^
    if index == 10:
        var c = BpeTrainCase("no merge asked for", 256, 1)
        c.add("the cat sat on the mat")
        return c^
    if index == 11:
        var c = BpeTrainCase("contractions and whitespace runs", 320, 1)
        for _ in range(4):
            c.add("we've a  b   c\n\n  in   they'll \n\tIT'S ''s 's  's\r\n x ")
            c.add("  \n\n  ")
            c.add("naïve café 日本語 １２３ 12 345   é")
        return c^
    if index == 12:
        var c = BpeTrainCase("many groups that share their pairs", 420, 2)
        c.documents.append(_words(4000, 9, 5, 77))
        return c^
    if index == 13:
        var c = BpeTrainCase("many short documents", 330, 1)
        for d in range(200):
            c.documents.append(_words(1 + d % 5, 4, 3, UInt64(100 + d)))
        return c^
    if index == 14:
        # the two halves of the table's rule: equal counts whose keys differ only in the right id, then only in the left
        var c = BpeTrainCase("ties that one side decides", 264, 2)
        c.add("xb xa xc xb xa xc")
        c.add("bz az cz bz az cz")
        return c^
    if index == 15:
        # no ASCII letter beside a space or newline; U+3000, U+00A0, U+2003 and U+2028 before one are whitespace, and
        # U+3002 (E3 80 82) and U+20AC (E2 82 AC) look like them but are not
        var c = BpeTrainCase("a document with no ASCII text", 330, 1)
        for _ in range(3):
            c.add("日本語。\n日本語" + chr(0x3000) + "\n日本 語€\né" + chr(0xA0) + " é" + chr(0x2003) + "\n\n語" + chr(0x2028)
                  + " 日。 。\n")
        return c^
    if index == 16:
        # a long word is held in parts of 1024 bytes (tokenizer/train/bpe_rule.mojo WORD_PART); the letter in front puts
        # every "ab" at an odd place, so one lies across the edge of every two parts
        var c = BpeTrainCase("one long word of two letters in turn", 275, 1)
        var word: List[UInt8] = [97]
        for _ in range(2600):
            word.append(97)
            word.append(98)
        c.documents.append(word^)
        return c^
    if index == 17:
        # a run of one letter across the edge of every two parts, of another length and place at each
        var c = BpeTrainCase("runs across every edge of a long word's parts", 330, 1)
        var word = _letters(24 * 1024 + 17, 4, 41)
        for edge in range(1, 25):
            for i in range(1024 * edge - edge % 9, 1024 * edge + (7 * edge) % 11):
                word[i] = UInt8(97)
        c.documents.append(word^)
        return c^
    if index == 18:
        # two long words that are equal, two that differ from them in the first or the last byte alone, one that is
        # longer by a letter, and ordinary words that share their pairs
        var c = BpeTrainCase("long words that are nearly equal", 300, 1)
        for d in range(5):
            var word = _letters(5000, 3, 42)
            if d == 2:
                word[0] = UInt8(100)
            elif d == 3:
                word[4999] = UInt8(100)
            elif d == 4:
                word.append(UInt8(97))
            c.documents.append(word^)
        c.documents.append(_words(300, 6, 3, 43))
        return c^
    if index == 19:
        var c = BpeTrainCase("a genome on one line", 290, 2)
        c.documents.append(_letters(200000, 4, 44))
        return c^
    var c = BpeTrainCase("single characters", 300, 1)
    c.add("a")
    c.add(" ")
    c.add("b")
    return c^


def plain_training(one: BpeTrainCase) raises -> TrainedVocabulary:
    """The algorithm as it is stated: see the module note."""
    var classes = builtin_unicode_classes()
    var pieces = List[List[Int]]()
    for d in range(len(one.documents)):
        var bounds = pretokenize(one.documents[d], classes)
        for k in range(len(bounds) - 1):
            var ids = List[Int]()
            for i in range(bounds[k], bounds[k + 1]):
                ids.append(Int(one.documents[d][i]))
            pieces.append(ids^)
    var distinct = 0
    for p in range(len(pieces)):
        var seen = False
        for q in range(p):
            if len(pieces[q]) == len(pieces[p]):
                seen = True
                for i in range(len(pieces[p])):
                    if pieces[q][i] != pieces[p][i]:
                        seen = False
                        break
                if seen:
                    break
        if not seen:
            distinct += 1
    var merges = List[Int32](capacity=2)
    var ties = 0
    var wide = one.vocab_size
    var n_tokens = 256
    while n_tokens < one.vocab_size:
        var keys = List[Int]()
        for p in range(len(pieces)):
            for i in range(len(pieces[p]) - 1):
                keys.append(pieces[p][i] * wide + pieces[p][i + 1])
        sort(keys)
        var best = -1
        var best_count = 0
        var sharing = 0
        var i = 0
        while i < len(keys):
            var j = i
            while j < len(keys) and keys[j] == keys[i]:
                j += 1
            if j - i > best_count:
                best = keys[i]
                best_count = j - i
                sharing = 1
            elif j - i == best_count:
                sharing += 1
            i = j
        if best < 0 or best_count < one.min_frequency:
            break
        if sharing > 1:
            ties += 1
        var left = best // wide
        var right = best % wide
        merges.append(Int32(left))
        merges.append(Int32(right))
        for p in range(len(pieces)):
            var out = List[Int]()
            var k = 0
            while k < len(pieces[p]):
                if k + 1 < len(pieces[p]) and pieces[p][k] == left and pieces[p][k + 1] == right:
                    out.append(n_tokens)
                    k += 2
                else:
                    out.append(pieces[p][k])
                    k += 1
            pieces[p] = out^
        n_tokens += 1
    var pairs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(merges.unsafe_ptr()))
    var vocab = trained_vocab_from_pairs(pairs, len(merges) // 2, ties, distinct)
    _ = len(merges)
    return vocab^


def require_same_vocabulary(got: TrainedVocabulary, want: TrainedVocabulary, label: String) raises:
    """Every byte, length, merge and counter of two trained vocabularies."""
    require(got.n_merges() == want.n_merges(),
            label + ": " + String(got.n_merges()) + " merges, want " + String(want.n_merges()))
    for k in range(want.n_merges()):
        require(got.merge_left[k] == want.merge_left[k] and got.merge_right[k] == want.merge_right[k],
                label + ": merge " + String(k) + " is (" + String(got.merge_left[k]) + ", " + String(got.merge_right[k])
                + "), want (" + String(want.merge_left[k]) + ", " + String(want.merge_right[k]) + ")")
    require(got.n_tokens() == want.n_tokens() and len(got.arena) == len(want.arena), label + ": the token bytes differ")
    for k in range(want.n_tokens()):
        require(got.length[k] == want.length[k] and got.offset[k] == want.offset[k],
                label + ": token " + String(k) + " has another length or place")
    for k in range(len(want.arena)):
        require(got.arena[k] == want.arena[k], label + ": token byte " + String(k) + " differs")
    require(got.n_ties_broken == want.n_ties_broken,
            label + ": " + String(got.n_ties_broken) + " ties broken, want " + String(want.n_ties_broken))
    require(got.n_groups == want.n_groups,
            label + ": " + String(got.n_groups) + " distinct pre-tokens, want " + String(want.n_groups))
