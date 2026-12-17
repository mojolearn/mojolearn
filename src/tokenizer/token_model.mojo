# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The model of a tokenizer pipeline: its vocabulary and the options of its
kind. One `TokenModel` serves every kind; a kind's module fills the fields it
reads and gives two bodies:

  def x_model(doc: JsonDoc, model: Int, mut m: TokenModel) raises
      the kind's options from the file's `model` object (the vocabulary is
      already in `m.vocab` when the file gives it as an object)
  def x_append(m: TokenModel, piece: Span[UInt8, _], mut ids: List[Int]) raises
      the ids of one piece appended to `ids` (never an empty piece)

The dispatch is tokenizer/pipeline.mojo (`model_append`) and
tokenizer/pipeline_json.mojo (`model_from_json`).
"""
from tokenizer.unigram import Unigram

comptime MODEL_BPE = 0
comptime MODEL_WORDPIECE = 1
comptime MODEL_UNIGRAM = 2
comptime MODEL_WORDLEVEL = 3

comptime UNK_NONE = -1
"""The file names no unk_token."""
comptime UNK_ABSENT = -2
"""The file names an unk_token its vocabulary does not hold: encoding a text
that needs it is refused, as Hugging Face's encode fails there."""

comptime _FNV_OFFSET: UInt64 = 14695981039346656037
comptime _FNV_PRIME: UInt64 = 1099511628211


@always_inline
def _hash_more(h: UInt64, data: Span[UInt8, _]) -> UInt64:
    var v = h
    for i in range(len(data)):  # small-loop(the bytes of one spelling)
        v = (v ^ UInt64(data[i])) * _FNV_PRIME
    return v


struct SpellingTable(Copyable, Movable):
    """Spelling (bytes) to id and id to spelling. Open addressing over one
    byte arena; a lookup allocates nothing, also for a spelling given as
    prefix + middle + suffix. Ids need not be dense. A spelling added twice
    keeps its LAST id, an id added twice its last spelling (Hugging Face's
    maps)."""

    var arena: List[UInt8]
    var offset: List[Int]
    var length: List[Int]
    var ids: List[Int]
    var buckets: List[Int]
    """Entry + 1, 0 for empty; a power of two above twice the entries."""
    var mask: Int
    var entry_of: Dict[Int, Int]
    var longest: Int

    def __init__(out self, expected: Int = 0):
        var size = 16
        while size < 2 * expected + 2:  # small-loop(doublings)
            size *= 2
        self.arena = List[UInt8]()
        self.offset = List[Int](capacity=expected)
        self.length = List[Int](capacity=expected)
        self.ids = List[Int](capacity=expected)
        self.buckets = List[Int](length=size, fill=0)
        self.mask = size - 1
        self.entry_of = Dict[Int, Int]()
        self.longest = 0

    def count(self) -> Int:
        return len(self.ids)

    def _same(self, entry: Int, a: Span[UInt8, _], b: Span[UInt8, _], c: Span[UInt8, _]) -> Bool:
        if self.length[entry] != len(a) + len(b) + len(c):
            return False
        var at = self.offset[entry]
        for i in range(len(a)):  # small-loop(the bytes of one spelling)
            if self.arena[at + i] != a[i]:
                return False
        at += len(a)
        for i in range(len(b)):  # small-loop(the bytes of one spelling)
            if self.arena[at + i] != b[i]:
                return False
        at += len(b)
        for i in range(len(c)):  # small-loop(the bytes of one spelling)
            if self.arena[at + i] != c[i]:
                return False
        return True

    def find_joined(self, a: Span[UInt8, _], b: Span[UInt8, _], c: Span[UInt8, _]) -> Int:
        """The id of the spelling a + b + c, or -1."""
        var slot = Int(_hash_more(_hash_more(_hash_more(_FNV_OFFSET, a), b), c) & UInt64(self.mask))
        while self.buckets[slot] != 0:  # small-loop(one probe run)
            var entry = self.buckets[slot] - 1
            if self._same(entry, a, b, c):
                return self.ids[entry]
            slot = (slot + 1) & self.mask
        return -1

    def find(self, spelling: Span[UInt8, _]) -> Int:
        """The spelling's id, or -1."""
        var slot = Int(_hash_more(_FNV_OFFSET, spelling) & UInt64(self.mask))
        while self.buckets[slot] != 0:  # small-loop(one probe run)
            var entry = self.buckets[slot] - 1
            if self.length[entry] == len(spelling):
                var at = self.offset[entry]
                var same = True
                for i in range(len(spelling)):  # small-loop(the bytes of one spelling)
                    if self.arena[at + i] != spelling[i]:
                        same = False
                        break
                if same:
                    return self.ids[entry]
            slot = (slot + 1) & self.mask
        return -1

    def _grow(mut self):
        var size = 2 * len(self.buckets)
        self.buckets = List[Int](length=size, fill=0)
        self.mask = size - 1
        for k in range(len(self.ids)):  # driver-loop: over vocabulary entries, once per doubling at load
            var at = self.offset[k]
            var h = _hash_more(_FNV_OFFSET, Span(self.arena)[at : at + self.length[k]])
            var slot = Int(h & UInt64(self.mask))
            while self.buckets[slot] != 0:  # small-loop(one probe run)
                slot = (slot + 1) & self.mask
            self.buckets[slot] = k + 1

    def add(mut self, spelling: Span[UInt8, _], id: Int):
        """One vocabulary entry (read once, at load)."""
        if 2 * (len(self.ids) + 1) > len(self.buckets):
            self._grow()
        var slot = Int(_hash_more(_FNV_OFFSET, spelling) & UInt64(self.mask))
        while self.buckets[slot] != 0:  # small-loop(one probe run)
            var entry = self.buckets[slot] - 1
            var at = self.offset[entry]
            var same = self.length[entry] == len(spelling)
            if same:
                for i in range(len(spelling)):  # small-loop(the bytes of one spelling)
                    if self.arena[at + i] != spelling[i]:
                        same = False
                        break
            if same:
                self.ids[entry] = id
                self.entry_of[id] = entry
                return
            slot = (slot + 1) & self.mask
        var k = len(self.ids)
        self.offset.append(len(self.arena))
        self.length.append(len(spelling))
        self.arena.extend(spelling)
        self.ids.append(id)
        self.buckets[slot] = k + 1
        self.entry_of[id] = k
        self.longest = max(self.longest, len(spelling))

    def entry(self, id: Int) -> Int:
        """The entry of `id`, or -1: its spelling is
        `arena[offset[e] : offset[e] + length[e]]`."""
        var found = self.entry_of.get(id)
        return found.value() if found else -1


struct TokenModel(Copyable, Movable):
    """The model step: its kind, its vocabulary, its options."""

    var kind: Int
    var vocab: SpellingTable
    var unk_id: Int
    """The unk token's id, UNK_NONE or UNK_ABSENT."""
    var fuse_unk: Bool
    var byte_fallback: Bool
    var byte_ids: List[Int]
    """The ids of the spellings `<0x00>` .. `<0xFF>`, -1 for one the
    vocabulary lacks; filled when `byte_fallback`."""
    var prefix: List[UInt8]
    """continuing_subword_prefix"""
    var suffix: List[UInt8]
    """end_of_word_suffix"""
    var max_chars: Int
    """max_input_chars_per_word"""
    # BPE (tokenizer/bpe_model.mojo)
    var ignore_merges: Bool
    var merge_key: List[Int]
    var merge_value: List[Int]
    var merge_mask: Int
    # Unigram (tokenizer/unigram.mojo)
    var unigram: Optional[Unigram]
    """The scores and the search's trie; `vocab` holds the spellings."""

    def __init__(out self, kind: Int):
        self.kind = kind
        self.vocab = SpellingTable()
        self.unk_id = UNK_NONE
        self.fuse_unk = False
        self.byte_fallback = False
        self.byte_ids = List[Int]()
        self.prefix = List[UInt8]()
        self.suffix = List[UInt8]()
        self.max_chars = 100
        self.ignore_merges = False
        self.merge_key = List[Int]()
        self.merge_value = List[Int]()
        self.merge_mask = 0
        self.unigram = Optional[Unigram]()
