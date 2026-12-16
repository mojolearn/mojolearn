# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `Precompiled` normalizer step of a tokenizer.json: the character map a
SentencePiece model carries, read from `precompiled_charsmap` (base64).

THE BYTES: a little-endian UInt32 `size`; `size` bytes of a double-array trie
(little-endian UInt32 units); then the replacement texts, each ended by a
zero byte. A trie unit holds: bit 8, a value follows; bits 0 .. 7 with bit 31,
the label; bits 10 .. 30 shifted left by 8 when bit 9 is set, the offset of
its children. A value unit's low 31 bits are the offset of the replacement.

THE STEP (Hugging Face tokenizers 0.22.2 with the crate spm_precompiled, kept
to the letter): the text is cut into extended grapheme clusters
(tokenizer/impl/grapheme.mojo). A cluster shorter than six bytes is looked up
whole; the SHORTEST key of the trie that is a prefix of it answers, and its
replacement stands for the whole cluster, the characters after that key
included. A longer cluster, or one no key begins, is looked up character by
character the same way; a character with no key stays.

The first character always counts as kept (tokenizer/step_types.mojo, the
normalizer form): the library's offsets stay at 0 there even when its
replacement is empty.

FAST BODY: an ASCII byte followed by another ASCII byte, or ending the text,
is a cluster of its own unless it is CR before LF; its answer is read from a
table of 128 entries that the general lookup filled at load, so both give one
answer. Serial by nature: one text; callers run documents on separate cores.
"""
from core.native_json_value import JsonDoc, JSON_STRING, json_member
from tokenizer.impl.grapheme import GraphemeTables, grapheme_end
from tokenizer.impl.unicode_ranges import utf8_char_at

comptime _CLUSTER_BYTES = 6
"""A cluster of this many bytes or more is never looked up whole."""


struct Precompiled(Copyable, Movable):
    """One Precompiled step: the trie's units, the replacement texts, the
    ASCII answers and the cluster tables."""

    var units: List[UInt32]
    var texts: List[UInt8]
    var ascii: List[Int]
    """Per ASCII byte the offset of its replacement in `texts`, or -1."""
    var clusters: GraphemeTables

    def __init__(out self, charsmap: List[UInt8]) raises:
        """The step from the decoded bytes (module note THE BYTES)."""
        if len(charsmap) < 4:
            raise Error("tokenizer: Precompiled precompiled_charsmap is shorter than its header")
        var size = Int(_u32(charsmap, 0))
        if size % 4 != 0 or size < 4 or 4 + size > len(charsmap):
            raise Error("tokenizer: Precompiled precompiled_charsmap: the trie's size " + String(size)
                        + " does not fit its " + String(len(charsmap)) + " bytes")
        self.units = List[UInt32](capacity=size // 4)
        for i in range(size // 4):  # small-loop(the trie's units, once per load)
            self.units.append(_u32(charsmap, 4 + 4 * i))
        self.texts = List[UInt8](capacity=len(charsmap) - 4 - size)
        for i in range(4 + size, len(charsmap)):  # small-loop(the replacement texts, once per load)
            self.texts.append(charsmap[i])
        self.ascii = List[Int](length=128, fill=-1)
        self.clusters = GraphemeTables()
        for c in range(128):  # small-loop(the ASCII bytes, once per load)
            var one: List[UInt8] = [UInt8(c)]
            self.ascii[c] = self.lookup(Span(one))

    def lookup(self, key: Span[UInt8, _]) -> Int:
        """The offset in `texts` of the replacement of the shortest key that
        is a prefix of `key`, or -1."""
        var count = len(self.units)
        var node = _offset(Int(self.units[0]))
        for i in range(len(key)):  # small-loop(the bytes of one cluster)
            var c = Int(key[i])
            if c == 0:
                return -1
            node ^= c
            if node >= count:
                return -1
            var unit = Int(self.units[node])
            if (unit & 0x800000FF) != c:
                return -1
            node ^= _offset(unit)
            if node >= count:
                return -1
            if (unit >> 8) & 1 == 1:
                return Int(self.units[node]) & 0x7FFFFFFF
        return -1

    def put(self, at: Int, mut dst: List[UInt8]):
        """The replacement text at `at` appended to `dst`."""
        var q = at
        while q < len(self.texts) and self.texts[q] != 0:  # small-loop(the bytes of one replacement)
            dst.append(self.texts[q])
            q += 1


@always_inline
def _offset(unit: Int) -> Int:
    return (unit >> 10) << ((unit & 0x200) >> 6)


def _u32(data: List[UInt8], at: Int) -> UInt32:
    return (
        UInt32(data[at]) | (UInt32(data[at + 1]) << 8) | (UInt32(data[at + 2]) << 16) | (UInt32(data[at + 3]) << 24)
    )


def _base64(text: String) raises -> List[UInt8]:
    """Standard base64 with its padding."""
    var src = text.as_bytes()
    var n = len(src)
    if n % 4 != 0:
        raise Error("tokenizer: Precompiled precompiled_charsmap is not base64 (its length)")
    while n > 0 and src[n - 1] == 61 and len(src) - n < 2:  # small-loop(the one or two '=' at the end)
        n -= 1
    var data = List[UInt8](capacity=n // 4 * 3 + 3)
    var held = 0
    var bits = 0
    for i in range(n):  # small-loop(the characters of one charsmap, once per load)
        var c = Int(src[i])
        var v: Int
        if c >= 65 and c <= 90:
            v = c - 65
        elif c >= 97 and c <= 122:
            v = c - 71
        elif c >= 48 and c <= 57:
            v = c + 4
        elif c == 43:
            v = 62
        elif c == 47:
            v = 63
        else:
            raise Error("tokenizer: Precompiled precompiled_charsmap is not base64 (character " + String(i) + ")")
        held = ((held << 6) | v) & 0xFFFF
        bits += 6
        if bits >= 8:
            bits -= 8
            data.append(UInt8((held >> bits) & 255))
    return data^


def precompiled_from_json(doc: JsonDoc, node: Int) raises -> Precompiled:
    """The step from its JSON object."""
    var m = json_member(doc, node, String("precompiled_charsmap"))
    if m < 0 or doc.kind[m] != JSON_STRING:
        raise Error("tokenizer: Precompiled precompiled_charsmap is not a string")
    return Precompiled(_base64(doc.text[m]))


def precompiled_apply(step: Precompiled, src: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """The step over `src`, appended to `dst` (module note THE STEP); True:
    the first character counts as kept."""
    var n = len(src)
    var p = 0
    while p < n:  # small-loop(the clusters of one text: one pass)
        var c = Int(src[p])
        if c < 0x80 and (p + 1 == n or (src[p + 1] < 0x80 and not (c == 13 and src[p + 1] == 10))):
            if step.ascii[c] >= 0:
                step.put(step.ascii[c], dst)
            else:
                dst.append(src[p])
            p += 1
            continue
        var stop = grapheme_end(step.clusters, src, p)
        if stop - p < _CLUSTER_BYTES:
            var whole = step.lookup(src[p:stop])
            if whole >= 0:
                step.put(whole, dst)
                p = stop
                continue
        while p < stop:  # small-loop(the characters of one cluster)
            var width = 1
            _ = utf8_char_at(src, p, width)
            var one = step.lookup(src[p : p + width])
            if one >= 0:
                step.put(one, dst)
            else:
                for k in range(width):  # small-loop(the bytes of one character)
                    dst.append(src[p + k])
            p += width
    return True
