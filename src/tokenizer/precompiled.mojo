# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `Precompiled` normalizer step of a tokenizer.json: the character map a
SentencePiece model carries, read from `precompiled_charsmap` (base64).

THE BYTES: a little-endian UInt32 `size`; `size // 4` little-endian UInt32
units of a double-array trie; then the replacement texts (UTF-8), each ended
by a zero byte. A trie unit holds: bit 8, a value follows; bits 0 .. 7 with bit 31,
the label; bits 10 .. 30 shifted left by 8 when bit 9 is set, the offset of
its children. A value unit's low 31 bits are the offset of the replacement.

THE STEP (Hugging Face tokenizers 0.22.2 with the crate spm_precompiled, kept
to the letter): the text is cut into extended grapheme clusters
(tokenizer/impl/grapheme.mojo). A cluster shorter than six bytes is looked up
whole; the SHORTEST key of the trie that is a prefix of it answers, and its
replacement stands for the whole cluster, the characters after that key
included. A longer cluster, or one no key begins, is looked up character by
character the same way; a character with no key stays.

A first character mapped to nothing removes nothing at the start of the
library's offsets: the lead walk (`precompiled_lead`) follows the reference's
transformations to the letter.

FAST BODY: an ASCII byte followed by another ASCII byte, or ending the text,
is a cluster of its own unless it is CR before LF; its answer is read from a
table of 128 entries that the general lookup filled at load, so both give one
answer. Serial by nature: one text; callers run documents on separate cores.
"""
from core.native_json_value import JsonDoc, JSON_STRING, json_member
from tokenizer.impl.grapheme import GraphemeTables, grapheme_end
from tokenizer.impl.unicode_ranges import utf8_char_at
from tokenizer.impl.unicode_nfc import LeadCursor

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
        # spm_precompiled 0.1.4 `parse`: size // 4 units (a size that is no multiple of four leaves its last
        # bytes to the texts), then the rest as the texts, which must be UTF-8
        var size = Int(_u32(charsmap, 0))
        var count = size // 4
        if 4 + 4 * count > len(charsmap):
            raise Error("tokenizer: Precompiled precompiled_charsmap: the trie's size " + String(size)
                        + " does not fit its " + String(len(charsmap)) + " bytes")
        if count == 0:
            # the crate reads it, then fails on its first lookup (its unit 0 is missing)
            raise Error("tokenizer: Precompiled precompiled_charsmap has no trie")
        self.units = List[UInt32](capacity=count)
        for i in range(count):  # small-loop(the trie's units, once per load)
            self.units.append(_u32(charsmap, 4 + 4 * i))
        self.texts = List[UInt8](capacity=len(charsmap) - 4 - 4 * count)
        for i in range(4 + 4 * count, len(charsmap)):  # small-loop(the replacement texts, once per load)
            self.texts.append(charsmap[i])
        if not _utf8_whole(self.texts):
            raise Error("tokenizer: Precompiled precompiled_charsmap: its replacement texts are not UTF-8")
        self.ascii = List[Int](length=128, fill=-1)
        self.clusters = GraphemeTables()
        for c in range(128):  # small-loop(the ASCII bytes, once per load)
            var one: List[UInt8] = [UInt8(c)]
            self.ascii[c] = self.lookup(Span(one))

    def lookup(self, key: Span[UInt8, _]) -> Int:
        """The offset in `texts` of the replacement of the shortest key that
        is a prefix of `key`, or -1."""
        # spm_precompiled 0.1.4 `DoubleArray::common_prefix_search` and `transform`'s `results[0]`: the first
        # value met on the walk is the shortest key's. A unit past the array (only in a damaged map; the crate
        # stops there with a panic) answers no key.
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
            if (unit >> 8) & 1 == 1:
                if node >= count:
                    return -1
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


def _utf8_whole(data: List[UInt8]) -> Bool:
    """Whether `data` is well-formed UTF-8 (no overlong form, no surrogate,
    nothing past U+10FFFF, no cut sequence): Rust's `String::from_utf8`."""
    var n = len(data)
    var p = 0
    while p < n:  # small-loop(the bytes of the replacement texts, once per load)
        var c = Int(data[p])
        if c < 0x80:
            p += 1
            continue
        var need = 0
        var lo = 0x80  # the second byte's range, narrowed for the overlong and surrogate forms
        var hi = 0xBF
        if c >= 0xC2 and c <= 0xDF:
            need = 1
        elif c >= 0xE0 and c <= 0xEF:
            need = 2
            if c == 0xE0:
                lo = 0xA0
            elif c == 0xED:
                hi = 0x9F
        elif c >= 0xF0 and c <= 0xF4:
            need = 3
            if c == 0xF0:
                lo = 0x90
            elif c == 0xF4:
                hi = 0x8F
        if need == 0 or p + need >= n:
            return False
        var second = Int(data[p + 1])
        if second < lo or second > hi:
            return False
        for k in range(2, need + 1):  # small-loop(the continuation bytes of one character)
            if (Int(data[p + k]) & 0xC0) != 0x80:
                return False
        p += need + 1
    return True


def _u32(data: List[UInt8], at: Int) -> UInt32:
    return (
        UInt32(data[at]) | (UInt32(data[at + 1]) << 8) | (UInt32(data[at + 2]) << 16) | (UInt32(data[at + 3]) << 24)
    )


def _base64(text: String) raises -> List[UInt8]:
    """Standard base64, its padding optional (the crate's base64 0.13 `decode`
    takes both forms)."""
    var src = text.as_bytes()
    var n = len(src)
    while n > 0 and src[n - 1] == 61 and len(src) - n < 2:  # small-loop(the one or two '=' at the end)
        n -= 1
    if n % 4 == 1 or (n < len(src) and len(src) % 4 != 0):
        raise Error("tokenizer: Precompiled precompiled_charsmap is not base64 (its length)")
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


struct _PrecompiledLead(Movable):
    """The reference's transformations list (precompiled.rs `normalize` and `replace`) fed to a LeadCursor with one
    entry held back: a later removal (a part mapped to fewer characters) adds its count to the LAST entry's change,
    so an entry is final only when the next one comes."""

    var cursor: LeadCursor
    var held: Bool
    var held_width: Int
    var held_change: Int

    def __init__(out self, k: Int):
        self.cursor = LeadCursor(k)
        self.held = False
        self.held_width = 0
        self.held_change = 0

    def push(mut self, width: Int, change: Int):
        if self.held:
            self.cursor.emit(self.held_width, self.held_change)
        self.held = True
        self.held_width = width
        self.held_change = change

    def replace(mut self, old_count: Int, new_part: Span[UInt8, _]):
        """precompiled.rs `replace`: the new part's characters with change 0, the last `diff` of them 1 when it is
        longer, or `diff` added to the last entry (the one before the part when the part is empty; none at the very
        start, where the removal is lost) when it is shorter."""
        var widths = List[Int]()
        var q = 0
        while q < len(new_part):  # small-loop(the characters of one replacement)
            var width = 1
            _ = utf8_char_at(new_part, q, width)
            widths.append(width)
            q += width
        var diff = len(widths) - old_count
        for j in range(len(widths)):  # small-loop(the characters of one replacement)
            self.push(widths[j], 1 if diff > 0 and j >= len(widths) - diff else 0)
        if diff < 0 and self.held:
            self.held_change += diff

    def finish(mut self):
        if self.held:
            self.cursor.emit(self.held_width, self.held_change)
            self.held = False


def _chars_in(src: Span[UInt8, _]) -> Int:
    var count = 0
    var q = 0
    while q < len(src):  # small-loop(the characters of one cluster)
        var width = 1
        _ = utf8_char_at(src, q, width)
        q += width
        count += 1
    return count


def precompiled_lead(step: Precompiled, src: Span[UInt8, _], lead: Int) -> Int:
    """THE LEAD of the step's output from the lead of its input `src` (`lead` bytes, whole characters): the
    reference's transformations (module note THE STEP; precompiled.rs `replace`) through its transform cursor
    (`LeadCursor`). A first part mapped to nothing removes nothing (no entry before it), so the next output character
    stands on the first input character. The walk reads the text only until the first output character past the
    lead."""
    var n = len(src)
    var k = 0
    var q = 0
    while q < min(lead, n):  # small-loop(the lead's characters: a few)
        var width = 1
        _ = utf8_char_at(src, q, width)
        q += width
        k += 1
    var walk = _PrecompiledLead(k)
    var part = List[UInt8]()
    var p = 0
    while p < n and not walk.cursor.done:  # small-loop(the clusters up to the lead's end: a few)
        var c = Int(src[p])
        if c < 0x80 and (p + 1 == n or (src[p + 1] < 0x80 and not (c == 13 and src[p + 1] == 10))):
            if step.ascii[c] >= 0:
                part.clear()
                step.put(step.ascii[c], part)
                walk.replace(1, Span(part))
            else:
                walk.push(1, 0)
            p += 1
            continue
        var stop = grapheme_end(step.clusters, src, p)
        if stop - p < _CLUSTER_BYTES:
            var whole = step.lookup(src[p:stop])
            if whole >= 0:
                part.clear()
                step.put(whole, part)
                walk.replace(_chars_in(src[p:stop]), Span(part))
                p = stop
                continue
        while p < stop:  # small-loop(the characters of one cluster)
            var width = 1
            _ = utf8_char_at(src, p, width)
            var one = step.lookup(src[p : p + width])
            if one >= 0:
                part.clear()
                step.put(one, part)
                walk.replace(1, Span(part))
            else:
                walk.push(width, 0)
            p += width
    walk.finish()
    return walk.cursor.lead_bytes


def precompiled_apply(step: Precompiled, src: Span[UInt8, _], mut dst: List[UInt8]):
    """The step over `src`, appended to `dst` (module note THE STEP)."""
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
