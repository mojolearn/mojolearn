# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The public Mojo surface: byte-level BPE `encode` and `decode` with the
space-led split pattern and the byte-to-unicode spelling, over a rank table the caller supplies.

    var tok = load_bpe_tokenizer_from("path/to/ranks.tsv")
    var ids = tok.encode("hello world", False)
    var back = tok.decode(ids)

MOJOLEARN SHIPS NO VOCABULARY (2026-09-15). The rank file is the caller's
(`impl/ranks.mojo` gives its format; `python/mojolearn/tokenizer.py` builds
one from a two-file `encoder.json` and `vocab.bpe` pair). The Unicode classes the
pattern needs are compiled in (`impl/unicode_class.mojo`), so the rank file
is the only thing read at run time.

WHAT THE PROPERTY IS. This is the host column's integer and table work: a byte
buffer, three range tables, a hash probe and an argmin over small integers,
with no floating-point arithmetic; `tokenizer/gpu/` gives the same ids on a
GPU. The property that has to be earned here is that the
algorithm is the one stated: `tokenizer/checks/tokenizer_check.mojo` holds it
to a second, independent Python encoder of the same algorithm over a
synthetic vocabulary mojolearn trains itself.

THE SPECIAL TOKEN. `<|endoftext|>` is the id after the last rank
(`eot_id()`, `n_vocab() - 1`) and is not in the rank table. It is a token
ONLY when the caller passes `allow_endoftext=True`; otherwise the thirteen
characters are ordinary text, or with `refuse_endoftext=True` an error. Both
readings are in the fixture (`endoftext_as_text`, `endoftext_as_special`),
which is why the flags are arguments and not a policy. The public encoders
take tiktoken's `allowed_special` and `disallowed_special` and refuse the
token's text by default, as tiktoken does.

BYTES, NOT STRINGS, ARE THE INTERFACE. `encode_bytes` / `decode_bytes` are
the real entry points. A token's bytes need not be valid UTF-8 on their own,
and a caller's text may hold NUL (the fixture's `raw_controls` case does), so
the `String` wrappers are conveniences over the byte functions rather than
the other way round.
"""

from tokenizer.impl.bpe import bpe_append
from tokenizer.impl.byte_unicode import spell_bytes
from tokenizer.impl.pretokenize import pretokenize
from tokenizer.impl.ranks import RankTable, load_rank_table
from tokenizer.impl.unicode_class import (
    UnicodeClasses,
    builtin_unicode_classes,
)

comptime END_OF_TEXT = "<|endoftext|>"
#: encode's refusal of a text that holds the special token while it is disallowed, in tiktoken's words (its sentence on
#: one token among several is left out: the format has one)
comptime DISALLOWED_SPECIAL_TEXT = ("ValueError: Encountered text corresponding to disallowed special token '<|endoftext|>'.\n"
    + "If you want this text to be encoded as a special token, pass it to `allowed_special`, e.g. "
    + "`allowed_special={'<|endoftext|>', ...}`.\n"
    + "To disable this check for all special tokens, pass `disallowed_special=()`.\n")

comptime SPACE_LED_PAT_STR = "'(?:[sdmt]|ll|ve|re)| ?\\p{L}++| ?\\p{N}++| ?[^\\s\\p{L}\\p{N}]++|\\s++$|\\s+(?!\\S)|\\s"
"""The pattern `impl/pretokenize.mojo` implements by hand, spelled so it can
be compared to the fixture's own `pat_str`. THE CHECK ASSERTS THEY ARE EQUAL:
a fixture generated from a different pattern must fail the gate rather than
be silently tokenized by this one."""


def string_bytes(text: String) -> List[UInt8]:
    var s = String(text)
    var b = s.as_bytes()
    var out = List[UInt8]()
    for i in range(len(b)):
        out.append(b[i])
    # `[[mojo-buffer-freed-at-last-use]]`: `b` views `s`.
    _ = s
    return out^


def bytes_string(data: List[UInt8]) -> String:
    """The bytes as a `String`, unvalidated on purpose: `decode` of a token
    stream cut in the middle of a character yields incomplete UTF-8 and the
    byte sequence is still the right answer. Byte-exact comparisons belong on
    `decode_bytes`."""
    var s = String(StringSlice(unsafe_from_utf8=Span(data)))
    _ = data
    return s^


struct BpeTokenizer(Copyable, Movable):
    var ranks: RankTable
    var classes: UnicodeClasses
    var eot: List[UInt8]

    def __init__(
        out self, var ranks: RankTable, var classes: UnicodeClasses
    ):
        self.ranks = ranks^
        self.classes = classes^
        self.eot = string_bytes(String(END_OF_TEXT))

    def n_vocab(self) -> Int:
        return self.ranks.n_tokens() + 1

    def eot_id(self) -> Int:
        """`<|endoftext|>`'s id: the one after the last rank."""
        return self.ranks.n_tokens()

    def encode_ordinary_bytes(self, text: List[UInt8]) raises -> List[Int]:
        """Pre-tokenize, then merge each pre-token. No special token is
        recognized: `<|endoftext|>` here is thirteen ordinary characters."""
        var out = List[Int]()
        var bounds = pretokenize(text, self.classes)
        for k in range(len(bounds) - 1):
            bpe_append(out, self.ranks, text, bounds[k], bounds[k + 1])
        return out^

    def encode_bytes(
        self, text: List[UInt8], allow_endoftext: Bool, refuse_endoftext: Bool = False
    ) raises -> List[Int]:
        """`allow_endoftext=True` splits the text on the literal
        `<|endoftext|>` and emits `eot_id()` for each occurrence;
        `refuse_endoftext=True` raises when the text holds one.

        The segments between occurrences are encoded INDEPENDENTLY, which is
        not a detail: the pattern's `\\s++$` alternative means end of text,
        and a special token ends the text that precedes it. A segment is
        copied rather than encoded in place so that "end of text" is a
        property of the buffer the pre-tokenizer sees.
        """
        if refuse_endoftext and self.holds_endoftext(text):
            raise Error(DISALLOWED_SPECIAL_TEXT)
        if not allow_endoftext:
            return self.encode_ordinary_bytes(text)
        var out = List[Int]()
        var i = 0
        while True:
            var hit = self._find_eot(text, i)
            if hit < 0:
                out += self.encode_ordinary_bytes(
                    _slice(text, i, len(text))
                )
                return out^
            out += self.encode_ordinary_bytes(_slice(text, i, hit))
            out.append(self.eot_id())
            i = hit + len(self.eot)

    def holds_endoftext(self, text: List[UInt8]) -> Bool:
        """Whether `text` holds the special token's characters."""
        return self._find_eot(text, 0) >= 0

    def _find_eot(self, text: List[UInt8], start: Int) -> Int:
        var n = len(text)
        var m = len(self.eot)
        if m == 0 or n < m:
            return -1
        for i in range(start, n - m + 1):
            var hit = True
            for k in range(m):
                if text[i + k] != self.eot[k]:
                    hit = False
                    break
            if hit:
                return i
        return -1

    def encode(self, text: String, allow_endoftext: Bool) raises -> List[Int]:
        return self.encode_bytes(string_bytes(text), allow_endoftext)

    def decode_bytes(self, ids: List[Int]) raises -> List[UInt8]:
        var out = List[UInt8]()
        var eot_id = self.eot_id()
        for k in range(len(ids)):
            var id = ids[k]
            if id == eot_id:
                for j in range(len(self.eot)):
                    out.append(self.eot[j])
            elif id >= 0 and id < self.ranks.n_tokens():
                self.ranks.append_token_bytes(out, id)
            else:
                raise Error(
                    "decode: id "
                    + String(id)
                    + " at position "
                    + String(k)
                    + " is outside [0, "
                    + String(self.n_vocab())
                    + ")"
                )
        return out^

    def decode(self, ids: List[Int]) raises -> String:
        return bytes_string(self.decode_bytes(ids))

    def token_spelling(self, id: Int) raises -> String:
        """The token in the format's printable vocabulary spelling, through
        the byte-to-unicode bijection. For reports: a token whose bytes are
        half a character has no readable form otherwise."""
        if id == self.eot_id():
            return String(END_OF_TEXT)
        var b = self.ranks.token_bytes(id)
        return spell_bytes(b, 0, len(b))


def _slice(data: List[UInt8], start: Int, end: Int) -> List[UInt8]:
    var out = List[UInt8]()
    for i in range(start, end):
        out.append(data[i])
    return out^


def load_bpe_tokenizer_from(ranks_path: String) raises -> BpeTokenizer:
    """The caller's rank file and the compiled-in Unicode classes."""
    var ranks = load_rank_table(ranks_path)
    var classes = builtin_unicode_classes()
    return BpeTokenizer(ranks^, classes^)
