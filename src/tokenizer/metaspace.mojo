# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `Metaspace` step of a tokenizer.json, as pre-tokenizer and as decoder
(Hugging Face tokenizers 0.22.2's rules, general in every option).

THE OPTIONS (`metaspace_from_json`):

  `replacement`       one character (any), written for a space
  `prepend_scheme`    "always" (when absent), "first" or "never"; null is
                      refused
  `add_prefix_space`  older files: true or null changes nothing; false is
                      "never", and refused as Hugging Face refuses it beside
                      any other scheme, the default "always" included (so
                      false alone is refused, false with "never" is read)
  `split`             true (when absent or null): cut before every replacement
  `str_rep`           older files: a string carried beside `replacement`,
                      ignored

AS PRE-TOKENIZER (`metaspace_apply`), one segment at a time: every space
becomes the replacement; then the replacement is put in front of a segment
that does not start with it ("always": every segment; "first": only the
segment that starts at offset 0 of the ORIGINAL text, which the caller says
with `at_start`; "never": none); then, with `split`, each replacement starts
a new piece ("a  b" gives `_a`, `_`, `_b`). An empty segment gives no piece.

AS DECODER (`metaspace_decode`), over the chain's token texts: the
replacement becomes a space, and in the FIRST token of the chain it is
dropped (every one of them) unless the scheme is "never".

Bytes in, bytes out: the replacement is compared as its UTF-8 bytes, which
no other character's bytes contain. One pass over the bytes, no allocation
but the caller's lists growing. Serial by nature: one segment is one short
text; the callers run whole documents on separate cores.
"""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_STRING, json_member,
)

comptime METASPACE_ALWAYS = 0
comptime METASPACE_FIRST = 1
comptime METASPACE_NEVER = 2


struct Metaspace(Copyable, Movable):
    """One Metaspace step: the replacement's UTF-8 bytes, METASPACE_*, split."""

    var replacement: List[UInt8]
    var prepend_scheme: Int
    var split: Bool

    def __init__(out self, var replacement: List[UInt8], prepend_scheme: Int, split: Bool):
        self.replacement = replacement^
        self.prepend_scheme = prepend_scheme
        self.split = split


def _given(doc: JsonDoc, node: Int, key: String) -> Int:
    """The member's node, -1 when absent or null."""
    var v = json_member(doc, node, key)
    if v >= 0 and doc.kind[v] == JSON_NULL:
        return -1
    return v


def _flag(doc: JsonDoc, node: Int, key: String, default: Bool) raises -> Bool:
    var v = _given(doc, node, key)
    if v < 0:
        return default
    if doc.kind[v] != JSON_TRUE and doc.kind[v] != JSON_FALSE:
        raise Error("tokenizer: Metaspace " + key + " is not a boolean")
    return doc.kind[v] == JSON_TRUE


def metaspace_from_json(doc: JsonDoc, node: Int) raises -> Metaspace:
    """The step from its JSON object (a pre_tokenizer's or a decoder's: the
    format is the same)."""
    var r = _given(doc, node, String("replacement"))
    if r < 0 or doc.kind[r] != JSON_STRING or doc.text[r].count_codepoints() != 1:
        raise Error("tokenizer: Metaspace replacement is not one character")
    var replacement = List[UInt8]()
    var view = doc.text[r].as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one character)
        replacement.append(view[i])
    var scheme = METASPACE_ALWAYS
    # an absent prepend_scheme is "always"; a null one is refused (the library's reader takes no null for it)
    var s = json_member(doc, node, String("prepend_scheme"))
    if s >= 0:
        ref name = doc.text[s]
        if doc.kind[s] == JSON_STRING and name == "always":
            scheme = METASPACE_ALWAYS
        elif doc.kind[s] == JSON_STRING and name == "first":
            scheme = METASPACE_FIRST
        elif doc.kind[s] == JSON_STRING and name == "never":
            scheme = METASPACE_NEVER
        else:
            raise Error("tokenizer: Metaspace prepend_scheme must be always, first or never, got " + name)
    var r_old = _given(doc, node, String("str_rep"))
    if r_old >= 0 and doc.kind[r_old] != JSON_STRING:
        raise Error("tokenizer: Metaspace str_rep is not a string")
    # add_prefix_space false is "never", and refused beside any other scheme, the default "always" included
    # (tokenizers 0.22.2 pre_tokenizers/metaspace.rs, the reader's `if let Some(false) = helper.add_prefix_space`)
    if not _flag(doc, node, String("add_prefix_space"), True):
        if scheme != METASPACE_NEVER:
            raise Error("tokenizer: Metaspace add_prefix_space false does not match declared prepend_scheme")
        scheme = METASPACE_NEVER
    return Metaspace(replacement^, scheme, _flag(doc, node, String("split"), True))


@always_inline
def _at(data: Span[UInt8, _], p: Int, mark: Span[UInt8, _]) -> Bool:
    """Whether the bytes `mark` stand at `p`."""
    if p + len(mark) > len(data):
        return False
    for k in range(len(mark)):  # small-loop(the bytes of one character)
        if data[p + k] != mark[k]:
            return False
    return True


def metaspace_lead(step: Metaspace, segment: Span[UInt8, _], lead: Int, written: Int) -> Int:
    """The lead (tokenizer/step_types.mojo THE LEAD) of the segment's rewritten bytes, `written` of them as
    `metaspace_apply` wrote them into an empty text. Every space became the replacement, which takes the space's
    span (normalizer.rs `replace`: the content takes its match's last character's span); a prepended replacement
    takes the first character's span (`prepend`), in the lead when that character is. So the lead is the rewritten
    length of the lead's bytes, plus the prepended replacement. 0 costs one compare."""
    if lead <= 0 or len(segment) == 0:
        return 0
    var wide = len(step.replacement) - 1
    var spaces = 0
    var spaces_in_lead = 0
    for p in range(len(segment)):  # small-loop(the bytes of one segment: the spaces)
        if segment[p] == 32:
            spaces += 1
            if p < lead:
                spaces_in_lead += 1
    var prepended = written - (len(segment) + wide * spaces)
    return prepended + lead + wide * spaces_in_lead


def metaspace_apply(
    step: Metaspace, segment: Span[UInt8, _], at_start: Bool, mut text: List[UInt8], mut starts: List[Int]
):
    """Append the segment's rewritten bytes to `text`, and to `starts` the
    offset in `text` of each of its pieces (a piece ends where the next one
    starts; the last at `len(text)`). `at_start`: the segment's first byte
    comes from offset 0 of the original text, its lead is above 0 (read by
    "first" only: the reference's `offsets_original().0 == 0`)."""
    var n = len(segment)
    if n == 0:
        return
    var mark = Span(step.replacement)
    starts.append(len(text))
    var leads = segment[0] == 32 or _at(segment, 0, mark)
    if not leads and (
        step.prepend_scheme == METASPACE_ALWAYS or (step.prepend_scheme == METASPACE_FIRST and at_start)
    ):
        text.extend(mark)
    var p = 0
    while p < n:  # small-loop(the bytes of one segment: one pass)
        var wide = 0
        if segment[p] == 32:
            wide = 1
        elif _at(segment, p, mark):
            wide = len(mark)
        if wide == 0:
            text.append(segment[p])
            p += 1
            continue
        if step.split and p > 0:
            starts.append(len(text))
        text.extend(mark)
        p += wide


def metaspace_decode_token(step: Metaspace, token: Span[UInt8, _], first: Bool, mut text: List[UInt8]):
    """One token of the decoder chain appended to `text`; `first`: it is the
    chain's first token."""
    var mark = Span(step.replacement)
    var drop = first and step.prepend_scheme != METASPACE_NEVER
    var p = 0
    while p < len(token):  # small-loop(the bytes of one token)
        if _at(token, p, mark):
            if not drop:
                text.append(32)
            p += len(mark)
        else:
            text.append(token[p])
            p += 1


def metaspace_decode(
    step: Metaspace, tokens: Span[UInt8, _], bounds: List[Int], mut text: List[UInt8], mut text_bounds: List[Int]
):
    """The whole decoder step: the chain's tokens are `tokens[bounds[k] :
    bounds[k + 1]]`; their texts are appended to `text` with the same number
    of tokens, `text_bounds` one entry longer than the tokens (a chain of no
    tokens gives one entry)."""
    text_bounds.append(len(text))
    for k in range(len(bounds) - 1):  # small-loop(the tokens of one decode)
        metaspace_decode_token(step, tokens[bounds[k] : bounds[k + 1]], k == 0, text)
        text_bounds.append(len(text))
