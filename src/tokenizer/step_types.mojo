# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The values the tokenizer pipeline's steps pass to each other.

A tokenizer.json is a pipeline: normalizer steps, the added-token split,
pre-tokenizer steps, a model, a post-processor, decoder steps. Every step is
one `TextStep` (its kind and the options the format gives that kind); a
`Sequence` of the format is the list of its steps. The bodies:

  normalizer      def x(step, tables, text: Span[UInt8, _], mut dst: List[UInt8]) raises
                  the rewritten text appended to `dst` (empty on entry)
  pre-tokenizer   def x(step, tables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises
                  the pieces of one piece, in order, each with `dst.add`
                  (which drops an empty one) and its own lead

THE LEAD (what Metaspace's prepend_scheme "first" reads). The reference keeps, for every byte of the normalized
text, the span of the original text it comes from (NormalizedString alignments, tokenizer/normalizer.rs); a piece is
"first" when the span of its first byte starts at offset 0 of the original (`offsets_original().0 == 0`, which a
slice's `original_shift` gives: tokenizer/normalizer.rs `slice`). Every transform keeps those starts in text order
(`transform_range`: a kept or replacing character takes the span of the input character it stands on, an inserted
one the span of the character before it, or (0, 0) at the very start; `replace` gives the content the span of the
match's last character), so the bytes whose span starts at 0 are a PREFIX of the text. One count per piece is
therefore the whole information: `lead`, the length of that prefix in bytes (0: none). A piece is first exactly when
its lead is above 0; a piece cut at byte b of a piece with lead L has lead max(0, L - b); a rewriting step maps L
(tokenizer/pipeline.mojo `normalizer_lead`, pre_steps.mojo `pre_byte_level` / `pre_metaspace`). The pipeline counts
it only for a file with a Metaspace step of scheme "first" (Pipeline.lead_needed); every other file carries 0.
  decoder         def x(step, tokens: TokenTexts, mut dst: TokenTexts) raises
                  the new list of token texts, each with `dst.add`

Text is UTF-8 bytes throughout; `char_at` reads one character, and a byte
that starts no well-formed sequence is a character of its own with value -1.
The dispatch is tokenizer/pipeline.mojo, the reader tokenizer/pipeline_json.mojo.
"""
from tokenizer.impl.regex import Regex
from tokenizer.metaspace import Metaspace
from tokenizer.precompiled import Precompiled

# normalizer steps
comptime NORM_NFC = 1
comptime NORM_NFD = 2
comptime NORM_NFKC = 3
comptime NORM_NFKD = 4
comptime NORM_LOWERCASE = 5
comptime NORM_STRIP = 6            # flag_a strip_left, flag_b strip_right
comptime NORM_PREPEND = 7          # content
comptime NORM_REPLACE = 8          # pattern (text or regex), content
comptime NORM_BYTE_LEVEL = 9
comptime NORM_BERT = 10            # flag_a clean_text, flag_b handle_chinese_chars, flag_c lowercase, number strip_accents (-1 null, 0, 1)
comptime NORM_STRIP_ACCENTS = 11   # marks
comptime NORM_NMT = 12
comptime NORM_PRECOMPILED = 13     # precompiled
# pre-tokenizer steps
comptime PRE_BYTE_LEVEL = 30       # flag_a add_prefix_space, flag_b use_regex
comptime PRE_SPLIT = 31            # pattern (text or regex), behavior, flag_a invert
comptime PRE_DIGITS = 32           # flag_a individual_digits
comptime PRE_DELIMITER = 33        # text: the delimiter's bytes
comptime PRE_METASPACE = 34        # metaspace
comptime PRE_SCRIPTS = 35
comptime PRE_FIXED_LENGTH = 36     # number: characters a piece
comptime PRE_BERT = 37
comptime PRE_WHITESPACE = 38
comptime PRE_WHITESPACE_SPLIT = 39
comptime PRE_PUNCTUATION = 40      # behavior
# decoder steps
comptime DEC_BYTE_LEVEL = 60
comptime DEC_REPLACE = 61          # pattern (text or regex), content
comptime DEC_BYTE_FALLBACK = 62
comptime DEC_FUSE = 63
comptime DEC_STRIP = 64            # text: the character's bytes, number start, number_b stop
comptime DEC_METASPACE = 65        # metaspace
comptime DEC_BPE = 66              # text: the suffix
comptime DEC_CTC = 67              # text pad_token, content word_delimiter_token, flag_a cleanup
comptime DEC_WORDPIECE = 68        # text: the prefix, flag_a cleanup

# a split's behavior
comptime SPLIT_REMOVED = 0
comptime SPLIT_ISOLATED = 1
comptime SPLIT_MERGED_WITH_PREVIOUS = 2
comptime SPLIT_MERGED_WITH_NEXT = 3
comptime SPLIT_CONTIGUOUS = 4


struct TextStep(Copyable, Movable):
    """One step: its kind and its options (which fields a kind reads is said
    beside its constant)."""

    var kind: Int
    var flag_a: Bool
    var flag_b: Bool
    var flag_c: Bool
    var number: Int
    var number_b: Int
    var behavior: Int
    var text: List[UInt8]
    var content: List[UInt8]
    var marks: List[Int]
    """StripAccents: the marks' range table."""
    var precompiled: Optional[Precompiled]
    var regex: Optional[Regex]
    """A pattern step's compiled Regex; absent, the pattern is `text`."""
    var metaspace: Optional[Metaspace]

    def __init__(out self, kind: Int):
        self.kind = kind
        self.flag_a = False
        self.flag_b = False
        self.flag_c = False
        self.number = 0
        self.number_b = 0
        self.behavior = SPLIT_ISOLATED
        self.text = List[UInt8]()
        self.content = List[UInt8]()
        self.marks = List[Int]()
        self.precompiled = Optional[Precompiled]()
        self.regex = Optional[Regex]()
        self.metaspace = Optional[Metaspace]()


struct Pieces(Copyable, Movable):
    """The text cut into pieces: piece `k` is `text[starts[k] : end(k)]`. A
    piece that is an added token carries its id (`fixed`, else -1) and no
    later step touches it."""

    var text: List[UInt8]
    var starts: List[Int]
    var fixed: List[Int]
    var lead: List[Int]
    """The piece's first `lead` bytes come from offset 0 of the original text (module note THE LEAD); 0: none."""

    def __init__(out self):
        self.text = List[UInt8]()
        self.starts = List[Int]()
        self.fixed = List[Int]()
        self.lead = List[Int]()

    def count(self) -> Int:
        return len(self.starts)

    def end(self, k: Int) -> Int:
        return self.starts[k + 1] if k + 1 < len(self.starts) else len(self.text)

    def add(mut self, piece: Span[UInt8, _], lead: Int):
        """One more piece with its lead (held to the piece's length; below 0 is 0); an empty one is dropped."""
        if len(piece) == 0:
            return
        self.starts.append(len(self.text))
        self.fixed.append(-1)
        self.lead.append(min(max(lead, 0), len(piece)))
        self.text.extend(piece)

    def add_fixed(mut self, id: Int):
        """An added token's piece (its text is not needed again)."""
        self.starts.append(len(self.text))
        self.fixed.append(id)
        self.lead.append(0)


struct TokenTexts(Movable):
    """A decoder chain's token texts: token `k` is
    `text[bounds[k] : bounds[k + 1]]`."""

    var text: List[UInt8]
    var bounds: List[Int]

    def __init__(out self):
        self.text = List[UInt8]()
        self.bounds = [0]

    def count(self) -> Int:
        return len(self.bounds) - 1

    def add(mut self, token: Span[UInt8, _]):
        self.text.extend(token)
        self.bounds.append(len(self.text))

    def close(mut self):
        """End the token whose bytes were appended to `text` directly."""
        self.bounds.append(len(self.text))
