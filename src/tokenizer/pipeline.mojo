# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The tokenizer pipeline: a tokenizer.json's steps, run in the file's order.

  encode   added tokens that match the raw text -> per section between them:
           normalizer steps -> added tokens that match normalized text ->
           pre-tokenizer steps -> the model, piece by piece -> post-processor
  decode   the ids' spellings -> decoder steps -> joined

Every step is one general body (tokenizer/step_types.mojo says the forms);
this module only composes them, so any step follows any other. The kinds and
the module that implements each: src/tokenizer/README.md.

Cores: the pieces are independent, so the model runs over them on every core
(`pipeline_ids`), each worker its own contiguous pieces; the ids are joined in
the pieces' order, so they do not depend on the worker count. The normalizer
and the first pre-tokenizer step read each section whole, one linear pass
each; every later pre-tokenizer step reads one piece at a time, so a long
text's pieces are shared among the cores there too (`_pre_run`).
On a GPU library the text cleaning (`pipeline_sections`: the normalizer and
the added tokens) runs on the host's cores, as the byte-level form's NFC does;
the steps after it run on the device where they have GPU bodies, chosen by the
steps' properties: the byte-level form (tokenizer/gpu/vocab_gpu.mojo,
transformer/hf_tokenizer_core.mojo `_byte_level_form`) and the WordPiece form
(tokenizer/wordpiece_route.mojo). Any other composition runs here, on the
host's cores.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_workers
from core.sha256 import sha256_hex
from tokenizer.added_tokens import AddedTokens
from tokenizer.bpe_model import bpe_model_append, BpeScratch
from tokenizer.decode_steps import (
    decode_byte_level, decode_byte_level_bytes, decode_bpe, decode_byte_fallback, decode_ctc, decode_fuse,
    decode_metaspace, decode_replace, decode_strip,
)
from tokenizer.impl.unicode_steps import StepTables, char_at, char_before
from tokenizer.vocab import added_white_space
from tokenizer.metaspace import METASPACE_FIRST
from tokenizer.normalize_steps import (
    normalize_byte_level, normalize_form_step, normalize_lowercase, normalize_prepend, normalize_replace,
    normalize_strip, step_matches,
)
from tokenizer.pre_steps import (
    pre_byte_level, pre_delimiter, pre_digits, pre_fixed_length, pre_metaspace, pre_scripts, pre_split,
)
from tokenizer.post_process import PostProcessor
from tokenizer.step_types import *
from tokenizer.token_model import TokenModel, MODEL_BPE, MODEL_WORDPIECE, MODEL_UNIGRAM, MODEL_WORDLEVEL
from tokenizer.nmt_accents import nmt_apply, strip_accents_apply
from tokenizer.precompiled import precompiled_apply
from tokenizer.unigram import UnigramScratch, unigram_encode_piece
from tokenizer.wordlevel import wordlevel_append
from tokenizer.text_normalize import bert_normalize
from tokenizer.split_pretokenize import bert_pre_tokenize, whitespace_pre, whitespace_split_pre, punctuation_pre
from tokenizer.wordpiece import wordpiece_append
from tokenizer.wordpiece_decoder import wordpiece_decode

comptime PIPELINE_SPLIT_BYTES = 16384
"""Below this many bytes of pieces the model runs on one worker: starting the
workers costs about what merging a few thousand characters does."""


struct Pipeline(Movable):
    var normalizer: List[TextStep]
    var pre: List[TextStep]
    var model: TokenModel
    var decoder: List[TextStep]
    var has_decoder: Bool
    """False: the file's decoder is null, and decode joins the spellings with
    spaces."""
    var added: AddedTokens
    var tables: StepTables
    var post: PostProcessor
    var settings: List[UInt8]
    """The file's steps and model options as text (the fingerprint)."""
    var lead_needed: Bool
    """A pre-tokenizer step is Metaspace with prepend_scheme "first", the one reader of a piece's lead
    (step_types.mojo THE LEAD): only then do the sections count it (`pipeline_close_added`, once per load)."""

    def __init__(out self, var model: TokenModel):
        self.normalizer = List[TextStep]()
        self.pre = List[TextStep]()
        self.model = model^
        self.decoder = List[TextStep]()
        self.has_decoder = False
        self.added = AddedTokens()
        self.tables = StepTables()
        self.post = PostProcessor()
        self.settings = List[UInt8]()
        self.lead_needed = False


# ---------------------------------------------------------------- the dispatch


def normalizer_apply(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises:
    """One normalizer step (step_types.mojo, the normalizer form)."""
    var k = step.kind
    if k == NORM_NFC or k == NORM_NFD or k == NORM_NFKC or k == NORM_NFKD:
        normalize_form_step(step, tables, text, dst)
    elif k == NORM_LOWERCASE:
        normalize_lowercase(step, tables, text, dst)
    elif k == NORM_STRIP:
        normalize_strip(step, tables, text, dst)
    elif k == NORM_PREPEND:
        normalize_prepend(step, tables, text, dst)
    elif k == NORM_REPLACE:
        normalize_replace(step, tables, text, dst)
    elif k == NORM_BYTE_LEVEL:
        normalize_byte_level(step, tables, text, dst)
    elif k == NORM_BERT:
        bert_normalize(step, tables, text, dst)
    elif k == NORM_STRIP_ACCENTS:
        strip_accents_apply(step.marks, text, dst)
    elif k == NORM_NMT:
        nmt_apply(text, dst)
    elif k == NORM_PRECOMPILED:
        precompiled_apply(step.precompiled.value(), text, dst)
    else:
        raise Error("tokenizer: unknown normalizer step " + String(k))


def pre_apply(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    """One pre-tokenizer step over one piece."""
    var k = step.kind
    if k == PRE_BYTE_LEVEL:
        pre_byte_level(step, tables, piece, lead, dst)
    elif k == PRE_SPLIT:
        pre_split(step, tables, piece, lead, dst)
    elif k == PRE_DIGITS:
        pre_digits(step, tables, piece, lead, dst)
    elif k == PRE_DELIMITER:
        pre_delimiter(step, tables, piece, lead, dst)
    elif k == PRE_METASPACE:
        pre_metaspace(step, tables, piece, lead, dst)
    elif k == PRE_SCRIPTS:
        pre_scripts(step, tables, piece, lead, dst)
    elif k == PRE_FIXED_LENGTH:
        pre_fixed_length(step, tables, piece, lead, dst)
    elif k == PRE_BERT:
        bert_pre_tokenize(step, tables, piece, lead, dst)
    elif k == PRE_WHITESPACE:
        whitespace_pre(step, tables, piece, lead, dst)
    elif k == PRE_WHITESPACE_SPLIT:
        whitespace_split_pre(step, tables, piece, lead, dst)
    elif k == PRE_PUNCTUATION:
        punctuation_pre(step, tables, piece, lead, dst)
    else:
        raise Error("tokenizer: unknown pre_tokenizer step " + String(k))


def decoder_apply(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    """One decoder step over the chain's token texts."""
    var k = step.kind
    if k == DEC_BYTE_LEVEL:
        decode_byte_level(step, tokens, dst)
    elif k == DEC_REPLACE:
        decode_replace(step, tokens, dst)
    elif k == DEC_BYTE_FALLBACK:
        decode_byte_fallback(step, tokens, dst)
    elif k == DEC_FUSE:
        decode_fuse(step, tokens, dst)
    elif k == DEC_STRIP:
        decode_strip(step, tokens, dst)
    elif k == DEC_METASPACE:
        decode_metaspace(step, tokens, dst)
    elif k == DEC_BPE:
        decode_bpe(step, tokens, dst)
    elif k == DEC_CTC:
        decode_ctc(step, tokens, dst)
    elif k == DEC_WORDPIECE:
        wordpiece_decode(step, tokens, dst)
    else:
        raise Error("tokenizer: unknown decoder step " + String(k))


def model_append(
    m: TokenModel, piece: Span[UInt8, _], mut scratch: BpeScratch, mut search: UnigramScratch, mut ids: List[Int]
) raises:
    """The model over one piece: its ids appended to `ids`."""
    if m.kind == MODEL_BPE:
        bpe_model_append(m, piece, scratch, ids)
    elif m.kind == MODEL_WORDLEVEL:
        wordlevel_append(m, piece, ids)
    elif m.kind == MODEL_WORDPIECE:
        wordpiece_append(m, piece, ids)
    elif m.kind == MODEL_UNIGRAM:
        unigram_encode_piece(m.unigram.value(), piece, search, ids)
    else:
        raise Error("tokenizer: unknown model " + String(m.kind))


def pipeline_close_added(mut p: Pipeline) raises:
    """The added tokens ready to be looked for: those marked normalized by
    their normalized contents, in normalized text; special ones first, so that
    of two equal contents the special one holds. Once per load."""
    for turn in range(2):  # small-loop(the special tokens, then the others)
        for a in range(p.added.count()):  # small-loop(the added tokens, at load)
            if p.added.special[a] != (turn == 0):
                continue
            if p.added.single_word[a]:
                p.tables.need_characters()
            var at = p.added.offset[a]
            var content = List[UInt8](Span(p.added.arena)[at : at + p.added.length[a]])
            if not p.added.normalized[a]:
                p.added.raw.add(Span(content), a)
                continue
            for s in range(len(p.normalizer)):  # small-loop(the normalizer steps)
                var rewritten = List[UInt8]()
                normalizer_apply(p.normalizer[s], p.tables, Span(content), rewritten)
                content = rewritten^
            p.added.after.add(Span(content), a)
    # the one reader of a piece's lead (step_types.mojo THE LEAD): without it every piece carries 0
    for s in range(len(p.pre)):  # small-loop(the pre-tokenizer steps, at load)
        if p.pre[s].kind == PRE_METASPACE and p.pre[s].metaspace.value().prepend_scheme == METASPACE_FIRST:
            p.lead_needed = True


# ---------------------------------------------------------------- encode


def pipeline_pieces(p: Pipeline, text: List[UInt8], is_text: Bool, allow_special: Bool) raises -> Pieces:
    """The text's pieces after every step before the model: what the model
    reads. `is_text` False (encode_bytes): the bytes need not be UTF-8, so the
    normalization forms run over their well-formed stretches
    (`form_over_valid_runs`); every other step reads any bytes."""
    return _pre_run(p, pipeline_sections(p, text, is_text, allow_special))


def pipeline_sections(p: Pipeline, text: List[UInt8], is_text: Bool, allow_special: Bool) raises -> Pieces:
    """The text normalized, between the added tokens (the raw ones, then
    those matched in normalized text): what the pre-tokenizer reads."""
    var raw = Pieces()
    # the original text's lead is its first character (step_types.mojo THE LEAD); 0 when no step reads it
    var lead = char_at(Span(text), 0)[1] if p.lead_needed and len(text) > 0 else 0
    p.added.split(Span(text), True, lead, allow_special, p.tables, raw)
    var pieces = Pieces()
    for k in range(raw.count()):  # small-loop(the sections between the added tokens)
        if raw.fixed[k] >= 0:
            pieces.add_fixed(raw.fixed[k])
            continue
        var section = List[UInt8](Span(raw.text)[raw.starts[k] : raw.end(k)])
        var section_lead = raw.lead[k]
        for s in range(len(p.normalizer)):  # small-loop(the normalizer's steps)
            var rewritten = List[UInt8](capacity=len(section) + 8)
            if not is_text and p.normalizer[s].kind <= NORM_NFKD:
                form_over_valid_runs(p.normalizer[s], p.tables, Span(section), rewritten)
            else:
                normalizer_apply(p.normalizer[s], p.tables, Span(section), rewritten)
            if section_lead > 0:
                section_lead = normalizer_lead(p.normalizer[s], p.tables, Span(section), section_lead, Span(rewritten))
            section = rewritten^
        p.added.split(Span(section), False, section_lead, allow_special, p.tables, pieces)
    return pieces^


def _lead_form_stop(tables: StepTables, text: Span[UInt8, _], lead: Int) -> Int:
    """The lead held over the characters after it that a normalization form joins to it (canonical combining class
    above 0: a mark composes into, or reorders behind, the lead's last character)."""
    var stop = lead
    while stop < len(text):  # small-loop(the marks after the lead: a few characters)
        var s = char_at(text, stop)
        if s[0] < 0 or tables.forms.ccc.get(s[0], 0) == 0:
            break
        stop += s[1]
    return stop


def normalizer_lead(
    step: TextStep, tables: StepTables, text: Span[UInt8, _], lead: Int, output: Span[UInt8, _]
) raises -> Int:
    """The lead (step_types.mojo THE LEAD) of a normalizer step's `output` from the lead of its input
    `text`: the length of the output's prefix whose spans start at offset 0 of the original, by the reference's
    transforms (tokenizer/normalizer.rs `transform_range`, `replace`, `prepend`, `lrstrip`). Only a file with a
    Metaspace step of scheme "first" asks (Pipeline.lead_needed), and only for a section whose lead is above 0.

      Prepend       the content takes the first character's span: lead + the content's length
      Strip         kept characters keep their spans: lead less the white space taken from the start
      Replace       text between matches keeps its spans; a match's content takes the span of the match's last
                    character (an empty match: the character before it, the start at 0): the output walked to the
                    first byte whose span is past the lead
      forms         a character's output takes its span, and a mark a form joins to the character before it goes
                    with it: the form of the lead and the marks after it (`_lead_form_stop`)
      every other   one character in, its replacement out (Lowercase, ByteLevel, StripAccents, Nmt, Precompiled,
                    BertNormalizer: a kept, replacing or inserted character takes the span of the character it
                    stands on or follows): the step over the lead's bytes
      Precompiled   as every other, but a first character it maps to nothing removes nothing at the start
                    (normalizers/precompiled.rs `replace` folds a removal into the transform BEFORE it, and there
                    is none): the next output character stands on the first input character, so the lead is at
                    least the first output character"""
    var k = step.kind
    var n = len(text)
    var held = min(lead, n)
    var written = len(output)
    if k == NORM_PREPEND:
        return min(written, held + len(step.content)) if n > 0 else 0
    if k == NORM_STRIP:
        var removed = 0
        if step.flag_a:
            while removed < n:  # small-loop(the white space at one text's start)
                var s = char_at(text, removed)
                if not added_white_space(s[0]):
                    break
                removed += s[1]
        return min(written, max(0, held - removed))
    if k == NORM_REPLACE:
        var found = List[Int]()
        step_matches(step, text, found)
        var at = 0
        var last = 0
        for m in range(0, len(found), 2):  # small-loop(one text's matches, up to the lead's end)
            var s = found[m]
            var e = found[m + 1]
            if held <= s:
                return min(written, at + (held - last))
            at += s - last
            var anchor = (e - char_before(text, e)[1]) if e > s else s - 1
            if anchor >= held:
                return min(written, at)
            at += len(step.content)
            last = e
        return min(written, at + max(0, held - last))
    var part = List[UInt8](capacity=2 * held + 8)
    if k == NORM_NFC or k == NORM_NFD or k == NORM_NFKC or k == NORM_NFKD:
        # (over well-formed stretches: encode_bytes' sections may hold a stray byte; valid UTF-8 is one stretch)
        form_over_valid_runs(step, tables, text[0 : _lead_form_stop(tables, text, held)], part)
    else:
        normalizer_apply(step, tables, text[0:held], part)
    if k == NORM_PRECOMPILED and len(part) == 0 and written > 0:
        return char_at(output, 0)[1]
    return min(written, len(part))


def form_over_valid_runs(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises:
    """A normalization form (NFC, NFD, NFKC, NFKD) over bytes that need not be UTF-8 (encode_bytes), appended to
    `dst`: each stretch of well-formed characters normalized as the text it is, and each byte that starts no
    well-formed sequence kept as it stands between them, a character of its own that nothing composes with (a mark
    after it stays a mark). Valid UTF-8 is one stretch, so encode_bytes of a text's bytes is encode of the text."""
    var run = 0
    var i = 0
    while i <= len(text):  # small-loop(one section's characters: one pass)
        var bad = False
        var width = 1
        if i < len(text):
            var s = char_at(text, i)
            bad = s[0] < 0
            width = s[1]
        if i == len(text) or bad:
            if i > run:
                var part = List[UInt8]()
                normalizer_apply(step, tables, text[run:i], part)
                dst.extend(Span(part))
            if bad:
                dst.append(text[i])
            run = i + 1
        i += width


def _pre_run(p: Pipeline, var pieces: Pieces) raises -> Pieces:
    """The pre-tokenizer's steps over the pieces, each step over what the one before it left. The first step reads
    each section whole (where it cuts depends on all of it: serial by nature, one linear pass); every later step
    reads one piece at a time, so a long text's pieces after the first step are shared among the host's cores in
    contiguous runs, each worker taking every later step over its own, and joined in order (the same pieces
    whatever the worker count)."""
    if len(p.pre) == 0:
        return pieces^
    pieces = _steps_over(p, pieces^, 0, 1)
    if len(p.pre) == 1:
        return pieces^
    var n = pieces.count()
    var total = len(pieces.text)
    var tasks = min(min(host_predict_workers(), n), total // (PIPELINE_SPLIT_BYTES // 2))
    if total < PIPELINE_SPLIT_BYTES or tasks < 2:
        return _steps_over(p, pieces^, 1, len(p.pre))
    var first = List[Int](capacity=tasks + 1)
    var at = 0
    for t in range(tasks):  # small-loop(the workers)
        while at < n and pieces.starts[at] < t * (total // tasks):  # small-loop(the pieces, once over all workers)
            at += 1
        first.append(at)
    first[0] = 0
    first.append(n)
    var parts = List[Pieces](capacity=tasks)
    var errors = List[String](capacity=tasks)
    for _ in range(tasks):  # small-loop(the workers)
        parts.append(Pieces())
        errors.append(String())
    var pipe_at = UnsafePointer(to=p)
    var pieces_at = UnsafePointer(to=pieces)
    var first_at = first.unsafe_ptr()
    var parts_at = Int(parts.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def _part(t: Int) {imm pipe_at, imm pieces_at, imm first_at, imm parts_at, imm errors_at}:
        try:
            var mine = MutPointer[Pieces, MutUntrackedOrigin](unsafe_from_address=parts_at) + t
            var own = Pieces()
            for k in range(first_at[t], first_at[t + 1]):  # small-loop(one worker's pieces: the copy)
                _copy_piece(pieces_at[], k, own)
            mine[] = _steps_over(pipe_at[], own^, 1, len(pipe_at[].pre))
        except error:
            var mine = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at) + t
            mine[] = String(error)

    host_parallelize(_part, tasks)
    for t in range(tasks):  # small-loop(the workers)
        if errors[t].byte_length() > 0:
            raise Error(errors[t])
    var joined = Pieces()
    joined.text.reserve(total)
    for t in range(tasks):  # small-loop(the workers: one join)
        for k in range(parts[t].count()):  # small-loop(one worker's pieces)
            _copy_piece(parts[t], k, joined)
    _ = len(first)
    _ = len(parts)
    _ = pieces.count()
    return joined^


def _copy_piece(src: Pieces, k: Int, mut dst: Pieces):
    """Piece `k` of `src` appended to `dst`, an added token's as one."""
    if src.fixed[k] >= 0:
        dst.add_fixed(src.fixed[k])
    else:
        dst.add(Span(src.text)[src.starts[k] : src.end(k)], src.lead[k])


def _steps_over(p: Pipeline, var pieces: Pieces, lo: Int, hi: Int) raises -> Pieces:
    """The pre-tokenizer's steps lo .. hi - 1 over the pieces, each step one pass over what the one before left."""
    for s in range(lo, hi):  # small-loop(the pre-tokenizer's steps)
        var cut = Pieces()
        cut.text.reserve(len(pieces.text))
        for k in range(pieces.count()):  # small-loop(the pieces of one text: one pass a step)
            if pieces.fixed[k] >= 0:
                cut.add_fixed(pieces.fixed[k])
            else:
                pre_apply(
                    p.pre[s], p.tables, Span(pieces.text)[pieces.starts[k] : pieces.end(k)], pieces.lead[k], cut
                )
        pieces = cut^
    return pieces^


def _model_run(m: TokenModel, pieces: Pieces, lo: Int, hi: Int, mut ids: List[Int]) raises:
    """The ids of the pieces [lo, hi)."""
    var scratch = BpeScratch()
    var search = UnigramScratch()
    for k in range(lo, hi):  # small-loop(one worker's pieces)
        if pieces.fixed[k] >= 0:
            ids.append(pieces.fixed[k])
        else:
            model_append(m, Span(pieces.text)[pieces.starts[k] : pieces.end(k)], scratch, search, ids)


def pipeline_ids(m: TokenModel, pieces: Pieces) raises -> List[Int]:
    """Every piece's ids in order, the pieces shared among the host's cores by
    their bytes."""
    var n = pieces.count()
    var total = len(pieces.text)
    var ids = List[Int]()
    var tasks = min(min(host_predict_workers(), n), total // (PIPELINE_SPLIT_BYTES // 2))
    if total < PIPELINE_SPLIT_BYTES or tasks < 2:
        _model_run(m, pieces, 0, n, ids)
        return ids^
    # the first piece of each worker: the one starting at or after its share of the bytes
    var first = List[Int](capacity=tasks + 1)
    var at = 0
    for t in range(tasks):  # small-loop(the workers)
        while at < n and pieces.starts[at] < t * (total // tasks):  # small-loop(the pieces, once over all workers)
            at += 1
        first.append(at)
    first[0] = 0
    first.append(n)
    var parts = List[List[Int]](capacity=tasks)
    var errors = List[String](capacity=tasks)
    for _ in range(tasks):  # small-loop(the workers)
        parts.append(List[Int]())
        errors.append(String())
    var model_at = UnsafePointer(to=m)
    var pieces_at = UnsafePointer(to=pieces)
    var first_at = first.unsafe_ptr()
    var parts_at = Int(parts.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def _part(t: Int) {imm model_at, imm pieces_at, imm first_at, imm parts_at, imm errors_at}:
        try:
            var mine = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=parts_at) + t
            _model_run(model_at[], pieces_at[], first_at[t], first_at[t + 1], mine[])
        except error:
            var mine = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at) + t
            mine[] = String(error)

    host_parallelize(_part, tasks)
    for t in range(tasks):  # small-loop(the workers)
        if errors[t].byte_length() > 0:
            raise Error(errors[t])
    for t in range(tasks):  # small-loop(the workers: one join)
        ids.extend(Span(parts[t]))
    _ = len(first)
    _ = len(parts)
    return ids^


def pipeline_pretokenize(p: Pipeline, data: List[UInt8], mut offsets: List[Int]) raises -> List[UInt8]:
    """The pre-tokenizer alone over `data` (no normalizer, no added token): its
    pieces back to back and their m + 1 offsets. When its last step is the byte
    alphabet the pieces are read back as the bytes they spell."""
    var whole = Pieces()
    whole.add(Span(data), char_at(Span(data), 0)[1] if p.lead_needed and len(data) > 0 else 0)
    var pieces = _pre_run(p, whole^)
    var n = len(p.pre)
    var spelled = n > 0 and p.pre[n - 1].kind == PRE_BYTE_LEVEL
    var text = List[UInt8](capacity=len(pieces.text))
    offsets.append(0)
    for k in range(pieces.count()):  # small-loop(the pieces of one text)
        var one = TokenTexts()
        one.add(Span(pieces.text)[pieces.starts[k] : pieces.end(k)])
        if spelled:
            var bytes = decode_byte_level_bytes(one)
            text.extend(Span(bytes))
        else:
            text.extend(Span(one.text))
        offsets.append(len(text))
    return text^


def pipeline_encode(p: Pipeline, text: List[UInt8], is_text: Bool, allow_special: Bool) raises -> List[Int]:
    """The text's ids, without the post-processor's special tokens."""
    return pipeline_ids(p.model, pipeline_pieces(p, text, is_text, allow_special))


# ---------------------------------------------------------------- decode


def pipeline_tokens(p: Pipeline, ids: List[Int], skip_special: Bool) raises -> TokenTexts:
    """The ids' spellings: an added token's content first, then the model's;
    an id with neither renders nothing; a negative id is refused."""
    var tokens = TokenTexts()
    for k in range(len(ids)):  # small-loop(the ids of one decode)
        var id = ids[k]
        if id < 0:
            raise Error("ValueError: id " + String(id) + " at position " + String(k) + " is negative")
        var a = p.added.of_id(id)
        if a >= 0:
            if not (skip_special and p.added.special[a]):
                var at = p.added.offset[a]
                tokens.add(Span(p.added.arena)[at : at + p.added.length[a]])
            continue
        var e = p.model.vocab.entry(id)
        if e >= 0:
            var at = p.model.vocab.offset[e]
            tokens.add(Span(p.model.vocab.arena)[at : at + p.model.vocab.length[e]])
    return tokens^


def pipeline_decode(p: Pipeline, ids: List[Int], skip_special: Bool = False) raises -> List[UInt8]:
    """The ids' text. A final ByteLevel step's bytes are answered as they
    are (decode_bytes); its caller reads them as UTF-8."""
    var tokens = pipeline_tokens(p, ids, skip_special)
    if not p.has_decoder:
        var joined = List[UInt8](capacity=len(tokens.text) + tokens.count())
        for k in range(tokens.count()):  # small-loop(the tokens of one decode)
            if k > 0:
                joined.append(32)
            joined.extend(Span(tokens.text)[tokens.bounds[k] : tokens.bounds[k + 1]])
        return joined^
    var n = len(p.decoder)
    for s in range(n):  # small-loop(the decoder's steps)
        if s == n - 1 and p.decoder[s].kind == DEC_BYTE_LEVEL:
            return decode_byte_level_bytes(tokens)
        var rewritten = TokenTexts()
        decoder_apply(p.decoder[s], tokens, rewritten)
        tokens = rewritten^
    return tokens.text.copy()


def pipeline_fingerprint(p: Pipeline, tail: Span[UInt8, _]) -> String:
    """SHA-256 hex of what decides the ids and the text: the file's steps and
    model options, every vocabulary entry with its id (and a Unigram's score),
    the merges in order, then `tail` (the ids the post-processor puts around a
    text, the Unicode version)."""
    var stream = p.settings.copy()
    for e in range(p.model.vocab.count()):  # driver-loop: over vocabulary entries, once per fingerprint
        var at = p.model.vocab.offset[e]
        var n = p.model.vocab.length[e]
        var head = String(p.model.vocab.ids[e]) + ":" + String(n) + ":"
        stream.extend(head.as_bytes())
        stream.extend(Span(p.model.vocab.arena)[at : at + n])
    if p.model.unigram:
        ref scores = p.model.unigram.value().score
        for e in range(len(scores)):  # driver-loop: over vocabulary entries, once per fingerprint
            var word = String(scores[e]) + ";"
            stream.extend(word.as_bytes())
    # the merge of each position, whatever place the hash gave it
    var listed = List[Int](length=len(p.model.merge_key), fill=-1)
    for slot in range(len(p.model.merge_key)):  # driver-loop: over the merge table, once per fingerprint
        if p.model.merge_key[slot] >= 0:
            listed[p.model.merge_value[slot] >> 31] = slot
    for rank in range(len(listed)):  # driver-loop: over the merges, once per fingerprint
        if listed[rank] >= 0:
            var word = String(p.model.merge_key[listed[rank]]) + "," + String(p.model.merge_value[listed[rank]]) + ";"
            stream.extend(word.as_bytes())
    stream.extend(tail)
    return sha256_hex(stream)
