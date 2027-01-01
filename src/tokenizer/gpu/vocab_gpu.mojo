# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`mojolearn.models.Tokenizer` ENCODE AND DECODE ON THE GPU, EVERY VENDOR: the
`device="gpu"` side of the pretrained-vocabulary tokenizer, the same ids, id for
id, and the same bytes as the host column (`tokenizer/vocab.mojo` `VocabTokenizer.encode` /
`append_decoded`), for the three split patterns with a fast body (tokenizer/impl/pretokenize.mojo
PATTERN_*) and the file's added tokens.

Integer work only (byte compares, the rank table's FNV-1a hash and probe, integer scans, index
gathers): no fold whose order could move a bit, so the host column is unchanged and every vendor
gives the same ids. NFC normalization stays in the door's UNPACK on both sides.

THE TABLE (`VocabGpuTable`) is uploaded ONCE, when a Tokenizer is built with device='gpu': the rank
table (arena, offsets, lengths, hash buckets), the pinned Unicode class tables, the added tokens
(content arena, offsets, lengths, ids, in the host's order: longest first, then by bytes) and the
id -> added-token map. It lives in this image (`alloc`), addressed by the handle word the
Tokenizer keeps (transformer/hf_tokenizer_core.mojo `HfTokenizer.gpu_table`), and is freed when the
Tokenizer is released (`vocab_gpu_free`).

ENCODE (`vocab_gpu_encode_device`):

  added tokens (allow_special and the file has some). The host splits leftmost first, the longer
     content winning a tie in position: from i it takes the first position p >= i where any added
     token matches, the first token (in its order) matching there, encodes [i, p) alone and goes
     on at p + its length. Per byte the first matching token among those starting with that byte
     (`vgpu_special_match_kernel`, the host's first-byte buckets); the host's walk is then the chain
     0, s(0), s(s(0)), ... with s(p) = p + length (+ the whitespace after it with rstrip) where a
     token matches at p and p + 1 elsewhere, which `cut_chain_marks` (tokenizer/gpu/pretokenize_gpu.mojo)
     finds by pointer jumping. A token is CHOSEN where the chain stands on a match; with lstrip its
     piece starts at the whitespace before it that the chain walked. The chosen pieces' starts and
     ends cut the text into segments (an integer scan packs them as segment
     offsets; the tail is filled with n so the segment count stays a bound known on the host);
     a token is a segment of its own.
  pieces. The units of every segment (`gpu_unit_kernel`, bounded by its segment), then for the
     space-led pattern the local start rule (`gpu_start_kernel`) and for the caseless-contraction
     patterns the segment-aware step chain (`cut_caseless_marks`); a chosen token's segment is one piece of flag 2.
  merge. `gpu_merge_kernel` per piece (the host `bpe_append`), a chosen token's piece written as its
     id (`vgpu_special_id_kernel`), then the ids packed by an integer scan. A piece of more than
     PIECE_WALK bytes is merged in parts (bpe_gpu.mojo, ONE LONG WORD IN PARTS).

No thread's work grows with the text. With a token that takes the whitespace beside it (lstrip or
rstrip) a piece may be as long as the text, so whitespace runs and the bytes inside pieces are read
from scans and a page of spaces beside such a token is one step. Without one a piece is its token's
bytes, at most the file's longest added token, and the piece's own thread marks them: such a file
pays for no scan.

DECODE is a gather: per id its byte length (an added token's content wins over a rank with the
same id; an id with no token or past the table is 0 bytes, as Hugging Face's decode skips it; a
negative id records its position, the first by an atomic min, refused after the call in the host's
words), a scan, a per-id copy.

TRANSFERS: the text (or the ids) is uploaded once per call; the result and the state words come
back once, after the last kernel. No host step inside the call touches the data.
"""
from std.atomic import Atomic
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceBuffer, DeviceContext

from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.impl.pretokenize import (
    PATTERN_SPACE_LED, PATTERN_CASELESS_DIGITS3, PATTERN_CASELESS_DIGIT1, DIGITS_NONE, DIGITS_INDIVIDUAL, DIGITS_CONTIGUOUS,
    digits_cut_before,
)
from tokenizer.vocab import (
    VocabTokenizer, SP_SPECIAL, SP_LSTRIP, SP_RSTRIP, added_white_space, first_byte_buckets,
)
from tokenizer.fast.bpe_device import BPE_TPB, S_FAIL, S_LEN, S_TOTAL
from tokenizer.gpu.bpe_gpu import (
    G_BAD, G_NONE, I32P, I64P, U8P, BpeGpuClasses, bpe_gpu_ctx, gpu_unit_kernel, gpu_start_kernel,
    gpu_merge_kernel, gpu_pack_kernel, gpu_state_init_kernel, gpu_cut_runpos_kernel, DECODE_WALK, PIECE_WALK,
    _encode_long_words, _gtid, _blocks, _up8, _up64, _p8, _p32,
    _p64, scan_queued, _decode_cp, _width, _in_ranges,
)
from tokenizer.gpu.pretokenize_gpu import cut_chain_marks, cut_caseless_marks, gpu_cut_pack_kernel


# ------------------------------------------------------------------ the device table

comptime RANK_RULE_IDS = 0          # ranks are ids, the whole pre-token looked up first (a rank file: the ids are the merge order)
comptime RANK_RULE_PAIRS = 1        # the pair rule (tokenizer/impl/ranks.mojo `RankTable.prio`), no whole lookup
comptime RANK_RULE_PAIRS_WHOLE = 2  # the pair rule after the whole lookup (the file's ignore_merges)


struct VocabGpuTable(Movable):
    """A Tokenizer's device-resident tables, uploaded once at construction with device='gpu'."""

    var arena: DeviceBuffer[DType.uint8]
    var toff: DeviceBuffer[DType.int64]
    var tlen: DeviceBuffer[DType.int64]
    var buckets: DeviceBuffer[DType.int64]
    var classes: BpeGpuClasses
    var sp_arena: DeviceBuffer[DType.uint8]
    var sp_off: DeviceBuffer[DType.int64]
    var sp_len: DeviceBuffer[DType.int64]
    var sp_id: DeviceBuffer[DType.int64]
    var sp_special: DeviceBuffer[DType.int64]
    var added_of: DeviceBuffer[DType.int64]
    var sp_first: DeviceBuffer[DType.int64]
    var sp_by_first: DeviceBuffer[DType.int64]
    var tprio: DeviceBuffer[DType.int64]
    var tleft: DeviceBuffer[DType.int64]
    var tpstart: DeviceBuffer[DType.int64]
    var byte_id: DeviceBuffer[DType.int64]
    var missing: Int
    """A byte with no token (the host's `RankTable.missing_bytes`): 0 none, 1 dropped, 2 the unk id per byte, 3 one
    unk id per run (fuse_unk)."""
    var unk: Int
    var rank_rule: Int
    """RANK_RULE_*: ranks are ids (whole pre-token first), or the pair rule with or without the whole lookup."""
    var mask: Int
    var ntok: Int
    var nsp: Int
    var n_always: Int
    var nadded: Int
    """The dense part of the host's `added_of` (ids below it); `nfar` far added ids follow it, ascending, then their
    indices (tokenizer/vocab.mojo `VocabTokenizer.added_of`, lane w464a)."""
    var nfar: Int
    var pattern: Int
    var digits: Int
    var strips: Bool
    """An added token takes the whitespace beside it (lstrip or rstrip)."""
    var longest: Int
    """The bytes of the longest token of the vocabulary, and (`widest`) of the longest one decode writes."""
    var widest: Int
    var joins: DeviceBuffer[DType.int64]
    """`RankTable.wide_joins` of the tokens of more than PIECE_WALK bytes."""
    var njoins: Int
    var wide: List[Int]
    """The ids of those tokens."""

    def __init__(
        out self, ctx: DeviceContext, arena_addr: Int, arena_bytes: Int, off_addr: Int, len_addr: Int,
        ntok: Int, buckets_addr: Int, nbuckets: Int, mask: Int, sp_arena_addr: Int, sp_arena_bytes: Int,
        sp_off_addr: Int, sp_len_addr: Int, sp_id_addr: Int, sp_special_addr: Int, nsp: Int, added_of_addr: Int,
        nadded: Int, pattern: Int, digits: Int, prio_addr: Int, left_addr: Int, rank_rule: Int, pstart_addr: Int,
        nmerges: Int, byte_id_addr: Int, missing: Int, unk: Int, longest: Int, joins_addr: Int, njoins: Int,
        wide_addr: Int, nwide: Int, nfar: Int,
    ) raises:
        self.longest = longest
        self.njoins = njoins
        self.wide = List[Int](capacity=nwide)
        for k in range(nwide):  # small-loop(the tokens of more than PIECE_WALK bytes, once per load)
            self.wide.append(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=wide_addr)[unsafe_offset=k])
        self.joins = ctx.enqueue_create_buffer[DType.int64](max(2 * njoins, 1))
        _up64(ctx, self.joins, joins_addr, 2 * njoins)
        if missing < 0 or missing > 3:
            raise Error("tokenizer (gpu): unknown missing-byte code " + String(missing))
        self.missing = missing
        self.unk = unk
        if rank_rule != RANK_RULE_IDS and rank_rule != RANK_RULE_PAIRS and rank_rule != RANK_RULE_PAIRS_WHOLE:
            raise Error("tokenizer (gpu): unknown rank rule code " + String(rank_rule))
        self.rank_rule = rank_rule
        if pattern != PATTERN_SPACE_LED and pattern != PATTERN_CASELESS_DIGITS3 and pattern != PATTERN_CASELESS_DIGIT1:
            raise Error("tokenizer (gpu): unknown pattern code " + String(pattern))
        if digits != DIGITS_NONE and digits != DIGITS_INDIVIDUAL and digits != DIGITS_CONTIGUOUS:
            raise Error("tokenizer (gpu): unknown digits code " + String(digits))
        if ntok < 1 or nsp < 0 or nadded < 0 or nfar < 0 or nbuckets < 1 or mask < 0:
            raise Error("tokenizer (gpu): invalid vocabulary table sizes")
        self.mask = mask
        self.ntok = ntok
        self.nsp = nsp
        self.nadded = nadded
        self.nfar = nfar
        self.pattern = pattern
        self.digits = digits
        # the added tokens matched in every text, counted once at load (the host's `n_always`), and their
        # first-byte buckets (tokenizer/vocab.mojo `first_byte_buckets`, the host split's same table)
        var flags = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sp_special_addr)
        var h_arena = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=sp_arena_addr)
        var h_off = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sp_off_addr)
        var h_len = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sp_len_addr)
        self.n_always = 0
        self.strips = False
        self.widest = longest
        var firsts = List[Int](capacity=nsp)
        for r in range(nsp):  # small-loop(the added tokens, once per load)
            if (flags[unsafe_offset=r] & SP_SPECIAL) == 0:
                self.n_always += 1
            if (flags[unsafe_offset=r] & (SP_LSTRIP | SP_RSTRIP)) != 0:
                self.strips = True
            self.widest = max(self.widest, h_len[unsafe_offset=r])
            firsts.append(Int(h_arena[unsafe_offset=h_off[unsafe_offset=r]]))
        var h_first = List[Int]()
        var h_by_first = List[Int]()
        first_byte_buckets(firsts, h_first, h_by_first)
        self.classes = BpeGpuClasses(ctx, builtin_unicode_classes())
        self.arena = ctx.enqueue_create_buffer[DType.uint8](max(arena_bytes, 1))
        self.toff = ctx.enqueue_create_buffer[DType.int64](ntok)
        self.tlen = ctx.enqueue_create_buffer[DType.int64](ntok)
        self.buckets = ctx.enqueue_create_buffer[DType.int64](nbuckets)
        self.sp_arena = ctx.enqueue_create_buffer[DType.uint8](max(sp_arena_bytes, 1))
        self.sp_off = ctx.enqueue_create_buffer[DType.int64](max(nsp, 1))
        self.sp_len = ctx.enqueue_create_buffer[DType.int64](max(nsp, 1))
        self.sp_id = ctx.enqueue_create_buffer[DType.int64](max(nsp, 1))
        self.sp_special = ctx.enqueue_create_buffer[DType.int64](max(nsp, 1))
        self.added_of = ctx.enqueue_create_buffer[DType.int64](max(nadded + 2 * nfar, 1))
        # the pair rule's tables (per merge: position, left length; per id: its merges' start), uploaded only when
        # the rule is on; the single bytes' ids only when a byte has no token
        var nrule = nmerges if rank_rule != RANK_RULE_IDS else 0
        var nstart = ntok + 1 if rank_rule != RANK_RULE_IDS else 0
        self.tprio = ctx.enqueue_create_buffer[DType.int64](max(nrule, 1))
        self.tleft = ctx.enqueue_create_buffer[DType.int64](max(nrule, 1))
        self.tpstart = ctx.enqueue_create_buffer[DType.int64](max(nstart, 1))
        self.byte_id = ctx.enqueue_create_buffer[DType.int64](256)
        _up8(ctx, self.arena, arena_addr, arena_bytes)
        _up64(ctx, self.toff, off_addr, ntok)
        _up64(ctx, self.tlen, len_addr, ntok)
        _up64(ctx, self.buckets, buckets_addr, nbuckets)
        _up8(ctx, self.sp_arena, sp_arena_addr, sp_arena_bytes)
        _up64(ctx, self.sp_off, sp_off_addr, nsp)
        _up64(ctx, self.sp_len, sp_len_addr, nsp)
        _up64(ctx, self.sp_id, sp_id_addr, nsp)
        _up64(ctx, self.sp_special, sp_special_addr, nsp)
        _up64(ctx, self.added_of, added_of_addr, nadded + 2 * nfar)
        if nrule > 0:
            _up64(ctx, self.tprio, prio_addr, nrule)
            _up64(ctx, self.tleft, left_addr, nrule)
        if nstart > 0:
            _up64(ctx, self.tpstart, pstart_addr, nstart)
        if missing != 0:
            _up64(ctx, self.byte_id, byte_id_addr, 256)
        self.sp_first = ctx.enqueue_create_buffer[DType.int64](257)
        self.sp_by_first = ctx.enqueue_create_buffer[DType.int64](max(nsp, 1))
        _up64(ctx, self.sp_first, Int(h_first.unsafe_ptr()), 257)
        _up64(ctx, self.sp_by_first, Int(h_by_first.unsafe_ptr()), nsp)
        # The caller's host spans are read by the copies above until the context runs them.
        ctx.synchronize()
        _ = len(h_first)
        _ = len(h_by_first)


# ------------------------------------------------------------------ encode kernels


def vgpu_special_match_kernel(text: U8P, n: Int64, sp_arena: U8P, sp_off: I64P, sp_len: I64P,
                              sp_first: I64P, sp_by_first: I64P, sp_special: I64P, allow: Int64, sm: I32P):
    """One thread per position p in [0, n]: the first added token (in the host's order) whose
    content matches at p and ends inside the text, or -1 (always -1 at n): the tokens of the
    bucket of p's byte only (the host's `_match_at`). Without `allow` a special token takes no
    part (the host's `encode` skips it the same way)."""
    var b = _gtid()
    var m = Int(n)
    if b > m:
        return
    var found = -1
    if b < m:
        var c = Int(text[unsafe_offset=b])
        for q in range(Int(sp_first[unsafe_offset=c]), Int(sp_first[unsafe_offset=c + 1])):
            var r = Int(sp_by_first[unsafe_offset=q])
            if allow == 0 and (Int(sp_special[unsafe_offset=r]) & SP_SPECIAL) != 0:
                continue
            var k = Int(sp_len[unsafe_offset=r])
            if b + k > m:
                continue
            var o = Int(sp_off[unsafe_offset=r])
            var hit = True
            for j in range(1, k):
                if text[unsafe_offset=b + j] != sp_arena[unsafe_offset=o + j]:
                    hit = False
                    break
            if hit:
                found = r
                break
    sm.unsafe_store(b, Int32(found))


def vgpu_not_white_kernel(text: U8P, n: Int64, flag: I32P):
    """One thread per byte: 0 for a byte of a whitespace codepoint (the class `added_white_space`), 1 for any other. A
    run of whitespace may be as long as the text, so no thread walks one: lstrip and rstrip read its two ends from
    the scan of these flags."""
    var b = _gtid()
    var m = Int(n)
    if b >= m:
        return
    var other = True
    for back in range(4):  # the codepoint that holds byte b starts at most 3 bytes before it
        if b - back < 0:
            break
        var cp = _decode_cp(text, b - back, m)
        if cp >= 0 and back < _width(cp):
            other = not added_white_space(cp)
            break
    flag.unsafe_store(b, Int32(1) if other else Int32(0))


def vgpu_white_stop_kernel(text: U8P, on: I32P, sm: I32P, n: Int64, flag: I32P):
    """One thread per byte: in `flag`, which holds `vgpu_not_white_kernel`'s answer, 1 also at the start of a whitespace
    codepoint the chain did not walk byte by byte (it lies in an added token): lstrip stops behind it."""
    var b = _gtid()
    var m = Int(n)
    if b >= m or flag[unsafe_offset=b] != 0:
        return
    if _decode_cp(text, b, m) >= 0 and (on[unsafe_offset=b] == 0 or sm[unsafe_offset=b] >= 0):
        flag.unsafe_store(b, Int32(1))


@always_inline
def _white_end(text: U8P, e: Int, m: Int, wpfx: I32P, wpos: I32P) -> Int:
    """rstrip on the device: past the whitespace codepoints starting at `e` (the host's `_white_fwd`): the first byte
    that is none, from the scan `wpfx` and the places `wpos` of those bytes."""
    if e >= m or not added_white_space(_decode_cp(text, e, m)):
        return e
    var k = Int(wpfx[unsafe_offset=e])
    return Int(wpos[unsafe_offset=k]) if k < Int(wpfx[unsafe_offset=m]) else m


def vgpu_special_step_kernel(
    text: U8P, sm: I32P, sp_len: I64P, sp_special: I64P, n: Int64, wpfx: I32P, wpos: I32P, step: I32P,
):
    """One thread per position p in [0, n]: the host split's step from p (past the matching token
    and, with rstrip, the whitespace after it; or one byte on); n at n."""
    var p = _gtid()
    var m = Int(n)
    if p > m:
        return
    if p == m:
        step.unsafe_store(p, Int32(m))
        return
    var r = Int(sm[unsafe_offset=p])
    if r < 0:
        step.unsafe_store(p, Int32(p + 1))
        return
    var e = p + Int(sp_len[unsafe_offset=r])
    if (Int(sp_special[unsafe_offset=r]) & SP_RSTRIP) != 0:
        e = _white_end(text, e, m, wpfx, wpos)
    step.unsafe_store(p, Int32(e))


def vgpu_special_chosen_kernel(text: U8P, sm: I32P, on: I32P, sp_len: I64P, sp_special: I64P, n: Int64,
                               wpfx: I32P, wpos: I32P, spfx: I32P, spos: I32P,
                               spk: I32P, spr: I32P, plen: I64P, bflag: I32P):
    """One thread per position p in [0, n]: where the chain stands on a match at b, the chosen
    token's piece [s, e): s = b, or with lstrip the start of the whitespace codepoints before b that
    the chain walked byte by byte (never into the previous token: the host's `_white_back` bound;
    the last place before b where that walk stops, from the scan `spfx` and the places `spos` of
    `vgpu_white_stop_kernel`'s flags), e = b + its length, with rstrip past the whitespace after
    it (`_white_end`). At s: spk[s] = s, spr[s] = the
    token, plen[s] = e - s (spk and spr filled with -1 by the caller; only chosen pieces are
    written, so no two threads store one word). The segment boundaries (0, n, every piece's start
    and end) are marked 1 in `bflag` (zeroed by the caller; only 1s are stored)."""
    var b = _gtid()
    var m = Int(n)
    if b > m:
        return
    if b == 0 or b == m:
        bflag.unsafe_store(b, Int32(1))
    if b == m:
        return
    var r = Int(sm[unsafe_offset=b])
    if on[unsafe_offset=b] == 0 or r < 0:
        return
    var flags = Int(sp_special[unsafe_offset=r])
    var e = b + Int(sp_len[unsafe_offset=r])
    if (flags & SP_RSTRIP) != 0:
        e = _white_end(text, e, m, wpfx, wpos)
    var s = b
    if (flags & SP_LSTRIP) != 0:
        for w in range(1, 5):
            var q = b - w
            if q < 0:
                break
            var cq = _decode_cp(text, q, m)
            if cq >= 0 and _width(cq) == w:
                if added_white_space(cq):  # whitespace ends at b: back to the end of the last stop before it
                    var k = Int(spfx[unsafe_offset=b])
                    s = 0
                    if k > 0:
                        s = Int(spos[unsafe_offset=k - 1])
                        var cs = _decode_cp(text, s, m)
                        s += _width(cs) if cs >= 0 and added_white_space(cs) else 1
                break
    spk.unsafe_store(s, Int32(s))
    spr.unsafe_store(s, Int32(r))
    plen.unsafe_store(s, Int64(e - s))
    bflag.unsafe_store(s, Int32(1))
    bflag.unsafe_store(e, Int32(1))


def vgpu_piece_edge_kernel(spk: I32P, plen: I64P, n: Int64, edge: I32P):
    """One thread per byte: +1 where a chosen token's piece starts and -1 where it ends (atomic adds: one piece may end
    where the next starts; `edge` zeroed by the caller). Their sum up to a byte is 1 inside a piece and 0 outside."""
    var b = _gtid()
    if b >= Int(n) or spk[unsafe_offset=b] < 0:
        return
    _ = Atomic.fetch_add(edge.unsafe_offset(b), Int32(1))
    _ = Atomic.fetch_add(edge.unsafe_offset(b).unsafe_offset(Int(plen[unsafe_offset=b])), Int32(-1))


@always_inline
def _inside_piece(spk: I32P, edge: I32P, epfx: I32P, strips: Int64, b: Int) -> Bool:
    """Byte `b` lies in a chosen token's piece after its first byte, as the edges' running sum says (only read when a
    token of the file takes whitespace: a piece may then be as long as the text)."""
    return strips != 0 and spk[unsafe_offset=b] < 0 and epfx[unsafe_offset=b] + edge[unsafe_offset=b] > 0


@always_inline
def _piece_rest(spk: I32P, plen: I64P, strips: Int64, b: Int) -> Int:
    """The bytes after the first of the piece that starts at `b`, which its own thread marks when no token of the file
    takes whitespace: a piece is then its token's bytes, at most the longest added token, a property of the file."""
    if strips != 0 or spk[unsafe_offset=b] < 0:
        return 0
    return Int(plen[unsafe_offset=b]) - 1


def vgpu_special_tflag_kernel(spk: I32P, plen: I64P, edge: I32P, epfx: I32P, strips: Int64, n: Int64, tflag: U8P):
    """One thread per byte (PATTERN_SPACE_LED): a chosen token's piece is one piece: flag 2 at its first byte, 0 at the others."""
    var b = _gtid()
    if b >= Int(n):
        return
    if spk[unsafe_offset=b] >= 0:
        tflag.unsafe_store(b, UInt8(2))
        for j in range(1, 1 + _piece_rest(spk, plen, strips, b)):
            tflag.unsafe_store(b + j, UInt8(0))
    elif _inside_piece(spk, edge, epfx, strips, b):
        tflag.unsafe_store(b, UInt8(0))


def vgpu_caseless_tflag_kernel(on: I32P, spk: I32P, n: Int64, tflag: U8P):
    """One thread per byte (the caseless-contraction patterns): 2 at a chosen token, 1 at every other piece start of
    the chain, 0 elsewhere."""
    var b = _gtid()
    if b >= Int(n):
        return
    if spk[unsafe_offset=b] >= 0:
        tflag.unsafe_store(b, UInt8(2))
    else:
        tflag.unsafe_store(b, UInt8(1) if on[unsafe_offset=b] != 0 else UInt8(0))


def vgpu_special_id_kernel(spr: I32P, sp_id: I64P, n: Int64, outi: I32P):
    """One thread per byte: a chosen token's piece (one id, written by the merge kernel as a
    placeholder) becomes its id."""
    var b = _gtid()
    if b >= Int(n):
        return
    var r = Int(spr[unsafe_offset=b])
    if r >= 0:
        outi.unsafe_store(b, Int32(sp_id[unsafe_offset=r]))


def vgpu_cover_kernel(spk: I32P, plen: I64P, edge: I32P, epfx: I32P, strips: Int64, n: Int64, cover: U8P):
    """One thread per byte: the bytes after a chosen token's first, inside it, marked 1 in
    `cover` (zeroed by the caller): no Digits boundary falls inside an added token's piece."""
    var b = _gtid()
    if b >= Int(n):
        return
    for j in range(1, 1 + _piece_rest(spk, plen, strips, b)):
        cover.unsafe_store(b + j, UInt8(1))
    if _inside_piece(spk, edge, epfx, strips, b):
        cover.unsafe_store(b, UInt8(1))


@always_inline
def _is_number(cp: Int, numbers: I64P, nn: Int) -> Bool:
    """The cut's `\\p{N}` (the host `_in_class(.., CLASS_NUMBER)`): ASCII digits, else the pinned table."""
    if cp < 0:
        return False
    if cp < 0x80:
        return cp >= 0x30 and cp <= 0x39
    return _in_ranges(numbers, nn, cp)


def vgpu_digit_cut_kernel(text: U8P, n: Int64, cover: U8P, use_cover: Int64, digits: Int64, numbers: I64P,
                          nn: Int64, bflag: I32P):
    """One thread per position p in [0, n]: THE DIGITS STEP (tokenizer/impl/pretokenize.mojo
    `digits_cut_before`, the host walk's rule) marks a segment boundary 1 in `bflag` where the
    unit starting at p and the unit ending at p are cut apart; 0 and n are boundaries. The unit
    ending at p is the valid codepoint of width w at p - w (w = 1 .. 4; the UTF-8 grid makes it
    unique), else an invalid byte; a position inside a valid codepoint starts no number and ends
    none, so no rule marks it. Positions inside a chosen added token (`cover`) are skipped. Only
    1s are stored: the boundaries of the added tokens, marked before, are kept."""
    var p = _gtid()
    var m = Int(n)
    if p > m:
        return
    if p == 0 or p == m:
        bflag.unsafe_store(p, Int32(1))
        return
    if use_cover != 0 and cover[unsafe_offset=p] != 0:
        return
    var cur = _is_number(_decode_cp(text, p, m), numbers, Int(nn))
    var prev = False
    for w in range(1, 5):
        var q = p - w
        if q < 0:
            break
        var cq = _decode_cp(text, q, m)
        if cq >= 0 and _width(cq) == w:
            prev = _is_number(cq, numbers, Int(nn))
            break
    if digits_cut_before(prev, cur, Int(digits)):
        bflag.unsafe_store(p, Int32(1))


# ------------------------------------------------------------------ decode kernels


@always_inline
def _added(added_of: I64P, nadded: Int, nfar: Int, id: Int) -> Int:
    """The host's `append_decoded` lookup: the dense part, then (an id past it, only when the tokenizer has far added
    ids) a binary search of the far ids (`VocabTokenizer.added_far`)."""
    if id >= 0 and id < nadded:
        return Int(added_of[unsafe_offset=id])
    if id < 0 or nfar == 0:
        return -1
    var lo = 0
    var hi = nfar
    while lo < hi:  # small-loop(a binary search of the far added ids)
        var mid = (lo + hi) // 2
        var got = Int(added_of[unsafe_offset=nadded + mid])
        if got == id:
            return Int(added_of[unsafe_offset=nadded + nfar + mid])
        if got < id:
            lo = mid + 1
        else:
            hi = mid
    return -1


def vgpu_decode_len_kernel(
    ids: I64P, nids: Int64, tlen: I64P, ntok: Int64, added_of: I64P, nadded: Int64, nfar: Int64, sp_len: I64P,
    lens: I32P, st: I32P,
):
    """One thread per id: its byte length (an added token's content first, then a rank's bytes); an id
    with no token or past the table is 0 bytes (Hugging Face's decode skips it, the host's `append_decoded`);
    a negative id records its position (the first wins, an atomic min)."""
    var i = _gtid()
    if i >= Int(nids):
        return
    var id = Int(ids[unsafe_offset=i])
    var r = _added(added_of, Int(nadded), Int(nfar), id)
    var m = 0
    if r >= 0:
        m = Int(sp_len[unsafe_offset=r])
    elif id >= 0 and id < Int(ntok) and Int(tlen[unsafe_offset=id]) > 0:
        m = Int(tlen[unsafe_offset=id])
    elif id < 0:
        # a negative id: refused as the host does (a hole or an id past the table renders nothing)
        _ = Atomic.min(st.unsafe_offset(G_BAD), Int32(i))
    lens.unsafe_store(i, Int32(m))


def vgpu_decode_copy_kernel(
    ids: I64P, nids: Int64, arena: U8P, toff: I64P, tlen: I64P, ntok: Int64, added_of: I64P, nadded: Int64,
    nfar: Int64, sp_arena: U8P, sp_off: I64P, sp_len: I64P, pfx: I32P, out_bytes: U8P, skip: Int64,
):
    """One thread per id: its bytes at its scanned offset, the DECODE_WALK of them from `skip` on (the caller launches
    once for each such stretch of the longest token)."""
    var i = _gtid()
    if i >= Int(nids):
        return
    var id = Int(ids[unsafe_offset=i])
    var at = Int(pfx[unsafe_offset=i])
    var r = _added(added_of, Int(nadded), Int(nfar), id)
    var first = Int(skip)
    if r >= 0:
        var o = Int(sp_off[unsafe_offset=r])
        for k in range(first, min(Int(sp_len[unsafe_offset=r]), first + DECODE_WALK)):
            out_bytes.unsafe_store(at + k, sp_arena[unsafe_offset=o + k])
    elif id >= 0 and id < Int(ntok):
        var o = Int(toff[unsafe_offset=id])
        for k in range(first, min(Int(tlen[unsafe_offset=id]), first + DECODE_WALK)):
            out_bytes.unsafe_store(at + k, arena[unsafe_offset=o + k])


# ------------------------------------------------------------------ orchestration


def vocab_gpu_encode_device(
    ctx: DeviceContext, t: VocabGpuTable, text: U8P, n: Int, allow: Bool, packed: I32P, st: I32P,
) raises:
    """`VocabTokenizer.encode` on the `n` device bytes at `text`: the ids back to back at `packed`
    (room for n), their count at st[S_TOTAL], a missing rank at st[S_FAIL] (st holds S_LEN words,
    zeroed by the caller). Every step runs on the device."""
    if n == 0:
        return
    var nblk = _blocks(n)
    var nblk1 = _blocks(n + 1)
    # the added tokens take part when the call allows the special ones or the file has tokens matched in every text
    var has_sp = t.nsp > 0 and (allow or t.n_always > 0)
    var has_digits = t.digits != DIGITS_NONE
    # Segment offsets: [0, n] without added tokens or Digits; with them, every boundary packed in order
    # and the tail filled with n (n + 1 segments at most, the trailing ones empty at n).
    var d_offs = ctx.enqueue_create_buffer[DType.int64](n + 2)
    # A chosen added token's piece [s, e) (`vgpu_special_chosen_kernel`): spk[s] = s, spr[s] = the token,
    # plen[s] = e - s; -1 elsewhere. The piece kernels read plen through spk as they read a length.
    var spk = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var spr = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var plen = ctx.enqueue_create_buffer[DType.int64](n + 1)
    spk.enqueue_fill(Int32(-1))
    # Where those pieces start and end, and the running sum of that: which bytes lie inside one. Only a file with a token
    # that takes whitespace needs them (a piece is then as long as the whitespace beside it); else a piece is its token's
    # bytes and its own thread marks them (`_piece_rest`).
    var strips = Int64(1) if has_sp and t.strips else Int64(0)
    var edge = ctx.enqueue_create_buffer[DType.int32](n + 1 if strips != 0 else 1)
    var epfx = ctx.enqueue_create_buffer[DType.int32](n + 1 if strips != 0 else 1)
    var ndocs = 1
    var offs_host: List[Int64] = [Int64(0), Int64(n)]
    if has_sp or has_digits:
        var bflag = ctx.enqueue_create_buffer[DType.int32](n + 1)
        var bpfx = ctx.enqueue_create_buffer[DType.int32](n + 2)
        bflag.enqueue_fill(Int32(0))
        if has_sp:
            var sm = ctx.enqueue_create_buffer[DType.int32](n + 1)
            var step = ctx.enqueue_create_buffer[DType.int32](n + 1)
            var on0 = ctx.enqueue_create_buffer[DType.int32](n + 1)
            spr.enqueue_fill(Int32(-1))
            ctx.enqueue_function[vgpu_special_match_kernel](
                text, Int64(n), _p8(t.sp_arena), _p64(t.sp_off), _p64(t.sp_len), _p64(t.sp_first),
                _p64(t.sp_by_first), _p64(t.sp_special), Int64(1) if allow else Int64(0), _p32(sm),
                grid_dim=nblk1, block_dim=BPE_TPB,
            )
            # The whitespace tables, only for a file with a token that takes the whitespace beside it (never read else).
            var nw = n if t.strips else 1
            var white = ctx.enqueue_create_buffer[DType.int32](nw)
            var wpfx = ctx.enqueue_create_buffer[DType.int32](nw + 1)
            var wpos = ctx.enqueue_create_buffer[DType.int32](nw)
            var spfx = ctx.enqueue_create_buffer[DType.int32](nw + 1)
            var spos = ctx.enqueue_create_buffer[DType.int32](nw)
            var sums = List[DeviceBuffer[DType.int32]]()  # the scans' block sums, held to the wait below
            if t.strips:
                ctx.enqueue_function[vgpu_not_white_kernel](text, Int64(n), _p32(white), grid_dim=nblk, block_dim=BPE_TPB)
                sums.append(scan_queued(ctx, _p32(white), _p32(wpfx), st, n))
                ctx.enqueue_function[gpu_cut_runpos_kernel](_p32(white), _p32(wpfx), Int64(n), _p32(wpos),
                                                            grid_dim=nblk, block_dim=BPE_TPB)
            ctx.enqueue_function[vgpu_special_step_kernel](
                text, _p32(sm), _p64(t.sp_len), _p64(t.sp_special), Int64(n), _p32(wpfx), _p32(wpos), _p32(step),
                grid_dim=nblk1, block_dim=BPE_TPB,
            )
            cut_chain_marks(ctx, _p32(step), on0, n + 1)
            if t.strips:
                ctx.enqueue_function[vgpu_white_stop_kernel](text, _p32(on0), _p32(sm), Int64(n), _p32(white),
                                                             grid_dim=nblk, block_dim=BPE_TPB)
                sums.append(scan_queued(ctx, _p32(white), _p32(spfx), st, n))
                ctx.enqueue_function[gpu_cut_runpos_kernel](_p32(white), _p32(spfx), Int64(n), _p32(spos),
                                                            grid_dim=nblk, block_dim=BPE_TPB)
            ctx.enqueue_function[vgpu_special_chosen_kernel](
                text, _p32(sm), _p32(on0), _p64(t.sp_len), _p64(t.sp_special), Int64(n), _p32(wpfx), _p32(wpos),
                _p32(spfx), _p32(spos), _p32(spk), _p32(spr), _p64(plen), _p32(bflag), grid_dim=nblk1, block_dim=BPE_TPB,
            )
            if strips != 0 and (has_digits or t.pattern == PATTERN_SPACE_LED):
                edge.enqueue_fill(Int32(0))
                ctx.enqueue_function[vgpu_piece_edge_kernel](_p32(spk), _p64(plen), Int64(n), _p32(edge),
                                                             grid_dim=nblk, block_dim=BPE_TPB)
                sums.append(scan_queued(ctx, _p32(edge), _p32(epfx), st, n))
            ctx.synchronize()
            _ = sums^
            _ = sm^
            _ = step^
            _ = on0^
            _ = white^
            _ = wpfx^
            _ = wpos^
            _ = spfx^
            _ = spos^
        if has_digits:
            # The Digits step inside every segment between added tokens (the host cuts each segment alone)
            var cover = ctx.enqueue_create_buffer[DType.uint8](n + 1)
            cover.enqueue_fill(UInt8(0))
            if has_sp:
                ctx.enqueue_function[vgpu_cover_kernel](_p32(spk), _p64(plen), _p32(edge), _p32(epfx), strips, Int64(n),
                                                        _p8(cover),
                                                        grid_dim=nblk, block_dim=BPE_TPB)
            ctx.enqueue_function[vgpu_digit_cut_kernel](
                text, Int64(n), _p8(cover), Int64(1) if has_sp else Int64(0), Int64(t.digits),
                _p64(t.classes.numbers), Int64(t.classes.nn), _p32(bflag), grid_dim=nblk1, block_dim=BPE_TPB,
            )
            ctx.synchronize()
            _ = cover^
        var cut_sums = scan_queued(ctx, _p32(bflag), _p32(bpfx), st, n + 1)
        d_offs.enqueue_fill(Int64(n))
        ctx.enqueue_function[gpu_cut_pack_kernel](_p32(bflag), _p32(bpfx), Int64(n + 1), _p64(d_offs),
                                                  grid_dim=nblk1, block_dim=BPE_TPB)
        ndocs = n + 1
        ctx.synchronize()
        _ = cut_sums^
        _ = bflag^
        _ = bpfx^
    else:
        _up64(ctx, d_offs, Int(offs_host.unsafe_ptr()), 2)
    var mflag = ctx.enqueue_create_buffer[DType.uint8](n)
    var ustart = ctx.enqueue_create_buffer[DType.uint8](n)
    var ulen = ctx.enqueue_create_buffer[DType.uint8](n)
    var ucls = ctx.enqueue_create_buffer[DType.uint8](n)
    var tflag = ctx.enqueue_create_buffer[DType.uint8](n)
    var on = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var bnd = ctx.enqueue_create_buffer[DType.int32](2 * n + 2)
    var outi = ctx.enqueue_create_buffer[DType.int32](n)
    var cnt = ctx.enqueue_create_buffer[DType.int32](n)
    var pfx = ctx.enqueue_create_buffer[DType.int32](n + 1)
    # a dropped byte's piece packed here by the merge kernel (each piece its own range), only when one is dropped
    var cbuf = ctx.enqueue_create_buffer[DType.uint8](n if t.missing == 1 else 1)
    var long = ctx.enqueue_create_buffer[DType.int32](1)
    long.enqueue_fill(Int32(0))
    mflag.enqueue_fill(UInt8(0))
    # The units of every segment, each bounded by its own end (no `<|endoftext|>` literal: allow 0).
    ctx.enqueue_function[gpu_unit_kernel](
        text, _p64(d_offs), Int64(ndocs), Int64(n), _p8(mflag), Int64(0), Int64(0),
        _p64(t.classes.letters), Int64(t.classes.nl), _p64(t.classes.numbers), Int64(t.classes.nn),
        _p64(t.classes.spaces), Int64(t.classes.ns), _p8(ustart), _p8(ulen), _p8(ucls),
        grid_dim=nblk, block_dim=BPE_TPB,
    )
    if t.pattern == PATTERN_SPACE_LED:
        ctx.enqueue_function[gpu_start_kernel](
            text, _p64(d_offs), Int64(ndocs), Int64(n), _p8(mflag), Int64(0), _p8(ustart), _p8(ulen), _p8(ucls),
            _p8(tflag), grid_dim=nblk, block_dim=BPE_TPB,
        )
        if has_sp:
            ctx.enqueue_function[vgpu_special_tflag_kernel](_p32(spk), _p64(plen), _p32(edge), _p32(epfx), strips,
                                                            Int64(n), _p8(tflag),
                                                            grid_dim=nblk, block_dim=BPE_TPB)
    else:
        cut_caseless_marks(ctx, text, _p64(d_offs), ndocs, n, 3 if t.pattern == PATTERN_CASELESS_DIGITS3 else 1, _p8(ustart),
                        _p8(ulen), _p8(ucls), _p32(spk), _p64(plen), has_sp, on, st)
        ctx.enqueue_function[vgpu_caseless_tflag_kernel](_p32(on), _p32(spk), Int64(n), _p8(tflag),
                                                      grid_dim=nblk, block_dim=BPE_TPB)
    ctx.enqueue_function[gpu_merge_kernel](
        text, _p64(d_offs), Int64(ndocs), Int64(n), _p8(tflag), _p8(t.arena), _p64(t.toff), _p64(t.tlen),
        _p64(t.buckets), Int64(t.mask), Int64(-1), _p32(bnd), _p32(outi), _p32(cnt), st,
        _p64(t.tprio), _p64(t.tleft), _p64(t.tpstart), Int64(0) if t.rank_rule == RANK_RULE_IDS else Int64(1),
        Int64(0) if t.rank_rule == RANK_RULE_PAIRS else Int64(1), _p64(t.byte_id), _p8(cbuf), Int64(t.missing),
        Int64(t.unk), Int64(t.longest), _p32(long), grid_dim=nblk, block_dim=BPE_TPB,
    )
    if has_sp:
        ctx.enqueue_function[vgpu_special_id_kernel](_p32(spr), _p64(t.sp_id), Int64(n), _p32(outi),
                                                     grid_dim=nblk, block_dim=BPE_TPB)
    # Whether a long word was met comes back with the call's last wait; only a text that holds one merges its parts
    # (they touch no added token's piece) and packs again (bpe_gpu.mojo, PACKING).
    var met = List[Int32](length=1, fill=Int32(0))
    for again in range(2):  # driver-loop: over the packings (the second only after a long word)
        if again == 1:
            if met[0] == Int32(0):
                break
            _encode_long_words(
                ctx, text, n, _p8(tflag), _p8(t.arena), _p64(t.toff), _p64(t.tlen), _p64(t.buckets), t.mask, t.longest,
                t.wide, _p64(t.joins), t.njoins, _p64(t.tprio), _p64(t.tleft), _p64(t.tpstart),
                Int64(0) if t.rank_rule == RANK_RULE_IDS else Int64(1), t.rank_rule != RANK_RULE_PAIRS, _p64(t.byte_id),
                _p8(cbuf), t.missing, t.unk, _p32(bnd), _p32(outi), _p32(cnt), st,
            )
        var sums = scan_queued(ctx, _p32(cnt), _p32(pfx), st, n)
        ctx.enqueue_function[gpu_pack_kernel](_p32(cnt), _p32(pfx), _p32(outi), packed, Int64(n),
                                              grid_dim=nblk, block_dim=BPE_TPB)
        if again == 0:
            ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(met.unsafe_ptr())), src_buf=long)
        ctx.synchronize()
        _ = sums^
    _ = len(met)
    _ = len(offs_host)
    _ = d_offs^
    _ = spk^
    _ = spr^
    _ = plen^
    _ = mflag^
    _ = ustart^
    _ = ulen^
    _ = ucls^
    _ = tflag^
    _ = on^
    _ = bnd^
    _ = outi^
    _ = cnt^
    _ = pfx^
    _ = cbuf^
    _ = long^
    _ = edge^
    _ = epfx^


comptime VocabGpuPtr = MutPointer[VocabGpuTable, MutUntrackedOrigin]


def _table(handle: Int) raises -> VocabGpuPtr:
    if handle == 0:
        raise Error("tokenizer (gpu): the vocabulary is not loaded on the device")
    return VocabGpuPtr(unsafe_from_address=handle)


def vocab_gpu_load(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises -> Int:
    """The tables uploaded once; the handle word (this image's heap address
    of the `VocabGpuTable`) is the result."""
    var ctx = bpe_gpu_ctx()
    var table = VocabGpuTable(ctx, a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=1], a[unsafe_offset=3], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6],
                              a[unsafe_offset=7], a[unsafe_offset=9], p[unsafe_offset=5], a[unsafe_offset=8], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], a[unsafe_offset=10], a[unsafe_offset=11], p[unsafe_offset=9], a[unsafe_offset=12], p[unsafe_offset=10], a[unsafe_offset=13], p[unsafe_offset=11],
                              p[unsafe_offset=12], p[unsafe_offset=13], a[unsafe_offset=14], p[unsafe_offset=14], a[unsafe_offset=15], p[unsafe_offset=15], p[unsafe_offset=16])
    var slot = unsafe_alloc[VocabGpuTable](1)
    slot.unsafe_write(table^)
    return Int(slot)


def vocab_gpu_load_tokenizer(tok: VocabTokenizer) raises -> Int:
    """A host `VocabTokenizer`'s tables uploaded once (the load words built from it): the one
    place the words are laid out, for the Tokenizer's construction (transformer/hf_tokenizer_core.mojo) and the
    GPU identity check."""
    ref ranks = tok.ranks
    var wide = ranks.wide_tokens(PIECE_WALK)
    var joins = ranks.wide_joins(PIECE_WALK)
    var a: List[Int] = [
        Int(ranks.arena.unsafe_ptr()), Int(ranks.offset.unsafe_ptr()), Int(ranks.length.unsafe_ptr()),
        Int(ranks.buckets.unsafe_ptr()), Int(tok.sp_arena.unsafe_ptr()), Int(tok.sp_offset.unsafe_ptr()),
        Int(tok.sp_length.unsafe_ptr()), Int(tok.sp_id.unsafe_ptr()), Int(tok.added_of.unsafe_ptr()),
        Int(tok.sp_special.unsafe_ptr()), Int(ranks.prio.unsafe_ptr()), Int(ranks.left.unsafe_ptr()),
        Int(ranks.pair_start.unsafe_ptr()), Int(ranks.byte_id.unsafe_ptr()), Int(joins.unsafe_ptr()),
        Int(wide.unsafe_ptr()),
    ]
    # the pair rule (per merge, and each id's start) only when the host table carries it; its addresses are then
    # never read. A byte with no token: 1 dropped, 2 the unk id per byte, 3 one per run
    var rule = RANK_RULE_IDS
    if len(ranks.pair_start) > 0:
        if len(ranks.pair_start) != len(ranks.offset) + 1 or len(ranks.left) != len(ranks.prio):
            raise Error("tokenizer (gpu): the pair rule's tables do not cover every id")
        rule = RANK_RULE_PAIRS_WHOLE if ranks.whole_first else RANK_RULE_PAIRS
    var p: List[Int] = [
        len(ranks.arena), len(ranks.offset), len(ranks.buckets), ranks.mask, len(tok.sp_arena), len(tok.sp_id),
        tok.n_dense, tok.pattern, tok.digits, rule, len(ranks.prio),
        0 if not ranks.missing_bytes else (1 if ranks.unk_id < 0 else (3 if ranks.fuse_unk else 2)), ranks.unk_id,
        ranks.longest, len(joins) // 2, len(wide), tok.n_far,
    ]
    var handle = vocab_gpu_load(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(a.unsafe_ptr())),
                                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(p.unsafe_ptr())))
    _ = len(a)
    _ = len(p)
    _ = len(wide)
    _ = len(joins)
    return handle


def vocab_gpu_free(handle: Int) raises:
    """The device buffers and the table released."""
    var table = _table(handle)
    table.unsafe_deinit_pointee()
    table.unsafe_free()


def vocab_gpu_encode(handle: Int, text_addr: Int, n: Int, allow: Bool, ids_addr: Int) raises -> Int:
    """Encode on host text: uploaded once, `vocab_gpu_encode_device`, the ids
    (int32, room for max(n, 1) at `ids_addr`) and the state words read back once. Returns the id
    count; a missing rank is refused in the host's words."""
    var table = _table(handle)
    if n == 0:
        return 0
    var ctx = bpe_gpu_ctx()
    var d_text = ctx.enqueue_create_buffer[DType.uint8](n)
    var d_packed = ctx.enqueue_create_buffer[DType.int32](n)
    var d_st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    _up8(ctx, d_text, text_addr, n)
    d_st.enqueue_fill(Int32(0))
    vocab_gpu_encode_device(ctx, table[], _p8(d_text), n, allow, _p32(d_packed), _p32(d_st))
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_st.unsafe_ptr())), src_buf=d_st)
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=ids_addr), src_buf=d_packed)
    ctx.synchronize()
    _ = d_text^
    _ = d_packed^
    _ = d_st^
    if h_st[S_FAIL] != Int32(0):
        raise Error("bpe: a piece has no rank; the table is missing a single-byte token")
    var total = Int(h_st[S_TOTAL])
    if total < 0 or total > n:
        raise Error("tokenizer (gpu): the device encode returned " + String(total) + " ids for " + String(n) + " bytes")
    return total


def vocab_gpu_decode(handle: Int, ids_addr: Int, nids: Int, out_addr: Int, cap: Int) raises -> Int:
    """Decode: the ids (int64) uploaded once, the gather on the device, the bytes
    (room `cap` at `out_addr`) read back once. Returns the byte count, or -1 - p for the first id at
    position p that is negative (nothing is written then; an id with no token or past the table renders
    nothing)."""
    var table = _table(handle)
    if nids == 0:
        return 0
    var ctx = bpe_gpu_ctx()
    var nblk = _blocks(nids)
    var d_ids = ctx.enqueue_create_buffer[DType.int64](nids)
    var lens = ctx.enqueue_create_buffer[DType.int32](nids)
    var pfx = ctx.enqueue_create_buffer[DType.int32](nids + 1)
    var d_out = ctx.enqueue_create_buffer[DType.uint8](max(cap, 1))
    var d_st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    ctx.enqueue_copy(dst_buf=d_ids, src_ptr=I64P(unsafe_from_address=ids_addr))
    d_st.enqueue_fill(Int32(0))
    ctx.enqueue_function[gpu_state_init_kernel](_p32(d_st), grid_dim=1, block_dim=1)  # small-launch(one state word)
    ref t = table[]
    ctx.enqueue_function[vgpu_decode_len_kernel](
        _p64(d_ids), Int64(nids), _p64(t.tlen), Int64(t.ntok), _p64(t.added_of), Int64(t.nadded), Int64(t.nfar), _p64(t.sp_len),
        _p32(lens), _p32(d_st), grid_dim=nblk, block_dim=BPE_TPB,
    )
    var sums = scan_queued(ctx, _p32(lens), _p32(pfx), _p32(d_st), nids)
    for skip in range(0, t.widest, DECODE_WALK):  # driver-loop: over the stretches of the longest token
        ctx.enqueue_function[vgpu_decode_copy_kernel](
            _p64(d_ids), Int64(nids), _p8(t.arena), _p64(t.toff), _p64(t.tlen), Int64(t.ntok), _p64(t.added_of),
            Int64(t.nadded), Int64(t.nfar), _p8(t.sp_arena), _p64(t.sp_off), _p64(t.sp_len), _p32(pfx), _p8(d_out), Int64(skip),
            grid_dim=nblk, block_dim=BPE_TPB,
        )
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_st.unsafe_ptr())), src_buf=d_st)
    ctx.synchronize()
    _ = sums^
    var result: Int
    if h_st[G_BAD] != G_NONE:
        result = -1 - Int(h_st[G_BAD])
    else:
        var total = Int(h_st[S_TOTAL])
        if total < 0 or total > cap:
            raise Error("tokenizer (gpu): " + String(total) + " decoded bytes do not fit " + String(cap))
        if total > 0:
            ctx.enqueue_copy(dst_ptr=U8P(unsafe_from_address=out_addr), src_buf=d_out.create_sub_buffer[DType.uint8](0, total))
            ctx.synchronize()
        result = total
    _ = d_ids^
    _ = lens^
    _ = pfx^
    _ = d_out^
    _ = d_st^
    return result
