# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The GPU bodies of the character-class pre-tokenizer steps (WhitespaceSplit, Punctuation in its five behaviors,
Whitespace; BertPreTokenizer is the first then the second Isolated), the WordPiece model and the WordPiece decoder
(or a decoder-less join): the same pieces, ids and bytes as the host bodies (tokenizer/split_pretokenize.mojo,
tokenizer/wordpiece.mojo, tokenizer/wordpiece_decoder.mojo, tokenizer/pipeline.mojo `pipeline_decode`). Integer work
only (byte compares, an FNV-1a hash and probe, scans), so every vendor gives the host's ids.

THE TABLE (`WordPieceGpuTable`), uploaded once per tokenizer (tokenizer/wordpiece_route.mojo builds its words from
the pipeline): the vocabulary as the host's SpellingTable lays it out (arena, offsets, lengths, ids, buckets, mask),
the prefix, unk id and character limit, the punctuation class and the word class (`\\w`) as [first, last] pairs,
the pre-tokenizer steps as (kind, behavior) words, and for decode each id's spelling (an added token's content
first, then the vocabulary's) and the decoder's prefix and cleanup patterns.

ENCODE (`wordpiece_gpu_encode`), over the sections the host's text cleaning left (the normalizer and the added-token
split, tokenizer/pipeline.mojo `pipeline_sections`: each section a run of bytes, an added token one placeholder byte
carrying its id):

  classes    `wpg_class_kernel`, one thread per byte: whether it starts a character (no well-formed character that
             starts up to three bytes before it covers it, the host's `char_at` walk), and that character's classes
             (White_Space, the crate's punctuation, \\w)
  steps      `wpg_step_kernel` per step (a driver loop over the file's steps), one thread per character: a piece is
             a run of characters none removed and with no boundary inside. The behaviors are local rules over a
             character and the one before it in its piece (`same`): Removed marks the matched character removed;
             Isolated cuts before a match and after one; MergedWithPrevious after one; MergedWithNext before one;
             Contiguous where the matched flag changes (normalizer.rs `split`, the spans of `Fn(char) -> bool`
             patterns, pattern.rs:86-120). Whitespace removes white space and cuts where \\w changes. In and out
             flags are separate buffers per step.
  model      `wpg_model_kernel`, one thread per byte; the thread at a piece's first byte walks the piece (its end is
             the next removed character, piece start or section end: each byte read by one thread) and runs the
             host's capped WordPiece loop (tokenizer/wordpiece.mojo `_append[True]`), its ids written from its own
             first byte on (a match is at least one byte, so they fit); a placeholder writes its added token's id.
             A piece that needs an unk token the vocabulary lacks sets the state's S_FAIL word.
  pack       the counts scanned and the ids packed in byte order (tokenizer/gpu/bpe_gpu.mojo `scan_queued`,
             `gpu_pack_kernel`).

DECODE (`wordpiece_gpu_decode`): per id whether it has a spelling (a negative id records its position, the first by
an atomic min, refused after the call in the host's words) and its rank among those that do (a scan); each id's
text written into a slot of its spelling's length plus one (a second scan): the WordPiece decoder's rule (a token
after the first loses the prefix it starts with, else gets a space; then the eleven clean-up replacements in order,
each in place, left to right: a replacement is never longer than its pattern), or for a file without a decoder a
space before every token after the first; then the lengths scanned and the texts packed.

TRANSFERS: the text (or the ids) and the section words are uploaded once per call; the result and the state words
come back once, after the last kernel.
"""
from std.atomic import Atomic
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceBuffer, DeviceContext

from tokenizer.fast.bpe_device import BPE_TPB, S_FAIL, S_TOTAL, S_LEN, FNV_OFFSET64, FNV_PRIME64
from tokenizer.gpu.bpe_gpu import (
    G_BAD, G_NONE, I32P, I64P, U8P, bpe_gpu_ctx, gpu_pack_kernel, gpu_state_init_kernel, _gtid, _blocks, _up8, _up64,
    _p8, _p32, _p64, scan_queued, _decode_cp, _width, _in_ranges,
)
from tokenizer.step_types import (
    SPLIT_REMOVED, SPLIT_ISOLATED, SPLIT_MERGED_WITH_PREVIOUS, SPLIT_MERGED_WITH_NEXT, SPLIT_CONTIGUOUS,
)
from tokenizer.vocab import added_white_space

# the device steps (a BertPreTokenizer is WPG_WHITE_SPLIT then WPG_PUNCTUATION Isolated)
comptime WPG_WHITE_SPLIT = 0    # WhitespaceSplit: white space removed
comptime WPG_PUNCTUATION = 1    # Punctuation, with its behavior
comptime WPG_WORDS = 2          # Whitespace: the matches of \w+|[^\w\s]+

# the decoder's device forms
comptime WPG_DECODE_HOST = -1   # the file's decoder chain has no device body: decode runs on the host
comptime WPG_DECODE_JOIN = 0    # no decoder: the spellings joined with spaces
comptime WPG_DECODE_WORDPIECE = 1

# a byte's class word
comptime C_START = 1
comptime C_WHITE = 2
comptime C_PUNCT = 4
comptime C_WORD = 8
comptime C_FIXED = 16


# ------------------------------------------------------------------ device helpers


@always_inline
def _section_of(sec_off: I64P, nsec: Int, b: Int) -> Int:
    """The section holding byte `b`: the largest s < nsec with sec_off[s] <= b (sections are never empty)."""
    var lo = 0
    var hi = nsec - 1
    while lo < hi:
        var mid = (lo + hi + 1) // 2
        if Int(sec_off[unsafe_offset=mid]) <= b:
            lo = mid
        else:
            hi = mid - 1
    return lo


@always_inline
def _is_punct(cp: Int, punct: I64P, npunct: Int) -> Bool:
    """split_pretokenize.mojo `is_list_punctuation`: ASCII punctuation or the crate's punctuation lists."""
    if cp < 0:
        return False
    if cp < 0x80:
        return (cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)
    return _in_ranges(punct, npunct, cp)


@always_inline
def _is_word(cp: Int, word: I64P, nword: Int) -> Bool:
    """split_pretokenize.mojo `is_word_char`: \\w (Alphabetic, marks, Nd, Pc, Join_Control)."""
    if cp < 0:
        return False
    if cp < 0x80:
        return (cp >= 48 and cp <= 57) or (cp >= 65 and cp <= 90) or (cp >= 97 and cp <= 122) or cp == 95
    if cp == 0x200C or cp == 0x200D:
        return True
    return _in_ranges(word, nword, cp)


@always_inline
def _prev_start(cls: U8P, lo: Int, b: Int) -> Int:
    """The character start before `b` in its section, or lo - 1."""
    var p = b - 1
    while p >= lo and (Int(cls[unsafe_offset=p]) & C_START) == 0:
        p -= 1
    return p


@always_inline
def _lookup(text: U8P, a: Int, e: Int, prefix: U8P, plen: Int, arena: U8P, toff: I64P, tlen: I64P, tid: I64P,
            buckets: I64P, mask: Int) -> Int:
    """The id of prefix[0:plen] + text[a:e] in the vocabulary (token_model.mojo `SpellingTable.find_joined`: the
    same hash, the same probe), or -1."""
    var h = FNV_OFFSET64
    for j in range(plen):
        h = (h ^ UInt64(prefix[unsafe_offset=j])) * FNV_PRIME64
    for j in range(a, e):
        h = (h ^ UInt64(text[unsafe_offset=j])) * FNV_PRIME64
    var slot = Int(h & UInt64(mask))
    var total = plen + e - a
    while Int(buckets[unsafe_offset=slot]) != 0:
        var entry = Int(buckets[unsafe_offset=slot]) - 1
        if Int(tlen[unsafe_offset=entry]) == total:
            var at = Int(toff[unsafe_offset=entry])
            var same = True
            for j in range(plen):
                if arena[unsafe_offset=at + j] != prefix[unsafe_offset=j]:
                    same = False
                    break
            if same:
                for j in range(a, e):
                    if arena[unsafe_offset=at + plen + j - a] != text[unsafe_offset=j]:
                        same = False
                        break
            if same:
                return Int(tid[unsafe_offset=entry])
        slot = (slot + 1) & mask
    return -1


@always_inline
def _replace_in_place(buf: U8P, at: Int, n: Int, pat: U8P, po: Int, pl: Int, ro: Int, rl: Int) -> Int:
    """Every non-overlapping occurrence of pat[po:po+pl], left to right, replaced by pat[ro:ro+rl] (rl <= pl, so the
    write never passes the read) in buf[at:at+n]; the new length."""
    var w = 0
    var r = 0
    while r < n:
        var hit = pl > 0 and r + pl <= n
        if hit:
            for j in range(pl):
                if buf[unsafe_offset=at + r + j] != pat[unsafe_offset=po + j]:
                    hit = False
                    break
        if hit:
            for j in range(rl):
                buf.unsafe_store(at + w + j, pat[unsafe_offset=ro + j])
            w += rl
            r += pl
        else:
            buf.unsafe_store(at + w, buf[unsafe_offset=at + r])
            w += 1
            r += 1
    return w


# ------------------------------------------------------------------ encode kernels


def wpg_class_kernel(text: U8P, n: Int64, sec_off: I64P, nsec: Int64, sec_fixed: I64P, punct: I64P, npunct: Int64,
                     word: I64P, nword: Int64, cls: U8P):
    """One thread per byte: its class word (module note, classes)."""
    var b = _gtid()
    if b >= Int(n):
        return
    var s = _section_of(sec_off, Int(nsec), b)
    var lo = Int(sec_off[unsafe_offset=s])
    var hi = Int(sec_off[unsafe_offset=s + 1])
    if Int(sec_fixed[unsafe_offset=s]) >= 0:
        cls.unsafe_store(b, UInt8(C_START | C_FIXED))
        return
    for k in range(1, 4):
        var a = b - k
        if a < lo:
            break
        var before = _decode_cp(text, a, hi)
        if before >= 0 and _width(before) > k:
            cls.unsafe_store(b, UInt8(0))
            return
    var cp = _decode_cp(text, b, hi)
    var bits = C_START
    if added_white_space(cp):
        bits |= C_WHITE
    if _is_punct(cp, punct, Int(npunct)):
        bits |= C_PUNCT
    if _is_word(cp, word, Int(nword)):
        bits |= C_WORD
    cls.unsafe_store(b, UInt8(bits))


def wpg_step_kernel(n: Int64, sec_off: I64P, nsec: Int64, cls: U8P, kind: Int64, behavior: Int64, rem_in: U8P,
                    bnd_in: U8P, rem_out: U8P, bnd_out: U8P):
    """One thread per byte: one pre-tokenizer step's removed and boundary flags (module note, steps)."""
    var b = _gtid()
    if b >= Int(n):
        return
    var c = Int(cls[unsafe_offset=b])
    var r = rem_in[unsafe_offset=b]
    var d = bnd_in[unsafe_offset=b]
    if (c & C_START) == 0 or r != 0 or (c & C_FIXED) != 0:
        rem_out.unsafe_store(b, r)
        bnd_out.unsafe_store(b, d)
        return
    var s = _section_of(sec_off, Int(nsec), b)
    var lo = Int(sec_off[unsafe_offset=s])
    var p = _prev_start(cls, lo, b)
    var same = p >= lo and rem_in[unsafe_offset=p] == 0 and d == 0
    var pc = Int(cls[unsafe_offset=p]) if p >= lo else 0
    var k = Int(kind)
    if k == WPG_WHITE_SPLIT:
        if (c & C_WHITE) != 0:
            r = 1
    elif k == WPG_WORDS:
        if (c & C_WHITE) != 0:
            r = 1
        elif same and (((c & C_WORD) != 0) != ((pc & C_WORD) != 0)):
            d = 1
    else:
        var m = (c & C_PUNCT) != 0
        var mp = (pc & C_PUNCT) != 0
        var how = Int(behavior)
        if how == SPLIT_REMOVED:
            if m:
                r = 1
        elif how == SPLIT_ISOLATED:
            if same and (m or mp):
                d = 1
        elif how == SPLIT_MERGED_WITH_PREVIOUS:
            if same and mp:
                d = 1
        elif how == SPLIT_MERGED_WITH_NEXT:
            if same and m:
                d = 1
        else:  # SPLIT_CONTIGUOUS
            if same and m != mp:
                d = 1
    rem_out.unsafe_store(b, r)
    bnd_out.unsafe_store(b, d)


def wpg_model_kernel(
    text: U8P, n: Int64, sec_off: I64P, nsec: Int64, sec_fixed: I64P, cls: U8P, rem: U8P, bnd: U8P, arena: U8P,
    toff: I64P, tlen: I64P, tid: I64P, buckets: I64P, mask: Int64, longest: Int64, prefix: U8P, plen: Int64,
    unk: Int64, max_chars: Int64, outi: I32P, cnt: I32P, st: I32P,
):
    """One thread per byte; the thread at a piece's first byte writes the piece's ids (module note, model)."""
    var b = _gtid()
    if b >= Int(n):
        return
    cnt.unsafe_store(b, Int32(0))
    var c = Int(cls[unsafe_offset=b])
    if (c & C_START) == 0 or rem[unsafe_offset=b] != 0:
        return
    var s = _section_of(sec_off, Int(nsec), b)
    var lo = Int(sec_off[unsafe_offset=s])
    var hi = Int(sec_off[unsafe_offset=s + 1])
    var p = _prev_start(cls, lo, b)
    if p >= lo and rem[unsafe_offset=p] == 0 and bnd[unsafe_offset=b] == 0:
        return  # inside a piece
    if (c & C_FIXED) != 0:
        outi.unsafe_store(b, Int32(sec_fixed[unsafe_offset=s]))
        cnt.unsafe_store(b, Int32(1))
        return
    var e = b + 1
    while e < hi:
        if (Int(cls[unsafe_offset=e]) & C_START) != 0 and (rem[unsafe_offset=e] != 0 or bnd[unsafe_offset=e] != 0):
            break
        e += 1
    # more than max_chars characters (the host's count: bytes that are not continuation bytes): the unk token alone
    var chars = 0
    var over = False
    for i in range(b, e):
        if (Int(text[unsafe_offset=i]) & 0xC0) != 0x80:
            chars += 1
            if chars > Int(max_chars):
                over = True
                break
    var k = 0
    var bad = over
    var start = b
    while not bad and start < e:
        var end = e
        var room = Int(longest) - (Int(plen) if start > b else 0)
        if room <= 0:
            end = start
        elif start + room < e:
            # the largest character start at or before start + room and after start
            var q = start + room
            while q > start and q < e and (Int(text[unsafe_offset=q]) & 0xC0) == 0x80:
                q -= 1
            end = q
        var found = -1
        while start < end:
            var id = _lookup(text, start, end, prefix, Int(plen) if start > b else 0, arena, toff, tlen, tid, buckets,
                             Int(mask))
            if id >= 0:
                found = id
                break
            # the start of the character that ends at `end`
            var q = end - 1
            while q > start and (Int(text[unsafe_offset=q]) & 0xC0) == 0x80:
                q -= 1
            end = q
        if found < 0:
            bad = True
        else:
            outi.unsafe_store(b + k, Int32(found))
            k += 1
            start = end
    if bad:
        if Int(unk) < 0:
            st.unsafe_store(S_FAIL, Int32(1))
            return
        outi.unsafe_store(b, Int32(unk))
        k = 1
    cnt.unsafe_store(b, Int32(k))


# ------------------------------------------------------------------ decode kernels


def wpg_decode_has_kernel(ids: I64P, nids: Int64, spell_len: I64P, nspell: Int64, has: I32P, st: I32P):
    """One thread per id: 1 when it has a spelling; a negative id records its position (the first by an atomic
    min) and has none."""
    var i = _gtid()
    if i >= Int(nids):
        return
    var id = Int(ids[unsafe_offset=i])
    var h = 0
    if id < 0:
        _ = Atomic.min(st.unsafe_offset(G_BAD), Int32(i))
    elif id < Int(nspell) and Int(spell_len[unsafe_offset=id]) >= 0:
        h = 1
    has.unsafe_store(i, Int32(h))


def wpg_decode_slot_kernel(ids: I64P, nids: Int64, spell_len: I64P, nspell: Int64, slot: I32P):
    """One thread per id: room for its text, its spelling's length plus one (a space), 0 without one."""
    var i = _gtid()
    if i >= Int(nids):
        return
    var id = Int(ids[unsafe_offset=i])
    var m = 0
    if id >= 0 and id < Int(nspell) and Int(spell_len[unsafe_offset=id]) >= 0:
        m = Int(spell_len[unsafe_offset=id]) + 1
    slot.unsafe_store(i, Int32(m))


def wpg_decode_text_kernel(
    ids: I64P, nids: Int64, spell_arena: U8P, spell_off: I64P, spell_len: I64P, nspell: Int64, rank: I32P,
    slot_at: I32P, mode: Int64, dprefix: U8P, dplen: Int64, cleanup: Int64, pat: U8P, pat_off: I64P, npat: Int64,
    scratch: U8P, lens: I32P,
):
    """One thread per id: its text in its slot and its length (module note, decode)."""
    var i = _gtid()
    if i >= Int(nids):
        return
    lens.unsafe_store(i, Int32(0))
    var id = Int(ids[unsafe_offset=i])
    if id < 0 or id >= Int(nspell) or Int(spell_len[unsafe_offset=id]) < 0:
        return
    var at = Int(slot_at[unsafe_offset=i])
    var so = Int(spell_off[unsafe_offset=id])
    var sl = Int(spell_len[unsafe_offset=id])
    var first = Int(rank[unsafe_offset=i]) == 0
    var w = 0
    var skip = 0
    if not first:
        if Int(mode) == WPG_DECODE_WORDPIECE:
            var starts = Int(dplen) <= sl
            if starts:
                for j in range(Int(dplen)):
                    if spell_arena[unsafe_offset=so + j] != dprefix[unsafe_offset=j]:
                        starts = False
                        break
            if starts:
                skip = Int(dplen)
            else:
                scratch.unsafe_store(at, UInt8(32))
                w = 1
        else:
            scratch.unsafe_store(at, UInt8(32))
            w = 1
    for j in range(skip, sl):
        scratch.unsafe_store(at + w, spell_arena[unsafe_offset=so + j])
        w += 1
    if Int(mode) == WPG_DECODE_WORDPIECE and Int(cleanup) != 0:
        for q in range(Int(npat) // 2):
            var po = Int(pat_off[unsafe_offset=2 * q])
            var pl = Int(pat_off[unsafe_offset=2 * q + 1]) - po
            var ro = Int(pat_off[unsafe_offset=2 * q + 1])
            var rl = Int(pat_off[unsafe_offset=2 * q + 2]) - ro
            w = _replace_in_place(scratch, at, w, pat, po, pl, ro, rl)
    lens.unsafe_store(i, Int32(w))


def wpg_decode_pack_kernel(nids: Int64, slot_at: I32P, lens: I32P, pfx: I32P, scratch: U8P, out_bytes: U8P):
    """One thread per id: its text to its place."""
    var i = _gtid()
    if i >= Int(nids):
        return
    var at = Int(slot_at[unsafe_offset=i])
    var to = Int(pfx[unsafe_offset=i])
    for j in range(Int(lens[unsafe_offset=i])):
        out_bytes.unsafe_store(to + j, scratch[unsafe_offset=at + j])


# ------------------------------------------------------------------ the table


struct WordPieceGpuTable(Movable):
    """A pipeline's device-resident words, uploaded once (module note, the table)."""

    var arena: DeviceBuffer[DType.uint8]
    var toff: DeviceBuffer[DType.int64]
    var tlen: DeviceBuffer[DType.int64]
    var tid: DeviceBuffer[DType.int64]
    var buckets: DeviceBuffer[DType.int64]
    var prefix: DeviceBuffer[DType.uint8]
    var punct: DeviceBuffer[DType.int64]
    var word: DeviceBuffer[DType.int64]
    var spell_arena: DeviceBuffer[DType.uint8]
    var spell_off: DeviceBuffer[DType.int64]
    var spell_len: DeviceBuffer[DType.int64]
    var dprefix: DeviceBuffer[DType.uint8]
    var pat: DeviceBuffer[DType.uint8]
    var pat_off: DeviceBuffer[DType.int64]
    var steps: List[Int]
    """(kind, behavior) per device step, in order."""
    var mask: Int
    var longest: Int
    var plen: Int
    var unk: Int
    var max_chars: Int
    var npunct: Int
    var nword: Int
    var nspell: Int
    var mode: Int
    var dplen: Int
    var cleanup: Bool
    var npat: Int

    def __init__(
        out self, ctx: DeviceContext, arena: List[UInt8], toff: List[Int], tlen: List[Int], tid: List[Int],
        buckets: List[Int], mask: Int, longest: Int, prefix: List[UInt8], unk: Int, max_chars: Int,
        punct: List[Int], word: List[Int], var steps: List[Int], spell_arena: List[UInt8], spell_off: List[Int],
        spell_len: List[Int], mode: Int, dprefix: List[UInt8], cleanup: Bool, pat: List[UInt8], pat_off: List[Int],
    ) raises:
        if len(toff) < 1 or len(buckets) < 1 or mask < 0 or len(steps) % 2 != 0 or len(pat_off) < 1:
            raise Error("tokenizer (gpu): invalid WordPiece table sizes")
        self.mask = mask
        self.longest = longest
        self.plen = len(prefix)
        self.unk = unk
        self.max_chars = max_chars
        self.npunct = len(punct) // 2
        self.nword = len(word) // 2
        self.nspell = len(spell_off)
        self.mode = mode
        self.dplen = len(dprefix)
        self.cleanup = cleanup
        self.npat = len(pat_off) - 1
        self.steps = steps^
        self.arena = ctx.enqueue_create_buffer[DType.uint8](max(len(arena), 1))
        self.toff = ctx.enqueue_create_buffer[DType.int64](len(toff))
        self.tlen = ctx.enqueue_create_buffer[DType.int64](len(tlen))
        self.tid = ctx.enqueue_create_buffer[DType.int64](len(tid))
        self.buckets = ctx.enqueue_create_buffer[DType.int64](len(buckets))
        self.prefix = ctx.enqueue_create_buffer[DType.uint8](max(len(prefix), 1))
        self.punct = ctx.enqueue_create_buffer[DType.int64](max(len(punct), 1))
        self.word = ctx.enqueue_create_buffer[DType.int64](max(len(word), 1))
        self.spell_arena = ctx.enqueue_create_buffer[DType.uint8](max(len(spell_arena), 1))
        self.spell_off = ctx.enqueue_create_buffer[DType.int64](max(len(spell_off), 1))
        self.spell_len = ctx.enqueue_create_buffer[DType.int64](max(len(spell_len), 1))
        self.dprefix = ctx.enqueue_create_buffer[DType.uint8](max(len(dprefix), 1))
        self.pat = ctx.enqueue_create_buffer[DType.uint8](max(len(pat), 1))
        self.pat_off = ctx.enqueue_create_buffer[DType.int64](len(pat_off))
        _up8(ctx, self.arena, Int(arena.unsafe_ptr()), len(arena))
        _up64(ctx, self.toff, Int(toff.unsafe_ptr()), len(toff))
        _up64(ctx, self.tlen, Int(tlen.unsafe_ptr()), len(tlen))
        _up64(ctx, self.tid, Int(tid.unsafe_ptr()), len(tid))
        _up64(ctx, self.buckets, Int(buckets.unsafe_ptr()), len(buckets))
        _up8(ctx, self.prefix, Int(prefix.unsafe_ptr()), len(prefix))
        _up64(ctx, self.punct, Int(punct.unsafe_ptr()), len(punct))
        _up64(ctx, self.word, Int(word.unsafe_ptr()), len(word))
        _up8(ctx, self.spell_arena, Int(spell_arena.unsafe_ptr()), len(spell_arena))
        _up64(ctx, self.spell_off, Int(spell_off.unsafe_ptr()), len(spell_off))
        _up64(ctx, self.spell_len, Int(spell_len.unsafe_ptr()), len(spell_len))
        _up8(ctx, self.dprefix, Int(dprefix.unsafe_ptr()), len(dprefix))
        _up8(ctx, self.pat, Int(pat.unsafe_ptr()), len(pat))
        _up64(ctx, self.pat_off, Int(pat_off.unsafe_ptr()), len(pat_off))
        # The caller's host lists are read by the copies above until the context runs them.
        ctx.synchronize()


comptime WordPieceGpuPtr = MutPointer[WordPieceGpuTable, MutUntrackedOrigin]


def _table(handle: Int) raises -> WordPieceGpuPtr:
    if handle == 0:
        raise Error("tokenizer (gpu): the WordPiece tables are not loaded on the device")
    return WordPieceGpuPtr(unsafe_from_address=handle)


def wordpiece_gpu_store(var table: WordPieceGpuTable) -> Int:
    """The table kept in this image's heap; its handle word."""
    var slot = unsafe_alloc[WordPieceGpuTable](1)
    slot.unsafe_write(table^)
    return Int(slot)


def wordpiece_gpu_free(handle: Int) raises:
    """The device buffers and the table released."""
    var table = _table(handle)
    table.unsafe_deinit_pointee()
    table.unsafe_free()


def wordpiece_gpu_decodes(handle: Int) raises -> Bool:
    """Whether the file's decoder has a device body."""
    return _table(handle)[].mode != WPG_DECODE_HOST


# ------------------------------------------------------------------ the calls


def wordpiece_gpu_encode(handle: Int, text: List[UInt8], sec_off: List[Int], sec_fixed: List[Int]) raises -> List[Int]:
    """The ids of the sections (module note, encode): `text` holds them back to back, section s is
    text[sec_off[s] : sec_off[s + 1]], an added token's one placeholder byte with its id in sec_fixed[s] (-1 for
    text). Uploaded once, every step on the device, the ids and the state words read back once."""
    var table = _table(handle)
    ref t = table[]
    var n = len(text)
    var nsec = len(sec_fixed)
    if n == 0 or nsec == 0:
        return List[Int]()
    if len(sec_off) != nsec + 1 or sec_off[nsec] != n:
        raise Error("tokenizer (gpu): the section words do not cover the text")
    var ctx = bpe_gpu_ctx()
    var nblk = _blocks(n)
    var d_text = ctx.enqueue_create_buffer[DType.uint8](n)
    var d_off = ctx.enqueue_create_buffer[DType.int64](nsec + 1)
    var d_fixed = ctx.enqueue_create_buffer[DType.int64](nsec)
    var cls = ctx.enqueue_create_buffer[DType.uint8](n)
    var rem_a = ctx.enqueue_create_buffer[DType.uint8](n)
    var bnd_a = ctx.enqueue_create_buffer[DType.uint8](n)
    var rem_b = ctx.enqueue_create_buffer[DType.uint8](n)
    var bnd_b = ctx.enqueue_create_buffer[DType.uint8](n)
    var outi = ctx.enqueue_create_buffer[DType.int32](n)
    var cnt = ctx.enqueue_create_buffer[DType.int32](n)
    var pfx = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var packed = ctx.enqueue_create_buffer[DType.int32](n)
    var d_st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    _up8(ctx, d_text, Int(text.unsafe_ptr()), n)
    _up64(ctx, d_off, Int(sec_off.unsafe_ptr()), nsec + 1)
    _up64(ctx, d_fixed, Int(sec_fixed.unsafe_ptr()), nsec)
    d_st.enqueue_fill(Int32(0))
    rem_a.enqueue_fill(UInt8(0))
    bnd_a.enqueue_fill(UInt8(0))
    ctx.enqueue_function[wpg_class_kernel](
        _p8(d_text), Int64(n), _p64(d_off), Int64(nsec), _p64(d_fixed), _p64(t.punct), Int64(t.npunct),
        _p64(t.word), Int64(t.nword), _p8(cls), grid_dim=nblk, block_dim=BPE_TPB,
    )
    var flip = False
    for k in range(len(t.steps) // 2):  # driver-loop: over the file's pre-tokenizer steps
        if flip:
            ctx.enqueue_function[wpg_step_kernel](
                Int64(n), _p64(d_off), Int64(nsec), _p8(cls), Int64(t.steps[2 * k]), Int64(t.steps[2 * k + 1]),
                _p8(rem_b), _p8(bnd_b), _p8(rem_a), _p8(bnd_a), grid_dim=nblk, block_dim=BPE_TPB,
            )
        else:
            ctx.enqueue_function[wpg_step_kernel](
                Int64(n), _p64(d_off), Int64(nsec), _p8(cls), Int64(t.steps[2 * k]), Int64(t.steps[2 * k + 1]),
                _p8(rem_a), _p8(bnd_a), _p8(rem_b), _p8(bnd_b), grid_dim=nblk, block_dim=BPE_TPB,
            )
        flip = not flip
    var rem = _p8(rem_b) if flip else _p8(rem_a)
    var bnd = _p8(bnd_b) if flip else _p8(bnd_a)
    ctx.enqueue_function[wpg_model_kernel](
        _p8(d_text), Int64(n), _p64(d_off), Int64(nsec), _p64(d_fixed), _p8(cls), rem, bnd, _p8(t.arena),
        _p64(t.toff), _p64(t.tlen), _p64(t.tid), _p64(t.buckets), Int64(t.mask), Int64(t.longest), _p8(t.prefix),
        Int64(t.plen), Int64(t.unk), Int64(t.max_chars), _p32(outi), _p32(cnt), _p32(d_st),
        grid_dim=nblk, block_dim=BPE_TPB,
    )
    var sums = scan_queued(ctx, _p32(cnt), _p32(pfx), _p32(d_st), n)
    ctx.enqueue_function[gpu_pack_kernel](_p32(cnt), _p32(pfx), _p32(outi), _p32(packed), Int64(n),
                                          grid_dim=nblk, block_dim=BPE_TPB)
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    var h_ids = List[Int32](length=n, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_st.unsafe_ptr())), src_buf=d_st)
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_ids.unsafe_ptr())), src_buf=packed)
    ctx.synchronize()
    _ = sums^
    _ = len(text)
    _ = len(sec_off)
    _ = len(sec_fixed)
    _ = d_text^
    _ = d_off^
    _ = d_fixed^
    _ = cls^
    _ = rem_a^
    _ = bnd_a^
    _ = rem_b^
    _ = bnd_b^
    _ = outi^
    _ = cnt^
    _ = pfx^
    _ = packed^
    _ = d_st^
    if h_st[S_FAIL] != Int32(0):
        raise Error("tokenizer: model WordPiece: its unk_token is not in the vocabulary, and a piece needs it")
    var total = Int(h_st[S_TOTAL])
    if total < 0 or total > n:
        raise Error("tokenizer (gpu): the device encode returned " + String(total) + " ids for " + String(n) + " bytes")
    var ids = List[Int](capacity=total)
    for i in range(total):  # the finished ids widened (the call's PACK step)
        ids.append(Int(h_ids[i]))
    return ids^


def wordpiece_gpu_decode(handle: Int, ids: List[Int]) raises -> List[UInt8]:
    """The ids' text (module note, decode): uploaded once, every step on the device, the bytes read back once. A
    negative id is refused by value and position, as the host refuses it."""
    var table = _table(handle)
    ref t = table[]
    var nids = len(ids)
    if nids == 0:
        return List[UInt8]()
    var ctx = bpe_gpu_ctx()
    var nblk = _blocks(nids)
    var d_ids = ctx.enqueue_create_buffer[DType.int64](nids)
    var has = ctx.enqueue_create_buffer[DType.int32](nids)
    var rank = ctx.enqueue_create_buffer[DType.int32](nids + 1)
    var slot = ctx.enqueue_create_buffer[DType.int32](nids)
    var slot_at = ctx.enqueue_create_buffer[DType.int32](nids + 1)
    var lens = ctx.enqueue_create_buffer[DType.int32](nids)
    var pfx = ctx.enqueue_create_buffer[DType.int32](nids + 1)
    var d_st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    _up64(ctx, d_ids, Int(ids.unsafe_ptr()), nids)
    d_st.enqueue_fill(Int32(0))
    ctx.enqueue_function[gpu_state_init_kernel](_p32(d_st), grid_dim=1, block_dim=1)  # small-launch(one state word)
    ctx.enqueue_function[wpg_decode_has_kernel](_p64(d_ids), Int64(nids), _p64(t.spell_len), Int64(t.nspell),
                                                _p32(has), _p32(d_st), grid_dim=nblk, block_dim=BPE_TPB)
    var rank_sums = scan_queued(ctx, _p32(has), _p32(rank), _p32(d_st), nids)
    ctx.enqueue_function[wpg_decode_slot_kernel](_p64(d_ids), Int64(nids), _p64(t.spell_len), Int64(t.nspell),
                                                 _p32(slot), grid_dim=nblk, block_dim=BPE_TPB)
    var slot_sums = scan_queued(ctx, _p32(slot), _p32(slot_at), _p32(d_st), nids)
    var h_room = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_room.unsafe_ptr())), src_buf=d_st)
    ctx.synchronize()
    _ = rank_sums^
    _ = slot_sums^
    if h_room[G_BAD] != G_NONE:
        var at = Int(h_room[G_BAD])
        if at < 0 or at >= nids:
            raise Error("RuntimeError: tokenizer (gpu) decode reported position " + String(at))
        raise Error("ValueError: id " + String(ids[at]) + " at position " + String(at) + " is negative")
    var room = Int(h_room[S_TOTAL])
    var scratch = ctx.enqueue_create_buffer[DType.uint8](max(room, 1))
    var d_out = ctx.enqueue_create_buffer[DType.uint8](max(room, 1))
    ctx.enqueue_function[wpg_decode_text_kernel](
        _p64(d_ids), Int64(nids), _p8(t.spell_arena), _p64(t.spell_off), _p64(t.spell_len), Int64(t.nspell),
        _p32(rank), _p32(slot_at), Int64(t.mode), _p8(t.dprefix), Int64(t.dplen), Int64(1) if t.cleanup else Int64(0),
        _p8(t.pat), _p64(t.pat_off), Int64(t.npat), _p8(scratch), _p32(lens), grid_dim=nblk, block_dim=BPE_TPB,
    )
    var sums = scan_queued(ctx, _p32(lens), _p32(pfx), _p32(d_st), nids)
    ctx.enqueue_function[wpg_decode_pack_kernel](Int64(nids), _p32(slot_at), _p32(lens), _p32(pfx), _p8(scratch),
                                                 _p8(d_out), grid_dim=nblk, block_dim=BPE_TPB)
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_st.unsafe_ptr())), src_buf=d_st)
    ctx.synchronize()
    _ = sums^
    var total = Int(h_st[S_TOTAL])
    if total < 0 or total > room:
        raise Error("tokenizer (gpu): " + String(total) + " decoded bytes do not fit " + String(room))
    var result = List[UInt8](length=max(total, 1), fill=UInt8(0))
    if total > 0:
        ctx.enqueue_copy(dst_ptr=U8P(unsafe_from_address=Int(result.unsafe_ptr())),
                         src_buf=d_out.create_sub_buffer[DType.uint8](0, total))
        ctx.synchronize()
    result.resize(total, UInt8(0))
    _ = len(ids)
    _ = d_ids^
    _ = has^
    _ = rank^
    _ = slot^
    _ = slot_at^
    _ = lens^
    _ = pfx^
    _ = d_st^
    _ = scratch^
    _ = d_out^
    return result^
