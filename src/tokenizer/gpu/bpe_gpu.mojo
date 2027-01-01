# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BPE ENCODE AND DECODE ON THE GPU, EVERY VENDOR (lane vdf-parallel, 2026-11-24;
addenda 2 and 3 of the vd-functions briefs). Training is tokenizer/gpu/bpe_train_gpu.mojo, over this file's per-byte
pre-tokenizer.

The `device="gpu"` side of `mojolearn.tokenizer.BpeTokenizer`: the same token ids, id for id, as
the host column (`tokenizer/encoding.mojo` `BpeTokenizer.encode_bytes` / `decode_bytes`), on CUDA,
HIP and Metal. Everything here is integer work (byte compares, an FNV-1a hash, rank compares,
integer prefix sums), so the ids do not depend on the order threads run in: there is no fold whose
order could move a bit, and the host column is unchanged.

THE PRE-TOKENIZER IS PARALLEL PER BYTE. The host scans the space-led pattern left to right
(`tokenizer/impl/pretokenize.mojo` `pretoken_end`, leftmost-first over seven alternatives). With
possessive runs that scan has a LOCAL characterization, which three per-byte kernels compute:

  units  (`gpu_unit_kernel`): every byte that is not a UTF-8 continuation byte starts a unit; a
         continuation byte belongs to the unit of the nearest earlier non-continuation byte (at most
         3 back) when that byte decodes (the host `decode_codepoint`, bounded by the segment end)
         to a sequence that reaches it, else it is a one-byte invalid unit. Each unit gets its class:
         letter L, number N, other O (`[^\\s\\p{L}\\p{N}]`), space S, invalid X.
  starts (`gpu_start_kernel`): a unit p (previous unit q in the same segment) starts a pre-token iff
     * p is the first unit of its segment;
     * p is X; or p is L/N/O and q is X, or q is S other than U+0020 (a U+0020 just before an
       L/N/O unit is the optional leading space of its run: ` ?\\p{L}++` and the rest), or q has
       another class (except a letter right after an apostrophe that starts a contraction
       `'(?:[sdmt]|ll|ve|re)` covering it), or q is a letter that ends a contraction;
     * p is S and q is not S (a whitespace run starts), or p is the last unit of a run of two or
       more that does not reach the end of the segment (`\\s+(?!\\S)` leaves the last codepoint
       for the next pre-token: alternative 7, or the leading space of the next run).
     An apostrophe starts a contraction only where a pre-token starts at it: its previous unit is
     not O and not U+0020, or it is the segment's first unit.
  pieces (`gpu_merge_kernel`): a start's pre-token runs to the next start or the document end; one
         thread per pre-token runs the host `bpe_append` loop (merge the lowest-rank adjacent pair
         until none has a rank) over the device rank table (the host `RankTable` hash and probe).
  words  (`_encode_long_words`): a pre-token of more than PIECE_WALK bytes is left out of that launch and
         merged by many threads (next section).

NO THREAD'S WORK GROWS WITH THE TEXT. Whatever the bytes are (a genome, base64, one repeated byte), a launch is
short: a thread looks at a few neighbours of its byte, merges one pre-token of at most PIECE_WALK bytes, or walks one
part of WORD_PART bytes of a long word; the one-threadgroup passes read the parts' (or blocks') few words each.

ONE LONG WORD IN PARTS. The pieces that start in one part of the word are one thread's. The scan of `bpe_append` merges
the pair of the lowest rank r, the leftmost of them; a round here does in one step every merge the scan would do before
its choice becomes a pair of another rank:
  1. While the pairs of rank r are merged left to right, a pair that a merge makes is longer than the token r stands for,
     so it never has rank r itself: the pairs of rank r are those of the round's start, less the ones whose left piece a
     merge has just taken. Which are taken is the three-state machine of train/bpe_rule.mojo (ONE WORD IN MANY PARTS), a
     pair of rank r in the place of the pair (left, right): a scan over the parts gives each its state.
  2. The scan goes on to the next pair of rank r unless a merge made a pair of a LOWER rank, which it would then take
     first. So each merge's two new pairs are looked up (`gpu_word_cut_kernel`), the leftmost merge that made a lower one
     is found IN ITS WORD, and that word's round stops behind it (`gpu_word_merge_kernel`). In a table whose ranks rise
     with its merges there is none, and a round does every merge of its rank.
WHY THE IDS ARE THE SCAN'S, also where parts and runs meet:
  a. Runs. Two pairs of rank r overlap when they share a piece (`aaa`, or x y z with xy = yz = token r). The scan takes the
     left one and the right one has lost its left piece: in a run of k pairs of rank r in a row it merges the 1st, 3rd,
     5th ... pair, the parity of the pair's place in the run, wherever the parts cut the run. That is the machine's
     LINK_OPEN / LINK_DONE: a piece opens a merge when its pair has rank r and the piece before it does not.
  b. Borders. The pair of a part's last piece with the first piece of the next part that holds one is the left part's
     (`gpu_word_rank_kernel` looks it up across the border). A part's map of the three states is constant once a pair
     of another rank breaks its last run, else the run's parity (`gpu_word_links_kernel`); maps compose associatively,
     so the state before every part is their prefix in any grouping (`gpu_links_kernel`). A merge whose halves lie in
     two parts is written by the left one, and the right one drops its first piece when the state before it is
     LINK_OPEN; a part that holds nothing maps every state to itself and is passed over.
  c. A lower rank made. A merge makes two pairs: with the piece before it as the scan then has it (the round's token
     when the merge before ended there, else the piece as it was; across a border, the tail of the part before) and
     with the piece after it as it stood. Every merge's two are looked up; the smallest start of a merge that made one
     below r is the word's cut. Merges up to the cut are the scan's (nothing below r existed before them), the scan's
     next choice is that lower pair, and it is the word's lowest at the next round, which takes it. No other word is
     held back: words are encoded alone, so the order across words does not reach the ids.
THE ROUNDS END. A round with a rank merges at least the leftmost pair of that rank in the word that holds it (no cut
lies before it). In a table whose ranks rise with its merges (a pair a merge makes ranks above the token it made, as in
every trained table) no cut happens and each round's rank is above the last, so the rounds are at most the distinct
ranks the long words merge, never more than the table's tokens. In a table whose ranks do not rise a round may stop at
its first merge: the rounds are then at most the merges, at most the long words' bytes. A round is six launches; the
state is read back after 8, 16, 32 and then every 64 rounds.

SEGMENTS. A document is encoded alone (`encode_batch`); with `allow_endoftext=True` every
`<|endoftext|>` inside a document is its own piece (the eot id) and ends the text before it, as the
host splits and encodes the segments independently (`\\s++$` means end of SEGMENT). The literal
cannot overlap itself, so every byte offset where it matches is an occurrence (the host's leftmost
search finds the same set); a match never crosses a document end.

PACKING. Per-byte id counts, an integer exclusive scan (the scan kernels of
`tokenizer/fast/bpe_device.mojo`, shared, not copied), then one thread per pre-token copies its ids
to its place: every document's ids back to back, each document's count, the total. Whether the
merge kernel met a long word is one word, copied back with the call's last wait; only a text that
holds one then merges its parts (their sizes and the end of their rounds are read back too) and
packs again. Each part of a long word packs like a pre-token.

DECODE is a gather: per id its byte length (the eot literal for the eot id; an id outside
[0, n_vocab) is recorded, the FIRST such position by an atomic min, and refused after the call in
the host's words), a scan, a per-id copy. The ids may already be on the device (consumed in place).

TRANSFERS (addendum 3): the rank table, the Unicode class tables and the eot literal are uploaded
once per tokenizer (`BpeGpuTable`); host text is uploaded once per call by view; ids that are already
device-resident are read in place; the result (ids or bytes, counts, the state words) is read back
once, after the last kernel. No host step inside the call touches the data.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.neural_context import process_ctx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from tokenizer.encoding import BpeTokenizer, DISALLOWED_SPECIAL_TEXT
from tokenizer.impl.ranks import pair_priority
from tokenizer.impl.unicode_class import UnicodeClasses
from tokenizer.fast.bpe_device import (
    BPE_TPB, BPE_RT, S_FAIL, S_TOTAL, S_LEN, FNV_OFFSET64, FNV_PRIME64, bpe_scan_block_kernel, bpe_scan_sums_kernel,
    bpe_scan_add_kernel,
)
from tokenizer.train.bpe_rule import (
    LINKS_ALWAYS, LINKS_SAME, LINK_DONE, LINK_NONE, LINK_OPEN, WORD_PART, links_apply, links_from_start, links_then,
)

comptime I32P = MutPointer[Int32, MutAnyOrigin]
comptime I64P = MutPointer[Int64, MutAnyOrigin]
comptime U8P = MutPointer[UInt8, MutAnyOrigin]

# Unit classes (the pre-tokenizer's), stored one byte per input byte.
comptime CL_L = 0
comptime CL_N = 1
comptime CL_O = 2
comptime CL_S = 3
comptime CL_X = 4
comptime CL_SPAN = 5  # a byte of an `<|endoftext|>` occurrence (allow_endoftext=True)

#: decode's state word: the first id position outside [0, n_vocab) (the scan kernels own S_TOTAL,
#: the merge kernel S_FAIL; slot 6 is free in this path's state words)
comptime G_BAD = 6
#: encode's state word, in the same free slot: 1 when the text holds an `<|endoftext|>` (gpu_eot_match_kernel)
comptime G_SPECIAL = 6
comptime G_NONE = Int32(2147483647)

#: The longest pre-token one thread merges; a longer one is a long word. The walk over L bytes is at most L - 1 merges,
#: each a scan of at most L kept ranks, a shift of at most 2 L words and two look-ups of at most L bytes: under 3 L^2
#: steps, 790,000 at 512, a few ms on one GPU thread in the worst case, and a launch whose every thread holds such a
#: piece still ends in a fraction of a second. At 4096 it would be 50 million steps on one thread. Below the bound the
#: walk is also the cheaper way: a long word's rounds cost six launches of some microseconds each per rank it merges,
#: whatever its length. Every token of more bytes than this is looked up by the ids of its two parts
#: (`RankTable.wide_joins`), never by its bytes.
comptime PIECE_WALK: Int = 512
#: The bytes of a token one thread copies in one launch of decode: some microseconds a thread, and a vocabulary whose
#: tokens are all shorter (a trained one) decodes in one launch; a token of a megabyte takes 256 launches, each as short.
comptime DECODE_WALK: Int = 4096
#: tflag of a long word's first byte, set by the merge kernel (1 a pre-token, 2 an `<|endoftext|>` or an added token).
comptime T_LONG: Int = 3


# ------------------------------------------------------------------ device helpers


from core.launch_words import launch_tid as _gtid


@always_inline
def _blocks(count: Int) -> Int:
    return (count + BPE_TPB - 1) // BPE_TPB if count > 0 else 1


@always_inline
def _doc_of(offs: I64P, ndocs: Int, b: Int) -> Int:
    """The document holding byte `b`: the largest d < ndocs with offs[d] <= b (empty documents
    share their offset with the next one and are skipped by `<=`)."""
    var lo = 0
    var hi = ndocs - 1
    while lo < hi:
        var mid = (lo + hi + 1) // 2
        if Int(offs[unsafe_offset=mid]) <= b:
            lo = mid
        else:
            hi = mid - 1
    return lo


@always_inline
def _in_span(mflag: U8P, allow: Bool, lo: Int, b: Int, elen: Int) -> Bool:
    """Byte `b` lies inside an `<|endoftext|>` occurrence of its document."""
    if not allow:
        return False
    var j = max(lo, b - elen + 1)
    while j <= b:
        if mflag[unsafe_offset=j] != 0:
            return True
        j += 1
    return False


@always_inline
def _limit(mflag: U8P, allow: Bool, hi: Int, b: Int) -> Int:
    """The end of byte `b`'s segment as seen by a decode or a contraction at `b` (which reads at
    most 3 bytes on): the document end, or an occurrence starting within 3 bytes after `b`."""
    if allow:
        for j in range(1, 4):
            if b + j < hi and mflag[unsafe_offset=b + j] != 0:
                return b + j
    return hi


@always_inline
def _cont(c: Int) -> Bool:
    return c >= 0x80 and c <= 0xBF


@always_inline
def _decode_cp(text: U8P, i: Int, n: Int) -> Int:
    """`decode_codepoint`'s codepoint at `i` in a segment ending at `n` (-1 for invalid)."""
    var c = Int(text[unsafe_offset=i])
    if c < 0x80:
        return c
    if c >= 0xC2 and c <= 0xDF and i + 1 < n:
        var b1 = Int(text[unsafe_offset=i + 1])
        if b1 >= 0x80 and b1 <= 0xBF:
            return ((c & 0x1F) << 6) | (b1 & 0x3F)
        return -1
    if c >= 0xE0 and c <= 0xEF and i + 2 < n:
        var b1 = Int(text[unsafe_offset=i + 1])
        var b2 = Int(text[unsafe_offset=i + 2])
        var lo = 0xA0 if c == 0xE0 else 0x80
        var hi = 0x9F if c == 0xED else 0xBF
        if b1 >= lo and b1 <= hi and b2 >= 0x80 and b2 <= 0xBF:
            return ((c & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
        return -1
    if c >= 0xF0 and c <= 0xF4 and i + 3 < n:
        var b1 = Int(text[unsafe_offset=i + 1])
        var b2 = Int(text[unsafe_offset=i + 2])
        var b3 = Int(text[unsafe_offset=i + 3])
        var lo = 0x90 if c == 0xF0 else 0x80
        var hi = 0x8F if c == 0xF4 else 0xBF
        if b1 >= lo and b1 <= hi and b2 >= 0x80 and b2 <= 0xBF and b3 >= 0x80 and b3 <= 0xBF:
            return ((c & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F)
        return -1
    return -1


@always_inline
def _width(cp: Int) -> Int:
    """The byte width of a valid codepoint's UTF-8 form (1 for invalid: a one-byte unit)."""
    if cp < 0 or cp < 0x80:
        return 1
    if cp < 0x800:
        return 2
    if cp < 0x10000:
        return 3
    return 4


@always_inline
def _in_ranges(tab: I64P, nranges: Int, cp: Int) -> Bool:
    """`UnicodeClasses._in`: binary search over `[lo0, hi0, lo1, hi1, ...]`."""
    var lo = 0
    var hi = nranges - 1
    while lo <= hi:
        var mid = (lo + hi) // 2
        if cp < Int(tab[unsafe_offset=2 * mid]):
            hi = mid - 1
        elif cp > Int(tab[unsafe_offset=2 * mid + 1]):
            lo = mid + 1
        else:
            return True
    return False


@always_inline
def _class(cp: Int, letters: I64P, nl: Int, numbers: I64P, nn: Int, spaces: I64P, ns: Int) -> Int:
    """The pre-tokenizer's class of a codepoint: `_in_class`'s ASCII map, then the pinned tables,
    tried in `pretoken_end`'s order (letter, number, space, else other)."""
    if cp < 0:
        return CL_X
    if cp < 0x80:
        if (cp >= 0x41 and cp <= 0x5A) or (cp >= 0x61 and cp <= 0x7A):
            return CL_L
        if cp >= 0x30 and cp <= 0x39:
            return CL_N
        if cp == 0x20 or (cp >= 0x09 and cp <= 0x0D):
            return CL_S
        return CL_O
    if _in_ranges(letters, nl, cp):
        return CL_L
    if _in_ranges(numbers, nn, cp):
        return CL_N
    if _in_ranges(spaces, ns, cp):
        return CL_S
    return CL_O


@always_inline
def _prev_unit(ustart: U8P, ucls: U8P, lo: Int, b: Int) -> Int:
    """The start of the unit before byte `b` in its segment, or -1 at the segment's start (the
    document start, or the byte after an `<|endoftext|>` occurrence)."""
    if b <= lo:
        return -1
    if ucls[unsafe_offset=b - 1] == UInt8(CL_SPAN):
        return -1
    var j = b - 1
    while j >= max(lo, b - 4):
        if ustart[unsafe_offset=j] != 0:
            return j
        j -= 1
    return -1


@always_inline
def _apostrophe_starts(text: U8P, ustart: U8P, ucls: U8P, lo: Int, a: Int) -> Bool:
    """A pre-token starts AT the apostrophe unit `a` (so its contraction alternative is tried):
    its previous unit is not O (an O run would hold it) and not U+0020 (the space would lead an O
    run holding it)."""
    var q = _prev_unit(ustart, ucls, lo, a)
    if q < 0:
        return True
    var kq = Int(ucls[unsafe_offset=q])
    if kq == CL_O:
        return False
    if kq == CL_S:
        return Int(text[unsafe_offset=q]) != 0x20
    return True


@always_inline
def _contraction_end(text: U8P, ustart: U8P, ucls: U8P, mflag: U8P, allow: Bool, lo: Int, hi: Int, a: Int) -> Int:
    """`_contraction_end` at the apostrophe `a` where a pre-token starts at it, else -1."""
    if a < lo or Int(text[unsafe_offset=a]) != 0x27 or ucls[unsafe_offset=a] == UInt8(CL_SPAN):
        return -1
    if not _apostrophe_starts(text, ustart, ucls, lo, a):
        return -1
    var n = _limit(mflag, allow, hi, a)
    if a + 1 >= n:
        return -1
    var c1 = Int(text[unsafe_offset=a + 1])
    if c1 == 0x73 or c1 == 0x64 or c1 == 0x6D or c1 == 0x74:  # s d m t
        return a + 2
    if a + 2 >= n:
        return -1
    var c2 = Int(text[unsafe_offset=a + 2])
    if (c1 == 0x6C and c2 == 0x6C) or (c1 == 0x76 and c2 == 0x65) or (c1 == 0x72 and c2 == 0x65):  # ll ve re
        return a + 3
    return -1


@always_inline
def _rank(
    text: U8P, at: Int, cnt: Int, arena: U8P, toff: I64P, tlen: I64P, buckets: I64P, tmask: Int, longest: Int,
) -> Int:
    """`RankTable.rank` on the device: the same FNV-1a hash, the same linear probe, the same answer for a key longer
    than every token."""
    if cnt <= 0 or cnt > longest:
        return -1
    var h = FNV_OFFSET64
    for i in range(cnt):
        h = (h ^ UInt64(text[unsafe_offset=at + i])) * FNV_PRIME64
    var s = Int(h & UInt64(tmask))
    var probes = 0
    while probes <= tmask:
        var bk = Int(buckets[unsafe_offset=s])
        if bk == 0:
            return -1
        var id = bk - 1
        if Int(tlen[unsafe_offset=id]) == cnt:
            var o = Int(toff[unsafe_offset=id])
            var eq = True
            for i in range(cnt):
                if arena[unsafe_offset=o + i] != text[unsafe_offset=at + i]:
                    eq = False
                    break
            if eq:
                return id
        s = (s + 1) & tmask
        probes += 1
    return -1


@always_inline
def _merge_rank(r: Int, x_len: Int, prio: I64P, left: I64P, pstart: I64P, pairs: Int64) -> Int:
    """`RankTable.pair_rank` on the device: the rank at which a piece of `x_len` bytes and the one after it merge, whose
    join is token `r` (-1: none). Without the pair rule the token's id is its rank."""
    if pairs == 0 or r < 0:
        return r
    for q in range(Int(pstart[unsafe_offset=r]), Int(pstart[unsafe_offset=r + 1])):
        var p = pair_priority(r, x_len, Int(left[unsafe_offset=q]), Int(prio[unsafe_offset=q]))
        if p >= 0:
            return p
    return -1


# ------------------------------------------------------------------ encode kernels


def gpu_eot_match_kernel(text: U8P, offs: I64P, ndocs: Int64, n: Int64, eot: U8P, elen: Int64, mflag: U8P, st: I32P):
    """One thread per byte: an `<|endoftext|>` occurrence starts here, inside one document (st[G_SPECIAL] 1 when there
    is one: every thread that writes the word writes the same value)."""
    var b = _gtid()
    if b >= Int(n):
        return
    var d = _doc_of(offs, Int(ndocs), b)
    var hi = Int(offs[unsafe_offset=d + 1])
    var m = Int(elen)
    var hit = m > 0 and b + m <= hi
    if hit:
        for k in range(m):
            if text[unsafe_offset=b + k] != eot[unsafe_offset=k]:
                hit = False
                break
    mflag.unsafe_store(b, UInt8(1) if hit else UInt8(0))
    if hit:
        st.unsafe_store(G_SPECIAL, Int32(1))


def gpu_unit_kernel(
    text: U8P, offs: I64P, ndocs: Int64, n: Int64, mflag: U8P, elen: Int64, allow: Int64,
    letters: I64P, nl: Int64, numbers: I64P, nn: Int64, spaces: I64P, ns: Int64,
    ustart: U8P, ulen: U8P, ucls: U8P,
):
    """One thread per byte: does a unit (a codepoint, or one invalid byte) start here, its byte
    width and its class (see the module docstring)."""
    var b = _gtid()
    if b >= Int(n):
        return
    var on = allow != 0
    var d = _doc_of(offs, Int(ndocs), b)
    var lo = Int(offs[unsafe_offset=d])
    var hi = Int(offs[unsafe_offset=d + 1])
    if _in_span(mflag, on, lo, b, Int(elen)):
        ustart.unsafe_store(b, UInt8(0))
        ulen.unsafe_store(b, UInt8(1))
        ucls.unsafe_store(b, UInt8(CL_SPAN))
        return
    var c = Int(text[unsafe_offset=b])
    if _cont(c):
        # The nearest earlier non-continuation byte of this segment, at most 3 back.
        var j = b - 1
        var lead = -1
        while j >= max(lo, b - 3):
            if _in_span(mflag, on, lo, j, Int(elen)):
                break
            if not _cont(Int(text[unsafe_offset=j])):
                lead = j
                break
            j -= 1
        if lead >= 0:
            var cp = _decode_cp(text, lead, _limit(mflag, on, hi, lead))
            if cp >= 0 and lead + _width(cp) > b:
                ustart.unsafe_store(b, UInt8(0))
                ulen.unsafe_store(b, UInt8(1))
                ucls.unsafe_store(b, UInt8(CL_X))
                return
        ustart.unsafe_store(b, UInt8(1))
        ulen.unsafe_store(b, UInt8(1))
        ucls.unsafe_store(b, UInt8(CL_X))
        return
    var cp = _decode_cp(text, b, _limit(mflag, on, hi, b))
    ustart.unsafe_store(b, UInt8(1))
    ulen.unsafe_store(b, UInt8(_width(cp)))
    ucls.unsafe_store(b, UInt8(_class(cp, letters, Int(nl), numbers, Int(nn), spaces, Int(ns))))


def gpu_start_kernel(
    text: U8P, offs: I64P, ndocs: Int64, n: Int64, mflag: U8P, allow: Int64,
    ustart: U8P, ulen: U8P, ucls: U8P, tflag: U8P,
):
    """One thread per byte: 1 where a pre-token starts, 2 where an `<|endoftext|>` occurrence
    starts (its piece is the eot id), 0 elsewhere (see the module docstring for the rule)."""
    var b = _gtid()
    if b >= Int(n):
        return
    var on = allow != 0
    var k = Int(ucls[unsafe_offset=b])
    if k == CL_SPAN:
        tflag.unsafe_store(b, UInt8(2) if mflag[unsafe_offset=b] != 0 else UInt8(0))
        return
    if ustart[unsafe_offset=b] == 0:
        tflag.unsafe_store(b, UInt8(0))
        return
    var d = _doc_of(offs, Int(ndocs), b)
    var lo = Int(offs[unsafe_offset=d])
    var hi = Int(offs[unsafe_offset=d + 1])
    var q = _prev_unit(ustart, ucls, lo, b)
    var start = False
    if k == CL_X:
        start = True
    elif k == CL_S:
        if q < 0 or Int(ucls[unsafe_offset=q]) != CL_S:
            start = True
        else:
            var nb = b + Int(ulen[unsafe_offset=b])
            var has_next = nb < hi and not (on and mflag[unsafe_offset=nb] != 0)
            start = has_next and Int(ucls[unsafe_offset=nb]) != CL_S
    elif q < 0:
        start = True
    else:
        var kq = Int(ucls[unsafe_offset=q])
        if kq == CL_X:
            start = True
        elif kq == CL_S:
            start = Int(text[unsafe_offset=q]) != 0x20
        elif kq != k:
            # A letter right after an apostrophe whose contraction covers it continues that
            # contraction; any other change of class starts a pre-token.
            start = not (k == CL_L and kq == CL_O and q == b - 1
                and _contraction_end(text, ustart, ucls, mflag, on, lo, hi, q) > b)
        elif k == CL_L:
            # Same class: a run continues, unless the previous letter ends a contraction.
            start = (_contraction_end(text, ustart, ucls, mflag, on, lo, hi, q - 1) == b
                or _contraction_end(text, ustart, ucls, mflag, on, lo, hi, q - 2) == b)
    tflag.unsafe_store(b, UInt8(1) if start else UInt8(0))


@always_inline
def _merge_run(
    src: U8P, lo0: Int, hi0: Int, arena: U8P, toff: I64P, tlen: I64P, buckets: I64P, tm: Int, longest: Int, prio: I64P,
    left: I64P, pstart: I64P, pairs: Int64, bnd: I32P, outi: I32P, at: Int, st: I32P,
) -> Int:
    """The merge loop of `bpe_append` over the bytes [lo0, hi0) of `src`, at most PIECE_WALK of them (the lowest-rank
    adjacent pair merged until none has a rank; with `pairs` the pair rule, `_merge_rank`): its ids written at
    outi[at ...], their count returned. At bnd[2 lo0 ...] live the plen + 1 boundaries, then the rank of each pair of
    neighbours (at most plen - 1), kept until a merge beside it changes it."""
    var bo = 2 * lo0
    var plen = hi0 - lo0
    if plen <= 0:
        return 0
    for i in range(plen + 1):
        bnd.unsafe_store(bo + i, Int32(lo0 + i))
    var nb = plen + 1
    var ro = bo + nb
    for k in range(nb - 2):
        var r = _rank(src, lo0 + k, 2, arena, toff, tlen, buckets, tm, longest)
        bnd.unsafe_store(ro + k, Int32(_merge_rank(r, 1, prio, left, pstart, pairs)))
    while nb > 2:
        var best_rank = -1
        var best_at = -1
        for k in range(nb - 2):
            var r = Int(bnd[unsafe_offset=ro + k])
            if r >= 0 and (best_at < 0 or r < best_rank):
                best_rank = r
                best_at = k
        if best_at < 0:
            break
        for k in range(best_at + 1, nb - 1):
            bnd.unsafe_store(bo + k, bnd[unsafe_offset=bo + k + 1])
        for k in range(best_at + 1, nb - 3):
            bnd.unsafe_store(ro + k, bnd[unsafe_offset=ro + k + 1])
        nb -= 1
        for k in range(max(best_at - 1, 0), min(best_at + 1, nb - 2)):  # the pairs on the merged piece's two sides
            var lo = Int(bnd[unsafe_offset=bo + k])
            var r = _rank(src, lo, Int(bnd[unsafe_offset=bo + k + 2]) - lo, arena, toff, tlen, buckets, tm, longest)
            bnd.unsafe_store(ro + k, Int32(_merge_rank(r, Int(bnd[unsafe_offset=bo + k + 1]) - lo, prio, left, pstart, pairs)))
    for k in range(nb - 1):
        var lo = Int(bnd[unsafe_offset=bo + k])
        var id = _rank(src, lo, Int(bnd[unsafe_offset=bo + k + 1]) - lo, arena, toff, tlen, buckets, tm, longest)
        if id < 0:
            st.unsafe_store(S_FAIL, Int32(1))
            id = 0
        outi.unsafe_store(at + k, Int32(id))
    return nb - 1


def gpu_merge_kernel(
    text: U8P, offs: I64P, ndocs: Int64, n: Int64, tflag: U8P, arena: U8P, toff: I64P, tlen: I64P,
    buckets: I64P, tmask: Int64, eot_id: Int64, bnd: I32P, outi: I32P, cnt: I32P, st: I32P,
    prio: I64P, left: I64P, pstart: I64P, pairs: Int64, whole_first: Int64, byte_id: I64P, cbuf: U8P,
    missing: Int64, unk: Int64, longest: Int64, long: I32P,
):
    """One thread per byte; a thread whose byte starts a piece runs `bpe_append` over it (the
    lowest-rank adjacent pair merged until none has a rank) and writes its ids at outi[b ...] and
    their count at cnt[b]; every other byte writes count 0. An `<|endoftext|>` piece is the eot id.
    The piece's boundary list lives at bnd[2b ...] (pieces are disjoint and at least one byte
    long, so the ranges [2b, 2b + len + 1) are disjoint). With `pairs` the host's pair rule
    (tokenizer/impl/ranks.mojo `pair_priority`, `prio` / `left` per merge, `pstart` per id) ranks a
    pair, and the whole piece is looked up first only with `whole_first`; without it `prio` / `left` /
    `pstart` are never read. A BYTE WITH NO TOKEN (`missing`, the host's `RankTable.missing_bytes`;
    `byte_id` the single bytes' ids, -1 for none): 1 dropped, the bytes either side joining (the piece's
    known bytes packed at cbuf[b ...], a range no other piece touches); 2 the `unk` id for each such
    byte, 3 one `unk` id for each run of them (fuse_unk), the known runs between merged alone. 0: every
    byte has a token and `byte_id` / `cbuf` are never read. A piece of more than PIECE_WALK bytes is only
    marked: its first byte T_LONG in `tflag`, and 1 in `long` (`_encode_long_words` merges it); `longest` is
    the bytes of the longest token."""
    var b = _gtid()
    if b >= Int(n):
        return
    var t = Int(tflag[unsafe_offset=b])
    if t == 0:
        cnt.unsafe_store(b, Int32(0))
        return
    if t == 2:
        outi.unsafe_store(b, Int32(eot_id))
        cnt.unsafe_store(b, Int32(1))
        return
    var d = _doc_of(offs, Int(ndocs), b)
    var hi = Int(offs[unsafe_offset=d + 1])
    var e = b + 1
    while e < hi and tflag[unsafe_offset=e] == 0 and e - b <= PIECE_WALK:
        e += 1
    var plen = e - b
    if plen > PIECE_WALK:
        tflag.unsafe_store(b, UInt8(T_LONG))  # still a start to the threads that read it meanwhile
        cnt.unsafe_store(b, Int32(0))
        long.unsafe_store(0, Int32(1))
        return
    var tm = Int(tmask)
    var top = Int(longest)
    if whole_first != 0:
        var whole = _rank(text, b, plen, arena, toff, tlen, buckets, tm, top)
        if whole >= 0:
            outi.unsafe_store(b, Int32(whole))
            cnt.unsafe_store(b, Int32(1))
            return
    if missing == 0:
        var c0 = _merge_run(text, b, e, arena, toff, tlen, buckets, tm, top, prio, left, pstart, pairs, bnd, outi, b,
                            st)
        cnt.unsafe_store(b, Int32(c0))
        return
    if missing == 1:
        var k = 0
        for i in range(b, e):
            if byte_id[unsafe_offset=Int(text[unsafe_offset=i])] >= 0:
                cbuf.unsafe_store(b + k, text[unsafe_offset=i])
                k += 1
        var c1 = _merge_run(cbuf, b, b + k, arena, toff, tlen, buckets, tm, top, prio, left, pstart, pairs, bnd, outi,
                            b, st)
        cnt.unsafe_store(b, Int32(c1))
        return
    var total = 0
    var i = b
    while i < e:
        if byte_id[unsafe_offset=Int(text[unsafe_offset=i])] >= 0:
            var j = i + 1
            while j < e and byte_id[unsafe_offset=Int(text[unsafe_offset=j])] >= 0:
                j += 1
            total += _merge_run(text, i, j, arena, toff, tlen, buckets, tm, top, prio, left, pstart, pairs, bnd, outi,
                                b + total, st)
            i = j
        else:
            var j = i + 1
            while j < e and byte_id[unsafe_offset=Int(text[unsafe_offset=j])] < 0:
                j += 1
            var reps = 1 if missing == 3 else j - i
            for _ in range(reps):
                outi.unsafe_store(b + total, Int32(unk))
                total += 1
            i = j
    cnt.unsafe_store(b, Int32(total))


def gpu_pack_kernel(cnt: I32P, pfx: I32P, outi: I32P, packed: I32P, n: Int64):
    """One thread per byte: a piece's ids to their place in the packed stream (documents in order,
    pieces in byte order)."""
    var b = _gtid()
    if b >= Int(n):
        return
    var c = Int(cnt[unsafe_offset=b])
    var at = Int(pfx[unsafe_offset=b])
    for j in range(c):
        packed.unsafe_store(at + j, outi[unsafe_offset=b + j])


def gpu_doc_counts_kernel(offs: I64P, pfx: I32P, counts: I64P, ndocs: Int64):
    """One thread per document: its id count, the scan's difference over its bytes."""
    var d = _gtid()
    if d >= Int(ndocs):
        return
    counts.unsafe_store(d, Int64(pfx[unsafe_offset=Int(offs[unsafe_offset=d + 1])] - pfx[unsafe_offset=Int(offs[unsafe_offset=d])]))


# ------------------------------------------------------------------ one long word in parts (module note)
#
# A part is WORD_PART bytes of a long word. The trainer (bpe_train_gpu.mojo) splits its long pre-tokens with the same
# list and joins the parts' states with the same kernel (`split_words`, `gpu_links_kernel`).

#: `ends` bits of a part.
comptime PART_FIRST: Int = 1
comptime PART_LAST: Int = 2


def gpu_cut_runpos_kernel(flag: I32P, pfx: I32P, n: Int64, runpos: I32P):
    """One thread per byte: run r's first byte at runpos[r]."""
    var b = _gtid()
    if b >= Int(n):
        return
    if flag[unsafe_offset=b] != 0:
        runpos.unsafe_store(Int(pfx[unsafe_offset=b]), Int32(b))


def gpu_split_count_kernel(lens: I32P, m: Int64, over: Int64, cnt: I32P):
    """One thread per item: the parts it is split into; 0 for one of at most `over` bytes, which is not."""
    var k = _gtid()
    if k >= Int(m):
        return
    var n = Int(lens[unsafe_offset=k])
    cnt.unsafe_store(k, Int32((n + WORD_PART - 1) // WORD_PART) if n > Int(over) else Int32(0))


def gpu_split_list_kernel(
    pfx: I32P, off: I64P, lens: I32P, m: Int64, parts: Int64, item: I32P, at: I32P, plen: I32P, ends: I32P,
):
    """One thread per part: its item (the last whose first part is not behind it), its bytes, its place in the item."""
    var c = _gtid()
    if c >= Int(parts):
        return
    var lo = 0
    var hi = Int(m) - 1
    while lo < hi:
        var mid = (lo + hi + 1) // 2
        if Int(pfx[unsafe_offset=mid]) <= c:
            lo = mid
        else:
            hi = mid - 1
    var skip = (c - Int(pfx[unsafe_offset=lo])) * WORD_PART
    var left = Int(lens[unsafe_offset=lo]) - skip
    item.unsafe_store(c, Int32(lo))
    at.unsafe_store(c, Int32(Int(off[unsafe_offset=lo]) + skip))
    plen.unsafe_store(c, Int32(min(left, WORD_PART)))
    ends.unsafe_store(c, Int32((PART_FIRST if skip == 0 else 0) | (PART_LAST if left <= WORD_PART else 0)))


def gpu_links_kernel(
    held: I32P, ends: I32P, links: I32P, link: I32P, before: I32P, after: I32P, go: I32P, gate: Int64, parts: Int64,
):
    """ONE threadgroup of BPE_RT threads over the parts (`held[c]` the pieces part c holds now, `links[c]` its map of
    states): `link[c]` the state before part c, `before[c]` / `after[c]` the nearest parts of its word on each side
    that hold a piece, -1 for none. Nothing is done when go[gate] is 0. Each thread joins a stretch of parts, the
    stretches are joined in threadgroup memory from the left (states, last part seen) and from the right (first part
    seen; -2 where a word ends before one), and each thread walks its stretch again. A word's first part always holds
    a piece, so what is seen from the left never comes from the word before."""
    var tid = Int(thread_idx.x)
    if go[unsafe_offset=Int(gate)] == 0:
        return
    var np = Int(parts)
    var per = (np + BPE_RT - 1) // BPE_RT
    var lo = min(tid * per, np)
    var hi = min(lo + per, np)
    var sm = stack_allocation[BPE_RT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var sb = stack_allocation[BPE_RT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var sa = stack_allocation[BPE_RT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var m = LINKS_SAME
    var b = -1
    var a = -1
    for c in range(lo, hi):
        m = links_then(m, Int(links[unsafe_offset=c]))
        if held[unsafe_offset=c] != 0:
            b = c
            if a == -1:
                a = c
        elif a == -1 and (Int(ends[unsafe_offset=c]) & PART_LAST) != 0:
            a = -2
    sm[unsafe_offset=tid] = Int32(m)
    sb[unsafe_offset=tid] = Int32(b)
    sa[unsafe_offset=tid] = Int32(a)
    barrier()
    var off = 1
    while off < BPE_RT:
        var nm = Int(sm[unsafe_offset=tid])
        var nb = Int(sb[unsafe_offset=tid])
        var na = Int(sa[unsafe_offset=tid])
        if tid >= off:
            nm = links_then(Int(sm[unsafe_offset=tid - off]), nm)
            if nb < 0:
                nb = Int(sb[unsafe_offset=tid - off])
        if na == -1 and tid + off < BPE_RT:
            na = Int(sa[unsafe_offset=tid + off])
        barrier()
        sm[unsafe_offset=tid] = Int32(nm)
        sb[unsafe_offset=tid] = Int32(nb)
        sa[unsafe_offset=tid] = Int32(na)
        barrier()
        off *= 2
    var state = LINK_NONE
    b = -1
    if tid > 0:
        state = links_apply(Int(sm[unsafe_offset=tid - 1]), LINK_NONE)
        b = Int(sb[unsafe_offset=tid - 1])
    for c in range(lo, hi):
        var first = (Int(ends[unsafe_offset=c]) & PART_FIRST) != 0
        link.unsafe_store(c, Int32(LINK_NONE if first else state))
        before.unsafe_store(c, Int32(-1 if first else b))
        state = links_apply(Int(links[unsafe_offset=c]), state)
        if held[unsafe_offset=c] != 0:
            b = c
    a = -1
    if tid + 1 < BPE_RT:
        a = Int(sa[unsafe_offset=tid + 1])
    var c = hi - 1
    while c >= lo:
        var last = (Int(ends[unsafe_offset=c]) & PART_LAST) != 0
        after.unsafe_store(c, Int32(-1 if last or a < 0 else a))
        if held[unsafe_offset=c] != 0:
            a = c
        elif last:
            a = -2
        c -= 1


# The encoder's long words. Part c of a word starts at byte at[c] and is blen[c] bytes. The nt[c] pieces that start in it:
# the ends of their bytes at bnd[2 at[c] ...], the rank of each with the piece after it (-1: they do not merge, -2: to be
# looked up) at bnd[2 at[c] + blen[c] ...], their ids at outi[at[c] ...]; the first piece starts at head[c].

# state words of the rounds
comptime W_GO: Int = 0  # 1 while a pair may merge
comptime W_RANK: Int = 1  # the round's rank
comptime W_TOKEN: Int = 2  # the token the round's rank makes
# Where, in each word, the leftmost merge that made a pair of a lower rank starts (G_NONE: no such merge) is the word's
# entry of `wcut`: a cut holds back only its own word.


@always_inline
def _wide_token(x: Int, y: Int, joins: I64P, njoins: Int) -> Int:
    """The token of more than PIECE_WALK bytes whose two parts are the tokens x and y, -1 when there is none
    (`RankTable.wide_joins`, by binary search)."""
    var key = (Int64(x) << 32) | Int64(y)
    var lo = 0
    var hi = njoins
    while lo < hi:
        var mid = (lo + hi) // 2
        if joins[unsafe_offset=2 * mid] < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < njoins and joins[unsafe_offset=2 * lo] == key:
        return Int(joins[unsafe_offset=2 * lo + 1])
    return -1


@always_inline
def _joined(
    src: U8P, lo: Int, mid: Int, hi: Int, x: Int, y: Int, byte_id: I64P, missing: Int64, arena: U8P, toff: I64P,
    tlen: I64P, buckets: I64P, tm: Int, longest: Int, joins: I64P, njoins: Int,
) -> Int:
    """The token the pieces [lo, mid) (id x) and [mid, hi) (id y) of `src` make together, -1 for none. With `missing` 2
    or 3 a byte with no token is a piece of its own that never merges."""
    if hi - lo > longest:
        return -1
    if missing >= 2 and (byte_id[unsafe_offset=Int(src[unsafe_offset=lo])] < 0 or byte_id[unsafe_offset=Int(src[unsafe_offset=mid])] < 0):
        return -1
    if hi - lo > PIECE_WALK:
        return _wide_token(x, y, joins, njoins)
    return _rank(src, lo, hi - lo, arena, toff, tlen, buckets, tm, longest)


def gpu_word_flag_kernel(tflag: U8P, want: Int64, n: Int64, flag: I32P):
    """One thread per byte: 1 where `tflag` is `want`, or is set at all with `want` 0."""
    var b = _gtid()
    if b >= Int(n):
        return
    var t = Int(tflag[unsafe_offset=b])
    var on = t == Int(want) if want != 0 else t != 0
    flag.unsafe_store(b, Int32(1) if on else Int32(0))


def gpu_word_list_kernel(
    tflag: U8P, all_pfx: I32P, all_pos: I32P, long_pfx: I32P, n: Int64, woff: I64P, wlen: I32P,
):
    """One thread per byte: the long word that starts here, its first byte and its length (to the next piece's start)."""
    var b = _gtid()
    var m = Int(n)
    if b >= m or Int(tflag[unsafe_offset=b]) != T_LONG:
        return
    var next = Int(all_pfx[unsafe_offset=b]) + 1
    var end = Int(all_pos[unsafe_offset=next]) if next < Int(all_pfx[unsafe_offset=m]) else m
    var i = Int(long_pfx[unsafe_offset=b])
    woff.unsafe_store(i, Int64(b))
    wlen.unsafe_store(i, Int32(end - b))


def gpu_word_differs_kernel(
    text: U8P, arena: U8P, toff: I64P, tlen: I64P, token: Int64, item: I32P, at: I32P, blen: I32P, woff: I64P,
    wlen: I32P, parts: Int64, differs: U8P,
):
    """One thread per part of a word as long as `token`: 1 for the word when a byte differs from the token's."""
    var c = _gtid()
    if c >= Int(parts):
        return
    var w = Int(item[unsafe_offset=c])
    var t = Int(token)
    if Int(wlen[unsafe_offset=w]) != Int(tlen[unsafe_offset=t]):
        return
    var from_byte = Int(at[unsafe_offset=c])
    var token_at = Int(toff[unsafe_offset=t]) + from_byte - Int(woff[unsafe_offset=w])
    for i in range(Int(blen[unsafe_offset=c])):
        if text[unsafe_offset=from_byte + i] != arena[unsafe_offset=token_at + i]:
            differs.unsafe_store(w, UInt8(1))
            return


def gpu_word_whole_kernel(
    tlen: I64P, token: Int64, woff: I64P, wlen: I32P, words: Int64, differs: U8P, outi: I32P, cnt: I32P,
):
    """One thread per word: a word that is `token` gets its id and is done (length 0)."""
    var w = _gtid()
    if w >= Int(words) or Int(wlen[unsafe_offset=w]) != Int(tlen[unsafe_offset=Int(token)]):
        return
    if differs[unsafe_offset=w] != 0:
        differs.unsafe_store(w, UInt8(0))
        return
    var b = Int(woff[unsafe_offset=w])
    outi.unsafe_store(b, Int32(token))
    cnt.unsafe_store(b, Int32(1))
    wlen.unsafe_store(w, Int32(0))


def gpu_word_keep_kernel(
    text: U8P, tflag: U8P, all_pfx: I32P, all_pos: I32P, byte_id: I64P, n: Int64, keep: I32P,
):
    """One thread per byte: 1 for a byte of a long word that has a token."""
    var b = _gtid()
    if b >= Int(n):
        return
    var o = Int(all_pfx[unsafe_offset=b + 1]) - 1
    var on = o >= 0 and Int(tflag[unsafe_offset=Int(all_pos[unsafe_offset=o])]) == T_LONG and byte_id[unsafe_offset=Int(text[unsafe_offset=b])] >= 0
    keep.unsafe_store(b, Int32(1) if on else Int32(0))


def gpu_word_drop_kernel(
    text: U8P, keep: I32P, kpfx: I32P, all_pfx: I32P, all_pos: I32P, n: Int64, cbuf: U8P,
):
    """One thread per byte: the kept bytes of a long word back to back from the word's first byte on."""
    var b = _gtid()
    if b >= Int(n) or keep[unsafe_offset=b] == 0:
        return
    var w = Int(all_pos[unsafe_offset=Int(all_pfx[unsafe_offset=b + 1]) - 1])
    cbuf.unsafe_store(w + Int(kpfx[unsafe_offset=b]) - Int(kpfx[unsafe_offset=w]), text[unsafe_offset=b])


def gpu_word_kept_kernel(woff: I64P, kpfx: I32P, words: Int64, wlen: I32P):
    """One thread per word: its length without the dropped bytes."""
    var w = _gtid()
    if w >= Int(words):
        return
    var b = Int(woff[unsafe_offset=w])
    wlen.unsafe_store(w, kpfx[unsafe_offset=b + Int(wlen[unsafe_offset=w])] - kpfx[unsafe_offset=b])


def gpu_word_pieces_kernel(
    src: U8P, item: I32P, at: I32P, blen: I32P, woff: I64P, parts: Int64, byte_id: I64P, missing: Int64, unk: Int64,
    arena: U8P, toff: I64P, tlen: I64P, buckets: I64P, tmask: Int64, longest: Int64, bnd: I32P, outi: I32P, head: I32P,
    nt: I32P, st: I32P,
):
    """One thread per part: its bytes as pieces of one byte, every rank to be looked up. A byte with no token is the
    `unk` id; with `missing` 3 only the first of a run of them is a piece, and it covers the others."""
    var c = _gtid()
    if c >= Int(parts):
        return
    var a = Int(at[unsafe_offset=c])
    var bl = Int(blen[unsafe_offset=c])
    var word = Int(woff[unsafe_offset=Int(item[unsafe_offset=c])])
    var base = 2 * a
    var w = 0
    for i in range(a, a + bl):
        var id: Int
        if missing >= 2 and byte_id[unsafe_offset=Int(src[unsafe_offset=i])] < 0:
            if missing == 3 and i > word and byte_id[unsafe_offset=Int(src[unsafe_offset=i - 1])] < 0:
                if w > 0:
                    bnd.unsafe_store(base + w - 1, Int32(i + 1))
                continue
            id = Int(unk)
        else:
            id = _rank(src, i, 1, arena, toff, tlen, buckets, Int(tmask), Int(longest))
            if id < 0:
                st.unsafe_store(S_FAIL, Int32(1))
                id = 0
        if w == 0:
            head.unsafe_store(c, Int32(i))
        bnd.unsafe_store(base + w, Int32(i + 1))
        bnd.unsafe_store(base + bl + w, Int32(-2))
        outi.unsafe_store(a + w, Int32(id))
        w += 1
    nt.unsafe_store(c, Int32(w))


def gpu_word_rank_kernel(
    src: U8P, at: I32P, blen: I32P, parts: Int64, bnd: I32P, outi: I32P, head: I32P, nt: I32P, after: I32P, seen: I32P,
    touched: I32P, low: I32P, ws: I32P, byte_id: I64P, missing: Int64, arena: U8P, toff: I64P, tlen: I64P,
    buckets: I64P, tmask: Int64, longest: Int64, joins: I64P, njoins: Int64, prio: I64P, left: I64P, pstart: I64P,
    pairs: Int64,
):
    """One thread per part: the ranks the last round changed, and the part's lowest in low[c] (G_NONE: no pair merges).
    The pair of the last piece with the next part's first is this part's; `seen[c]` is where that next piece ended when
    the rank was looked up. A part nothing happened to keeps its answer. `after` is of the last round's start, and a
    part that lost its only piece then is followed by one that kept its first (the piece after a merge's second half
    is never one itself), so one step further is enough."""
    var c = _gtid()
    if c >= Int(parts) or ws[unsafe_offset=W_GO] == 0:
        return
    var n = Int(nt[unsafe_offset=c])
    if n == 0:
        low.unsafe_store(c, G_NONE)
        return
    var a = Int(after[unsafe_offset=c])
    if a >= 0 and nt[unsafe_offset=a] == 0:
        a = Int(after[unsafe_offset=a])
    var next_end = -1
    if a >= 0:
        next_end = Int(bnd[unsafe_offset=2 * Int(at[unsafe_offset=a])])
    if touched[unsafe_offset=c] == 0 and Int(seen[unsafe_offset=c]) == next_end:
        return
    var ids = Int(at[unsafe_offset=c])
    var e0 = 2 * ids
    var r0 = e0 + Int(blen[unsafe_offset=c])
    var best = G_NONE
    var lo = Int(head[unsafe_offset=c])
    for j in range(n):
        var mid = Int(bnd[unsafe_offset=e0 + j])
        var r = Int(bnd[unsafe_offset=r0 + j])
        var last = j + 1 == n
        if r == -2 or (last and Int(seen[unsafe_offset=c]) != next_end):
            r = -1
            var hi = next_end if last else Int(bnd[unsafe_offset=e0 + j + 1])
            if hi >= 0:
                var y = Int(outi[unsafe_offset=Int(at[unsafe_offset=a])]) if last else Int(outi[unsafe_offset=ids + j + 1])
                r = _merge_rank(
                    _joined(src, lo, mid, hi, Int(outi[unsafe_offset=ids + j]), y, byte_id, missing, arena, toff, tlen, buckets,
                            Int(tmask), Int(longest), joins, Int(njoins)),
                    mid - lo, prio, left, pstart, pairs)
            bnd.unsafe_store(r0 + j, Int32(r))
        if r >= 0 and Int32(r) < best:
            best = Int32(r)
        lo = mid
    seen.unsafe_store(c, Int32(next_end))
    touched.unsafe_store(c, Int32(0))
    low.unsafe_store(c, best)


def gpu_word_round_kernel(low: I32P, ws: I32P, parts: Int64, wcut: I32P, words: Int64):
    """ONE threadgroup of BPE_RT threads: the round's rank, the lowest of all parts; none left ends the rounds. Every
    word's cut is set to none. A thread reads parts / BPE_RT words and writes words / BPE_RT: below 2^31 bytes of text
    (positions are int32) at most 8192 and 16384."""
    var tid = Int(thread_idx.x)
    if ws[unsafe_offset=W_GO] == 0:
        return
    var nw = Int(words)
    var wper = (nw + BPE_RT - 1) // BPE_RT
    for w in range(min(tid * wper, nw), min(tid * wper + wper, nw)):
        wcut.unsafe_store(w, G_NONE)
    var np = Int(parts)
    var per = (np + BPE_RT - 1) // BPE_RT
    var lo = min(tid * per, np)
    var sh = stack_allocation[BPE_RT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var best = G_NONE
    for c in range(lo, min(lo + per, np)):
        if low[unsafe_offset=c] < best:
            best = low[unsafe_offset=c]
    sh[unsafe_offset=tid] = best
    barrier()
    var half = BPE_RT // 2
    while half > 0:
        if tid < half and sh[unsafe_offset=tid + half] < sh[unsafe_offset=tid]:
            sh[unsafe_offset=tid] = sh[unsafe_offset=tid + half]
        barrier()
        half //= 2
    if tid != 0:
        return
    if sh[unsafe_offset=0] == G_NONE:
        ws.unsafe_store(W_GO, Int32(0))
        return
    ws.unsafe_store(W_RANK, sh[unsafe_offset=0])


@always_inline
def _rank_state(ranks: I32P, r0: Int, first: Int, n: Int, r: Int32, start: Int) -> Int:
    """The state after the pieces first .. n - 1 of a part, `start` the one before them: a piece after an open one is the
    second half of a merge; any other is open when its pair with the next has the round's rank."""
    var state = start
    for j in range(first, n):
        if state == LINK_OPEN:
            state = LINK_DONE
        elif ranks[unsafe_offset=r0 + j] == r:
            state = LINK_OPEN
        else:
            state = LINK_NONE
    return state


def gpu_word_links_kernel(
    src: U8P, at: I32P, blen: I32P, ends: I32P, parts: Int64, bnd: I32P, outi: I32P, head: I32P, nt: I32P, after: I32P,
    low: I32P, ws: I32P, links: I32P, tail: I32P, tail_id: I32P, byte_id: I64P, missing: Int64, arena: U8P, toff: I64P,
    tlen: I64P, buckets: I64P, tmask: Int64, longest: Int64, joins: I64P, njoins: Int64,
):
    """One thread per part: its map of states for the round's rank, its last piece as the next part must see it, and,
    from a part that holds the rank, the token it makes (every such part finds the same one)."""
    var c = _gtid()
    if c >= Int(parts) or ws[unsafe_offset=W_GO] == 0:
        return
    var n = Int(nt[unsafe_offset=c])
    if n == 0:
        links.unsafe_store(c, Int32(LINKS_SAME))
        return
    var ids = Int(at[unsafe_offset=c])
    var e0 = 2 * ids
    var r0 = e0 + Int(blen[unsafe_offset=c])
    tail.unsafe_store(c, bnd[unsafe_offset=e0 + n - 2] if n > 1 else head[unsafe_offset=c])
    tail_id.unsafe_store(c, outi[unsafe_offset=ids + n - 1])
    var r = ws[unsafe_offset=W_RANK]
    var k = n - 1  # the pairs before piece k's down to here have the rank
    var map: Int
    if low[unsafe_offset=c] == r:
        while k > 0 and bnd[unsafe_offset=r0 + k - 1] == r:
            k -= 1
    var free = _rank_state(bnd, r0, k, n, r, LINK_NONE)
    if k > 0:
        map = free * LINKS_ALWAYS
    else:
        map = free | (_rank_state(bnd, r0, 0, n, r, LINK_OPEN) << 2) | (free << 4)
    if (Int(ends[unsafe_offset=c]) & PART_FIRST) != 0:
        map = links_from_start(map)
    links.unsafe_store(c, Int32(map))
    if low[unsafe_offset=c] != r:
        return
    var lo = Int(head[unsafe_offset=c])
    for j in range(n):
        var mid = Int(bnd[unsafe_offset=e0 + j])
        if bnd[unsafe_offset=r0 + j] == r:
            var hi: Int
            var y: Int
            if j + 1 < n:
                hi = Int(bnd[unsafe_offset=e0 + j + 1])
                y = Int(outi[unsafe_offset=ids + j + 1])
            else:
                var a = Int(after[unsafe_offset=c])
                if nt[unsafe_offset=a] == 0:
                    a = Int(after[unsafe_offset=a])
                hi = Int(bnd[unsafe_offset=2 * Int(at[unsafe_offset=a])])
                y = Int(outi[unsafe_offset=Int(at[unsafe_offset=a])])
            ws.unsafe_store(W_TOKEN, Int32(
                _joined(src, lo, mid, hi, Int(outi[unsafe_offset=ids + j]), y, byte_id, missing, arena, toff, tlen, buckets,
                        Int(tmask), Int(longest), joins, Int(njoins))))
            return
        lo = mid


def gpu_word_cut_kernel(
    src: U8P, at: I32P, blen: I32P, parts: Int64, bnd: I32P, outi: I32P, head: I32P, nt: I32P, link: I32P, before: I32P,
    low: I32P, ws: I32P, tail: I32P, tail_id: I32P, byte_id: I64P, missing: Int64, arena: U8P, toff: I64P, tlen: I64P,
    buckets: I64P, tmask: Int64, longest: Int64, joins: I64P, njoins: Int64, prio: I64P, left: I64P, pstart: I64P,
    pairs: Int64, item: I32P, wcut: I32P,
):
    """One thread per part: the two pairs each merge of the round makes, as the scan would meet them: with the piece
    before it (the round's token itself when the merge before ended there), and with the piece after it as it stood. A
    rank below the round's marks that merge: the smallest start of such a one in its word's `wcut` (an atomic min)."""
    var c = _gtid()
    if c >= Int(parts) or ws[unsafe_offset=W_GO] == 0:
        return
    var cut_at = wcut.unsafe_offset(Int(item[unsafe_offset=c]))
    var n = Int(nt[unsafe_offset=c])
    var r = ws[unsafe_offset=W_RANK]
    var state = Int(link[unsafe_offset=c])
    if n == 0 or (low[unsafe_offset=c] != r and state == LINK_NONE):
        return
    var ids = Int(at[unsafe_offset=c])
    var e0 = 2 * ids
    var r0 = e0 + Int(blen[unsafe_offset=c])
    var token = Int(ws[unsafe_offset=W_TOKEN])
    var size = Int(tlen[unsafe_offset=token])
    var tm = Int(tmask)
    var top = Int(longest)
    var nj = Int(njoins)
    var old_lo = -1  # the piece before, as it was
    var old_id = -1
    if before[unsafe_offset=c] >= 0:
        old_lo = Int(tail[unsafe_offset=Int(before[unsafe_offset=c])])
        old_id = Int(tail_id[unsafe_offset=Int(before[unsafe_offset=c])])
    var lo = Int(head[unsafe_offset=c])
    for j in range(n):
        var hi = Int(bnd[unsafe_offset=e0 + j])
        var id = Int(outi[unsafe_offset=ids + j])
        if state == LINK_OPEN:
            state = LINK_DONE
        else:
            if state == LINK_DONE:
                var t = _joined(src, lo - size, lo, hi, token, id, byte_id, missing, arena, toff, tlen, buckets, tm, top,
                                joins, nj)
                var q = _merge_rank(t, size, prio, left, pstart, pairs)
                if q >= 0 and Int32(q) < r:
                    _ = Atomic.min(cut_at, Int32(lo - size))
            if bnd[unsafe_offset=r0 + j] == r:
                var x_lo = old_lo
                var x = old_id
                if state == LINK_DONE:
                    x_lo = lo - size
                    x = token
                if x_lo >= 0:
                    var t = _joined(src, x_lo, lo, lo + size, x, token, byte_id, missing, arena, toff, tlen, buckets, tm,
                                    top, joins, nj)
                    var q = _merge_rank(t, lo - x_lo, prio, left, pstart, pairs)
                    if q >= 0 and Int32(q) < r:
                        _ = Atomic.min(cut_at, Int32(lo))
                state = LINK_OPEN
            else:
                state = LINK_NONE
        if low[unsafe_offset=c] != r and state == LINK_NONE:
            return
        old_lo = lo
        old_id = id
        lo = hi


def gpu_word_merge_kernel(
    at: I32P, blen: I32P, parts: Int64, bnd: I32P, outi: I32P, head: I32P, nt: I32P, link: I32P, low: I32P,
    touched: I32P, ws: I32P, tlen: I64P, item: I32P, wcut: I32P,
):
    """One thread per part: the round's merges that start at or before its word's cut, in place. The merged piece stays
    in the part of its first half; the ranks beside a merge are to be looked up again."""
    var c = _gtid()
    if c >= Int(parts) or ws[unsafe_offset=W_GO] == 0:
        return
    var n = Int(nt[unsafe_offset=c])
    if n == 0:
        return
    var r = ws[unsafe_offset=W_RANK]
    var cut = Int(wcut[unsafe_offset=Int(item[unsafe_offset=c])])
    var token = ws[unsafe_offset=W_TOKEN]
    var size = Int(tlen[unsafe_offset=Int(token)])
    var ids = Int(at[unsafe_offset=c])
    var e0 = 2 * ids
    var r0 = e0 + Int(blen[unsafe_offset=c])
    # The state before the part counts every merge of the rank; one that starts behind the cut is not made.
    var open = Int(link[unsafe_offset=c]) == LINK_OPEN and Int(bnd[unsafe_offset=e0]) - size <= cut
    if low[unsafe_offset=c] != r and not open:
        return
    var lo = Int(head[unsafe_offset=c])
    var w = 0
    for j in range(n):
        var hi = Int(bnd[unsafe_offset=e0 + j])
        if open:
            open = False
            if w == 0:
                head.unsafe_store(c, Int32(hi))
        else:
            var rank = bnd[unsafe_offset=r0 + j]
            if rank == r and lo <= cut:
                if w > 0:
                    bnd.unsafe_store(r0 + w - 1, Int32(-2))
                bnd.unsafe_store(e0 + w, Int32(lo + size))
                bnd.unsafe_store(r0 + w, Int32(-2))
                outi.unsafe_store(ids + w, token)
                open = True
            else:
                bnd.unsafe_store(e0 + w, Int32(hi))
                bnd.unsafe_store(r0 + w, rank)
                outi.unsafe_store(ids + w, outi[unsafe_offset=ids + j])
            w += 1
        lo = hi
    nt.unsafe_store(c, Int32(w))
    touched.unsafe_store(c, Int32(1))


def gpu_word_counts_kernel(at: I32P, nt: I32P, parts: Int64, cnt: I32P):
    """One thread per part: its ids stand at outi[at[c] ...], so its count goes to its first byte and the packing copies a
    long word part by part."""
    var c = _gtid()
    if c < Int(parts):
        cnt.unsafe_store(Int(at[unsafe_offset=c]), nt[unsafe_offset=c])


# ------------------------------------------------------------------ decode kernels


def gpu_decode_len_kernel(
    ids: I64P, nids: Int64, tlen: I64P, ntok: Int64, eot_id: Int64, elen: Int64, lens: I32P, st: I32P,
):
    """One thread per id: its byte length; an id outside [0, n_vocab) records its position (the
    first one wins, an atomic min) and contributes no bytes."""
    var i = _gtid()
    if i >= Int(nids):
        return
    var id = Int(ids[unsafe_offset=i])
    var m = 0
    if id == Int(eot_id):
        m = Int(elen)
    elif id >= 0 and id < Int(ntok):
        m = Int(tlen[unsafe_offset=id])
    else:
        _ = Atomic.min(st.unsafe_offset(G_BAD), Int32(i))
    lens.unsafe_store(i, Int32(m))


def gpu_decode_copy_kernel(
    ids: I64P, nids: Int64, arena: U8P, toff: I64P, tlen: I64P, ntok: Int64, eot_id: Int64, eot: U8P,
    elen: Int64, pfx: I32P, out_bytes: U8P, skip: Int64,
):
    """One thread per id: its bytes (the eot literal for the eot id) at its scanned offset; of a token longer than
    DECODE_WALK the ones from `skip` on, DECODE_WALK of them (the caller launches once for each such stretch)."""
    var i = _gtid()
    if i >= Int(nids):
        return
    var id = Int(ids[unsafe_offset=i])
    var at = Int(pfx[unsafe_offset=i])
    var first = Int(skip)
    if id == Int(eot_id):
        for k in range(first, min(Int(elen), first + DECODE_WALK)):
            out_bytes.unsafe_store(at + k, eot[unsafe_offset=k])
    elif id >= 0 and id < Int(ntok):
        var o = Int(toff[unsafe_offset=id])
        for k in range(first, min(Int(tlen[unsafe_offset=id]), first + DECODE_WALK)):
            out_bytes.unsafe_store(at + k, arena[unsafe_offset=o + k])


def gpu_state_init_kernel(st: I32P):
    """decode's first-bad-position word starts at G_NONE."""
    if _gtid() == 0:
        st.unsafe_store(G_BAD, G_NONE)


def gpu_seq_lens_kernel(soffs: I64P, pfx: I32P, lens: I64P, nseq: Int64):
    """One thread per sequence: its byte count, the scan's difference over its ids."""
    var s = _gtid()
    if s >= Int(nseq):
        return
    lens.unsafe_store(s, Int64(pfx[unsafe_offset=Int(soffs[unsafe_offset=s + 1])] - pfx[unsafe_offset=Int(soffs[unsafe_offset=s])]))


# ------------------------------------------------------------------ host side


def bpe_gpu_ctx() raises -> DeviceContext:
    """ONE process-lifetime DeviceContext for the identical GPU tokenizer."""
    return process_ctx["MojolearnTokenizerGpuContextV1"]()


struct BpeGpuTable(Movable):
    """A tokenizer's device-resident tables, uploaded ONCE (at construction with device='gpu'):
    the rank table (arena, offsets, lengths, hash buckets), the three Unicode class range tables
    and the `<|endoftext|>` literal."""

    var arena: DeviceBuffer[DType.uint8]
    var toff: DeviceBuffer[DType.int64]
    var tlen: DeviceBuffer[DType.int64]
    var buckets: DeviceBuffer[DType.int64]
    var letters: DeviceBuffer[DType.int64]
    var numbers: DeviceBuffer[DType.int64]
    var spaces: DeviceBuffer[DType.int64]
    var eot: DeviceBuffer[DType.uint8]
    var joins: DeviceBuffer[DType.int64]
    """`RankTable.wide_joins` of the tokens of more than PIECE_WALK bytes."""
    var njoins: Int
    var wide: List[Int]
    """The ids of those tokens."""
    var longest: Int
    var mask: Int
    var ntok: Int
    var nl: Int
    var nn: Int
    var ns: Int
    var elen: Int

    def __init__(out self, ctx: DeviceContext, tok: BpeTokenizer) raises:
        ref ranks = tok.ranks
        ref classes = tok.classes
        self.longest = ranks.longest
        self.wide = ranks.wide_tokens(PIECE_WALK)
        var joins = ranks.wide_joins(PIECE_WALK)
        self.njoins = len(joins) // 2
        self.joins = ctx.enqueue_create_buffer[DType.int64](max(len(joins), 1))
        _up64(ctx, self.joins, Int(joins.unsafe_ptr()), len(joins))
        self.mask = ranks.mask
        self.ntok = len(ranks.offset)
        self.nl = len(classes.letters) // 2
        self.nn = len(classes.numbers) // 2
        self.ns = len(classes.spaces) // 2
        self.elen = len(tok.eot)
        self.arena = ctx.enqueue_create_buffer[DType.uint8](max(len(ranks.arena), 1))
        self.toff = ctx.enqueue_create_buffer[DType.int64](max(self.ntok, 1))
        self.tlen = ctx.enqueue_create_buffer[DType.int64](max(self.ntok, 1))
        self.buckets = ctx.enqueue_create_buffer[DType.int64](max(len(ranks.buckets), 1))
        self.letters = ctx.enqueue_create_buffer[DType.int64](max(len(classes.letters), 1))
        self.numbers = ctx.enqueue_create_buffer[DType.int64](max(len(classes.numbers), 1))
        self.spaces = ctx.enqueue_create_buffer[DType.int64](max(len(classes.spaces), 1))
        self.eot = ctx.enqueue_create_buffer[DType.uint8](max(self.elen, 1))
        _up8(ctx, self.arena, Int(ranks.arena.unsafe_ptr()), len(ranks.arena))
        _up64(ctx, self.toff, Int(ranks.offset.unsafe_ptr()), self.ntok)
        _up64(ctx, self.tlen, Int(ranks.length.unsafe_ptr()), self.ntok)
        _up64(ctx, self.buckets, Int(ranks.buckets.unsafe_ptr()), len(ranks.buckets))
        _up64(ctx, self.letters, Int(classes.letters.unsafe_ptr()), len(classes.letters))
        _up64(ctx, self.numbers, Int(classes.numbers.unsafe_ptr()), len(classes.numbers))
        _up64(ctx, self.spaces, Int(classes.spaces.unsafe_ptr()), len(classes.spaces))
        _up8(ctx, self.eot, Int(tok.eot.unsafe_ptr()), self.elen)
        # The host lists are read by the copies above until the context runs them.
        ctx.synchronize()
        _ = len(joins)


def _up8(ctx: DeviceContext, buf: DeviceBuffer[DType.uint8], src_addr: Int, count: Int) raises:
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf.create_sub_buffer[DType.uint8](0, count), src_ptr=U8P(unsafe_from_address=src_addr))


def _up64(ctx: DeviceContext, buf: DeviceBuffer[DType.int64], src_addr: Int, count: Int) raises:
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf.create_sub_buffer[DType.int64](0, count), src_ptr=I64P(unsafe_from_address=src_addr))


@always_inline
def _p8(buf: DeviceBuffer[DType.uint8]) -> U8P:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _p32(buf: DeviceBuffer[DType.int32]) -> I32P:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _p64(buf: DeviceBuffer[DType.int64]) -> I64P:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def scan_queued(ctx: DeviceContext, cnt: I32P, pfx: I32P, st: I32P, count: Int) raises -> DeviceBuffer[DType.int32]:
    """pfx[0 .. count] = the exclusive prefix of cnt[0 .. count) and its total (integer adds:
    the shared scan kernels of tokenizer/fast/bpe_device.mojo). QUEUED: returns the per-block sums its launches read,
    which the caller names again after its own next wait (Mojo frees a local at its last named use)."""
    var nblk = _blocks(count)
    var bsum = ctx.enqueue_create_buffer[DType.int32](nblk)
    ctx.enqueue_function[bpe_scan_block_kernel](cnt, pfx, _p32(bsum), Int64(count), grid_dim=nblk, block_dim=BPE_TPB)
    ctx.enqueue_function[bpe_scan_sums_kernel](  # small-launch(nblk: per-block totals, count / BPE_TPB): one threadgroup scans them in strided chunks
        _p32(bsum), st, Int64(nblk), grid_dim=1, block_dim=BPE_RT,
    )
    ctx.enqueue_function[bpe_scan_add_kernel](pfx, _p32(bsum), st, Int64(count), grid_dim=_blocks(count + 1), block_dim=BPE_TPB)
    return bsum^


def _read_state(ctx: DeviceContext, st: DeviceBuffer[DType.int32]) raises -> List[Int32]:
    """The state words, after everything enqueued so far has run."""
    var words = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(words.unsafe_ptr())), src_buf=st)
    ctx.synchronize()
    return words^


struct WordParts(Movable):
    """The parts of the long ones of some items, in the items' order: per part its item, its first byte, its bytes and
    the PART_ bits."""

    var n: Int
    var item: DeviceBuffer[DType.int32]
    var at: DeviceBuffer[DType.int32]
    var lens: DeviceBuffer[DType.int32]
    var ends: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        self.n = n
        self.item = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.at = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.lens = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.ends = ctx.enqueue_create_buffer[DType.int32](max(n, 1))


def split_words(ctx: DeviceContext, off: I64P, lens: I32P, m: Int, over: Int) raises -> WordParts:
    """The items of more than `over` bytes among m > 0 (item k: lens[k] bytes from off[k], below 2^31) in parts of
    WORD_PART bytes. Returns synchronized: the items' buffers may change."""
    var cnt = ctx.enqueue_create_buffer[DType.int32](m)
    var pfx = ctx.enqueue_create_buffer[DType.int32](m + 1)
    var st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    st.enqueue_fill(Int32(0))
    ctx.enqueue_function[gpu_split_count_kernel](lens, Int64(m), Int64(over), _p32(cnt), grid_dim=_blocks(m), block_dim=BPE_TPB)
    var sums = scan_queued(ctx, _p32(cnt), _p32(pfx), _p32(st), m)
    var parts = WordParts(ctx, Int(_read_state(ctx, st)[S_TOTAL]))
    _ = sums^
    if parts.n > 0:
        ctx.enqueue_function[gpu_split_list_kernel](
            _p32(pfx), off, lens, Int64(m), Int64(parts.n), _p32(parts.item), _p32(parts.at), _p32(parts.lens),
            _p32(parts.ends), grid_dim=_blocks(parts.n), block_dim=BPE_TPB,
        )
    ctx.synchronize()
    _ = cnt^
    _ = pfx^
    _ = st^
    return parts^


def _encode_long_words(
    ctx: DeviceContext, text: U8P, n: Int, tflag: U8P, arena: U8P, toff: I64P, tlen: I64P, buckets: I64P, mask: Int,
    longest: Int, wide: List[Int], joins: I64P, njoins: Int, prio: I64P, left: I64P, pstart: I64P, pairs: Int64,
    whole_first: Bool, byte_id: I64P, cbuf: U8P, missing: Int, unk: Int, bnd: I32P, outi: I32P, cnt: I32P, st: I32P,
) raises:
    """The pieces the merge kernel marked T_LONG, merged in parts (module note, ONE LONG WORD IN PARTS): the ids of the
    ones that start in part c at outi[at[c] ...] and their count at cnt[at[c]], where the packing finds them. The other
    arguments are `gpu_merge_kernel`'s, with the tokens of more than PIECE_WALK bytes (`wide`) and their halves
    (`joins`). Returns synchronized."""
    var nblk = _blocks(n)
    var all_on = ctx.enqueue_create_buffer[DType.int32](n)
    var all_pfx = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var all_pos = ctx.enqueue_create_buffer[DType.int32](n)
    var on = ctx.enqueue_create_buffer[DType.int32](n)
    var pfx = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var ws = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    ws.enqueue_fill(Int32(0))
    ctx.enqueue_function[gpu_word_flag_kernel](tflag, Int64(0), Int64(n), _p32(all_on), grid_dim=nblk, block_dim=BPE_TPB)
    var all_sums = scan_queued(ctx, _p32(all_on), _p32(all_pfx), _p32(ws), n)
    ctx.enqueue_function[gpu_cut_runpos_kernel](_p32(all_on), _p32(all_pfx), Int64(n), _p32(all_pos),
                                                grid_dim=nblk, block_dim=BPE_TPB)
    ctx.enqueue_function[gpu_word_flag_kernel](tflag, Int64(T_LONG), Int64(n), _p32(on), grid_dim=nblk, block_dim=BPE_TPB)
    var sums = scan_queued(ctx, _p32(on), _p32(pfx), _p32(ws), n)
    var words = Int(_read_state(ctx, ws)[S_TOTAL])
    _ = all_sums^
    var woff = ctx.enqueue_create_buffer[DType.int64](max(words, 1))
    var wlen = ctx.enqueue_create_buffer[DType.int32](max(words, 1))
    ctx.enqueue_function[gpu_word_list_kernel](
        tflag, _p32(all_pfx), _p32(all_pos), _p32(pfx), Int64(n), _p64(woff), _p32(wlen), grid_dim=nblk, block_dim=BPE_TPB,
    )
    var wblk = _blocks(words)
    if whole_first and len(wide) > 0:
        # A word that is itself a token is that token, whatever the merges would make of it.
        var raw = split_words(ctx, _p64(woff), _p32(wlen), words, 0)
        var differs = ctx.enqueue_create_buffer[DType.uint8](words)
        differs.enqueue_fill(UInt8(0))
        for k in range(len(wide)):  # driver-loop: over the vocabulary's tokens of more than PIECE_WALK bytes
            ctx.enqueue_function[gpu_word_differs_kernel](
                text, arena, toff, tlen, Int64(wide[k]), _p32(raw.item), _p32(raw.at), _p32(raw.lens), _p64(woff),
                _p32(wlen), Int64(raw.n), _p8(differs), grid_dim=_blocks(raw.n), block_dim=BPE_TPB,
            )
            ctx.enqueue_function[gpu_word_whole_kernel](
                tlen, Int64(wide[k]), _p64(woff), _p32(wlen), Int64(words), _p8(differs), outi, cnt, grid_dim=wblk,
                block_dim=BPE_TPB,
            )
        ctx.synchronize()
        _ = raw^
        _ = differs^
    var src = text
    if missing == 1:
        ctx.enqueue_function[gpu_word_keep_kernel](
            text, tflag, _p32(all_pfx), _p32(all_pos), byte_id, Int64(n), _p32(on), grid_dim=nblk, block_dim=BPE_TPB,
        )
        sums = scan_queued(ctx, _p32(on), _p32(pfx), _p32(ws), n)
        ctx.enqueue_function[gpu_word_drop_kernel](
            text, _p32(on), _p32(pfx), _p32(all_pfx), _p32(all_pos), Int64(n), cbuf, grid_dim=nblk, block_dim=BPE_TPB,
        )
        ctx.enqueue_function[gpu_word_kept_kernel](
            _p64(woff), _p32(pfx), Int64(words), _p32(wlen), grid_dim=wblk, block_dim=BPE_TPB,
        )
        src = cbuf
    var parts = split_words(ctx, _p64(woff), _p32(wlen), words, 0)  # (it waits: the buffers below are read no more)
    _ = sums^
    _ = all_on^
    _ = all_pfx^
    _ = all_pos^
    _ = on^
    _ = pfx^
    if parts.n > 0:
        _merge_long_words(ctx, src, parts, _p64(woff), arena, toff, tlen, buckets, mask, longest, joins, njoins, prio, left,
                          pstart, pairs, byte_id, missing, unk, bnd, outi, cnt, st, words)
    _ = parts^
    _ = woff^
    _ = wlen^
    _ = ws^


def _merge_long_words(
    ctx: DeviceContext, src: U8P, parts: WordParts, woff: I64P, arena: U8P, toff: I64P, tlen: I64P, buckets: I64P,
    mask: Int, longest: Int, joins: I64P, njoins: Int, prio: I64P, left: I64P, pstart: I64P, pairs: Int64, byte_id: I64P,
    missing: Int, unk: Int, bnd: I32P, outi: I32P, cnt: I32P, st: I32P, words: Int,
) raises:
    """The rounds of `_encode_long_words` over the parts of its `words` long words."""
    var np = parts.n
    var pblk = _blocks(np)
    var head = ctx.enqueue_create_buffer[DType.int32](np)
    var nt = ctx.enqueue_create_buffer[DType.int32](np)
    var seen = ctx.enqueue_create_buffer[DType.int32](np)
    var touched = ctx.enqueue_create_buffer[DType.int32](np)
    var low = ctx.enqueue_create_buffer[DType.int32](np)
    var links = ctx.enqueue_create_buffer[DType.int32](np)
    var link = ctx.enqueue_create_buffer[DType.int32](np)
    var before = ctx.enqueue_create_buffer[DType.int32](np)
    var after = ctx.enqueue_create_buffer[DType.int32](np)
    var tail = ctx.enqueue_create_buffer[DType.int32](np)
    var tail_id = ctx.enqueue_create_buffer[DType.int32](np)
    var ws = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    var wcut = ctx.enqueue_create_buffer[DType.int32](max(words, 1))
    var start: List[Int32] = [1, 0, 0, 0, 0, 0, 0, 0]  # W_GO is on
    ctx.enqueue_copy(dst_buf=ws, src_ptr=I32P(unsafe_from_address=Int(start.unsafe_ptr())))
    wcut.enqueue_fill(G_NONE)
    seen.enqueue_fill(Int32(-1))
    touched.enqueue_fill(Int32(1))
    links.enqueue_fill(Int32(LINKS_SAME))
    ctx.enqueue_function[gpu_word_pieces_kernel](
        src, _p32(parts.item), _p32(parts.at), _p32(parts.lens), woff, Int64(np), byte_id, Int64(missing), Int64(unk),
        arena, toff, tlen, buckets, Int64(mask), Int64(longest), bnd, outi, _p32(head), _p32(nt), st,
        grid_dim=pblk, block_dim=BPE_TPB,
    )
    ctx.enqueue_function[gpu_links_kernel](  # small-launch(one threadgroup over the parts, in BPE_RT stretches)
        _p32(nt), _p32(parts.ends), _p32(links), _p32(link), _p32(before), _p32(after), _p32(ws), Int64(W_GO), Int64(np),
        grid_dim=1, block_dim=BPE_RT,
    )
    var rounds = 8
    while True:  # driver-loop: over the rounds, read back after 8, 16, 32, then every 64 (a round after the last is a no-op)
        for _ in range(rounds):  # driver-loop: over the rounds of one read-back
            ctx.enqueue_function[gpu_word_rank_kernel](
                src, _p32(parts.at), _p32(parts.lens), Int64(np), bnd, outi, _p32(head), _p32(nt), _p32(after), _p32(seen),
                _p32(touched), _p32(low), _p32(ws), byte_id, Int64(missing), arena, toff, tlen, buckets, Int64(mask),
                Int64(longest), joins, Int64(njoins), prio, left, pstart, pairs, grid_dim=pblk, block_dim=BPE_TPB,
            )
            ctx.enqueue_function[gpu_word_round_kernel](  # small-launch(one threadgroup over the parts' lowest ranks)
                _p32(low), _p32(ws), Int64(np), _p32(wcut), Int64(words), grid_dim=1, block_dim=BPE_RT,
            )
            ctx.enqueue_function[gpu_word_links_kernel](
                src, _p32(parts.at), _p32(parts.lens), _p32(parts.ends), Int64(np), bnd, outi, _p32(head), _p32(nt),
                _p32(after), _p32(low), _p32(ws), _p32(links), _p32(tail), _p32(tail_id), byte_id, Int64(missing), arena,
                toff, tlen, buckets, Int64(mask), Int64(longest), joins, Int64(njoins), grid_dim=pblk, block_dim=BPE_TPB,
            )
            ctx.enqueue_function[gpu_links_kernel](  # small-launch(one threadgroup over the parts' maps)
                _p32(nt), _p32(parts.ends), _p32(links), _p32(link), _p32(before), _p32(after), _p32(ws), Int64(W_GO),
                Int64(np), grid_dim=1, block_dim=BPE_RT,
            )
            ctx.enqueue_function[gpu_word_cut_kernel](
                src, _p32(parts.at), _p32(parts.lens), Int64(np), bnd, outi, _p32(head), _p32(nt), _p32(link), _p32(before),
                _p32(low), _p32(ws), _p32(tail), _p32(tail_id), byte_id, Int64(missing), arena, toff, tlen, buckets,
                Int64(mask), Int64(longest), joins, Int64(njoins), prio, left, pstart, pairs, _p32(parts.item), _p32(wcut),
                grid_dim=pblk, block_dim=BPE_TPB,
            )
            ctx.enqueue_function[gpu_word_merge_kernel](
                _p32(parts.at), _p32(parts.lens), Int64(np), bnd, outi, _p32(head), _p32(nt), _p32(link), _p32(low),
                _p32(touched), _p32(ws), tlen, _p32(parts.item), _p32(wcut), grid_dim=pblk, block_dim=BPE_TPB,
            )
        if _read_state(ctx, ws)[W_GO] == Int32(0):
            break
        rounds = min(2 * rounds, 64)
    ctx.enqueue_function[gpu_word_counts_kernel](_p32(parts.at), _p32(nt), Int64(np), cnt, grid_dim=pblk, block_dim=BPE_TPB)
    ctx.synchronize()
    _ = len(start)
    _ = parts.n
    _ = head^
    _ = nt^
    _ = seen^
    _ = touched^
    _ = low^
    _ = links^
    _ = link^
    _ = before^
    _ = after^
    _ = tail^
    _ = tail_id^
    _ = ws^
    _ = wcut^


def bpe_gpu_encode_device(
    ctx: DeviceContext, table: BpeGpuTable, text: U8P, offs: I64P, ndocs: Int, n: Int, allow: Bool,
    eot_id: Int, packed: I32P, counts: I64P, st: I32P,
) raises:
    """encode_batch on device data: `text` (n bytes) and `offs` (ndocs + 1 document offsets) are
    device pointers; every document's ids are written back to back at `packed` (room for n ids),
    each document's count at `counts`, the total at st[S_TOTAL] and a missing-rank failure at
    st[S_FAIL] (st holds S_LEN words, zeroed by the caller). Every step runs on the device."""
    if n == 0:
        return
    var nblk = _blocks(n)
    var mflag = ctx.enqueue_create_buffer[DType.uint8](n)
    var ustart = ctx.enqueue_create_buffer[DType.uint8](n)
    var ulen = ctx.enqueue_create_buffer[DType.uint8](n)
    var ucls = ctx.enqueue_create_buffer[DType.uint8](n)
    var tflag = ctx.enqueue_create_buffer[DType.uint8](n)
    var bnd = ctx.enqueue_create_buffer[DType.int32](2 * n + 2)
    var outi = ctx.enqueue_create_buffer[DType.int32](n)
    var cnt = ctx.enqueue_create_buffer[DType.int32](n)
    var pfx = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var long = ctx.enqueue_create_buffer[DType.int32](1)
    long.enqueue_fill(Int32(0))
    var allow_word = Int64(1) if allow else Int64(0)
    if allow:
        ctx.enqueue_function[gpu_eot_match_kernel](
            text, offs, Int64(ndocs), Int64(n), _p8(table.eot), Int64(table.elen), _p8(mflag), st,
            grid_dim=nblk, block_dim=BPE_TPB,
        )
    else:
        mflag.enqueue_fill(UInt8(0))
    ctx.enqueue_function[gpu_unit_kernel](
        text, offs, Int64(ndocs), Int64(n), _p8(mflag), Int64(table.elen), allow_word,
        _p64(table.letters), Int64(table.nl), _p64(table.numbers), Int64(table.nn), _p64(table.spaces), Int64(table.ns),
        _p8(ustart), _p8(ulen), _p8(ucls), grid_dim=nblk, block_dim=BPE_TPB,
    )
    ctx.enqueue_function[gpu_start_kernel](
        text, offs, Int64(ndocs), Int64(n), _p8(mflag), allow_word, _p8(ustart), _p8(ulen), _p8(ucls), _p8(tflag),
        grid_dim=nblk, block_dim=BPE_TPB,
    )
    ctx.enqueue_function[gpu_merge_kernel](
        text, offs, Int64(ndocs), Int64(n), _p8(tflag), _p8(table.arena), _p64(table.toff), _p64(table.tlen),
        _p64(table.buckets), Int64(table.mask), Int64(eot_id), _p32(bnd), _p32(outi), _p32(cnt), st,
        _p64(table.toff), _p64(table.toff), _p64(table.toff), Int64(0), Int64(1), _p64(table.toff), text, Int64(0),
        Int64(-1),  # ranks are ids and every byte has a token here: the pair and missing-byte words are never read
        Int64(table.longest), _p32(long), grid_dim=nblk, block_dim=BPE_TPB,
    )
    # Whether a long word was met comes back with the call's last wait. Only a text that holds one then merges its parts
    # and packs again, so a text without one waits no more often than if long words did not exist.
    var met = List[Int32](length=1, fill=Int32(0))
    for again in range(2):  # driver-loop: over the packings (the second only after a long word)
        if again == 1:
            if met[0] == Int32(0):
                break
            _encode_long_words(
                ctx, text, n, _p8(tflag), _p8(table.arena), _p64(table.toff), _p64(table.tlen), _p64(table.buckets),
                table.mask, table.longest, table.wide, _p64(table.joins), table.njoins, _p64(table.toff),
                _p64(table.toff), _p64(table.toff), Int64(0), True, _p64(table.toff), text, 0, -1, _p32(bnd), _p32(outi),
                _p32(cnt), st,
            )
        var sums = scan_queued(ctx, _p32(cnt), _p32(pfx), st, n)
        ctx.enqueue_function[gpu_pack_kernel](_p32(cnt), _p32(pfx), _p32(outi), packed, Int64(n), grid_dim=nblk,
                                              block_dim=BPE_TPB)
        ctx.enqueue_function[gpu_doc_counts_kernel](offs, _p32(pfx), counts, Int64(ndocs), grid_dim=_blocks(ndocs),
                                                    block_dim=BPE_TPB)
        if again == 0:
            ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(met.unsafe_ptr())), src_buf=long)
        ctx.synchronize()
        _ = sums^
    _ = len(met)
    _ = mflag^
    _ = ustart^
    _ = ulen^
    _ = ucls^
    _ = tflag^
    _ = bnd^
    _ = outi^
    _ = cnt^
    _ = pfx^
    _ = long^


def bpe_gpu_encode_batch_into(
    table: BpeGpuTable, text_addr: Int, n: Int, offs_host: List[Int64], allow: Bool, eot_id: Int,
    ids_addr: Int, counts_addr: Int, refuse: Bool = False,
) raises -> Int:
    """encode_batch on host input: the text and the document offsets are uploaded once, the work is
    `bpe_gpu_encode_device`, and the ids (int32, room for n at `ids_addr`), each document's count
    (int64 at `counts_addr`) and the state words come back once, after the last kernel. Returns the
    total; a missing rank is refused in the host's words. `refuse`: a text that holds the special token
    raises. The device looks for it with the kernel that recognizes it, and a text without one has the
    same ids either way."""
    var ctx = bpe_gpu_ctx()
    var ndocs = len(offs_host) - 1
    var d_text = ctx.enqueue_create_buffer[DType.uint8](max(n, 1))
    var d_offs = ctx.enqueue_create_buffer[DType.int64](ndocs + 1)
    var d_packed = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var d_counts = ctx.enqueue_create_buffer[DType.int64](max(ndocs, 1))
    var d_st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    _up8(ctx, d_text, text_addr, n)
    _up64(ctx, d_offs, Int(offs_host.unsafe_ptr()), ndocs + 1)
    d_st.enqueue_fill(Int32(0))
    d_counts.enqueue_fill(Int64(0))
    bpe_gpu_encode_device(ctx, table, _p8(d_text), _p64(d_offs), ndocs, n, allow or refuse, eot_id, _p32(d_packed),
                          _p64(d_counts), _p32(d_st))
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_st.unsafe_ptr())), src_buf=d_st)
    if n > 0:
        ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=ids_addr), src_buf=d_packed.create_sub_buffer[DType.int32](0, n))
    if ndocs > 0:
        ctx.enqueue_copy(dst_ptr=I64P(unsafe_from_address=counts_addr), src_buf=d_counts.create_sub_buffer[DType.int64](0, ndocs))
    ctx.synchronize()
    _ = d_text^
    _ = d_offs^
    _ = d_packed^
    _ = d_counts^
    _ = d_st^
    _ = len(offs_host)
    if refuse and h_st[G_SPECIAL] != Int32(0):
        raise Error(DISALLOWED_SPECIAL_TEXT)
    if h_st[S_FAIL] != Int32(0):
        raise Error("bpe: a piece has no rank; the table is missing a single-byte token")
    return 0 if n == 0 else Int(h_st[S_TOTAL])


def bpe_gpu_decode_device(
    ctx: DeviceContext, table: BpeGpuTable, ids: I64P, nids: Int, soffs: I64P, nseq: Int, eot_id: Int,
    out_bytes: DeviceBuffer[DType.uint8], seq_lens: I64P, st: I32P,
) raises:
    """decode on device ids (int64, `nids` of them, read in place): every sequence's bytes back to
    back in `out_bytes` (room for nids * max token length), each sequence's byte count at
    `seq_lens` (`soffs` holds the nseq + 1 sequence offsets into ids), the total at st[S_TOTAL] and
    the first id outside [0, n_vocab) at st[G_BAD] (G_NONE when none; st is set by the caller)."""
    if nids == 0:
        return
    var nblk = _blocks(nids)
    var lens = ctx.enqueue_create_buffer[DType.int32](nids)
    var pfx = ctx.enqueue_create_buffer[DType.int32](nids + 1)
    ctx.enqueue_function[gpu_decode_len_kernel](
        ids, Int64(nids), _p64(table.tlen), Int64(table.ntok), Int64(eot_id), Int64(table.elen), _p32(lens), st,
        grid_dim=nblk, block_dim=BPE_TPB,
    )
    var sums = scan_queued(ctx, _p32(lens), _p32(pfx), st, nids)
    for skip in range(0, max(table.longest, table.elen), DECODE_WALK):  # driver-loop: over the stretches of the longest token
        ctx.enqueue_function[gpu_decode_copy_kernel](
            ids, Int64(nids), _p8(table.arena), _p64(table.toff), _p64(table.tlen), Int64(table.ntok), Int64(eot_id),
            _p8(table.eot), Int64(table.elen), _p32(pfx), _p8(out_bytes), Int64(skip), grid_dim=nblk, block_dim=BPE_TPB,
        )
    ctx.enqueue_function[gpu_seq_lens_kernel](soffs, _p32(pfx), seq_lens, Int64(nseq), grid_dim=_blocks(nseq), block_dim=BPE_TPB)
    ctx.synchronize()
    _ = sums^
    _ = lens^
    _ = pfx^


def bpe_gpu_decode_batch_into(
    table: BpeGpuTable, ids_device: Optional[I64P], ids_host_addr: Int, soffs_host: List[Int64],
    max_token_bytes: Int, eot_id: Int, out_addr: Int, cap: Int, lens_addr: Int,
) raises -> Int:
    """decode_batch: the ids (int64) are either already on the device (`ids_device` given: read in
    place, never downloaded) or uploaded once from the host address `ids_host_addr`; the sequence offsets
    (`soffs_host`, nseq + 1 of them) are uploaded once. After the last kernel the state words come
    back, then the bytes (into `out_addr`, room for `cap`) and each sequence's byte count (int64 at
    `lens_addr`). Returns the byte total, or -1 - p for the first id outside [0, n_vocab) at global
    position p (nothing is written then; the caller raises its words)."""
    var ctx = bpe_gpu_ctx()
    var nseq = len(soffs_host) - 1
    var nids = Int(soffs_host[nseq])
    var width = max(max(max_token_bytes, table.elen), 1)
    var d_ids = ctx.enqueue_create_buffer[DType.int64](max(nids, 1))
    var ids = _p64(d_ids)
    if ids_device:
        ids = ids_device.value()
    elif nids > 0:
        ctx.enqueue_copy(dst_buf=d_ids.create_sub_buffer[DType.int64](0, nids),
                         src_ptr=I64P(unsafe_from_address=ids_host_addr))
    var d_soffs = ctx.enqueue_create_buffer[DType.int64](nseq + 1)
    _up64(ctx, d_soffs, Int(soffs_host.unsafe_ptr()), nseq + 1)
    var d_out = ctx.enqueue_create_buffer[DType.uint8](max(nids * width, 1))
    var d_lens = ctx.enqueue_create_buffer[DType.int64](max(nseq, 1))
    var d_st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    d_st.enqueue_fill(Int32(0))
    d_lens.enqueue_fill(Int64(0))
    ctx.enqueue_function[gpu_state_init_kernel](_p32(d_st), grid_dim=1, block_dim=1)  # small-launch(one state word)
    bpe_gpu_decode_device(ctx, table, ids, nids, _p64(d_soffs), nseq, eot_id, d_out, _p64(d_lens), _p32(d_st))
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_st.unsafe_ptr())), src_buf=d_st)
    ctx.synchronize()
    var result: Int
    if nids > 0 and h_st[G_BAD] != G_NONE:
        result = -1 - Int(h_st[G_BAD])
    else:
        var total = 0 if nids == 0 else Int(h_st[S_TOTAL])
        if total > cap:
            raise Error("bpe_decode_batch: " + String(total) + " bytes do not fit " + String(cap))
        if total > 0:
            ctx.enqueue_copy(dst_ptr=U8P(unsafe_from_address=out_addr), src_buf=d_out.create_sub_buffer[DType.uint8](0, total))
        if nseq > 0:
            ctx.enqueue_copy(dst_ptr=I64P(unsafe_from_address=lens_addr), src_buf=d_lens.create_sub_buffer[DType.int64](0, nseq))
        ctx.synchronize()
        result = total
    _ = d_ids^
    _ = d_soffs^
    _ = d_out^
    _ = d_lens^
    _ = d_st^
    _ = len(soffs_host)
    return result


struct BpeGpuClasses(Movable):
    """The three Unicode class range tables on the device, uploaded once (the trainer's
    pre-tokenizer reads nothing else of a tokenizer)."""

    var letters: DeviceBuffer[DType.int64]
    var numbers: DeviceBuffer[DType.int64]
    var spaces: DeviceBuffer[DType.int64]
    var nl: Int
    var nn: Int
    var ns: Int

    def __init__(out self, ctx: DeviceContext, classes: UnicodeClasses) raises:
        self.nl = len(classes.letters) // 2
        self.nn = len(classes.numbers) // 2
        self.ns = len(classes.spaces) // 2
        self.letters = ctx.enqueue_create_buffer[DType.int64](max(len(classes.letters), 1))
        self.numbers = ctx.enqueue_create_buffer[DType.int64](max(len(classes.numbers), 1))
        self.spaces = ctx.enqueue_create_buffer[DType.int64](max(len(classes.spaces), 1))
        _up64(ctx, self.letters, Int(classes.letters.unsafe_ptr()), len(classes.letters))
        _up64(ctx, self.numbers, Int(classes.numbers.unsafe_ptr()), len(classes.numbers))
        _up64(ctx, self.spaces, Int(classes.spaces.unsafe_ptr()), len(classes.spaces))
        ctx.synchronize()
