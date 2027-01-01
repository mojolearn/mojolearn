# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BPE VOCABULARY TRAINING ON THE GPU, EVERY VENDOR: the `device="gpu"` side of `BpeVocabularyTrainer.train` and of the
vocabulary `lm_corpus.prepare(device="gpu")` trains. The merges, the tie count and the number of distinct pre-tokens are
the host trainer's (tokenizer/train/bpe_train.mojo), merge for merge.

THE RULE IS NOT HERE. Which pair wins, where it merges, when training stops and where a document may be cut is
tokenizer/train/bpe_rule.mojo, called by both trainers; the vocabulary's bytes are written from the merges by
`trained_vocab_from_pairs`, for both. This file holds the parallel form: the same kernels on CUDA, HIP and Metal,
integers only.

THE STAGES
  parts    the corpus is read in parts of about PART_BYTES, each uploaded once and cut at a document's start or at a
           `part_cut` place, so a corpus larger than the device's memory trains: the counts of the parts add;
  cut      the per-byte pre-tokenizer of tokenizer/gpu/bpe_gpu.mojo (`gpu_unit_kernel`, `gpu_start_kernel`), then the
           starts packed in order by an integer scan: pre-token k is `[bounds[k], bounds[k + 1])`;
  groups   `gpu_group_insert_kernel`: a set of the distinct pre-tokens by open addressing, a slot claimed by
           compare-exchange. The hash decides where to look; two pre-tokens are one only when their BYTES are equal.
           The distinct ones are copied back to back into a buffer of their own, and the part's text is released;
  adding   the groups of two parts are one list of pre-tokens with counts, reduced by the same kernel;
  pairs    the first count: every symbol is a byte, so a pair is a place in a table of 65536 (`gpu_train_init_kernel`);
  merges   per merge, three launches and no read-back: the best pairs of each block of the pair table
           (`gpu_train_topk_kernel`), the winner (`gpu_train_select_kernel`), the rewrite of the groups with the exact
           change of every count (`gpu_train_apply_kernel`).

SYNCHRONIZATIONS. None per merge: the winner is chosen on the device and a pass after the last merge does nothing, so all
passes are enqueued at once. `most_merges` bounds them by the symbols there are to merge. A part costs a fixed number of
waits (its sizes decide the next launches) whatever its length, and a few more when it holds a long word.

WHY THREAD ORDER DOES NOT MATTER. Every count is an integer sum made of atomic adds; the winner is the one maximum of a
total order; the order groups and pairs are stored in (which does depend on the threads) is compared by nothing.

WIDTHS. Counts are 64-bit, held as two 32-bit words because not every vendor has a 64-bit atomic (`_count_add`): they
cannot overflow below 2^63 bytes of corpus. Offsets inside one part and the symbols of the distinct pre-tokens are
32-bit: a part is below 2^31 bytes (one pre-token longer than that is refused) and the distinct pre-tokens hold at most
MAX_SYMBOLS bytes together, whatever the length of the corpus.

MEMORY on the device. A part of n bytes with m pre-tokens: 14 n + 12 m while it is cut, then n + 13 m + 20 per slot of
the set (2 m to 4 m slots): with PART_BYTES about 0.6 GB for text, 1.9 GB when every byte is a pre-token. The distinct
pre-tokens: their bytes + 20 each, twice while a part is added. The merge loop: 53 to 69 bytes per symbol of the distinct
pre-tokens. Nothing grows with the corpus except through its distinct pre-tokens.

NO THREAD'S WORK GROWS WITH THE TEXT, whatever its bytes are, so no launch runs into a driver's time limit. A pre-token of
at most WORD_LONG bytes is one thread's: it hashes it, compares it and rewrites it. A longer one (a genome on one line,
one repeated letter) is cut into parts of WORD_PART bytes, a thread each, at every stage: hashed and compared in parts
(`_insert_long`), copied in parts, counted and rewritten in parts (`gpu_part_apply_kernel`; the rule and its proof are
bpe_rule.mojo, ONE WORD IN MANY PARTS). The steps for long words are launched only when the corpus holds one: three more
launches a merge, and nothing is read back for them either. A probe of the set stops after SET_PROBES slots and goes on
in the next launch. The one-threadgroup passes read a few words a part or a block: at most 4096 parts a thread for 2^30
ids. The parts take 40 bytes each, for 1024 ids."""
from std.atomic import Atomic, Ordering
from std.memory import stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from tokenizer.fast.bpe_device import (
    BPE_TPB, BPE_RT, BPE_RB, S_DONE, S_NM, S_TIES, S_NSEL, S_NOCC, S_FAIL, S_BASE, S_TOTAL, S_LEN,
    FNV_OFFSET64, FNV_PRIME64, BpeMerges,
)
from tokenizer.fast.bpe_fast_impl import fast_vocab_from_merges
from tokenizer.gpu.bpe_gpu import (
    I32P, I64P, U8P, BpeGpuClasses, bpe_gpu_ctx, gpu_unit_kernel, gpu_start_kernel,
    gpu_links_kernel, split_words, PART_FIRST, PART_LAST,
    _gtid, _blocks, _up8, _up64, _p8, _p32, _p64, scan_queued, _read_state,
)
from tokenizer.gpu.pretokenize_gpu import gpu_cut_space_led_flag_kernel, gpu_cut_pack_kernel
from tokenizer.train.bpe_rule import (
    BYTE_TOKENS, LINK_DONE, PAIR_NONE, ROLE_LEFT, ROLE_RIGHT, STEP_AFTER, STEP_BEFORE, STEP_MERGES, WORD_LONG, first_merge,
    link_next, link_role, links_from_start, merge_step, most_merges, pair_before, pair_key, pair_left, pair_right, part_cut,
    part_links, training_stops,
)
from tokenizer.train.bpe_train import TrainedVocabulary

#: The corpus bytes one part holds (a part ends at the next place it may be cut). The tables of a part take 15 to 60
#: times its text (module note, MEMORY), so this keeps a part below 2 GB on the device; a smaller part only adds waits.
comptime PART_BYTES = 1 << 25
#: Positions inside one part are int32.
comptime MAX_PART_BYTES = 2147483646
#: The pairs of two single bytes, which own the first places of the pair store.
comptime BYTE_PAIRS = 65536
#: The bytes all distinct pre-tokens may hold: the pair store has BYTE_PAIRS places and at most two more per symbol, and a
#: place + 1 is an int32, so BYTE_PAIRS + 2 * MAX_SYMBOLS must stay below 2^31.
comptime MAX_SYMBOLS = (1 << 30) - BYTE_PAIRS
#: The most slots the set of pre-tokens gets: one thread looks at each slot, and a launch counts its threads in 32 bits on
#: some devices. A part holds fewer than 2^31 pre-tokens, so the set always keeps a free slot.
comptime MAX_SET_SLOTS = 1 << 31

#: The slots of the set one thread looks at in one launch, each with at most one compare of WORD_LONG bytes: at most a
#: million byte compares, about a millisecond, on one thread. The set is at most half full, so a probe is a few slots
#: (2.5 on average with linear probing); text made so that its hashes meet would walk far, and walks on in the next
#: launch instead of holding this one. Fewer slots a launch would add launches for ordinary text's longer clusters.
comptime SET_PROBES: Int = 256
#: The set's own use of a state word that is the merge loop's: a pre-token is still looking for its slot.
comptime SET_LEFT: Int = S_NSEL
#: The same of the word `bpe_gpu_count_part` reads: some pre-token is longer than WORD_LONG.
comptime CUT_LONG: Int = S_NSEL
#: The parts one launch rewrites. Every merged occurrence is several atomic adds, many of them to the same few counts (a
#: genome has sixteen pairs), and those go one after another: 4096 * WORD_PART ids are at most 2^21 merges a launch.
comptime LAUNCH_PARTS: Int = 4096

comptime TK = 2
comptime SPIN_CAP = 1 << 22


# ------------------------------------------------------------------ 64-bit counts over 32-bit atomics


@always_inline
def _count_add(counts: I32P, i: Int, delta: Int64):
    """Add `delta` to count `i`, two words: the low 32 bits, then the high. Exact once every thread is done, in any order:
    the adds to the low word happen one after another, each thread sees whether its own wrapped, and carries that into
    the high word. The high word is touched only when it changes, which a count below 2^32 never asks for."""
    var low = (delta & Int64(0xFFFFFFFF)).cast[DType.uint32]()
    var had = Atomic.fetch_add(counts.unsafe_offset(2 * i), low.cast[DType.int32]()).cast[DType.uint32]()
    var high = (delta >> 32).cast[DType.int32]()
    if had + low < low:
        high += Int32(1)
    if high != Int32(0):
        _ = Atomic.fetch_add(counts.unsafe_offset(2 * i + 1), high)


@always_inline
def _count_get(counts: I32P, i: Int) -> Int64:
    """Count `i`, read by a later launch than the adds."""
    return (Int64(counts[unsafe_offset=2 * i + 1]) << 32) | Int64(counts[unsafe_offset=2 * i].cast[DType.uint32]())


# ------------------------------------------------------------------ distinct pre-tokens


def gpu_piece_len_kernel(bounds: I64P, lens: I32P, m: Int64, st: I32P):
    """One thread per pre-token: its length, the difference of its two bounds; st[CUT_LONG] when one is a long word."""
    var k = _gtid()
    if k < Int(m):
        var n = Int(bounds[unsafe_offset=k + 1] - bounds[unsafe_offset=k])
        lens.unsafe_store(k, Int32(n))
        if n > WORD_LONG:
            st.unsafe_store(CUT_LONG, Int32(1))


def gpu_group_insert_kernel(
    arena: U8P, off: I64P, lens: I32P, times: I64P, weighted: Int64, m: Int64, hkeys: I32P, hcnt: I32P, tmask: Int64,
    st: I32P, turn: Int64, late: U8P, keep: Int64,
):
    """One thread per pre-token (its bytes at arena[off[k]], `times[k]` occurrences with `weighted`, else one): insert it
    into the set (open addressing on its FNV-1a hash, a slot holding pre-token index + 1, claimed by compare-exchange; a
    pre-token of the same bytes met on the probe path adds to that slot's count). Equal pre-tokens share one hash and so
    one probe path, so each distinct one owns exactly one slot and its count is its number of occurrences.

    Launch `turn` looks at the SET_PROBES slots from turn * SET_PROBES on along the path; a pre-token that needs more is
    marked in `late` (and st[SET_LEFT] set), and only those take part in the next launch. A long word is left to
    `gpu_long_find_kernel`. `keep` masks the hash (-1; a test clears bits so that hashes meet)."""
    var k = _gtid()
    if k >= Int(m) or (turn != 0 and late[unsafe_offset=k] == 0):
        return
    var b = Int(off[unsafe_offset=k])
    var plen = Int(lens[unsafe_offset=k])
    if plen > WORD_LONG:
        return
    var add = Int64(1)
    if weighted != 0:
        add = times[unsafe_offset=k]
    var h = FNV_OFFSET64
    for i in range(b, b + plen):
        h = (h ^ UInt64(arena[unsafe_offset=i])) * FNV_PRIME64
    var tm = Int(tmask)
    if turn != 0:
        late.unsafe_store(k, UInt8(0))
    var s = (Int(h & UInt64(keep) & UInt64(tm)) + Int(turn) * SET_PROBES) & tm
    var probes = 0
    while probes < SET_PROBES:
        var cur = Atomic.load[ordering=Ordering.RELAXED](hkeys.unsafe_offset(s))
        if cur == Int32(0):
            var expected = Int32(0)
            if Atomic.compare_exchange[
                success_ordering=Ordering.RELAXED,
                failure_ordering=Ordering.RELAXED,
                weak=True,
            ](hkeys.unsafe_offset(s), expected, Int32(k + 1)):
                _count_add(hcnt, s, add)
                return
            # lost the slot to another thread (or a spurious weak failure): look at it again
            continue
        var other = Int(cur) - 1
        if Int(lens[unsafe_offset=other]) == plen:
            var o = Int(off[unsafe_offset=other])
            var eq = True
            for i in range(plen):
                if arena[unsafe_offset=o + i] != arena[unsafe_offset=b + i]:
                    eq = False
                    break
            if eq:
                _count_add(hcnt, s, add)
                return
        s = (s + 1) & tm
        probes += 1
    late.unsafe_store(k, UInt8(1))
    st.unsafe_store(SET_LEFT, Int32(1))


def gpu_slot_flag_kernel(hkeys: I32P, flags: I32P, ts: Int64):
    """One thread per set slot: 1 where a distinct pre-token sits."""
    var s = _gtid()
    if s >= Int(ts):
        return
    flags.unsafe_store(s, Int32(1) if hkeys[unsafe_offset=s] != Int32(0) else Int32(0))


def gpu_group_write_kernel(
    off: I64P, lens: I32P, hkeys: I32P, hcnt: I32P, gpos: I32P, goff: I64P, glen: I32P, gcnt: I64P, ts: Int64,
):
    """One thread per set slot: its distinct pre-token becomes group gpos[s] (where its bytes are, its length, its
    count)."""
    var s = _gtid()
    if s >= Int(ts):
        return
    var key = Int(hkeys[unsafe_offset=s])
    if key == 0:
        return
    var g = Int(gpos[unsafe_offset=s])
    goff.unsafe_store(g, off[unsafe_offset=key - 1])
    glen.unsafe_store(g, lens[unsafe_offset=key - 1])
    gcnt.unsafe_store(g, _count_get(hcnt, s))


def gpu_group_pack_kernel(arena: U8P, goff: I64P, glen: I32P, at: I32P, packed: U8P, ng: Int64):
    """One thread per group: its bytes to their place in the groups' own buffer (a long word's were copied by
    `gpu_long_pack_kernel`), and its offset there."""
    var g = _gtid()
    if g >= Int(ng):
        return
    var src = Int(goff[unsafe_offset=g])
    var dst = Int(at[unsafe_offset=g])
    if Int(glen[unsafe_offset=g]) <= WORD_LONG:
        for i in range(Int(glen[unsafe_offset=g])):
            packed.unsafe_store(dst + i, arena[unsafe_offset=src + i])
    goff.unsafe_store(g, Int64(dst))


def gpu_group_list_kernel(
    goff: I64P, glen: I32P, gcnt: I64P, ng: Int64, first: Int64, shift: Int64, off: I64P, lens: I32P, times: I64P,
):
    """One thread per group: group g of one set as item first + g of a longer list, its bytes `shift` further on."""
    var g = _gtid()
    if g >= Int(ng):
        return
    var k = Int(first) + g
    off.unsafe_store(k, goff[unsafe_offset=g] + shift)
    lens.unsafe_store(k, glen[unsafe_offset=g])
    times.unsafe_store(k, gcnt[unsafe_offset=g])


# ------------------------------------------------------------------ distinct long pre-tokens
#
# A pre-token of more than WORD_LONG bytes enters the same set as the others, but no thread reads all of it: its parts
# (bpe_gpu.mojo `split_words`) are hashed by a thread each and the hashes added; where its probe meets a pre-token of the
# same length and hash, the parts compare their bytes in a launch of their own, and the probe goes on if one differs.

comptime LOOKING = Int32(-1)  # rep[k]: pre-token k is looking for its slot (from slot at[k] on, -1: from its hash)
comptime SETTLED = Int32(-2)  # it is counted; any other value is the pre-token its bytes are being compared with


@always_inline
def _long_hash(hash: I32P, k: Int, keep: UInt64) -> UInt64:
    return ((UInt64(hash[unsafe_offset=2 * k + 1].cast[DType.uint32]()) << 32) | UInt64(hash[unsafe_offset=2 * k].cast[DType.uint32]())) & keep


def gpu_long_hash_kernel(arena: U8P, off: I64P, item: I32P, at: I32P, plen: I32P, parts: Int64, hash: I32P):
    """One thread per part: the FNV-1a hash of its bytes, mixed with its place in the pre-token, added to the
    pre-token's two 32-bit words (each a sum mod 2^32, so the order of the parts does not matter)."""
    var c = _gtid()
    if c >= Int(parts):
        return
    var b = Int(at[unsafe_offset=c])
    var k = Int(item[unsafe_offset=c])
    var h = FNV_OFFSET64
    for i in range(b, b + Int(plen[unsafe_offset=c])):
        h = (h ^ UInt64(arena[unsafe_offset=i])) * FNV_PRIME64
    h = (h ^ UInt64(b - Int(off[unsafe_offset=k]))) * UInt64(11400714819323198485)
    h = (h ^ (h >> 32)) * FNV_PRIME64
    _ = Atomic.fetch_add(hash.unsafe_offset(2 * k), h.cast[DType.uint32]().cast[DType.int32]())
    _ = Atomic.fetch_add(hash.unsafe_offset(2 * k + 1), (h >> 32).cast[DType.uint32]().cast[DType.int32]())


def gpu_long_find_kernel(
    lens: I32P, times: I64P, weighted: Int64, m: Int64, hash: I32P, keep: UInt64, hkeys: I32P, hcnt: I32P, tmask: Int64,
    at: I32P, rep: I32P,
):
    """One thread per long pre-token still looking: at most SET_PROBES slots on from where it stands. A free slot is
    claimed and counted; a pre-token of the same length and hash is left in rep[k] for the comparison."""
    var k = _gtid()
    if k >= Int(m) or Int(lens[unsafe_offset=k]) <= WORD_LONG or rep[unsafe_offset=k] != LOOKING:
        return
    var tm = Int(tmask)
    var h = _long_hash(hash, k, keep)
    var s = Int(at[unsafe_offset=k])
    if s < 0:
        s = Int((h ^ (h >> 32)) & UInt64(tm))
    var probes = 0
    while probes < SET_PROBES:
        var cur = Atomic.load[ordering=Ordering.RELAXED](hkeys.unsafe_offset(s))
        if cur == Int32(0):
            var expected = Int32(0)
            if Atomic.compare_exchange[
                success_ordering=Ordering.RELAXED,
                failure_ordering=Ordering.RELAXED,
                weak=True,
            ](hkeys.unsafe_offset(s), expected, Int32(k + 1)):
                _count_add(hcnt, s, times[unsafe_offset=k] if weighted != 0 else Int64(1))
                rep.unsafe_store(k, SETTLED)
                return
            continue
        var other = Int(cur) - 1
        if lens[unsafe_offset=other] == lens[unsafe_offset=k] and _long_hash(hash, other, keep) == h:
            rep.unsafe_store(k, Int32(other))
            break
        s = (s + 1) & tm
        probes += 1
    at.unsafe_store(k, Int32(s))


def gpu_long_compare_kernel(
    arena: U8P, off: I64P, item: I32P, at: I32P, plen: I32P, parts: Int64, rep: I32P, differs: U8P,
):
    """One thread per part of a pre-token being compared: 1 for the pre-token when a byte differs."""
    var c = _gtid()
    if c >= Int(parts):
        return
    var k = Int(item[unsafe_offset=c])
    var other = Int(rep[unsafe_offset=k])
    if other < 0:
        return
    var b = Int(at[unsafe_offset=c])
    var o = Int(off[unsafe_offset=other]) + b - Int(off[unsafe_offset=k])
    for i in range(Int(plen[unsafe_offset=c])):
        if arena[unsafe_offset=b + i] != arena[unsafe_offset=o + i]:
            differs.unsafe_store(k, UInt8(1))
            return


def gpu_long_settle_kernel(
    lens: I32P, times: I64P, weighted: Int64, m: Int64, hcnt: I32P, tmask: Int64, at: I32P, rep: I32P, differs: U8P,
    st: I32P,
):
    """One thread per long pre-token: the same bytes as the one in the slot: counted there. Other bytes: on to the next
    slot. st[SET_LEFT] says that one is still looking."""
    var k = _gtid()
    if k >= Int(m) or Int(lens[unsafe_offset=k]) <= WORD_LONG or rep[unsafe_offset=k] == SETTLED:
        return
    if rep[unsafe_offset=k] >= Int32(0):
        if differs[unsafe_offset=k] == 0:
            _count_add(hcnt, Int(at[unsafe_offset=k]), times[unsafe_offset=k] if weighted != 0 else Int64(1))
            rep.unsafe_store(k, SETTLED)
            return
        differs.unsafe_store(k, UInt8(0))
        at.unsafe_store(k, Int32((Int(at[unsafe_offset=k]) + 1) & Int(tmask)))
        rep.unsafe_store(k, LOOKING)
    st.unsafe_store(SET_LEFT, Int32(1))


def gpu_long_pack_kernel(
    arena: U8P, goff: I64P, item: I32P, at: I32P, plen: I32P, parts: Int64, gat: I32P, packed: U8P,
):
    """One thread per part of a long group: its bytes to their place in the groups' own buffer (goff still says where the
    group was)."""
    var c = _gtid()
    if c >= Int(parts):
        return
    var g = Int(item[unsafe_offset=c])
    var src = Int(at[unsafe_offset=c])
    var dst = Int(gat[unsafe_offset=g]) + src - Int(goff[unsafe_offset=g])
    for i in range(Int(plen[unsafe_offset=c])):
        packed.unsafe_store(dst + i, arena[unsafe_offset=src + i])


# ------------------------------------------------------------------ the merge loop
#
# A pair is held as its two token ids; its count sits at the same index. The pair table claims a slot with a 32-bit
# compare-exchange only (64-bit compare-exchange does not exist on every vendor): the slot holds a pair index + 1 whose
# two ids were stored, atomically, before the claim; a reader that sees the claim before the ids reads them by atomic
# loads until they appear (they were written before the claim, so they do appear; nothing else is waited for).


@always_inline
def _pslot2(a: Int32, b: Int32, mask: Int) -> Int:
    var h = ((UInt64(UInt32(a)) << 32) | UInt64(UInt32(b))) * UInt64(11400714819323198485)
    return Int((h >> 32) ^ h) & mask


@always_inline
def _pair_id(pl: I32P, idx: Int, st: I32P) -> Int32:
    """A published pair id, read by atomic load until its writer's store is visible."""
    var v = Atomic.load[ordering=Ordering.RELAXED](pl.unsafe_offset(idx))
    var spins = 0
    while v == Int32(-1):
        spins += 1
        if spins > SPIN_CAP:
            st.unsafe_store(S_FAIL, Int32(5))
            return Int32(-1)
        v = Atomic.load[ordering=Ordering.RELAXED](pl.unsafe_offset(idx))
    return v


@always_inline
def _pair_add2(
    slots: I32P, pl: I32P, pr: I32P, vals: I32P, st: I32P, a: Int32, b: Int32, delta: Int64, mask: Int, pcap: Int,
):
    """Add `delta` to the count of the pair (a, b); a missing pair is inserted. Integer adds commute, so the table after a
    pass does not depend on the order threads ran in. A call takes at most one index; one taken for an insert that then
    finds its pair already present keeps count 0 and is never selected."""
    var s = _pslot2(a, b, mask)
    var mine = -1
    var probes = 0
    while probes <= mask:
        var cur = Atomic.load[ordering=Ordering.RELAXED](slots.unsafe_offset(s))
        if cur == Int32(0):
            if delta < Int64(0):
                st.unsafe_store(S_FAIL, Int32(1))
                return
            if mine < 0:
                mine = Int(Atomic.fetch_add(st.unsafe_offset(S_NOCC), Int32(1)))
                if mine >= pcap:
                    st.unsafe_store(S_FAIL, Int32(2))
                    return
                Atomic.store[ordering=Ordering.RELAXED](pr.unsafe_offset(mine), b)
                Atomic.store[ordering=Ordering.RELAXED](pl.unsafe_offset(mine), a)
            var expected = Int32(0)
            if Atomic.compare_exchange[
                success_ordering=Ordering.RELAXED,
                failure_ordering=Ordering.RELAXED,
                weak=True,
            ](slots.unsafe_offset(s), expected, Int32(mine + 1)):
                _count_add(vals, mine, delta)
                return
            continue
        var idx = Int(cur) - 1
        if _pair_id(pl, idx, st) == a and _pair_id(pr, idx, st) == b:
            _count_add(vals, idx, delta)
            return
        s = (s + 1) & mask
        probes += 1
    st.unsafe_store(S_FAIL, Int32(3))


def gpu_train_seed_kernel(slots: I32P, pl: I32P, pr: I32P, st: I32P, mask: Int64):
    """One thread per pair of two bytes: pair (a, b) takes index 256 a + b of the pair store and a slot of the table. No
    two are equal, so a taken slot is passed over unread."""
    var i = _gtid()
    if i >= BYTE_PAIRS:
        return
    var a = Int32(i // BYTE_TOKENS)
    var b = Int32(i % BYTE_TOKENS)
    pl.unsafe_store(i, a)
    pr.unsafe_store(i, b)
    if i == 0:
        st.unsafe_store(S_NOCC, Int32(BYTE_PAIRS))
    var m = Int(mask)
    var s = _pslot2(a, b, m)
    var probes = 0
    while probes <= m:
        if Atomic.load[ordering=Ordering.RELAXED](slots.unsafe_offset(s)) == Int32(0):
            var expected = Int32(0)
            if Atomic.compare_exchange[
                success_ordering=Ordering.RELAXED,
                failure_ordering=Ordering.RELAXED,
                weak=True,
            ](slots.unsafe_offset(s), expected, Int32(i + 1)):
                return
            continue
        s = (s + 1) & m
        probes += 1
    st.unsafe_store(S_FAIL, Int32(3))


def gpu_train_init_kernel(arena: U8P, goff: I64P, glen: I32P, gcnt: I64P, seq: I32P, vals: I32P, ngroups: Int64):
    """One thread per group: its bytes become ids and its pairs are counted (times the group's count), each at the index
    `gpu_train_seed_kernel` gave it. A long word is its parts' from here on (`gpu_part_init_kernel`): as a group it has no
    ids left."""
    var g = _gtid()
    if g >= Int(ngroups):
        return
    var gs = Int(goff[unsafe_offset=g])
    var n = Int(glen[unsafe_offset=g])
    if n > WORD_LONG:
        glen.unsafe_store(g, Int32(0))
        return
    var c = gcnt[unsafe_offset=g]
    for i in range(n):
        seq.unsafe_store(gs + i, Int32(arena[unsafe_offset=gs + i]))
    for i in range(n - 1):
        _count_add(vals, Int(arena[unsafe_offset=gs + i]) * BYTE_TOKENS + Int(arena[unsafe_offset=gs + i + 1]), c)


def gpu_train_topk_kernel(pl: I32P, pr: I32P, vals: I32P, st: I32P, pc: I64P, pk: I64P, pcap: Int64):
    """Block b's top TK live pairs, in selection order, into pc/pk[b * TK ...]."""
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var sc = stack_allocation[BPE_RT * TK, Scalar[DType.int64], address_space=AddressSpace.SHARED]()
    var sk = stack_allocation[BPE_RT * TK, Scalar[DType.int64], address_space=AddressSpace.SHARED]()
    var lc0 = Int64(0)
    var lk0 = PAIR_NONE
    var lc1 = Int64(0)
    var lk1 = PAIR_NONE
    var live = min(Int(st[unsafe_offset=S_NOCC]), Int(pcap))
    if st[unsafe_offset=S_DONE] != Int32(0):
        live = 0
    var i = b * BPE_RT + tid
    while i < live:
        var c = _count_get(vals, i)
        if c > Int64(0):
            var k = pair_key(pl[unsafe_offset=i], pr[unsafe_offset=i])
            if pair_before(c, k, lc0, lk0):
                lc1 = lc0
                lk1 = lk0
                lc0 = c
                lk0 = k
            elif pair_before(c, k, lc1, lk1):
                lc1 = c
                lk1 = k
        i += BPE_RB * BPE_RT
    sc[unsafe_offset=tid * TK] = lc0
    sk[unsafe_offset=tid * TK] = lk0
    sc[unsafe_offset=tid * TK + 1] = lc1
    sk[unsafe_offset=tid * TK + 1] = lk1
    barrier()
    var half = BPE_RT // 2
    while half > 0:
        if tid < half:
            var da = tid * TK
            var db = (tid + half) * TK
            # The first TK of the two sorted TK-lists at da and db, in selection order, into da.
            var oc0: Int64
            var ok0: Int64
            var oc1: Int64
            var ok1: Int64
            if pair_before(sc[unsafe_offset=da], sk[unsafe_offset=da], sc[unsafe_offset=db], sk[unsafe_offset=db]):
                oc0 = sc[unsafe_offset=da]
                ok0 = sk[unsafe_offset=da]
                if pair_before(sc[unsafe_offset=da + 1], sk[unsafe_offset=da + 1], sc[unsafe_offset=db], sk[unsafe_offset=db]):
                    oc1 = sc[unsafe_offset=da + 1]
                    ok1 = sk[unsafe_offset=da + 1]
                else:
                    oc1 = sc[unsafe_offset=db]
                    ok1 = sk[unsafe_offset=db]
            else:
                oc0 = sc[unsafe_offset=db]
                ok0 = sk[unsafe_offset=db]
                if pair_before(sc[unsafe_offset=da], sk[unsafe_offset=da], sc[unsafe_offset=db + 1], sk[unsafe_offset=db + 1]):
                    oc1 = sc[unsafe_offset=da]
                    ok1 = sk[unsafe_offset=da]
                else:
                    oc1 = sc[unsafe_offset=db + 1]
                    ok1 = sk[unsafe_offset=db + 1]
            sc[unsafe_offset=da] = oc0
            sk[unsafe_offset=da] = ok0
            sc[unsafe_offset=da + 1] = oc1
            sk[unsafe_offset=da + 1] = ok1
        barrier()
        half //= 2
    if tid < TK:
        pc.unsafe_store(b * TK + tid, sc[unsafe_offset=tid])
        pk.unsafe_store(b * TK + tid, sk[unsafe_offset=tid])


def gpu_train_select_kernel(pc: I64P, pk: I64P, st: I32P, sel: I32P, mrg: I32P, most: Int64, minf: Int64):
    """ONE threadgroup of BPE_RB threads over the BPE_RB partial lists: the global top TK, then
    thread 0 picks this pass's merge (the rule's winner; a tie with the runner-up is counted)."""
    var tid = Int(thread_idx.x)
    var sc = stack_allocation[BPE_RB * TK, Scalar[DType.int64], address_space=AddressSpace.SHARED]()
    var sk = stack_allocation[BPE_RB * TK, Scalar[DType.int64], address_space=AddressSpace.SHARED]()
    for j in range(TK):
        sc[unsafe_offset=tid * TK + j] = pc[unsafe_offset=tid * TK + j]
        sk[unsafe_offset=tid * TK + j] = pk[unsafe_offset=tid * TK + j]
    barrier()
    var half = BPE_RB // 2
    while half > 0:
        if tid < half:
            var da = tid * TK
            var db = (tid + half) * TK
            # The first TK of the two sorted TK-lists at da and db, in selection order, into da.
            var oc0: Int64
            var ok0: Int64
            var oc1: Int64
            var ok1: Int64
            if pair_before(sc[unsafe_offset=da], sk[unsafe_offset=da], sc[unsafe_offset=db], sk[unsafe_offset=db]):
                oc0 = sc[unsafe_offset=da]
                ok0 = sk[unsafe_offset=da]
                if pair_before(sc[unsafe_offset=da + 1], sk[unsafe_offset=da + 1], sc[unsafe_offset=db], sk[unsafe_offset=db]):
                    oc1 = sc[unsafe_offset=da + 1]
                    ok1 = sk[unsafe_offset=da + 1]
                else:
                    oc1 = sc[unsafe_offset=db]
                    ok1 = sk[unsafe_offset=db]
            else:
                oc0 = sc[unsafe_offset=db]
                ok0 = sk[unsafe_offset=db]
                if pair_before(sc[unsafe_offset=da], sk[unsafe_offset=da], sc[unsafe_offset=db + 1], sk[unsafe_offset=db + 1]):
                    oc1 = sc[unsafe_offset=da]
                    ok1 = sk[unsafe_offset=da]
                else:
                    oc1 = sc[unsafe_offset=db + 1]
                    ok1 = sk[unsafe_offset=db + 1]
            sc[unsafe_offset=da] = oc0
            sk[unsafe_offset=da] = ok0
            sc[unsafe_offset=da + 1] = oc1
            sk[unsafe_offset=da + 1] = ok1
        barrier()
        half //= 2
    if tid != 0:
        return
    if st[unsafe_offset=S_DONE] != Int32(0):
        st.unsafe_store(S_NSEL, Int32(0))
        return
    var nm = Int(st[unsafe_offset=S_NM])
    var c0 = sc[unsafe_offset=0]
    if nm >= Int(most) or training_stops(c0, minf):
        st.unsafe_store(S_DONE, Int32(1))
        st.unsafe_store(S_NSEL, Int32(0))
        return
    var best = sk[unsafe_offset=0]
    var a0 = pair_left(best)
    var b0 = pair_right(best)
    sel.unsafe_store(0, a0)
    sel.unsafe_store(1, b0)
    mrg.unsafe_store(2 * nm, a0)
    mrg.unsafe_store(2 * nm + 1, b0)
    if sc[unsafe_offset=1] == c0:
        st.unsafe_store(S_TIES, st[unsafe_offset=S_TIES] + Int32(1))
    st.unsafe_store(S_BASE, Int32(BYTE_TOKENS + nm))
    st.unsafe_store(S_NSEL, Int32(1))
    st.unsafe_store(S_NM, Int32(nm + 1))


def gpu_train_apply_kernel(
    seq: I32P, glen: I32P, goff: I64P, gcnt: I64P, slots: I32P, pl: I32P, pr: I32P, vals: I32P, st: I32P,
    sel: I32P, ngroups: Int64, mask: Int64, pcap: Int64,
):
    """One thread per group: the left-to-right non-overlapping rewrite of this pass's merge, in place, with the exact
    change of every count (each broken old pair subtracted once, each new pair added once). What each step does is
    bpe_rule.mojo `merge_step`, shared with the host's `MergeChanges.rewrite`; here the changes go to the device's pair
    table."""
    var g = _gtid()
    if g >= Int(ngroups):
        return
    if Int(st[unsafe_offset=S_NSEL]) == 0:
        return
    var n = Int(glen[unsafe_offset=g])
    var sa = sel[unsafe_offset=0]
    var sb = sel[unsafe_offset=1]
    var ids = seq.unsafe_offset(Int(goff[unsafe_offset=g]))
    var r = first_merge(ids, n, sa, sb)
    if r == n:
        return
    var c = gcnt[unsafe_offset=g]
    var nt = st[unsafe_offset=S_BASE]
    var m = Int(mask)
    var cap = Int(pcap)
    var prev_old = Int32(-1)
    if r > 0:
        prev_old = ids[unsafe_offset=r - 1]
    var prev_new = prev_old
    var w = r
    while r < n:
        var step = merge_step(ids, r, n, sa, sb)
        if step & STEP_MERGES:
            if step & STEP_BEFORE:
                _pair_add2(slots, pl, pr, vals, st, prev_old, sa, -c, m, cap)
                _pair_add2(slots, pl, pr, vals, st, prev_new, nt, c, m, cap)
            _pair_add2(slots, pl, pr, vals, st, sa, sb, -c, m, cap)
            if step & STEP_AFTER:
                var z = ids[unsafe_offset=r + 2]
                _pair_add2(slots, pl, pr, vals, st, sb, z, -c, m, cap)
                _pair_add2(slots, pl, pr, vals, st, nt, z, c, m, cap)
            prev_old = sb
            prev_new = nt
            ids.unsafe_store(w, nt)
            r += 2
        else:
            var x = ids[unsafe_offset=r]
            prev_old = x
            prev_new = x
            ids.unsafe_store(w, x)
            r += 1
        w += 1
    glen.unsafe_store(g, Int32(w))


# A word of more than WORD_LONG bytes is rewritten in parts (bpe_rule.mojo, ONE WORD IN MANY PARTS, with the proof): three
# more steps a merge, launched only when the corpus holds such a word. Part c's ids are seq[at[c] : at[c] + held[c]].


def gpu_part_init_kernel(
    arena: U8P, gcnt: I64P, item: I32P, at: I32P, plen: I32P, ends: I32P, seq: I32P, vals: I32P, first: Int64,
    parts: Int64,
):
    """One thread per part, from part `first` on: its bytes become ids and its pairs are counted, the one with the next
    part's first byte too. Equal pairs in a row are one add (one repeated byte is one pair)."""
    var c = Int(first) + _gtid()
    if c >= Int(parts):
        return
    var b = Int(at[unsafe_offset=c])
    var n = Int(plen[unsafe_offset=c])
    var times = gcnt[unsafe_offset=Int(item[unsafe_offset=c])]
    for i in range(b, b + n):
        seq.unsafe_store(i, Int32(arena[unsafe_offset=i]))
    var pairs = n - 1 if (Int(ends[unsafe_offset=c]) & PART_LAST) != 0 else n
    var held = -1
    var sum = Int64(0)
    for i in range(b, b + pairs):
        var pair = Int(arena[unsafe_offset=i]) * BYTE_TOKENS + Int(arena[unsafe_offset=i + 1])
        if pair != held:
            if held >= 0:
                _count_add(vals, held, sum)
            held = pair
            sum = Int64(0)
        sum += times
    if held >= 0:
        _count_add(vals, held, sum)


def gpu_part_links_kernel(
    seq: I32P, at: I32P, held: I32P, ends: I32P, st: I32P, sel: I32P, links: I32P, head: I32P, tail: I32P, parts: Int64,
):
    """One thread per part: its map of states for this pass's merge and its two outer ids, before any part changes."""
    var c = _gtid()
    if c >= Int(parts) or st[unsafe_offset=S_NSEL] == Int32(0):
        return
    var n = Int(held[unsafe_offset=c])
    var ids = seq.unsafe_offset(Int(at[unsafe_offset=c]))
    var map = part_links(ids, n, sel[unsafe_offset=0], sel[unsafe_offset=1])
    if (Int(ends[unsafe_offset=c]) & PART_FIRST) != 0:
        map = links_from_start(map)
    links.unsafe_store(c, Int32(map))
    if n > 0:
        head.unsafe_store(c, ids[unsafe_offset=0])
        tail.unsafe_store(c, ids[unsafe_offset=n - 1])


def gpu_part_apply_kernel(
    seq: I32P, at: I32P, held: I32P, item: I32P, gcnt: I64P, link: I32P, before: I32P, after: I32P, head: I32P,
    tail: I32P, slots: I32P, pl: I32P, pr: I32P, vals: I32P, st: I32P, sel: I32P, first: Int64, parts: Int64, mask: Int64,
    pcap: Int64,
):
    """One thread per part, from part `first` on: `gpu_train_apply_kernel` for one part of a word, whose neighbours are
    rewritten at the same time. What each id is to the merge is bpe_rule.mojo `link_role`, shared with the host's
    `MergeChanges.rewrite_part`; a pair belongs to the part that holds its right id."""
    var c = Int(first) + _gtid()
    if c >= Int(parts) or st[unsafe_offset=S_NSEL] == Int32(0):
        return
    var n = Int(held[unsafe_offset=c])
    if n == 0:
        return
    var ids = seq.unsafe_offset(Int(at[unsafe_offset=c]))
    var sa = sel[unsafe_offset=0]
    var sb = sel[unsafe_offset=1]
    var nt = st[unsafe_offset=S_BASE]
    var times = gcnt[unsafe_offset=Int(item[unsafe_offset=c])]
    var m = Int(mask)
    var cap = Int(pcap)
    var old = Int32(-1)
    if before[unsafe_offset=c] >= 0:
        old = tail[unsafe_offset=Int(before[unsafe_offset=c])]
    var beyond = Int32(-1)
    if after[unsafe_offset=c] >= 0:
        beyond = head[unsafe_offset=Int(after[unsafe_offset=c])]
    var state = Int(link[unsafe_offset=c])
    var gone = Int64(0)
    var w = 0
    for r in range(n):
        var x = ids[unsafe_offset=r]
        var next = beyond
        if r + 1 < n:
            next = ids[unsafe_offset=r + 1]
        var role = link_role(x, next, state, sa, sb)
        if role == ROLE_RIGHT:
            gone += times
        else:
            if old >= 0:
                if role == ROLE_LEFT:
                    _pair_add2(slots, pl, pr, vals, st, old, sa, -times, m, cap)
                    _pair_add2(slots, pl, pr, vals, st, nt if state == LINK_DONE else old, nt, times, m, cap)
                elif state == LINK_DONE:
                    _pair_add2(slots, pl, pr, vals, st, sb, x, -times, m, cap)
                    _pair_add2(slots, pl, pr, vals, st, nt, x, times, m, cap)
            if role == ROLE_LEFT:
                ids.unsafe_store(w, nt)
            elif w != r:
                ids.unsafe_store(w, x)
            w += 1
        state = link_next(x, state, sa, sb)
        old = x
    if gone != Int64(0):
        _pair_add2(slots, pl, pr, vals, st, sa, sb, -gone, m, cap)
    held.unsafe_store(c, Int32(w))


# ------------------------------------------------------------------ host side


struct BpeGpuGroups(Movable):
    """The distinct pre-tokens of the parts read so far, on the device: their bytes back to back, and per group its
    offset, its length and its 64-bit count."""

    var arena: DeviceBuffer[DType.uint8]
    var off: DeviceBuffer[DType.int64]
    var lens: DeviceBuffer[DType.int32]
    var count: DeviceBuffer[DType.int64]
    var n: Int
    var symbols: Int
    var long: Bool
    """One of them has more than WORD_LONG bytes."""

    def __init__(out self, ctx: DeviceContext, n: Int, symbols: Int) raises:
        self.long = False
        self.arena = ctx.enqueue_create_buffer[DType.uint8](max(symbols, 1))
        self.off = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
        self.lens = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.count = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
        self.n = n
        self.symbols = symbols


def _insert_long(
    ctx: DeviceContext, arena: U8P, off: I64P, lens: I32P, times: I64P, weighted: Int64, m: Int, hkeys: I32P, hcnt: I32P,
    ts: Int, keep: Int64,
) raises:
    """The pre-tokens of more than WORD_LONG bytes into the set of `_distinct`. Equal ones share a hash and a probe path
    and no slot is ever freed, so one that goes on past a slot of other bytes reaches the slot of its own, or claims it."""
    var parts = split_words(ctx, off, lens, m, WORD_LONG)
    var hash = ctx.enqueue_create_buffer[DType.int32](2 * m)
    var at = ctx.enqueue_create_buffer[DType.int32](m)
    var rep = ctx.enqueue_create_buffer[DType.int32](m)
    var differs = ctx.enqueue_create_buffer[DType.uint8](m)
    var st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    hash.enqueue_fill(Int32(0))
    at.enqueue_fill(Int32(-1))
    rep.enqueue_fill(LOOKING)
    differs.enqueue_fill(UInt8(0))
    var pblk = _blocks(parts.n)
    var mblk = _blocks(m)
    ctx.enqueue_function[gpu_long_hash_kernel](
        arena, off, _p32(parts.item), _p32(parts.at), _p32(parts.lens), Int64(parts.n), _p32(hash), grid_dim=pblk,
        block_dim=BPE_TPB,
    )
    while True:  # driver-loop: over the slots long words share (one round, two when a word occurs twice; more only where hashes meet)
        st.enqueue_fill(Int32(0))
        ctx.enqueue_function[gpu_long_find_kernel](
            lens, times, weighted, Int64(m), _p32(hash), UInt64(keep), hkeys, hcnt, Int64(ts - 1), _p32(at), _p32(rep),
            grid_dim=mblk, block_dim=BPE_TPB,
        )
        ctx.enqueue_function[gpu_long_compare_kernel](
            arena, off, _p32(parts.item), _p32(parts.at), _p32(parts.lens), Int64(parts.n), _p32(rep), _p8(differs),
            grid_dim=pblk, block_dim=BPE_TPB,
        )
        ctx.enqueue_function[gpu_long_settle_kernel](
            lens, times, weighted, Int64(m), hcnt, Int64(ts - 1), _p32(at), _p32(rep), _p8(differs), _p32(st),
            grid_dim=mblk, block_dim=BPE_TPB,
        )
        if _read_state(ctx, st)[SET_LEFT] == Int32(0):
            break
    _ = parts^
    _ = hash^
    _ = at^
    _ = rep^
    _ = differs^
    _ = st^


def _distinct(
    ctx: DeviceContext, arena: U8P, off: I64P, lens: I32P, times: I64P, weighted: Bool, m: Int, long: Bool,
    keep: Int64 = Int64(-1),
) raises -> BpeGpuGroups:
    """The distinct ones of m > 0 pre-tokens (bytes at arena[off[k]], lens[k] of them, times[k] occurrences with
    `weighted`, else one each; `long`: one has more than WORD_LONG bytes), in buffers of their own. Returns synchronized:
    the caller may release its inputs. `keep` masks every hash, for a test: the bytes alone decide, so it cannot reach
    the result."""
    var ts = 1024
    while ts < 2 * m and ts < MAX_SET_SLOTS:
        ts *= 2
    var hkeys = ctx.enqueue_create_buffer[DType.int32](ts)
    var hcnt = ctx.enqueue_create_buffer[DType.int32](2 * ts)
    var flags = ctx.enqueue_create_buffer[DType.int32](ts)
    var gpos = ctx.enqueue_create_buffer[DType.int32](ts + 1)
    var st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    var late = ctx.enqueue_create_buffer[DType.uint8](m)
    var weigh = Int64(1) if weighted else Int64(0)
    hkeys.enqueue_fill(Int32(0))
    hcnt.enqueue_fill(Int32(0))
    late.enqueue_fill(UInt8(0))
    if long:
        _insert_long(ctx, arena, off, lens, times, weigh, m, _p32(hkeys), _p32(hcnt), ts, keep)
    var words = List[Int32]()
    var turn = 0
    while True:  # driver-loop: over the stretches of SET_PROBES slots (one, unless hashes meet)
        if turn * SET_PROBES > ts:
            raise Error("RuntimeError: bpe_train (gpu): the pre-token set overflowed")
        st.enqueue_fill(Int32(0))
        ctx.enqueue_function[gpu_group_insert_kernel](
            arena, off, lens, times, weigh, Int64(m), _p32(hkeys), _p32(hcnt), Int64(ts - 1), _p32(st), Int64(turn),
            _p8(late), keep, grid_dim=_blocks(m), block_dim=BPE_TPB,
        )
        ctx.enqueue_function[gpu_slot_flag_kernel](
            _p32(hkeys), _p32(flags), Int64(ts), grid_dim=_blocks(ts), block_dim=BPE_TPB,
        )
        var sums = scan_queued(ctx, _p32(flags), _p32(gpos), _p32(st), ts)
        words = _read_state(ctx, st)
        _ = sums^
        if words[SET_LEFT] == Int32(0):
            break
        turn += 1
    _ = late^
    var ng = Int(words[S_TOTAL])
    var goff = ctx.enqueue_create_buffer[DType.int64](ng)
    var glen = ctx.enqueue_create_buffer[DType.int32](ng)
    var gcnt = ctx.enqueue_create_buffer[DType.int64](ng)
    var at = ctx.enqueue_create_buffer[DType.int32](ng + 1)
    ctx.enqueue_function[gpu_group_write_kernel](
        off, lens, _p32(hkeys), _p32(hcnt), _p32(gpos), _p64(goff), _p32(glen), _p64(gcnt), Int64(ts),
        grid_dim=_blocks(ts), block_dim=BPE_TPB,
    )
    var length_sums = scan_queued(ctx, _p32(glen), _p32(at), _p32(st), ng)
    words = _read_state(ctx, st)
    _ = length_sums^
    _ = hkeys^
    _ = hcnt^
    _ = flags^
    _ = gpos^
    var made = BpeGpuGroups(ctx, 0, Int(words[S_TOTAL]))
    if long:
        var parts = split_words(ctx, _p64(goff), _p32(glen), ng, WORD_LONG)
        ctx.enqueue_function[gpu_long_pack_kernel](
            arena, _p64(goff), _p32(parts.item), _p32(parts.at), _p32(parts.lens), Int64(parts.n), _p32(at),
            _p8(made.arena), grid_dim=_blocks(parts.n), block_dim=BPE_TPB,
        )
        ctx.synchronize()
        _ = parts^
    ctx.enqueue_function[gpu_group_pack_kernel](
        arena, _p64(goff), _p32(glen), _p32(at), _p8(made.arena), Int64(ng), grid_dim=_blocks(ng), block_dim=BPE_TPB,
    )
    ctx.synchronize()
    _ = at^
    _ = st^
    made.off = goff^
    made.lens = glen^
    made.count = gcnt^
    made.n = ng
    made.long = long
    return made^


def _add_groups(ctx: DeviceContext, mut total: BpeGpuGroups, var part: BpeGpuGroups) raises:
    """The groups of one more part added to `total`: one list of both, reduced with their counts."""
    if total.n == 0:
        total = part^
        return
    var symbols = total.symbols + part.symbols
    if symbols > MAX_PART_BYTES:
        raise Error("ValueError: bpe_train (gpu): the distinct pre-tokens of the corpus hold more than "
            + String(MAX_SYMBOLS) + " bytes")
    var m = total.n + part.n
    var arena = ctx.enqueue_create_buffer[DType.uint8](symbols)
    var off = ctx.enqueue_create_buffer[DType.int64](m)
    var lens = ctx.enqueue_create_buffer[DType.int32](m)
    var times = ctx.enqueue_create_buffer[DType.int64](m)
    ctx.enqueue_copy(
        dst_buf=arena.create_sub_buffer[DType.uint8](0, total.symbols),
        src_buf=total.arena.create_sub_buffer[DType.uint8](0, total.symbols),
    )
    ctx.enqueue_copy(
        dst_buf=arena.create_sub_buffer[DType.uint8](total.symbols, part.symbols),
        src_buf=part.arena.create_sub_buffer[DType.uint8](0, part.symbols),
    )
    ctx.enqueue_function[gpu_group_list_kernel](
        _p64(total.off), _p32(total.lens), _p64(total.count), Int64(total.n), Int64(0), Int64(0), _p64(off), _p32(lens),
        _p64(times), grid_dim=_blocks(total.n), block_dim=BPE_TPB,
    )
    ctx.enqueue_function[gpu_group_list_kernel](
        _p64(part.off), _p32(part.lens), _p64(part.count), Int64(part.n), Int64(total.n), Int64(total.symbols), _p64(off),
        _p32(lens), _p64(times), grid_dim=_blocks(part.n), block_dim=BPE_TPB,
    )
    ctx.synchronize()
    var long = total.long or part.long
    _ = part^
    total = _distinct(ctx, _p8(arena), _p64(off), _p32(lens), _p64(times), True, m, long)
    _ = arena^
    _ = off^
    _ = lens^
    _ = times^


def bpe_gpu_count_part(
    ctx: DeviceContext, classes: BpeGpuClasses, text: U8P, offs: I64P, ndocs: Int, n: Int, mut total: BpeGpuGroups,
) raises:
    """One part of the corpus on the device (`text`, n > 0 bytes below MAX_PART_BYTES, cut into `ndocs` documents at
    `offs`: ndocs + 1 offsets, 0 and n included) pre-tokenized, each document alone, and its distinct pre-tokens added to
    `total`. Returns synchronized: the caller may release the part."""
    var nblk = _blocks(n)
    var mflag = ctx.enqueue_create_buffer[DType.uint8](n)
    var ustart = ctx.enqueue_create_buffer[DType.uint8](n)
    var ulen = ctx.enqueue_create_buffer[DType.uint8](n)
    var ucls = ctx.enqueue_create_buffer[DType.uint8](n)
    var tflag = ctx.enqueue_create_buffer[DType.uint8](n)
    var on = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var pfx = ctx.enqueue_create_buffer[DType.int32](n + 2)
    var st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    mflag.enqueue_fill(UInt8(0))  # no `<|endoftext|>` recognition: training reads the literal as text
    st.enqueue_fill(Int32(0))
    ctx.enqueue_function[gpu_unit_kernel](
        text, offs, Int64(ndocs), Int64(n), _p8(mflag), Int64(0), Int64(0),
        _p64(classes.letters), Int64(classes.nl), _p64(classes.numbers), Int64(classes.nn),
        _p64(classes.spaces), Int64(classes.ns), _p8(ustart), _p8(ulen), _p8(ucls),
        grid_dim=nblk, block_dim=BPE_TPB,
    )
    ctx.enqueue_function[gpu_start_kernel](
        text, offs, Int64(ndocs), Int64(n), _p8(mflag), Int64(0), _p8(ustart), _p8(ulen), _p8(ucls), _p8(tflag),
        grid_dim=nblk, block_dim=BPE_TPB,
    )
    # Every document's first byte starts a pre-token, so the next start (or n) is always this one's end.
    ctx.enqueue_function[gpu_cut_space_led_flag_kernel](
        _p8(tflag), Int64(n), _p32(on), grid_dim=_blocks(n + 1), block_dim=BPE_TPB,
    )
    var sums = scan_queued(ctx, _p32(on), _p32(pfx), _p32(st), n + 1)
    var words = _read_state(ctx, st)
    _ = sums^
    _ = mflag^
    _ = ustart^
    _ = ulen^
    _ = ucls^
    _ = tflag^
    var m = Int(words[S_TOTAL]) - 1
    if m < 1:
        raise Error("RuntimeError: bpe_train (gpu): the pre-tokenizer found nothing in " + String(n) + " bytes")
    var bounds = ctx.enqueue_create_buffer[DType.int64](m + 1)
    var lens = ctx.enqueue_create_buffer[DType.int32](m)
    ctx.enqueue_function[gpu_cut_pack_kernel](
        _p32(on), _p32(pfx), Int64(n + 1), _p64(bounds), grid_dim=_blocks(n + 1), block_dim=BPE_TPB,
    )
    ctx.enqueue_function[gpu_piece_len_kernel](
        _p64(bounds), _p32(lens), Int64(m), _p32(st), grid_dim=_blocks(m), block_dim=BPE_TPB,
    )
    var long = _read_state(ctx, st)[CUT_LONG] != Int32(0)
    _ = on^
    _ = pfx^
    _ = st^
    var part = _distinct(ctx, text, _p64(bounds), _p32(lens), _p64(bounds), False, m, long)
    _ = bounds^
    _ = lens^
    _add_groups(ctx, total, part^)


def bpe_gpu_count_text(
    ctx: DeviceContext, classes: BpeGpuClasses, text_addr: Int, offs_host: List[Int64], part_bytes: Int,
    mut total: BpeGpuGroups,
) raises:
    """The documents of host text (document d is the bytes `[offs_host[d], offs_host[d + 1])` at `text_addr`, offset 0
    first) read in parts of about `part_bytes`, each uploaded once. A part ends at the first place at or after that many
    bytes where the corpus may be cut; a document cut there is two documents with the same pre-tokens."""
    var ndocs = len(offs_host) - 1
    var n = Int(offs_host[ndocs])
    var text = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=text_addr)
    var at = 0
    var d = 0  # the document holding `at`
    while at < n:  # driver-loop: over the parts of the corpus
        var end = n
        var last = d
        if n - at > part_bytes:
            var want = at + part_bytes
            while Int(offs_host[last + 1]) <= want:  # driver-loop: over the documents of a part
                last += 1
            end = part_cut(text, want, max(Int(offs_host[last]), at), Int(offs_host[last + 1]))
        var m = end - at
        if m > MAX_PART_BYTES:
            raise Error("ValueError: bpe_train (gpu): " + String(m) + " bytes in a row hold no place to cut the text; "
                + "at most " + String(MAX_PART_BYTES))
        var offs = List[Int64]()
        offs.append(Int64(0))
        while d < ndocs and Int(offs_host[d + 1]) < end:  # driver-loop: over the documents of a part (their offsets)
            offs.append(offs_host[d + 1] - Int64(at))
            d += 1
        offs.append(Int64(m))
        var d_text = ctx.enqueue_create_buffer[DType.uint8](m)
        var d_offs = ctx.enqueue_create_buffer[DType.int64](len(offs))
        _up8(ctx, d_text, text_addr + at, m)
        _up64(ctx, d_offs, Int(offs.unsafe_ptr()), len(offs))
        bpe_gpu_count_part(ctx, classes, _p8(d_text), _p64(d_offs), len(offs) - 1, m, total)
        _ = d_text^
        _ = d_offs^
        _ = len(offs)
        at = end


def bpe_gpu_merge(
    ctx: DeviceContext, groups: BpeGpuGroups, vocab_size: Int, min_frequency: Int, mut merges: BpeMerges,
) raises:
    """The merge loop over the counted groups, every step on the device (module note). The merges land in `merges` (room
    for 2 * (vocab_size - 256) words); the groups' lengths are used up."""
    var ng = groups.n
    var symbols = groups.symbols
    var most = most_merges(vocab_size, symbols, ng)
    if most == 0:
        return
    if symbols > MAX_SYMBOLS:
        raise Error("ValueError: bpe_train (gpu): the distinct pre-tokens of the corpus hold " + String(symbols)
            + " bytes; at most " + String(MAX_SYMBOLS))
    # An index of the pair store is taken by the byte pairs and by an add of a new pair. A merged occurrence makes at most
    # two of those and removes one symbol, so the store cannot fill; the slot table keeps its load at or below 1/2.
    var pcap = BYTE_PAIRS + 2 * (symbols - ng)
    var ts = 1024
    while ts < 2 * pcap:
        ts *= 2
    var seq = ctx.enqueue_create_buffer[DType.int32](symbols)
    var slots = ctx.enqueue_create_buffer[DType.int32](ts)
    var pl = ctx.enqueue_create_buffer[DType.int32](pcap)
    var pr = ctx.enqueue_create_buffer[DType.int32](pcap)
    var vals = ctx.enqueue_create_buffer[DType.int32](2 * pcap)
    var st = ctx.enqueue_create_buffer[DType.int32](S_LEN)
    var sel = ctx.enqueue_create_buffer[DType.int32](2)
    var mrg = ctx.enqueue_create_buffer[DType.int32](2 * most)
    var pc = ctx.enqueue_create_buffer[DType.int64](BPE_RB * TK)
    var pk = ctx.enqueue_create_buffer[DType.int64](BPE_RB * TK)
    slots.enqueue_fill(Int32(0))
    pl.enqueue_fill(Int32(-1))
    pr.enqueue_fill(Int32(-1))
    vals.enqueue_fill(Int32(0))
    st.enqueue_fill(Int32(0))
    mrg.enqueue_fill(Int32(0))
    var gb = _blocks(ng)
    var mask = ts - 1
    ctx.enqueue_function[gpu_train_seed_kernel](
        _p32(slots), _p32(pl), _p32(pr), _p32(st), Int64(mask), grid_dim=_blocks(BYTE_PAIRS), block_dim=BPE_TPB,
    )
    var parts = split_words(ctx, _p64(groups.off), _p32(groups.lens), ng if groups.long else 1, WORD_LONG)
    var np = parts.n
    var links = ctx.enqueue_create_buffer[DType.int32](max(np, 1))
    var link = ctx.enqueue_create_buffer[DType.int32](max(np, 1))
    var before = ctx.enqueue_create_buffer[DType.int32](max(np, 1))
    var after = ctx.enqueue_create_buffer[DType.int32](max(np, 1))
    var head = ctx.enqueue_create_buffer[DType.int32](max(np, 1))
    var tail = ctx.enqueue_create_buffer[DType.int32](max(np, 1))
    ctx.enqueue_function[gpu_train_init_kernel](
        _p8(groups.arena), _p64(groups.off), _p32(groups.lens), _p64(groups.count), _p32(seq), _p32(vals), Int64(ng),
        grid_dim=gb, block_dim=BPE_TPB,
    )
    for first in range(0, np, LAUNCH_PARTS):  # driver-loop: over the launches of one step (the parts of long words)
        ctx.enqueue_function[gpu_part_init_kernel](
            _p8(groups.arena), _p64(groups.count), _p32(parts.item), _p32(parts.at), _p32(parts.lens), _p32(parts.ends),
            _p32(seq), _p32(vals), Int64(first), Int64(np), grid_dim=_blocks(min(np - first, LAUNCH_PARTS)),
            block_dim=BPE_TPB,
        )
    for _p in range(most):  # driver-loop: over merge passes (no read-back; a pass after done is a no-op)
        ctx.enqueue_function[gpu_train_topk_kernel](
            _p32(pl), _p32(pr), _p32(vals), _p32(st), _p64(pc), _p64(pk), Int64(pcap), grid_dim=BPE_RB, block_dim=BPE_RT,
        )
        ctx.enqueue_function[gpu_train_select_kernel](  # small-launch(one threadgroup over BPE_RB partial lists)
            _p64(pc), _p64(pk), _p32(st), _p32(sel), _p32(mrg), Int64(most), Int64(min_frequency),
            grid_dim=1, block_dim=BPE_RB,
        )
        ctx.enqueue_function[gpu_train_apply_kernel](
            _p32(seq), _p32(groups.lens), _p64(groups.off), _p64(groups.count), _p32(slots), _p32(pl), _p32(pr),
            _p32(vals), _p32(st), _p32(sel), Int64(ng), Int64(mask), Int64(pcap), grid_dim=gb, block_dim=BPE_TPB,
        )
        if np == 0:
            continue
        ctx.enqueue_function[gpu_part_links_kernel](
            _p32(seq), _p32(parts.at), _p32(parts.lens), _p32(parts.ends), _p32(st), _p32(sel), _p32(links), _p32(head),
            _p32(tail), Int64(np), grid_dim=_blocks(np), block_dim=BPE_TPB,
        )
        ctx.enqueue_function[gpu_links_kernel](  # small-launch(one threadgroup over the parts, in BPE_RT stretches)
            _p32(parts.lens), _p32(parts.ends), _p32(links), _p32(link), _p32(before), _p32(after), _p32(st),
            Int64(S_NSEL), Int64(np), grid_dim=1, block_dim=BPE_RT,
        )
        for first in range(0, np, LAUNCH_PARTS):  # driver-loop: over the launches of one step (the parts of long words)
            ctx.enqueue_function[gpu_part_apply_kernel](
                _p32(seq), _p32(parts.at), _p32(parts.lens), _p32(parts.item), _p64(groups.count), _p32(link),
                _p32(before), _p32(after), _p32(head), _p32(tail), _p32(slots), _p32(pl), _p32(pr), _p32(vals), _p32(st),
                _p32(sel), Int64(first), Int64(np), Int64(mask), Int64(pcap),
                grid_dim=_blocks(min(np - first, LAUNCH_PARTS)), block_dim=BPE_TPB,
            )
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(h_st.unsafe_ptr())), src_buf=st)
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=Int(merges.pairs.unsafe_ptr())), src_buf=mrg)
    ctx.synchronize()
    if h_st[S_FAIL] != Int32(0):
        raise Error("RuntimeError: bpe_train (gpu): the pair table failed (code " + String(Int(h_st[S_FAIL])) + ")")
    merges.n_merges = Int(h_st[S_NM])
    merges.n_ties = Int(h_st[S_TIES])
    _ = groups.n
    _ = seq^
    _ = slots^
    _ = pl^
    _ = pr^
    _ = vals^
    _ = st^
    _ = sel^
    _ = mrg^
    _ = pc^
    _ = pk^
    _ = parts^
    _ = links^
    _ = link^
    _ = before^
    _ = after^
    _ = head^
    _ = tail^


def bpe_gpu_train_into(
    classes_table: BpeGpuClasses, text_addr: Int, n: Int, offs_host: List[Int64], vocab_size: Int, min_frequency: Int,
    part_bytes: Int = PART_BYTES,
) raises -> TrainedVocabulary:
    """`BpeVocabularyTrainer.train` on the GPU: the host trainer's result, merge for merge (module note). The n bytes at
    `text_addr` are the documents back to back (`offs_host`: one more offset than documents, 0 and n included);
    `classes_table` holds the Unicode class tables on the device. `part_bytes` sets the length of a part for a test; it
    cannot reach the result."""
    if vocab_size < 256:
        raise Error("ValueError: vocab_size is below the 256 single-byte tokens")
    if min_frequency < 1:
        raise Error("ValueError: min_frequency must be at least 1")
    var ctx = bpe_gpu_ctx()
    var groups = BpeGpuGroups(ctx, 0, 0)
    if n > 0:
        bpe_gpu_count_text(ctx, classes_table, text_addr, offs_host, max(part_bytes, 1), groups)
    # Every vocabulary size counts the groups, as the host trainer reports them; 256 runs no merge pass.
    var merges = BpeMerges(2 * max(most_merges(vocab_size, groups.symbols, groups.n), 1))
    bpe_gpu_merge(ctx, groups, vocab_size, min_frequency, merges)
    return fast_vocab_from_merges(merges, groups.n)
