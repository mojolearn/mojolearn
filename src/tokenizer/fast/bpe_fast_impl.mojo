# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed work behind the FAST tokenizer shell (bindings/_mojolearn_tokenizer_fast.mojo) and shared
with the GPU tokenizer (`tokenizer/gpu`, binding `_mojolearn_x_tokenizer`).

The shell reads the flags word below. Its device trainer and encoder (the opt-in `-D MOJOLEARN_BPE_*`
arms) were deleted 2026-12-03, and with them every operation of the shell: the refusing train and
encode bodies, the rank-table load and the two handle types went in audit ALM2 (wave 6; code
recoverable at that deletion's parent commit). `fast_vocab_from_merges` and
`fast_bpe_trained_copy_into` are the GPU tokenizer's. No Python import.
"""
from std.memory import unsafe_memcpy

from tokenizer.train.bpe_train import TrainedVocabulary, trained_vocab_from_pairs
from tokenizer.fast.bpe_device import BpeMerges
# TOMBSTONE: MOJOLEARN_BPE_ALL, MOJOLEARN_BPE_TRAIN_DEVICE, MOJOLEARN_BPE_ENCODE_DEVICE, MOJOLEARN_BPE_MERGE_BATCH,
# MOJOLEARN_BPE_GROUP_FILTER, MOJOLEARN_BPE_LIVEBUF (never measured Apple fast opt-in arms, restored 2026-11-15) deleted
# again 2026-12-03 by lane/purge-classical; code recoverable at c5085ac112. The device trainer and encoder of this
# shell went with them (the GPU tokenizer is tokenizer/gpu, binding _mojolearn_x_tokenizer); train and encode refuse.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BPE_ALL.purge-classical.patch; record in docs/TOMBSTONES.md.
# Audit ALM2 (wave 6): the refusing train / encode bodies, the rank-table load (`fast_bpe_load_text`) and the
# `FastBpeHandle` / `FastTrainedHandle` types of the shell's deleted by-name functions are deleted too; code
# recoverable at that deletion's parent commit.


def bpe_fast_flag_list() -> List[Bool]:
    """[train_device, encode_device, merge_batch, group_filter, livebuf]: what this build compiled.
    Every one is False since the arms were deleted (2026-12-03); the ABI keeps its five words."""
    return List[Bool](length=5, fill=False)


def _u8_ptr(addr: Int) raises -> MutPointer[UInt8, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null uint8 buffer address")
    return MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=addr)


def _i64_ptr(addr: Int) raises -> MutPointer[Int64, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null int64 buffer address")
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr)


def fast_vocab_from_merges(merges: BpeMerges, n_groups: Int) raises -> TrainedVocabulary:
    """The trained vocabulary as train_bpe writes it (`tokenizer/train/bpe_train.mojo`
    `trained_vocab_from_pairs`, the one body, shared with the GPU side of `lm_corpus.prepare`)."""
    var pairs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(merges.pairs.unsafe_ptr()))
    var vocab = trained_vocab_from_pairs(pairs, merges.n_merges, merges.n_ties, n_groups)
    _ = len(merges.pairs)
    return vocab^


def fast_bpe_trained_copy_into(
    v: TrainedVocabulary,
    arena_address: Int,
    lengths_address: Int,
    nm: Int,
    left_address: Int,
    right_address: Int,
) raises:
    """`bpe_trained_copy`'s work: token bytes in rank order, lengths, merges, as the host binding
    writes them. `fast_vocab_from_merges` fills the arena in rank order (token k's bytes start
    where token k - 1's end), so each array is one copy."""
    var arena = _u8_ptr(arena_address)
    var lengths = _i64_ptr(lengths_address)
    unsafe_memcpy(dest=arena, src=v.arena.unsafe_ptr(), count=len(v.arena))
    unsafe_memcpy(dest=lengths, src=v.length.unsafe_ptr().bitcast[Int64](), count=v.n_tokens())
    if nm > 0:
        unsafe_memcpy(dest=_i64_ptr(left_address), src=v.merge_left.unsafe_ptr().bitcast[Int64](), count=nm)
        unsafe_memcpy(dest=_i64_ptr(right_address), src=v.merge_right.unsafe_ptr().bitcast[Int64](), count=nm)
