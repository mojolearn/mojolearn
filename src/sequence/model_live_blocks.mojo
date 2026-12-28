# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A BOUND OPTIMIZER'S BLOCK, what the two columns share (lane w1078, 2026-12-28): the order of a block's buffers, the
search of the kept blocks and the block's addresses as the step reads them (sequence/model_live_step.mojo `LiveBufs`).
The stores themselves stay with their column (sequence/model_live_device.mojo: device buffers and pinned staging words;
sequence/model_live_host.mojo: lists of words); each is a `LiveBlocks` here. No device import, no state."""
from autograd.optim import ClipPlan
from sequence.model_live_step import LiveBufs

#: the block's buffers, in this order
comptime _B_G = 0        # the kept gradient (N)
comptime _B_S1 = 1       # the state slots (N, or Adafactor's rows / columns; 1 when the form keeps none)
comptime _B_S2 = 2
comptime _B_S3 = 3
comptime _B_PF = 4       # the packed parameters (N when packed, else 1)
comptime _B_CLIP_NODES = 5  # the clip's leaves (autograd/optim.mojo clip_tensors_norm)
comptime _B_CELL = 6     # the clip's cell [total_norm, coef, ...] (CLIP_CELL_WORDS)
comptime _B_AMP = 7      # the GradScaler's cell (AMP_CELL_WORDS; only the flag word is read)
comptime _B_LAMB_U = 8
comptime _B_LAMB_TAB = 9
comptime _B_LAMB_A = 10
comptime _B_LAMB_B = 11
comptime _B_LAMB_NRM = 12
comptime _B_LAMB_RATIO = 13
comptime _B_LAMB_SCAL = 14
comptime _B_AF_U = 15
comptime _B_AF_SC = 16
comptime _B_AF_PARTS = 17
comptime _B_CLIP_TAB = 18   # the clip's table of every tensor
comptime _BUFFERS = 19


trait LiveBlocks:
    """A column's store of blocks, as the shared step reads it (its lock is held)."""

    def block_address(self, i: Int, k: Int) -> Int:
        """Block i's buffer k (`_B_*`), as an address of this column."""
        ...

    def block_clip(self, i: Int) -> ClipPlan:
        """Block i's clip plan."""
        ...

    def block_lamb_at(self, i: Int) -> Int:
        """The host address of block i's LAMB pairs [table offset, block count], one a range."""
        ...


def live_block_find(keys: List[Int], key: Int) -> Int:
    """The index of the block of optimizer `key`, or -1 (the store's lock is held)."""
    for i in range(len(keys)):  # driver-loop: over the kept blocks (one an optimizer bound to a model)
        if keys[i] == key:
            return i
    return -1


def live_block_bufs[S: LiveBlocks, //](store: S, i: Int) -> LiveBufs:
    """Block i's addresses (the stepped parameters are set by the caller)."""
    var b = LiveBufs()
    b.G = store.block_address(i, _B_G)
    # every slot the form's kinds read is sized by the request's LS_SLOTS mask (N words); the others are one-word
    # buffers op_opt never reads for those kinds (a model of one parameter has one-word slots that ARE read)
    b.S1 = store.block_address(i, _B_S1)
    b.S2 = store.block_address(i, _B_S2)
    b.S3 = store.block_address(i, _B_S3)
    b.clip_nodes = store.block_address(i, _B_CLIP_NODES)
    b.clip_tab = store.block_address(i, _B_CLIP_TAB)
    b.clip = store.block_clip(i)
    b.cell = store.block_address(i, _B_CELL)
    b.amp = store.block_address(i, _B_AMP)
    b.lamb_U = store.block_address(i, _B_LAMB_U)
    b.lamb_tab = store.block_address(i, _B_LAMB_TAB)
    b.lamb_a = store.block_address(i, _B_LAMB_A)
    b.lamb_b = store.block_address(i, _B_LAMB_B)
    b.lamb_nrm = store.block_address(i, _B_LAMB_NRM)
    b.lamb_ratio = store.block_address(i, _B_LAMB_RATIO)
    b.lamb_scal = store.block_address(i, _B_LAMB_SCAL)
    b.lamb_at = store.block_lamb_at(i)  # host words the store keeps (the lock is held for the step)
    b.af_U = store.block_address(i, _B_AF_U)
    b.af_scales = store.block_address(i, _B_AF_SC)
    b.af_parts = store.block_address(i, _B_AF_PARTS)
    return b
