# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BATCH SOURCE'S TYPED WORDS (lane untangle-nn, 2026-12-09): `BatchSourceSpec`, moved UNCHANGED out of
autograd/batch_source.mojo (which imports it back), so the front's BatchSource split form
(capi/split/front/autograd/seam_nnrt_source.mojo) and the session store (autograd/session_store.mojo) hold a spec
without compiling the batch source's reader, executor or kernels. A word module: std only, no state."""


struct BatchSourceSpec(Copyable, Movable):
    """The typed words of a `BatchSource` handle, read once at UNPACK: the directory, rows per batch, the Program
    input fields in capture order, the fit target's field (0: none), shuffle, seed, batches per bucket window, the
    fingerprint the handle was opened with, whether its index was sealed (module note THE SEAL; a word of the
    handle, set at open and read by the resume doors, not an input of `batch_source_open`), and the consumed
    position."""

    var path: String
    var batch: Int
    var inputs: List[Int]
    var target: Int
    var shuffle: Bool
    var seed: UInt64
    var bucket: Int
    var fingerprint: UInt64
    var sealed: Bool
    var epoch: Int
    var consumed: Int

    def __init__(out self):
        self.path = String("")
        self.batch = 1
        self.inputs = List[Int]()
        self.target = 0
        self.shuffle = True
        self.seed = 0
        self.bucket = 1
        self.fingerprint = 0
        self.sealed = False
        self.epoch = 0
        self.consumed = 0
