# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BUFFERS AN EXECUTOR KEEPS FOR ITS LIFE (lane fft-3, 2026-11-29): constant tables an operation makes once and reads
on every later call on the same executor (the spectral tape's twiddles, chirps, real twiddles and Bluestein filter
spectra, autograd/spectral_api.mojo), so a training step's forward and backward and every later step upload none.

The store holds only words (the caller's key, the buffer's address and float count); the buffers themselves are the
executor's own `alloc` buffers, freed by that executor: on eviction through its `free`, else with everything else
it allocated when it ends. One owner frees, the executor that allocated. A POOLED device executor's store is its
sub-pool's (lane devices-gaps-b, sequence/exec_device.mojo `_SeqPool.kept`): the tables stay taken in the sub-pool when
the executor ends and the next executor that takes it reads them, so a public call that makes a fresh pooled executor
(a Sequential predict) uploads none after the first.

Least recently used first out past SEQ_EXEC_KEPT_WORDS, never the SEQ_EXEC_KEPT_RECENT most recently used (one
operation reads at most four kept buffers together, so a buffer handed out for the operation in progress is never
the one evicted). An executor that never keeps a buffer pays three empty lists and a word at construction, nothing
per call."""

#: The float32 words an executor keeps at most (64 MiB, the x_fft column stores' cap: every table of every length
#: up to 2**21 points fits a few times over).
comptime SEQ_EXEC_KEPT_WORDS = 16 << 20
#: The most recently used kept buffers that are never evicted.
comptime SEQ_EXEC_KEPT_RECENT = 4


struct ExecKept(Defaultable, Movable):
    var keys: List[Int]
    var addrs: List[Int]
    var words: List[Int]
    var total: Int

    def __init__(out self):
        self.keys = List[Int]()
        self.addrs = List[Int]()
        self.words = List[Int]()
        self.total = 0

    def find(mut self, key: Int) -> Int:
        """The address kept under `key`, or 0; a hit becomes the most recently used."""
        for i in range(len(self.keys)):  # small-loop(keys: the buffers this executor keeps, a few dozen): key lookup, no data
            if self.keys[i] == key:
                var addr = self.addrs[i]
                if i != len(self.keys) - 1:
                    var w = self.words[i]
                    _ = self.keys.pop(i)
                    _ = self.addrs.pop(i)
                    _ = self.words.pop(i)
                    self.keys.append(key)
                    self.addrs.append(addr)
                    self.words.append(w)
                return addr
        return 0

    def add(mut self, key: Int, addr: Int, words: Int):
        """Keep `addr` (`words` floats) under `key`, the most recently used."""
        self.keys.append(key)
        self.addrs.append(addr)
        self.words.append(words)
        self.total += words

    def evict(mut self) -> Int:
        """While the store holds more than SEQ_EXEC_KEPT_WORDS words in more than SEQ_EXEC_KEPT_RECENT buffers: the
        least recently used one, taken out of the store, as the address its executor frees; else 0."""
        if self.total <= SEQ_EXEC_KEPT_WORDS or len(self.keys) <= SEQ_EXEC_KEPT_RECENT:
            return 0
        _ = self.keys.pop(0)
        self.total -= self.words.pop(0)
        return self.addrs.pop(0)
