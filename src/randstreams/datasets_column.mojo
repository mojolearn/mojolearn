# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE SAMPLE GENERATORS RUN (audit w743a, 2026-12-23): the interface randstreams/datasets_run.mojo's generators
are written against. `DsHost` (randstreams/datasets_host.mojo) runs a launch's cells across the host's cores,
`DsDevice` (randstreams/datasets_device.mojo) one GPU thread a cell; the cell is one function
(randstreams/datasets_cells.mojo `ds_cell`), and the four library steps (sort, QR, eigenproblem, matrix product) are the
library's own host and device forms of one operation order. A column answers from `finish` where it ran
(DS_RAN_HOST / DS_RAN_DEVICE), which the entry compares with the column it was asked for."""
from randstreams.datasets_cells import DsArgs, DsF, DsI

comptime DsI32 = MutPointer[Int32, MutUntrackedOrigin]
comptime DsB = MutPointer[UInt8, MutUntrackedOrigin]

comptime DS_RAN_HOST = 1
comptime DS_RAN_DEVICE = 2

#: the most elements a matrix that reaches a sort, a scan or a matrix product may have (their sizes are int32)
comptime DS_MOST_CELLS = 2147483647


@fieldwise_init
struct DsWords(ImplicitlyCopyable, Movable):
    """One float32 or int64 answer: `count` words at the caller's address `to` (host memory; with `DsAnswer.there`
    and at least one word, device memory the caller's owner keeps); to 0: the column holds them for the launches that
    follow and returns none; count 0: the generator has no such answer."""
    var to: Int
    var count: Int


struct DsAnswer(ImplicitlyCopyable, Movable):
    """What a generator writes: three float32 arrays and one int64 array (randstreams/datasets_cells.mojo).

    `there` (lane w1009; the device column only, for a caller that keeps device answers: the entry's `DsOut`): every
    address the column is given for an answer of at least one element (`x` / `y` / `z` / `l`, `members`' bytes, a CSR
    answer's offsets and, with entries, its columns and values) is DEVICE memory on the session's context that the
    caller's owner keeps past the column (core/device_lent.mojo `LentAnswers`). The column writes there through a view,
    owns none of it, frees none of it and brings none of it home."""
    var x: DsWords
    var y: DsWords
    var z: DsWords
    var l: DsWords
    var there: Bool

    def __init__(out self, x: DsWords):
        self.x = x
        self.y = DsWords(0, 0)
        self.z = DsWords(0, 0)
        self.l = DsWords(0, 0)
        self.there = False


# (Removed, lane w1009: `ds_to`, the words of a RESULT field. The entry's `DsOut.words` makes each answer's words, a host
# field's or device words its owner keeps, and answers them as a DsWords: randstreams/datasets_fn_entry.mojo.)


def ds_kept(count: Int) -> DsWords:
    """Words the column holds and does not return."""
    return DsWords(0, count)


trait DsColumn(Deinitable, Movable):
    def __init__(out self, answer: DsAnswer, floats: Int, longs: Int) raises:
        """A column over `answer` with `floats` float32 and `longs` int64 work words (not cleared)."""
        ...

    def run[CELL: Int](mut self, rows: Int, cols: Int, work: Int, a: DsArgs) raises:
        """The rows x cols cells of the launch CELL; `work` a cell's operations (it sizes the host's tasks)."""
        ...

    def put_floats(mut self, at: Int, var values: List[Float32]) raises:
        """A table into the float32 work words from `at`."""
        ...

    def put_longs(mut self, at: Int, var values: List[Int64]) raises:
        ...

    def take_floats(mut self, at: Int, count: Int, to: DsF) raises:
        """`count` float32 work words from `at` into the caller's words; waits."""
        ...

    def take_longs(mut self, at: Int, count: Int) raises -> List[Int64]:
        ...

    def leave_floats(mut self, at: Int, count: Int, to: Int) raises:
        """`count` >= 1 float32 work words from `at` copied into the device words at address `to`, which the caller's
        owner keeps (`DsAnswer.there`): one device copy and its publishing pass, enqueued; `finish` waits. The device
        column only: the host column has no such answer and refuses."""
        ...

    def order(mut self, count: Int, keys: Int, to: Int) raises:
        """The places 0 .. count - 1 in the order of the keys (int64 work words from `keys`, each below 2^32), ties by
        the lower place, into the int64 work words from `to`."""
        ...

    def orthonormal(mut self, source: Int, to: Int, m: Int, k: Int) raises:
        """The m x k factor Q (m >= k >= 1) of the QR of the float32 work matrix at `source` (consumed)."""
        ...

    def eigenvectors(mut self, source: Int, to: Int, n: Int) raises:
        """The eigenvectors (columns) of the symmetric n x n float32 work matrix at `source` (consumed)."""
        ...

    def product(mut self, op: Int, a: Int, b: Int, to: Int, m: Int, n: Int, k: Int) raises:
        """A product of the float32 work matrices at `a` and `b`, m x n over k terms (`op`: gemm/contract.mojo OP_NT
        A B', OP_TN A' B), into the work words at `to`, or into the answer x when `to` is -1."""
        ...

    def members(mut self, to: Int, count: Int, n: Int, labels: Int, apart: Int, groups: Int) raises:
        """`ds_member` for count biclusters and n places into the caller's count x n bytes at address `to`."""
        ...

    def x_entries(mut self, rows: Int, cols: Int) raises -> Int:
        """The nonzero words of the answer x (rows x cols), counted by row for `x_compress`."""
        ...

    def l_entries(mut self, rows: Int, cols: Int) raises -> Int:
        ...

    def x_compress(mut self, rows: Int, cols: Int, entries: Int, indptr: Int, indices: Int, data: Int) raises:
        """The answer x as the caller's CSR arrays (int64 offsets, int32 columns, float32 values), right after
        `x_entries`."""
        ...

    def l_compress(mut self, rows: Int, cols: Int, entries: Int, indptr: Int, indices: Int, data: Int) raises:
        """The answer l (int64 values), right after `l_entries`."""
        ...

    def l_lists(mut self, rows: Int, cols: Int, entries: Int, starts: Int, items: Int) raises:
        """The columns of the answer l's nonzero words, ascending in each row (int32), and where each row's begin (rows + 1
        int64), right after `l_entries`: host words, whatever the caller keeps on its device."""
        ...

    def finish(mut self) raises -> Int:
        """The answers in the caller's words, nothing left in flight; where the launches ran. With `DsAnswer.there` the
        answers are where they stay: their float words are published and the queue is waited for, nothing comes home."""
        ...

    def settle(mut self):
        """Every launch the column enqueued waited for, for a holder that is about to drop the column because a step
        RAISED between its first launch and `finish` (AGENTS.md part 6: storage a queued launch reads is not freed
        under it; the column's work words, tables and buffers go with the column). Called only from an `except` arm,
        before the error is raised again: a call that does not raise never reaches it. Never raises: a wait that
        fails leaves the first error to be reported. The host column has no queue."""
        ...
