# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FIT HISTORY TABLE (lane w530-t11, 2026-12-20; split out by audit w530-t11a): the float64 per-iteration table
`FitHistory` and `history_at`, the only pieces a solver loop touches (it appends rows through the address its request
carries). A leaf: it imports nothing, so a loop's binary (the graph, decomposition, clustering and linear solvers)
compiles in this table only, never the member ABI. The member-facing half (the option read, the export, the save walk
and the import) is core/member_history.mojo, which members import; its module note describes the mechanism whole.

SERIAL BY NATURE: one row of a few words per iteration of a loop that is itself sequential.
"""


struct FitHistory(Copyable, Movable):
    """One fit's per-iteration table (core/member_history.mojo's note). `columns` 0: nothing kept (the keyword was
    off, or no fit yet)."""

    var words: List[Float64]
    var columns: Int
    # the row count at the end of each of a fit's inner fits (one-vs-rest machines, n_init runs), when it has several:
    # `finish_groups` turns them into a last column; empty otherwise
    var ends: List[Int]

    def __init__(out self):
        self.words = List[Float64]()
        self.columns = 0
        self.ends = List[Int]()

    def begin(mut self, columns: Int, max_rows: Int):
        """Start a fit's table: `columns` values a row, room for `max_rows` rows allocated once here (the loop's
        maximum iteration count), so no `add` allocates. Called once per fit, only when the history was asked."""
        self.columns = columns if columns > 0 else 0
        self.words = List[Float64](capacity=max(self.columns * max(max_rows, 0), 1))
        self.ends = List[Int]()

    def clear(mut self):
        """Forget the table (a fit without the keyword, an import that carries none, a free)."""
        self.words = List[Float64]()
        self.columns = 0
        self.ends = List[Int]()

    def end_group(mut self):
        """Close one inner fit's rows (once per inner fit: a driver loop over model structure, never per iteration)."""
        self.ends.append(self.rows())

    def finish_groups(mut self, first: Int):
        """When inner fits were closed (`end_group`), add a last column holding, on each row, `first` + the index of
        the inner fit that wrote it (a one-vs-rest machine's class index, a run's index). Once per fit, only when the
        history was asked: one pass over the kept rows."""
        if len(self.ends) == 0 or self.columns <= 0:
            return
        var rows = self.rows()
        var wide = self.columns + 1
        var table = List[Float64](length=rows * wide, fill=0.0)
        var group = 0
        for r in range(rows):  # small-loop(the kept rows of one history, once per fit that asked for it)
            while group < len(self.ends) - 1 and r >= self.ends[group]:
                group += 1
            for c in range(self.columns):  # small-loop(the few columns of one row)
                table[r * wide + c] = self.words[r * self.columns + c]
            table[r * wide + self.columns] = Float64(first + group)
        self.words = table^
        self.columns = wide
        self.ends = List[Int]()

    def kept(self) -> Bool:
        return self.columns > 0 and len(self.words) > 0

    def rows(self) -> Int:
        return len(self.words) // self.columns if self.columns > 0 else 0

    @always_inline
    def add(mut self, a: Float64):
        self.words.append(a)

    @always_inline
    def add(mut self, a: Float64, b: Float64):
        self.words.append(a)
        self.words.append(b)

    @always_inline
    def add(mut self, a: Float64, b: Float64, c: Float64):
        self.words.append(a)
        self.words.append(b)
        self.words.append(c)

    @always_inline
    def add(mut self, a: Float64, b: Float64, c: Float64, d: Float64):
        self.words.append(a)
        self.words.append(b)
        self.words.append(c)
        self.words.append(d)

    def keep_rows(mut self, rows: Int):
        """Keep the first `rows` rows (a loop that undoes its last iteration, a best-of-n_init fit that keeps the
        winning run's rows). Once per fit."""
        if self.columns > 0 and rows * self.columns < len(self.words):
            self.words.resize(max(rows, 0) * self.columns, 0.0)

    def address(mut self) -> Int:
        """This table's address, for a solver reached through a request of addresses (0 means "not asked")."""
        return Int(UnsafePointer(to=self))


@always_inline
def history_at(address: Int) -> MutPointer[FitHistory, MutUntrackedOrigin]:
    """The table a request's `history` address names (host only; never read inside a kernel)."""
    return MutPointer[FitHistory, MutUntrackedOrigin](unsafe_from_address=address)
