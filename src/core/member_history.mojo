# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FIT HISTORY of a member state: the ONE mechanism through which an iterative estimator keeps the values its
loop had at each iteration (lane w530-t11, 2026-12-20; w522-expose-result.md task T11; AGENTS.md "What we compute
and is useful, we expose").

WHAT IS KEPT. `FitHistory` is a float64 table, one row per iteration (epoch, sweep, EM step, level) in the order the
loop ran them, `columns` values a row. Column 0 is always the objective the loop's own stopping test reads (the loss,
the inertia, the lower bound, the KL divergence, the modularity); the other columns are the estimator's documented
diagnostics (gradient norm, step, centre shift, ...), stated once per estimator in its schema attribute `history_`
and in the user guide (docs-site/user_guide/iteration_history.md). Every value is one the loop ALREADY holds on the
host at the end of its iteration, as the loop computed it (the same float32 or float64 value, widened exactly to
float64): no value is recomputed for the history and no device value is read back for it.

THE REQUEST. A constructor keyword `store_history` (default False; the name the particle filter uses), packed as one
of the estimator's fit option words (MEMBER_FIT_OPTIONS) and read ONCE per fit by `history_asked`. The family then
picks, once per fit, a compile-time variant of its loop (`comptime if HIST: ...` around the one `add` statement): with
the keyword off the loop runs exactly the statements it ran before (no allocation, no store, no branch inside the loop,
no read-back); with it on, `begin` sizes the table once for the loop's maximum iteration count and each iteration
appends one row with no further allocation.

WHERE THE LOOP KEEPS NO HOST VALUE. A fused device loop with no per-iteration synchronization never brings its
per-iteration value to the host; such an estimator either keeps the values in a device buffer it already reads once at
the end of the fit, or its schema row says in words which column it does not record. A new per-iteration host read is
never added for the history.

THE ONE READER. Every family exports the table by name as `MEMBER_BLOCK_HISTORY` (float64 rows x columns, rows 0 when
nothing was kept: the schema's `"none_when_empty"` reads that as None) through `history_export`, and puts it in its
save walk when it holds rows (`history_walk_count`), so a saved model keeps it; `history_import` takes it back. The
attribute reader is the core's one schema reader (core/member_schema_run.mojo `schema_attribute_read`), the same for
every estimator.

SERIAL BY NATURE: one row of a few words per iteration of a loop that is itself sequential (each iteration needs the
previous one); nothing here is split across workers.
"""

from core.member_abi import MemberCall, MemberMatrix, MEMBER_F64, MEMBER_FIT_OPTIONS, MEMBER_BLOCK_HISTORY

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct FitHistory(Copyable, Movable):
    """One fit's per-iteration table (module note). `columns` 0: nothing kept (the keyword was off, or no fit yet)."""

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


def history_asked(call: MutPointer[MemberCall, MutUntrackedOrigin], option: Int) -> Bool:
    """store_history: the FIT option word `option` (MEMBER_FIT_OPTIONS) is nonzero; False when the caller sends none.
    Read once per fit."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or not call[].params or call[].param_count <= option:
        return False
    return _F64P(unsafe_from_address=call[].params)[option] != 0.0


def history_export(mut history: FitHistory, call: MutPointer[MemberCall, MutUntrackedOrigin]):
    """The table as the export block MEMBER_BLOCK_HISTORY: float64 rows x columns, a view of the state's own words
    (valid until its next fit, import or free); rows 0 when nothing was kept."""
    call[].dst = MemberMatrix(Int(history.words.unsafe_ptr()), history.rows(), max(history.columns, 1), MEMBER_F64)
    call[].block = MEMBER_BLOCK_HISTORY


def history_walk_count(history: FitHistory) -> Int:
    """1 when the table holds rows (the save walk carries it as one more block), else 0."""
    return 1 if history.kept() else 0


def history_import(mut history: FitHistory, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """Take MEMBER_BLOCK_HISTORY back from a saved model: dense host float64 rows x columns."""
    var x = call[].x
    if x.rows == 0:
        history.clear()
        return
    if not x.dense_host(MEMBER_F64) or x.cols <= 0:
        raise Error("ValueError: mojolearn core: the fit history block is dense host float64 rows x columns")
    history.columns = x.cols
    history.words = List[Float64](length=x.rows * x.cols, fill=0.0)
    var src = _F64P(unsafe_from_address=x.data)
    for i in range(x.rows * x.cols):  # small-loop(the words of one saved history, once per import)
        history.words[i] = src[i]
