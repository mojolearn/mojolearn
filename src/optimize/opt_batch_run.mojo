# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the optimize and portfolio doors' batch rule and their two range refusals, Python-free (lane P3-F5
FN-SCI, 2026-12-06). These were written inside bindings/optimize_door.mojo (`OptBatch`, `_batched`, `_tail`,
`_check_dim`, `_out_shape`, `_positive`, `_nonneg`, lines 128-227), which bindings/portfolio_door.mojo imports; the C
path's typed entries (core/optimize_fn_entry.mojo, core/portfolio_fn_entry.mojo) need them and core imports no
adapter, so they are here, with the door's words unchanged. THE PYTHON PASS switches both doors to this file and
deletes their copies (p3-f5-RESULT.md "Python pass switches").

THE BATCH (the door's rule): every array argument has its single-problem rank or one more, a leading batch axis;
every batched argument must have the same leading length B, and an unbatched one is shared by all B problems. The
rule reads the CALLER'S shape (audit-p3-f5): a (1, n, n) cov is a batch of one, answered (1, n), as Python does.
`opt_admit_shape` is the door's `_opt_admit` shape refusals (bindings/optimize_door.mojo:151-174).

No state; once per call over a handful of shapes."""


struct OptCallBatch(Movable):
    """The batch of a call: -1 until a batched argument names it (the door's `OptBatch`)."""
    var size: Int

    def __init__(out self):
        self.size = -1


def opt_batched(shape: List[Int], base_rank: Int, mut batch: OptCallBatch, what: String, where: String) raises -> Bool:
    """True when `shape` carries a leading batch axis over its single-problem rank; every batched argument must
    agree on the batch length (the door's `_batched`, its words)."""
    if len(shape) == base_rank:
        return False
    if len(shape) != base_rank + 1:
        raise Error("ValueError: " + where + ": " + what + " must have " + String(base_rank) + " dimensions (or "
                    + String(base_rank + 1) + " with a leading batch axis), got " + String(len(shape)))
    if batch.size < 0:
        batch.size = shape[0]
    elif batch.size != shape[0]:
        raise Error("ValueError: " + where + ": " + what + " has a batch of " + String(shape[0])
                    + " problems where another argument has " + String(batch.size))
    return True


@always_inline
def opt_tail(shape: List[Int], k: Int, batched: Bool) -> Int:
    """Dimension k of the single-problem shape (the door's `_tail`)."""
    return shape[k + 1] if batched else shape[k]


def opt_check_dim(got: Int, want: Int, what: String, where: String) raises:
    """The door's `_check_dim`."""
    if got != want:
        raise Error("ValueError: " + where + ": " + what + " has length " + String(got) + ", expected "
                    + String(want))


def opt_out_shape(batched: Bool, batch: Int, k: Int) -> List[Int]:
    """The door's `_out_shape`: (B, k) for a batch, (k,) for one problem."""
    var s = List[Int]()
    if batched:
        s.append(batch)
    s.append(k)
    return s^


def opt_positive(x: Float64, what: String, where: String) raises:
    """The door's `_positive`."""
    if not (x > Float64(0)):
        raise Error("ValueError: " + where + ": " + what + " must be positive, got " + String(x))


def opt_nonneg(x: Float64, what: String, where: String) raises:
    """The door's `_nonneg`."""
    if not (x >= Float64(0)):
        raise Error("ValueError: " + where + ": " + what + " must be nonnegative, got " + String(x))


#: The bodies index with 32-bit plan words (bindings/optimize_door.mojo OPT_MAX_WORD).
comptime OPT_MAX_WORD = 2147483647


def opt_admit_shape(shape: List[Int], what: String, where: String) raises:
    """The shape checks of the door's `_opt_admit` (bindings/optimize_door.mojo:151-174), its words and order: rank 1
    to 3, at least one element, no dimension above OPT_MAX_WORD. The shape is the CALLER'S (audit-p3-f5: the C form
    passes every array at its own rank, "rank_pack" / "extents_pack"; the old `opt_lead_shape`, which rebuilt a
    shape from a forced leading axis and read an explicit batch of one as unbatched, is deleted)."""
    var rank = len(shape)
    if rank < 1 or rank > 3:
        raise Error("ValueError: " + where + ": " + what + " must have 1 to 3 dimensions, got " + String(rank))
    var count = 1
    for i in range(rank):  # small-loop(rank <= 3)
        count *= shape[i]
    if count == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty")
    for i in range(rank):  # small-loop(rank <= 3)
        if shape[i] > OPT_MAX_WORD:
            raise Error("ValueError: " + where + ": " + what + " has a dimension above " + String(OPT_MAX_WORD))
