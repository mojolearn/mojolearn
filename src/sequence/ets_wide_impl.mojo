# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The launches of ETS fits with a long season (sequence/ets_wide.mojo), over any executor. The fits are independent, so
every (candidate, series) pair is an element of the same launches; a launch holds as many of them as its scratch allows.

THE SLICES. One evaluation of the objective is n + m steps of a recursion of a few dozen operations and a logarithm. A
launch takes ETS_WIDE_STEPS of them at most in one thread (an iteration, which can evaluate every vertex, is never
divided), well under a second on the slowest device a fit runs on. The rule reads the fit's own size; the slices do not
enter the arithmetic. The launches go to the queue ETS_WIDE_QUEUE at a time, then one word comes back: whether any
element has more to do. Bounded: the vertices' launches and 1000 iterations'."""
from core.host_predict_threads import host_list_ptr
from sequence.ets_wide import OP_ETS_WIDE, ets_wide_scratch
from sequence.exec_trait import Exec
from sequence.ops import FP, OP_FILL, Args

#: the recursion's steps one launch takes in a thread at most
comptime ETS_WIDE_STEPS = 1 << 19
#: the most scratch floats one launch holds (256 MiB), at least one fit's
comptime ETS_WIDE_SCRATCH = 1 << 26
#: the launches between two reads of the word that says whether to go on
comptime ETS_WIDE_QUEUE = 8
#: the iterations of a fit (`ets_fit_series`)
comptime _ITERATIONS = 1000


def _slices(work: Int, budget: Int) -> Int:
    return (work + budget - 1) // budget


def ets_wide_fits[E: Exec](mut ex: E, settings: Args, table: FP, rows: Int) raises:
    """The fits of the `rows` candidates of `table` (executor memory, two words a row: place, form) for the i10 series of
    p0, into the candidates' rows p1, p2, p4, p5 (`op_ets_wide`'s arguments, which `settings` holds but for the slices').
    Returns after the last launch has run."""
    var a = settings
    var n = a.i0
    var m = a.i7
    var vertices = 6 + m  # a simplex of 6 + m - 1 coordinates
    var evaluations = max(1, ETS_WIDE_STEPS // (n + m))
    a.p6 = table
    a.i8 = ets_wide_scratch(n, m)
    a.i3 = evaluations
    a.i4 = max(1, evaluations // (vertices + 1))
    var most = _slices(vertices, a.i3) + _slices(_ITERATIONS, a.i4) + 1
    var elements = rows * a.i10
    var group = min(elements, max(1, ETS_WIDE_SCRATCH // a.i8))
    a.p3 = ex.alloc(group * a.i8)
    a.p7 = ex.alloc(1)
    var clear = Args()
    clear.p0 = a.p7
    clear.f0 = Float32(0.0)
    var more = List[Float32](length=1, fill=Float32(0.0))
    var first = 0
    while first < elements:  # driver-loop: over the groups of fits whose scratch fits
        var count = min(group, elements - first)
        a.i6 = first
        a.i2 = 1
        var launched = 0
        while launched < most:  # driver-loop: over the slices of the group's fits
            var turn = min(ETS_WIDE_QUEUE, most - launched)
            for q in range(turn):  # small-loop(the launches between two reads)
                if q == turn - 1:
                    ex.launch[OP_FILL](clear, 1)
                ex.launch[OP_ETS_WIDE](a, count)
                a.i2 = 0
            launched += turn
            ex.download(host_list_ptr(more), a.p7, 1)
            if more[0] == Float32(0.0):
                break
        first += count
