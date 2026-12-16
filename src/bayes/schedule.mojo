# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The warmup schedule and the driver's segments (lane nf-mcmc, 2026-12-01). Integer work only, a pure function
of the iteration counts: both columns run the same segments, so the bits do not depend on it.

STAN'S WINDOWED ADAPTATION (stan/mcmc/windowed_adaptation.hpp), reproduced exactly:
    init_buffer 75, term_buffer 50, base_window 25; when init + base + term > num_warmup they become
    init = floor(0.15 num_warmup), term = floor(0.1 num_warmup), base = num_warmup - (init + term).
    With num_warmup < 20 (or no mass-matrix adaptation) there is no window.
    The window counter is the iteration; a sample is added while init <= it < num_warmup - term; a window ends at
    it == next_window (it != num_warmup), then the next window doubles, and the last one stretches to
    num_warmup - term - 1 when the one after it would not fit.

THE SEGMENTS. The driver runs the iterations in segments of at most BAYES_SEGMENT iterations, cut at every window
end (after which the window-end body runs) and at the end of warmup (after which the warmup-end body runs). A
segment is one kernel launch on the device column (one thread per chain) and one host task per chain on the host
column. The segment length bounds a launch's duration; it moves no bit (the chain's iterations run in order either
way).

Module state: none.
"""

#: the most iterations of one launch
comptime BAYES_SEGMENT = 64

comptime EVENT_NONE = 0
comptime EVENT_WINDOW_END = 1
comptime EVENT_WARMUP_END = 2


struct Schedule(Movable):
    """The slow-window bounds and the segments: segment s runs iterations [starts[s], ends[s]) and is followed by
    the event events[s] (EVENT_*: at a window end, the window-end body at iteration ends[s] - 1)."""
    var win_lo: Int
    var win_hi: Int
    var starts: List[Int]
    var ends: List[Int]
    var events: List[Int]

    def __init__(out self):
        self.win_lo = 0
        self.win_hi = 0
        self.starts = List[Int]()
        self.ends = List[Int]()
        self.events = List[Int]()


def window_ends(num_warmup: Int, adapt_mass: Bool, mut win_lo: Int, mut win_hi: Int) -> List[Int]:
    """The iterations after which a slow window ends (module docstring); `win_lo`, `win_hi` bound the iterations
    whose point is added to the window's variance."""
    var res = List[Int]()
    win_lo = 0
    win_hi = 0
    if not adapt_mass or num_warmup < 20:
        return res^
    var init = 75
    var term = 50
    var base = 25
    if init + base + term > num_warmup:
        init = Int(0.15 * Float64(num_warmup))
        term = Int(0.1 * Float64(num_warmup))
        base = num_warmup - (init + term)
    win_lo = init
    win_hi = num_warmup - term
    var window_size = base
    var next_window = init + window_size - 1
    for counter in range(num_warmup):  # driver-loop: over the warmup iterations (integers only)
        if counter == next_window and counter != num_warmup:
            res.append(counter)
            # compute_next_window
            if next_window == num_warmup - term - 1:
                continue
            window_size *= 2
            next_window = counter + window_size
            if next_window != num_warmup - term - 1:
                var boundary = next_window + 2 * window_size
                if boundary >= num_warmup - term:
                    next_window = num_warmup - term - 1
    return res^


def make_schedule(num_warmup: Int, num_samples: Int, adapt_mass: Bool) -> Schedule:
    var sch = Schedule()
    var win_lo = 0
    var win_hi = 0
    var ends = window_ends(num_warmup, adapt_mass, win_lo, win_hi)
    sch.win_lo = win_lo
    sch.win_hi = win_hi
    var total = num_warmup + num_samples
    var at = 0
    var e = 0
    while at < total:  # driver-loop: over the segments
        var stop = min(at + BAYES_SEGMENT, total)
        var event = EVENT_NONE
        if e < len(ends) and ends[e] + 1 <= stop:
            stop = ends[e] + 1
            event = EVENT_WINDOW_END
            e += 1
        if num_warmup > 0 and at < num_warmup and stop >= num_warmup:
            stop = num_warmup
            # a window that ends on the last warmup iteration (it cannot: the term buffer) would come first
            event = EVENT_WARMUP_END if event == EVENT_NONE else event
        sch.starts.append(at)
        sch.ends.append(stop)
        sch.events.append(event)
        at = stop
    return sch^
