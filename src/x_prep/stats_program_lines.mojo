# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAVED PROGRAM OVER LINES OF SAMPLES (lane w1287, 2026-12-31): what scipy.stats.monte_carlo_test asks of a `statistic` and power of a
`test` that is the caller's own (x_prep/stats_nulls_entry.mojo), a mojolearn.optimize.UserObjective's program that takes one sample or
two, a vector each, and answers one number.

A line's samples stand one behind the other in one row, written by the statistics programs' own stages: the data's lines, or the lines
`draw_lines` draws, stream 1 of the seed for the first sample and stream 2 for the second, which are the named statistics' own draws
(x_prep/stats_nulls_run.mojo `simulated_lines`). The program of every row is evaluated side by side by the optimizers' unit in 64-bit
words (optimize/program_over.mojo PROGRAM_SAMPLES, through optimize/seam_program_points.mojo). On a GPU library the rows are made and
read in device memory: they are an answer of the statistics program that is copied into a buffer of this call's (x_prep/fn_prog_run.mojo
`fn_prog_run_kept`) and never brought home; the program's answers, one a line, stay there too (`LineAnswers`), where the statistics program
that forms the p-values reads them.

CARE: once per call; one statistics program, one evaluation and one copy of its answers a batch of rows (PL_CELLS elements). State: none."""
from max.gpu.host import DeviceBuffer

from core.d64_words import D64
from core.device_lent import LentSlots
from core.env_switches import xprep_r3
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.resample_index_map import RESAMPLE_KIND_MONTE_CARLO, resample_key
from core.session_context import sequence_ctx
from optimize.program_request import PROGRAM_SAMPLES, ProgramRequest
from optimize.seam_program_points import seam_program_over
from x_prep.fn_prog_run import fn_prog_run, fn_prog_run_kept, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_measures_entry import _words
from x_prep.stats_nulls import SN_PLACE
from x_prep.stats_nulls_run import Law, draw_lines, seed_words

#: the elements of the rows held at once (32 MiB of 64-bit words)
comptime PL_CELLS = 1 << 22


struct LineProgram(Movable):
    """The caller's program, what a refusal calls it, and the observations of its samples (`second` 0: one sample)."""
    var handle: Int
    var name: String
    var where: String
    var first: Int
    var second: Int

    def __init__(out self, handle: Int, var name: String, var where: String, first: Int, second: Int):
        self.handle = handle
        self.name = name^
        self.where = where^
        self.first = first
        self.second = second

    def each(self) -> Int:
        return self.first + self.second


struct LineAnswers(Movable):
    """The program's answers, a float64 word a line, at most `count`: in host memory, on a GPU library in a device buffer. Named after the
    run that reads `owner`."""
    var home: List[Float64]
    var there: List[DeviceBuffer[DType.uint64]]  # the one buffer; none on the host, and none of no answers
    var slots: LentSlots
    var made: Int

    def __init__(out self, count: Int) raises:
        self.home = List[Float64]()
        self.there = List[DeviceBuffer[DType.uint64]]()
        self.slots = LentSlots()
        self.made = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.home.reserve(count)
        else:
            if count > 0:
                self.there.append(sequence_ctx().enqueue_create_buffer[DType.uint64](count))

    def take(mut self, request: ProgramRequest, rows: Int) raises:
        """The `rows` answers of a request that has run, behind those already here."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.home.extend(request.values.copy())
        else:
            var ctx = sequence_ctx()
            var part = self.there[0].create_sub_buffer[DType.uint64](self.made, rows)
            ctx.enqueue_copy(dst_buf=part, src_buf=request.device[1])
            ctx.synchronize()
            _ = part^
        self.made += rows

    def owner(mut self) raises -> Int:
        """The owner word of the answers for the statistics program that reads them: their host address, or their slot's hand-off word."""
        if len(self.there) == 0:
            return Int(self.home.unsafe_ptr())
        return self.slots.word(Int(self.there[0].unsafe_ptr()), 2 * self.made, True)

    def keep(self):
        """Named after the run that reads `owner`."""
        self.slots.keep()
        _ = len(self.home) + len(self.there)


def placed_lines(mut prog: EncProgram, x: Int, n: Int, y: Int, m: Int, rows: Int) -> Int:
    """`rows` lines of n words at `x` and of m at `y` (m 0: none) as rows of n + m, in words the run hands on."""
    var made = prog.alloc(2 * rows * (n + m))
    prep_program_stage(prog.program, SN_PLACE, rows * n, x, n, made, n + m, 0)
    if m > 0:
        prep_program_stage(prog.program, SN_PLACE, rows * m, y, m, made, n + m, n)
    return made


def line_answers(p: LineProgram, mut prog: EncProgram, made: Int, rows: Int, owners: List[Int], mut values: LineAnswers) raises:
    """Runs `prog`, whose rows `placed_lines` left at `made`, and puts the program's answer of each row behind those of `values`."""
    var cells = rows * p.each()
    var request = ProgramRequest(PROGRAM_SAMPLES, p.handle, p.name.copy(), p.where.copy(), cells, rows)
    request.lengths.append(p.first)
    if p.second > 0:
        request.lengths.append(p.second)
    var route = fn_select_plan().route
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var ran = fn_prog_run(route, prog, owners)
        request.lent = ran.address() + 4 * made
        seam_program_over(request)
        _ = ran^  # the rows, read above
    else:
        var ctx = sequence_ctx()
        var there = ctx.enqueue_create_buffer[DType.uint64](cells)
        var slots = LentSlots()
        var kept: List[Int] = [made, 2 * cells, slots.slot(Int(there.unsafe_ptr()), 2 * cells)]
        var ran = fn_prog_run_kept(route, prog, owners, List[Int](), kept)
        ctx.synchronize()
        slots.keep()
        _ = ran^
        request.device.append(there^)
        request.keeps = True
        seam_program_over(request)
    values.take(request, rows)
    _ = request^  # its answers, read above


def drawn_answers(p: LineProgram, dist: Int, one: List[D64], two: List[D64], reps: Int, seed: UInt64, mut values: LineAnswers) raises:
    """The program's answers of `reps` drawn lines, put behind those of `values`: the first sample from the law `dist` of the parameters `one`
    (x_prep/stats_ktests_entry.mojo `law_words`), the second of `two`."""
    var most = max(1, min(reps, PL_CELLS // max(1, p.each())))
    var first = 0
    while first < reps:  # driver-loop: over the batches of drawn lines
        var rows = min(most, reps - first)
        var prog = EncProgram(xprep_r3("work"))
        var law_one = Law(dist, _words(prog, one))
        var law_two = Law(dist, _words(prog, two)) if p.second > 0 else law_one.copy()
        var seedw = seed_words(prog, resample_key(seed, RESAMPLE_KIND_MONTE_CARLO))
        var x = prog.work(2 * rows * p.first)
        var y = prog.work(2 * rows * p.second)
        var u = prog.work(2 * rows * max(p.first, p.second))
        draw_lines(prog, law_one, seedw, 1, first, rows, p.first, u, x)
        if p.second > 0:
            draw_lines(prog, law_two, seedw, 2, first, rows, p.second, u, y)
        var made = placed_lines(prog, x, p.first, y, p.second, rows)
        line_answers(p, prog, made, rows, List[Int](), values)
        first += rows
