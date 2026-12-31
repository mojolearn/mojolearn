# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A STATISTIC OF THE CALLER'S OWN, THE HOST COLUMN (lane w1287, 2026-12-31): resample/program_statistic.mojo's interface over the host's
cores. A row is a unit of work (`arranged_word`, the device kernel's function, for each of its elements); the program of the rows runs in
the optimizers' unit across the cores; the finish is the named statistics' own host forms (resample/resample_intervals.mojo,
resample/host/resample_host.mojo `host_sorted_by_key`), which are the device's sums by construction."""
from checks.numerics import ftz
from core.d64_words import dto_f32
from core.host_column import host_items
from core.hostptr import copy_f32, f32_ptr
from metrics.checks.pinned_sum import canonicalize_nan
from optimize.program_request import PROGRAM_SAMPLES, ProgramRequest
from optimize.seam_program_points import seam_program_over
from resample.arranged_rows import AR_POOLP, AR_WORDP, RowPlan, arranged_word
from resample.host.resample_host import host_sorted_by_key
from resample.program_statistic import StatisticColumn
from resample.resample_intervals import BcaEnds, _bca_moments, distribution_standard_error

comptime _WP = MutPointer[UInt64, MutUntrackedOrigin]


def _part(values: List[Float32], first: Int, count: Int) -> List[Float32]:
    """A run of the values as a list of its own (one copy: the finish's functions read lists)."""
    var run = List[Float32](unsafe_uninit_length=count)
    copy_f32(values.unsafe_ptr().unsafe_offset(first), run.unsafe_ptr(), count)
    return run^


struct StatisticHost(StatisticColumn):
    var pool: List[Float32]
    var values_: List[Float32]
    var line: List[Float32]
    var rows_: List[UInt64]

    def __init__(out self, samples: List[Int], sizes: List[Int], room: Int, there: Bool) raises:
        if there:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        var total = 0
        for j in range(len(sizes)):  # small-loop(the samples)
            total += sizes[j]
        self.pool = List[Float32](unsafe_uninit_length=max(total, 1))
        self.values_ = List[Float32](length=max(room, 1), fill=Float32(0.0))
        self.line = List[Float32]()
        self.rows_ = List[UInt64]()
        var at = 0
        for j in range(len(samples)):  # driver-loop: over the samples, each copied into its place
            copy_f32(f32_ptr(samples[j]), f32_ptr(Int(self.pool.unsafe_ptr()) + 4 * at), sizes[j])
            at += sizes[j]

    def finite(self, samples: List[Int], sizes: List[Int]) raises:
        pass  # (`there` alone)

    def rows[KIND: Int, EXACT: Bool](mut self, plan: RowPlan, rows: Int) raises:
        var each = plan.each
        if len(self.rows_) < rows * each:
            self.rows_ = List[UInt64](unsafe_uninit_length=rows * each)
        var dst = Int(self.rows_.unsafe_ptr())
        var pool = Int(self.pool.unsafe_ptr())
        var words = Int(plan.words.unsafe_ptr())

        def row(k: Int) {imm dst, imm pool, imm words, imm each}:
            for u in range(k * each, (k + 1) * each):  # native data loop (one row's elements)
                _WP(unsafe_from_address=dst)[unsafe_offset=u] = arranged_word[KIND, EXACT](
                    AR_POOLP(unsafe_from_address=pool), AR_WORDP(unsafe_from_address=words), u)

        host_items(row, rows, 60 * rows * each)
        _ = len(plan.words)  # read through its address above

    def values(mut self, handle: Int, where: String, plan: RowPlan, rows: Int, lead: Int, lead_at: Int, to: Int) raises:
        var request = ProgramRequest(PROGRAM_SAMPLES, handle, String("statistic"), where.copy(), rows * plan.each, rows)
        request.lengths = plan.lengths.copy()
        request.lent = Int(self.rows_.unsafe_ptr())
        seam_program_over(request)
        _ = len(self.rows_)  # read through its address above
        var src = Int(request.values.unsafe_ptr())
        var dst = Int(self.values_.unsafe_ptr())

        def narrow(u: Int) {imm src, imm dst, imm lead, imm lead_at, imm to}:
            var at = lead_at + u if u < lead else to + u - lead
            var v = canonicalize_nan(ftz(dto_f32(_WP(unsafe_from_address=src)[unsafe_offset=u])))
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=at] = v

        host_items(narrow, rows, 8 * rows)
        _ = len(request.values)  # read through its address above

    def given(mut self, address: Int, count: Int, to: Int) raises:
        copy_f32(f32_ptr(address), f32_ptr(Int(self.values_.unsafe_ptr()) + 4 * to), count)

    def one(mut self, at: Int) raises -> Float32:
        return self.values_[at]

    def answered(mut self, first: Int, count: Int, address: Int) raises:
        if count > 0:
            copy_f32(f32_ptr(Int(self.values_.unsafe_ptr()) + 4 * first), f32_ptr(address), count)

    def ordered(mut self, first: Int, count: Int) raises -> List[Float32]:
        self.line = host_sorted_by_key(self.values_, first, count)
        return self.line.copy()

    def ended(mut self, total: Int, method: Int, alpha: Float32, estimate: Float32, bias: Float32, accel: Float32, to: Int) raises -> BcaEnds:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")

    def placed(mut self, count: Int, a: Float32) raises -> Tuple[Int, Int]:
        var below = 0
        var upto = 0
        for i in range(count):  # native data loop (the ordered values)
            var v = self.line[i]
            if v < a:
                below += 1
            if v <= a:
                upto += 1
        return (below, upto)

    def beyond(mut self, first: Int, count: Int, below: Float32, above: Float32) raises -> Tuple[Int, Int]:
        var less = 0
        var more = 0
        for i in range(first, first + count):  # native data loop (the null distribution)
            var v = self.values_[i]
            if v <= below:
                less += 1
            if v >= above:
                more += 1
        return (less, more)

    def moments(mut self, first: Int, count: Int) raises -> Tuple[Float32, Float32]:
        var made = _bca_moments(_part(self.values_, first, count), count)
        return (made.num, made.den)

    def error(mut self, first: Int, count: Int) raises -> Float32:
        return distribution_standard_error(_part(self.values_, first, count), count)
