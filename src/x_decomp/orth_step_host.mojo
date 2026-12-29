# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One step of an orthogonal basis on the host's cores (x_decomp/orth_step_cells.mojo): the device's passes
(x_decomp/orth_step_device.mojo) with the same words, a run of the vector's elements at a time. No GPU import."""
from checks.numerics import ftz
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from x_decomp.cells import F32Ptr, add, mul
from x_decomp.orth_step_cells import (
    OS_RUN, OrthStep, os_group, os_inverse, os_kept, os_length, os_less, os_runs, os_times, os_top,
)


def _totals(parts: F32Ptr, runs: Int, width: Int) -> List[Float32]:
    """The `width` sums of `runs` partial sums each."""
    var made = List[Float32](length=max(width, 1), fill=Float32(0))
    for i in range(width):  # small-loop(a sum a row of the basis)
        var held = Float32(0)
        for g in range(os_runs(runs)):
            held = add(held, os_group(parts, runs, width, g, i))
        made[i] = held
    return made^


def _pass(v: F32Ptr, basis: F32Ptr, parts: F32Ptr, n: Int, taken: Int, given: Int, less: List[Float32]):
    """The vector less the first `taken` rows of the basis, each times its number in `less`, then its runs' partial sums into
    `parts`: with each of the first `given` rows, or for 0 of them the squares'."""
    var runs = os_runs(n)
    var tasks = max(host_predict_task_count_work(runs, 2 * n * (taken + given + 1)), 1)
    var chunk = host_predict_chunk(runs, tasks)

    def part(k: Int) {imm v, imm basis, imm parts, imm n, imm taken, imm given, imm less, imm runs, imm chunk}:
        for b in range(k * chunk, min((k + 1) * chunk, runs)):  # parallel: this task's runs
            var lo = b * OS_RUN
            var hi = min(lo + OS_RUN, n)
            for r in range(lo, hi):
                v.unsafe_store(r, ftz(v.unsafe_load(r)))
            # a row of the basis at a time over the run: an element still takes the rows ascending
            for i in range(taken):
                var c = less[i]
                for r in range(lo, hi):
                    v.unsafe_store(r, os_less(v.unsafe_load(r), c, basis.unsafe_load(i * n + r)))
            if given == 0:
                var held = Float32(0)
                for r in range(lo, hi):
                    var x = v.unsafe_load(r)
                    held = os_times(x, x, held)
                parts.unsafe_store(b, held)
            for i in range(given):
                var held = Float32(0)
                for r in range(lo, hi):
                    held = os_times(basis.unsafe_load(i * n + r), v.unsafe_load(r), held)
                parts.unsafe_store(b * given + i, held)

    host_parallelize(part, tasks)


def orth_step_host(v: F32Ptr, basis: F32Ptr, state: F32Ptr, held: F32Ptr, parts: F32Ptr, a: OrthStep):
    """The step `a`: the vector v (written over), the basis, the state's words, `held` (v itself, or another vector that takes
    the unit one too) and `os_scratch_words` of room."""
    var n = a.length
    var m = a.taken
    var runs = os_runs(n)
    var less = List[Float32]()
    if m > 0:
        _pass(v, basis, parts, n, 0, m, less)
        less = _totals(parts, runs, m)
        _pass(v, basis, parts, n, m, m, less)
        less = _totals(parts, runs, m)
    _pass(v, basis, parts, n, m, 0, less)
    var found = os_length(_totals(parts, runs, 1)[0])
    var top = os_top(found, a.opened if a.opened >= Float32(0) else state.unsafe_load(a.level))
    var kept = os_kept(found, top)
    state.unsafe_store(a.at, kept)
    if a.level >= 0:
        state.unsafe_store(a.level + 1, top)
    var inverse = os_inverse(kept)
    var row = basis.unsafe_offset(a.row * n)
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)

    def store(k: Int) {imm v, imm row, imm held, imm inverse, imm n, imm chunk}:
        for i in range(k * chunk, min((k + 1) * chunk, n)):  # parallel: this task's elements
            var x = mul(v.unsafe_load(i), inverse)
            row.unsafe_store(i, x)
            held.unsafe_store(i, x)

    host_parallelize(store, tasks)
