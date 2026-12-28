# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HOST WORDS OF A BINARY64 MULTI-LAYER PERCEPTRON STATE (lane w972, 2026-12-27): the two conversions the member
(training/mlp_member.mojo) makes for a state built with operand_format='float64', each once a public call, on words that
are already the host's:

  f64_words_widen    float32 words -> float64 words, exact (the Glorot start: the family's one stream draws float32
                     numbers, and a float64 state starts from those numbers themselves, as `astype(float64)` of a
                     float32 start)
  f64_words_narrow   float64 words -> float32 words, IEEE's conversion (round to nearest, ties to even): the
                     regressor's predictions as the R^2 metric reads them (`score`: the metric's views are float32)

Each element is its own unit: the split asks the one minimum-work rule (core/host_predict_threads.mojo); a thread count
moves no bit. A LEAF: it imports the split and nothing else (no software double, no kernel), so the unit that holds the
member compiles no file of the binary64 form. No state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def f64_words_widen(dst_at: Int, src_at: Int, count: Int):
    """dst[i] (float64) = src[i] (float32), exact, for i < count."""
    if count <= 0:
        return
    var dst = _F64P(unsafe_from_address=dst_at)
    var src = _F32P(unsafe_from_address=src_at)
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def task(t: Int) {imm dst, imm src, imm chunk, imm count}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
            dst[unsafe_offset=i] = Float64(src[unsafe_offset=i])

    host_parallelize(task, tasks)


def f64_words_narrow(dst_at: Int, src_at: Int, count: Int):
    """dst[i] (float32) = the float32 nearest src[i] (float64), ties to even, for i < count."""
    if count <= 0:
        return
    var dst = _F32P(unsafe_from_address=dst_at)
    var src = _F64P(unsafe_from_address=src_at)
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def task(t: Int) {imm dst, imm src, imm chunk, imm count}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
            dst[unsafe_offset=i] = Float32(src[unsafe_offset=i])

    host_parallelize(task, tasks)
