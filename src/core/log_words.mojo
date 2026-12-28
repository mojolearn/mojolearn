# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LOG OF A BLOCK OF PROBABILITIES, IN PLACE, ON THE HOST'S CORES (lane w904; docs/plans/SCIENTIFIC_COMPOSITION.md part
(e)): predict_log_proba of the classes that answer log(predict_proba) over a host block. The searches and Pipeline
(ensemble/meta_pipeline_run.mojo), Bagging, AdaBoost and the wrappers of one classifier (ensemble/ensemble_member.mojo),
LogisticRegressionCV (x_linear/xlinear_member.mojo) and the multilayer perceptron (training/mlp_member.mojo) each had this
pass; three of them took the log in software binary64, word by word, on a host that has the type. LogisticRegression's host
column (glm/host/logistic_native_host.mojo) was the fourth that did (lane w904a).

  log_words64        float64 words, `identical_log64` (the operations and the bits of core/soft_f64.mojo `sf64_log`)
  log_words32        float32 words in float32 arithmetic, `identical_log`: a probability below 2^-126 is 0, log -inf
  log_words32_wide   float32 words through binary64, one rounding: the log of a probability below 2^-126 is finite

Two forms of the float32 log, because the second costs more a word and the first loses the smallest probabilities: which
one every class takes waits for a measurement (docs/plans/OPEN_WORK_0.9.2.md section G). log(0) is -inf in all three.

CARE: one pass a call over the answer; the element type is chosen outside the loop. Each word is its own, so the split
moves no bit. State: none. A caller names the block's owner after the call."""
from checks.numerics import identical_log, identical_log64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

#: scalar operations of one log, for the split's grain (core/host_predict_threads.mojo)
comptime _LOG_WORK = 24


def log_words64(address: Int, count: Int):
    """The natural log of the `count` float64 words at `address`, in place."""
    if count <= 0:
        return
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
    var tasks = host_predict_task_count_work(count, _LOG_WORK * count)
    var chunk = host_predict_chunk(count, tasks)

    def task(t: Int) {imm words, imm chunk, imm count}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's words)
            words[unsafe_offset=i] = identical_log64(words[unsafe_offset=i])

    host_parallelize(task, tasks)


def log_words32(address: Int, count: Int):
    """The natural log of the `count` float32 words at `address`, in place, in float32 arithmetic."""
    if count <= 0:
        return
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    var tasks = host_predict_task_count_work(count, _LOG_WORK * count)
    var chunk = host_predict_chunk(count, tasks)

    def task(t: Int) {imm words, imm chunk, imm count}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's words)
            words[unsafe_offset=i] = identical_log(words[unsafe_offset=i])

    host_parallelize(task, tasks)


def log_words32_wide(address: Int, count: Int):
    """The natural log of the `count` float32 words at `address`, in place, through binary64 and rounded once."""
    if count <= 0:
        return
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    var tasks = host_predict_task_count_work(count, _LOG_WORK * count)
    var chunk = host_predict_chunk(count, tasks)

    def task(t: Int) {imm words, imm chunk, imm count}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's words)
            words[unsafe_offset=i] = Float32(identical_log64(Float64(words[unsafe_offset=i])))

    host_parallelize(task, tasks)
