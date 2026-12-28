# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITERATION'S SCORE ON THE HOST COLUMN (lane w1068): gbdt/methods/stage_score_device.mojo restated over the host's
own links (gbdt/host/gbdt_host_entries_impl.mojo), the same words in the same places. The rows split over the host
workers. HOST ONLY."""
from std.memory import bitcast
from core.host_parallel import host_nested_units, host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gbdt.host.gbdt_host_entries_impl import _EntryF32Ptr, _entry_exp, _entry_sk_link, _entry_softmax
from gbdt.models.binary_link_body import binary_code, binary_positive
from gbdt.stage_scorer import (
    STAGE_RESPONSE_CODES, STAGE_RESPONSE_DECISION, STAGE_RESPONSE_PROBA, STAGE_RESPONSE_VALUE, StageScorer,
)


def _side_margins(scores: List[Float32], picked: List[UInt32], sampled: Bool, n_rows: Int, planes: Int, count: Int,
                  sign: Float32) -> List[Float32]:
    """`stage_rows_kernel`'s words in the host links' order: row j's planes side by side, of row picked[j] (`sampled`
    False: row j) of the plane-major `scores`, times `sign`."""
    var margins = List[Float32](length=max(count * planes, 1), fill=Float32(0.0))
    var tasks = host_nested_units(host_predict_task_count_work(count, count * planes))
    var chunk = host_predict_chunk(count, tasks)
    var sp = Pointer(to=scores)
    var pp = Pointer(to=picked)
    var mp = Pointer(to=margins)

    def rows(unit: Int) {imm chunk, imm count, imm n_rows, imm planes, imm sampled, imm sign, imm sp, imm pp, imm mp}:
        for j in range(unit * chunk, min(count, (unit + 1) * chunk)):  # native data loop (one task's rows)
            var row = Int(pp[][j]) if sampled else j
            for d in range(planes):
                mp[][j * planes + d] = sp[][d * n_rows + row] * sign

    host_parallelize(rows, tasks)
    return margins^


def _binary_side[codes: Bool](margins: List[Float32], count: Int, mut dst: List[Float32]):
    """Two classes: each row's int32 code in its four-byte word, or the second class's probability."""
    var tasks = host_nested_units(host_predict_task_count_work(count, 16 * count))
    var chunk = host_predict_chunk(count, tasks)
    var mp = Pointer(to=margins)
    var dp = Pointer(to=dst)

    def rows(unit: Int) {imm chunk, imm count, imm mp, imm dp}:
        for j in range(unit * chunk, min(count, (unit + 1) * chunk)):  # native data loop (one task's rows)
            comptime if codes:
                dp[][j] = bitcast[DType.float32](binary_code(mp[][j]))
            else:
                dp[][j] = binary_positive(mp[][j])

    host_parallelize(rows, tasks)


def stage_score_host(mut scorer: StageScorer, held: Bool, scores: List[Float32], n_rows: Int, planes: Int,
                     centre: Float32) raises -> Float64:
    """`StageScoreDevice.score`: the scorer over a side at the plane-major raw scores."""
    var count = scorer.rows(held)
    var sign = scorer.scorer.sign() if scorer.kind == STAGE_RESPONSE_DECISION else Float32(1.0)
    var margins = _side_margins(scores, scorer.picked, not held and len(scorer.picked) > 0, n_rows, planes, count, sign)
    var many = scorer.classes > 2
    var answer = List[Float32]()
    if not many and scorer.kind != STAGE_RESPONSE_CODES and scorer.kind != STAGE_RESPONSE_PROBA and not (
            scorer.kind == STAGE_RESPONSE_VALUE and scorer.exponential):
        answer = margins^  # the raw score itself: a value or a decision, one word a row
    else:
        answer = List[Float32](length=max(count * scorer.train.cols, 1), fill=Float32(0.0))
        if not many and scorer.kind == STAGE_RESPONSE_CODES:
            _binary_side[True](margins, count, answer)
        elif not many and scorer.kind == STAGE_RESPONSE_PROBA:
            _binary_side[False](margins, count, answer)
        else:
            var into = rebind[_EntryF32Ptr](answer.unsafe_ptr())
            if scorer.kind == STAGE_RESPONSE_VALUE:
                _entry_exp(margins, count, into)
            elif scorer.kind == STAGE_RESPONSE_CODES:
                _entry_sk_link(7, margins, count, planes, into, centre)
            elif scorer.kind == STAGE_RESPONSE_PROBA:
                _entry_softmax(margins, count, planes, into)
            else:
                _entry_sk_link(6, margins, count, planes, into, centre)
    # the side's host words are this list from here on: the metric asks for their address when it runs
    if held:
        scorer.held.words = answer^
    else:
        scorer.train.words = answer^
    return scorer.value(held)
