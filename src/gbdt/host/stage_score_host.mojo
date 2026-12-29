# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITERATION'S SCORE ON THE HOST COLUMN (lane w1068): gbdt/methods/stage_score_device.mojo restated over the host's
own links (gbdt/host/gbdt_host_entries_impl.mojo), the same words in the same places. The rows split over the host
workers. HOST ONLY.

COST (audit w1068a): one pass a side for a score of one column, two for the links of three classes or more, whose rows'
scores lie side by side first; into words made once a fit (the side's own, and `StageScorer.gathered`): an iteration
allocates none."""
from std.memory import bitcast
from core.host_parallel import host_nested_units, host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gbdt.host.gbdt_host_entries_impl import _EntryF32Ptr, _entry_sk_link
from gbdt.models.binary_link_body import binary_code, binary_positive
from gbdt.models.exp_link_body import exp_link_value
from gbdt.stage_scorer import STAGE_RESPONSE_CODES, STAGE_RESPONSE_PROBA, STAGE_RESPONSE_VALUE, StageScorer

#: what `_rows_response` writes of a raw score: itself times the sign, class 1's probability, the int32 class code in its
#: four-byte word, the exponential
comptime _FORM_RAW = 0
comptime _FORM_POSITIVE = 1
comptime _FORM_CODE = 2
comptime _FORM_EXP = 3


def _rows_response[form: Int, sampled: Bool](
    scores: List[Float32], picked: List[UInt32], n_rows: Int, planes: Int, count: Int, sign: Float32,
    mut dst: List[Float32],
):
    """Row j's `planes` words side by side in `dst`, of row picked[j] (`sampled` False: row j) of the plane-major
    `scores`: `stage_rows_kernel`'s words in the host links' order, or a one-column link of them (`form` and `sampled`,
    chosen at compile time as the kernel's)."""
    var tasks = host_nested_units(host_predict_task_count_work(count, (16 if form != _FORM_RAW else 1) * count * planes))
    var chunk = host_predict_chunk(count, tasks)
    var sp = Pointer(to=scores)
    var pp = Pointer(to=picked)
    var dp = Pointer(to=dst)

    def rows(unit: Int) {imm chunk, imm count, imm n_rows, imm planes, imm sign, imm sp, imm pp, imm dp}:
        for j in range(unit * chunk, min(count, (unit + 1) * chunk)):  # native data loop (one task's rows)
            var row = j
            comptime if sampled:
                row = Int(pp[][j])
            for d in range(planes):
                var raw = sp[][d * n_rows + row]
                comptime if form == _FORM_POSITIVE:
                    dp[][j * planes + d] = binary_positive(raw)
                elif form == _FORM_CODE:
                    dp[][j * planes + d] = bitcast[DType.float32](binary_code(raw))
                elif form == _FORM_EXP:
                    dp[][j * planes + d] = exp_link_value(raw)
                else:
                    dp[][j * planes + d] = raw * sign

    host_parallelize(rows, tasks)


def _response[sampled: Bool](
    kind: Int, exponential: Bool, many: Bool, scores: List[Float32], picked: List[UInt32], n_rows: Int,
    planes: Int, count: Int, sign: Float32, mut gathered: List[Float32], mut dst: List[Float32],
) raises:
    """A side's response into its words `dst`, as `StageScoreDevice.score` chooses its launches."""
    if many and (kind == STAGE_RESPONSE_CODES or kind == STAGE_RESPONSE_PROBA):
        _rows_response[_FORM_RAW, sampled](scores, picked, n_rows, planes, count, sign, gathered)
        _entry_sk_link(
            7 if kind == STAGE_RESPONSE_CODES else 6, gathered, count, planes, rebind[_EntryF32Ptr](dst.unsafe_ptr()),
        )
    elif kind == STAGE_RESPONSE_CODES:
        _rows_response[_FORM_CODE, sampled](scores, picked, n_rows, planes, count, sign, dst)
    elif kind == STAGE_RESPONSE_PROBA:
        _rows_response[_FORM_POSITIVE, sampled](scores, picked, n_rows, planes, count, sign, dst)
    elif kind == STAGE_RESPONSE_VALUE and exponential:
        _rows_response[_FORM_EXP, sampled](scores, picked, n_rows, planes, count, sign, dst)
    else:  # the raw scores themselves: a value, or a decision (lane w1067: one column a class)
        _rows_response[_FORM_RAW, sampled](scores, picked, n_rows, planes, count, sign, dst)


def stage_score_host(mut scorer: StageScorer, held: Bool, scores: List[Float32], n_rows: Int,
                     planes: Int) raises -> Float64:
    """`StageScoreDevice.score`: the scorer over a side at the plane-major raw scores. The metric reads the side's host
    words by their address."""
    var count = scorer.rows(held)
    var many = scorer.classes > 2
    if held:
        _response[False](scorer.kind, scorer.exponential, many, scores, scorer.picked, n_rows, planes, count,
                         scorer.sign, scorer.gathered, scorer.held.words)
    elif len(scorer.picked) > 0:
        _response[True](scorer.kind, scorer.exponential, many, scores, scorer.picked, n_rows, planes, count,
                        scorer.sign, scorer.gathered, scorer.train.words)
    else:
        _response[False](scorer.kind, scorer.exponential, many, scores, scorer.picked, n_rows, planes, count,
                         scorer.sign, scorer.gathered, scorer.train.words)
    return scorer.value(held)
