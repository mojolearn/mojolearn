# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XG_START_LINK on the host column (lane w1072): gbdt/start_link_body.mojo's rows, split over the host's workers."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gbdt.start_link_body import (
    GB_START_HALF_LOGIT, GB_START_LOGIT, GB_START_MULTINOMIAL, gb_start_columns, gb_start_row,
)

#: one class's word of a row: two soft logs, beside the pass's one-word measure of work
comptime _WORD_COST = 64


def _rows[code: Int](proba: Int, planes: Int, n: Int, cols: Int) raises:
    var tasks = host_predict_task_count_work(n, _WORD_COST * n * cols)
    var chunk = host_predict_chunk(n, tasks)
    var src = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=proba)
    var dst = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=planes)

    def task(unit: Int) {imm src, imm dst, imm chunk, imm n, imm cols}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            gb_start_row[code](src, dst, i, n, cols)

    host_parallelize(task, tasks)


def gb_start_link_host(proba: Int, planes: Int, n: Int, cols: Int, code: Int) raises -> Int:
    """`n` rows of `cols` float32 class probabilities at `proba` to float32 score planes at `planes`; the planes written.
    Host addresses only. Once per nested prediction."""
    var width = gb_start_columns(code, cols)
    if width == 0 or n < 1 or proba <= 0 or planes <= 0:
        raise Error("gbdt starting scores: link " + String(code) + " takes no block of " + String(n) + " rows by "
                    + String(cols) + " class probabilities")
    if code == GB_START_LOGIT:
        _rows[GB_START_LOGIT](proba, planes, n, cols)
    elif code == GB_START_HALF_LOGIT:
        _rows[GB_START_HALF_LOGIT](proba, planes, n, cols)
    else:
        _rows[GB_START_MULTINOMIAL](proba, planes, n, cols)
    return width
