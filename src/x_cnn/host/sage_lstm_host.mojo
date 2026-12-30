# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two graph steps of SAGEConv's LSTM aggregation on the CPU (lane w1088; the bodies: x_cnn/sage_lstm.mojo): each word on
its own, split over the host's pool."""
from core.f32_pointer import FP
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from x_cnn.host.ops_host import ELEM_WORK
from x_cnn.ops import IP
from x_cnn.sage_lstm import SageLstmColumn, sage_lstm_fold_at, sage_lstm_pad_at


struct SageLstmHost(Movable, SageLstmColumn):
    def __init__(out self):
        pass

    def pad(mut self, x: FP, dst: FP, csr: IP, n: Int, d: Int, steps: Int) raises:
        var total = steps * n * d
        var tasks = max(host_predict_task_count_work(total, total), 1)
        var chunk = (total + tasks - 1) // tasks

        def _part(t: Int) {imm x, imm dst, imm csr, imm n, imm d, imm chunk, imm total}:
            for i in range(t * chunk, min((t + 1) * chunk, total)):
                sage_lstm_pad_at(i, x, dst, csr, n, d)

        host_parallelize(_part, tasks)

    def fold(mut self, batch: FP, dst: FP, csr_f: IP, csr_t: IP, n: Int, d: Int) raises:
        var total = n * d
        var tasks = max(host_predict_task_count_work(total, ELEM_WORK * total), 1)
        var chunk = (total + tasks - 1) // tasks

        def _part(t: Int) {imm batch, imm dst, imm csr_f, imm csr_t, imm n, imm d, imm chunk, imm total}:
            for i in range(t * chunk, min((t + 1) * chunk, total)):
                sage_lstm_fold_at(i, batch, dst, csr_f, csr_t, n, d)

        host_parallelize(_part, tasks)
