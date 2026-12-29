# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The task count of a split of independent units on the host, at least one (core/host_predict_threads.mojo holds the rule).
No state."""
from core.host_predict_threads import host_predict_task_count_work


@always_inline
def tasks_for(units: Int, work: Int) -> Int:
    """The task count of a split of `units` independent units (each unit's answer is a function of its own inputs: the count
    moves no bit)."""
    var t = host_predict_task_count_work(units, work)
    return t if t > 1 else 1
