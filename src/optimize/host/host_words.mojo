# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT EVERY HOST RUN OF THE OPTIMIZERS' TABLE BEGINS WITH (out of optimize/host/host.mojo unchanged, lane w1434, 2027-01-01): a
caller's floats at an address, the plan words and the settings as the device column converts them, and the task count. A leaf: the
library of the differential-algebraic equations runs its own bodies with these four and compiled every linear program's with them.
HOST ONLY. No state."""
from core.host_predict_threads import host_predict_task_count_work
from optimize.linalg_body import PF


@always_inline
def _f(addr: Int) -> PF:
    return PF(unsafe_from_address=addr)


def _words32(p: List[Int]) -> List[Int32]:
    """The plan words as Int32, as the device column uploads them (optimize/device.mojo `opt_words32`)."""
    var y_out = List[Int32](capacity=len(p))
    for i in range(len(p)):  # small-loop(the operation's plan words)
        y_out.append(Int32(p[i]))
    return y_out^


def _floats32(f: List[Float64]) -> List[Float32]:
    """The settings as Float32, the device column's conversion (optimize/device.mojo `opt_floats32`)."""
    var y_out = List[Float32](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's settings)
        y_out.append(Float32(f[i]))
    return y_out^


def _tasks(batch: Int, per_problem_work: Int) -> Int:
    return host_predict_task_count_work(batch, batch * max(per_problem_work, 1))
