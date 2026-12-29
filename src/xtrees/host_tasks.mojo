# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one split of a stage's independent units over the host's cores, for the explainers' and the imported models'
host columns (xtrees/shap_host.mojo, xtrees/tree_import_host.mojo, xtrees/tree_import_shap_host.mojo,
xtrees/agnostic_host.mojo). A leaf: it imports the host pool alone, so a file that needs the split compiles none of the
others."""
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize


def tasks_over[FuncType: def(Int) -> None](ref func: FuncType, units: Int, work: Int):
    """func(u) for u in [0, units), split over host tasks (`work`: about the operations of one unit). Every unit writes
    its own cells, so the task count moves no bit."""
    var tasks = host_row_tasks(units, work)
    var chunk = (units + tasks - 1) // max(tasks, 1)
    def _run(task: Int) {imm func, imm chunk, imm units}:
        for u in range(task * chunk, min(units, (task + 1) * chunk)):
            func(u)
    if tasks <= 1:
        _run(0)
    else:
        host_parallelize(_run, tasks)
