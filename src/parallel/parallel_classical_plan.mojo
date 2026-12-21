# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The pure arithmetic of the multi-GPU classical drivers (lane P1a MULTI-GPU-CLASSICAL, 2026-12-07): the devices a
call names, admitted from the int list's words (lane p1b2: the row-block plan of transform_rbf_sampler is core/parallel_drive.mojo's `par_shards` now; `pc_rbf_block_plan` removed).
parallel/parallel_devices_entry.mojo and resample/fn_entry.mojo call these (the estimators' and resample's `devices`, lane w520-d2); checks/native_tests/parallel_classical_check.mojo checks them
against the Python drivers' own rules (bindings/parallel_shard_common_door.mojo `shard_ranges` / `shard_bounds`, the
pool's placement r mod k; core/parallel_plan_run.mojo `plan_indices_admit`). Python-free, no state, no member: a
native check compiles this file alone.

CARE: once per call; k device words, one plan word triple per row block (model-sized: the blocks are rows_per_shard
rows each)."""
from parallel.parallel_plan_run import PLAN_DEVICES_REFUSAL, plan_indices_admit


def pc_devices_admit(words: List[Float64]) raises -> List[Int]:
    """`devices` as typed indices: the reader lends the int list's elements as float64 words (an integral value each;
    the param's `element_text` refused any other, and so does this); at least one, none negative, none repeated, in
    the old pool's words (`plan_indices_admit`)."""
    var found = List[Int](capacity=len(words))
    for k in range(len(words)):  # small-loop(the selected device indices, once per call)
        var value = words[k]
        var index = Int(value)
        if Float64(index) != value:
            raise Error(PLAN_DEVICES_REFUSAL)
        found.append(index)
    plan_indices_admit(found)
    return found^
