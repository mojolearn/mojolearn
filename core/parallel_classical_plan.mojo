# SPDX-License-Identifier: Apache-2.0
"""The pure arithmetic of the multi-GPU classical drivers (lane P1a MULTI-GPU-CLASSICAL, 2026-12-07): the devices a
call names, admitted from the int list's words, and the row-block plan of the shard driver (transform_rbf_sampler).
core/parallel_classical_fn_entry.mojo calls these; checks/native_tests/parallel_classical_check.mojo checks them
against the Python drivers' own rules (bindings/parallel_shard_common_door.mojo `shard_ranges` / `shard_bounds`, the
pool's placement r mod k; core/parallel_plan_run.mojo `plan_indices_admit`). Python-free, no state, no member: a
native check compiles this file alone.

CARE: once per call; k device words, one plan word triple per row block (model-sized: the blocks are rows_per_shard
rows each)."""
from core.parallel_plan_run import PLAN_DEVICES_REFUSAL, plan_indices_admit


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


def pc_rbf_block_plan(rows: Int, width: Int, devices: Int) raises -> List[Int]:
    """The shard driver's row blocks as (lo, hi, slot) triples: blocks of `width` rows in input order (`shard_bounds`:
    `range(0, rows, width)` with `min(start + width, rows)` ends), block r on device slot r mod `devices` (the pool's
    placement, `shard_run`); `devices` is never more than the blocks (the caller passes min(k, blocks)). No rows: no
    block."""
    if width < 1:
        raise Error("ValueError: rows_per_shard must be a positive int")
    var plan = List[Int]()
    if rows <= 0:
        return plan^
    var slots = max(devices, 1)
    var r = 0
    var lo = 0
    while lo < rows:  # driver-loop: over the row blocks (rows_per_shard rows each)
        plan.append(lo)
        plan.append(min(lo + width, rows))
        plan.append(r % slots)
        lo += width
        r += 1
    return plan^
