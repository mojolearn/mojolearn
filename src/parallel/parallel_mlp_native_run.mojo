# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The ordered gradient sum's typed RUN: the registry extent admission and the
ordered pair fold on the device (`parallel_training.ordered_sum_gradients` and
the parallel Samba update, bindings/parallel_mlp_native_door.mojo)."""
from core.entry_table import EntryRef, entry_ref_call
from training.samba_entry_table import SAMBA_PRIM_ACCUMULATE


# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (the SmallMLPTrainer state rules of the parallel owner: _mlp_names, _mlp_dims, mlp_schema_admit,
# mlp_config_admit, mlp_optimizer_kind_admit, mlp_batch_admit, mlp_targets_admit, mlp_step_admit,
# mlp_optimizer_step, mlp_update_admit and their constants). What stays is the ordered gradient sum's
# typed RUN (`ordered_sum_gradients`, ParallelNeuralTrainer's update).

# ---------------------------------------------------------------- typed RUN
# `bindings/parallel_mlp_native_door.mojo` unpacks the Python gradients into
# these arguments; no Python object reaches this file. The door releases the
# GIL around the fold.

comptime MLP_INDEX_LIMIT = 2147483647


def mlp_registry_extent(axes: List[Int], total: Int) raises -> Int:
    """Elements of one gradient tensor of shape `axes`, admitted against the
    kernels' signed 32-bit indexing together with the `total` elements of the
    tensors before it."""
    var n = 1
    for axis in range(len(axes)):  # small-loop(gradient shape dimension words)
        var dimension = axes[axis]
        if dimension < 0 or (dimension != 0 and n > MLP_INDEX_LIMIT // dimension):
            raise Error("gradient registry exceeds signed 32-bit kernel indexing")
        n *= dimension
    if total > MLP_INDEX_LIMIT - n:
        raise Error("gradient registry exceeds signed 32-bit kernel indexing")
    return n


def mlp_ordered_fold(primitives: EntryRef, base: Int, count: Int, shards: Int) raises:
    """The ordered pair fold over one [shards, count] float32 block at
    `base`, in place: step k reads slots k-1 (the running total) and k as one
    [2, count] block and writes the pair's sum over slot k; the folded total
    is slot shards-1. Primitive op 9 (`accumulate`: addresses [out, parts],
    ints [n, a, t_tokens]). Serial by definition: step k reads step k-1's
    sum, in the fixed ascending shard order; each step is one device launch."""
    for shard in range(1, shards):  # driver-loop: over fixed ascending logical gradient shard order
        var addresses: Array[Int, 2] = [base + 4 * shard * count, base + 4 * (shard - 1) * count]
        var ints: Array[Int, 3] = [count, 2, -1]
        var floats: Array[Float64, 0] = []
        _ = entry_ref_call(primitives, SAMBA_PRIM_ACCUMULATE, addresses, ints, floats)


# ---------------------------------------------------------------- the fold plan (typed-core L6b)
# The route and the shard-count rules of `neural_ordered_sum_on`, moved out of the door (same expressions).

def mlp_fold_on_host(host_beside: Bool, host_process: Bool) -> Bool:
    """The CPU fold runs for an explicit device="cpu" beside a GPU set and on
    a CPU-only installation for every admitted word; the device pair fold
    otherwise."""
    return host_beside or host_process


def mlp_shards_admit(shards: Int) raises:
    if shards == 0:
        raise Error("ordered reduction needs at least one shard")


def mlp_fold_admit(tensors: Int, count: Int) raises:
    """A fold of more than one shard needs a nonempty registry."""
    if tensors == 0 or count == 0:
        raise Error("ordered reduction needs nonempty gradient tensors")


def mlp_tensor_count_admit(tensors: Int, first: Int) raises:
    if tensors != first:
        raise Error("ordered reduction gradient tensor count mismatch")
