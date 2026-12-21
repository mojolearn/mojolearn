# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed rules of the causal language model placed on several devices (RUN): the route a vendor gives a layer map, the
layer map's admission and the weight-format rule, read once per construction by transformer/causal_member.mojo for
`CausalLM(..., devices=...)` (one device index per layer; lane w540-p4, NO_DUPLICATES P4: was the class
ParallelCausalLM's `layer_devices`), and three small rules the native check parallel_plans_run reads. Each function is
word or text comparison done once per construction.

Removed by lane w540-p4 (audit and fix: no caller in the repository, the worker processes they served were replaced by
one process with one context per device in lane P1c2): the closed / lost refusals, the worker registry, the layer
owners' agreement, the constructor keyword rule, the index bounds, the worker's route and tensor-name rules and the
`run` / `run_layers` request words. Recoverable at d0395fab68."""

comptime CAUSAL_ROUTE_GPU = 0
comptime CAUSAL_ROUTE_CPU = 1
# The word UNPACK stores for a device entry that is not an exact integer.
comptime CAUSAL_DEVICE_INEXACT = -1


# ------------------------------------------------------------ route and layer map
def causal_route_plan(vendor: String, devices: List[Int]) raises -> Int:
    """The route of a layer map on this installation's vendor. `devices` is read for Metal only; an entry that is not
    an exact integer is CAUSAL_DEVICE_INEXACT."""
    # (lane w540-p4: the words name CausalLM's devices, which replaced the class ParallelCausalLM's layer_devices)
    if vendor == "metal":
        if len(devices) == 0:
            raise Error("ValueError: CausalLM devices on Apple requires every layer's device to be 0 (one GPU)")
        for i in range(len(devices)):  # driver-loop: over explicit layer ownership metadata
            if devices[i] != 0:
                raise Error("ValueError: CausalLM devices on Apple requires every layer's device to be 0 (one GPU)")
        return CAUSAL_ROUTE_GPU
    if vendor == "cuda" or vendor == "hip":
        return CAUSAL_ROUTE_GPU
    if vendor == "cpu":
        return CAUSAL_ROUTE_CPU
    raise Error("NotImplementedError: CausalLM devices requires CUDA or HIP device isolation, single-device Metal, or a "
                + "CPU-only install")


def causal_layer_map_admit(devices: List[Int], expected: Int) raises:
    """One nonnegative exact device index per layer (`expected` < 0: any positive count)."""
    if len(devices) == 0 or (expected >= 0 and len(devices) != expected):
        raise Error("ValueError: devices requires one nonnegative device index per layer")
    for i in range(len(devices)):  # driver-loop: over layer-to-worker indices
        if devices[i] < 0:
            raise Error("ValueError: devices requires one nonnegative device index per layer")


def causal_weight_format_admit(format: String) raises:
    if format != "float32" and format != "bfloat16" and format != "int8":
        raise Error("ValueError: CausalLM: unsupported weight_format")


# ------------------------------------------------------------ the rules the native check reads
def causal_norm_rows(size: Int, width: Int) -> Int:
    """Rows of an RMS-norm input: its elements over the model width (typed-core L6b)."""
    return size // width


def causal_primitive_device_at(embedding: Bool, devices: Int) -> Int:
    """The layer-device slot a top-level primitive runs on: the embedding on the first layer's device, every other
    primitive (the head) on the last."""
    return 0 if embedding else devices - 1


def causal_block_uses_options(kind: String) -> Bool:
    """A transformer plan's blocks are built from its `block_options`; every other kind from its `block_kwargs`."""
    return kind == "transformer"
