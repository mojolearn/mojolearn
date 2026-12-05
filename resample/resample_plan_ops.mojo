# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Ops 9 and 10 of the resample operations table ("mojolearn.resample.v1", device image
resample/resample_native.mojo and host image resample/host/resample_native.mojo): the multi-GPU driver's device
plan bound in this image around one parallel resampling call (lane MG, 2026-12-04).

Before: the public parallel driver (bindings/classical_parallel_door.mojo `_family_par_run`) bound the plan through
the image's Python entries `device_plan_enter` / `device_plan_exit` (bindings/parallel_plan_door.mojo `plan_enter`:
a `getattr` and a PyObject_Call each). The plan itself is unchanged: core/device_plan.mojo, once per driver call,
GIL held. Typed Mojo only, no Python import."""
from core.device_plan import device_plan_enter, device_plan_exit


def resample_plan_enter(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Op 9: `device_plan_enter(devices, families)`. ints: the families word (DEVICE_PLAN_* bits), the device
    count, then the device of each rank in rank order."""
    if len(a) != 0 or len(f) != 0 or len(p) < 2 or len(p) != 2 + p[1]:
        raise Error("resample native ABI: plan enter takes the families word, the device count and the devices")
    var ids = List[Int](capacity=p[1])
    for r in range(p[1]):  # driver-loop: over the plan's ranks
        ids.append(p[2 + r])
    device_plan_enter(ids, p[0])
    return 0


def resample_plan_exit(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Op 10: `device_plan_exit()`."""
    if len(a) != 0 or len(p) != 0 or len(f) != 0:
        raise Error("resample native ABI: plan exit takes no descriptors")
    device_plan_exit()
    return 0
