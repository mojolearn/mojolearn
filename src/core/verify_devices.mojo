# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE REWRITE OF A VERIFY LANE (lane w507, 2026-12-19): every `devices` value a lane names (its construction,
its makes, its fit keywords, its calls) set to a given list. One body for the two callers: the core verify's
multi-driver check (core/verify_run.mojo THE MULTI-DRIVER CHECK: the lane's device for two ranks on one GPU) and the
one-time cross-vendor test's roles (core/multi_gpu_evidence.mojo: a worker on its own machine's device). Verify is
started and judged through the exported C functions (`mojolearn_verify_run`); this file only rewrites a lane before it
runs. Small loops over a lane's few values, once per lane run: nothing to split across cores."""
from core.verify_types import VerifyLane
from core.member_schema_types import SchemaValue


def _device_value(ids: List[Int]) -> SchemaValue:
    """The NUMBERS value of the device list `ids`."""
    var words = List[Float64](capacity=len(ids))
    for d in range(len(ids)):  # small-loop(the device ids: a few)
        words.append(Float64(ids[d]))
    return SchemaValue(words^)


def _set_devices(keys: List[String], mut values: List[SchemaValue], ids: List[Int]) -> Int:
    """Every value named "devices" among `keys` / `values` set to `ids`; the number set. A value given as INTEGERS (the
    function lanes' `"kind": "integers"`: exact int64 words beside the float views) stays INTEGERS."""
    var n = 0
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values: a handful)
        if keys[k] == "devices":
            var integral = len(values[k].exact) > 0
            var v = _device_value(ids)
            if integral:
                var words = List[Int64](capacity=len(ids))
                for d in range(len(ids)):  # small-loop(the device ids: a few)
                    words.append(Int64(ids[d]))
                v.exact = words^
            values[k] = v^
            n += 1
    return n


def _restores(method: String) -> Bool:
    return method == "load_distributed" or method == "load_partitioned"


def verify_devices_rewrite(mut lane: VerifyLane, before: List[Int], after: List[Int]) -> Int:
    """Every `devices` value of `lane` set to `before`, and from its first restoring call (load_distributed /
    load_partitioned) on to `after`. The number of values set (0: the lane names no devices)."""
    # the keys are copied first: one borrow of the lane's names and one mutable borrow of its values never overlap
    var n = _set_devices(lane.keys.copy(), lane.values, before)
    n += _set_devices(lane.fit_keys.copy(), lane.fit_values, before)
    n += _set_devices(lane.call_keys.copy(), lane.call_values, before)
    for m in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        n += _set_devices(lane.makes[m].keys.copy(), lane.makes[m].values, before)
    var restored = False
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        if _restores(lane.calls[c].method):
            restored = True
        n += _set_devices(lane.calls[c].keys.copy(), lane.calls[c].values, after if restored else before)
    return n


def _first_device(keys: List[String], values: List[SchemaValue]) -> Int:
    """The first device of the first `devices` value among `keys` / `values`, -1 when none."""
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values: a handful)
        if keys[k] == "devices":
            if len(values[k].exact) > 0:
                return Int(values[k].exact[0])
            if len(values[k].numbers) > 0:
                return Int(values[k].numbers[0])
    return -1


def verify_lane_device(lane: VerifyLane) -> Int:
    """The device the lane names first (its one device: every verify lane names one), -1 when it names no `devices`
    value."""
    var d = _first_device(lane.keys, lane.values)
    if d < 0:
        d = _first_device(lane.fit_keys, lane.fit_values)
    if d < 0:
        d = _first_device(lane.call_keys, lane.call_values)
    for m in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        if d < 0:
            d = _first_device(lane.makes[m].keys, lane.makes[m].values)
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        if d < 0:
            d = _first_device(lane.calls[c].keys, lane.calls[c].values)
    return d
