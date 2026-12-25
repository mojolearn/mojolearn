# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelDensity's Minkowski power as a metric name (lane w849; metric_params={'p': p}). Every KDE entry carries its
metric as one name, and its kernels take the power as `metric_arg`; a power other than 2 travels in the name,
'minkowski@' and the bits of the float32 p, so it reaches both columns through the requests every entry already has and
two powers are two metrics wherever the names are compared. Imports nothing of the GPU."""
from std.memory import bitcast

comptime _PREFIX: StaticString = "minkowski@"


def kde_power_metric(p: Float64) -> String:
    """The metric name of the power `p`, in float32's range (the schema's hook refuses the rest): 'minkowski' for 2."""
    if p == 2.0:
        return String("minkowski")
    return String(_PREFIX) + String(Int(bitcast[DType.uint32](Float32(p))))


def kde_is_power_metric(name: String) -> Bool:
    return name == "minkowski" or name.startswith(String(_PREFIX))


def kde_metric_power(name: String, fallback: Float32) raises -> Float32:
    """The power a metric name carries, else `fallback` (the caller's `metric_arg`). Once per request."""
    if not name.startswith(String(_PREFIX)):
        return fallback
    var digits = name.as_bytes()
    var bits = 0
    for i in range(_PREFIX.byte_length(), len(digits)):  # small-loop(at most ten digits)
        bits = bits * 10 + Int(digits[i]) - 48
    return bitcast[DType.float32](UInt32(bits))
