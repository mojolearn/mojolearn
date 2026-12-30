# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native shape/admission decisions for existing training device tensors."""


def optimizer_device_transfer_span(address: Int, count: Int) raises:
    if count < 0 or count > 9223372036854775807 // 4:
        raise Error("ValueError: training device transfer count is out of range")
    if count > 0 and (address <= 0 or address > 9223372036854775807 - (count * 4 - 1)):
        raise Error("ValueError: training device transfer requires complete native storage")


def optimizer_device_extent(value: Int) raises -> Int:
    if value < 0:
        raise Error("ValueError: training device shape dimensions must be nonnegative")
    return value


def optimizer_device_count(shape: List[Int]) raises -> Int:
    var size = 1
    for axis in range(len(shape)):  # driver-loop: native tensor shape metadata
        var extent = optimizer_device_extent(shape[axis])
        if extent != 0 and size > 9223372036854775807 // extent:
            raise Error("OverflowError: training device shape exceeds native indexing")
        size *= extent
    return size
