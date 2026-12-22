# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH CALLER'S DEVICE ARRAY THIS LIBRARY TAKES (lane w701a): the one rule, and its refusal words, of a Program's run on
device arrays (autograd/session_op_admit.mojo `device_input`, whose words these are, moved here unchanged) and of a
function's array written in place on the device (core/function_call.mojo `_device_views`: nn.init's tensor). A leaf over
the library's column word (core/member_route_rule.mojo), so neither imports the other's layer.
CARE: two compares per device array per call; the texts are built on the refusal only."""
from core.device_route import VENDOR_CUDA, VENDOR_HIP, VENDOR_METAL
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR


def _device_vendor_text(vendor: Int) -> String:
    """A device array's vendor word in a refusal (core/device_route.mojo VENDOR_*)."""
    if vendor == VENDOR_CUDA:
        return String("a CUDA")
    if vendor == VENDOR_HIP:
        return String("a ROCm")
    if vendor == VENDOR_METAL:
        return String("a Metal")
    return String("an unknown (") + String(vendor) + String(")")


def device_array_check(what: String, vendor: Int, ordinal: Int) raises:
    """A caller's device array (a CUDA / ROCm DLPack tensor as core/dlpack_in.mojo describes it) is one THIS library can
    read and write: its vendor, on device 0 (the library runs on its first visible device); any other refused in words
    naming the argument `what`."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("TypeError: " + what + ": a device array cannot be read by this library, the CPU library "
                    + "(it reads host arrays only); copy it to the host first (a PyTorch tensor: .cpu())")
    if vendor == VENDOR_METAL:
        raise Error("TypeError: " + what + ": a Metal device array cannot be lent to the library (neither "
                    + "PyTorch's MPS tensors nor MAX expose a buffer the library can read); copy it to the host "
                    + "first (.cpu())")
    if vendor != MEMBER_ROUTE_VENDOR or ordinal != 0:
        raise Error("TypeError: " + what + ": a device array on " + _device_vendor_text(vendor) + " device "
                    + String(ordinal) + " cannot be read by this library, which runs on " + _device_vendor_text(
                        MEMBER_ROUTE_VENDOR) + " device 0; move it there (.to('cuda:0')) or to the host (.cpu())")
