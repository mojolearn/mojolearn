# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device of one public FUNCTION call as a typed native value, and the rule a model-selection tool, a meta-estimator
and a fitted model's function share: an explicit `device` is handed to a member that names none, and a member
constructed with a different explicit `device` is refused before anything runs (`function_device_member`). The words
None | "gpu" | "cpu" are the estimators' (core/device_route.mojo). Nothing here is per row: one decision per call.

Pure rule; checked by checks/native_tests/function_device.mojo.
"""
from core.device_route import DEVICE_INSTALL, device_name


@fieldwise_init
struct FunctionDevice(ImplicitlyCopyable, Movable):
    """The admitted device of one public function call. `request` is the
    caller's word as given (DEVICE_INSTALL for None, DEVICE_GPU, DEVICE_CPU);
    `host_beside` is True only for an explicit "cpu" on a GPU installation
    for a function that has both implementations: its door then runs the
    CPU identical images loaded beside the GPU set. Every other admitted
    value runs the door's route of today."""
    var request: Int
    var host_beside: Bool


def function_device_member(request: Int, member: Int, tool: String, member_class: String) raises -> Int:
    """The device a model-selection tool's member fits run on: the tool's
    explicit `device` is handed to a member that names none; a member whose
    own explicit `device` differs is refused before anything runs. Codes are
    core/device_route.mojo's (DEVICE_INSTALL for None)."""
    if request == DEVICE_INSTALL:
        return member
    if member == DEVICE_INSTALL or member == request:
        return request
    raise Error("ValueError: " + tool + " was given device='" + device_name(request) + "' but its estimator "
        + member_class + " was constructed with device='" + device_name(member)
        + "'; give both the same device, or leave one of them None")
