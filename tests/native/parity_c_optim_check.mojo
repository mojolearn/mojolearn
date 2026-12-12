# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Optimizers bound to parameter arrays, parameter groups, the Session optimizers and the schedules at the core's
boundary (lane checks-c): the standalone wrapper of tests/native/parity_c_optim.mojo (its module note names each
check, its reference, the old tests and the product gaps). LINKED since lane w41-audit (2026-12-12)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_optim import (
    check_session_groups, check_session_optimizer, check_training_groups, check_sequential_groups, check_adam_sgd,
    check_clip_loss, check_refusals, check_schedules, check_schedule_devices,
)


def test_session_groups() raises:
    check_session_groups()


def test_session_optimizer() raises:
    check_session_optimizer()


def test_training_groups() raises:
    check_training_groups()


def test_sequential_groups() raises:
    check_sequential_groups()


def test_adam_sgd() raises:
    check_adam_sgd()


def test_clip_loss() raises:
    check_clip_loss()


def test_refusals() raises:
    check_refusals()


def test_schedules() raises:
    check_schedules()


def test_schedule_devices() raises:
    check_schedule_devices()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
