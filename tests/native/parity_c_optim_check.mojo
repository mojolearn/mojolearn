# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Optimizers bound to parameter arrays, parameter groups, the Session optimizers and the schedules at the core's
boundary (lane checks-c): the standalone wrapper of tests/native/parity_c_optim.mojo (its module note names each
check, its reference, the old tests and the product gaps). LINKED since lane w41-audit (2026-12-12).

Lane w52-core: each test prints its failure's words, flushed, before raising them. Jobs 0104 and 0105 lost every
failing test's words: the whole run died in test_schedules (SIGSEGV, fixed by fba142ee76) before TestSuite printed
its report, and the crash localisation keeps one line per test run alone, so test_session_groups, test_adam_sgd and
test_refusals failed with no cause on record."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_optim import (
    check_session_groups, check_session_optimizer, check_training_groups, check_sequential_groups, check_adam_sgd,
    check_clip_loss, check_refusals, check_schedules, check_schedule_devices,
)


def _said(name: String, error: Error) -> Error:
    """The failure's words on stdout, flushed (kept even when a later test kills the process), then raised in the same
    words."""
    var words = String(error)
    print("parity_c_optim_check " + name + " FAILED: " + words, flush=True)
    return Error(words)


def test_session_groups() raises:
    try:
        check_session_groups()
    except error:
        raise _said("test_session_groups", error)


def test_session_optimizer() raises:
    try:
        check_session_optimizer()
    except error:
        raise _said("test_session_optimizer", error)


def test_training_groups() raises:
    try:
        check_training_groups()
    except error:
        raise _said("test_training_groups", error)


def test_sequential_groups() raises:
    try:
        check_sequential_groups()
    except error:
        raise _said("test_sequential_groups", error)


def test_adam_sgd() raises:
    try:
        check_adam_sgd()
    except error:
        raise _said("test_adam_sgd", error)


def test_clip_loss() raises:
    try:
        check_clip_loss()
    except error:
        raise _said("test_clip_loss", error)


def test_refusals() raises:
    try:
        check_refusals()
    except error:
        raise _said("test_refusals", error)


def test_schedules() raises:
    try:
        check_schedules()
    except error:
        raise _said("test_schedules", error)


def test_schedule_devices() raises:
    try:
        check_schedule_devices()
    except error:
        raise _said("test_schedule_devices", error)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
