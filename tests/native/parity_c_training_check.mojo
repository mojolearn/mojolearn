# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Sequential's compile, losses, optimizers, schedules and training steps at the core's boundary (lane checks-c): the
standalone wrapper of checks/native_tests/parity_c_training_suite.mojo (its module note names each check, its
reference and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_training import (
    check_loss_fits_and_refusals, check_loss2, check_optim_defaults, check_optim_refusals, check_optim_fits,
    check_train_step, check_train_steps, check_ctc_round_trip,
)


def test_loss_fits_and_refusals() raises:
    check_loss_fits_and_refusals()


def test_loss2() raises:
    check_loss2()


def test_optim_defaults() raises:
    check_optim_defaults()


def test_optim_refusals() raises:
    check_optim_refusals()


def test_optim_fits() raises:
    check_optim_fits()


def test_train_step() raises:
    check_train_step()


def test_train_steps() raises:
    check_train_steps()


def test_ctc_round_trip() raises:
    check_ctc_round_trip()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
