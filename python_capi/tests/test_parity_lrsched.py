# SPDX-License-Identifier: Apache-2.0
"""The learning-rate schedules at the Python boundary (audit parity-tests E, chunk 4): what the old package's
bindings/mojolearn/tests/test_lr_schedule_block.py (last at e8b04101e1^) checked there and no current file did: the
public `lr_at` / `bits_at` / `lr_values` agree through the adapter, refuse in the core's words with Python's classes,
keep Python's call forms, survive pickle and copy, and follow an edited setting. The words of every step across the
256-step blocks, and the refusal texts, are the native check src/checks/native_tests/parity_lrsched.mojo; the closed
forms are src/checks/native_tests/lr_schedule_check.mojo. Expected values are the schedule's own other route (no
NumPy math). The old test's per-schedule rate block (its door cache, rebound on pickle, copy, edit and delete) is
not a mechanism of the core and is not ported.

PARALLEL PLAN: every test is independent (its own schedules, no shared state, no file written), so
`pytest -n <cores>` splits them over every core."""
import copy
import pickle
import struct

import pytest

import mojolearn_capi as ml


def _schedules():
    return [
        ml.ConstantLR(1e-3, warmup_steps=300),
        ml.WarmupLinearLR(1e-3, warmup_steps=100, total_steps=700, min_lr=1e-5),
        ml.WarmupCosineLR(3e-4, warmup_steps=50, total_steps=900, min_lr=3e-5),
        ml.StepLR(0.1, 70, 0.5),
        ml.ExponentialLR(0.1, 0.999),
        ml.OneCycleLR(0.1, 600),
    ]


def _values(schedule, n):
    values = schedule.lr_values(n)
    return [float(v) for v in (values.tolist() if hasattr(values, "tolist") else values)]


def _f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@pytest.mark.parametrize("index", range(6))
def test_lr_at_is_lr_values_through_the_adapter(index):
    # test_block_matches_series_in_every_order: the old test's block-edge order, then a reversed run
    schedule = _schedules()[index]
    expected = _values(schedule, 601)
    assert len(expected) == 601
    for t in [1, 256, 257, 512, 513, 255, 258, 1] + list(range(601, 590, -1)):
        assert float(schedule.lr_at(t)) == expected[t - 1], t
    assert int(schedule.bits_at(257)) == _f32_bits(expected[256])


def test_refusals_unchanged():
    schedule = ml.OneCycleLR(0.1, 10)
    with pytest.raises(ValueError, match="ONE-BASED"):
        schedule.lr_at(0)
    with pytest.raises(ValueError, match="beyond total_steps"):
        schedule.lr_at(12)
    assert float(schedule.lr_at(11)) == _values(schedule, 11)[10]
    with pytest.raises(TypeError):
        schedule.lr_at()
    with pytest.raises(TypeError):
        schedule.lr_at(1, 2)


def test_pickle_and_copy_keep_the_rates():
    for schedule in _schedules():
        expected = [float(schedule.lr_at(t)) for t in (1, 2, 300, 600)]
        for clone in (pickle.loads(pickle.dumps(schedule)), copy.copy(schedule), copy.deepcopy(schedule)):
            assert type(clone) is type(schedule)
            assert [float(clone.lr_at(t)) for t in (1, 2, 300, 600)] == expected


def test_keyword_and_arity_forms():
    schedule = ml.WarmupCosineLR(3e-4, warmup_steps=50, total_steps=900, min_lr=3e-5)
    assert float(schedule.lr_at(t=5)) == float(schedule.lr_at(5))
    assert int(schedule.bits_at(t=700)) == int(schedule.bits_at(700))
    with pytest.raises(TypeError, match="unexpected keyword argument 'step'"):
        schedule.lr_at(step=5)
    with pytest.raises(TypeError, match="multiple values for argument 't'"):
        schedule.lr_at(5, t=5)
    with pytest.raises(TypeError, match="missing 1 required positional argument: 't'"):
        schedule.bits_at()
    with pytest.raises(TypeError, match="takes 2 positional arguments but 3 were given"):
        schedule.lr_at(1, 2)


def test_editing_a_setting_changes_lr_at():
    schedule = ml.ConstantLR(1e-3, warmup_steps=10)
    before = float(schedule.lr_at(300))
    schedule.peak_lr = 2e-3
    after = float(schedule.lr_at(300))
    assert after != before
    assert after == float(ml.ConstantLR(2e-3, warmup_steps=10).lr_at(300))
    assert _values(schedule, 300) == _values(ml.ConstantLR(2e-3, warmup_steps=10), 300)
    step = ml.StepLR(0.1, 70, 0.5)
    _ = step.lr_at(100)
    step.gamma = 0.25
    assert float(step.lr_at(100)) == float(ml.StepLR(0.1, 70, 0.25).lr_at(100))


def test_an_edit_the_admission_refuses_raises_at_the_call():
    schedule = ml.ConstantLR(1e-3, warmup_steps=10)
    schedule.peak_lr = "not a number"  # stored, as a scikit-learn parameter is
    with pytest.raises((TypeError, ValueError)):
        schedule.lr_at(1)
    schedule.peak_lr = 1e-3  # a valid edit is used by the next call
    assert float(schedule.lr_at(1)) == float(ml.ConstantLR(1e-3, warmup_steps=10).lr_at(1))
