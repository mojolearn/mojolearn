# SPDX-License-Identifier: Apache-2.0
"""tools/speed_gbdt_arm.py `run`: the round order of the arms (fixed and rotating), the profiling ranges around each
fit (outside scoring), and an arm that fails a fit is dropped without skipping the surviving arms' fits. Host only; no
GPU timing or learner qualification.

(Moved from src/checks/tree_benchmark_order.py by lane src-no-python, 2026-12-09: no Python under src/. It now runs
under pytest; the stubs below cover the names `run` reads since the small-rows and fit-equivalence work.)"""
import ast
import contextlib
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[2] / 'tools' / 'speed_gbdt_arm.py'


class _NoSmallRows:
    """One call per scored fit, no profile ranges: what `_small_rows()` gives outside a small-rows profile run."""

    def fit_warmup_skipped(self):
        return False

    def range_open_one(self, _what):
        return False

    def range_open(self, _n, _what):
        return None

    def range_close(self):
        return None

    def calls_for(self, _ms, _ours, _what):
        return 1

    def spread(self, calls):
        return {'ms': calls[0]}


def _run_function(namespace):
    node = next(n for n in ast.parse(SOURCE.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'run')
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['run']


def check(rotate, fail_second=False, profile=True):
    visits, refusals, ranges, active = [], [], [], []
    namespace = dict(time=time, contextlib=contextlib, json=json, device_string=lambda: 'test',
                     per_arm_budget_s=lambda: 60, process_deadline_s=lambda: 60,
                     hash_predictions=lambda _: 'digest',
                     _check_same_library_agreement=lambda *_: None,
                     check_fit_equivalence=lambda *_: None,
                     _small_rows=_NoSmallRows,
                     emit_scale_reminder=lambda *_: None)
    for name in ('emit_header', 'emit_warmup', 'emit_round', 'emit_acc'):
        namespace[name] = lambda *args: None
    namespace['emit_refused'] = lambda *args: refusals.append(args)
    run = _run_function(namespace)
    arms = []
    counts = {}
    for name in ('a', 'b', 'c'):
        counts[name] = 0

        def fit(model, data, name=name):
            assert active == ([name] if profile else []), active
            counts[name] += 1
            visits.append(name)
            if fail_second and name == 'b' and counts[name] == 2:
                raise RuntimeError('planted fit failure')

        def score(*_):
            assert not active, 'scoring must remain outside fit ranges'
            return [('quality', 1., [1.])]

        arms.append(SimpleNamespace(name=name, library=name, make=object, data=None, agreement_group=None,
                                    fit=fit, sync=lambda: None,
                                    score=score))

    @contextlib.contextmanager
    def fit_context(name, round_index):
        assert not active
        active.append(name)
        ranges.append((name, round_index))
        try:
            yield
        finally:
            active.pop()

    with contextlib.redirect_stdout(io.StringIO()):
        live = run('rf', arms, SimpleNamespace(tag='test'), 3,
                   'smoke', rotate_order=rotate, fit_context=fit_context if profile else None)
    assert not active, 'failed fits must close their profiling range'
    if profile:
        assert [name for name, _ in ranges] == visits
        assert ranges[:3] == [('a', 0), ('b', 0), ('c', 0)]
    else:
        assert not ranges
    if fail_second:
        assert visits == list('abc' + 'abc' + 'ca' + 'ac'), visits
        assert [a.name for a in live] == ['a', 'c']
        assert len(refusals) == 1 and 'planted fit failure' in refusals[0][-1]
    else:
        assert visits == list('abc' + ('abc' + 'bca' + 'cab' if rotate else 'abcabcabc')), visits
        assert not refusals


@pytest.mark.parametrize('rotate,fail_second,profile', [
    (False, False, False), (True, False, False), (False, False, True), (True, False, True), (True, True, True)])
def test_round_order_and_failed_arm(rotate, fail_second, profile):
    check(rotate, fail_second=fail_second, profile=profile)
