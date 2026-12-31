# SPDX-License-Identifier: Apache-2.0
"""tools/experiment_guards.py: the per-family guard layout and the permanent-record check of the split."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment_guards as eg  # noqa: E402

HEAD = 'from std.sys.compile import is_defined\n\n\ndef _check_configuration() -> Bool:\n'
TAIL = '    return True\n\n\ncomptime {c} = _check_configuration()\n'


def module(body, const='SIX_LANE_CONFIGURATION_OK'):
    return HEAD + ''.join('    ' + l + '\n' for l in body) + TAIL.format(c=const)


BEFORE = module(['# Lane x (2026-10-08): header of a batch',
                 'comptime assert not is_defined["MOJOLEARN_A"](), "removed: A"',
                 'comptime assert not is_defined["MOJOLEARN_B"](), "removed: B"',
                 '# TOMBSTONE: MOJOLEARN_C (LOSER) deleted 2026-10-09 by abc; code recoverable at abc^.',
                 'comptime assert not is_defined["MOJOLEARN_C"](), "removed: C"'])


def test_header_carried_to_two_modules_is_a_faithful_move():
    after = {eg.SHARED: module(['# Lane x (2026-10-08): header of a batch',
                                'comptime assert not is_defined["MOJOLEARN_A"](), "removed: A"']),
             'core/experiment_guards_neural.mojo': module(
                 ['# Lane x (2026-10-08): header of a batch',
                  'comptime assert not is_defined["MOJOLEARN_B"](), "removed: B"',
                  '# TOMBSTONE: MOJOLEARN_C (LOSER) deleted 2026-10-09 by abc; code recoverable at abc^.',
                  'comptime assert not is_defined["MOJOLEARN_C"](), "removed: C"',
                  'comptime assert not is_defined["MOJOLEARN_NEW"](), "added after the split: not judged"'],
                 'NEURAL_GUARDS_OK')}
    assert eg.record_problems(BEFORE, after) == []


@pytest.mark.parametrize('body, why', [
    (['# Lane x (2026-10-08): header of a batch', 'comptime assert not is_defined["MOJOLEARN_A"](), "removed: A"',
      '# TOMBSTONE: MOJOLEARN_C (LOSER) deleted 2026-10-09 by abc; code recoverable at abc^.',
      'comptime assert not is_defined["MOJOLEARN_C"](), "removed: C"'], 'dropped'),
    (['# Lane x (2026-10-08): header of a batch', 'comptime assert not is_defined["MOJOLEARN_A"](), "removed: A"',
      'comptime assert not is_defined["MOJOLEARN_B"](), "removed: B"',
      'comptime assert not is_defined["MOJOLEARN_C"](), "removed: C"'], 'comment line dropped'),
    (['# Lane x (2026-10-08): header of a batch', 'comptime assert not is_defined["MOJOLEARN_B"](), "removed: B"',
      'comptime assert not is_defined["MOJOLEARN_A"](), "removed: A"',
      '# TOMBSTONE: MOJOLEARN_C (LOSER) deleted 2026-10-09 by abc; code recoverable at abc^.',
      'comptime assert not is_defined["MOJOLEARN_C"](), "removed: C"'], 'out of its original order'),
    (['# Lane x (2026-10-08): header of a batch', 'comptime assert not is_defined["MOJOLEARN_A"](), "removed: A (reworded)"',
      'comptime assert not is_defined["MOJOLEARN_B"](), "removed: B"',
      '# TOMBSTONE: MOJOLEARN_C (LOSER) deleted 2026-10-09 by abc; code recoverable at abc^.',
      'comptime assert not is_defined["MOJOLEARN_C"](), "removed: C"'], 'dropped'),
])
def test_record_problems_catch_drops_reorders_and_rewrites(body, why):
    problems = eg.record_problems(BEFORE, {eg.SHARED: module(body)})
    assert any(why in p for p in problems), problems


def test_duplicated_code_line_is_refused():
    body = eg.body_lines(BEFORE)
    after = {eg.SHARED: BEFORE, 'core/experiment_guards_trees.mojo': module([body[1].strip()], 'TREES_GUARDS_OK')}
    assert any('kept 2 times' in p for p in eg.record_problems(BEFORE, after))


def test_is_guard_file_and_family_of():
    assert eg.is_guard_file(eg.SHARED) and eg.family_of(eg.SHARED) == 'shared'
    assert eg.is_guard_file('core/experiment_guards_neural.mojo')
    assert eg.family_of('core/experiment_guards_neural.mojo') == 'neural'
    assert not eg.is_guard_file('core/experiment_guards_x/y.mojo')
    assert not eg.is_guard_file('core/device_plan.mojo') and eg.family_of('core/device_plan.mojo') is None


def test_layout_problems_on_a_synthetic_tree(tmp_path):
    # (the per-binding checks went with the old package's bindings; the guard modules' own checks stay)
    (tmp_path / 'src' / 'core').mkdir(parents=True)  # the Mojo import root (2026-12-09)
    (tmp_path / 'src' / eg.SHARED).write_text(module(['comptime assert True, "x"']))
    (tmp_path / 'src/core/experiment_guards_neural.mojo').write_text(
        'from core.device_plan import X\n' + module(['comptime assert True, "x"'], 'NEURAL_GUARDS_OK'))
    problems = eg.layout_problems(tmp_path)
    assert any('core/experiment_guards_neural.mojo imports' in p for p in problems)
    assert not any(eg.SHARED + ' imports' in p for p in problems)


def test_repository_layout():
    assert eg.layout_problems() == []


def test_repository_split_kept_the_permanent_record():
    before = eg.base_text()
    if before is None:
        pytest.skip('pre-split guard file not in this clone')
    assert eg.record_problems(before, dict(eg.guard_texts())) == []


def test_grid_guards_read_every_module():
    import six_lane_grid as G
    g = G.Guards.of_files()
    assert g.assert_count >= 348
    assert g.problems([]) == []
    assert g.problems(['MOJOLEARN_IDN_NEURAL_NN01=1'])           # a neural module record
    assert g.problems(['MOJOLEARN_IDN_NEURAL_GEMM_SCHEDULE=3'])  # a removed refusal (deleted 2026-11-15)
    assert [str(p.relative_to(G.ROOT / 'src')) for p in G.GUARD_FILES] == eg.guard_files()
    for rel, text in eg.guard_texts():   # each module stands alone: every comptime name it uses is its own
        assert G.Guards(text).problems([]) == [], rel


def test_repository_roots_assert_every_guard_module():
    """Lane lost-mechanisms (2026-12-09): the C root and the split units compile every guard module."""
    assert eg.root_problems() == []


def test_roots_check_fails_when_no_root_asserts_a_module(tmp_path):
    import json
    core = tmp_path / 'src' / 'core'  # the Mojo import root (2026-12-09)
    core.mkdir(parents=True)
    (core / 'six_lane_experiment_guards.mojo').write_text(module([]))
    (core / 'experiment_guards_trees.mojo').write_text(module([], 'TREES_GUARDS_OK'))
    (tmp_path / 'src' / 'capi' / 'split').mkdir(parents=True)
    (tmp_path / 'tools' / 'ops').mkdir(parents=True)
    (tmp_path / 'tools' / 'ops' / 'capi_units.json').write_text(json.dumps(
        {'units': [{'unit': 'trees', 'root': 'capi/split/unit_trees.mojo'}]}))
    shared = ('from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK\n'
              'def f():\n    comptime assert SIX_LANE_CONFIGURATION_OK, "x"\n')
    trees = ('from core.experiment_guards_trees import TREES_GUARDS_OK\n'
             'def g():\n    comptime assert TREES_GUARDS_OK, "x"\n')
    (tmp_path / 'src' / 'capi' / 'mojolearn_core_capi.mojo').write_text(shared)
    (tmp_path / 'src' / 'capi' / 'split' / 'unit_trees.mojo').write_text(shared)
    problems = eg.root_problems(tmp_path)
    assert any('TREES_GUARDS_OK' in p for p in problems)          # the C root misses the family module
    assert any('asserts no family guard' in p for p in problems)   # the unit asserts only the shared one
    assert any('asserted by no split unit' in p for p in problems)
    (tmp_path / 'src' / 'capi' / 'mojolearn_core_capi.mojo').write_text(shared + trees)
    (tmp_path / 'src' / 'capi' / 'split' / 'unit_trees.mojo').write_text(shared + trees)
    assert eg.root_problems(tmp_path) == []
    # lane w1185 (audit w1185a): the C root may assert the families through core/guards_gathered.mojo, whose single form
    # imports each family's constant and names it; a family that file leaves out is still a problem
    through = ('from core.guards_gathered import FAMILY_GUARDS_OK\n'
               'def g():\n    comptime assert FAMILY_GUARDS_OK, "x"\n')
    (tmp_path / 'src' / 'capi' / 'mojolearn_core_capi.mojo').write_text(shared + through)
    assert any('TREES_GUARDS_OK' in p for p in eg.root_problems(tmp_path))  # no such file yet
    (core / 'guards_gathered.mojo').write_text('comptime FAMILY_GUARDS_OK = (True)\n')
    assert any('TREES_GUARDS_OK' in p for p in eg.root_problems(tmp_path))  # it names no family
    (core / 'guards_gathered.mojo').write_text(
        'from core.experiment_guards_trees import TREES_GUARDS_OK\ncomptime FAMILY_GUARDS_OK = (TREES_GUARDS_OK)\n')
    assert eg.root_problems(tmp_path) == []
