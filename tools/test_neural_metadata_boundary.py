# SPDX-License-Identifier: Apache-2.0
"""Non-building checks for the native dependency audit of the neural execution closures.

The checks of the old package's neural doors (sequential, autograd program, xseq) and the dated 2026-10-27 door
inventory went with those doors.
"""
import pytest

from check_neural_native_boundary import audit, imports


def test_native_execution_closures_have_no_provider_dependencies():
    result = audit()
    assert result['passed'], result['failures']
    assert len(result['source_modules']) >= len(result['roots'])


@pytest.mark.parametrize('dependency', ['std.python', 'bindings.py_balanced',
                                       'bindings.autograd_program_arrays_pyapi_door', 'adapters.torch',
                                       'providers.python.buffers'])
def test_transitive_provider_dependency_is_rejected(tmp_path, dependency):
    (tmp_path / 'core').mkdir()
    (tmp_path / 'core/entry.mojo').write_text('from core.inner import run\n')
    (tmp_path / 'core/inner.mojo').write_text(f'from {dependency} import boundary\n')
    result = audit(tmp_path, ('core.entry',))
    assert not result['passed']
    assert result['failures'][0]['chain'] == ['core.entry', 'core.inner', dependency]


@pytest.mark.parametrize('dependency, passed', [('core.unicode_printable_generated', True),
                                                ('tokenizer.impl.unicode_table_generated', True),
                                                ('core.split_hooks_unit_meta', True),
                                                ('core.no_such_module', False)])
def test_a_build_written_module_absent_from_the_checkout_is_not_unresolved(tmp_path, dependency, passed):
    # job 0104: core.py_str_repr -> core.unicode_printable_generated (written by the build, gitignored) failed the audit
    (tmp_path / 'core').mkdir()
    (tmp_path / 'core/entry.mojo').write_text(f'from {dependency} import table\n')
    result = audit(tmp_path, ('core.entry',))
    assert result['passed'] is passed
    if not passed:
        assert result['failures'] == [{'chain': ['core.entry', dependency], 'reason': 'unresolved repository dependency'}]


def test_a_present_build_written_module_is_audited_like_any_source(tmp_path):
    (tmp_path / 'core').mkdir()
    (tmp_path / 'core/entry.mojo').write_text('from core.unicode_printable_generated import table\n')
    (tmp_path / 'core/unicode_printable_generated.mojo').write_text('from std.python import Python\n')
    result = audit(tmp_path, ('core.entry',))
    assert result['failures'][0]['reason'] == 'provider or CPython dependency'


def test_dependency_parser_ignores_comments_and_documentation():
    assert imports('''# from std.python import Python
"""from bindings.py_balanced import py_call"""
from core.cast_in import (
    CastIn,
)
''') == ['core.cast_in']
