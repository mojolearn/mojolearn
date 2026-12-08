# SPDX-License-Identifier: Apache-2.0
"""The registration reader must retain every supported native door."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mojo_registrations import registered_functions, sole_registration

# The lane_select and verify_coverage_audit checks that were here went with those tools (deleted; at 838ad63a2e).


@pytest.mark.parametrize('statement', [
    'module.def_function[local_alias]("exported_name")',
    'module.def_py_function[local_alias]("exported_name")',
    'module.def_py_c_function[local_alias]("exported_name")',
    'module.def_py_c_function(local_alias, "exported_name")',
    "module.def_py_c_function(\n local_alias,\n 'exported_name'\n)",
])
def test_all_supported_doors_keep_explicit_export_and_local_alias(statement):
    expected = {'exported_name': ('local_alias', [])}
    assert registered_functions(statement) == expected
    assert sole_registration(statement).name == 'exported_name'


@pytest.mark.parametrize('statement', [
    'module.def_function[local_alias[DevExec, True]]("name")',
    'module.def_py_function[local_alias[DevExec, True]]("name")',
    'module.def_py_c_function[local_alias[DevExec, True]]("name")',
    'module.def_py_c_function(local_alias[DevExec, True], "name")',
])
def test_generic_executor_dependencies_are_retained(statement):
    assert registered_functions(statement) == {'name': ('local_alias', ['DevExec', 'True'])}


def test_comments_docstrings_and_example_strings_are_not_exports():
    text = '''
# module.def_py_c_function(fake, "comment")
"""module.def_py_c_function(fake, "docstring")"""
var example = 'module.def_py_c_function(fake, "string")'
module.def_py_c_function(real, "actual") # module.def_function[no]("tail")
'''
    assert registered_functions(text) == {'actual': ('real', [])}


@pytest.mark.parametrize('statement', [
    'module.def_py_c_function(entry, "name"); perform_work()',
    'var ignored = module.def_py_c_function(entry, "name")',
    'module.def_py_c_function(entry, "name", extra_option)',
])
def test_additive_detection_refuses_other_changed_work(statement):
    assert sole_registration(statement) is None
