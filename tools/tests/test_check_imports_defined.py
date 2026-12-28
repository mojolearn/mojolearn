"""names_of of tools/ops/check_imports_defined.py: what a module is taken to define or import."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ops'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import check_imports_defined as cid  # noqa: E402


def test_an_import_list_is_read_past_a_parenthesis_in_its_opening_comment():
    text = "from a.b import (  # moved to that leaf whole (lane x); imported back\n    N,\n    M,  # a note, with a comma\n)\n"
    names = cid.names_of(text)
    assert 'N' in names and 'M' in names


def test_a_plain_import_list_still_gives_its_names_and_aliases():
    names = cid.names_of("from a.b import (\n    N,\n    P as Q,\n)\nfrom c import R\n")
    assert {'N', 'Q', 'R'} <= names
