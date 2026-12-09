"""Ownership source contract for ArrayMetadata's native replacement methods (core/array_metadata.mojo).

The door-side pin and its native probe (tests/array_metadata_owner_probe_pyapi.mojo) went with the old package's
doors; the typed view's own replacement contract stays checked here.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _method(source, name):
    return source.split('    def '+name+'(', 1)[1].split('\n    def ', 1)[0].split('\n\ndef ', 1)[0]


def test_replacement_updates_the_view_only():
    # Since c7893b3b8d the typed view (core/array_metadata.mojo) holds no Python storage. A replacement updates
    # the view, never an owner.
    view = (ROOT/'src/core/array_metadata.mojo').read_text()
    assert 'PythonObject' not in view.split('struct ArrayMetadata', 1)[1]
    for name in ('replace_f32', 'replace_f64'):
        body = _method(view, name)
        assert 'self.keep' not in body and 'self.owner' not in body
        assert 'self.copied = True' in body
        assert 'self.owned_writable = True' in body
