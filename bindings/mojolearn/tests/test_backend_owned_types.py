"""Exact-file module reuse avoids duplicate Mojo type registration."""
import sys
from types import ModuleType

import pytest
from mojolearn import _backend


@pytest.mark.parametrize('case', ['same_binary', 'same_tier_other_binary', 'other_tier'])
def test_mode_set_reuses_only_the_canonical_binary(monkeypatch, tmp_path, case):
    name = '_mojolearn_byte_lm'
    binary = tmp_path / (name + '.so')
    binary.touch()
    canonical = ModuleType('mojolearn.' + name)
    canonical.__file__ = str(binary if case == 'same_binary' else tmp_path / 'other.so')
    alias = 'mojolearn._sets.identical.' + name
    monkeypatch.setitem(sys.modules, canonical.__name__, canonical)
    monkeypatch.delitem(sys.modules, alias, raising=False)
    monkeypatch.setattr(_backend, '_MODULES', (name,))
    monkeypatch.setattr(_backend, '_SETS', {})
    monkeypatch.setattr(_backend, 'tier_dir', lambda _: str(tmp_path))
    # The canonical binding is the selected tier's: identical, except in the
    # case where the process selected fast and identical is the second tier.
    monkeypatch.setattr(_backend, '_SELECTED', 'fast' if case == 'other_tier' else 'identical')
    checked = []
    monkeypatch.setattr(_backend, '_check_vendor', lambda *args: checked.append(args))

    def loader(*args):
        raise RuntimeError('separate binary must initialize')

    monkeypatch.setattr(_backend.importlib.machinery, 'ExtensionFileLoader', loader)
    try:
        result = _backend.load_set('identical')
        if case == 'same_binary':
            assert getattr(result, name) is canonical
            assert sys.modules[alias] is canonical
            assert checked == [(canonical, name, str(binary))]
        elif case == 'same_tier_other_binary':
            # A second binary of the SAME tier shares its type ids: refused
            # by name before PyInit, which would otherwise abort.
            with pytest.raises(ImportError, match="another 'identical' binary"):
                getattr(result, name)
        else:
            # The other tier registers its own (tier-parameterized) type ids:
            # it initializes beside the selected one, never refused.
            with pytest.raises(RuntimeError, match='separate binary must initialize'):
                getattr(result, name)
    finally:
        sys.modules.pop(alias, None)
