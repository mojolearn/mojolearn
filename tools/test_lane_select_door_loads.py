#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What a lane LOADS through a module it reaches only for one name (lane select-jump-1, 2026-11-28).

1. `_feature_names.names_rule` (every transformer's `get_feature_names_out`, 56 classes, among them KMeans,
   Nystroem, MinMaxScaler and the feature-selection module) connects at its first call through
   `_classical_owner`, which imported `_native_classical_bridge` as a MODULE OBJECT. That bridge reads
   `sys.modules` and `vars(...)`, so the walk read it WHOLE (`_module_region_members` refuses to narrow such
   a module), and the whole bridge holds the linear estimators' and TSQR loads (`_connect_tables`,
   `connect_host`): ~150 lanes that run no linear model and no PCA were charged the linear and decomp
   families. `connect_neutral`, the one function `_classical_owner` runs, loads neither.
2. Scrublet's public name is read through `_expansion_prep._EXPORTS` -> `_prep_scrublet`
   (`_lazy_exports`), and that module's `_scrublet_tables` loads `_mojolearn_decomp` by `connect_bindings`
   (`door_region_loads`): read now, so the lane keeps the decomp family it really loads.
3. That reading also read `_linalg_impl._connect_native_linalg`'s import-time
   `connect_bindings(_MODULE_NAME, "_mojolearn_x_decomp")` (lane select-jump-2): every module that imports
   `_linalg_impl` for the GEMM or the low-bit codecs (`lowbit.py`, `_mlp_impl.py`, `models/safetensors.py`:
   every neural, sequence and training lane, and the function lanes whose helpers name `train_to_device`)
   really loaded the two decomposition images and was charged the decomp family, 297 lanes. The kit is now
   connected by `linalg.py`, the package's only path to `qr`, `eigh`, `svdvals` and `svd`.

Fast: real files are parsed and one synthetic text is seeded; nothing here derives the lane map.

    python3 -m pytest tools/test_lane_select_door_loads.py -q
"""
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_select as ls                                        # noqa: E402

BRIDGE = os.path.join(ls.PKG, "_native_classical_bridge.py")
OWNER = os.path.join(ls.PKG, "_classical_owner.py")
FEATURE_NAMES = os.path.join(ls.PKG, "_feature_names.py")
EXPANSION_PREP = os.path.join(ls.PKG, "_expansion_prep.py")
PREP_SCRUBLET = os.path.join(ls.PKG, "_prep_scrublet.py")
TABLES = os.path.join(ls.PKG, "_scrublet_tables.py")
DECOMP = "_mojolearn_decomp"
#: The bindings of the linear and decomp families the whole bridge loads by a literal.
LINEAR_DECOMP = {"_mojolearn_estimators", "_mojolearn_x_linear", "_mojolearn_x_decomp"}
SYNTHETIC = os.path.join(ls.PKG, "_synthetic_door_loads.py")


def _sinks():
    return ls.enumerator_files() | ls._reexport_registries()


def test_the_classical_owner_enters_the_bridge_for_connect_neutral_only():
    sinks = _sinks()
    assert BRIDGE in sinks, "the bridge is no longer a registry; this case no longer exercises the sink rule"
    # why a module-object import of it was read whole
    assert ls._module_has_dynamic_members(BRIDGE)
    entered = {}
    closure = ls._region_closure([FEATURE_NAMES], sinks, entered=entered)
    assert OWNER in closure and BRIDGE in closure, sorted(closure)[:20]
    names = entered[BRIDGE]
    assert names is not None, "the bridge is entered whole again (a module-object import of it?)"
    assert "connect_neutral" in names, names
    loads = set(ls.sink_region_loads(BRIDGE, names)[0])
    assert not loads & LINEAR_DECOMP, sorted(loads & LINEAR_DECOMP)
    # THE ARM THAT MUST FAIL: entered whole (what `from . import _native_classical_bridge` gave), the bridge
    # loads the linear and decomp bindings.
    assert LINEAR_DECOMP <= set(ls.sink_region_loads(BRIDGE, None)[0])


def test_scrublet_is_bound_from_the_module_its_lazy_door_imports_for_it():
    assert ls._lazy_exports(EXPANSION_PREP).get("Scrublet") == "_prep_scrublet"
    # a name the door maps to its defining module resolves as before
    assert ls._lazy_exports(EXPANSION_PREP).get("MaxAbsScaler") == "_prep_maxabs"
    bound = ls._public_rebindings(ls._python_files())
    assert EXPANSION_PREP in bound["Scrublet"], bound.get("Scrublet")
    # THE ARM THAT FAILS ON THE OLD CODE: only the door was a binding of the name.
    assert PREP_SCRUBLET in bound["Scrublet"], bound.get("Scrublet")
    assert PREP_SCRUBLET in ls._python_symbols(ls._python_files())["Scrublet"]


def test_a_file_without_the_lazy_shape_has_no_table():
    assert ls._lazy_exports(OWNER) == {}
    assert ls._lazy_exports(FEATURE_NAMES) == {}


def test_a_doors_connect_bindings_literal_is_a_load():
    sinks = _sinks()
    assert TABLES not in sinks and PREP_SCRUBLET not in sinks, "a registry now; this case no longer exercises doors"
    # THE OLD READING: a door's syntax does not read `connect_bindings`.
    assert DECOMP not in ls.resolved_bindings({TABLES})
    assert DECOMP in ls.door_region_loads(TABLES, None)
    doors_entered = {}
    files = ls._region_closure([PREP_SCRUBLET], sinks, doors_entered=doors_entered)
    assert TABLES in files and TABLES in doors_entered, sorted(doors_entered)
    assert DECOMP in ls.door_region_loads(TABLES, doors_entered[TABLES])


LOWBIT = os.path.join(ls.PKG, "lowbit.py")
LINALG_IMPL = os.path.join(ls.PKG, "_linalg_impl.py")
LINALG_PUBLIC = os.path.join(ls.PKG, "linalg.py")
X_DECOMP = "_mojolearn_x_decomp"


def test_the_gemm_and_codec_users_of_linalg_load_no_decomposition_kit():
    sinks = _sinks()
    assert LINALG_IMPL not in sinks and LINALG_PUBLIC not in sinks, "a registry now; this case no longer exercises doors"
    doors_entered = {}
    files = ls._region_closure([LOWBIT], sinks, doors_entered=doors_entered)
    assert LINALG_IMPL in files and LINALG_IMPL in doors_entered, sorted(doors_entered)[:20]
    # THE ARM THAT FAILS ON THE OLD CODE (efbd23e211): `_linalg_impl`'s import connected the kit, so every
    # lane reaching it for `matmul` or the codecs loaded `_mojolearn_x_decomp`.
    assert X_DECOMP not in ls.door_region_loads(LINALG_IMPL, doors_entered[LINALG_IMPL])
    assert X_DECOMP not in ls.door_region_loads(LINALG_IMPL, None)
    assert LINALG_PUBLIC not in files, "the low-bit door reaches the public linalg module; the cut does not hold"


def test_the_public_decompositions_keep_their_kit():
    # NEVER UNDER-SELECT: a lane calling `ml.linalg.qr` reaches `linalg.py` (`ml.linalg`, the module
    # object), whose import connects the kit the four decompositions run on.
    assert X_DECOMP in ls.door_region_loads(LINALG_PUBLIC, None)
    assert X_DECOMP in ls.door_region_loads(LINALG_PUBLIC, {"qr"})
    assert LINALG_PUBLIC in ls._python_symbols(ls._python_files())["linalg"]


class _Seeded:
    """Seed one synthetic package file into the selector's caches."""

    def __init__(self, text):
        self.text = textwrap.dedent(text)

    def _clear(self):
        ls._parse.cache.pop(SYNTHETIC, None)
        for cache in (ls._REGIONS, ls._DOOR_LOADS):
            for key in [k for k in cache if k[0] == SYNTHETIC]:
                del cache[key]

    def __enter__(self):
        ls._read.cache[SYNTHETIC] = self.text
        self._clear()
        return self

    def __exit__(self, *exc):
        ls._read.cache.pop(SYNTHETIC, None)
        self._clear()
        return False


DOOR = f"""
    from . import _native_family_bridge

    def later():
        _native_family_bridge.connect_bindings("{DECOMP}")

    def other():
        return 1
"""


def test_a_connect_in_a_function_the_lane_does_not_run_loads_nothing():
    with _Seeded(DOOR):
        assert ls.door_region_loads(SYNTHETIC, {"other"}) == frozenset()
        assert ls.door_region_loads(SYNTHETIC, {"later"}) == {DECOMP}


def test_a_variable_argument_is_not_a_load():
    with _Seeded("""
        from . import _native_family_bridge
        _NAMES = ("_mojolearn_decomp",)
        _native_family_bridge.connect_bindings(*_NAMES)
    """):
        assert ls.door_region_loads(SYNTHETIC, None) == frozenset()


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)
