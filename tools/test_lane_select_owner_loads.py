"""A lane is charged with the runtime owners its imports load (lane host-owner-load-1, 2026-11-28).

tools/lane_select.py `late_alias_owners`, `owner_evidence`, `lane_unloaded_owners` and the `unloaded` argument of
`device_loaded_bindings`. Static: the package source is parsed, nothing is imported from it and nothing is loaded.

    python3 -m pytest tools/test_lane_select_owner_loads.py -q
"""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_select as ls                                        # noqa: E402

PKG = os.path.join("bindings", "mojolearn")
DOORS = {"_mojolearn_runtime_trees_host", "_mojolearn_runtime_composition_host", "_mojolearn_runtime_family_host",
         "_mojolearn_runtime_cluster_host", "_mojolearn_runtime_metrics_host", "_mojolearn_runtime_linalg_host",
         "_mojolearn_runtime_parallel_host"}
FAMILY = {"_mojolearn_runtime_prep_host", "_mojolearn_runtime_decomp_host", "_mojolearn_runtime_linear_host",
          "_mojolearn_runtime_catalog_host", "_mojolearn_runtime_xseq_host", "_mojolearn_runtime_byte_trainer_host",
          "_mojolearn_runtime_neural_host"}


class Manifest:
    HOST_IMPORT_ALIASES = {"_mojolearn_tok_host": [
        dict(binding="_mojolearn_core_owner", functions=("core_call",), types=("_CoreType",)),
        dict(binding="_mojolearn_late_owner", functions=("late_call", "other_late_call"), types=()),
        dict(binding="_mojolearn_idle_owner", functions=("idle_call",), types=()),
    ]}
    HOST_IMPORT_ALIASES_AT_LOAD = {"_mojolearn_tok_host": ("_mojolearn_core_owner",)}


class OldManifest:
    HOST_IMPORT_ALIASES = Manifest.HOST_IMPORT_ALIASES


def _files(monkeypatch, **sources):
    trees = {name: ast.parse(text) for name, text in sources.items()}
    monkeypatch.setattr(ls, "_parse", lambda rel: trees.get(rel))
    return sorted(sources)


def test_the_manifest_names_one_owner_at_load_and_fourteen_late():
    late = ls.late_alias_owners()
    assert set(late) == DOORS | FAMILY
    assert "_mojolearn_runtime_classical_host" not in late
    assert "pca_native_call" in late["_mojolearn_runtime_decomp_host"]


def test_a_manifest_without_the_split_has_no_late_owner_and_every_lane_keeps_every_owner(monkeypatch):
    assert ls.late_alias_owners(OldManifest()) == {}
    files = _files(monkeypatch, **{"a.py": "x = 1\n"})
    assert ls.lane_unloaded_owners(files, OldManifest()) == frozenset()


def test_evidence_is_a_literal_connect_or_a_named_entry(monkeypatch):
    hs = Manifest()
    late = ls.late_alias_owners(hs)
    files = _files(monkeypatch, **{
        "connects.py": "from x import connect_owners\nconnect_owners('_mojolearn_late_owner')\n",
        "alias.py": "from x import connect_owners as _connect_owners\n_connect_owners('_mojolearn_idle_owner')\n",
        "reads.py": "entry = module.late_call\n",
        "table.py": "DOORS = (('key', 'other_late_call'),)\n",
        "prose.py": "'''mentions late_call and _mojolearn_late_owner in a docstring'''\n# late_call\nx = core.core_call\n",
        "opaque.py": "from x import connect_owners\nconnect_owners(*names)\n",
    })
    assert files
    assert ls.owner_evidence("connects.py", late) == {"_mojolearn_late_owner"}
    assert ls.owner_evidence("alias.py", late) == {"_mojolearn_idle_owner"}
    assert ls.owner_evidence("reads.py", late) == {"_mojolearn_late_owner"}
    assert ls.owner_evidence("table.py", late) == {"_mojolearn_late_owner"}
    assert ls.owner_evidence("prose.py", late) == frozenset()
    assert ls.owner_evidence("opaque.py", late) is None
    assert ls.owner_evidence("absent.py", late) is None


def test_a_lane_drops_only_the_owners_none_of_its_files_gives_evidence_of(monkeypatch):
    hs = Manifest()
    _files(monkeypatch, **{
        "reads.py": "entry = module.late_call\n",
        "plain.py": "x = 1\n",
        "opaque.py": "connect_owners(name)\n",
    })
    assert ls.lane_unloaded_owners(["plain.py"], hs) == {"_mojolearn_late_owner", "_mojolearn_idle_owner"}
    assert ls.lane_unloaded_owners(["plain.py", "reads.py"], hs) == {"_mojolearn_idle_owner"}
    # not resolved statically: the safe side is every owner
    assert ls.lane_unloaded_owners(["plain.py", "opaque.py"], hs) == frozenset()
    assert ls.lane_unloaded_owners(["plain.py", "absent.py"], hs) == frozenset()
    # the owner connected at the shared host owner's load is never dropped
    assert "_mojolearn_core_owner" not in ls.lane_unloaded_owners(["plain.py"], hs)


def test_the_connector_and_the_manifest_are_not_evidence(monkeypatch):
    hs = Manifest()
    _files(monkeypatch, **{
        ls.OWNER_CONNECTOR: "def connect_owners(*owners):\n    pass\ndef connect_all():\n    connect_owners(*every)\n",
        ls.OWNER_MANIFEST: "T = {'x': ('late_call', 'idle_call')}\n",
    })
    assert ls.lane_unloaded_owners([ls.OWNER_CONNECTOR, ls.OWNER_MANIFEST], hs) == {
        "_mojolearn_late_owner", "_mojolearn_idle_owner"}


def test_device_loaded_bindings_leaves_out_the_owners_a_lane_does_not_load():
    hs = Manifest()
    every = ls.device_loaded_bindings({"_mojolearn_tok_host"}, hs)
    assert every == {"_mojolearn_tok_host", "_mojolearn_core_owner", "_mojolearn_late_owner", "_mojolearn_idle_owner"}
    got = ls.device_loaded_bindings({"_mojolearn_tok_host"}, hs, frozenset({"_mojolearn_idle_owner"}))
    assert got == every - {"_mojolearn_idle_owner"}


def test_host_routes_is_unchanged_for_its_other_readers():
    # tools/algos_lane_check.py and tools/lane_map_import_graph.py read it to decide what a box builds: every owner.
    routes = ls.host_routes(Manifest())
    assert routes["_mojolearn_tok_host"] == {"_mojolearn_core_owner", "_mojolearn_late_owner", "_mojolearn_idle_owner"}


def test_the_package_files_give_the_evidence_the_runtime_rule_states():
    late = ls.late_alias_owners()
    assert ls.owner_evidence(os.path.join(PKG, "_native_classical_bridge.py"), late) == DOORS
    assert "_mojolearn_runtime_decomp_host" in ls.owner_evidence(os.path.join(PKG, "_native_pca_bridge.py"), late)
    assert "_mojolearn_runtime_linear_host" in ls.owner_evidence(os.path.join(PKG, "_native_qn_bridge.py"), late)
    assert "_mojolearn_runtime_neural_host" in ls.owner_evidence(os.path.join(PKG, "models", "causal_lm.py"), late)
    assert ls.owner_evidence(os.path.join(PKG, "tokenizer.py"), late) == frozenset()
    assert ls.owner_evidence(os.path.join(PKG, "_array.py"), late) == frozenset()


def test_a_family_dependency_is_an_import_of_the_key_module(monkeypatch):
    # `_families.DEPENDS`: the connection pass imports each value when the key module is loaded
    # (`importlib.import_module(_PKG + "." + need)`, which the walk cannot resolve), so the key module's
    # importers reach the value modules whole (lane hub-reach-1, 2026-11-28).
    key, need, other = (os.path.join(PKG, name + ".py") for name in ("_fam_key", "_fam_need", "_fam_other"))
    files = _files(monkeypatch, **{
        ls.FAMILIES_FILE: "DEPENDS = {'_fam_key': ('_fam_need',)}\n",
        key: "x = 1\n", need: "def f():\n    return 2\n", other: "z = 3\n"})
    monkeypatch.setattr(ls, "_python_files", lambda: files)
    monkeypatch.setattr(ls, "_REGION_EDGES", {})
    monkeypatch.setattr(ls, "_DEPENDS_TABLE", {})
    assert ls._region_import_edges(key, None) == {need: None}
    assert ls._region_import_edges(key, frozenset({"x"})) == {need: None}   # whatever region is asked
    assert need in ls._python_imports(key)
    assert ls._region_import_edges(other, None) == {}
    assert need not in ls._python_imports(other)
    # a table that is not a literal of string tuples adds nothing
    files = _files(monkeypatch, **{ls.FAMILIES_FILE: "DEPENDS = make()\n", key: "x = 1\n", need: "y = 2\n"})
    monkeypatch.setattr(ls, "_REGION_EDGES", {})
    monkeypatch.setattr(ls, "_DEPENDS_TABLE", {})
    assert ls._region_import_edges(key, None) == {}


def test_the_package_families_table_is_read():
    # the real table: the CV and tree doors reach model selection, and model selection the metrics door
    assert os.path.join(PKG, "model_selection.py") in ls._python_imports(os.path.join(PKG, "_expansion_linear.py"))
    assert os.path.join(PKG, "_expansion_metrics.py") in ls._python_imports(os.path.join(PKG, "model_selection.py"))


def test_import_mojolearn_alone_gives_evidence_of_the_door_owners_at_most():
    # `tokenizer.py` imports `_numpy_free_context` from `_native_classical_bridge.py`, which also holds the door
    # table, so the whole-file evidence of the import-time closure may name the seven doors (the safe side), and
    # must name no family owner: `import mojolearn` imports no family's glue.
    closure = [rel for rel in ls.package_import_time_closure() if rel.endswith(".py")]
    unloaded = ls.lane_unloaded_owners(closure)
    assert FAMILY <= unloaded, sorted(FAMILY - unloaded)


METRICS, COMPOSITION = "_mojolearn_runtime_metrics_host", "_mojolearn_runtime_composition_host"


def test_the_score_tables_and_the_saved_model_context_connect_no_door():
    # Lane hub-reach-2 (2026-11-28): every estimator family's pass imports the score tables
    # (`_metrics_common.py`) and `digest_` / reset-params read the saved-model context
    # (`_native_archive_context.py`); neither connects a door. The metric functions' door is
    # `_metrics_door.py`'s, the composition door `_native_archive_bridge.py`'s.
    late = ls.late_alias_owners()
    def evidence(name):
        found = ls.owner_evidence(os.path.join(PKG, name), late)
        assert found is not None, name
        return found
    assert METRICS not in evidence("_metrics_common.py")
    assert METRICS in evidence("_metrics_door.py")
    assert COMPOSITION not in evidence("_native_archive_context.py")
    assert COMPOSITION in evidence("_native_archive_bridge.py")


def test_import_mojolearn_alone_loads_neither_the_metrics_nor_the_composition_owner():
    # Lane hub-reach-2: `import mojolearn` and the estimator hub's pass connect the metrics tables and the
    # saved-model context only; the metrics and composition owners are charged to the lanes whose imports
    # connect their doors (a metric function, model selection, a save/load module, a composition estimator).
    closure = [rel for rel in ls.package_import_time_closure() if rel.endswith(".py")]
    unloaded = ls.lane_unloaded_owners(closure)
    assert {METRICS, COMPOSITION} <= unloaded, sorted({METRICS, COMPOSITION} - unloaded)
