# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding of the trees expansion lane (`x_trees` family).

HOST ONLY: no DeviceContext, no kernel. It exports the GPU binding's names
(`providers/python/xtrees_api_pyapi.mojo::register`, called here as the GPU binding calls it)
plus `x_trees_numeric_mode` (1) and `x_trees_vendor` ("cpu"), and the four
host read-backs `x_trees_host_{numeric_mode,vendor,column,sabotage}`, so
`_expansion_trees.py` runs unchanged on a CPU-only install through
`_backend._HOST_MODULES`."""
from core.experiment_guards_trees import TREES_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from xtrees.glue_runs import publish_x_trees_glue
# The DART entry and the DART member entry moved to bindings/_mojolearn_dart_host.mojo
# (lane binding-split-e-1, 2026-11-28), with their two publication lines.
from core.ensemble_member import ensemble_member_publish_image
from providers.python.xtrees_api_pyapi_door import register, tree_shap_cache_values_args
from xtrees.ops import XTREES_HOST_SABOTAGE
from xtrees import tree_import_host as import_cpu
from xtrees import tree_import_shap_host as import_shap_cpu
from bindings.x_trees_import_args_unpack import ImportPredictArgs, import_load_args

# TOMBSTONE (wave 6 lane L3e): TreeExplainer's by-name exports of this binding (x_trees_tree_shap_prepare,
# x_trees_tree_shap, x_trees_tree_shap_cache_create / _values / _interactions / _release,
# x_trees_tree_shap_interactions, x_trees_import_shap_prepare / _values / _interactions / _release /
# _release_model) deleted: their bodies are the x_trees glue runs (xtrees/glue_runs.mojo XT_TREE_SHAP_* /
# XT_IMPORT_SHAP_*), which bindings/trees_explainer_native_door.mojo calls typed. Code recoverable at this commit's
# parent.


def tree_import_shap_contribs_binding(handle: PythonObject, x: PythonObject, dst: PythonObject,
                                      params: PythonObject, inter: PythonObject) raises -> PythonObject:
    """ImportedTreeModel.predict(pred_contribs / pred_contrib / pred_interactions) (lane api-gaps-tab): dst Float32
    in the model's own layout, n x k x (d + 1) [x (d + 1)]."""
    var a = tree_shap_cache_values_args(params)
    import_shap_cpu.import_shap_contribs(Int(py=handle), Int(py=x), Int(py=dst), a[0], a[1], a[2], Bool(py=inter))
    return PythonObject(a[0])


# Lane gbdt-import-1 (2026-11-29): imported XGBoost / LightGBM models
# (xtrees/tree_import*.mojo), called only by bindings/trees_import_door.mojo.
def tree_import_load_binding(source: PythonObject, is_path: PythonObject, format: PythonObject,
                             meta: PythonObject) raises -> PythonObject:
    var a = import_load_args(source, is_path, format)
    return PythonObject(import_cpu.import_load(a[0], a[1], a[2], Int(py=meta)))


def tree_import_objective_binding(handle: PythonObject) raises -> PythonObject:
    return PythonObject(import_cpu.import_objective(Int(py=handle)))


# lane gbdt-gaps-1: the feature names the model file stores, as a list of str (empty when none)
def tree_import_feature_names_binding(handle: PythonObject) raises -> PythonObject:
    var names = import_cpu.import_feature_names(Int(py=handle))
    var out = Python.list()
    for i in range(len(names)):  # small-loop(feature names: PACK, once per load)
        _ = out.append(PythonObject(names[i]))
    return out


def tree_import_predict_binding(handle: PythonObject, x: PythonObject, dst: PythonObject, params: PythonObject,
                                missing: PythonObject) raises -> PythonObject:
    var a = ImportPredictArgs(params, missing)
    import_cpu.import_predict(Int(py=handle), Int(py=x), Int(py=dst), a.n, a.d, a.kind, a.t0, a.t1, a.missing,
                              a.missing_set)
    return PythonObject(a.n)


def tree_import_release_binding(handle: PythonObject) raises -> PythonObject:
    import_cpu.import_release(Int(py=handle))
    return PythonObject(0)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_trees_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_trees_host() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_trees_host")
        m.def_function[entry_numeric_mode]("x_trees_host_numeric_mode")
        m.def_function[entry_host_vendor]("x_trees_host_vendor")
        m.def_function[entry_host_column]("x_trees_host_column")
        m.def_function[entry_flag[XTREES_HOST_SABOTAGE]]("x_trees_host_sabotage")
        m.def_function[entry_numeric_mode]("x_trees_numeric_mode")
        m.def_function[entry_host_vendor]("x_trees_vendor")
        # Every GPU-binding name, from the one registration both bindings call.
        register(m)
        # Native publication of the same glue runs (core/trees_entry_table.mojo);
        # the Python entries above remain for the unconverted Python callers
        # (python/mojolearn/_expansion_trees.py) and the boundary tests.
        publish_x_trees_glue("cpu")
        # lane gbdt-import-1: imported tree models
        m.def_function[tree_import_load_binding]("x_trees_import_load")
        m.def_function[tree_import_objective_binding]("x_trees_import_objective")
        m.def_function[tree_import_predict_binding]("x_trees_import_predict")
        m.def_function[tree_import_release_binding]("x_trees_import_release")
        m.def_function[tree_import_feature_names_binding]("x_trees_import_feature_names")
        m.def_function[tree_import_shap_contribs_binding]("x_trees_import_shap_contribs")  # lane api-gaps-tab
        # The DART entry and the DART member entry: bindings/_mojolearn_dart_host.mojo.
        # The META member kind (Voting / Stacking as members), lane mf-meta3.
        ensemble_member_publish_image(0)
        # TOMBSTONE: x_trees_dart_idn (dead native entry: a capability probe nothing reads; the DART owner probes x_trees_dart_open) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_trees_host: ", e))
