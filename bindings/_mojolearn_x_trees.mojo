# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The trees expansion lane's binding (algorithm expansion
lane 7): the ensemble glue of `xtrees/ops.mojo`, registered by
`providers/python/xtrees_api_pyapi.mojo::register`. The trees themselves are fitted through the
existing `_mojolearn_rf` / `_mojolearn_gbdt` entry points."""
from core.experiment_guards_trees import TREES_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from checks.vendor import COMPILED_VENDOR
from xtrees.glue_runs import publish_x_trees_glue, x_trees_glue_vendor, x_trees_glue_unkeyed_address
# The DART entry and the DART member entry moved to bindings/_mojolearn_dart.mojo
# (lane binding-split-e-1, 2026-11-28), with their two publication lines.
from core.ensemble_member import ensemble_member_publish_image
from providers.python.xtrees_api_pyapi_door import register, tree_shap_cache_values_args
from xtrees import tree_import_device as import_dev
from xtrees import tree_import_shap_device as import_shap_dev
from bindings.x_trees_import_args_unpack import ImportPredictArgs, import_load_args


# F13 measurement audit lives in the binding used by public TreeExplainer.
# The original recipe compiled the separate trees binding, so its counter
# could never observe the public x_trees execution.

# TOMBSTONE (wave 6 lane L3e): TreeExplainer's by-name exports of this binding (x_trees_tree_shap_prepare,
# x_trees_tree_shap_prepare_retain, x_trees_tree_shap, x_trees_tree_shap_cache_values / _interactions / _release,
# x_trees_tree_shap_interactions, x_trees_import_shap_prepare / _values / _interactions / _release /
# _release_model) deleted: their bodies are the x_trees glue runs (xtrees/glue_runs.mojo XT_TREE_SHAP_* /
# XT_IMPORT_SHAP_*), which bindings/trees_explainer_native_door.mojo calls typed. Code recoverable at this commit's
# parent.


def tree_import_shap_contribs_binding(handle: PythonObject, x: PythonObject, dst: PythonObject,
                                      params: PythonObject, inter: PythonObject) raises -> PythonObject:
    """ImportedTreeModel.predict(pred_contribs / pred_contrib / pred_interactions) (lane api-gaps-tab): dst Float32
    in the model's own layout, n x k x (d + 1) [x (d + 1)]."""
    var a = tree_shap_cache_values_args(params)
    import_shap_dev.import_shap_contribs(Int(py=handle), Int(py=x), Int(py=dst), a[0], a[1], a[2], Bool(py=inter))
    return PythonObject(a[0])


# Lane gbdt-import-1 (2026-11-29): imported XGBoost / LightGBM models
# (xtrees/tree_import*.mojo), called only by bindings/trees_import_door.mojo.
def tree_import_load_binding(source: PythonObject, is_path: PythonObject, format: PythonObject,
                             meta: PythonObject) raises -> PythonObject:
    var a = import_load_args(source, is_path, format)
    return PythonObject(import_dev.import_load(a[0], a[1], a[2], Int(py=meta)))


def tree_import_objective_binding(handle: PythonObject) raises -> PythonObject:
    return PythonObject(import_dev.import_objective(Int(py=handle)))


# lane gbdt-gaps-1: the feature names the model file stores, as a list of str (empty when none)
def tree_import_feature_names_binding(handle: PythonObject) raises -> PythonObject:
    var names = import_dev.import_feature_names(Int(py=handle))
    var out = Python.list()
    for i in range(len(names)):  # small-loop(feature names: PACK, once per load)
        _ = out.append(PythonObject(names[i]))
    return out


def tree_import_predict_binding(handle: PythonObject, x: PythonObject, dst: PythonObject, params: PythonObject,
                                missing: PythonObject) raises -> PythonObject:
    var a = ImportPredictArgs(params, missing)
    import_dev.import_predict(Int(py=handle), Int(py=x), Int(py=dst), a.n, a.d, a.kind, a.t0, a.t1, a.missing,
                              a.missing_set)
    return PythonObject(a.n)


def tree_import_release_binding(handle: PythonObject) raises -> PythonObject:
    import_dev.import_release(Int(py=handle))
    return PythonObject(0)


def x_trees_glue_unkeyed_binding() raises -> PythonObject:
    """0 on a build whose vendor word keys the trees table; on a build with no vendor word the address of this
    image's image-lifetime glue entry (xtrees/glue_runs.mojo `XTreesGlueUnkeyed`), which the bridge reads ONCE at
    import into `x_trees_glue_unkeyed_key` (wave 6 lane L3e: TreeExplainer on such a build)."""
    return PythonObject(x_trees_glue_unkeyed_address(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_trees.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_trees() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_trees")
        register(m)
        # Native publication of the same glue runs (core/trees_entry_table.mojo);
        # the Python entries above remain for the unconverted Python callers
        # (python/mojolearn/_expansion_trees.py) and the boundary tests.
        publish_x_trees_glue(COMPILED_VENDOR)
        m.def_function[x_trees_glue_unkeyed_binding]("x_trees_glue_unkeyed")
        # lane gbdt-import-1: imported tree models
        m.def_function[tree_import_load_binding]("x_trees_import_load")
        m.def_function[tree_import_objective_binding]("x_trees_import_objective")
        m.def_function[tree_import_predict_binding]("x_trees_import_predict")
        m.def_function[tree_import_release_binding]("x_trees_import_release")
        m.def_function[tree_import_feature_names_binding]("x_trees_import_feature_names")
        m.def_function[tree_import_shap_contribs_binding]("x_trees_import_shap_contribs")  # lane api-gaps-tab
        m.def_function[entry_numeric_mode]("x_trees_numeric_mode")
        m.def_function[entry_vendor]("x_trees_vendor")
        # The DART entry and the DART member entry: bindings/_mojolearn_dart.mojo.
        # The META member kind (Voting / Stacking as members), lane mf-meta3.
        ensemble_member_publish_image(x_trees_glue_vendor(COMPILED_VENDOR))
        # TOMBSTONE: x_trees_dart_idn (dead native entry: a capability probe nothing reads; the DART owner probes x_trees_dart_open) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_trees: ", e))
