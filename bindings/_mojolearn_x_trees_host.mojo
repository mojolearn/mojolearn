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
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from xtrees.glue_runs import publish_x_trees_glue
# The DART entry and the DART member entry moved to bindings/_mojolearn_dart_host.mojo
# (lane binding-split-e-1, 2026-11-28), with their two publication lines.
from core.ensemble_member import ensemble_member_publish_image
from providers.python.xtrees_api_pyapi_door import register, tree_shap_cache_create_args, tree_shap_cache_values_args
from xtrees import shap_host as shap_cpu
from xtrees.shap_host import shap_prepare, tree_shap_values
from xtrees.ops import XTREES_HOST_SABOTAGE
from xtrees import tree_import_host as import_cpu
from xtrees import tree_import_shap_host as import_shap_cpu
from xtrees.shap_host import tree_shap_interactions
from bindings.x_trees_import_args_unpack import ImportPredictArgs, import_load_args


def x_trees_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_trees_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_trees_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "x_trees host: this binding compiles the CPU column only; pass -D MOJOLEARN_COLUMN_CPU"
        " (bindings/build_x_trees_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def x_trees_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the
    gate's negative control: xtrees/ops.mojo `scale_f64` divides by a
    perturbed divisor). The GPU binding never defines it."""
    return PythonObject(XTREES_HOST_SABOTAGE)


def _shap_forest(forest: PythonObject) raises -> List[Int]:
    if len(forest) != 5:
        raise Error("x_trees tree_shap: forest must hold 5 addresses")
    var out = List[Int]()
    for i in range(5):  # small-loop(the five forest address words)
        out.append(Int(py=forest[i]))
    return out^


def _shap_ints(params: PythonObject, n: Int, who: String) raises -> List[Int]:
    if len(params) != n:
        raise Error(who + ": params must hold " + String(n) + " values")
    var out = List[Int]()
    for i in range(n):  # small-loop(params words)
        var v = Int(py=params[i])
        if v < 0:
            raise Error(who + ": negative count")
        out.append(v)
    return out^


def tree_shap_prepare_binding(forest: PythonObject, tscale: PythonObject, bg: PythonObject, cover: PythonObject,
                              ev: PythonObject, meta: PythonObject, params: PythonObject) raises -> PythonObject:
    """The forest = [offsets, colid, quesval, left, leaves]; tscale Float32 per
    tree; bg Float32 nb x d; cover Int32 per node (out); ev Float32 k (the
    init in, the expected value out); meta Int32 3 (out: widest slot count,
    deepest leaf depth, 0); params = [nb, d, n_trees, k, n_nodes]."""
    var p = _shap_ints(params, 5, "x_trees_tree_shap_prepare")
    if p[0] < 1 or p[0] >= (1 << 24) or p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 1:
        raise Error("x_trees_tree_shap_prepare: needs 1 <= background rows < 2^24, features, trees, outputs, nodes")
    shap_prepare(_shap_forest(forest), Int(py=tscale), Int(py=bg), Int(py=cover), Int(py=ev), Int(py=meta),
                 p[0], p[1], p[2], p[3], p[4])
    return PythonObject(p[2])


def tree_shap_binding(forest: PythonObject, tscale: PythonObject, cover: PythonObject, x: PythonObject,
                      phi: PythonObject, params: PythonObject) raises -> PythonObject:
    """Output phi Float32 n x d x k = the TreeSHAP values of x; params = [n, d,
    n_trees, k, n_nodes, slots, width] (slots and width from the prepare's
    meta words through `shap_path_width`)."""
    var p = _shap_ints(params, 7, "x_trees_tree_shap")
    var w = p[6]
    if w != 8 and w != 16 and w != 32 and w != 64 and w != 128 and w != 256:
        raise Error("x_trees_tree_shap: path width must be 8, 16, ..., 256")
    if p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 1:
        raise Error("x_trees_tree_shap: needs features, trees, outputs, nodes")
    if p[0] > 0:
        tree_shap_values(_shap_forest(forest), Int(py=tscale), Int(py=cover), Int(py=x), Int(py=phi), p[0], p[1],
                         p[2], p[3], p[4], p[5], w)
    return PythonObject(p[0])


def tree_shap_cache_create_binding(forest: PythonObject, tscale: PythonObject,
                                   cover: PythonObject, params: PythonObject) raises -> PythonObject:
    var a = tree_shap_cache_create_args(forest, params)
    var addresses = List[Int]()
    for i in range(5):  # small-loop(the five forest address words)
        addresses.append(a[i])
    return PythonObject(shap_cpu.shap_cache_create(addresses, Int(py=tscale), Int(py=cover), a[5], a[6], a[7], a[8]))


def tree_shap_cache_values_binding(handle: PythonObject, x: PythonObject,
                                   phi: PythonObject, params: PythonObject) raises -> PythonObject:
    var a = tree_shap_cache_values_args(params)
    if a[0] > 0:
        shap_cpu.shap_cache_values(Int(py=handle), Int(py=x), Int(py=phi), a[0], a[1], a[2])
    return PythonObject(a[0])


def tree_shap_cache_interactions_binding(handle: PythonObject, x: PythonObject, dst: PythonObject,
                                         params: PythonObject) raises -> PythonObject:
    """The GPU binding's `x_trees_tree_shap_cache_interactions` on the host (smoke2-trees-neighbors,
    2026-11-30): dst Float32 n x d x d x k from the cached forest (xtrees/shap_host.mojo)."""
    var a = tree_shap_cache_values_args(params)
    if a[0] > 0:
        shap_cpu.shap_cache_interactions(Int(py=handle), Int(py=x), Int(py=dst), a[0], a[1], a[2])
    return PythonObject(a[0])


def tree_shap_cache_release_binding(handle: PythonObject) raises -> PythonObject:
    shap_cpu.shap_cache_release(Int(py=handle))
    return PythonObject(0)


# Lane shap-interact-1 (2026-11-29): SHAP interaction values and TreeSHAP over
# imported models (the GPU binding's names and arguments, on the host).
def tree_shap_interactions_binding(forest: PythonObject, tscale: PythonObject, cover: PythonObject, x: PythonObject,
                                   dst: PythonObject, params: PythonObject) raises -> PythonObject:
    """`x_trees_tree_shap`'s arguments; dst Float32 n x d x d x k = the SHAP
    interaction values of x (xtrees/shap_host.mojo `tree_shap_interactions`)."""
    var p = _shap_ints(params, 7, "x_trees_tree_shap_interactions")
    var w = p[6]
    if w != 8 and w != 16 and w != 32 and w != 64 and w != 128 and w != 256:
        raise Error("x_trees_tree_shap_interactions: path width must be 8, 16, ..., 256")
    if p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 1:
        raise Error("x_trees_tree_shap_interactions: needs features, trees, outputs, nodes")
    if p[0] > 0:
        tree_shap_interactions(_shap_forest(forest), Int(py=tscale), Int(py=cover), Int(py=x), Int(py=dst), p[0],
                               p[1], p[2], p[3], p[4], p[5], w)
    return PythonObject(p[0])


def tree_import_shap_prepare_binding(model: PythonObject, bg: PythonObject, ev: PythonObject, meta: PythonObject,
                                     params: PythonObject) raises -> PythonObject:
    """params = [nb, d]: nb background rows at bg (0: the model's own node
    covers); ev Float32 n_outputs (out); meta Int32 3 (out). Returns the
    explainer handle."""
    var p = _shap_ints(params, 2, "x_trees_import_shap_prepare")
    if p[0] >= (1 << 24) or p[1] < 1:
        raise Error("x_trees_import_shap_prepare: needs 0 <= background rows < 2^24 and features")
    return PythonObject(import_shap_cpu.import_shap_prepare(Int(py=model), Int(py=bg), p[0], p[1], Int(py=ev),
                                                            Int(py=meta)))


def tree_import_shap_values_binding(handle: PythonObject, x: PythonObject, phi: PythonObject,
                                    params: PythonObject) raises -> PythonObject:
    var a = tree_shap_cache_values_args(params)
    import_shap_cpu.import_shap_values(Int(py=handle), Int(py=x), Int(py=phi), a[0], a[1], a[2])
    return PythonObject(a[0])


def tree_import_shap_interactions_binding(handle: PythonObject, x: PythonObject, dst: PythonObject,
                                          params: PythonObject) raises -> PythonObject:
    var a = tree_shap_cache_values_args(params)
    import_shap_cpu.import_shap_interactions(Int(py=handle), Int(py=x), Int(py=dst), a[0], a[1], a[2])
    return PythonObject(a[0])


def tree_import_shap_release_binding(handle: PythonObject) raises -> PythonObject:
    import_shap_cpu.import_shap_release(Int(py=handle))
    return PythonObject(0)


# lane shap-gbdt-1: the release of a GradientBoosting explainer, which owns its converted forest
def tree_import_shap_release_model_binding(handle: PythonObject) raises -> PythonObject:
    import_shap_cpu.import_shap_release_model(Int(py=handle))
    return PythonObject(0)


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


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_trees_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_trees_host() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_trees_host")
        m.def_function[x_trees_host_numeric_mode_binding]("x_trees_host_numeric_mode")
        m.def_function[x_trees_host_vendor_binding]("x_trees_host_vendor")
        m.def_function[x_trees_host_column_binding]("x_trees_host_column")
        m.def_function[x_trees_host_sabotage_binding]("x_trees_host_sabotage")
        m.def_function[x_trees_host_numeric_mode_binding]("x_trees_numeric_mode")
        m.def_function[x_trees_host_vendor_binding]("x_trees_vendor")
        # Every GPU-binding name, from the one registration both bindings call.
        register(m)
        # Native publication of the same glue runs (core/trees_entry_table.mojo);
        # the Python entries above remain for the unconverted Python callers
        # (python/mojolearn/_expansion_trees.py) and the boundary tests.
        publish_x_trees_glue("cpu")
        m.def_function[tree_shap_cache_create_binding]("x_trees_tree_shap_cache_create")
        m.def_function[tree_shap_cache_values_binding]("x_trees_tree_shap_cache_values")
        m.def_function[tree_shap_cache_release_binding]("x_trees_tree_shap_cache_release")
        m.def_function[tree_shap_prepare_binding]("x_trees_tree_shap_prepare")
        m.def_function[tree_shap_binding]("x_trees_tree_shap")
        # lane gbdt-import-1: imported tree models
        m.def_function[tree_import_load_binding]("x_trees_import_load")
        m.def_function[tree_import_objective_binding]("x_trees_import_objective")
        m.def_function[tree_import_predict_binding]("x_trees_import_predict")
        m.def_function[tree_import_release_binding]("x_trees_import_release")
        m.def_function[tree_import_feature_names_binding]("x_trees_import_feature_names")
        # lane shap-interact-1: interaction values, TreeSHAP over imported models
        m.def_function[tree_shap_interactions_binding]("x_trees_tree_shap_interactions")
        m.def_function[tree_shap_cache_interactions_binding]("x_trees_tree_shap_cache_interactions")
        m.def_function[tree_import_shap_prepare_binding]("x_trees_import_shap_prepare")
        m.def_function[tree_import_shap_values_binding]("x_trees_import_shap_values")
        m.def_function[tree_import_shap_interactions_binding]("x_trees_import_shap_interactions")
        m.def_function[tree_import_shap_release_binding]("x_trees_import_shap_release")
        m.def_function[tree_import_shap_release_model_binding]("x_trees_import_shap_release_model")
        m.def_function[tree_import_shap_contribs_binding]("x_trees_import_shap_contribs")  # lane api-gaps-tab
        # The DART entry and the DART member entry: bindings/_mojolearn_dart_host.mojo.
        # The META member kind (Voting / Stacking as members), lane mf-meta3.
        ensemble_member_publish_image(0)
        # TOMBSTONE: x_trees_dart_idn (dead native entry: a capability probe nothing reads; the DART owner probes x_trees_dart_open) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_trees_host: ", e))
