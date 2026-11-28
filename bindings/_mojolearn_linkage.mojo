# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the single-linkage kernels (AgglomerativeClustering's
Boruvka route; release family cluster).

The linkage left `bindings/_mojolearn_solver.mojo` for this binding (lane
binding-split-1, 2026-11-28). The solver binding held it because "two lanes
land here because they arrived together" (that file's header), so a change to
either release family (linalg: coordinate descent; cluster: the linkage)
rebuilt and re-recorded both. `linkage_fit_binding` and
`hierarchy_solver_native_api_v1_binding` are the solver binding's,
character for character, under the same Python-visible names; the read-back
probes are this binding's own (`linkage_vendor`, `linkage_numeric_mode`).

Compiled with the solver binding's flags (not a `darwin_metal1` member, as the
solver binding is not), so the linkage kernels compile as they did there. The
process DeviceContext the linkage launches on is the one it launched on in the
solver binding: the slot named "MojolearnSolverContext*V3", which
`hierarchy/solver_descriptor_device.mojo` names itself; a named SharedSlot,
one per process whichever binary creates it.

Arrays cross as BORROWED NumPy addresses (see the solver binding's header for
the contract); the GIL is released around the device work.
"""

from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_enter_binding, device_plan_exit_binding, device_plan_log_binding
from core.hostptr import f32_ptr, i32_ptr
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from hierarchy.solver_descriptor_device import HIERARCHY_SOLVER_DEVICE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule

from checks.vendor import COMPILED_VENDOR

from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL

#: The solver binding's process-lifetime DeviceContext slot
#: (solver/ops_entry_device.mojo `SOLVER_DEVCTX_SLOT`, the same string
#: `hierarchy/solver_descriptor_device.mojo` spells), named here so this
#: binding does not compile the solver operations to read one constant.
comptime _DEVCTX_SLOT = (
    "MojolearnSolverContextIdenticalV3" if _DEVCTX_MODE == NUMERIC_IDENTICAL else "MojolearnSolverContextFastV3"
)


from hierarchy.estimator import linkage_fit_host


def hierarchy_solver_native_api_v1_binding() raises -> PythonObject:
    var api = HIERARCHY_SOLVER_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)



def linkage_fit_binding(
    x_addr: PythonObject,
    children_addr: PythonObject,
    labels_addr: PythonObject,
    info_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Single-linkage agglomerative clustering (hierarchy/, DEVIATIONS
    620-624, 881).

    Writes `(n_rows - 1) * 2` int32 to `children_addr`, `n_rows` int32 to
    `labels_addr`, and two int32 to `info_addr`: `[0]` the Boruvka round
    count, `[1]` `n_connected_components`. Returns the Boruvka round count.

    `x_addr` is ROW-MAJOR `n_rows x n_cols` float32, which is what cuML's
    own estimator passes (`agglomerative.pyx:144-152`, `order="C"`).

    `params` is, in this exact order (mirrored in
    `python/mojolearn/_hierarchy_impl.py`):

        0  n_rows
        1  n_cols
        2  n_clusters
        3  metric    (cuML DistanceType: 1 = L2SqrtExpanded, cuML's
                      'euclidean'/'l2'; 0 = L2Expanded. Every other code is
                      REFUSED BY NAME by hierarchy/impl/cluster/detail/
                      connectivities.mojo)
        4  use_knn   (0/1; 1 is connectivity='knn', rung 2, REFUSED BY NAME
                      by get_distance_graph in the same file)

    Slot 4 is plumbed through rather than hardcoded to 0 for the same reason
    `cd_fit`'s slots 7 and 8 are: the implemented refusal has to stay reachable.
    `c` (the k-NN graph's `k = log(n) + c`) is NOT a slot, because it is
    forwarded only when `use_knn` is true (`linkage.cu:40`, `use_knn ? c :
    0`) and that arm raises; the implementation's default 15 is used.
    """
    if len(params) != 5:
        raise Error(
            "linkage_fit: params must contain 5 values, got "
            + String(len(params))
        )
    var xp = f32_ptr(Int(py=x_addr))
    var chp = i32_ptr(Int(py=children_addr))
    var lp = i32_ptr(Int(py=labels_addr))
    var ip = i32_ptr(Int(py=info_addr))
    var nr = Int(py=params[0])
    var nc = Int(py=params[1])
    var k = Int(py=params[2])
    var metric = Int(py=params[3])
    var use_knn = Int(py=params[4]) != 0
    var rounds = 0
    with GILReleased(Python()):
        var ctx = process_ctx[_DEVCTX_SLOT]()
        rounds = linkage_fit_host(
            ctx, xp, chp, lp, ip, nr, nc, k, metric, use_knn,
        )
        ctx.synchronize()
    return PythonObject(rounds)


def linkage_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code itself: 0 FAST, 1
    IDENTICAL; the same read-back as `solver_numeric_mode`."""
    return PythonObject(_DEVCTX_MODE)


def linkage_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none' (`checks/vendor.mojo`), as `solver_vendor` answers for the
    solver binding. `python/mojolearn/_backend.py` refuses at import when this
    disagrees with the vendor directory the set was loaded from."""
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_linkage.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_linkage() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_linkage")
        m.def_function[device_plan_enter_binding]("device_plan_enter")
        m.def_function[device_plan_exit_binding]("device_plan_exit")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[linkage_vendor_binding]("linkage_vendor")
        m.def_function[linkage_numeric_mode_binding]("linkage_numeric_mode")
        m.def_function[linkage_fit_binding]("linkage_fit")
        m.def_function[hierarchy_solver_native_api_v1_binding]("hierarchy_solver_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_linkage: ", e))

