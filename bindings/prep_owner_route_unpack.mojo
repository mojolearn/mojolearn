# SPDX-License-Identifier: Apache-2.0
"""The x_prep owner family's resolver on the ONE device route owner (lane
dw-prep-encode, 2026-11-21).

`DeviceRouteOwner` (providers/python/device_route_boundary_door.mojo) holds an
estimator's route; the rule and the words are core/device_route.mojo. This
file is only the resolver of the classes the family door serves through the
encode owner and the label owner (bindings/prep_owner_native_door.mojo:
SimpleImputer, KBinsDiscretizer, OrdinalEncoder, OneHotEncoder,
TargetEncoder, SplineTransformer, SelectKBest, LabelEncoder, LabelBinarizer,
MultiLabelBinarizer) and of IterativeImputer, whose operation context the
family door takes from the same route (its initial SimpleImputer is given the
estimator's `device` and resolves its own route for that context). The route's layout is the scalers'
(bindings/scaler_route_unpack.mojo: `context` the door's connected context,
`scope` the context the estimator runs in, `images` / `mode` the held entry
selection, `route.entry` the x_prep transport entry, `route.flags` the
image's capability bits), so the scalers' selection functions
(`scaler_selection_held`, `scaler_selection_keep`, `scaler_route_held`,
`scaler_held_caps`) serve this family unchanged.

What differs from the scalers is where the CPU context comes from. The
family's connected context is completed after its bridge returns (the
selector context, the encode entry, the native estimator entry of the
model-selection family), so the bridge cannot snapshot it. The first
device="cpu" admission connects only the host image's entry table
(`prep_cpu_bindings`; fx-host-import: never at import); the CPU context is
built HERE, once per process, by the first estimator whose route resolves to
the CPU beside a device set: the connected context copied, with
`vendor="cpu"`, the host entry table as its bindings and the host column of
the label steps (`labels_base_binding` False). It is stored in the connected
context (`prep_cpu_context`) and every later CPU route reads that one object.

The device is read ONCE, by `_prep_route_build`, at the estimator's first
data operation. No public call reads or compares it. A data operation reads
the owner (one record read, one pointer compare) for its context.

Resolution is a metadata operation with no independent numerical work to
split; it runs once per estimator, never per row.
"""
from std.python import PythonObject
from bindings.py_balanced import py_type, py_get, py_fields, py_call, py_setitem
from bindings.scaler_route_unpack import (
    SCALER_ROUTE_CPU_TABLE, scaler_route_held, scaler_held_caps,
)
from bindings.x_prep_native_owner_run import XprepCaps
from bindings.prep_entry_cache_unpack import prep_entry_text, prep_entry_word
from core.device_route import DEVICE_GPU, DEVICE_CPU, device_installed, device_mode_word
from providers.python.device_route_boundary_door import (
    DeviceRouteOwner, device_request, device_route_owner, device_route_keep, device_cpu_connect_late,
)
from x_prep.transport_abi import xp_vendor_word


def _prep_cpu_scope(root: PythonObject, b: PythonObject) raises -> PythonObject:
    """The CPU context of the family beside a device set: read when it
    exists, built and stored by the first CPU route of the process."""
    var cpu = py_get(root, "prep_cpu_context")
    if cpu is not None:
        return cpu
    var images = py_get(root, "prep_cpu_bindings")
    # The host image loads at the first device="cpu" admission
    # (fx-host-import: python/mojolearn/_native_prep_encode_bridge.py, no
    # longer at import); an estimator restored without construction
    # connects it here, once.
    if images is None and device_cpu_connect_late(root):
        images = py_get(root, "prep_cpu_bindings")
    if images is None:
        raise Error("ImportError: device='cpu' is not connected in this installation")
    if py_type(images) is b.str:
        raise Error("ImportError: " + String(images))
    var built = py_call(b.dict, root)
    py_setitem(built, PythonObject("vendor"), PythonObject("cpu"))
    py_setitem(built, PythonObject("scaler_bindings"), images)
    # The label steps of a CPU route run the host bodies in this process
    # (bindings/classical_labels_door.mojo reads this cell).
    py_setitem(built, PythonObject("labels_base_binding"), PythonObject(False))
    py_setitem(root, PythonObject("prep_cpu_context"), built)
    return built


def prep_cpu_scope(context: PythonObject) raises -> PythonObject:
    """The family's CPU context beside a device set for a module-level
    function given `device="cpu"` (the score functions; lane vdf-misc): the
    same object a device="cpu" estimator of the family runs in, built once
    per process by whichever comes first."""
    return _prep_cpu_scope(context, context["prep_builtins"])


def _prep_route_build(model: PythonObject, context: PythonObject) raises -> DeviceRouteOwner:
    var b = context["prep_builtins"]
    var owner = DeviceRouteOwner(DEVICE_GPU)
    # The one read of `device`. None, and an instance without the field, run
    # this installation's device; an explicit 'gpu' in a CPU-only process is
    # refused in the shared words (an instance that reached here without its
    # constructor's check).
    var process_vendor = xp_vendor_word(String(context["vendor"]))
    owner.route.device = device_installed(device_request(py_fields(model), b), process_vendor)
    if owner.route.device == DEVICE_CPU and process_vendor != 0:
        owner.route.flags = SCALER_ROUTE_CPU_TABLE
        owner.scope = _prep_cpu_scope(context, b)
    else:
        owner.scope = context
    owner.cls = b.str
    owner.context = context
    owner.resolved = True
    return owner^


def prep_route_context(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The connected context this estimator's data operation runs in. A hit
    is one record read and one pointer compare; a miss (the estimator's
    first data operation, after `set_params` or a new `__init__`) resolves
    and stores the route. `model` is an estimator instance, never a class."""
    var owner = device_route_owner(model)
    if owner is not None:
        var native = owner.downcast_value_ptr[DeviceRouteOwner]()
        if native[].resolved and native[].context is context:
            var held = native[].scope
            _ = owner  # the owner pins the context through the copy above
            return held
    var fresh = device_route_keep(model, _prep_route_build(model, context))
    var run = fresh.downcast_value_ptr[DeviceRouteOwner]()[].scope
    _ = fresh
    return run


def prep_route_caps(model: PythonObject, entries: PythonObject) raises -> XprepCaps:
    """The x_prep run capabilities the estimator's route holds for `entries`
    (one record read, one pointer compare); `held` False in the result when
    no route holds this selection, and the run then reads them from
    `entries` as before. The caller keeps `entries` named through its run."""
    var held = scaler_route_held(model, entries)
    return scaler_held_caps(held)


def prep_route_vendor_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()`: the vendor word the compiled x_prep image of this
    estimator's route reports about itself (`cpu`, `metal`, `cuda`, `hip`),
    or None for an image built before the read-back. The image is the one
    of the numeric mode the estimator was fitted in, else of the process
    mode. A metadata operation, in no loop."""
    return prep_context_vendor_used(model, prep_route_context(model, context), context["prep_builtins"].str)


def prep_context_vendor_used(model: PythonObject, run: PythonObject, str_type: PythonObject) raises -> PythonObject:
    """`vendor_used()` read from `run`, the operation context the estimator's
    device route already selected (the owner door's, or the stateless door's
    `stateless_route_context`): the vendor word its x_prep image reports, for
    the mode the estimator was fitted in, else the process mode. `str_type`
    is the admitted builtins `str`. A metadata operation, in no loop."""
    var text = prep_entry_text(_prep_context_entries(model, run, str_type), "x_prep_vendor")
    if text.byte_length() == 0:
        return PythonObject(None)
    return PythonObject(text)


def prep_route_numeric_mode_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`numeric_mode_used()`: the tier word (`identical` or `fast`) the
    compiled x_prep image of this estimator's route reports about itself, or
    None for an image built before the read-back. The same image
    `vendor_used()` reads (lane mode-readback-2). A metadata operation, in no
    loop."""
    return prep_context_numeric_mode_used(model, prep_route_context(model, context), context["prep_builtins"].str)


def prep_context_numeric_mode_used(model: PythonObject, run: PythonObject, str_type: PythonObject) raises -> PythonObject:
    """`numeric_mode_used()` read from `run`, the operation context the
    estimator's device route already selected: the tier word the x_prep image
    of the mode the estimator was fitted in (else the process mode) reports
    (`x_prep_numeric_mode`), or None for an image built before the read-back.
    A metadata operation, in no loop."""
    var code = prep_entry_word(_prep_context_entries(model, run, str_type), "x_prep_numeric_mode", -1)
    if code < 0:
        return PythonObject(None)
    return PythonObject(device_mode_word(code))


def _prep_context_entries(model: PythonObject, run: PythonObject, str_type: PythonObject) raises -> PythonObject:
    """The x_prep entries of `run` for the mode the estimator was fitted in,
    else the process mode: what `vendor_used()` and `numeric_mode_used()`
    read. Metadata, in no loop."""
    var mode = py_get(py_fields(model), "numeric_mode_")
    if mode is None:
        mode = run["backend_fields"]["_DEFAULT_MODE"]
    if py_type(mode) is not str_type:
        raise Error("numeric_mode must be fast, identical or None")
    var entries = py_get(run["scaler_bindings"], mode)
    if entries is None:
        raise Error("numeric_mode must be fast, identical or None")
    if py_type(entries) is str_type:
        raise Error("ImportError: " + String(entries))
    return entries
