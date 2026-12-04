# SPDX-License-Identifier: Apache-2.0
# QNRegressor's route (`qn_route`: the estimator's held DeviceRouteOwner and
# the resolved QN entries). Its public fit and predict UNPACK / PACK
# (`qn_fit_unpack`, `qn_predict_unpack`, `qn_predict_pack` here and
# bindings/qn_boundary_pack.mojo `qn_fit_pack`) were deleted by lane
# typed-core-L1 wave 4h (code recoverable at that commit's parent): they run
# on QNRegressor's member, providers/python/member_qn_regressor_boundary_door.mojo.
from core.mode_answer import MODE_FAMILY_LINEAR, answer_mode_word
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get
from core.estimators_entry_table import (
    EstimatorsEntryKey, estimators_vendor_word, estimators_table_entry, ESTIMATORS_TABLE_QN, ESTIMATORS_TABLE_QN_FOLD,
)
from core.entry_table import EntryRef, entry_ref_word
from core.device_route import DeviceRoute, device_mode_code, device_route_plan, device_route_admit
from providers.python.device_route_boundary_door import (
    DeviceRouteOwner, device_route_held, device_route_keep, device_route_value, device_request,
    device_route_refuse, device_cpu_connect_late,
)
from core.logistic_native_api import QN_NATIVE_COUNT, QN_FOLD_COUNT
from bindings.qn_keys_unpack import qn_keys
from bindings.py_balanced import py_item


# TOMBSTONE: `_qn_key` (the per-call entry selection: the mode String with its strip and lower, the
# `qn_bindings` read by a new str, the `native_key` tuple reads, the vendor String and its compares, and
# RUN's table slot read by that key at every fit and predict) deleted 2026-11-20 by lane dw-classical;
# the estimator's route owner holds the resolved entry (`qn_route`). Code recoverable at 08d3e8ce3b.


@fieldwise_init
struct QnRouteCall(Movable):
    """One operation's route: the resolved entries by value, and the owner
    whose pins keep their images loaded until the operation returns."""
    var route: DeviceRoute
    var owner: PythonObject


def _qn_route_build(requested_device: Int, mode: PythonObject, default_mode: PythonObject,
    context: PythonObject, b: PythonObject) raises -> DeviceRouteOwner:
    """Resolve an estimator's QN entry once: its numeric mode (None: the
    process mode), its device (None: this installation's), the native QN
    table key of the image those select (the bridge recorded each image's
    key at import), checked against the selected vendor and tier, and the
    table read. Runs at an estimator's first operation, after a changed
    mode and after a new `__init__`; never per call."""
    var nk = qn_keys()
    var owner = DeviceRouteOwner(requested_device)
    var selected = mode
    if mode is None:
        selected = default_mode
    if py_type(selected) is not b.str:
        raise Error("numeric_mode must be fast, identical or None")
    # ASCII strip/lower natively; other spellings take Python's Unicode-aware
    # strip/lower (same accepted words, same refusal).
    var mode_name = String(String(String(selected).strip()).lower())
    if mode_name != "identical" and mode_name != "fast":
        mode_name = String(py_call(py_call(selected.strip).lower))
    if mode_name != "identical" and mode_name != "fast":
        raise Error("numeric_mode must be fast, identical or None")
    answer_mode_word(mode_name, MODE_FAMILY_LINEAR)
    var mode_code = device_mode_code(mode_name)
    var process_vendor = estimators_vendor_word(String(py_item(context, nk[].k_vendor)))
    var plan = device_route_plan(requested_device, process_vendor, mode_code)
    var entries = PythonObject(None)
    if plan.cpu_table:
        # A GPU installation running `device="cpu"`: the CPU image loaded
        # beside the device image at the first device="cpu" admission
        # (fx-host-import: python/mojolearn/_native_qn_bridge.py
        # connect_cpu_device, no longer at import); an estimator restored
        # without construction connects it here, once.
        var cpu = py_get(context, nk[].k_qn_cpu_bindings)
        if cpu is None and device_cpu_connect_late(context):
            cpu = py_get(context, nk[].k_qn_cpu_bindings)
        if cpu is None:
            raise Error("ImportError: device='cpu' is not connected in this installation")
        entries = py_item(cpu, PythonObject(mode_name))
    else:
        entries = py_item(py_item(context, nk[].k_qn_bindings), PythonObject(mode_name))
    if py_type(entries) is b.str:
        raise Error("ImportError: " + String(entries))
    var native = py_item(entries, nk[].k_native_key)
    var key = EstimatorsEntryKey(Int(py=native[0]), Int(py=native[1]))
    device_route_admit("QN", plan, key.mode, key.vendor, mode_code)
    var entry = estimators_table_entry[ESTIMATORS_TABLE_QN](key)
    owner.route.device = plan.device
    owner.route.mode = key.mode
    owner.route.vendor = key.vendor
    owner.route.entry = EntryRef(entry, entry_ref_word(key.mode, key.vendor, QN_NATIVE_COUNT))
    # The resident-fold entry of the GPU base image: an identical-mode
    # cross-validation fold on the device is fitted from the fold store
    # without a host gather. A CPU route never reads the device store.
    var fold_key = py_get(context, nk[].k_qn_fold_key)
    if fold_key is not None and key.mode == 1 and not plan.cpu_table and key.vendor != 0:
        owner.route.has_second = True
        try:
            var fold = EstimatorsEntryKey(Int(py=fold_key[0]), Int(py=fold_key[1]))
            var fold_entry = estimators_table_entry[ESTIMATORS_TABLE_QN_FOLD](fold)
            owner.route.second = EntryRef(fold_entry, entry_ref_word(fold.mode, fold.vendor, QN_FOLD_COUNT))
        except error:
            # Said by the fold fit that needs it, in the table's own words.
            owner.refusal = String(error)
    owner.mode = mode
    owner.default_mode = default_mode
    owner.context = context
    owner.images = Python.tuple(entries, py_item(context, nk[].k_qn_bindings))
    owner.resolved = True
    return owner^


def qn_route(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> QnRouteCall:
    """The estimator's route for this operation. A hit is the mode read (and
    the default-mode read when it is None), one record read and three
    pointer compares; a miss resolves and stores it."""
    var nk = qn_keys()
    var mode = py_get(fields, nk[].k_numeric_mode)
    var default_mode = PythonObject(None)
    if mode is None:
        default_mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    var owner = device_route_held(model, mode, default_mode, context)
    if owner is None:
        var b = native_loaded_module("builtins")
        var device = device_request(fields, b)
        owner = device_route_keep(model, _qn_route_build(device, mode, default_mode, context, b))
    return QnRouteCall(device_route_value(owner), owner)
