# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Shared admission for the native multi-GPU driver doors
(lane/native-parallel-driver-20261024,
plan NATIVE_PARALLEL_DRIVER_20261024 (git history)).

A cooperative driver used to pickle its estimator to ONE worker process
whose visibility mask held the selected devices. Its door now validates the
devices exactly as `_parallel_pool.DevicePool` did, refuses the routes the
pool refused, binds the devices to the calling thread in the family's GPU
binding (its plan table, core/device_plan_native.mojo; `plan_enter`) and runs
the plain owner, releasing the plan whatever happens (`plan_exit` in the
door's `finally`). No Python frame runs: every call below is a compiled
entry or a builtin.
"""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields
from core.device_plan import DEVICE_PLAN_WORKER, DEVICE_PLAN_CHOLESKY
from core.device_plan_native import (
    DEVICE_PLAN_NATIVE_ABI_NAME, DEVICE_PLAN_NATIVE_OPERATION_COUNT, DEVICE_PLAN_OP_ENTER, DEVICE_PLAN_OP_EXIT,
)
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.parallel_plan_run import (
    PLAN_DEVICES_REFUSAL, plan_indices_admit, plan_vendor_admit, plan_vendor_is_gpu, plan_mode_admitted,
)


def plan_indices(devices: PythonObject, b: PythonObject) raises -> List[Int]:
    """UNPACK: an exact tuple of exact ints as typed indices (a value that
    is not an exact int is refused in the devices words). `b` is the
    builtins module the caller already holds."""
    var indices = List[Int](capacity=len(devices))
    for i in range(len(devices)):  # driver-loop: over the selected device indices
        if py_type(devices[i]) is not b.int:
            raise Error(PLAN_DEVICES_REFUSAL)
        indices.append(Int(py=devices[i]))
    return indices^


def plan_devices(value: PythonObject, operation: String, cooperative: Bool,
                 context: PythonObject) raises -> PythonObject:
    """`devices` as an exact tuple of distinct nonnegative ints, admitted
    for the installed route with the old pool's refusals and wording
    (`plan_indices_admit`, `plan_vendor_admit`: typed, in
    bindings/parallel_plan_run.mojo). `cooperative`: the binding shards
    inside one call (refused on a CPU-only install); otherwise the door
    shards and a CPU-only install runs the host binding per shard."""
    var b = native_loaded_module("builtins")
    if py_type(value) is not b.tuple and py_type(value) is not b.list and py_type(value) is not b.range:
        raise Error("TypeError: devices requires a native tuple, list or range; Python iteration hooks are unsupported")
    var devices = py_call(b.tuple, value)
    if len(devices) == 0:
        raise Error(PLAN_DEVICES_REFUSAL)
    var indices = plan_indices(devices, b)
    plan_indices_admit(indices)
    plan_vendor_admit(indices, String(py_get(context, PythonObject("vendor"), PythonObject("cpu"))), operation, cooperative)
    return devices


def plan_enter(binding: PythonObject, devices: PythonObject, rebuild: String,
               families: Int = DEVICE_PLAN_WORKER) raises:
    """Bind `devices` to the calling thread in `binding`'s DSO for the owner
    families the old worker enabled (`families`; the default is its
    environment, every family but Cholesky). A binding built before the plan
    entries is refused by name (`rebuild`, the old worker's capability
    refusal).

    Lane MG (2026-12-04): one typed call of the binding's plan table ("mojolearn.device_plan.v1",
    core/device_plan_native.mojo op 0, GIL held), the same `device_plan_enter` in the same DSO. It was a
    `getattr` of `device_plan_enter` and of `device_plan_exit` and a PyObject_Call of the first with the device
    tuple and a boxed families word. A binding without the table is refused with `rebuild`, as one without the
    two entries was. `devices` is the admitted exact tuple of exact ints (`plan_devices`)."""
    var provider = _plan_provider(binding, rebuild)
    var ints = List[Int](capacity=2 + len(devices))
    ints.append(families)
    ints.append(len(devices))
    for i in range(len(devices)):  # driver-loop: over the selected device indices
        ints.append(Int(py=devices[i]))
    try:
        _ = neural_descriptor_execute(provider, DEVICE_PLAN_OP_ENTER, List[Int](), ints, List[Float64](), False)
    except problem:
        raise _plan_refusal(problem)


def _plan_refusal(problem: Error) -> Error:
    """The plan's own refusal (core/device_plan.mojo: "RuntimeError: a device plan is already bound ...",
    "ValueError: a device plan names ...", "RuntimeError: no device plan is bound ...") as the deleted Python
    entries raised it (lane MG2 audit, O3): `def_function` raised every Error as a plain `Exception` carrying
    the whole labelled text, `family_call` stashed it and the caller's door restored it unchanged. The
    descriptor transport hands back the same text (`native_descriptor_report` -> `Error(text)`); without this the
    caller's error mapping (bindings/classical_error_boundary_pack.mojo `classical_python_error`) would raise it
    as a `RuntimeError` / `ValueError` without its label. Failure path only; nothing on a successful call."""
    _ = raise_python_exception(problem, ExceptionType("PyExc_Exception"))
    try:
        return stash_python_error()
    except nested:
        return nested^


def _plan_provider(binding: PythonObject, rebuild: String) raises -> PythonObject:
    """The binding's plan table, connected once per process and binding (`neural_descriptor_connect_once`);
    a binding that does not publish it is refused with `rebuild`."""
    try:
        return neural_descriptor_connect_once(binding, "device_plan_native_api_v1", DEVICE_PLAN_NATIVE_ABI_NAME,
                                              DEVICE_PLAN_NATIVE_OPERATION_COUNT)
    except:
        raise Error("ImportError: " + rebuild)


def plan_exit(binding: PythonObject) raises:
    """Release the calling thread's plan in `binding`'s DSO (op 1 of its plan table, GIL held; it was a
    `getattr` of `device_plan_exit` and a PyObject_Call)."""
    var provider = neural_descriptor_connect_once(binding, "device_plan_native_api_v1", DEVICE_PLAN_NATIVE_ABI_NAME,
                                                  DEVICE_PLAN_NATIVE_OPERATION_COUNT)
    try:
        _ = neural_descriptor_execute(provider, DEVICE_PLAN_OP_EXIT, List[Int](), List[Int](), List[Float64](), False)
    except problem:
        raise _plan_refusal(problem)


def plan_field(model: PythonObject, name: String) raises -> PythonObject:
    """`model.__dict__.get(name)`, read without class or instance hooks (no
    Python frame runs)."""
    return py_get(py_fields(model), PythonObject(name), PythonObject(None))


def plan_require_identical(model: PythonObject, message: String, family: Int) raises:
    """The drivers' `numeric_mode not in (None, 'identical')` refusal. The
    word `fast` passes where the identical set answers it for the driver's
    door `family` (core/mode_answer.mojo; lane fx-fast-mask): the driver then
    runs the identical kernels, as the estimator's own fit does. Once per
    driver call, no loop; an `identical` word pays nothing more."""
    var mode = plan_field(model, "numeric_mode")
    if mode is None:
        return
    var b = builtin_types()
    if py_type(mode) is not b[].t_str:
        raise Error("ValueError: " + message)
    if not plan_mode_admitted(String(mode), family):
        raise Error("ValueError: " + message)


def plan_enter_all(bindings: PythonObject, devices: PythonObject, rebuild: String,
                   families: Int = DEVICE_PLAN_WORKER) raises:
    """`plan_enter` in every binding of `bindings` (a tuple of binding
    modules, each loaded once in this process). The old worker's environment
    reached every native module of its process; a plan is per DSO, so a
    driver binds it in each binding its plain owner reaches. A failure
    releases the plans already bound before it raises."""
    var bound = 0
    try:
        for i in range(len(bindings)):  # driver-loop: over the driver's bindings
            plan_enter(bindings[i], devices, rebuild, families)
            bound += 1
    except error:
        for i in range(bound):  # driver-loop: over the bindings already bound
            try:
                plan_exit(bindings[i])
            except:
                pass
        raise error


def plan_exit_all(bindings: PythonObject) raises:
    """Release the plan in every binding of `bindings`; the first failure is
    raised after every release was attempted."""
    var failure = String()
    for i in range(len(bindings)):  # driver-loop: over the driver's bindings
        try:
            plan_exit(bindings[i])
        except error:
            if failure == "":
                failure = String(error)
    if failure != "":
        raise Error(failure)

