# SPDX-License-Identifier: Apache-2.0
"""Training device arrays: admission of the owner binding and of a shape, and allocation and publication of one
array. Moved byte for byte out of bindings/optimizer_device_native_door.mojo (lane thin-edges-1, 2026-11-28), which
keeps the device operations and the finalizer and still exports every name below. The linalg family allocates its
device outputs here (bindings/linalg_dev_arrays_unpack.mojo) without importing the optimizer's public door."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here,
# the finalizers' device frees included (released GIL first, then the lock)
from bindings.py_device_work_released import DeviceWorkReleased
from bindings.py_balanced import py_type, py_get, py_fields, py_setitem
from bindings.optimizer_admission_door import opt_scalar
from bindings.optimizer_scalar_boundary_unpack import optimizer_integer
from bindings.optimizer_descriptor_boundary_door import optimizer_provider_entries, optimizer_driver, optimizer_device_available
from bindings.native_buffer_owner_pack import native_storage_allocate
from training.optimizer_native_api import OptimizerNativeDriver
from training.optimizer_device_handle import OptimizerDeviceHandle
from training.optimizer_device_storage_plan import (
    optimizer_device_extent, optimizer_device_count as shape_count,
)
from bindings.optimizer_keys_unpack import optimizer_keys
from bindings.py_balanced import py_item
from core.train_dev_pool import TRAIN_DEV_F32
from bindings.neural_descriptor_pyapi_door import neural_descriptor_provider_id
from core.neural_descriptor_run import neural_descriptor_record_admit
from training.optimizer_device_run import optimizer_device_layer_run, optimizer_device_outputs_call_run


def device_float32(fields: PythonObject, name: String, where: String) raises:
    """A float32 training operand refuses a typed device array (the linalg low-bit outputs: int8 codes and int15
    planes, int32 row exponents, uint16 bf16 / float16 bits; their `dtype` word, core/train_dev_pool.mojo) in words,
    never reinterpreting its words (lane vdf-linalg5: the doors with their own class compare). One dictionary read."""
    var nk = optimizer_keys()
    var code = py_get(fields, nk[].k_dtype)
    if code is not None and Int(py=code) != TRAIN_DEV_F32:
        raise Error("TypeError: mojolearn." + where + ": " + name + " is a typed device array (int8, int32 or uint16 "
                    + "storage); this function takes float32 device arrays")


def device_entries(binding: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = optimizer_keys()
    var bindings = py_item(context, nk[].k_bindings)
    for mode in ["identical", "fast"]:  # driver-loop: retained native numeric-mode owners
        var entries = bindings[PythonObject(mode)]
        if py_type(entries) is py_item(context, nk[].k_container_types)[2] and binding is py_item(entries, nk[].k_module):
            var provider = optimizer_provider_entries(entries)
            if not optimizer_device_available(provider):
                if String(mode) == "fast":
                    # The fast binary: the family's by-name sentence
                    # (bindings/mojolearn/_backend.py `no_fast_kernels`; lane fast-tier-fix-1).
                    raise Error("RuntimeError: this build has no fast kernels for training device arrays; "
                                + "use numeric_mode='identical'")
                raise Error("RuntimeError: this build has no training device arrays (identical GPU builds only)")
            return entries
    raise Error("TypeError: training device arrays require their connected native binding owner")


def device_shape(shape: PythonObject, context: PythonObject) raises -> List[Int]:
    opt_scalar(shape, context)
    var nk = optimizer_keys()
    if py_type(shape) is not py_item(context, nk[].k_container_types)[1] and py_type(shape) is not py_item(context, nk[].k_container_types)[0]:
        raise Error("TypeError: training device shape requires a native tuple or list")
    var dims = List[Int]()
    for i in range(len(shape)):  # driver-loop: decode external scalar shape words under the GIL
        dims.append(optimizer_device_extent(optimizer_integer(shape[i], context)))
    return dims^


def device_set(owner: PythonObject, binding: PythonObject, handle: PythonObject, dims: List[Int], base: PythonObject) raises:
    var fields = py_fields(owner)
    ref cpy = Python().cpython()
    var raw = cpy.PyTuple_New(len(dims))
    if not raw:
        raise cpy.unsafe_get_error()
    var shape = PythonObject(from_owned=raw)
    # PACK is necessarily under the GIL; no intermediate list/append/tuple call.
    for i in range(len(dims)):  # driver-loop: fixed-rank public shape publication
        var extent = PythonObject(dims[i])
        if cpy.PyTuple_SetItem(shape._obj_ptr, i, extent.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    var nk = optimizer_keys()
    py_setitem(fields, nk[].k_h, handle)
    py_setitem(fields, nk[].k_shape, shape)
    py_setitem(fields, nk[].k_size, PythonObject(shape_count(dims)))
    py_setitem(fields, nk[].k__base, base)
    py_setitem(fields, nk[].k__b, binding)


def device_new(binding: PythonObject, handle: PythonObject, dims: List[Int], base: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = optimizer_keys()
    var result = native_storage_allocate(py_item(context, nk[].k_device_class))
    device_set(result, binding, handle, dims, base)
    return result


struct DeviceHandleLease(Movable):
    # Only native values own the unpublished allocation. The boundary's global
    # descriptor connection pins its extension image; no Python release call.
    var control: OptimizerDeviceHandle

    def __init__(out self, driver: OptimizerNativeDriver, handle: Int):
        self.control = OptimizerDeviceHandle(driver, handle)

    def __del__(deinit self):
        if self.control.owned:
            try:
                with DeviceWorkReleased():
                    self.control.release()
            except:
                # Preserve the existing one-attempt best-effort cleanup; the
                # native field destructor must not make a second attempt.
                _ = self.control.detach()


struct DeviceOutputLeases(Movable):
    """The device handles one RUN allocated (training/optimizer_device_run.mojo), owned natively until each is
    published (`publish`) as a TrainDeviceArray. Every lease exists before the first publication, so a failed
    publication of any output frees each unpublished handle once, here, and a published one is its owner's (the
    finalizer frees nothing while the owner's last field `_b` is unset). Lane typed-core-L11 wave 6 (FW-OPT2): one
    driver copy per call (was a lease and an allocation record per output, `device_adopt` / `_device_allocate`)."""
    var driver: OptimizerNativeDriver
    var handles: List[Int]
    var owned: List[Bool]
    var result: Int  # the operation's return word (`optimizer_device_layer_run`), 0 for an upload

    def __init__(out self, driver: OptimizerNativeDriver, var handles: List[Int], result: Int = 0):
        self.driver = driver.copy()
        self.owned = List[Bool](length=len(handles), fill=True)
        self.handles = handles^
        self.result = result

    def publish(mut self, i: Int, binding: PythonObject, dims: List[Int], context: PythonObject) raises -> PythonObject:
        """PACK output `i`: a new TrainDeviceArray owner with its handle, `dims`, no base and `binding`, its fields
        written in the order `device_allocate` wrote them (h, shape, size, _base, _b); the native lease lets go only
        after the last field is written."""
        var owner = device_new(binding, PythonObject(self.handles[i]), dims, PythonObject(None), context)
        self.owned[i] = False
        return owner

    def __del__(deinit self):
        for i in range(len(self.handles)):  # driver-loop: over one call's output handles (failure path frees)
            if self.owned[i]:
                try:
                    with DeviceWorkReleased():
                        _ = self.driver.free_device(self.handles[i])
                except:
                    # One best-effort attempt per handle, as DeviceHandleLease.
                    pass


struct DeviceLayerCall(Movable):
    """UNPACK of one training device operation's provider (the optimizer table of `entries`, connected once, as
    `training_optimizer_call` and `device_allocate` each did), its typed driver and record id, and the binding the
    outputs are published under. `provider` pins the record `provider_id` names for the RUN; the caller keeps this
    value until the outputs are published. Lane typed-core-L11 wave 6 (FW-OPT, FW-OPT2)."""
    var provider: PythonObject
    var driver: OptimizerNativeDriver
    var provider_id: Int
    var operation: Int
    var binding: PythonObject

    def __init__(out self, entries: PythonObject, operation: Int) raises:
        var nk = optimizer_keys()
        var provider = optimizer_provider_entries(entries)
        var driver = optimizer_driver(provider)
        var provider_id = neural_descriptor_provider_id(provider)
        var binding = py_item(entries, nk[].k_module)
        self.provider = provider
        self.driver = driver^
        self.provider_id = provider_id
        _ = provider  # provider_id is the address of provider's record: named after it is stored
        self.operation = operation
        self.binding = binding

    def __init__(out self, entries: PythonObject, operation: Int, op_provider: PythonObject) raises:
        """An operation of ANOTHER connected table (`op_provider`: the linalg binding's, whose device operations
        read and write TrainDeviceArrays) with its outputs allocated in, and published from, the training binding of
        `entries` (as `lin_dev_new` -> `device_allocate` did). Use `run_addressed`."""
        var nk = optimizer_keys()
        var driver = optimizer_driver(optimizer_provider_entries(entries))
        var provider_id = neural_descriptor_provider_id(op_provider)
        var binding = py_item(entries, nk[].k_module)
        self.provider = op_provider
        self.driver = driver^
        self.provider_id = provider_id
        self.operation = operation
        self.binding = binding

    def run_addressed(self, counts: List[Int], slots: List[Int], mut addresses: List[Int], words: List[Int],
                      floats: List[Float64]) raises -> DeviceOutputLeases:
        """`run` for an operation taking its handles among its address words: the admission (under the GIL), then
        the outputs' allocations (handle i written to `addresses[slots[i]]`) and the operation in one RUN
        (training/optimizer_device_run.mojo `optimizer_device_outputs_call_run`) with the GIL released."""
        neural_descriptor_record_admit(self.provider_id, self.operation)
        var handles = List[Int]()
        var result = 0
        with DeviceWorkReleased():
            handles = optimizer_device_outputs_call_run(self.driver, self.provider_id, self.operation, counts, slots,
                                                        addresses, words, floats, result)
        return DeviceOutputLeases(self.driver, handles^, result)

    def run(self, counts: List[Int], slots: List[Int], addresses: List[Int], mut words: List[Int],
            floats: List[Float64]) raises -> DeviceOutputLeases:
        """The operation's admission (counted under the GIL, as `neural_descriptor_execute` did), then the outputs'
        allocations (`counts[i]` floats each, handle written to `words[slots[i]]`) and the operation in one RUN
        (training/optimizer_device_run.mojo `optimizer_device_layer_run`) with the GIL released. Returns the output
        handles under native leases, unpublished."""
        var phase = 0
        var outputs = self.run_phased(counts, slots, addresses, words, floats, phase)
        return outputs^

    def run_phased(self, counts: List[Int], slots: List[Int], addresses: List[Int], mut words: List[Int],
                   floats: List[Float64], mut phase: Int) raises -> DeviceOutputLeases:
        """`run`, telling a failure's phase: 0 the admission, 1 the outputs' allocations, 2 the operation
        (training/optimizer_device_run.mojo `optimizer_device_layer_run`). For a door whose old words wrapped the
        operation's refusals but not the allocation's (bindings/generator_draw_native_door.mojo)."""
        phase = 0
        neural_descriptor_record_admit(self.provider_id, self.operation)
        var handles = List[Int]()
        var result = 0
        with DeviceWorkReleased():
            handles = optimizer_device_layer_run(self.driver, self.provider_id, self.operation, counts, slots,
                                                 addresses, words, floats, result, phase)
        return DeviceOutputLeases(self.driver, handles^, result)

    def publish(self, mut outputs: DeviceOutputLeases, i: Int, dims: List[Int],
                context: PythonObject) raises -> PythonObject:
        """PACK output `i` of `outputs` under this call's binding (`DeviceOutputLeases.publish`)."""
        var owner = outputs.publish(i, self.binding, dims, context)
        return owner


def device_adopt(result: PythonObject, binding: PythonObject, handle: Int,
    driver: OptimizerNativeDriver) raises -> PythonObject:
    var lease = DeviceHandleLease(driver, handle)
    var fields = py_fields(result)
    # Until the final field is published only the native lease owns the handle.
    var nk = optimizer_keys()
    py_setitem(fields, nk[].k_h, PythonObject(handle))
    py_setitem(fields, nk[].k__b, binding)
    _ = lease.control.detach()
    return result


@fieldwise_init
struct DeviceAllocation(Movable):
    var owner: PythonObject  # unpublished public output owner, never RUN state
    var handle: Int
    var driver: OptimizerNativeDriver


def _device_allocate(entries: PythonObject, dims: List[Int], context: PythonObject) raises -> DeviceAllocation:
    var result = device_new(PythonObject(None), PythonObject(None), dims, PythonObject(None), context)
    var provider = optimizer_provider_entries(entries)
    var driver = optimizer_driver(provider)
    var nk = optimizer_keys()
    var binding = py_item(entries, nk[].k_module)
    var count = shape_count(dims)
    var handle = -1
    try:
        with DeviceWorkReleased():
            handle = driver.allocate_device(count)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = result
        _ = provider
        raise released_error^
    var published = device_adopt(result, binding, handle, driver)
    _ = provider
    return DeviceAllocation(published, handle, driver.copy())


def device_allocate(entries: PythonObject, dims: List[Int], context: PythonObject) raises -> PythonObject:
    var allocation = _device_allocate(entries, dims, context)
    return allocation.owner
