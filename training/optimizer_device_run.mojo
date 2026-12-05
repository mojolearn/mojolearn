# SPDX-License-Identifier: Apache-2.0
"""RUN of the training device-array transfers and device layers (no Python).

Moved out of the doors that name Python (lane typed-core-L11, wave 6 FW-OPT, 2026-12-04), unchanged in what they
ask of the driver and in what order:

  * `optimizer_train_to_device_run`: `train_to_device` (bindings/optimizer_device_native_door.mojo
    `device_operation`, OPTIMIZER_OPN_DEVICE_UPLOAD): the float32 admission, the contiguous gather of a strided
    input, one device allocation, one upload.
  * `optimizer_device_to_host_run`: a TrainDeviceArray's host copy (the same door, OPTIMIZER_OPN_DEVICE_HOST): one
    download into the PACK's output array, or, for a typed device array, one download into a word stage and the
    copy of exactly its elements' bytes.
  * `optimizer_device_layer_run`: the training device layers (bindings/training_layers_device_unpack.mojo):
    the outputs' device allocations, then the one OPT_NATIVE_*_DEV operation of the optimizer table.

Every function runs with the GIL released (the door releases it); the door keeps UNPACK (admission of the Python
objects, the shape words) and PACK (publication of each returned handle as a TrainDeviceArray, under a native lease).
A handle this module allocated is freed here when a later step of the same call fails, as the dropped public owner's
finalizer freed it before (bindings/optimizer_device_native_door.mojo `device_finalize`: one best-effort free).
"""
from std.memory import unsafe_memcpy
from bindings.tensor_view import TensorView
from core.neural_descriptor_run import neural_descriptor_record_call
from core.train_dev_pool import train_dev_words
from training.optimizer_native_api import OptimizerNativeDriver
from training.optimizer_input_plan import optimizer_contiguous_address
from training.optimizer_device_storage_plan import optimizer_device_upload


def _free_best_effort(driver: OptimizerNativeDriver, handles: List[Int]):
    # One attempt per handle, as the finalizer's free; a failed free is not a second error.
    for i in range(len(handles)):  # driver-loop: over the call's output handles (one to two)
        try:
            _ = driver.free_device(handles[i])
        except:
            pass


def optimizer_train_to_device_run(driver: OptimizerNativeDriver, view: TensorView) raises -> Int:
    """`train_to_device(a)` for an admitted host buffer `view`: refuses a non-float32, empty or incomplete buffer
    (training/optimizer_device_storage_plan.mojo `optimizer_device_upload`), gathers a strided one into contiguous
    storage in parallel (training/optimizer_input_plan.mojo `optimizer_contiguous_address`), allocates the device
    array and uploads it. Returns the new handle; the caller publishes it."""
    var count = optimizer_device_upload(view)
    var keep = List[List[Float32]]()
    var address = optimizer_contiguous_address(view, keep)
    var handle = driver.allocate_device(count)
    try:
        _ = driver.upload_device(handle, address, count)
    except error:
        var owned: List[Int] = [handle]
        _free_best_effort(driver, owned)
        raise error^
    # The gathered copy is read by the upload: named after it.
    _ = keep^
    return handle


def optimizer_device_to_host_run(driver: OptimizerNativeDriver, handle: Int, address: Int, count: Int,
                                 typed: Bool, itemsize: Int) raises:
    """The host copy of the device array `handle` into `address` (the PACK's new array of `count` elements; the
    caller asks only for `count` > 0). A float32 array is one download of `count` floats. A typed array (int8 codes
    and int15 planes, int32 row exponents, uint16 bf16 bits: core/train_dev_pool.mojo) is downloaded once as its
    padded words into a stage and exactly its `count * itemsize` element bytes are copied (the word padding never
    reaches the result)."""
    if not typed:
        _ = driver.download_device(handle, address, count)
        return
    var words = train_dev_words(count, itemsize)
    var stage = List[Float32](length=words, fill=Float32(0.0))
    var stage_address = Int(stage.unsafe_ptr())
    _ = driver.download_device(handle, stage_address, words)
    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address),
                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=stage_address),
                  count=count * itemsize)
    _ = stage^


def optimizer_device_layer_run(driver: OptimizerNativeDriver, provider_id: Int, operation: Int, counts: List[Int],
                               slots: List[Int], addresses: List[Int], mut words: List[Int],
                               floats: List[Float64], mut result: Int, mut phase: Int) raises -> List[Int]:
    """One training device layer: allocates `counts[i]` floats for each output (in order), writes its handle into
    `words[slots[i]]`, then runs `operation` (an OPT_NATIVE_*_DEV of the optimizer table, word layouts in
    training/optimizer_native_extra.mojo) on the provider record `provider_id`, which the door admitted
    (`neural_descriptor_record_admit`, under the GIL) and keeps pinned; the operation's return word goes to
    `result` (for the doors that check it, e.g. the MLP sessions' written count). `phase` is 1 while the outputs
    are allocated and 2 once the operation is called, so a door whose old refusal words differed between its
    allocation and its operation (Generator's device draw) keeps them. Returns the output handles in order; the
    caller publishes them. On a failure every handle allocated by this call is freed and the error raised."""
    var handles = List[Int](capacity=len(counts))
    try:
        phase = 1
        for i in range(len(counts)):  # driver-loop: over the operation's outputs (device arrays, one per result)
            var handle = driver.allocate_device(counts[i])
            handles.append(handle)
            words[slots[i]] = handle
        phase = 2
        result = neural_descriptor_record_call(provider_id, operation, addresses, words, floats)
    except error:
        _free_best_effort(driver, handles)
        raise error^
    return handles^


def optimizer_device_outputs_call_run(driver: OptimizerNativeDriver, provider_id: Int, operation: Int,
                                      counts: List[Int], slots: List[Int], mut addresses: List[Int],
                                      words: List[Int], floats: List[Float64], mut result: Int) raises -> List[Int]:
    """`optimizer_device_layer_run` for an operation that takes its device handles among its ADDRESS words (the
    linalg family's device operations, `LIN_OP_*_DEV`: bindings/linalg_ops_lowbit_run.mojo): allocates `counts[i]`
    float words for each output through the training driver (the pool the TrainDeviceArrays live in), writes its
    handle into `addresses[slots[i]]`, then runs `operation` of another provider record `provider_id` (the linalg
    binding's table, admitted and pinned by the door). Returns the handles in order; on a failure every handle this
    call allocated is freed and the error raised. Lane typed-core-L11 wave 6 (FW-OPT2)."""
    var handles = List[Int](capacity=len(counts))
    try:
        for i in range(len(counts)):  # driver-loop: over the operation's outputs (one to three device arrays)
            var handle = driver.allocate_device(counts[i])
            handles.append(handle)
            addresses[slots[i]] = handle
        result = neural_descriptor_record_call(provider_id, operation, addresses, words, floats)
    except error:
        _free_best_effort(driver, handles)
        raise error^
    return handles^
