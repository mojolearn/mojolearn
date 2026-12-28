# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed optimizer requests across compiled images; no Python objects or calls."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from training.optimizer_kernels import OptKernels
from training.optimizer_public_common import PublicStep, PublicStepOut
from training.optimizer_device_storage_plan import optimizer_device_transfer_span

comptime OPTIMIZER_NATIVE_ABI = "mojolearn.optimizer.native.v1"
comptime OPT_NATIVE_STEP = 0
comptime OPT_NATIVE_IO = 1
comptime OPT_NATIVE_CLIP = 2
comptime OPT_NATIVE_ACCUMULATE = 3
comptime OPT_NATIVE_DOWNLOAD = 4
comptime OPT_NATIVE_UPLOAD = 5
comptime OPT_NATIVE_OPEN = 6
comptime OPT_NATIVE_CLOSE = 7
comptime OPT_NATIVE_HOST = 8
comptime OPT_NATIVE_MODE = 9
comptime OPT_NATIVE_FREE_DEVICE = 10
comptime OPT_NATIVE_DEVICE_AVAILABLE = 11
comptime OPT_NATIVE_ALLOCATE_DEVICE = 12
comptime OPT_NATIVE_UPLOAD_DEVICE = 13
comptime OPT_NATIVE_DOWNLOAD_DEVICE = 14
# lane dw-autograd-seq (2026-11-21): the public training functions that were
# Python entries of the training image (`training_vendor`, `residual_dropout`,
# `residual_dropout_backward`, their `_dev` forms, `chunked_lm_head_v2_loss`,
# `chunked_lm_head_v2_train`, `mlp_sessions`) are operations of this table.
# They are served by each image's own file before the shared dispatch below
# (training/optimizer_native_extra_gpu.mojo, training/host/optimizer_native_extra.mojo;
# word layouts in training/optimizer_native_extra.mojo). The tier
# (`training_numeric_mode`) was already OPT_NATIVE_MODE.
comptime OPT_NATIVE_VENDOR = 15
comptime OPT_NATIVE_RESIDUAL_DROPOUT = 16
comptime OPT_NATIVE_RESIDUAL_DROPOUT_BACKWARD = 17
comptime OPT_NATIVE_RESIDUAL_DROPOUT_DEV = 18
comptime OPT_NATIVE_RESIDUAL_DROPOUT_BACKWARD_DEV = 19
comptime OPT_NATIVE_LM_HEAD_LOSS = 20
comptime OPT_NATIVE_LM_HEAD_TRAIN = 21
comptime OPT_NATIVE_MLP_SESSIONS = 22
# lane vdf-tail-d (2026-11-24): `Generator.dropout` / `dropout_backward` on a
# TrainDeviceArray, read in place on the device (GPU training image only; the
# host image refuses it in the device-array words).
comptime OPT_NATIVE_NEURAL_RNG_DEV = 23
# lane typed-core-L8 wave 4f: the training device-array entries the doors read by name (`ce_loss_dev`, `clip_dev`,
# `accumulate_dev`, `mlp_sessions_dev`; their bodies, GPU training image only; the host image refuses them in the
# device-array words). Word layouts in training/optimizer_native_extra.mojo.
comptime OPT_NATIVE_CE_LOSS_DEV = 24
comptime OPT_NATIVE_CLIP_DEV = 25
comptime OPT_NATIVE_ACCUMULATE_DEV = 26
comptime OPT_NATIVE_MLP_SESSIONS_DEV = 27
# lane typed-core-L8 wave 4g: the training device-array LAYER entries the doors read by name (`linear_forward_dev`,
# `linear_backward_dev`, `rms_norm_forward_dev`, `rms_norm_backward_dev`, `embedding_forward_dev`,
# `embedding_backward_dev`, `chunked_lm_head_dev`; their bodies, GPU training image only; the host image refuses them
# in the device-array words). Word layouts in training/optimizer_native_extra.mojo.
comptime OPT_NATIVE_LINEAR_FORWARD_DEV = 28
comptime OPT_NATIVE_LINEAR_BACKWARD_DEV = 29
comptime OPT_NATIVE_RMS_NORM_FORWARD_DEV = 30
comptime OPT_NATIVE_RMS_NORM_BACKWARD_DEV = 31
comptime OPT_NATIVE_EMBEDDING_FORWARD_DEV = 32
comptime OPT_NATIVE_EMBEDDING_BACKWARD_DEV = 33
comptime OPT_NATIVE_CHUNKED_LM_HEAD_DEV = 34
comptime OPT_NATIVE_COUNT = 35


struct OptimizerStepCall(Movable):
    var request: PublicStep
    var result: PublicStepOut
    var operation: Int
    var tensor: Int
    var handle: Int
    var value: Int

    def __init__(out self, var request: PublicStep, operation: Int = 0, tensor: Int = 0):
        self.request = request^
        self.result = PublicStepOut(0, -1, False, False, Float32(0), Float32(0), Float32(0), -1, False)
        self.operation = operation
        self.tensor = tensor
        self.handle = -1
        self.value = 0


struct OptimizerClipCall(Movable):
    var addresses: List[Int]
    var nbytes: List[Int]
    var maximum: Float32
    var norm: Float32
    var coefficient: Float32
    # lane w642 (N4): clip_grad_norm_'s error_if_nonfinite (True: a non-finite total norm raises; False, torch's
    # default: the gradients are scaled all the same)
    var refuse_nonfinite: Bool
    # lane w701b: `addresses` are device memory of this column (the caller's CUDA / ROCm gradients)
    var on_device: Bool

    def __init__(
        out self, var addresses: List[Int], var nbytes: List[Int], maximum: Float32, refuse_nonfinite: Bool = True,
        on_device: Bool = False,
    ):
        self.on_device = on_device
        self.addresses = addresses^
        self.nbytes = nbytes^
        self.maximum = maximum
        self.norm = 0
        self.coefficient = 0
        self.refuse_nonfinite = refuse_nonfinite


@fieldwise_init
struct OptimizerAccumulateCall(Movable):
    var addresses: List[Int]
    var nbytes: List[Int]
    var destinations: List[Int]
    var count: Int
    var tokens: Int


def optimizer_native_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int) raises:
    if operation < 0 or operation >= OPT_NATIVE_VENDOR or result == 0:
        raise Error("native optimizer: unknown operation or missing result storage")
    var addresses = 1 if operation <= OPT_NATIVE_ACCUMULATE else 0
    var integers = 4 if operation == OPT_NATIVE_DOWNLOAD or operation == OPT_NATIVE_UPLOAD else (
        3 if operation == OPT_NATIVE_UPLOAD_DEVICE or operation == OPT_NATIVE_DOWNLOAD_DEVICE else (
        1 if operation == OPT_NATIVE_OPEN or operation == OPT_NATIVE_CLOSE or operation == OPT_NATIVE_FREE_DEVICE
            or operation == OPT_NATIVE_ALLOCATE_DEVICE else 0))
    if na != addresses or np != integers or nf != 0:
        raise Error("native optimizer: request span counts differ from the operation")
    if (na > 0 and aa == 0) or (np > 0 and pp == 0):
        raise Error("native optimizer: missing request span")
    if na > 0 and MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[] == 0:
        raise Error("native optimizer: missing typed request")


def optimizer_native_dispatch[K: OptKernels](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        optimizer_native_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var value = 0
        if operation == OPT_NATIVE_STEP:
            var call = MutPointer[OptimizerStepCall, MutUntrackedOrigin](unsafe_from_address=a[])
            var produced = K.step(call[].request)
            call[].result = produced
        elif operation == OPT_NATIVE_IO:
            var call = MutPointer[OptimizerStepCall, MutUntrackedOrigin](unsafe_from_address=a[])
            var produced = K.io(call[].request, call[].operation, call[].tensor)
            call[].handle = produced[0]
            call[].value = produced[1]
        elif operation == OPT_NATIVE_CLIP:
            var call = MutPointer[OptimizerClipCall, MutUntrackedOrigin](unsafe_from_address=a[])
            var produced = K.clip(call[].addresses, call[].nbytes, call[].maximum, call[].refuse_nonfinite,
                                  call[].on_device)
            call[].norm = produced[0]
            call[].coefficient = produced[1]
        elif operation == OPT_NATIVE_ACCUMULATE:
            var call = MutPointer[OptimizerAccumulateCall, MutUntrackedOrigin](unsafe_from_address=a[])
            value = K.accumulate(call[].addresses, call[].nbytes, call[].destinations, call[].count, call[].tokens)
        elif operation == OPT_NATIVE_DOWNLOAD:
            value = K.download(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
        elif operation == OPT_NATIVE_UPLOAD:
            value = K.upload(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
        elif operation == OPT_NATIVE_OPEN:
            value = K.open(p[unsafe_offset=0])
        elif operation == OPT_NATIVE_CLOSE:
            value = K.close(p[unsafe_offset=0])
        elif operation == OPT_NATIVE_FREE_DEVICE:
            value = K.free_device(p[unsafe_offset=0])
        elif operation == OPT_NATIVE_HOST:
            value = Int(K.is_host())
        elif operation == OPT_NATIVE_MODE:
            value = 1 if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else 0
        elif operation == OPT_NATIVE_DEVICE_AVAILABLE:
            value = Int(K.device_available())
        else:
            if not K.device_available():
                if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
                    # The fast binary: the family's by-name sentence
                    # (bindings/mojolearn/_backend.py `no_fast_kernels`).
                    raise Error("RuntimeError: this build has no fast kernels for training device arrays; "
                                + "use numeric_mode='identical'")
                raise Error("RuntimeError: this build has no training device arrays (identical GPU builds only)")
            if operation == OPT_NATIVE_ALLOCATE_DEVICE:
                value = K.allocate_device(p[unsafe_offset=0])
            elif operation == OPT_NATIVE_UPLOAD_DEVICE:
                optimizer_device_transfer_span(p[unsafe_offset=1], p[unsafe_offset=2])
                value = K.upload_device(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
            else:
                optimizer_device_transfer_span(p[unsafe_offset=1], p[unsafe_offset=2])
                value = K.download_device(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


@fieldwise_init
struct OptimizerNativeDriver(Copyable, Movable):
    var entry: NativeDescriptorCall
    var host: Bool

    def step(self, var request: PublicStep) raises -> PublicStepOut:
        var calls = List[OptimizerStepCall]()
        calls.append(OptimizerStepCall(request^))
        _ = native_descriptor_call(self.entry, OPT_NATIVE_STEP, [Int(MutPointer(to=calls[0]))], [], [])
        return calls[0].result

    def io(self, var request: PublicStep, operation: Int, tensor: Int) raises -> Tuple[Int, Int]:
        var calls = List[OptimizerStepCall]()
        calls.append(OptimizerStepCall(request^, operation, tensor))
        _ = native_descriptor_call(self.entry, OPT_NATIVE_IO, [Int(MutPointer(to=calls[0]))], [], [])
        return (calls[0].handle, calls[0].value)

    def clip(
        self, var addresses: List[Int], var nbytes: List[Int], maximum: Float32, refuse_nonfinite: Bool = True,
    ) raises -> Tuple[Float32, Float32]:
        var calls = List[OptimizerClipCall]()
        calls.append(OptimizerClipCall(addresses^, nbytes^, maximum, refuse_nonfinite))
        _ = native_descriptor_call(self.entry, OPT_NATIVE_CLIP, [Int(MutPointer(to=calls[0]))], [], [])
        return (calls[0].norm, calls[0].coefficient)

    def accumulate(self, var addresses: List[Int], var nbytes: List[Int], var destinations: List[Int], count: Int, tokens: Int) raises -> Int:
        var calls = List[OptimizerAccumulateCall]()
        calls.append(OptimizerAccumulateCall(addresses^, nbytes^, destinations^, count, tokens))
        var value = native_descriptor_call(self.entry, OPT_NATIVE_ACCUMULATE, [Int(MutPointer(to=calls[0]))], [], [])
        _ = calls^
        return value

    def download(self, handle: Int, m: Int, v: Int, count: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_DOWNLOAD, [], [handle, m, v, count], [])

    def upload(self, handle: Int, m: Int, v: Int, count: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_UPLOAD, [], [handle, m, v, count], [])

    def open(self, count: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_OPEN, [], [count], [])

    def close(self, handle: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_CLOSE, [], [handle], [])

    def free_device(self, handle: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_FREE_DEVICE, [], [handle], [])

    def device_available(self) raises -> Bool:
        return native_descriptor_call(self.entry, OPT_NATIVE_DEVICE_AVAILABLE, [], [], []) != 0

    def allocate_device(self, count: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_ALLOCATE_DEVICE, [], [count], [])

    def upload_device(self, handle: Int, address: Int, count: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_UPLOAD_DEVICE, [], [handle, address, count], [])

    def download_device(self, handle: Int, address: Int, count: Int) raises -> Int:
        return native_descriptor_call(self.entry, OPT_NATIVE_DOWNLOAD_DEVICE, [], [handle, address, count], [])
