# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed calls to existing scaler and preprocessing program kernels."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

@fieldwise_init
struct ScalerFitRequest(Copyable, Movable):
    var source: Int
    var dst: Int
    var rows: Int
    var features: Int
    var with_mean: Bool
    var with_std: Bool
    var direct: Bool

@fieldwise_init
struct ScalerTransformRequest(Copyable, Movable):
    var source: Int
    var mean: Int
    var scale: Int
    var dst: Int
    var rows: Int
    var features: Int
    var inverse: Bool
    var with_mean: Bool
    var with_std: Bool
    var direct: Bool

@fieldwise_init
struct MinMaxFitRequest(Copyable, Movable):
    var source: Int
    var dst: Int
    var rows: Int
    var features: Int
    var lower: Float32
    var upper: Float32
    var direct: Bool

@fieldwise_init
struct MinMaxTransformRequest(Copyable, Movable):
    var source: Int
    var scale: Int
    var offset: Int
    var dst: Int
    var rows: Int
    var features: Int
    var inverse: Bool
    var clip: Bool
    var lower: Float32
    var upper: Float32
    var direct: Bool

@fieldwise_init
struct ScalerFitTransformRequest(Copyable, Movable):
    """fit then transform on ONE upload of X (both scalers): `stats` the
    fitted rows (StandardScaler 3 x d, MinMaxScaler the kernel's 5 x d),
    `dst` the n x d transform. StandardScaler reads with_mean / with_std,
    MinMaxScaler clip / lower / upper."""
    var source: Int
    var stats: Int
    var dst: Int
    var rows: Int
    var features: Int
    var with_mean: Bool
    var with_std: Bool
    var clip: Bool
    var lower: Float32
    var upper: Float32

@fieldwise_init
struct PrepProgramRequest(Copyable, Movable):
    var arena: Int
    var words: Int
    var program: Int
    var stages: Int

# The operations of `scaler_native_v1` (lane scaler-typed-core, 2026-11-12:
# MinMax fit/transform added as 4 and 5; 0-3 unchanged), SCALER_OP_COUNT of
# them; the scalers' route rows name the entry.
comptime SCALER_OP_MODE = 0
comptime SCALER_OP_DIRECT = 1
comptime SCALER_OP_FIT = 2
comptime SCALER_OP_TRANSFORM = 3
comptime SCALER_OP_MINMAX_FIT = 4
comptime SCALER_OP_MINMAX_TRANSFORM = 5
# 6 and 7 (lane ma-pub-transform, 2026-11-21): the combined fit_transform
# exports the preprocessing image already had as Python bindings
# (`standard_fit_transform`, `minmax_fit_transform`), on the typed entry so a
# member fit that wants the transform makes the door's ONE call (one upload
# of X). Value 1 both written, 0 nothing written (X nonfinite: the caller's
# two-step route; always 0 on the host column, which has no direct route),
# -1 the rows written and the transform overflowed.
comptime SCALER_OP_STANDARD_FIT_TRANSFORM = 6
comptime SCALER_OP_MINMAX_FIT_TRANSFORM = 7
# 8 and 9 (lane vdf-scope-neural2, 2026-11-24): THE RESIDENT ROUTE of the
# scaler members. X is a slot of the GPU image's preprocessing member store
# (x_prep/prep_member_store.mojo: a fold taken on the device), read in
# place by the direct fit / transform bodies. FIT_SLOT a: [dst] i: [slot, n,
# d, minmax, with_mean, with_std] f: [lower, upper] -> 1 written, 0 X
# nonfinite. TRANSFORM_SLOT a: [first, second, dst] (standard: mean, scale;
# minmax: scale, offset) i: [slot, n, d, minmax, inverse, with_mean, with_std,
# clip] f: [lower, upper] -> 1 written, 0 overflow, -1 X nonfinite. The host
# column has no store and refuses both.
comptime SCALER_OP_FIT_SLOT = 8
comptime SCALER_OP_TRANSFORM_SLOT = 9
# 10 (lane w1142): THE COLUMN BLOCKS of a fit over several devices
# (preprocessing/column_blocks_device.mojo). COLUMN_BLOCKS a: [x, the blocks'
# first columns, their widths, their devices, the slots written: Ints] i: [n, d,
# blocks, the room's cells] -> the words staged between two AMD devices. The
# slots from the first block its device has no memory for on are left as they
# were. The host column refuses it.
comptime SCALER_OP_COLUMN_BLOCKS = 10
comptime SCALER_OP_COUNT = 11

#: `call.flags` of a scaler member's FIT (lane w1142; bit 2^48, read by this
#: member alone: core/member_abi.mojo THE FIT FLAG TABLE): the hand-off X names
#: a slot of the member store on the calling thread's device
#: (SCALER_OP_COLUMN_BLOCKS), not one of the hand-off store; the caller frees it.
comptime SCALER_FIT_COLUMN_BLOCK = 281474976710656

trait ScalerNativeKernels:
    @staticmethod
    def mode() raises -> Int: ...
    @staticmethod
    def direct() raises -> Int: ...
    @staticmethod
    def fit(request: ScalerFitRequest) raises -> Int: ...
    @staticmethod
    def transform(request: ScalerTransformRequest) raises -> Int: ...
    @staticmethod
    def minmax_fit(request: MinMaxFitRequest) raises -> Int: ...
    @staticmethod
    def minmax_transform(request: MinMaxTransformRequest) raises -> Int: ...
    @staticmethod
    def standard_fit_transform(request: ScalerFitTransformRequest) raises -> Int: ...
    @staticmethod
    def minmax_fit_transform(request: ScalerFitTransformRequest) raises -> Int: ...
    @staticmethod
    def fit_slot(slot: Int, n: Int, d: Int, minmax: Bool, with_mean: Int, with_std: Int, lower: Float32,
                 upper: Float32, dst: Int) raises -> Int: ...
    @staticmethod
    def transform_slot(slot: Int, n: Int, d: Int, minmax: Bool, inverse: Int, with_mean: Int, with_std: Int,
                       clip: Int, lower: Float32, upper: Float32, first: Int, second: Int, dst: Int) raises -> Int: ...
    @staticmethod
    def column_blocks(x: Int, first: Int, width: Int, devices: Int, slots: Int, n: Int, d: Int, blocks: Int,
                      cells: Int) raises -> Int: ...

trait PrepProgramKernels:
    @staticmethod
    def mode() raises -> Int: ...
    @staticmethod
    def run(request: PrepProgramRequest) raises: ...

@fieldwise_init
struct ScalerDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: ScalerFitRequest) raises -> Int:
        var a: Array[Int, 2] = [r.source, r.dst]
        var p: Array[Int, 5] = [r.rows, r.features, Int(r.with_mean), Int(r.with_std), Int(r.direct)]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, 2, a, p, f)

    def transform(self, r: ScalerTransformRequest) raises -> Int:
        var a: Array[Int, 4] = [r.source, r.mean, r.scale, r.dst]
        var p: Array[Int, 6] = [r.rows, r.features, Int(r.inverse), Int(r.with_mean), Int(r.with_std), Int(r.direct)]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, 3, a, p, f)

    def minmax_fit(self, r: MinMaxFitRequest) raises -> Int:
        var a: Array[Int, 2] = [r.source, r.dst]
        var p: Array[Int, 3] = [r.rows, r.features, Int(r.direct)]
        var f: Array[Float64, 2] = [Float64(r.lower), Float64(r.upper)]
        return native_descriptor_call_fixed(self.entry, SCALER_OP_MINMAX_FIT, a, p, f)

    def minmax_transform(self, r: MinMaxTransformRequest) raises -> Int:
        var a: Array[Int, 4] = [r.source, r.scale, r.offset, r.dst]
        var p: Array[Int, 5] = [r.rows, r.features, Int(r.inverse), Int(r.clip), Int(r.direct)]
        var f: Array[Float64, 2] = [Float64(r.lower), Float64(r.upper)]
        return native_descriptor_call_fixed(self.entry, SCALER_OP_MINMAX_TRANSFORM, a, p, f)

@fieldwise_init
struct PrepProgramDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def mode(self) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, 0, a, p, f)

    def run(self, r: PrepProgramRequest) raises:
        var a: Array[Int, 2] = [r.arena, r.program]
        var p: Array[Int, 2] = [r.words, r.stages]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, 1, a, p, f)


def scaler_native_v1[K: ScalerNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        var floats = 2 if (operation == SCALER_OP_MINMAX_FIT or operation == SCALER_OP_MINMAX_TRANSFORM
                           or operation == SCALER_OP_MINMAX_FIT_TRANSFORM or operation == SCALER_OP_FIT_SLOT
                           or operation == SCALER_OP_TRANSFORM_SLOT) else 0
        if result == 0 or nf != floats or (floats != 0 and ff == 0):
            raise Error("scaler native ABI: invalid result or scalar envelope")
        var value = 0
        if operation == 0 or operation == 1:
            if na != 0 or np != 0:
                raise Error("scaler native ABI: metadata takes no arguments")
            value = K.mode() if operation == 0 else K.direct()
        elif operation == 2:
            if na != 2 or np != 5 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid fit envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            value = K.fit(ScalerFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3] != 0, p[unsafe_offset=4] != 0))
        elif operation == 3:
            if na != 4 or np != 6 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid transform envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            value = K.transform(ScalerTransformRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3] != 0, p[unsafe_offset=4] != 0, p[unsafe_offset=5] != 0))
        elif operation == SCALER_OP_MINMAX_FIT:
            if na != 2 or np != 3 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid minmax fit envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.minmax_fit(MinMaxFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), p[unsafe_offset=2] != 0))
        elif operation == SCALER_OP_MINMAX_TRANSFORM:
            if na != 4 or np != 5 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid minmax transform envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.minmax_transform(MinMaxTransformRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3] != 0,
                                                              Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), p[unsafe_offset=4] != 0))
        elif operation == SCALER_OP_STANDARD_FIT_TRANSFORM:
            if na != 3 or np != 4 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid fit_transform envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            value = K.standard_fit_transform(ScalerFitTransformRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0,
                                                                       p[unsafe_offset=3] != 0, False, Float32(0), Float32(1)))
        elif operation == SCALER_OP_MINMAX_FIT_TRANSFORM:
            if na != 3 or np != 3 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid minmax fit_transform envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.minmax_fit_transform(ScalerFitTransformRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], True, True,
                                                                     p[unsafe_offset=2] != 0, Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1])))
        elif operation == SCALER_OP_FIT_SLOT:
            if na != 1 or np != 6 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid slot fit envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            if a[unsafe_offset=0] == 0 or p[unsafe_offset=0] < 0:
                raise Error("scaler native ABI: invalid slot fit buffers")
            value = K.fit_slot(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3] != 0, p[unsafe_offset=4], p[unsafe_offset=5], Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), a[unsafe_offset=0])
        elif operation == SCALER_OP_TRANSFORM_SLOT:
            if na != 3 or np != 8 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid slot transform envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0 or a[unsafe_offset=2] == 0 or p[unsafe_offset=0] < 0:
                raise Error("scaler native ABI: invalid slot transform buffers")
            value = K.transform_slot(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3] != 0, p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], Float32(f[unsafe_offset=0]),
                                     Float32(f[unsafe_offset=1]), a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2])
        elif operation == SCALER_OP_COLUMN_BLOCKS:
            if na != 5 or np != 4 or aa == 0 or pp == 0:
                raise Error("scaler native ABI: invalid column blocks envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            value = K.column_blocks(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4],
                                    p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
        else:
            raise Error("scaler native ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def prep_program_v1[K: PrepProgramKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0 or nf != 0:
            raise Error("prep program ABI: invalid result or scalar envelope")
        var value = 0
        if operation == 0:
            if na != 0 or np != 0:
                raise Error("prep program ABI: metadata takes no arguments")
            value = K.mode()
        elif operation == 1:
            if na != 2 or np != 2 or aa == 0 or pp == 0:
                raise Error("prep program ABI: invalid program envelope")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0 or p[unsafe_offset=0] < 0 or p[unsafe_offset=1] < 0:
                raise Error("x_prep: invalid program buffers")
            K.run(PrepProgramRequest(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1]))
            value = p[unsafe_offset=1]
        else:
            raise Error("prep program ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
