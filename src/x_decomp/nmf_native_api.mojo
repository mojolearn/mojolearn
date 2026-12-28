# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed NMF options, native execution requests and fixed descriptor ABI."""
from x_decomp.nmf import NmfArgs
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
# the table codes and their count live together in the leaf (the decomposition rows read the count; one table,
# one module: tools/ops/check_hand_numbers.py)
from x_decomp.nmf_native_words import (
    NMF_NATIVE_COUNT, NMF_MODE, NMF_VENDOR, NMF_CAPABILITIES, NMF_FIT, NMF_INVERSE, NMF_BATCH,
)
from x_decomp.nmf_batch_words import NmfBatchArgs

comptime NMF_NATIVE_ABI = "mojolearn.nmf.native.v1"
comptime NMF_CAP_FIT = 1
comptime NMF_CAP_INVERSE = 2


@fieldwise_init
struct NMFOptions(Copyable, Movable):
    var beta: Float64
    var solver: Int


@fieldwise_init
struct NMFRegularization(Copyable, Movable):
    var l1w: Float64
    var l1h: Float64
    var l2w: Float64
    var l2h: Float64


def nmf_regularization(rows: Int, features: Int, alpha_w: Float64, alpha_h: Float64,
                       l1_ratio: Float64) -> NMFRegularization:
    # Preserve the old boundary's binary64 products and grouping exactly.
    var d = Float64(features)
    var n = Float64(rows)
    return NMFRegularization(d * alpha_w * l1_ratio, n * alpha_h * l1_ratio,
        d * alpha_w * (1.0 - l1_ratio), n * alpha_h * (1.0 - l1_ratio))


@fieldwise_init
struct NMFFitRequest(Copyable, Movable):
    var source: Int
    var w_initial: Int
    var h_initial: Int
    var w_output: Int
    var h_output: Int
    var rows: Int
    var features: Int
    var components: Int
    var initialization: Int
    var solver: Int
    var args: NmfArgs
    var test_finite: Bool


@fieldwise_init
struct NMFFitResult(Copyable, Movable):
    var iterations: Int
    var error: Float64
    var finite: Int
    # the solver loop's nanoseconds (core/fit_loop_clock.mojo; `fit_loop_`)
    var loop_ns: Int


@fieldwise_init
struct NMFInverseRequest(Copyable, Movable):
    var source: Int
    var components: Int
    var dst: Int
    var rows: Int
    var features: Int
    var count: Int


@fieldwise_init
struct NMFBatchRequest(Copyable, Movable):
    """One MiniBatchNMF request (lane w736), `what` its kind (x_decomp/nmf_batch_words.mojo NMF_BATCH_*). `source` X as
    NMFFitRequest's; `w_initial` / `h_initial` the given start (0: none; NEXT and SOLVE: `h_initial` the fitted H);
    `w_output` W's store (0: not wanted); `h_output`, `numerator` and `denominator` (components x features) H and its
    two accumulators, which NEXT also reads (`numerator`, `denominator`); all 0 for SOLVE."""
    var source: Int
    var w_initial: Int
    var h_initial: Int
    var w_output: Int
    var h_output: Int
    var numerator: Int
    var denominator: Int
    var rows: Int
    var features: Int
    var components: Int
    var initialization: Int
    var what: Int
    var seed: Int
    var test_finite: Bool
    var args: NmfBatchArgs


@fieldwise_init
struct NMFBatchResult(Copyable, Movable):
    var steps: Int
    var error: Float64
    var finite: Int


trait NMFNativeKernels:
    @staticmethod
    def mode() -> Int: ...
    @staticmethod
    def vendor() -> Int: ...
    @staticmethod
    def capabilities() -> Int: ...
    @staticmethod
    def fit(request: NMFFitRequest) raises -> NMFFitResult: ...
    @staticmethod
    def inverse(request: NMFInverseRequest) raises: ...
    @staticmethod
    def batch(request: NMFBatchRequest) raises -> NMFBatchResult: ...


def nmf_native_dispatch[K: NMFNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("NMF native ABI: missing result span")
        var value = 0
        if operation >= NMF_MODE and operation <= NMF_CAPABILITIES:
            if na != 0 or np != 0 or nf != 0:
                raise Error("NMF native ABI: metadata takes no arguments")
            if operation == NMF_MODE:
                value = K.mode()
            elif operation == NMF_VENDOR:
                value = K.vendor()
            else:
                value = K.capabilities()
        elif operation == NMF_FIT:
            if na != 8 or np != 10 or nf != 6 or aa == 0 or pp == 0 or ff == 0:
                raise Error("NMF native ABI: fit requires 8 addresses, 10 integers and 6 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            if a[unsafe_offset=5] == 0 or a[unsafe_offset=6] == 0:
                raise Error("NMF native ABI: missing fit output spans")
            # address 7: THE FIT HISTORY (NmfArgs.history, lane w530-t11b; 0: none)
            var args = NmfArgs(f[unsafe_offset=0], p[unsafe_offset=5] != 0, p[unsafe_offset=6], f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3], f[unsafe_offset=4], f[unsafe_offset=5], p[unsafe_offset=7] != 0, p[unsafe_offset=8], a[unsafe_offset=7])
            var answer = K.fit(NMFFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4],
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], args^, p[unsafe_offset=9] != 0))
            var words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])
            words[unsafe_offset=0] = answer.iterations
            words[unsafe_offset=1] = answer.finite
            words[unsafe_offset=2] = answer.loop_ns
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=6])[] = answer.error
        elif operation == NMF_INVERSE:
            if na != 3 or np != 3 or nf != 0 or aa == 0 or pp == 0:
                raise Error("NMF native ABI: inverse requires 3 addresses and 3 integers")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            K.inverse(NMFInverseRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2]))
            value = p[unsafe_offset=0]
        elif operation == NMF_BATCH:
            if na != 9 or np != 13 or nf != 6 or aa == 0 or pp == 0 or ff == 0:
                raise Error("NMF native ABI: a mini-batch request requires 9 addresses, 13 integers and 6 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            if a[unsafe_offset=7] == 0 or a[unsafe_offset=8] == 0:
                raise Error("NMF native ABI: missing mini-batch output spans")
            var args = NmfBatchArgs(f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3], f[unsafe_offset=4], f[unsafe_offset=5], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10] != 0, p[unsafe_offset=11], p[unsafe_offset=12])
            var answer = K.batch(NMFBatchRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6],
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6] != 0, args^))
            var words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=7])
            words[unsafe_offset=0] = answer.steps
            words[unsafe_offset=1] = answer.finite
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=8])[] = answer.error
        else:
            raise Error("NMF native ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


@fieldwise_init
struct NMFNativeDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: NMFFitRequest) raises -> NMFFitResult:
        var words = List[Int](length=3, fill=0)
        var error = List[Float64](length=1, fill=0.0)
        var a: Array[Int, 8] = [r.source, r.w_initial, r.h_initial, r.w_output, r.h_output,
            Int(words.unsafe_ptr()), Int(error.unsafe_ptr()), r.args.history]
        var p: Array[Int, 10] = [r.rows, r.features, r.components, r.initialization, r.solver,
            Int(r.args.update_h), r.args.max_iter, Int(r.args.shuffle), r.args.seed, Int(r.test_finite)]
        var f: Array[Float64, 6] = [r.args.beta, r.args.tol, r.args.l1w, r.args.l1h, r.args.l2w, r.args.l2h]
        _ = native_descriptor_call_fixed(self.entry, NMF_FIT, a, p, f)
        return NMFFitResult(words[0], error[0], words[1], words[2])

    def inverse(self, r: NMFInverseRequest) raises:
        var a: Array[Int, 3] = [r.source, r.components, r.dst]
        var p: Array[Int, 3] = [r.rows, r.features, r.count]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, NMF_INVERSE, a, p, f)

    def batch(self, r: NMFBatchRequest) raises -> NMFBatchResult:
        var words = List[Int](length=2, fill=0)
        var error = List[Float64](length=1, fill=0.0)
        var a: Array[Int, 9] = [r.source, r.w_initial, r.h_initial, r.w_output, r.h_output, r.numerator,
            r.denominator, Int(words.unsafe_ptr()), Int(error.unsafe_ptr())]
        var p: Array[Int, 13] = [r.rows, r.features, r.components, r.initialization, r.what, r.seed,
            Int(r.test_finite), r.args.max_iter, r.args.batch, r.args.max_no_improvement, Int(r.args.fresh),
            r.args.fresh_iter, r.args.solve_iter]
        var f: Array[Float64, 6] = [r.args.beta, r.args.tol, r.args.alpha_w, r.args.alpha_h, r.args.l1_ratio,
            r.args.rho]
        _ = native_descriptor_call_fixed(self.entry, NMF_BATCH, a, p, f)
        return NMFBatchResult(words[0], error[0], words[1])
