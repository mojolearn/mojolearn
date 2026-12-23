# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a function or an optimizer writes into a CALLER'S DEVICE ARRAY (lane w701b; core/device_write.mojo, the schema's
"device_write"): the `out=` of special, its tails, fft and spatial.distance, clip_grad_norm_'s gradients and the
optimizers' parameters, each through its public path (the function call's body with the table's own route row; the
optimizer member as the C library drives it), given the record core/dlpack_in.mojo makes of a CUDA / ROCm tensor.

THE EXPECTED VALUES, by hand:
  expit(x) = 1 / (1 + e^-x): 0 -> 1/2, +inf -> 1, -inf -> 0, NaN -> NaN, whose word is the one of core/nan_canon.mojo
    (float32 0x7FC00000, float64 0x7FF8000000000000) in an `identical` library.
  gammaincc(1, x) = e^-x (the exponential's survival): x = 0 -> 1, +inf -> 0; NaN -> NaN.
  fft of the unit impulse [1, 0, 0, 0] is 1 at every frequency (each output is the one product 1 * 1).
  fftn over no axes is its input: real words x as the pairs (x, +0) (SciPy returns x as complex).
  cdist of (0, 0) to (3, 4) and (0, 0): 5 and 0 (the 3-4-5 triangle), float64.
  clip_grad_norm_ (torch.nn.utils.clip_grad_norm_: g * min(1, max_norm / (norm + 1e-6))): g = (3), (4), max_norm 10: the
    norm 5, under it, the coefficient 1, the gradients as they were; max_norm 1: 3/5 and 4/5 within 2e-6 (the 1e-6 of
    the denominator moves them by under 2e-7 and float32 rounds each step by under 6e-8 of the value). An infinite
    gradient with error_if_nonfinite=False: norm +inf, coefficient 0, so 1 * 0 = 0 and inf * 0 = NaN, the one NaN word;
    the infinite gradient is the SECOND of the list (the publishing pass once read a list's first item only).
  SGD(lr=0.5): p - 0.5 g; Lion(lr=0.25): the first step moves by 0.25 against sign(g): exact in binary.
The device cases run on a CUDA / ROCm column; the CPU column and Metal, which are never given a device tensor (refused:
nn_init_check.mojo), judge the host form of the non-finite clip.

Fault arms (tools/identity_lanes/native_faults.checks): core/sabotage/w701a_init_device_copy_dropped.patch (no device
array is written: the four out= tests FAIL), core/sabotage/w701b_nan_words_dropped.patch (the device publishing pass not
launched: NVIDIA's and AMD's own NaN words stay), training/sabotage/w701b_clip_nan_unpublished.patch (the clip's host
one not run: x86's NaN word stays), sequence/sabotage/w701b_caller_tensors_unstepped.patch (Lion steps nothing),
training/sabotage/w701b_caller_params_not_returned.patch (SGD steps the optimizer's own copy),
core/sabotage/w703b_array_unscale_skipped.patch and w703b_refused_unscale_written.patch (the GradScaler's test).
"""
from std.math import inf, nan
from std.memory import UnsafePointer, bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceBuffer
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU, VENDOR_CUDA, VENDOR_HIP
from core.device_write import DEVICE_ARRAY_BIT
from core.function_call import FunctionView
from core.function_route_type import FunctionRoute
from core.member_abi import (
    MemberCall, MemberPlan, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, MEMBER_VALUES_GIVEN,
)
from core.member_array_block import member_array_device_method
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_C64
from core.member_families import MEMBER_FAMILY_NN_OPTIM
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR
from core.member_state_table import member_state_mint, member_state_release  # lane w703b: a GradScaler's optimizer value
from core.nan_canon import NAN_CANON_ON, NAN_CANON_BITS, NAN_CANON_BITS64
from core.result_store import result_release
from metricsfn.function_rows_special_tails import fn_special_tails_route
from sequence.seq_context import sequence_ctx
from signal.function_rows_special import fn_special_route
from spatial.function_rows_distance import fn_distance_route
from training.function_rows_nn2b import fn_nn2b_route
from training.optim_member import (
    _optim_member, Q_BIND, Q_STEP, Q_STEP_ACCUMULATED, Q_ZERO_GRAD, Q_ADD_PARAM_GROUP, OPTIM_SGD, OPTIM_LION,
    OPTIM_RADAM, OPTIM_GRAD_SCALER, Q_STEP_DEVICE, Q_GS_UNSCALE, Q_GS_STEP, Q_GS_UPDATE,
)
from x_fft.device.fft_device import fft_run_device
from x_fft.fft_plan import fft_program_read, FFT_OP_TRANSFORM, FFT_OUT_ON_DEVICE
from x_fft.function_rows_fft import fn_fft_route
from checks.native_tests.function_plan_kit import routed_plan, function_table, plan_run
from checks.native_tests.kit import upload, upload_into
from checks.native_tests.testsuite_cases import require

#: a CUDA / ROCm column: the only ones a caller's device tensor reaches
comptime _TENSORS = not MEMBER_ROUTE_COLUMN_HOST and not TARGET_HAS_APPLE_GPU


def _record(address: Int, dtype: Int, item: Int, extents: List[Int]) -> List[Int64]:
    """The core's record of a C-order device tensor (core/dlpack_in.mojo `dlpack_describe`'s 22 words)."""
    var words = List[Int64](length=22, fill=Int64(0))
    words[0] = Int64(address)
    words[1] = Int64(dtype)
    words[2] = Int64(len(extents))
    words[3] = Int64(VENDOR_HIP if MEMBER_ROUTE_VENDOR == VENDOR_HIP else VENDOR_CUDA)
    var step = item
    for axis in range(len(extents) - 1, -1, -1):  # small-loop(the tensor's axes)
        words[6 + axis] = Int64(extents[axis])
        words[14 + axis] = Int64(step)
        step *= extents[axis]
    return words^


def _device_view(record: List[Int64], dtype: Int) -> FunctionView:
    """The view `mojolearn_function_call` hands the call body for a lowered device tensor."""
    return FunctionView(Int(record.unsafe_ptr()), 1, 0, dtype | DEVICE_ARRAY_BIT)


def _call(path: String, var route: FunctionRoute, keys: List[String], values: List[SchemaValue],
          array_keys: List[String], arrays: List[FunctionView]) raises:
    var plan = routed_plan(path, route^)
    result_release(plan_run(plan, keys, values, array_keys, arrays, List[FunctionView]()))


def _words[D: DType](mut buf: DeviceBuffer[D], n: Int) raises -> List[Scalar[D]]:
    """The device buffer's words, read back."""
    var back = List[Scalar[D]](length=n, fill=Scalar[D](0))
    var ctx = sequence_ctx()
    ctx.enqueue_copy(dst_ptr=back.unsafe_ptr(), src_buf=buf)
    ctx.synchronize()
    return back^


def _nan32(w: UInt32) -> Bool:
    comptime if NAN_CANON_ON:
        return w == NAN_CANON_BITS
    return (w & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


def _nan64(w: UInt64) -> Bool:
    comptime if NAN_CANON_ON:
        return w == NAN_CANON_BITS64
    return (w & UInt64(0x7FFFFFFFFFFFFFFF)) > UInt64(0x7FF0000000000000)


def test_special_out_on_the_device() raises:
    """expit(x, out=tensor) in float32 and float64 at 0, +inf, -inf, NaN."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var keys = List[String]()
        var values = List[SchemaValue]()
        var names: List[String] = [String("x"), String("out")]
        var x: List[Float32] = [0.0, inf[DType.float32](), -inf[DType.float32](), nan[DType.float32]()]
        var four: List[Int] = [4]
        var theirs = upload[DType.uint32](ctx, List[UInt32](length=4, fill=UInt32(0x41100000)))  # 9.0
        var record = _record(Int(theirs.unsafe_ptr()), MEMBER_F32, 4, four)
        var arrays: List[FunctionView] = [FunctionView(Int(x.unsafe_ptr()), 4, 0, MEMBER_F32),
                                          _device_view(record, MEMBER_F32)]
        _call("special.expit", fn_special_route(function_table("special.expit")), keys, values, names, arrays)
        var got = _words[DType.uint32](theirs, 4)
        require(got[0] == UInt32(0x3F000000) and got[1] == UInt32(0x3F800000) and got[2] == UInt32(0),
                "expit(0, inf, -inf) into a float32 tensor is not 1/2, 1, 0")
        require(_nan32(got[3]), "expit(NaN) into a float32 tensor is the word " + hex(Int(got[3])))
        var wide: List[Float64] = [0.0, inf[DType.float64](), -inf[DType.float64](), nan[DType.float64]()]
        var theirs64 = upload[DType.uint64](ctx, List[UInt64](length=4, fill=UInt64(7)))
        var record64 = _record(Int(theirs64.unsafe_ptr()), MEMBER_F64, 8, four)
        var arrays64: List[FunctionView] = [FunctionView(Int(wide.unsafe_ptr()), 4, 0, MEMBER_F64),
                                            _device_view(record64, MEMBER_F64)]
        _call("special.expit", fn_special_route(function_table("special.expit")), keys, values, names, arrays64)
        var got64 = _words[DType.uint64](theirs64, 4)
        require(got64[0] == UInt64(0x3FE0000000000000) and got64[1] == UInt64(0x3FF0000000000000)
                and got64[2] == UInt64(0), "expit(0, inf, -inf) into a float64 tensor is not 1/2, 1, 0")
        require(_nan64(got64[3]), "expit(NaN) into a float64 tensor is the word " + hex(Int(got64[3])))
        _ = theirs^  # named after the reads (AGENTS.md part 6)
        _ = theirs64^
        _ = len(record)
        _ = len(record64)
        _ = len(x)
        _ = len(wide)


def test_tails_out_on_the_device() raises:
    """gammaincc(1, x, out=tensor) = e^-x at x = 0, +inf, NaN, float64 and into a float32 tensor."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var keys = List[String]()
        var values = List[SchemaValue]()
        var names: List[String] = [String("a"), String("x"), String("out")]
        var one: List[Float64] = [1.0]
        var x: List[Float64] = [0.0, inf[DType.float64](), nan[DType.float64]()]
        var three: List[Int] = [3]
        var theirs = upload[DType.uint64](ctx, List[UInt64](length=3, fill=UInt64(7)))
        var record = _record(Int(theirs.unsafe_ptr()), MEMBER_F64, 8, three)
        var arrays: List[FunctionView] = [FunctionView(Int(one.unsafe_ptr()), 1, 0, MEMBER_F64),
                                          FunctionView(Int(x.unsafe_ptr()), 3, 0, MEMBER_F64),
                                          _device_view(record, MEMBER_F64)]
        var path = String("special.gammaincc")
        _call(path, fn_special_tails_route(function_table(path)), keys, values, names, arrays)
        var got = _words[DType.uint64](theirs, 3)
        require(got[0] == UInt64(0x3FF0000000000000) and got[1] == UInt64(0), "gammaincc(1, (0, inf)) is not 1, 0")
        require(_nan64(got[2]), "gammaincc(1, NaN) is the word " + hex(Int(got[2])))
        var narrow = upload[DType.uint32](ctx, List[UInt32](length=3, fill=UInt32(7)))
        var record32 = _record(Int(narrow.unsafe_ptr()), MEMBER_F32, 4, three)
        arrays[2] = _device_view(record32, MEMBER_F32)
        _call(path, fn_special_tails_route(function_table(path)), keys, values, names, arrays)
        var got32 = _words[DType.uint32](narrow, 3)
        require(got32[0] == UInt32(0x3F800000) and got32[1] == UInt32(0) and _nan32(got32[2]),
                "gammaincc(1, (0, inf, NaN)) into a float32 tensor is not 1, 0, NaN")
        _ = theirs^  # named after the reads (AGENTS.md part 6)
        _ = narrow^
        _ = len(record)
        _ = len(record32)
        _ = len(one)
        _ = len(x)


def test_fft_out_on_the_device() raises:
    """fft(impulse, out=complex64 tensor); fftn over no axes of a real array (its program given directly)."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var x: List[Float32] = [1.0, 0.0, 0.0, 0.0]
        var four: List[Int] = [4]
        var theirs = upload[DType.float32](ctx, List[Float32](length=8, fill=Float32(9.0)))
        var record = _record(Int(theirs.unsafe_ptr()), MEMBER_C64, 8, four)
        var names: List[String] = [String("x"), String("out")]
        var arrays: List[FunctionView] = [FunctionView(Int(x.unsafe_ptr()), 4, 0, MEMBER_F32),
                                          _device_view(record, MEMBER_C64)]
        _call("fft.fft", fn_fft_route(function_table("fft.fft")), List[String](), List[SchemaValue](), names, arrays)
        var got = _words[DType.float32](theirs, 8)
        for k in range(4):  # small-loop(four frequencies)
            require(got[2 * k] == Float32(1.0) and got[2 * k + 1] == Float32(0.0), "fft of the unit impulse at "
                + String(k) + " is (" + String(got[2 * k]) + ", " + String(got[2 * k + 1]) + ")")
        var y: List[Float32] = [1.5, -2.0]
        var pairs = upload[DType.float32](ctx, List[Float32](length=4, fill=Float32(9.0)))
        # transform: op, in, out, in_real, out_real, pre_conj, post_conj, rank 1, no pass, dims (2)
        var program: List[Int64] = [
            Int64(FFT_OP_TRANSFORM | FFT_OUT_ON_DEVICE), Int64(Int(y.unsafe_ptr())), Int64(Int(pairs.unsafe_ptr())),
            Int64(1), Int64(0), Int64(0), Int64(0), Int64(1), Int64(0), Int64(2),
        ]
        fft_run_device(fft_program_read(Int(program.unsafe_ptr()), len(program)))
        var back = _words[DType.float32](pairs, 4)
        require(back[0] == Float32(1.5) and back[1] == Float32(0.0) and back[2] == Float32(-2.0)
                and back[3] == Float32(0.0), "fftn over no axes is not its input as (x, 0) pairs")
        _ = theirs^  # named after the reads (AGENTS.md part 6)
        _ = pairs^
        _ = len(program)
        _ = len(record)
        _ = len(x)
        _ = len(y)


def test_cdist_out_on_the_device() raises:
    """cdist((0, 0); (3, 4), (0, 0), out=float64 tensor) = 5, 0."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var xa: List[Float32] = [0.0, 0.0]
        var xb: List[Float32] = [3.0, 4.0, 0.0, 0.0]
        var shape: List[Int] = [1, 2]
        var theirs = upload[DType.uint64](ctx, List[UInt64](length=2, fill=UInt64(7)))
        var record = _record(Int(theirs.unsafe_ptr()), MEMBER_F64, 8, shape)
        var names: List[String] = [String("XA"), String("XB"), String("out")]
        var arrays: List[FunctionView] = [FunctionView(Int(xa.unsafe_ptr()), 1, 2, MEMBER_F32),
                                          FunctionView(Int(xb.unsafe_ptr()), 2, 2, MEMBER_F32),
                                          _device_view(record, MEMBER_F64)]
        var path = String("spatial.distance.cdist")
        _call(path, fn_distance_route(function_table(path)), List[String](), List[SchemaValue](), names, arrays)
        var got = _words[DType.uint64](theirs, 2)
        require(got[0] == UInt64(0x4014000000000000) and got[1] == UInt64(0), "cdist into a float64 tensor is not 5, 0")
        _ = theirs^  # named after the reads (AGENTS.md part 6)
        _ = len(record)
        _ = len(xa)
        _ = len(xb)


def _clip(arrays: List[FunctionView], max_norm: Float64) raises:
    """clip_grad_norm_(two gradients, max_norm) with torch's default error_if_nonfinite=False."""
    var keys: List[String] = [String("max_norm")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, max_norm, String("")))
    var names: List[String] = [String("grads"), String("grads")]
    _call("clip_grad_norm_", fn_nn2b_route(function_table("clip_grad_norm_")), keys, values, names, arrays)


def test_clip_of_an_infinite_gradient() raises:
    """clip_grad_norm_ of host gradients (1), (+inf): 0 and the one NaN word, on every column."""
    var g0: List[Float32] = [1.0]
    var g1: List[Float32] = [inf[DType.float32]()]
    var arrays: List[FunctionView] = [FunctionView(Int(g0.unsafe_ptr()), 1, 0, MEMBER_F32),
                                      FunctionView(Int(g1.unsafe_ptr()), 1, 0, MEMBER_F32)]
    _clip(arrays, 1.0)
    require(g0[0] == Float32(0.0), "1 clipped by an infinite norm is " + String(g0[0]))
    var w = bitcast[DType.uint32](g1[0])
    require(_nan32(w), "+inf clipped by an infinite norm is the word " + hex(Int(w)))
    _ = len(g0)  # written through their addresses
    _ = len(g1)


def test_clip_on_the_device() raises:
    """clip_grad_norm_ of two device gradients: under the norm, over it, and an infinite one; one device and one host
    gradient refused."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var one: List[Int] = [1]
        var a: List[Float32] = [3.0, 3.0, 1.0]
        var b: List[Float32] = [4.0, 4.0, inf[DType.float32]()]
        var bounds: List[Float64] = [10.0, 1.0, 1.0]
        for case_at in range(3):  # small-loop(three clips)
            var g0 = upload[DType.float32](ctx, List[Float32](length=1, fill=a[case_at]))
            var g1 = upload[DType.float32](ctx, List[Float32](length=1, fill=b[case_at]))
            var r0 = _record(Int(g0.unsafe_ptr()), MEMBER_F32, 4, one)
            var r1 = _record(Int(g1.unsafe_ptr()), MEMBER_F32, 4, one)
            var arrays: List[FunctionView] = [_device_view(r0, MEMBER_F32), _device_view(r1, MEMBER_F32)]
            _clip(arrays, bounds[case_at])
            var x = _words[DType.float32](g0, 1)[0]
            var y = _words[DType.float32](g1, 1)[0]
            if case_at == 0:
                require(x == Float32(3.0) and y == Float32(4.0), "a norm of 5 under max_norm 10 moved the gradients")
            elif case_at == 1:
                require(abs(x - Float32(0.6)) < Float32(2e-6) and abs(y - Float32(0.8)) < Float32(2e-6),
                        "(3, 4) clipped to 1 is (" + String(x) + ", " + String(y) + ")")
            else:
                var w = bitcast[DType.uint32](y)
                require(x == Float32(0.0) and _nan32(w), "an infinite norm gives " + String(x) + " and the word "
                    + hex(Int(w)))
            _ = g0^  # named after the reads (AGENTS.md part 6)
            _ = g1^
            _ = len(r0)
            _ = len(r1)
        var host: List[Float32] = [4.0]
        var g = upload[DType.float32](ctx, List[Float32](length=1, fill=Float32(3.0)))
        var r = _record(Int(g.unsafe_ptr()), MEMBER_F32, 4, one)
        var mixed: List[FunctionView] = [_device_view(r, MEMBER_F32),
                                         FunctionView(Int(host.unsafe_ptr()), 1, 0, MEMBER_F32)]
        var said = String("")
        try:
            _clip(mixed, 1.0)
        except e:
            said = String(e)
        require(said.find("give them all on the device or all on the host") >= 0, "a mixed list said: " + said)
        _ = g^
        _ = len(r)
        _ = len(host)


# ---------------------------------------------------------------- the optimizers


def test_the_methods_that_take_a_device_tensor() raises:
    """core/member_array_block.mojo restates the member's query words: each is the method it names."""
    var takes: List[Int] = [Q_BIND, Q_STEP, Q_ZERO_GRAD, Q_ADD_PARAM_GROUP, Q_STEP_DEVICE, Q_GS_UNSCALE, Q_GS_STEP]
    for i in range(len(takes)):  # small-loop(seven methods; step_device over a model alone, lane w605)
        require(member_array_device_method(MEMBER_FAMILY_NN_OPTIM, takes[i]), "query " + String(takes[i])
            + " does not take a device tensor")
    require(not member_array_device_method(MEMBER_FAMILY_NN_OPTIM, Q_STEP_ACCUMULATED),
            "step_accumulated takes a device tensor")


def _admit(state: Int, query: Int, records: List[Int], n: Int) raises:
    """An admit method of the optimizer with one device tensor of `n` floats per record, its finals None."""
    var finals = List[SchemaValue]()
    finals.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    _admit_with(state, query, records, List[Int](length=len(records), fill=n), finals^)


def _admit_with(state: Int, query: Int, records: List[Int], sizes: List[Int], var finals: List[SchemaValue]) raises:
    """An admit method of the NN_OPTIM member with the device vectors of `records`, `sizes[i]` floats each."""
    var count = len(records)
    var ranks = List[Int64](length=count, fill=Int64(1))
    var extent = List[Int64](capacity=count)
    for i in range(count):  # small-loop(the call's few tensors)
        extent.append(Int64(sizes[i]))
    var shapes = List[Int](capacity=count)
    for i in range(count):  # small-loop(the call's few tensors: each its own extent word)
        shapes.append(Int(extent.unsafe_ptr()) + 8 * i)
    var dtypes = List[Int64](length=count, fill=Int64(MEMBER_F32 | DEVICE_ARRAY_BIT))
    var call = MemberCall(DeviceRoute(DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU), state)
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN
    call.block = query
    call.values = Int(finals.unsafe_ptr())
    call.value_count = len(finals)
    call.arrays = Int(records.unsafe_ptr())
    call.array_count = count
    call.array_ranks = Int(ranks.unsafe_ptr())
    call.array_shapes = Int(shapes.unsafe_ptr())
    call.array_dtypes = Int(dtypes.unsafe_ptr())
    _ = _optim_member(MEMBER_OP_PREDICT, Int(UnsafePointer(to=call)))
    _ = call.state  # the call and its lists, named after the member read them (AGENTS.md part 6)
    _ = finals^
    _ = ranks^
    _ = extent^
    _ = shapes^
    _ = dtypes^


def _stepped(kind: Int, var words: List[Float64]) raises -> List[Float32]:
    """One step of p = (1, 2, -1, 1/2) with g = (1/2, -1, 1/4, 2), both device tensors, then zero_grad(g): p read back,
    then g."""
    var ctx = sequence_ctx()
    words[0] = Float64(kind)
    var made = MemberCall(DeviceRoute(DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU))
    made.params = Int(words.unsafe_ptr())
    made.param_count = len(words)
    _ = _optim_member(MEMBER_OP_NEW, Int(UnsafePointer(to=made)))
    var state = made.state
    _ = words^
    var four: List[Int] = [4]
    var p0: List[Float32] = [1.0, 2.0, -1.0, 0.5]
    var g0: List[Float32] = [0.5, -1.0, 0.25, 2.0]
    var p = upload[DType.float32](ctx, p0)
    var g = upload[DType.float32](ctx, g0)
    var rp = _record(Int(p.unsafe_ptr()), MEMBER_F32, 4, four)
    var rg = _record(Int(g.unsafe_ptr()), MEMBER_F32, 4, four)
    var bind: List[Int] = [Int(rp.unsafe_ptr())]
    var step: List[Int] = [Int(rp.unsafe_ptr()), Int(rg.unsafe_ptr())]
    var grads: List[Int] = [Int(rg.unsafe_ptr())]
    _admit(state, Q_BIND, bind, 4)
    _admit(state, Q_STEP, step, 4)
    _admit(state, Q_ZERO_GRAD, grads, 4)
    var done = MemberCall(DeviceRoute(DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU), state)
    _ = _optim_member(MEMBER_OP_FREE, Int(UnsafePointer(to=done)))
    _ = done.state
    var answer = _words[DType.float32](p, 4)
    var zeroed = _words[DType.float32](g, 4)
    for k in range(4):  # small-loop(four words)
        answer.append(zeroed[k])
    _ = p^  # named after the reads (AGENTS.md part 6)
    _ = g^
    _ = len(rp)
    _ = len(rg)
    return answer^


def test_optimizers_step_device_tensors() raises:
    """SGD (the training table) and Lion (the sequence table) step the caller's own device memory; zero_grad fills it."""
    comptime if _TENSORS:
        # SGD: [kind, lr, momentum, dampening, weight_decay, nesterov, accumulation, maximize, resident None (-1), ...]
        var sgd: List[Float64] = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        var a = _stepped(OPTIM_SGD, sgd^)
        require(a[0] == 0.75 and a[1] == 2.5 and a[2] == -1.125 and a[3] == -0.5, "SGD(lr=0.5): p is not p - 0.5 g")
        # Lion: [kind, lr, beta1, beta2, weight_decay]
        var lion: List[Float64] = [0.0, 0.25, 0.9, 0.99, 0.0]
        var b = _stepped(OPTIM_LION, lion^)
        require(b[0] == 0.75 and b[1] == 2.25 and b[2] == -1.25 and b[3] == 0.25,
                "Lion(lr=0.25): p is not p - 0.25 sign(g)")
        for k in range(4, 8):  # small-loop(the zeroed gradients)
            require(a[k] == 0.0 and b[k] == 0.0, "zero_grad left " + String(a[k]) + " and " + String(b[k]))
        # RAdam (lane w703a, its own kernels): [kind, lr, beta1, beta2, eps, weight_decay, decoupled, maximize]; step 1
        # is not rectified (rho_1 = 1): p - lr (1 - beta1) g / (1 - beta1) = p - 0.5 g, + 0.5 g under maximize
        var radam: List[Float64] = [0.0, 0.5, 0.5, 0.75, 1e-8, 0.0, 0.0, 0.0]
        var c = _stepped(OPTIM_RADAM, radam^)
        require(c[0] == 0.75 and c[1] == 2.5 and c[2] == -1.125 and c[3] == -0.5, "RAdam(lr=0.5): p is not p - 0.5 g")
        var up: List[Float64] = [0.0, 0.5, 0.5, 0.75, 1e-8, 0.0, 0.0, 1.0]
        var d = _stepped(OPTIM_RADAM, up^)
        require(d[0] == 1.25 and d[1] == 1.5 and d[2] == -0.875 and d[3] == 1.5,
                "RAdam(lr=0.5, maximize=True): p is not p + 0.5 g")


def _made(var words: List[Float64]) raises -> Int:
    """A NEW state of the NN_OPTIM member from its construction words (word 0 the kind)."""
    var made = MemberCall(DeviceRoute(DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU))
    made.params = Int(words.unsafe_ptr())
    made.param_count = len(words)
    _ = _optim_member(MEMBER_OP_NEW, Int(UnsafePointer(to=made)))
    _ = words^
    return made.state


struct _Scaled(Movable):
    """A GradScaler over an SGD(lr=0.5) whose two parameters (2 and 1 floats) and gradients are device tensors: the
    states, the optimizer's handle in the C states' table (as a caller's estimator value names it), the tensors and
    their records."""
    var opt: Int
    var handle: Int
    var scaler: Int
    var p0: DeviceBuffer[DType.float32]
    var p1: DeviceBuffer[DType.float32]
    var g0: DeviceBuffer[DType.float32]
    var g1: DeviceBuffer[DType.float32]
    var records: List[List[Int64]]

    def __init__(out self, enabled: Bool) raises:
        var ctx = sequence_ctx()
        var a: List[Float32] = [2.0, -1.0]
        var b: List[Float32] = [4.0]
        self.p0 = upload[DType.float32](ctx, a)
        self.p1 = upload[DType.float32](ctx, b)
        self.g0 = upload[DType.float32](ctx, a)
        self.g1 = upload[DType.float32](ctx, b)
        var two: List[Int] = [2]
        var one: List[Int] = [1]
        self.records = List[List[Int64]]()
        self.records.append(_record(Int(self.p0.unsafe_ptr()), MEMBER_F32, 4, two))
        self.records.append(_record(Int(self.p1.unsafe_ptr()), MEMBER_F32, 4, one))
        self.records.append(_record(Int(self.g0.unsafe_ptr()), MEMBER_F32, 4, two))
        self.records.append(_record(Int(self.g1.unsafe_ptr()), MEMBER_F32, 4, one))
        # SGD: [kind, lr, momentum, dampening, weight_decay, nesterov, accumulation, maximize, resident None (-1), ...]
        var sgd: List[Float64] = [Float64(OPTIM_SGD), 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.opt = _made(sgd^)
        # GradScaler: [kind, init_scale, growth_factor, backoff_factor, growth_interval, enabled]
        var words: List[Float64] = [Float64(OPTIM_GRAD_SCALER), 4.0, 2.0, 0.5, 2.0, 1.0 if enabled else 0.0]
        self.scaler = _made(words^)
        var plan = MemberPlan()
        plan.family = MEMBER_FAMILY_NN_OPTIM
        self.handle = member_state_mint(plan^, self.opt, MemberSchemaRecord())

    def call(self, state: Int, query: Int, first: Int, last: Int, scaled: Bool) raises:
        """`query` of `state` over the tensors [first, last): its finals None, then for a GradScaler's step or unscale_
        the optimizer (unscale_ takes the optimizer alone)."""
        var at = List[Int]()
        var sizes = List[Int]()
        for i in range(first, last):  # small-loop(at most four tensors)
            at.append(Int(self.records[i].unsafe_ptr()))
            sizes.append(2 if i % 2 == 0 else 1)
        var finals = List[SchemaValue]()
        if query != Q_GS_UNSCALE:
            finals.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
        if scaled:
            var handles: List[Int64] = [Int64(self.handle)]
            finals.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]()))
        _admit_with(state, query, at, sizes, finals^)
        _ = len(self.records)  # read through `at` (AGENTS.md part 6)

    def grads(mut self, a: Float32, b: Float32, c: Float32) raises:
        var ctx = sequence_ctx()
        var two: List[Float32] = [a, b]
        var one: List[Float32] = [c]
        upload_into[DType.float32](ctx, self.g0, two)
        upload_into[DType.float32](ctx, self.g1, one)

    def holds(mut self, p: List[Float32], g: List[Float32], what: String) raises:
        """The three parameter words and the three gradient words are `p` and `g`, exactly."""
        var a = _words[DType.float32](self.p0, 2)
        var b = _words[DType.float32](self.p1, 1)
        var c = _words[DType.float32](self.g0, 2)
        var d = _words[DType.float32](self.g1, 1)
        require(a[0] == p[0] and a[1] == p[1] and b[0] == p[2], what + ": p is " + String(a[0]) + ", " + String(a[1])
            + ", " + String(b[0]))
        require(c[0] == g[0] and c[1] == g[1] and d[0] == g[2], what + ": g is " + String(c[0]) + ", " + String(c[1])
            + ", " + String(d[0]))

    def refused(self, query: Int, first: Int, words: String) raises:
        var text = String("")
        try:
            self.call(self.scaler, query, first, 4, True)
        except error:
            text = String(error)
        require(text == words, "refused in other words: '" + text + "'")

    def close(mut self) raises:
        member_state_release(self.handle)
        var states: List[Int] = [self.scaler, self.opt]
        for i in range(2):  # small-loop(two states)
            var done = MemberCall(DeviceRoute(DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU), states[i])
            _ = _optim_member(MEMBER_OP_FREE, Int(UnsafePointer(to=done)))
            _ = done.state


def test_grad_scaler_over_device_tensors() raises:
    """lane w703b, by PyTorch's documented rule (torch/amp/grad_scaler.py): scale 4, growth_interval 2, backoff 0.5, over
    SGD(lr=0.5), p = (2, -1), (4). unscale_ of (4, -8), (2): (1, -2), (1/2); a second one refused, the gradients as they
    were; step: p - 0.5 g = (1.5, 0), (3.75), nothing divided again; a second step refused. update (one finite step of
    two: the scale stays 4). step with (inf, -8), (2): skipped, p as it was, the gradients (inf, -2), (1/2) (the
    infinity is in the FIRST tensor: a later finite one does not clear the flag). update: the scale 2. step with
    (2, -4), (1): g = (1, -2), (1/2), p = (1, 1), (3.5). A disabled scaler divides nothing and steps."""
    comptime if _TENSORS:
        var s = _Scaled(True)
        s.call(s.opt, Q_BIND, 0, 2, False)
        s.grads(4.0, -8.0, 2.0)
        s.call(s.scaler, Q_GS_UNSCALE, 2, 4, True)
        s.holds([2.0, -1.0, 4.0], [1.0, -2.0, 0.5], "unscale_")
        s.refused(Q_GS_UNSCALE, 2, "RuntimeError: unscale_() has already been called on this optimizer since the last "
            + "update().")
        s.holds([2.0, -1.0, 4.0], [1.0, -2.0, 0.5], "a refused unscale_")
        s.call(s.scaler, Q_GS_STEP, 0, 4, True)
        s.holds([1.5, 0.0, 3.75], [1.0, -2.0, 0.5], "step after unscale_")
        s.refused(Q_GS_STEP, 0, "RuntimeError: step() has already been called since the last update().")
        s.call(s.scaler, Q_GS_UPDATE, 0, 0, False)
        s.grads(inf[DType.float32](), -8.0, 2.0)
        s.call(s.scaler, Q_GS_STEP, 0, 4, True)
        s.holds([1.5, 0.0, 3.75], [inf[DType.float32](), -2.0, 0.5], "a skipped step")
        s.call(s.scaler, Q_GS_UPDATE, 0, 0, False)
        s.grads(2.0, -4.0, 1.0)
        s.call(s.scaler, Q_GS_STEP, 0, 4, True)
        s.holds([1.0, 1.0, 3.5], [1.0, -2.0, 0.5], "step at the backed off scale")
        s.close()
        var off = _Scaled(False)
        off.call(off.opt, Q_BIND, 0, 2, False)
        off.grads(1.0, -2.0, 0.5)
        off.call(off.scaler, Q_GS_UNSCALE, 2, 4, True)
        off.call(off.scaler, Q_GS_STEP, 0, 4, True)
        off.holds([1.5, 0.0, 3.75], [1.0, -2.0, 0.5], "a disabled scaler")
        off.close()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
