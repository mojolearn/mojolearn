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
  cumsum of (3, 4, NaN) is (3, 7, NaN); pdist of (0, 0), (3, 4) is 5 (lane w891: each lent on the device, and kept there).
  SGD(lr=0.5): p - 0.5 g; Lion(lr=0.25): the first step moves by 0.25 against sign(g): exact in binary.
The device cases run on a CUDA / ROCm column; the CPU column and Metal, which are never given a caller's device tensor
(refused: nn_init_check.mojo), judge the host form of the non-finite clip. What the library lends itself (a Session's
function node, lane w880) runs on every GPU column.

Fault arms (tools/identity_lanes/native_faults.checks): core/sabotage/w701a_init_device_copy_dropped.patch (no device
array is written: the out= tests of special, its tails and cdist FAIL; fft's last pass writes the array itself),
autograd/sabotage/w880_lent_one_word_on.patch (a lent array read one word past its start: the two tests of lent arrays
FAIL), core/sabotage/w889_recast_dropped.patch and w889_answer_on_the_host.patch (test_a_float64_answer_made_on_the_device
FAILS), signal/sabotage/w890_lent_samples_negated.patch (lent samples read as their negatives:
test_a_lent_signal_and_matrix_are_answered_where_they_lie FAILS), core/sabotage/w701b_nan_words_dropped.patch (the device
publishing pass not launched: NVIDIA's and AMD's own NaN words stay), training/sabotage/w701b_clip_nan_unpublished.patch (the clip's host
one not run: x86's NaN word stays), sequence/sabotage/w701b_caller_tensors_unstepped.patch (Lion steps nothing),
training/sabotage/w701b_caller_params_not_returned.patch (SGD steps the optimizer's own copy),
core/sabotage/w703b_array_unscale_skipped.patch and w703b_refused_unscale_written.patch (the GradScaler's test),
core/sabotage/w703d_param_nan_word.patch (an update stores another NaN word: the parameters that become NaN, any column).
"""
from std.math import inf, nan
from std.memory import UnsafePointer, bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU, VENDOR_CUDA, VENDOR_HIP
from core.device_write import DEVICE_ARRAY_BIT
from core.function_call import FunctionView
from core.function_route_type import FunctionRoute
from core.member_abi import (
    MemberCall, MemberPlan, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, MEMBER_VALUES_GIVEN,
)
from core.member_array_block import member_array_device_method
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_C64, MEMBER_C128
from core.member_families import MEMBER_FAMILY_NN_OPTIM
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR
from core.member_state_table import member_state_mint, member_state_release  # lane w703b: a GradScaler's optimizer value
from core.nan_canon import NAN_CANON_ON, NAN_CANON_BITS, NAN_CANON_BITS64
from autograd.function_rows_array_cum import fn_array_cum_route
from autograd.function_lend import fn_adopt, fn_disown, fn_fetch
from core.device_array_rule import device_lend_record, device_lend_word, DEVICE_LEND_EXTENTS
from autograd.rankn import ShapeN
from autograd.tape import Tape
from core.cast_in import CAST_KIND_FLOAT
from core.result_store import result_at, result_release
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from metricsfn.function_rows_special_tails import fn_special_tails_route
from core.session_context import sequence_ctx
from decomposition.function_rows_f3a import fn_f3a_route
from signal.function_rows_filters import fn_filters_route
from signal.function_rows_special import fn_special_route
from spatial.function_rows_distance import fn_distance_route
from training.function_rows_nn2b import fn_nn2b_route
from training.optim_member import (
    _optim_member, Q_BIND, Q_STEP, Q_STEP_ACCUMULATED, Q_ZERO_GRAD, Q_ADD_PARAM_GROUP, OPTIM_SGD, OPTIM_LION,
    OPTIM_RADAM, OPTIM_GRAD_SCALER, Q_STEP_DEVICE, Q_GS_UNSCALE, Q_GS_STEP, Q_GS_UPDATE,
    OPTIM_ADAM, OPTIM_ADAGRAD, OPTIM_ADAFACTOR, OPTIM_ADADELTA, OPTIM_LAMB, Q_PARAMS_TO_DEVICE, Q_PARAMS_TO_HOST,
    Q_GRADS_TO_DEVICE, Q_GRADS_TO_HOST, Q_STEP_ALL_REDUCE, Q_JOIN, Q_STATE_DICT, Q_LOAD_STATE_DICT, Q_SET_STATE, Q_GS_SCALE,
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
    var takes: List[Int] = [Q_BIND, Q_STEP, Q_STEP_ACCUMULATED, Q_ZERO_GRAD, Q_PARAMS_TO_DEVICE, Q_PARAMS_TO_HOST,
                            Q_GRADS_TO_DEVICE, Q_GRADS_TO_HOST, Q_STEP_DEVICE, Q_ADD_PARAM_GROUP, Q_STEP_ALL_REDUCE,
                            Q_JOIN, Q_GS_UNSCALE, Q_GS_STEP]
    for i in range(len(takes)):  # small-loop(the fourteen methods whose arrays are parameters or gradients)
        require(member_array_device_method(MEMBER_FAMILY_NN_OPTIM, takes[i]), "query " + String(takes[i])
            + " does not take a device tensor")
    var refuses: List[Int] = [Q_STATE_DICT, Q_LOAD_STATE_DICT, Q_SET_STATE, Q_GS_SCALE, 200]
    for i in range(len(refuses)):  # small-loop(five methods)
        require(not member_array_device_method(MEMBER_FAMILY_NN_OPTIM, refuses[i]), "query " + String(refuses[i])
            + " takes a device tensor")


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


# ---- lane w703c: the other methods, by the update rules of torch/optim (each answer worked by hand)


struct _Tensor(Copyable, Movable):
    """One float32 array of a call: a host array, or a device tensor by its record."""
    var address: Int
    var word: Int
    var shape: List[Int64]

    def __init__(out self, address: Int, word: Int, var shape: List[Int64]):
        self.address = address
        self.word = word
        self.shape = shape^


def _host_tensor(values: List[Float32], shape: List[Int]) -> _Tensor:
    var extents = List[Int64]()
    for axis in range(len(shape)):  # small-loop(the array's axes)
        extents.append(Int64(shape[axis]))
    return _Tensor(Int(values.unsafe_ptr()), MEMBER_F32 | 512, extents^)  # (512: MOJOLEARN_ARRAY_INOUT)


def _lent_tensor(record: List[Int64], shape: List[Int]) -> _Tensor:
    var extents = List[Int64]()
    for axis in range(len(shape)):  # small-loop(the array's axes)
        extents.append(Int64(shape[axis]))
    return _Tensor(Int(record.unsafe_ptr()), MEMBER_F32 | DEVICE_ARRAY_BIT, extents^)


def _give(state: Int, query: Int, given: List[_Tensor], nones: Int) raises:
    """`query` of the NN_OPTIM member over the arrays `given`, its `nones` finals None."""
    var count = len(given)
    var at = List[Int](capacity=count)
    var ranks = List[Int64](capacity=count)
    var shapes = List[Int](capacity=count)
    var dtypes = List[Int64](capacity=count)
    for i in range(count):  # small-loop(the call's few arrays)
        at.append(given[i].address)
        ranks.append(Int64(len(given[i].shape)))
        shapes.append(Int(given[i].shape.unsafe_ptr()))
        dtypes.append(Int64(given[i].word))
    var finals = List[SchemaValue]()
    for _ in range(nones):  # small-loop(one or two values)
        finals.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    var call = MemberCall(DeviceRoute(DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU), state)
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN
    call.block = query
    call.values = Int(finals.unsafe_ptr())
    call.value_count = len(finals)
    call.arrays = Int(at.unsafe_ptr())
    call.array_count = count
    call.array_ranks = Int(ranks.unsafe_ptr())
    call.array_shapes = Int(shapes.unsafe_ptr())
    call.array_dtypes = Int(dtypes.unsafe_ptr())
    _ = _optim_member(MEMBER_OP_PREDICT, Int(UnsafePointer(to=call)))
    _ = call.state  # the call and its lists, named after the member read them (AGENTS.md part 6)
    _ = finals^
    _ = at^
    _ = ranks^
    _ = shapes^
    _ = dtypes^
    _ = len(given)


def _free_state(state: Int) raises:
    var done = MemberCall(DeviceRoute(DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else DEVICE_GPU), state)
    _ = _optim_member(MEMBER_OP_FREE, Int(UnsafePointer(to=done)))
    _ = done.state


def _sgd(accumulation: Float64) raises -> Int:
    # SGD(lr=0.5): [kind, lr, momentum, dampening, weight_decay, nesterov, accumulation, maximize, resident None (-1), ...]
    var words: List[Float64] = [Float64(OPTIM_SGD), 0.5, 0.0, 0.0, 0.0, 0.0, accumulation, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0,
                                0.0]
    return _made(words^)


def test_combined_device_gradients() raises:
    """p = (1, 2, 3). step_accumulated of g0 = (1, -2, 4) and g1 = (3, 2, -2) under SGD(lr=0.5): the sum (4, 0, 2), p =
    (-1, 2, 2). step_all_reduce of the two as replicas: the mean (2, 0, 1), p = (0, 2, 2.5); under Lion(lr=0.25) the
    first step moves by 0.25 against the mean's sign: (0.75, 2, 2.75). The gradients keep their words. A host replica
    beside a device one is refused."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var three: List[Int] = [3]
        var p0: List[Float32] = [1.0, 2.0, 3.0]
        var a0: List[Float32] = [1.0, -2.0, 4.0]
        var b0: List[Float32] = [3.0, 2.0, -2.0]
        var a = upload[DType.float32](ctx, a0)
        var b = upload[DType.float32](ctx, b0)
        var ra = _record(Int(a.unsafe_ptr()), MEMBER_F32, 4, three)
        var rb = _record(Int(b.unsafe_ptr()), MEMBER_F32, 4, three)
        var lion: List[Float64] = [Float64(OPTIM_LION), 0.25, 0.9, 0.99, 0.0]
        var states: List[Int] = [_sgd(2.0), _sgd(1.0), _made(lion^)]
        var queries: List[Int] = [Q_STEP_ACCUMULATED, Q_STEP_ALL_REDUCE, Q_STEP_ALL_REDUCE]
        var want: List[Float32] = [-1.0, 2.0, 2.0, 0.0, 2.0, 2.5, 0.75, 2.0, 2.75]
        for k in range(3):  # small-loop(three optimizers)
            var p = upload[DType.float32](ctx, p0)
            var rp = _record(Int(p.unsafe_ptr()), MEMBER_F32, 4, three)
            var held: List[_Tensor] = [_lent_tensor(rp, three)]
            var block: List[_Tensor] = [_lent_tensor(rp, three), _lent_tensor(ra, three), _lent_tensor(rb, three)]
            _give(states[k], Q_BIND, held, 1)
            _give(states[k], queries[k], block, 2)
            var got = _words[DType.float32](p, 3)
            for i in range(3):  # small-loop(three words)
                require(got[i] == want[3 * k + i], "combined device gradients, case " + String(k) + ": p[" + String(i)
                    + "] is " + String(got[i]) + ", not " + String(want[3 * k + i]))
            if k == 1:
                var mixed: List[_Tensor] = [_lent_tensor(rp, three), _lent_tensor(ra, three), _host_tensor(b0, three)]
                var said = String("")
                try:
                    _give(states[k], Q_STEP_ALL_REDUCE, mixed, 2)
                except e:
                    said = String(e)
                require(said.find("all on the device or all on the host") >= 0, "a mixed all-reduce said: " + said)
            _free_state(states[k])
            _ = p^  # named after the reads (AGENTS.md part 6)
            _ = len(rp)
        var kept_a = _words[DType.float32](a, 3)
        var kept_b = _words[DType.float32](b, 3)
        for i in range(3):  # small-loop(three words)
            require(kept_a[i] == a0[i] and kept_b[i] == b0[i], "a combined gradient was written")
        _ = a^
        _ = b^
        _ = len(ra)
        _ = len(rb)
        _ = len(b0)


def test_the_optimizers_own_copies_of_device_tensors() raises:
    """SGD(lr=0.5), p = (1, 2): params_to_device; step_device of the device gradient (2, -2): (0, 3), the caller's tensor
    still (1, 2); grads_to_device((-1, 2)) and step_device(): (0.5, 2); grads_to_host gives that gradient back;
    params_to_host writes the caller's tensor. The same with the parameters a host array and the gradients on the
    device."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var two: List[Int] = [2]
        var p0: List[Float32] = [1.0, 2.0]
        var g0: List[Float32] = [2.0, -2.0]
        var g1: List[Float32] = [-1.0, 2.0]
        for host in range(2):  # small-loop(the parameters on the device, then on the host)
            var mine = p0.copy()
            var p = upload[DType.float32](ctx, p0)
            var g = upload[DType.float32](ctx, g0)
            var h = upload[DType.float32](ctx, g1)
            var back = upload[DType.float32](ctx, p0)
            var rp = _record(Int(p.unsafe_ptr()), MEMBER_F32, 4, two)
            var rg = _record(Int(g.unsafe_ptr()), MEMBER_F32, 4, two)
            var rh = _record(Int(h.unsafe_ptr()), MEMBER_F32, 4, two)
            var rb = _record(Int(back.unsafe_ptr()), MEMBER_F32, 4, two)
            var param = _lent_tensor(rp, two) if host == 0 else _host_tensor(mine, two)
            var state = _sgd(1.0)
            var held: List[_Tensor] = [param.copy()]
            var both: List[_Tensor] = [param.copy(), _lent_tensor(rg, two)]
            var next: List[_Tensor] = [_lent_tensor(rh, two)]
            var kept: List[_Tensor] = [_lent_tensor(rb, two)]
            _give(state, Q_BIND, held, 1)
            _give(state, Q_PARAMS_TO_DEVICE, held, 0)
            _give(state, Q_STEP_DEVICE, both, 1)
            var still = _words[DType.float32](p, 2) if host == 0 else mine.copy()
            require(still[0] == 1.0 and still[1] == 2.0, "step_device wrote the caller's parameters")
            _give(state, Q_GRADS_TO_DEVICE, next, 0)
            _give(state, Q_STEP_DEVICE, held, 1)
            _give(state, Q_GRADS_TO_HOST, kept, 0)
            var gradient = _words[DType.float32](back, 2)
            require(gradient[0] == -1.0 and gradient[1] == 2.0, "grads_to_host gave another gradient")
            _give(state, Q_PARAMS_TO_HOST, held, 0)
            var got = _words[DType.float32](p, 2) if host == 0 else mine.copy()
            require(got[0] == 0.5 and got[1] == 2.0, "the optimizer's own copies came back as " + String(got[0]) + ", "
                + String(got[1]))
            _free_state(state)
            _ = p^  # named after the reads (AGENTS.md part 6)
            _ = g^
            _ = h^
            _ = back^
            _ = len(rp)
            _ = len(rg)
            _ = len(rh)
            _ = len(rb)
            _ = len(mine)


def test_adafactor_factors_in_either_memory() raises:
    """Adafactor(lr=0.25) over a 2 x 2 (torch/optim/_adafactor.py), each step from p = 2 everywhere: step 1 with g = 2 I
    makes both factors 2 (the estimate 2 x 2 / 2 = 2, the update sqrt(2) on the diagonal, p = 2 - 0.5 sqrt(2) =
    1.2928932 there); step 2 with g = I: the factors 2 - 1.5 x 2^-0.8 = 1.13847623, p = 2 - 0.5 / sqrt(1.13847623) =
    1.5313938. The two steps in host arrays, on the device, and one in each order: one state wherever a step runs."""
    var square: List[Int] = [2, 2]
    var p0: List[Float32] = [2.0, 2.0, 2.0, 2.0]
    var gs: List[List[Float32]] = [[2.0, 0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 1.0]]
    var want: List[Float32] = [1.2928932, 1.5313938]
    for order in range(4 if _TENSORS else 1):  # small-loop(bit k of `order`: step k on the device)
        # [kind, lr, beta2_decay, eps0, eps0 given, eps1, d, weight_decay, maximize]
        var words: List[Float64] = [Float64(OPTIM_ADAFACTOR), 0.25, -0.8, 0.0, 0.0, 1e-3, 1.0, 0.0, 0.0]
        var state = _made(words^)
        var shape_of = p0.copy()
        var held: List[_Tensor] = [_host_tensor(shape_of, square)]
        _give(state, Q_BIND, held, 1)
        for step in range(2):  # small-loop(two steps)
            var got = p0.copy()
            if ((order >> step) & 1) == 0:
                var block: List[_Tensor] = [_host_tensor(got, square), _host_tensor(gs[step], square)]
                _give(state, Q_STEP, block, 1)
            else:
                var ctx = sequence_ctx()
                var p = upload[DType.float32](ctx, p0)
                var g = upload[DType.float32](ctx, gs[step])
                var rp = _record(Int(p.unsafe_ptr()), MEMBER_F32, 4, square)
                var rg = _record(Int(g.unsafe_ptr()), MEMBER_F32, 4, square)
                var block: List[_Tensor] = [_lent_tensor(rp, square), _lent_tensor(rg, square)]
                _give(state, Q_STEP, block, 1)
                got = _words[DType.float32](p, 4)
                _ = p^  # named after the reads (AGENTS.md part 6)
                _ = g^
                _ = len(rp)
                _ = len(rg)
            require(abs(got[0] - want[step]) < Float32(2e-6) and abs(got[3] - want[step]) < Float32(2e-6)
                    and got[1] == 2.0 and got[2] == 2.0, "Adafactor, order " + String(order) + ", step " + String(step + 1)
                    + ": p is " + String(got[0]) + ", " + String(got[1]) + ", " + String(got[2]) + ", " + String(got[3]))
        _free_state(state)
        _ = len(shape_of)
    _ = len(gs)


def test_a_parameter_that_becomes_nan() raises:
    """Every update body's parameter store (sequence/ops.mojo `st_param`; SGD's and Adam's own kernels and their host
    form): one step after which p[1] is NaN, its word the one NaN word of an `identical` library, over host arrays on
    every column and over device tensors where one is taken. By hand, each from PyTorch's (LAMB: timm's) update:
      p = (2, 1), g = (4, inf):
        Adagrad(lr 0.5): the sums (16, inf); 2 - 0.5 x 4 / 4 = 1.5, and inf / inf.
        RAdam(lr 0.5, betas (0.5, 0.5)): step 1 is not rectified, p -= 0.5 / (1 - 0.5) m, m = g - g x 0.5 = 2 (its lerp
          of weight 0.5; inf - inf in the second): 0.
        Adadelta(lr 0.5, rho 0.5, eps 1): v = 8, the step sqrt(1) / sqrt(9) x 4 = 4/3: 2 - 2/3; and 0 x inf.
        LAMB(lr 0.5, betas (0, 0), eps 4, no decay, no clip): 4 / (4 + 4) = 0.5 with the ratio 1: 1.75, and inf / inf.
        Adafactor(lr 0.25): the infinite square reaches the whole tensor's norm, so only the second word is judged.
      SGD and Adam refuse an infinite gradient, so theirs overflows inside the step: weight_decay 2, p = (1, 2^127),
      g = (2, 1), the decayed gradient (4, inf):
        SGD(lr 0): 1 - 0 x 4 = 1, and 0 x inf.
        Adam(lr 0.5, betas (0, 0), eps 4): 4 / (4 + 4) = 0.5: 0.75, and inf / inf.
    Fault arm: core/sabotage/w703d_param_nan_word.patch (the store's select writes another NaN word)."""
    var two: List[Int] = [2]
    var skipped = Float32(-1.0)  # no optimizer below answers -1
    # Adagrad: [kind, lr, lr_decay, weight_decay, initial_accumulator_value, eps]; RAdam: [kind, lr, beta1, beta2, eps,
    # weight_decay, decoupled, maximize]; Adadelta: [kind, lr, rho, eps, weight_decay, maximize]; LAMB: [kind, lr,
    # bias_correction, beta1, beta2, eps, weight_decay, grad_averaging, max_grad_norm, clip given, trust_clip,
    # always_adapt]; Adafactor, SGD and Adam: as in the tests above and below
    var made: List[List[Float64]] = [
        [Float64(OPTIM_ADAGRAD), 0.5, 0.0, 0.0, 0.0, 1e-10],
        [Float64(OPTIM_RADAM), 0.5, 0.5, 0.5, 1e-8, 0.0, 0.0, 0.0],
        [Float64(OPTIM_ADADELTA), 0.5, 0.5, 1.0, 0.0, 0.0],
        [Float64(OPTIM_LAMB), 0.5, 1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [Float64(OPTIM_ADAFACTOR), 0.25, -0.8, 0.0, 0.0, 1e-3, 1.0, 0.0, 0.0],
        [Float64(OPTIM_SGD), 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [Float64(OPTIM_ADAM), 0.5, 0.0, 0.0, 4.0, 2.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    var first: List[Float32] = [1.5, 0.0, 1.3333333, 1.75, skipped, 1.0, 0.75]
    for unit in range(2 * len(made) if _TENSORS else len(made)):  # small-loop(host arrays, then device tensors)
        var device = unit // len(made)
        var k = unit % len(made)
        var refuses = k >= 5  # SGD and Adam: a finite gradient that overflows in the step
        var p0: List[Float32] = [2.0, 1.0]
        var g0: List[Float32] = [4.0, inf[DType.float32]()]
        if refuses:
            p0 = [1.0, bitcast[DType.float32](UInt32(0x7F000000))]  # 2^127
            g0 = [2.0, 1.0]
        var state = _made(made[k].copy())
        var got = p0.copy()
        if device == 0:
            var held: List[_Tensor] = [_host_tensor(got, two)]
            var block: List[_Tensor] = [_host_tensor(got, two), _host_tensor(g0, two)]
            _give(state, Q_BIND, held, 1)
            _give(state, Q_STEP, block, 1)
        else:
            var ctx = sequence_ctx()
            var p = upload[DType.float32](ctx, p0)
            var g = upload[DType.float32](ctx, g0)
            var rp = _record(Int(p.unsafe_ptr()), MEMBER_F32, 4, two)
            var rg = _record(Int(g.unsafe_ptr()), MEMBER_F32, 4, two)
            var held: List[_Tensor] = [_lent_tensor(rp, two)]
            var block: List[_Tensor] = [_lent_tensor(rp, two), _lent_tensor(rg, two)]
            _give(state, Q_BIND, held, 1)
            _give(state, Q_STEP, block, 1)
            got = _words[DType.float32](p, 2)
            _ = p^  # named after the reads (AGENTS.md part 6)
            _ = g^
            _ = len(rp)
            _ = len(rg)
        var w = bitcast[DType.uint32](got[1])
        require(_nan32(w) and (first[k] == skipped or abs(got[0] - first[k]) < Float32(1e-6)), "optimizer "
            + String(Int(made[k][0])) + (" on device tensors" if device == 1 else " on host arrays") + ": p is "
            + String(got[0]) + " and the word " + hex(Int(w)))
        _free_state(state)
        _ = len(g0)  # read through the block above (AGENTS.md part 6)


def test_amsgrad_on_the_device() raises:
    """A `fast` GPU library's Adam(amsgrad=True) (torch/optim/adam.py), lr 0.5, betas (0, 0.5), eps 0, two one-value
    tensors p = 1, 2 and g = 4, 8, then 1, 2 (the update is the same for both: it does not see the gradient's scale). Step
    1: v = 8, the denominator sqrt(8 / 0.5) = 4: 0.5 off. Step 2: v = 4.5 under the kept maximum 8, the denominator
    sqrt(8 / 0.75) = 3.2659863: 0.1530931 off (without the maximum 0.2041241). On the caller's tensors, and on the
    optimizer's own copies after params_to_device."""
    comptime if _TENSORS and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        var ctx = sequence_ctx()
        var one: List[Int] = [1]
        for own in range(2):  # small-loop(the caller's tensors, then the optimizer's copies)
            # Adam: [kind, lr, beta1, beta2, eps, weight_decay, accumulation, maximize, resident None (-1), .., [14] amsgrad]
            var words: List[Float64] = [Float64(OPTIM_ADAM), 0.5, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0,
                                        0.0, 1.0]
            var state = _made(words^)
            var p = upload[DType.float32](ctx, List[Float32](length=1, fill=Float32(1.0)))
            var q = upload[DType.float32](ctx, List[Float32](length=1, fill=Float32(2.0)))
            var g = upload[DType.float32](ctx, List[Float32](length=1, fill=Float32(4.0)))
            var h = upload[DType.float32](ctx, List[Float32](length=1, fill=Float32(8.0)))
            var rp = _record(Int(p.unsafe_ptr()), MEMBER_F32, 4, one)
            var rq = _record(Int(q.unsafe_ptr()), MEMBER_F32, 4, one)
            var rg = _record(Int(g.unsafe_ptr()), MEMBER_F32, 4, one)
            var rh = _record(Int(h.unsafe_ptr()), MEMBER_F32, 4, one)
            var held: List[_Tensor] = [_lent_tensor(rp, one), _lent_tensor(rq, one)]
            var block: List[_Tensor] = [_lent_tensor(rp, one), _lent_tensor(rq, one), _lent_tensor(rg, one),
                                        _lent_tensor(rh, one)]
            _give(state, Q_BIND, held, 1)
            if own == 1:
                _give(state, Q_PARAMS_TO_DEVICE, held, 0)
            _give(state, Q_STEP, block, 1)
            upload_into[DType.float32](ctx, g, List[Float32](length=1, fill=Float32(1.0)))
            upload_into[DType.float32](ctx, h, List[Float32](length=1, fill=Float32(2.0)))
            _give(state, Q_STEP, block, 1)
            if own == 1:
                _give(state, Q_PARAMS_TO_HOST, held, 0)
            var x = _words[DType.float32](p, 1)[0]
            var y = _words[DType.float32](q, 1)[0]
            require(abs(x - Float32(0.3469069)) < Float32(1e-6) and abs(y - Float32(1.3469069)) < Float32(1e-6),
                    "amsgrad after two steps is " + String(x) + ", " + String(y))
            _free_state(state)
            _ = p^  # named after the reads (AGENTS.md part 6)
            _ = q^
            _ = g^
            _ = h^
            _ = len(rp)
            _ = len(rq)
            _ = len(rg)
            _ = len(rh)


def _lent(record: List[Int64], dtype: Int) raises -> List[FunctionView]:
    """The one array of a call, lent by a Session's function node (autograd/function_lend.mojo)."""
    var at = Int(record.unsafe_ptr())
    var arrays = List[FunctionView]()
    arrays.append(FunctionView.ranked(at, Int(record[2]), at + 8 * DEVICE_LEND_EXTENTS, device_lend_word(dtype)))
    return arrays^


def test_a_lent_array_is_answered_where_it_lies() raises:
    """Lane w880, every GPU column, Metal too: fft of the unit impulse lent on the device is a device field of ones, read
    through the executor that adopted it; fftshift of float64 (1.5, -2, NaN, 4) is (NaN, 4, 1.5, -2), rolled by 2, its NaN
    the one float64 word; a session operation reads that field as float32, cast on the device."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var ex = DeviceExec()
        var names: List[String] = [String("x")]
        var four: List[Int] = [4]
        var x = upload[DType.float32](ctx, [Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0)])
        var record = device_lend_record(Int(x.unsafe_ptr()), MEMBER_F32, four)
        var plan = routed_plan("fft.fft", fn_fft_route(function_table("fft.fft")))
        var spectrum = plan_run(plan, List[String](), List[SchemaValue](), names, _lent(record, MEMBER_F32),
                                List[FunctionView]())
        ref f = result_at(spectrum)[].arrays[0]
        require(f.on_device() and f.count() == 4, "fft of a lent array is no device field of 4 values")
        var words = FP(unsafe_from_address=f.device_word(0))
        fn_adopt(ex, words, 8)
        var got = List[Float32](length=8, fill=Float32(9.0))
        ex.download(FP(unsafe_from_address=Int(got.unsafe_ptr())), words, 8)
        for k in range(4):  # small-loop(four frequencies)
            require(got[2 * k] == Float32(1.0) and got[2 * k + 1] == Float32(0.0), "fft of the lent unit impulse at "
                + String(k) + " is (" + String(got[2 * k]) + ", " + String(got[2 * k + 1]) + ")")
        fn_disown(ex, [Int(words)])  # (the download drained the queue)
        result_release(spectrum)
        var wide = upload[DType.uint64](ctx, [UInt64(0x3FF8000000000000), UInt64(0xC000000000000000),
                                              UInt64(0x7FF8000000000123), UInt64(0x4010000000000000)])
        var record64 = device_lend_record(Int(wide.unsafe_ptr()), MEMBER_F64, four)
        var shift = routed_plan("fft.fftshift", fn_fft_route(function_table("fft.fftshift")))
        var rolled = plan_run(shift, List[String](), List[SchemaValue](), names, _lent(record64, MEMBER_F64),
                              List[FunctionView]())
        ref g = result_at(rolled)[].arrays[0]
        require(g.on_device() and g.count() == 4, "fftshift of a lent array is no device field of 4 values")
        var back = List[UInt64](length=4, fill=UInt64(7))
        fn_fetch(ex, g.device_word(0), Int(back.unsafe_ptr()), 32)
        require(_nan64(back[0]) and back[1] == UInt64(0x4010000000000000) and back[2] == UInt64(0x3FF8000000000000)
                and back[3] == UInt64(0xC000000000000000), "fftshift of (1.5, -2, NaN, 4) is not (NaN, 4, 1.5, -2)")
        var tape = Tape()
        var leaf = tape.lazy_leaf(ex, FP(unsafe_from_address=g.device_word(0)), CAST_KIND_FLOAT, 8, False,
                                  ShapeN.matrix(4, 1), True)
        var narrow = List[Float32](length=4, fill=Float32(9.0))
        ex.download(FP(unsafe_from_address=Int(narrow.unsafe_ptr())), tape.value_of(ex, leaf), 4)
        require(narrow[0] != narrow[0] and narrow[1] == Float32(4.0) and narrow[2] == Float32(1.5)
                and narrow[3] == Float32(-2.0), "the float64 field read as float32 is not (NaN, 4, 1.5, -2)")
        tape.release(ex)
        ex.sync()
        result_release(rolled)
        _ = x^  # named after the reads (AGENTS.md part 6)
        _ = wide^
        _ = len(record)
        _ = len(record64)
        _ = len(got)
        _ = len(back)
        _ = len(narrow)


def test_a_float64_answer_made_on_the_device() raises:
    """Lane w889, every GPU column, Metal too: stats.norm.cdf of float32 (0, 1, -1) lent on the device is a float64 device
    field, (1/2, 0.8413447460685429, 0.15865525393145707), which a session operation reads as float32, cast on the device;
    special.xlogy of float32 (1, 4) and ONE float64 number, 1/2, both lent, is a float32 device field, -x log 2."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var ex = DeviceExec()
        var three: List[Int] = [3]
        var x = upload[DType.float32](ctx, [Float32(0.0), Float32(1.0), Float32(-1.0)])
        var record = device_lend_record(Int(x.unsafe_ptr()), MEMBER_F32, three)
        var names: List[String] = [String("x")]
        var cdf = routed_plan("stats.norm.cdf", fn_special_tails_route(function_table("stats.norm.cdf")))
        var made = plan_run(cdf, List[String](), List[SchemaValue](), names, _lent(record, MEMBER_F32), List[FunctionView]())
        ref f = result_at(made)[].arrays[0]
        require(f.on_device() and f.count() == 3, "norm.cdf of a lent array is no device field of 3 values")
        var wide = List[Float64](length=3, fill=Float64(9.0))
        fn_fetch(ex, f.device_word(0), Int(wide.unsafe_ptr()), 24)
        require(wide[0] == 0.5 and abs(wide[1] - 0.8413447460685429) < 1e-15 and abs(wide[2] - 0.15865525393145707) < 1e-15,
                "norm.cdf(0, 1, -1) on the device is (" + String(wide[0]) + ", " + String(wide[1]) + ", " + String(wide[2])
                + ")")
        var tape = Tape()
        var leaf = tape.lazy_leaf(ex, FP(unsafe_from_address=f.device_word(0)), CAST_KIND_FLOAT, 8, False,
                                  ShapeN.matrix(3, 1), True)
        var narrow = List[Float32](length=3, fill=Float32(9.0))
        ex.download(FP(unsafe_from_address=Int(narrow.unsafe_ptr())), tape.value_of(ex, leaf), 3)
        require(narrow[0] == Float32(0.5) and abs(narrow[1] - Float32(0.84134475)) < Float32(1e-7)
                and abs(narrow[2] - Float32(0.15865525)) < Float32(1e-7), "the float64 answer read as float32 is off")
        tape.release(ex)
        ex.sync()
        result_release(made)
        var two: List[Int] = [2]
        var a = upload[DType.float32](ctx, [Float32(1.0), Float32(4.0)])
        var half = upload[DType.uint64](ctx, [UInt64(0x3FE0000000000000)])
        var record_a = device_lend_record(Int(a.unsafe_ptr()), MEMBER_F32, two)
        var record_half = device_lend_record(Int(half.unsafe_ptr()), MEMBER_F64, List[Int]())
        var both: List[String] = [String("x"), String("y")]
        var arrays = _lent(record_a, MEMBER_F32)
        arrays.extend(_lent(record_half, MEMBER_F64))
        var xlogy = routed_plan("special.xlogy", fn_special_route(function_table("special.xlogy")))
        var product = plan_run(xlogy, List[String](), List[SchemaValue](), both, arrays, List[FunctionView]())
        ref g = result_at(product)[].arrays[0]
        require(g.on_device() and g.count() == 2, "xlogy of two lent arrays is no device field of 2 values")
        var got = List[Float32](length=2, fill=Float32(9.0))
        fn_fetch(ex, g.device_word(0), Int(got.unsafe_ptr()), 8)
        require(abs(got[0] + Float32(0.6931472)) < Float32(1e-6) and abs(got[1] + Float32(2.7725887)) < Float32(1e-6),
                "xlogy((1, 4), 1/2) on the device is (" + String(got[0]) + ", " + String(got[1]) + ")")
        result_release(product)
        _ = x^  # named after the reads (AGENTS.md part 6)
        _ = a^
        _ = half^
        _ = len(record)
        _ = len(record_a)
        _ = len(record_half)
        _ = len(wide)
        _ = len(narrow)
        _ = len(got)


def test_a_complex_nan_out_on_the_device() raises:
    """Lane w889: erf(NaN + 0i, out=tensor) in complex128 leaves the one NaN word in both parts (core/device_write.mojo
    `device_write` published float32, float64 and complex64 words only)."""
    comptime if _TENSORS:
        var ctx = sequence_ctx()
        var names: List[String] = [String("z"), String("out")]
        var z: List[Float64] = [nan[DType.float64](), 0.0]
        var one: List[Int] = [1]
        var theirs = upload[DType.uint64](ctx, List[UInt64](length=2, fill=UInt64(7)))
        var record = _record(Int(theirs.unsafe_ptr()), MEMBER_C128, 16, one)
        var arrays: List[FunctionView] = [FunctionView(Int(z.unsafe_ptr()), 1, 0, MEMBER_C128),
                                          _device_view(record, MEMBER_C128)]
        _call("special.erf", fn_special_route(function_table("special.erf")), List[String](), List[SchemaValue](), names,
              arrays)
        var got = _words[DType.uint64](theirs, 2)
        require(_nan64(got[0]) and _nan64(got[1]), "erf(NaN + 0i) into a complex128 tensor is the words "
                + hex(Int(got[0])) + ", " + hex(Int(got[1])))
        _ = theirs^  # named after the reads (AGENTS.md part 6)
        _ = len(record)
        _ = len(z)


def test_a_lent_signal_and_matrix_are_answered_where_they_lie() raises:
    """Lane w890, every GPU column, Metal too. signal.square of the float32 samples (1, -1, 3, NaN), lent on the device, is a
    float64 device field: 1 is before pi in its period, -1 (5.283) past it, 3 before it, and the square of no number is the
    one float64 NaN word; a session operation reads the field as float32, cast on the device. linalg.cholesky of
    ((4, 2), (2, 5)), lower=False as SciPy's default, is the device field U = ((2, 1), (0, 2)): 2 2, 2 1, 1 + 4."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var ex = DeviceExec()
        var four: List[Int] = [4]
        var t = upload[DType.uint32](ctx, [UInt32(0x3F800000), UInt32(0xBF800000), UInt32(0x40400000), UInt32(0x7FC00123)])
        var record = device_lend_record(Int(t.unsafe_ptr()), MEMBER_F32, four)
        var names: List[String] = [String("t")]
        var plan = routed_plan("signal.square", fn_filters_route(function_table("signal.square")))
        var wave = plan_run(plan, List[String](), List[SchemaValue](), names, _lent(record, MEMBER_F32),
                            List[FunctionView]())
        ref f = result_at(wave)[].arrays[0]
        require(f.on_device() and f.count() == 4 and (f.dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F64,
                "square of lent samples is no float64 device field of 4 values")
        var back = List[UInt64](length=4, fill=UInt64(7))
        fn_fetch(ex, f.device_word(0), Int(back.unsafe_ptr()), 32)
        require(back[0] == UInt64(0x3FF0000000000000) and back[1] == UInt64(0xBFF0000000000000)
                and back[2] == UInt64(0x3FF0000000000000) and _nan64(back[3]), "square of (1, -1, 3, NaN) is not (1, -1, 1, NaN)")
        var tape = Tape()
        var leaf = tape.lazy_leaf(ex, FP(unsafe_from_address=f.device_word(0)), CAST_KIND_FLOAT, 8, False,
                                  ShapeN.matrix(4, 1), True)
        var narrow = List[Float32](length=4, fill=Float32(9.0))
        ex.download(FP(unsafe_from_address=Int(narrow.unsafe_ptr())), tape.value_of(ex, leaf), 4)
        require(narrow[0] == Float32(1.0) and narrow[1] == Float32(-1.0) and narrow[2] == Float32(1.0)
                and narrow[3] != narrow[3], "the float64 wave read as float32 is not (1, -1, 1, NaN)")
        tape.release(ex)
        ex.sync()
        result_release(wave)
        var square: List[Int] = [2, 2]
        var m = upload[DType.float32](ctx, [Float32(4.0), Float32(2.0), Float32(2.0), Float32(5.0)])
        var matrix = device_lend_record(Int(m.unsafe_ptr()), MEMBER_F32, square)
        var name_a: List[String] = [String("a")]
        var cholesky = routed_plan("linalg.cholesky", fn_f3a_route(function_table("linalg.cholesky")))
        var factor = plan_run(cholesky, List[String](), List[SchemaValue](), name_a, _lent(matrix, MEMBER_F32),
                              List[FunctionView]())
        ref c = result_at(factor)[].arrays[0]
        require(c.on_device() and c.count() == 4, "cholesky of a lent matrix is no device field of 4 values")
        var u = List[Float32](length=4, fill=Float32(9.0))
        fn_fetch(ex, c.device_word(0), Int(u.unsafe_ptr()), 16)
        require(u[0] == Float32(2.0) and u[1] == Float32(1.0) and u[2] == Float32(0.0) and u[3] == Float32(2.0),
                "cholesky of the lent ((4, 2), (2, 5)) is not ((2, 1), (0, 2))")
        result_release(factor)
        _ = t^  # named after the reads (AGENTS.md part 6)
        _ = m^
        _ = len(record)
        _ = len(matrix)
        _ = len(back)
        _ = len(narrow)
        _ = len(u)


def test_lent_distances_and_sums_stay() raises:
    """Lane w891, every GPU column, Metal too: cumsum of the lent float64 (3, 4, NaN) is the device field (3, 7, NaN), its
    NaN the one float64 word, which a session operation reads as float32 by one cast on the device; pdist of the lent rows
    (0, 0), (3, 4) is the device field (5)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var ex = DeviceExec()
        var wide = upload[DType.uint64](ctx, [UInt64(0x4008000000000000), UInt64(0x4010000000000000),
                                              UInt64(0x7FF8000000000123)])
        var three: List[Int] = [3]
        var record64 = device_lend_record(Int(wide.unsafe_ptr()), MEMBER_F64, three)
        var of_a: List[String] = [String("a")]
        var plan = routed_plan("cumsum", fn_array_cum_route(function_table("cumsum")))
        var summed = plan_run(plan, List[String](), List[SchemaValue](), of_a, _lent(record64, MEMBER_F64),
                              List[FunctionView]())
        ref g = result_at(summed)[].arrays[0]
        require(g.on_device() and g.count() == 3, "cumsum of a lent array is no device field of 3 values")
        var back = List[UInt64](length=3, fill=UInt64(7))
        fn_fetch(ex, g.device_word(0), Int(back.unsafe_ptr()), 24)
        require(back[0] == UInt64(0x4008000000000000) and back[1] == UInt64(0x401C000000000000) and _nan64(back[2]),
                "cumsum of the lent (3, 4, NaN) is not (3, 7, NaN)")
        var tape = Tape()
        var leaf = tape.lazy_leaf(ex, FP(unsafe_from_address=g.device_word(0)), CAST_KIND_FLOAT, 8, False,
                                  ShapeN.matrix(3, 1), True)
        var narrow = List[Float32](length=3, fill=Float32(9.0))
        ex.download(FP(unsafe_from_address=Int(narrow.unsafe_ptr())), tape.value_of(ex, leaf), 3)
        require(narrow[0] == Float32(3.0) and narrow[1] == Float32(7.0) and narrow[2] != narrow[2],
                "the float64 sums read as float32 are not (3, 7, NaN)")
        tape.release(ex)
        ex.sync()
        result_release(summed)
        var rows = upload[DType.float32](ctx, [Float32(0.0), Float32(0.0), Float32(3.0), Float32(4.0)])
        var shape: List[Int] = [2, 2]
        var record = device_lend_record(Int(rows.unsafe_ptr()), MEMBER_F32, shape)
        var of_x: List[String] = [String("X")]
        var pairs = routed_plan("spatial.distance.pdist", fn_distance_route(function_table("spatial.distance.pdist")))
        var found = plan_run(pairs, List[String](), List[SchemaValue](), of_x, _lent(record, MEMBER_F32),
                             List[FunctionView]())
        ref f = result_at(found)[].arrays[0]
        require(f.on_device() and f.count() == 1, "pdist of lent rows is no device field of 1 value")
        var one = List[Float32](length=1, fill=Float32(9.0))
        fn_fetch(ex, f.device_word(0), Int(one.unsafe_ptr()), 4)
        require(one[0] == Float32(5.0), "pdist of the lent (0, 0), (3, 4) is " + String(one[0]) + ", not 5")
        result_release(found)
        _ = wide^  # named after the reads (AGENTS.md part 6)
        _ = rows^
        _ = len(record64)
        _ = len(record)
        _ = len(back)
        _ = len(narrow)
        _ = len(one)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
