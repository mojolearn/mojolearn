# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.nn.init's distributions follow torch.nn.init (lane w682, task I of docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md;
training/nn_init_run.mojo, the gains and fans training/generator_draw_run.mojo).

PyTorch 2.14.1 torch/nn/init.py (read, never run): kaiming_uniform_ draws U(-b, b), b = sqrt(3) gain / sqrt(fan), gain =
calculate_gain(nonlinearity, a), fan = fan_in (size(1) times the receptive field) or fan_out (size(0) times it);
xavier_uniform_ U(-a, a), a = sqrt(3) gain sqrt(2 / (fan_in + fan_out)); kaiming_normal_ N(0, std^2), std = gain / sqrt(fan);
trunc_normal_ values in [a, b]; orthogonal_ a (semi-)orthogonal matrix times gain; sparse_ ceil(sparsity rows) zeros in
every column. The draws are this library's (seeded Philox words, the same on every column), PyTorch's are other numbers
of the same distributions, so the check judges the distributions, with tolerances derived from the sample size:
  - U(-b, b) over n draws: every |w| <= b (the float32 bound the draw is given); the largest |w| >= b (1 - 10 / n) (n
    draws all miss the top 10 / n of the range with probability below e^-10); the mean within 5 standard errors of 0
    (b / sqrt(3 n)); the variance within 5 standard errors of b^2 / 3 (relative standard error sqrt(4 / (5 n)));
  - N(0, s^2) over n draws: the mean within 5 s / sqrt(n) of 0, the variance within 5 s^2 sqrt(2 / n) of s^2;
  - orthogonal_: the Gram matrix of Q's orthonormal side within 8 m k eps32 of the identity (Householder QR's
    orthogonality error is O(m k eps) for an m x k factor; 8 is the margin), times gain^2;
  - sparse_: exactly ceil(sparsity rows) zeros per column (the keys' ranks are a strict order).
Cases (independent, across the host cores on the CPU column; one at a time on a GPU column, which shares one context):
  0 kaiming_uniform_ defaults on (64, 32): b = sqrt(6 / 32);  1 kaiming_uniform_ mode 'fan_out' on (16, 8, 3, 3):
  fan_out 144 (fan_in 72), b = sqrt(6 / 144);  2 xavier_uniform_ gain 2 on (32, 48): a = 2 sqrt(6 / 80);
  3 kaiming_normal_ 'relu' on (128, 64): std sqrt(2 / 64);  4 trunc_normal_ mean 0.5, std 2 on [-1, 1];  5 orthogonal_
  of (3, 2), (2, 3) gain 2 and (16, 8);  6 sparse_ of (10, 7) at sparsity 0.25 (3 zeros a column), 0 and 1;
  7 calculate_gain for every nonlinearity and the fans of three shapes, the fans' refusal of a 1-D tensor;
  8 uniform_ from (seed 0, stream 0): the four words Generator(0).uniform(4) draws (checks/oracle_fixtures/generator/
  Generator.oracle uniform_unit: 3ecc4fd0 3f6169c5 3f3c57ac 3f1b00db), the one stream of both forms.
The arms core/sabotage/w682_init_fan_out_for_fan_in.patch (case 1), w682_init_kaiming_slope_sqrt5.patch (case 0) and
w682_init_gain_dropped.patch (cases 0 and 3) must fail it (tools/identity_lanes/native_faults.checks block w682).

A CALLER'S DEVICE TENSOR (lane w701a): test_a_device_tensor_holds_the_host_tensors_words, test_the_entry_reads_the_device_word
(CUDA / ROCm columns; arm w701a_init_device_copy_dropped.patch) and test_device_tensors_refused_in_words (every column;
arm w701a_device_written_unasked.patch).
"""
from std.math import sqrt
from std.memory import bitcast
from std.testing import TestSuite
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from training.generator_member import generator_primitive_entry
from training.generator_draw_run import (
    generator_gain, generator_fans, GENERATOR_FAN_IN, GENERATOR_FAN_OUT, GENERATOR_NL_LINEAR, GENERATOR_NL_CONV1D,
    GENERATOR_NL_CONV2D, GENERATOR_NL_CONV3D, GENERATOR_NL_CONV_TRANSPOSE1D, GENERATOR_NL_CONV_TRANSPOSE2D,
    GENERATOR_NL_CONV_TRANSPOSE3D, GENERATOR_NL_SIGMOID, GENERATOR_NL_TANH, GENERATOR_NL_RELU,
    GENERATOR_NL_LEAKY_RELU, GENERATOR_NL_SELU,
)
from training.nn_init_run import (
    NnInitStream, NnInitTarget, nn_init_uniform, nn_init_kaiming, nn_init_xavier, nn_init_trunc_normal, nn_init_orthogonal,
    nn_init_sparse, nn_init_eye, nn_init_call, NN_INIT_CONSTANT,
)
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.admission_array import ADMIT_STRIDED_READ_ONLY
from core.default_stream import default_stream_get, default_stream_put, default_stream_take
from core.host_parallel import host_parallelize
from core.device_lent import LentAnswers, words_home
from core.resident_upload_count import device_answers_alive
from core.device_route import VENDOR_CUDA, VENDOR_HIP
from core.fn_entry_kit import FnIntPtr, FnF64Ptr, FnResult
from core.function_call import FunctionView
from core.member_schema_types import SchemaValue
from core.session_context import sequence_ctx
from checks.native_tests.function_plan_kit import schema_plan, plan_run
from checks.native_tests.kit import upload
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, require

comptime _CASES = 9
comptime _EPS32 = 1.1920928955078125e-07


def _stream(seed: Int) -> NnInitStream:
    """A fixed stream (seed, stream 0): the check's own, no Generator."""
    return NnInitStream(0, True, UInt64(seed), 0)


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the shape's axes)
        n *= dims[k]
    return n


def _uniform_check(what: String, w: List[Float32], b: Float64) raises:
    """U(-b, b) over w (module note); `b` the float32 bound the draw was given."""
    var n = len(w)
    var top = 0.0
    var total = 0.0
    var squares = 0.0
    for k in range(n):  # small-loop(the draws: check data)
        var v = Float64(w[k])
        # one float32 ulp of slack: the check's bound and the body's are the same real number reached by two orders
        # of binary64 operations (sqrt(6 / fan) here, sqrt(3) gain / sqrt(fan) there), each rounded to float32
        require(abs(v) <= b * (1.0 + 2.0 * _EPS32), what + ": |w| = " + String(abs(v)) + " beyond the bound "
            + String(b))
        top = max(top, abs(v))
        total += v
        squares += v * v
    var mean = total / Float64(n)
    var var_ = squares / Float64(n) - mean * mean
    require(top >= b * (1.0 - 10.0 / Float64(n)), what + ": the largest |w| " + String(top) + " is below the bound "
        + String(b) + " by more than 10 / n of it")
    require(abs(mean) <= 5.0 * b / sqrt(3.0 * Float64(n)), what + ": the mean " + String(mean) + " is not 0")
    var want = b * b / 3.0
    require(abs(var_ / want - 1.0) <= 5.0 * sqrt(0.8 / Float64(n)), what + ": the variance " + String(var_)
        + " is not b^2 / 3 = " + String(want))


def _normal_check(what: String, w: List[Float32], s: Float64) raises:
    """N(0, s^2) over w (module note)."""
    var n = len(w)
    var total = 0.0
    var squares = 0.0
    for k in range(n):  # small-loop(the draws: check data)
        var v = Float64(w[k])
        total += v
        squares += v * v
    var mean = total / Float64(n)
    var var_ = squares / Float64(n) - mean * mean
    require(abs(mean) <= 5.0 * s / sqrt(Float64(n)), what + ": the mean " + String(mean) + " is not 0")
    require(abs(var_ - s * s) <= 5.0 * s * s * sqrt(2.0 / Float64(n)), what + ": the variance " + String(var_)
        + " is not " + String(s * s))


def _bound32(b: Float64) -> Float64:
    return Float64(Float32(b))


def _orth_check(what: String, rows: Int, cols: Int, gain: Float64, seed: Int) raises:
    """orthogonal_ of (rows, cols): the Gram matrix of the orthonormal side (columns when rows >= cols, rows
    otherwise) is gain^2 I within 8 m k eps32 gain^2 (module note)."""
    var w = List[Float32](length=rows * cols, fill=Float32(0.0))
    var dims: List[Int] = [rows, cols]
    var rng = _stream(seed)
    nn_init_orthogonal(Int(w.unsafe_ptr()), dims, gain, rng)
    var tall = rows >= cols
    var k = cols if tall else rows
    var m = rows if tall else cols
    var tol = 8.0 * Float64(m) * Float64(k) * _EPS32 * gain * gain
    for i in range(k):  # small-loop(the Gram matrix's rows: check data)
        for j in range(k):  # small-loop(its columns)
            var dot = 0.0
            for t in range(m):  # small-loop(one inner product)
                var x = Float64(w[t * cols + i]) if tall else Float64(w[i * cols + t])
                var y = Float64(w[t * cols + j]) if tall else Float64(w[j * cols + t])
                dot += x * y
            var want = gain * gain if i == j else 0.0
            require(abs(dot - want) <= tol, what + ": Gram[" + String(i) + ", " + String(j) + "] = " + String(dot)
                + ", not " + String(want) + " within " + String(tol))


def _sparse_check(what: String, rows: Int, cols: Int, sparsity: Float64, want: Int, seed: Int) raises:
    var w = List[Float32](length=rows * cols, fill=Float32(1.0))
    var dims: List[Int] = [rows, cols]
    var rng = _stream(seed)
    nn_init_sparse(generator_primitive_entry(), Int(w.unsafe_ptr()), dims, sparsity, 1.0, rng)
    for c in range(cols):  # small-loop(the columns: check data)
        var zeros = 0
        for r in range(rows):  # small-loop(one column)
            if w[r * cols + c] == Float32(0.0):
                zeros += 1
        require(zeros == want, what + ": column " + String(c) + " holds " + String(zeros) + " zeros, not "
            + String(want))


def _case(unit: Int) raises:
    var prim = generator_primitive_entry()
    if unit == 0:
        var dims: List[Int] = [64, 32]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(11)
        nn_init_kaiming(prim, Int(w.unsafe_ptr()), dims, True, 0.0, GENERATOR_FAN_IN, GENERATOR_NL_LEAKY_RELU, True,
                        rng)
        _uniform_check("kaiming_uniform_ (64, 32) defaults", w, _bound32(sqrt(6.0 / 32.0)))
    elif unit == 1:
        var dims: List[Int] = [16, 8, 3, 3]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(12)
        nn_init_kaiming(prim, Int(w.unsafe_ptr()), dims, True, 0.0, GENERATOR_FAN_OUT, GENERATOR_NL_LEAKY_RELU, True,
                        rng)
        _uniform_check("kaiming_uniform_ (16, 8, 3, 3) fan_out", w, _bound32(sqrt(6.0 / 144.0)))
    elif unit == 2:
        var dims: List[Int] = [32, 48]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(13)
        nn_init_xavier(prim, Int(w.unsafe_ptr()), dims, 2.0, True, rng)
        _uniform_check("xavier_uniform_ (32, 48) gain 2", w, _bound32(2.0 * sqrt(6.0 / 80.0)))
    elif unit == 3:
        var dims: List[Int] = [128, 64]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(14)
        nn_init_kaiming(prim, Int(w.unsafe_ptr()), dims, True, 0.0, GENERATOR_FAN_IN, GENERATOR_NL_RELU, False, rng)
        _normal_check("kaiming_normal_ (128, 64) relu", w, sqrt(2.0 / 64.0))
    elif unit == 4:
        var w = List[Float32](length=4096, fill=Float32(0.0))
        var rng = _stream(15)
        nn_init_trunc_normal(Int(w.unsafe_ptr()), 4096, 0.5, 2.0, -1.0, 1.0, rng)
        var low = 1.0
        var high = -1.0
        for k in range(len(w)):  # small-loop(the draws: check data)
            var v = Float64(w[k])
            require(v >= -1.0 and v <= 1.0, "trunc_normal_: " + String(v) + " outside [-1, 1]")
            low = min(low, v)
            high = max(high, v)
        require(low <= -0.99 and high >= 0.99, "trunc_normal_: the draws do not reach both ends of [-1, 1] ("
            + String(low) + ", " + String(high) + ")")
    elif unit == 5:
        _orth_check("orthogonal_ (3, 2)", 3, 2, 1.0, 16)
        _orth_check("orthogonal_ (2, 3) gain 2", 2, 3, 2.0, 17)
        _orth_check("orthogonal_ (16, 8)", 16, 8, 1.0, 18)
    elif unit == 6:
        _sparse_check("sparse_ (10, 7) at 0.25", 10, 7, 0.25, 3, 19)
        _sparse_check("sparse_ (10, 7) at 0", 10, 7, 0.0, 0, 20)
        _sparse_check("sparse_ (10, 7) at 1", 10, 7, 1.0, 10, 21)
    elif unit == 7:
        var ones: List[Int] = [GENERATOR_NL_LINEAR, GENERATOR_NL_CONV1D, GENERATOR_NL_CONV2D, GENERATOR_NL_CONV3D,
                               GENERATOR_NL_CONV_TRANSPOSE1D, GENERATOR_NL_CONV_TRANSPOSE2D,
                               GENERATOR_NL_CONV_TRANSPOSE3D, GENERATOR_NL_SIGMOID]
        for k in range(len(ones)):  # small-loop(the gain-1 nonlinearities)
            require(generator_gain(ones[k], False, 0.0) == 1.0, "calculate_gain code " + String(ones[k]) + " is not 1")
        require(generator_gain(GENERATOR_NL_TANH, False, 0.0) == 5.0 / 3.0, "calculate_gain('tanh') is not 5 / 3")
        require(generator_gain(GENERATOR_NL_RELU, False, 0.0) == sqrt(2.0), "calculate_gain('relu') is not sqrt 2")
        require(generator_gain(GENERATOR_NL_SELU, False, 0.0) == 0.75, "calculate_gain('selu') is not 3 / 4")
        require(generator_gain(GENERATOR_NL_LEAKY_RELU, True, 1.0) == 1.0, "calculate_gain('leaky_relu', 1) is not 1")
        require(abs(generator_gain(GENERATOR_NL_LEAKY_RELU, False, 0.0) - 1.4141428569978353) <= 1e-15,
                "calculate_gain('leaky_relu') is not sqrt(2 / 1.0001)")
        var fan_in = 0
        var fan_out = 0
        var a: List[Int] = [3, 5]
        generator_fans(a, fan_in, fan_out)
        require(fan_in == 5 and fan_out == 3, "the fans of (3, 5) are not (5, 3)")
        var b: List[Int] = [4, 2, 3]
        generator_fans(b, fan_in, fan_out)
        require(fan_in == 6 and fan_out == 12, "the fans of (4, 2, 3) are not (6, 12)")
        var c: List[Int] = [16, 8, 3, 3]
        generator_fans(c, fan_in, fan_out)
        require(fan_in == 72 and fan_out == 144, "the fans of (16, 8, 3, 3) are not (72, 144)")
        var refused = False
        try:
            var d: List[Int] = [4]
            generator_fans(d, fan_in, fan_out)
        except e:
            refused = String(e) == ("ValueError: Fan in and fan out can not be computed for tensor with fewer than 2 "
                                    + "dimensions")
        require(refused, "the fans of a 1-D tensor are not refused in torch's words")
    else:
        var w = List[Float32](length=4, fill=Float32(0.0))
        var rng = _stream(0)
        nn_init_uniform(prim, Int(w.unsafe_ptr()), 4, 0.0, 1.0, rng)
        var words: List[UInt32] = [UInt32(0x3ECC4FD0), UInt32(0x3F6169C5), UInt32(0x3F3C57AC), UInt32(0x3F1B00DB)]
        for k in range(4):  # small-loop(the four pinned words)
            require(bitcast[DType.uint32](w[k]) == words[k], "uniform_ from (seed 0, stream 0): word " + String(k)
                + " is not Generator.oracle uniform_unit's")


def test_nn_init_follows_pytorch() raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        check_cases("nn_init_check", _CASES, _case)
    else:
        check_cases_serial("nn_init_check", _CASES, _case)


def _draw_into(unit: Int, dst: NnInitTarget, dims: List[Int]) raises:
    """One body of each landing (training/nn_init_run.mojo `_land`): the Generator's draw, trunc_normal_'s launch, a
    pattern, orthogonal_'s QR, sparse_'s keyed zeros; each from its own fixed stream, so a second call draws the same."""
    var rng = _stream(30 + unit)
    if unit == 0:
        nn_init_uniform(generator_primitive_entry(), dst, _count(dims), -2.0, 3.0, rng)
    elif unit == 1:
        nn_init_trunc_normal(dst, _count(dims), 0.0, 1.0, -1.0, 1.5, rng)
    elif unit == 2:
        nn_init_eye(dst, dims)
    elif unit == 3:
        nn_init_orthogonal(dst, dims, 2.0, rng)
    else:
        nn_init_sparse(generator_primitive_entry(), dst, dims, 0.25, 1.0, rng)


def test_a_device_tensor_holds_the_host_tensors_words() raises:
    """Lane w701a (a CUDA / ROCm tensor written where it lies): each body into a tensor in device memory leaves there,
    and in the RESULT's own device words (lane w923), exactly the words the same call writes into a host tensor (300 elements: two blocks,
    the last ragged; the device words start at -7.5, so an unwritten one shows). The host words themselves are judged by
    the cases above. A Metal array is never lent (core/device_array_rule.mojo) and the CPU library takes none."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and not TARGET_HAS_APPLE_GPU:
        var ctx = sequence_ctx()
        var dims: List[Int] = [20, 15]
        var n = _count(dims)
        for unit in range(5):  # driver-loop: over the landings (one shared device context)
            var want = List[Float32](length=n, fill=Float32(-7.5))
            _draw_into(unit, NnInitTarget(Int(want.unsafe_ptr())), dims)
            var before = List[Float32](length=n, fill=Float32(-7.5))
            var theirs = upload[DType.float32](ctx, before)
            var answer = upload[DType.float32](ctx, before)
            _draw_into(unit, NnInitTarget(Int(answer.unsafe_ptr()), Int(theirs.unsafe_ptr())), dims)
            var back = List[Float32](length=n, fill=Float32(-7.5))
            var kept = List[Float32](length=n, fill=Float32(-7.5))
            ctx.enqueue_copy(dst_ptr=back.unsafe_ptr(), src_buf=theirs)
            ctx.enqueue_copy(dst_ptr=kept.unsafe_ptr(), src_buf=answer)
            ctx.synchronize()
            for k in range(n):  # small-loop(the tensor's words: check data)
                var w = bitcast[DType.uint32](want[k])
                require(bitcast[DType.uint32](back[k]) == w, "landing " + String(unit) + ": device word " + String(k)
                    + " is " + String(back[k]) + ", the host tensor's " + String(want[k]))
                require(bitcast[DType.uint32](kept[k]) == w, "landing " + String(unit) + ": the RESULT's word "
                    + String(k) + " is " + String(kept[k]) + ", the host tensor's " + String(want[k]))
            _ = theirs^  # named after the copies that read them (AGENTS.md part 6)
            _ = answer^
            _ = len(want)  # written through its address above
            _ = len(before)


def test_the_entry_reads_the_device_word() raises:
    """Lane w701a: constant_(tensor, 2.5) through `nn_init_call` with the request a device tensor makes (address 0 the
    device address, int 14 its dtype word with MOJOLEARN_LAYOUT_DEVICE): every device word and every word of the RESULT's
    field is 2.5 (torch's fill_, exact in float32)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and not TARGET_HAS_APPLE_GPU:
        var ctx = sequence_ctx()
        var before = List[Float32](length=5, fill=Float32(9.0))
        var theirs = upload[DType.float32](ctx, before)
        var a = List[Int](length=10, fill=0)
        a[0] = Int(theirs.unsafe_ptr())
        var q = List[Int](length=52, fill=0)
        q[0] = 1  # rank 1, five elements
        q[1] = 5
        q[14] = 16384  # MOJOLEARN_LAYOUT_DEVICE | MOJOLEARN_DTYPE_F32
        var f: List[Float64] = [2.5, 0.0, 0.0, 0.0, 0.0]
        var names: List[String] = [String("result")]
        var dtypes: List[Int] = [0]
        var r = FnResult(names^, dtypes^)
        nn_init_call(NN_INIT_CONSTANT, FnIntPtr(unsafe_from_address=Int(a.unsafe_ptr())),
                     FnIntPtr(unsafe_from_address=Int(q.unsafe_ptr())),
                     FnF64Ptr(unsafe_from_address=Int(f.unsafe_ptr())), r)
        var back = List[Float32](length=5, fill=Float32(0.0))
        ctx.enqueue_copy(dst_ptr=back.unsafe_ptr(), src_buf=theirs)
        ctx.synchronize()
        require(r.fields[0].on_device(), "constant_: the RESULT's field of a device tensor is not on the device")
        var field = words_home(r.fields[0].device_word(0), 5)
        for k in range(5):  # small-loop(five words)
            require(back[k] == Float32(2.5), "constant_: device word " + String(k) + " is " + String(back[k]))
            require(field[k] == Float32(2.5), "constant_: the RESULT's word " + String(k) + " is " + String(field[k]))
        _ = theirs^  # named after the copy that reads it (AGENTS.md part 6)
        _ = len(r.fields)  # the owner of the device words read above
        _ = len(a)  # read through their addresses above
        _ = len(q)
        _ = len(f)
        _ = len(before)


def _let_go(var r: FnResult):
    """The end of a call that minted no RESULT."""
    _ = r^


def test_an_answer_no_result_took_is_freed() raises:
    """Lane w1332: the count of device answers alive (core/resident_upload_count.mojo RUC_DEVICE_ANSWERS) is one more while a
    FnResult holds one and back where it was when the FnResult ends without a RESULT, as a call refused after its run does."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var before = device_answers_alive()
        var names: List[String] = [String("y")]
        var dtypes: List[Int] = [0]
        var shape: List[Int] = [4]
        var r = FnResult(names^, dtypes^)
        var made = LentAnswers(True)
        _ = made.alloc(r, 0, shape)
        made.give(r)
        require(device_answers_alive() == before + 1, "a device answer is not counted")
        _let_go(r^)
        require(device_answers_alive() == before, "a FnResult that minted no RESULT keeps its device answer")


def _refused(path: String, key: String, desc: List[Int64], words: String) raises:
    """`path` given the device record `desc` as its array `key` is refused with `words` in its text, before its route is
    asked (core/function_call.mojo `_device_views`)."""
    var plan = schema_plan(path)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var array_keys: List[String] = [key.copy()]
    var arrays: List[FunctionView] = [FunctionView(Int(desc.unsafe_ptr()), 1, 2, 16384)]
    var said = String("")
    try:
        _ = plan_run(plan, keys, values, array_keys, arrays, List[FunctionView]())
    except e:
        said = String(e)
    require(said.find(words) >= 0, path + " of a device tensor: expected \"" + words + "\", got \"" + said + "\"")
    _ = len(desc)  # read through its address above


def test_device_tensors_refused_in_words() raises:
    """Lane w701a: what a function does not write on the device is refused before anything runs. On every column an
    array a function reads on the host only (stats.expon.fit's data); in the CPU library and on Metal any device tensor; on a
    CUDA / ROCm library a tensor marked read-only, a float64 one and a transposed one. The record's address is a host
    buffer: no refusal reads it."""
    var memory: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    # the core's record of a (2, 2) float32 tensor on device 0 (core/dlpack_in.mojo `dlpack_describe`)
    var desc = List[Int64](length=22, fill=Int64(0))
    desc[0] = Int64(Int(memory.unsafe_ptr()))
    desc[2] = Int64(2)
    desc[3] = Int64(VENDOR_HIP if MEMBER_ROUTE_VENDOR == VENDOR_HIP else VENDOR_CUDA)
    desc[6] = Int64(2)
    desc[7] = Int64(2)
    desc[14] = Int64(8)
    desc[15] = Int64(4)
    # lane w933 (round r47): a function that reads its array on the host only is stats.expon.fit (its data has no
    # device_read mark). It was training.linear_forward's a, which reads a device array where it lies since lane w923
    # (4e69cc1124): the CPU library then refuses it in the words every device array gets there, tested below, and a
    # GPU library lends it
    _refused("stats.expon.fit", "data", desc, "this function reads host arrays; copy it to the host first")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _refused("training.linear_forward", "input", desc, "cannot be read by this library, the CPU library")
        _refused("nn.init.zeros_", "tensor", desc, "cannot be read by this library, the CPU library")
        _refused("clip_grad_norm_", "grads", desc, "cannot be read by this library, the CPU library")
        _refused("special.erf", "out", desc, "cannot be read by this library, the CPU library")
    elif TARGET_HAS_APPLE_GPU:
        _refused("nn.init.zeros_", "tensor", desc, "cannot be read by this library, which runs on a Metal device 0")
    else:
        desc[5] = Int64(ADMIT_STRIDED_READ_ONLY)
        _refused("nn.init.zeros_", "tensor", desc, "its producer marked read-only")
        desc[5] = Int64(0)
        desc[14] = Int64(4)  # column order: the transposed view
        desc[15] = Int64(8)
        _refused("nn.init.zeros_", "tensor", desc, "must be C-contiguous")
        desc[1] = Int64(1)  # float64
        _refused("nn.init.zeros_", "tensor", desc, "so it must be float32")
    _ = len(memory)


def _unit_draw(var rng: NnInitStream) raises -> List[Float32]:
    """uniform_ of a (4,) tensor from `rng`."""
    var w = List[Float32](length=4, fill=Float32(0.0))
    nn_init_uniform(generator_primitive_entry(), Int(w.unsafe_ptr()), 4, 0.0, 1.0, rng)
    return w^


comptime _THREAD_DRAWS = 4096


def _take_one(unit: Int):
    """One draw of the default sequence, on whatever thread runs it; a refused one leaves the sequence short."""
    try:
        _ = default_stream_take(1)
    except:
        pass


def test_no_generator_moves_on() raises:
    """Lane w710a (core/default_stream.mojo; arm core/sabotage/w710a_default_stream_stands_still.patch): with
    generator=None a uniform_, a sparse_ (two streams) and a uniform_ take streams 0, 1 with 2, and 3 of seed 0, as one
    Generator(0) given to all three; the two equal-shaped tensors differ; a new sequence draws the same again. Lane
    w714a: draws made at the same time on the host's threads are all served, each one stream further."""
    var callers = default_stream_get()
    for _ in range(2):  # small-loop(two programs: the same draws)
        default_stream_put(0)
        var first = _unit_draw(NnInitStream(0, False, UInt64(0), 0))
        var zeros = List[Float32](length=6, fill=Float32(1.0))
        var dims: List[Int] = [3, 2]
        var between = NnInitStream(0, False, UInt64(0), 0)
        nn_init_sparse(generator_primitive_entry(), Int(zeros.unsafe_ptr()), dims, 0.5, 1.0, between)
        _ = len(zeros)  # written through its address
        var second = _unit_draw(NnInitStream(0, False, UInt64(0), 0))
        var want_first = _unit_draw(NnInitStream(0, True, UInt64(0), 0))
        var want_second = _unit_draw(NnInitStream(0, True, UInt64(0), 3))
        require(between.first == 1, "sparse_ after one draw starts at stream " + String(between.first) + ", not 1")
        require(default_stream_get() == 4, "the sequence stands at " + String(default_stream_get())
                + " after four streams")
        var differ = False
        for k in range(4):  # small-loop(the four words)
            require(first[k] == want_first[k], "the first unseeded draw is not seed 0's stream 0")
            require(second[k] == want_second[k], "the second unseeded uniform_ is not seed 0's stream 3")
            differ = differ or first[k] != second[k]
        require(differ, "two unseeded draws of one shape are equal")
    host_parallelize(_take_one, _THREAD_DRAWS)
    var after = default_stream_get()
    default_stream_put(callers)
    require(after == 4 + _THREAD_DRAWS, String(_THREAD_DRAWS) + " draws on the host's threads moved the sequence from 4 to "
            + String(after))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
