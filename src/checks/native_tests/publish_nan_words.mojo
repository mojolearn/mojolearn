# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE NaN WORD FOR EVERY PUBLISHED RESULT (core/nan_canon.mojo, "THE PUBLISHING PASS", 2026-12-17).

A NaN the hardware makes has another word on x86-64 (0xFFC00000), NVIDIA (0x7FFFFFFF) and arm64 / Metal
(0x7FC00000), and NVIDIA rewrites even the right word in any arithmetic. In `identical` every float value a caller
receives leaves with one word per format: float32 0x7FC00000, float64 0x7FF8000000000000, float16 0x7E00, bfloat16
0x7FC0 (complex: its halves). Each case plants the payloads 0xFFC00000, 0x7FFFFFFF, 0x7FC00001 (and their analogues in
every format, a signalling NaN and the all-ones word) beside +-inf, -0.0, a subnormal and ordinary values, drives one
publishing path and compares every output word with the rule written here a second time (a NaN becomes the one word,
nothing else moves). Each path also runs WITH THE PASS REMOVED (the planted fault: the same path minus its
publishing step) and the same judge must refuse it, so a check that cannot fail proves nothing.

  0-5   the pass over each float dtype (float32, float64, float16, bfloat16, complex64, complex128), at a length
        below one vector and one split across the host's cores
  6     integer, bool and byte dtypes are never read: their 0xFF.. words stay
  7     a strided row view: the rows are published, the caller's gaps between them are not touched
  8     a published conversion (member_convert_published): float32 -> float64, float64 -> float32, float16 ->
        float32, float32 column-major; the planted fault is the plain member_convert
  9     a RESULT (result_mint): float32, float64 and complex fields published, an int32 field untouched; the planted
        fault is a mint told the fields were published already
  10    a member's output view (member_publish_view): a host view with an offset and a row stride; a device-home view
        is never read
  11    a saved model member (NativeArchiveMember.prepare): a lent view holding a NaN is copied and published, the lent
        words are not modified, a member without a NaN keeps its view (no copy)
  12    the fitted digest: two fields that differ only in their NaN words have one digest, a finite change moves it,
        and the lent words are not modified
  13    the radix sort key of a NaN is one key, after +inf (core/segmented_sort.mojo float_to_sortable)
  14    the masked mean's one-word steps (autograd/nn_losses3_ops.mojo): no kept target gives the denominator 1 and
        the one NaN word as the loss; a kept count changes nothing
  15    the masked LM head (autograd/lm_head_ignore.mojo): an all-ignored batch gives the loss as the one NaN word and
        a zero gradient factor (PyTorch's values); a kept count gives rows / kept
  16    the scalar rule (a SCORE value, a function's `values`) and the constants nan_f64 / nan_f32
  17    an admit method's dst block (member_publish_dst_block): dense float dsts published; an integer dst, a device
        array's descriptor, a strided descriptor and a NULL dst never read
  GPU   test_device_output_words: device_nan_words over planted words in device memory (a Program's float32 output
        in the caller's device array)

A `fast` build runs every case with the expectation "nothing moves" (the pass compiles to nothing there), except
the value rules of cases 14-15, which hold in every mode. Cases are independent and run across the host's cores;
the publishing paths are host code on every column, so the GPU column runs the same cases.

    pixi run check-native-cpu publish_nan_words
    pixi run check-native-gpu publish_nan_words
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require
from core.nan_canon import (
    NAN_CANON_ON, NAN_CANON_BITS, NAN_CANON_BITS64, NAN_CANON_BITS_F16, NAN_CANON_BITS_BF16,
    nan_canon_words, nan_canon_rows, nan_canon_dtype, nan_canon_value_f64, nan_canon_value_f32, nan_f64, nan_f32,
    nan_words_any,
)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_F16, MEMBER_BF16, MEMBER_C64, MEMBER_C128, MEMBER_I32, MEMBER_I64, MEMBER_U8,
    MEMBER_BOOL,
)
from core.member_convert import member_convert, member_convert_published
from core.result_array import ResultArray
from core.result_store import result_mint, result_at, result_release
from core.abi.abi_core import MemberMatrix, MEMBER_HOME_DEVICE
from core.abi.abi_core import MemberCall  # case 17: the dst block
from core.device_route import DeviceRoute, DEVICE_CPU
from core.member_host_cast import member_publish_view
from core.member_host_cast import member_publish_dst_block  # case 17 (lane w451a-audit)
from max.gpu.host import DeviceContext  # the GPU column's device output words (lane w451a-audit)
from checks.native_tests.kit import upload
from core.device_nan_words import device_nan_words
from core.native_archive_write import NativeArchiveMember
from core.fitted_digest import fitted_digest_hex
from core.segmented_sort import float_to_sortable
from neighbors.impl.matrix.detail.select_warpsort import twiddle_in as warpsort_twiddle_in  # case 13 (w451a-audit)
from neighbors.impl.matrix.detail.select_radix import twiddle_in as radix_twiddle_in
from neighbors.knn_host_predict import host_twiddle_in  # the CPU column's key of a distance
from core.host_simd_identical import twiddle_v
from sequence.ops import Args
from core.f32_pointer import FP
from autograd.nn_losses3_ops import op_nnl3_kept_safe, op_nnl3_kept_nan
from autograd.nn_losses3_ops import op_nnl3_zero_weight_nan  # case 14 (lane w451a-audit)
from autograd.lm_head_ignore import lmi_factor_body, lmi_finish_body

comptime PUBLISH_CASES = 18

# the format codes of the rule written here (the member dtype words of the four float formats)
comptime _K32 = 0
comptime _K64 = 1
comptime _K16 = 6
comptime _KBF = 7


def _width(kind: Int) -> Int:
    if kind == _K64:
        return 8
    if kind == _K16 or kind == _KBF:
        return 2
    return 4


def _is_nan(kind: Int, w: UInt64) -> Bool:
    """The rule's NaN test, written a second time on purpose (the check does not call the code it judges)."""
    if kind == _K64:
        return (w & UInt64(0x7FFFFFFFFFFFFFFF)) > UInt64(0x7FF0000000000000)
    if kind == _K16:
        return (w & UInt64(0x7FFF)) > UInt64(0x7C00)
    if kind == _KBF:
        return (w & UInt64(0x7FFF)) > UInt64(0x7F80)
    return (w & UInt64(0x7FFFFFFF)) > UInt64(0x7F800000)


def _one_word(kind: Int) -> UInt64:
    if kind == _K64:
        return UInt64(0x7FF8000000000000)
    if kind == _K16:
        return UInt64(0x7E00)
    if kind == _KBF:
        return UInt64(0x7FC0)
    return UInt64(0x7FC00000)


def _planted(kind: Int) -> List[UInt64]:
    """The planted words of one format: NaNs of every class first, then words the rule must not move."""
    if kind == _K64:
        return [0xFFF8000000000000, 0x7FFFFFFFFFFFFFFF, 0x7FF8000000000001, 0x7FF0000000000001, 0xFFFFFFFFFFFFFFFF,
                0x7FF8000000000000, 0x7FF0000000000000, 0xFFF0000000000000, 0x8000000000000000, 0x0000000000000001,
                0x3FF0000000000000, 0xC00921FB54442D18]
    if kind == _K16:
        return [0xFE00, 0x7FFF, 0x7E01, 0x7C01, 0xFFFF, 0x7E00, 0x7C00, 0xFC00, 0x8000, 0x0001, 0x3C00, 0xC248]
    if kind == _KBF:
        return [0xFFC0, 0x7FFF, 0x7FC1, 0x7F81, 0xFFFF, 0x7FC0, 0x7F80, 0xFF80, 0x8000, 0x0001, 0x3F80, 0xC049]
    return [0xFFC00000, 0x7FFFFFFF, 0x7FC00001, 0x7F800001, 0xFFFFFFFF, 0x7FC00000, 0x7F800000, 0xFF800000,
            0x80000000, 0x00000001, 0x3F800000, 0xC0490FDB]


def _put(mut buf: List[UInt8], width: Int, i: Int, w: UInt64):
    for b in range(width):
        buf[i * width + b] = UInt8((w >> UInt64(8 * b)) & UInt64(255))


def _get(buf: List[UInt8], width: Int, i: Int) -> UInt64:
    var w = UInt64(0)
    for b in range(width):
        w |= UInt64(buf[i * width + b]) << UInt64(8 * b)
    return w


def _get_at(address: Int, width: Int, i: Int) -> UInt64:
    var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var w = UInt64(0)
    for b in range(width):
        w |= UInt64(p[i * width + b]) << UInt64(8 * b)
    return w


def _fill(kind: Int, words: Int) -> List[UInt8]:
    """`words` words of format `kind`: the planted pattern repeated (ragged at the end)."""
    var pattern = _planted(kind)
    var width = _width(kind)
    var buf = List[UInt8](length=words * width, fill=0)
    for i in range(words):
        _put(buf, width, i, pattern[i % len(pattern)])
    return buf^


def _judge(kind: Int, got_at: Int, raw: List[UInt8], words: Int, label: String) -> String:
    """"" when every word at `got_at` is the rule applied to `raw` (in `fast`: `raw` itself), else the first bad word."""
    var width = _width(kind)
    for i in range(words):
        var w = _get(raw, width, i)
        var want = w
        comptime if NAN_CANON_ON:
            if _is_nan(kind, w):
                want = _one_word(kind)
        var got = _get_at(got_at, width, i)
        if got != want:
            return label + ": word " + String(i) + " is " + hex(Int(got)) + ", want " + hex(Int(want))
    return String("")


def _fault_caught(kind: Int, got_at: Int, raw: List[UInt8], words: Int, label: String) raises:
    """THE PLANTED FAULT: the same path with its publishing step removed left `got_at`; the judge must refuse it
    (in `identical`: the planted payloads are not the one word). `fast` has no step to remove."""
    comptime if NAN_CANON_ON:
        require(_judge(kind, got_at, raw, words, label).byte_length() > 0,
                label + ": the judge did not catch the pass removed")


def _length(small: Bool, kind: Int) -> Int:
    # 12 words: below one vector of 16-bit words; 300007: split across the cores, ragged last span
    return 12 if small else 300007


def _dtype_case(which: Int) raises:
    """Cases 0-5: nan_canon_words over each float dtype."""
    var kinds: List[Int] = [_K32, _K64, _K16, _KBF, _K32, _K64]
    var dtypes: List[Int] = [MEMBER_F32, MEMBER_F64, MEMBER_F16, MEMBER_BF16, MEMBER_C64, MEMBER_C128]
    var kind = kinds[which]
    var per = 2 if which >= 4 else 1  # a complex element is two words
    require(nan_canon_dtype(dtypes[which]), "dtype " + String(dtypes[which]) + " is a float the pass reads")
    for size in range(2):
        var words = _length(size == 0, kind)
        words -= words % per
        var raw = _fill(kind, words)
        var buf = raw.copy()
        var hits = nan_canon_words(Int(buf.unsafe_ptr()), dtypes[which], words // per)
        var label = "nan_canon_words dtype " + String(dtypes[which]) + " n=" + String(words)
        var verdict = _judge(kind, Int(buf.unsafe_ptr()), raw, words, label)
        require(verdict.byte_length() == 0, verdict)
        var planted = 0
        for i in range(words):
            if _is_nan(kind, _get(raw, _width(kind), i)):
                planted += 1
        comptime if NAN_CANON_ON:
            require(hits == planted, label + ": counted " + String(hits) + " NaN words, planted " + String(planted))
        _fault_caught(kind, Int(raw.unsafe_ptr()), raw, words, label)
        _ = len(raw)  # (read through its address above)
        _ = buf


def _integer_case() raises:
    """Case 6: an integer, bool or byte output is never read: words that look like NaNs stay."""
    var dtypes: List[Int] = [MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BOOL]
    for d in range(len(dtypes)):
        require(not nan_canon_dtype(dtypes[d]), "dtype " + String(dtypes[d]) + " is not read")
        var buf = List[UInt8](length=64, fill=UInt8(0xFF))
        var hits = nan_canon_words(Int(buf.unsafe_ptr()), dtypes[d], 8)
        require(hits == 0, "an integer dtype counts no NaN")
        for b in range(64):
            require(buf[b] == UInt8(0xFF), "dtype " + String(dtypes[d]) + ": byte " + String(b) + " moved")


def _strided_case() raises:
    """Case 7: 3 rows of 4 float32 at a stride of 6: rows published, the two gap words of each row untouched."""
    var raw = _fill(_K32, 18)
    var buf = raw.copy()
    _ = nan_canon_rows(Int(buf.unsafe_ptr()), MEMBER_F32, 3, 4, 6)
    for i in range(18):
        var w = _get(raw, 4, i)
        var want = w
        comptime if NAN_CANON_ON:
            if i % 6 < 4 and _is_nan(_K32, w):
                want = _one_word(_K32)
        require(_get(buf, 4, i) == want, "strided rows: word " + String(i) + " is " + hex(Int(_get(buf, 4, i)))
                + ", want " + hex(Int(want)))


def _convert_case() raises:
    """Case 8: a published conversion writes the one word of the DESTINATION's format in the same pass."""
    var n = 12
    # float32 -> float64
    var src32 = _fill(_K32, n)
    var dst64 = List[UInt8](length=n * 8, fill=0)
    member_convert_published(Int(src32.unsafe_ptr()), MEMBER_F32, n, Int(dst64.unsafe_ptr()), MEMBER_F64, 1, n,
                             False)
    for i in range(n):
        var got = _get(dst64, 8, i)
        var src = _get(src32, 4, i)
        if _is_nan(_K32, src):
            comptime if NAN_CANON_ON:
                require(got == _one_word(_K64), "f32 -> f64: word " + String(i) + " is " + hex(Int(got)))
            else:
                require(_is_nan(_K64, got), "f32 -> f64: a NaN stays a NaN")
        else:
            require(got == bitcast[DType.uint64](bitcast[DType.float32](UInt32(src)).cast[DType.float64]()),
                    "f32 -> f64: word " + String(i) + " converted")
    # float32 -> float32, column-major 3 x 4: the same words, NaNs published
    var dst32 = List[UInt8](length=n * 4, fill=0)
    member_convert_published(Int(src32.unsafe_ptr()), MEMBER_F32, 4, Int(dst32.unsafe_ptr()), MEMBER_F32, 3, 4, True)
    var raw_cm = List[UInt8](length=n * 4, fill=0)
    for r in range(3):
        for c in range(4):
            _put(raw_cm, 4, r + c * 3, _get(src32, 4, r * 4 + c))
    var verdict = _judge(_K32, Int(dst32.unsafe_ptr()), raw_cm, n, "f32 -> f32 column-major")
    require(verdict.byte_length() == 0, verdict)
    # the planted fault: the plain conversion (no publishing step) keeps the payloads
    var plain = List[UInt8](length=n * 4, fill=0)
    member_convert(Int(src32.unsafe_ptr()), MEMBER_F32, 4, Int(plain.unsafe_ptr()), MEMBER_F32, 3, 4, True)
    _fault_caught(_K32, Int(plain.unsafe_ptr()), raw_cm, n, "plain member_convert")
    _ = len(plain)  # (read through its address above)
    # float64 -> float32 and float16 -> float32
    var src64 = _fill(_K64, n)
    var to32 = List[UInt8](length=n * 4, fill=0)
    member_convert_published(Int(src64.unsafe_ptr()), MEMBER_F64, n, Int(to32.unsafe_ptr()), MEMBER_F32, 1, n,
                             False)
    var src16 = _fill(_K16, n)
    var from16 = List[UInt8](length=n * 4, fill=0)
    member_convert_published(Int(src16.unsafe_ptr()), MEMBER_F16, n, Int(from16.unsafe_ptr()), MEMBER_F32, 1, n,
                             False)
    for i in range(n):
        comptime if NAN_CANON_ON:
            if _is_nan(_K64, _get(src64, 8, i)):
                require(_get(to32, 4, i) == _one_word(_K32), "f64 -> f32: word " + String(i))
            if _is_nan(_K16, _get(src16, 2, i)):
                require(_get(from16, 4, i) == _one_word(_K32), "f16 -> f32: word " + String(i))
    _ = src32
    _ = len(dst32)  # (read through its address in _judge: freed at its last named use, the word read was the allocator's)
    _ = len(raw_cm)
    _ = src64
    _ = src16


def _result_case() raises:
    """Case 9: a minted RESULT's float fields are published before any reader sees them; an int32 field is not."""
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("a32"), MEMBER_F32, 1, 12, 0, _fill(_K32, 12)))
    fields.append(ResultArray(String("a64"), MEMBER_F64, 1, 12, 0, _fill(_K64, 12)))
    fields.append(ResultArray(String("c64"), MEMBER_C64, 1, 6, 0, _fill(_K32, 12)))
    fields.append(ResultArray(String("i32"), MEMBER_I32, 1, 12, 0, List[UInt8](length=48, fill=UInt8(0xFF))))
    var faulty = List[ResultArray]()
    for i in range(len(fields)):
        faulty.append(fields[i].copy())
    var handle = result_mint(-1, fields^)
    var kept = result_at(handle)
    var raw32 = _fill(_K32, 12)
    var raw64 = _fill(_K64, 12)
    var v = _judge(_K32, Int(kept[].arrays[0].data.unsafe_ptr()), raw32, 12, "RESULT float32 field")
    require(v.byte_length() == 0, v)
    v = _judge(_K64, Int(kept[].arrays[1].data.unsafe_ptr()), raw64, 12, "RESULT float64 field")
    require(v.byte_length() == 0, v)
    v = _judge(_K32, Int(kept[].arrays[2].data.unsafe_ptr()), raw32, 12, "RESULT complex64 field")
    require(v.byte_length() == 0, v)
    for b in range(48):
        require(kept[].arrays[3].data[b] == UInt8(0xFF), "RESULT int32 field: byte " + String(b) + " moved")
    result_release(handle)
    # the planted fault: fields wrongly marked published already are read by nothing
    for i in range(len(faulty)):
        faulty[i].published = True
    var skipped = result_mint(-1, faulty^)
    var held = result_at(skipped)
    _fault_caught(_K32, Int(held[].arrays[0].data.unsafe_ptr()), raw32, 12, "RESULT minted unpublished")
    result_release(skipped)


def _view_case() raises:
    """Case 10: member_publish_view over a host output view with an offset row and a row stride; a device-home view
    is never read."""
    var raw = _fill(_K32, 24)  # 4 rows of stride 6; the view is rows 1-3 (offset 1), 4 columns
    var buf = raw.copy()
    var view = MemberMatrix(Int(buf.unsafe_ptr()), 3, 4, MEMBER_F32)
    view.stride = 6
    view.offset = 1
    member_publish_view(view)
    for i in range(24):
        var w = _get(raw, 4, i)
        var want = w
        comptime if NAN_CANON_ON:
            if i >= 6 and i % 6 < 4 and _is_nan(_K32, w):
                want = _one_word(_K32)
        require(_get(buf, 4, i) == want, "member view: word " + String(i) + " is " + hex(Int(_get(buf, 4, i))))
    var dev = raw.copy()
    var device_view = MemberMatrix(Int(dev.unsafe_ptr()), 4, 6, MEMBER_F32)
    device_view.home = MEMBER_HOME_DEVICE
    member_publish_view(device_view)
    for b in range(len(dev)):
        require(dev[b] == raw[b], "a device-home view is not read: byte " + String(b) + " moved")
    # the planted fault: the view as the member left it (rows 1-3, the pass not run)
    _fault_caught(_K32, Int(raw.unsafe_ptr()) + 24, _tail(raw, 24), 18, "member view left unpublished")
    _ = len(raw)  # (read through its address above)


def _dst_block_case() raises:
    """Case 17 (lane w451a-audit): member_publish_dst_block over an admit method's DST BLOCK as the C caller gives it:
    a dense float32 rank-2 dst and a column-major float64 rank-1 dst are published; an int32 dst, a dst whose word
    carries MEMBER_LAYOUT_DEVICE (its pointer a device descriptor, never read on the host) or the strided bit, and a
    NULL dst are never read."""
    var raw32 = _fill(_K32, 12)
    var raw64 = _fill(_K64, 12)
    var a = raw32.copy()  # float32, 3 x 4
    var b = raw64.copy()  # float64 column-major, 12
    var c = raw32.copy()  # int32, 12: never read
    var d = raw32.copy()  # float32 | MEMBER_LAYOUT_DEVICE: never read
    var e = raw32.copy()  # float32 | the strided bit (a descriptor): never read
    var ptrs: List[Int] = [Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), Int(c.unsafe_ptr()), Int(d.unsafe_ptr()),
                           Int(e.unsafe_ptr()), 0]
    var ranks: List[Int64] = [2, 1, 1, 1, 1, 1]
    var ext_a: List[Int64] = [3, 4]
    var ext_one: List[Int64] = [12]
    var shapes: List[Int] = [Int(ext_a.unsafe_ptr()), Int(ext_one.unsafe_ptr()), Int(ext_one.unsafe_ptr()),
                             Int(ext_one.unsafe_ptr()), Int(ext_one.unsafe_ptr()), Int(ext_one.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(MEMBER_F32), Int64(MEMBER_F64 | 256), Int64(MEMBER_I32), Int64(MEMBER_F32 | 16384),
                               Int64(MEMBER_F32 | 2048), Int64(MEMBER_F32)]
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    call.dsts = Int(ptrs.unsafe_ptr())
    call.dst_count = len(ptrs)
    call.dst_ranks = Int(ranks.unsafe_ptr())
    call.dst_shapes = Int(shapes.unsafe_ptr())
    call.dst_dtypes = Int(dtypes.unsafe_ptr())
    member_publish_dst_block(call)
    var v = _judge(_K32, Int(a.unsafe_ptr()), raw32, 12, "dst block float32")
    _ = len(a)  # (read through its address above)
    require(v.byte_length() == 0, v)
    v = _judge(_K64, Int(b.unsafe_ptr()), raw64, 12, "dst block float64 column-major")
    _ = len(b)  # (read through its address above)
    require(v.byte_length() == 0, v)
    for i in range(len(raw32)):
        require(c[i] == raw32[i], "dst block: an int32 dst was read, byte " + String(i))
        require(d[i] == raw32[i], "dst block: a device-array dst was read on the host, byte " + String(i))
        require(e[i] == raw32[i], "dst block: a strided descriptor was read as words, byte " + String(i))
    _ = len(ext_a)
    _ = len(ext_one)
    _ = len(ranks)
    _ = len(dtypes)
    _ = len(shapes)
    _ = len(ptrs)
    # the planted fault: the dst as the member left it (the block's pass not run)
    _fault_caught(_K32, Int(raw32.unsafe_ptr()), raw32.copy(), 12, "dst block left unpublished")
    _ = len(raw32)  # (read through its address above)


def test_device_output_words() raises:
    """GPU column (lane w451a-audit): core/device_nan_words.mojo `device_nan_words`, the pass a Program's
    run (and nn.init into a caller's device tensor) applies to a float32 output in the CALLER'S device array, over
    planted words in device memory; read back, every NaN is the one word and nothing else moved. The planted fault: the words as uploaded (no launch)."""
    var ctx = DeviceContext()
    var raw = _fill(_K32, 1000)  # four blocks of 256 threads, the last ragged
    var words = List[UInt32](length=1000, fill=0)
    for i in range(1000):
        words[i] = UInt32(_get(raw, 4, i))
    var dev = upload[DType.uint32](ctx, words)
    device_nan_words(ctx, Int(dev.unsafe_ptr()), 1000)
    var back = List[UInt32](length=1000, fill=0)
    ctx.enqueue_copy(dst_ptr=back.unsafe_ptr(), src_buf=dev)
    ctx.synchronize()
    for i in range(1000):
        # the kernel has no mode of its own (the run launches it only in `identical`): it always publishes
        var w = _get(raw, 4, i)
        var want = _one_word(_K32) if _is_nan(_K32, w) else w
        require(UInt64(back[i]) == want, "device output word " + String(i) + " is " + hex(Int(back[i])))
    _ = dev^
    _fault_caught(_K32, Int(words.unsafe_ptr()), raw, 1000, "device output left unpublished")
    _ = len(words)  # (read through its address above)
    # lane w701b: the float64 words of the same pass (a float64 `out` of special, cdist and pdist)
    var raw64 = _fill(_K64, 1000)
    var words64 = List[UInt64](length=1000, fill=0)
    for i in range(1000):
        words64[i] = _get(raw64, 8, i)
    var dev64 = upload[DType.uint64](ctx, words64)
    device_nan_words[DType.uint64](ctx, Int(dev64.unsafe_ptr()), 1000)
    var back64 = List[UInt64](length=1000, fill=0)
    ctx.enqueue_copy(dst_ptr=back64.unsafe_ptr(), src_buf=dev64)
    ctx.synchronize()
    for i in range(1000):
        var w = _get(raw64, 8, i)
        var want = _one_word(_K64) if _is_nan(_K64, w) else w
        require(back64[i] == want, "device float64 output word " + String(i) + " is " + hex(Int(back64[i])))
    _ = dev64^


def _tail(raw: List[UInt8], at: Int) -> List[UInt8]:
    var t = List[UInt8](length=len(raw) - at, fill=0)
    for b in range(len(t)):
        t[b] = raw[at + b]
    return t^


def _archive_case() raises:
    """Case 11: a saved member that lends a NaN is copied and published; the lent words never move; a lent member
    with no NaN keeps its view."""
    var lent = _fill(_K32, 12)
    var before = lent.copy()
    var shape: List[Int] = [12]
    var strides: List[Int] = [4]
    var member = NativeArchiveMember(String("coef_"), String("<f4"), shape^, strides^, Int(lent.unsafe_ptr()), 48, 4,
                                     List[UInt8]())
    member.prepare()
    var v = _judge(_K32, member.source, before, 12, "saved member")
    require(v.byte_length() == 0, v)
    for b in range(48):
        require(lent[b] == before[b], "saved member: the lent byte " + String(b) + " moved")
    comptime if NAN_CANON_ON:
        require(member.source != Int(lent.unsafe_ptr()), "a lent view holding a NaN is published in a copy")
    _fault_caught(_K32, Int(lent.unsafe_ptr()), before, 12, "saved member read from the lent words")
    var finite = List[UInt8](length=16, fill=0)
    for i in range(4):
        _put(finite, 4, i, UInt64(0x3F800000) + UInt64(i))
    var s2: List[Int] = [4]
    var t2: List[Int] = [4]
    var plain = NativeArchiveMember(String("b"), String("<f4"), s2^, t2^, Int(finite.unsafe_ptr()), 16, 4,
                                    List[UInt8]())
    plain.prepare()
    require(plain.source == Int(finite.unsafe_ptr()) and len(plain.owned) == 0, "a member with no NaN is not copied")
    _ = member
    _ = plain
    _ = lent
    _ = finite


def _member_of(words: List[UInt32]) -> NativeArchiveMember:
    var bytes = List[UInt8](length=len(words) * 4, fill=0)
    for i in range(len(words)):
        _put(bytes, 4, i, UInt64(words[i]))
    var shape: List[Int] = [len(words)]
    var strides: List[Int] = [4]
    return NativeArchiveMember(String("w"), String("<f4"), shape^, strides^, 0, len(words) * 4, 4, bytes^)


def _digest_case() raises:
    """Case 12: one digest for fields that differ only in their NaN words; a finite change moves it."""
    var a: List[UInt32] = [0x3F800000, 0xFFC00000, 0x40000000]
    var b: List[UInt32] = [0x3F800000, 0x7FFFFFFF, 0x40000000]
    var c: List[UInt32] = [0x3F800000, 0x7FC00000, 0x40000000]
    var d: List[UInt32] = [0x3F800001, 0x7FC00000, 0x40000000]
    var ma = List[NativeArchiveMember]()
    ma.append(_member_of(a))
    var mb = List[NativeArchiveMember]()
    mb.append(_member_of(b))
    var mc = List[NativeArchiveMember]()
    mc.append(_member_of(c))
    var md = List[NativeArchiveMember]()
    md.append(_member_of(d))
    var da = fitted_digest_hex("Model", ma)
    var db = fitted_digest_hex("Model", mb)
    var dc = fitted_digest_hex("Model", mc)
    comptime if NAN_CANON_ON:
        require(da == db and db == dc, "fields that differ only in their NaN words have one digest")
    else:
        require(da != db, "fast: the NaN words are hashed as they are")
    require(fitted_digest_hex("Model", md) != dc, "a finite change moves the digest")
    require(_get(ma[0].owned, 4, 1) == UInt64(0xFFC00000), "the digest does not modify a field's words")


def _sort_case() raises:
    """Case 13: every NaN word has one radix key, after +inf; finite keys keep their order."""
    var inf_key = float_to_sortable(UInt32(0x7F800000))
    var one_key = float_to_sortable(UInt32(0x3F800000))
    var minus_key = float_to_sortable(UInt32(0xBF800000))
    require(minus_key < one_key and one_key < inf_key, "finite keys keep their order")
    var nans: List[UInt32] = [0xFFC00000, 0x7FFFFFFF, 0x7FC00001, 0x7F800001, 0xFFFFFFFF]
    comptime if NAN_CANON_ON:
        var canon = float_to_sortable(UInt32(0x7FC00000))
        require(canon > inf_key, "a NaN sorts after +inf")
        for i in range(len(nans)):
            require(float_to_sortable(nans[i]) == canon, "NaN word " + hex(Int(nans[i])) + " has the one NaN key")
        # lane w451a-audit: the kNN selection keys, the device warpsort's and radix's and the host select's, read a
        # NaN distance by value the same way (one key, after +inf), so the host column and every vendor select alike
        var w_inf = warpsort_twiddle_in(bitcast[DType.float32](UInt32(0x7F800000)))
        var w_one = warpsort_twiddle_in(bitcast[DType.float32](UInt32(0x7FC00000)))
        var r_one = radix_twiddle_in(bitcast[DType.float32](UInt32(0x7FC00000)), True)
        var h_one = twiddle_v[1](SIMD[DType.float32, 1](bitcast[DType.float32](UInt32(0x7FC00000))))[0]
        require(w_one > w_inf, "warpsort: a NaN distance after +inf")
        require(w_one == r_one and w_one == h_one, "device and host keys of the one NaN agree")
        for i in range(len(nans)):
            var x = bitcast[DType.float32](nans[i])
            require(warpsort_twiddle_in(x) == w_one, "warpsort key of NaN " + hex(Int(nans[i])))
            require(radix_twiddle_in(x, True) == r_one, "radix key of NaN " + hex(Int(nans[i])))
            require(twiddle_v[1](SIMD[DType.float32, 1](x))[0] == h_one, "host key of NaN " + hex(Int(nans[i])))
    # lane w1142: in every mode a NaN distance of either sign is after +inf and before the warpsort's empty place, on the
    # selectors and on the host column (`fast`: neighbors/impl/matrix/detail/nan_last_fast.mojo), and the numbers keep
    # their order: -inf, -1, -0.0, +0.0, 1, +inf
    var order: List[UInt32] = [0xFF800000, 0xBF800000, 0x80000000, 0x00000000, 0x3F800000, 0x7F800000]
    var before = UInt32(0)
    for i in range(len(order)):  # small-loop(the ordered words)
        var x = bitcast[DType.float32](order[i])
        var key = warpsort_twiddle_in(x)
        require(i == 0 or key > before, "the key of " + hex(Int(order[i])) + " is not above the one before it")
        require(radix_twiddle_in(x, True) == key and host_twiddle_in(x) == key, "one key of " + hex(Int(order[i])))
        before = key
    for i in range(len(nans)):  # small-loop(the NaN words)
        var x = bitcast[DType.float32](nans[i])
        var key = warpsort_twiddle_in(x)
        require(key > before and key < UInt32(0xFFFFFFFF), "a NaN distance is not the last: " + hex(Int(nans[i])))
        require(radix_twiddle_in(x, True) == key and host_twiddle_in(x) == key, "one key of NaN " + hex(Int(nans[i])))


def _masked_mean_case() raises:
    """Case 14: the masked mean's one-word steps, in every mode (PyTorch's values)."""
    var words = List[Float32](length=4, fill=Float32(0.0))
    var base = Int(words.unsafe_ptr())
    var a = Args()
    a.p0 = FP(unsafe_from_address=base)  # count 0
    a.p1 = FP(unsafe_from_address=base + 4)
    op_nnl3_kept_safe(0, a)
    require(words[1] == Float32(1.0), "no kept target: the denominator is 1")
    words[2] = Float32(-0.0)
    var b = Args()
    b.p0 = FP(unsafe_from_address=base)
    b.p1 = FP(unsafe_from_address=base + 8)
    op_nnl3_kept_nan(0, b)
    require(bitcast[DType.uint32](words[2]) == UInt32(0x7FC00000), "no kept target: the loss is the one NaN word")
    words[0] = Float32(3.0)
    op_nnl3_kept_safe(0, a)
    require(words[1] == Float32(3.0), "a kept count is the denominator")
    words[2] = Float32(0.25)
    op_nnl3_kept_nan(0, b)
    require(words[2] == Float32(0.25), "a kept count leaves the loss")
    _ = words
    # lane w451a-audit: kept targets whose class weights sum to 0 (PyTorch: NaN loss, a NaN gradient at each kept
    # target, 0 on an ignored row): the mark is the one NaN word at a kept target, +0.0 elsewhere; a weight sum other
    # than 0 marks nothing (T + 0 is T)
    var total: List[Float32] = [Float32(0.0)]
    var onehot: List[Float32] = [Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0)]  # row 0 kept, row 1 ignored
    var mark = List[Float32](length=4, fill=Float32(-1.0))
    var z = Args()
    z.p0 = FP(unsafe_from_address=Int(total.unsafe_ptr()))
    z.p1 = FP(unsafe_from_address=Int(onehot.unsafe_ptr()))
    z.p2 = FP(unsafe_from_address=Int(mark.unsafe_ptr()))
    for t in range(4):
        op_nnl3_zero_weight_nan(t, z)
    for t in range(4):
        var want = UInt32(0x7FC00000) if t == 1 else UInt32(0)
        require(bitcast[DType.uint32](mark[t]) == want, "zero-weight mark " + String(t) + ": " + hex(
            Int(bitcast[DType.uint32](mark[t]))))
    total[0] = Float32(2.5)
    for t in range(4):
        op_nnl3_zero_weight_nan(t, z)
        require(bitcast[DType.uint32](mark[t]) == UInt32(0), "a weight sum other than 0 marks nothing")
    _ = total
    _ = onehot
    _ = mark


def _lm_head_case() raises:
    """Case 15: the masked LM head's all-ignored batch (PyTorch's values: NaN loss, zero gradients)."""
    var words = List[Float32](length=4, fill=Float32(0.0))
    var base = Int(words.unsafe_ptr())
    var loss = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=base)
    var kept = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=base + 4)
    var factor = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=base + 8)
    var upstream = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=base + 12)
    words[3] = Float32(1.0)
    lmi_finish_body(loss, kept, Float32(0.0), Float32(0.0))
    require(bitcast[DType.uint32](words[0]) == UInt32(0x7FC00000), "all ignored: the loss is the one NaN word")
    lmi_factor_body(factor, kept, upstream, 8)
    require(bitcast[DType.uint32](words[2]) == UInt32(0), "all ignored: the gradient factor is +0.0")
    lmi_finish_body(loss, kept, Float32(6.0), Float32(4.0))
    require(words[0] == Float32(1.5), "kept rows: the loss is their mean")
    lmi_factor_body(factor, kept, upstream, 8)
    require(words[2] == Float32(2.0), "kept rows: the factor is rows / kept")
    _ = words


def _scalar_case() raises:
    """Case 16: the scalar rule and the constants."""
    # core/nan_canon.mojo writes the member ABI's float dtype words itself (a leaf imports no ABI): the same words
    require(MEMBER_F32 == 0 and MEMBER_F64 == 1 and MEMBER_F16 == 6 and MEMBER_BF16 == 7 and MEMBER_C64 == 11
            and MEMBER_C128 == 12, "the member ABI's float dtype words moved: update core/nan_canon.mojo _F32 ..")
    require(bitcast[DType.uint64](nan_f64()) == UInt64(0x7FF8000000000000), "nan_f64 is the one float64 word")
    require(bitcast[DType.uint32](nan_f32()) == UInt32(0x7FC00000), "nan_f32 is the one float32 word")
    require(NAN_CANON_BITS == UInt32(0x7FC00000) and NAN_CANON_BITS64 == UInt64(0x7FF8000000000000)
            and NAN_CANON_BITS_F16 == UInt16(0x7E00) and NAN_CANON_BITS_BF16 == UInt16(0x7FC0),
            "the one words moved: update this check's rule")
    var planted: List[UInt64] = [0xFFF8000000000000, 0x7FFFFFFFFFFFFFFF, 0x7FF8000000000001]
    for i in range(len(planted)):
        var got = bitcast[DType.uint64](nan_canon_value_f64(bitcast[DType.float64](planted[i])))
        comptime if NAN_CANON_ON:
            require(got == UInt64(0x7FF8000000000000), "a float64 value NaN " + hex(Int(planted[i])))
        else:
            require(got == planted[i], "fast: the value as it is")
    var p32: List[UInt32] = [0xFFC00000, 0x7FFFFFFF, 0x7FC00001]
    for i in range(len(p32)):
        var got = bitcast[DType.uint32](nan_canon_value_f32(bitcast[DType.float32](p32[i])))
        comptime if NAN_CANON_ON:
            require(got == UInt32(0x7FC00000), "a float32 value NaN " + hex(Int(p32[i])))
    require(nan_canon_value_f64(Float64(-0.0)) == Float64(-0.0) and bitcast[DType.uint64](
            nan_canon_value_f64(Float64(-0.0))) == UInt64(0x8000000000000000), "-0.0 keeps its sign")
    var probe = _fill(_K32, 12)
    comptime if NAN_CANON_ON:
        require(nan_words_any(Int(probe.unsafe_ptr()), MEMBER_F32, 12), "nan_words_any finds a planted NaN")
    _ = probe


def _case(unit: Int) raises:
    if unit < 6:
        _dtype_case(unit)
    elif unit == 6:
        _integer_case()
    elif unit == 7:
        _strided_case()
    elif unit == 8:
        _convert_case()
    elif unit == 9:
        _result_case()
    elif unit == 10:
        _view_case()
    elif unit == 11:
        _archive_case()
    elif unit == 12:
        _digest_case()
    elif unit == 13:
        _sort_case()
    elif unit == 14:
        _masked_mean_case()
    elif unit == 15:
        _lm_head_case()
    elif unit == 17:
        _dst_block_case()
    else:
        _scalar_case()


def test_host_fixtures() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("publish_nan_words host", PUBLISH_CASES, _case)


def test_device_fixtures() raises:
    # the publishing paths are host code on every column: the GPU column's binary runs the same cases
    comptime if not CPU_COLUMN_BUILD:
        check_cases("publish_nan_words gpu column", PUBLISH_CASES, _case)


def main() raises:
    # Each column registers its own tests by hand (as checks/native_tests/nan_canon.mojo: discovery would elaborate
    # the device helpers of the imported modules in the host column's build).
    var suite = TestSuite()
    comptime if CPU_COLUMN_BUILD:
        suite.test[test_host_fixtures]()
    else:
        suite.test[test_device_fixtures]()
        suite.test[test_device_output_words]()  # lane w451a-audit: a Program's output in the caller's device array
    suite^.run()
