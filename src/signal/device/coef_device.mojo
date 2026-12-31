# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FILTER'S COEFFICIENTS READ WHERE THEY LIE ON THE DEVICE (lane w1281, 2026-12-31): the tables that signal/fn_entry.mojo
makes on the host from b and a, from second-order sections or from zeros and poles, made on the device for a call that was
lent an array of them. A session's tensor is float32: it is widened here, exactly, by the launch that lays it.

ONE BODY AN OPERATION: every number is made by signal/design_words.mojo's units (`dnorm`, `lzi_unit`, the szi units,
`zpk2tf_unit`, `zpk2sos_unit`, `sos2tf_unit`), which the host's tables are made by, in the same order.

WHAT COMES BACK to the host is what a call decides by, never the coefficients: a[0] (a filter with a[0] = 0 is refused), three
counts of the sections (`SosFacts`), a design's status word, the flags and lengths that give an answer its dtype or shape. Each
is a handful of words, by core/device_lent.mojo `words_home`. A filter's ORDER is its arrays' length: read from the shape.

THE WORDS live in rooms of the call's LentAnswers, on the session's queue: freed after the call's last wait. A caller of a
function that takes a host array (`CoefArray.lent` False) keeps it until then. No state. Compiled into a GPU column alone."""
from max.gpu.host import DeviceContext
from core.cast_in import f32_to_f64_bits
from core.d64_words import D64_ONE, D64_ZERO, deq
from core.device_lent import LentAnswers, device_answer_end, device_view, words_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.launch_words import launch_tid as _tid
from core.member_dtypes import MEMBER_C128, MEMBER_F32, MEMBER_F64
from core.session_context import sequence_ctx
from signal.design_words import DW, dnorm, zpk2sos_slots, zpk2sos_ws_words, zpk2tf_ws_words
from signal.device.design_device import (
    design_lzi_kernel, design_sos2tf_kernel, design_szi_scale_kernel, design_szi_scales_kernel, design_szi_section_kernel,
    design_zpk2sos_kernel, design_zpk2tf_kernel,
)
from signal.device.gust_device import gust_round_kernel
from signal.gust import gust_round_unit

comptime _TPB = 256
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _SP = MutPointer[Int64, MutAnyOrigin]


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


struct CoefArray(ImplicitlyCopyable, Movable):
    """An array of coefficients of a request: its address, its count of numbers, and what its dtype word says."""
    var address: Int
    var count: Int
    var lent: Bool
    var narrow: Bool  # float32 (a lent array alone: a host one was cast at the call)
    var pairs: Bool  # complex128

    def __init__(out self, address: Int, count: Int, dtype_word: Int):
        var dtype = dtype_word & ~DEVICE_ARRAY_BIT
        self.address = address
        self.count = count
        self.lent = on_device(dtype_word)
        self.narrow = self.lent and dtype == MEMBER_F32
        self.pairs = dtype == MEMBER_C128


struct CoefTables(Movable):
    """The device addresses of a filter's tables: b (or the sections), a and the steady state c as float32, and the
    normalized b and a (nc each) as float64 words, which Gustafsson's tables are made from."""
    var b: Int
    var a: Int
    var c: Int
    var norm: Int

    def __init__(out self):
        self.b = 0
        self.a = 0
        self.c = 0
        self.norm = 0


struct SosFacts(Movable):
    """What the host decides by: how many sections have a[0] other than 1, b[2] = 0, a[2] = 0."""
    var not_one: Int
    var short_b: Int
    var short_a: Int

    def __init__(out self, counts: List[Int64]):
        self.not_one = Int(counts[0])
        self.short_b = Int(counts[1])
        self.short_a = Int(counts[2])


# ---------------------------------------------------------------- the kernels


def coef_lay_kernel[NARROW: Bool](src: DW, dst: DW, count: Int32, step: Int32):
    """Number i of the source to word i * step of the float64 words; with a step of 2 a real number's imaginary part, 0,
    behind it. NARROW: the source is float32."""
    var i = _tid()
    if i >= Int(count):
        return
    var word: UInt64
    comptime if NARROW:
        word = f32_to_f64_bits(UInt64(src.unsafe_bitcast[UInt32]()[unsafe_offset=i]))
    else:
        word = src[unsafe_offset=i]
    dst[unsafe_offset=i * Int(step)] = word
    if step == 2:
        dst[unsafe_offset=2 * i + 1] = D64_ZERO


def coef_norm_kernel(wide: DW, lb: Int32, la: Int32, nc: Int32, norm: DW, table: _F32P):
    """Word i of b then a, each over a[0] and filled up with zeros to nc words (signal/design.mojo `normalize_ba`), and that
    word rounded once."""
    var i = _tid()
    if i >= 2 * Int(nc):
        return
    var over = i >= Int(nc)
    var k = i - Int(nc) if over else i
    var held = Int(la) if over else Int(lb)
    norm[unsafe_offset=i] = D64_ZERO
    if k < held:
        norm[unsafe_offset=i] = dnorm(wide[unsafe_offset=k + (Int(lb) if over else 0)], wide[unsafe_offset=Int(lb)])
    gust_round_unit(i, norm, table)


def coef_sos_facts_kernel(sos: DW, nsec: Int32, facts: _SP):
    """One thread: `SosFacts` of the sections (a handful)."""
    if _tid() != 0:
        return
    var not_one = 0
    var short_b = 0
    var short_a = 0
    for s in range(Int(nsec)):  # the sections
        not_one += 0 if deq(sos[unsafe_offset=6 * s + 3], D64_ONE) else 1
        short_b += 1 if deq(sos[unsafe_offset=6 * s + 2], D64_ZERO) else 0
        short_a += 1 if deq(sos[unsafe_offset=6 * s + 5], D64_ZERO) else 0
    facts[unsafe_offset=0] = Int64(not_one)
    facts[unsafe_offset=1] = Int64(short_b)
    facts[unsafe_offset=2] = Int64(short_a)


def coef_lead_kernel(a: DW, la: Int32, lead: _SP):
    """One thread: how many zeros a begins with (all of them: la)."""
    if _tid() != 0:
        return
    var start = 0
    while start < Int(la) and deq(a[unsafe_offset=start], D64_ZERO):  # a's leading zeros
        start += 1
    lead[unsafe_offset=0] = Int64(start)


def coef_take_kernel(src: DW, dst: DW, count: Int32, step: Int32):
    """Word i of an answer: word i * step of a design's output."""
    var i = _tid()
    if i < Int(count):
        dst[unsafe_offset=i] = src[unsafe_offset=i * Int(step)]


# ---------------------------------------------------------------- laying the arrays


@always_inline
def _words(address: Int) -> DW:
    """A room's float64 words, a launch's pointer argument."""
    return DW(unsafe_from_address=address)


def _room(mut stay: LentAnswers, words: Int) raises -> Int:
    """Room for float64 words on the device."""
    return stay.room(2 * max(words, 1))


def _lay(ctx: DeviceContext, mut stay: LentAnswers, dst: Int, array: CoefArray, as_pairs: Bool) raises:
    """An array's numbers as float64 words from device `dst` on; as_pairs: complex ones, two words a number."""
    var words = array.count * (2 if array.pairs else 1)
    if words < 1:
        return
    var source = array.address
    if not array.lent:  # (a host array beside a lent one goes up once)
        source = _room(stay, words)
        var up = device_view[DType.uint64](ctx, source, words)
        ctx.enqueue_copy(dst_buf=up, src_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=array.address))
        _ = up^
    var step = 2 if as_pairs and not array.pairs else 1
    if array.narrow:
        ctx.enqueue_function[coef_lay_kernel[True]](
            _words(source), _words(dst), Int32(words), Int32(step), grid_dim=_grid(words), block_dim=_TPB,
        )
    else:
        ctx.enqueue_function[coef_lay_kernel[False]](
            _words(source), _words(dst), Int32(words), Int32(step), grid_dim=_grid(words), block_dim=_TPB,
        )


def _status_at(ctx: DeviceContext, mut stay: LentAnswers) raises -> Int:
    return _room(stay, 1)


# ---------------------------------------------------------------- the tables of a filter


def coef_ba_tables(mut stay: LentAnswers, b: CoefArray, a: CoefArray, steady: Bool, mut made: CoefTables) raises -> Int:
    """The tables of the filter b / a, `steady`: and lfilter_zi of it. a[0] comes home first: with a[0] = 0 `made` stays empty
    (the caller refuses it). The status of lfilter_zi (signal/design_words.mojo DS_*), 0 without it. Waits."""
    var ctx = sequence_ctx()
    var wide = _room(stay, b.count + a.count)
    _lay(ctx, stay, wide, b, False)
    _lay(ctx, stay, wide + 8 * b.count, a, False)
    if deq(words_home[DType.uint64](wide + 8 * b.count, 1)[0], D64_ZERO):
        return 0
    var nc = max(b.count, a.count)
    made.norm = _room(stay, 2 * nc)
    made.b = stay.room(2 * nc)
    made.a = made.b + 4 * nc
    ctx.enqueue_function[coef_norm_kernel](
        _words(wide), Int32(b.count), Int32(a.count), Int32(nc), _words(made.norm), _F32P(unsafe_from_address=made.b),
        grid_dim=_grid(2 * nc), block_dim=_TPB,
    )
    if not steady:
        return 0
    var states = max(nc - 1, 1)
    var zi = _room(stay, states)
    made.c = stay.room(states)
    var status = _status_at(ctx, stay)
    ctx.enqueue_function[design_lzi_kernel](
        _words(made.norm), Int32(nc), Int32(nc), _words(zi), _SP(unsafe_from_address=status), grid_dim=1, block_dim=1,
    )
    ctx.enqueue_function[gust_round_kernel](
        _words(zi), _F32P(unsafe_from_address=made.c), Int32(nc - 1),
        grid_dim=(_grid(nc - 1), 1, 1), block_dim=(_TPB, 1, 1),
    )
    return Int(words_home[DType.int64](status, 1)[0])


def coef_sos_words(mut stay: LentAnswers, sos: CoefArray, mut wide: Int) raises -> SosFacts:
    """The sections as float64 words at `wide`, and what the host decides by. Waits."""
    var ctx = sequence_ctx()
    wide = _room(stay, sos.count)
    _lay(ctx, stay, wide, sos, False)
    var facts = _room(stay, 3)
    ctx.enqueue_function[coef_sos_facts_kernel](
        _words(wide), Int32(sos.count // 6), _SP(unsafe_from_address=facts), grid_dim=1, block_dim=1,
    )
    return SosFacts(words_home[DType.int64](facts, 3))


def coef_sos_steady(mut stay: LentAnswers, wide: Int, nsec: Int, dst: Int) raises -> Int:
    """sosfilt_zi of the sections: 2 words each at device `dst`, and its status (0: made). Waits."""
    var ctx = sequence_ctx()
    var ratio = _room(stay, 3 * nsec)
    var state = ratio + 8 * nsec
    var scale = state + 8 * nsec
    var status = _status_at(ctx, stay)
    ctx.enqueue_function[design_szi_section_kernel](
        Int32(nsec), _words(wide), _words(dst), _words(ratio), _words(state), grid_dim=_grid(nsec), block_dim=_TPB,
    )
    ctx.enqueue_function[design_szi_scales_kernel](
        Int32(nsec), _words(ratio), _words(state), _words(scale), _SP(unsafe_from_address=status), grid_dim=1, block_dim=1,
    )
    ctx.enqueue_function[design_szi_scale_kernel](
        Int32(nsec), _words(scale), _words(dst), _SP(unsafe_from_address=status), grid_dim=_grid(nsec), block_dim=_TPB,
    )
    return Int(words_home[DType.int64](status, 1)[0])


def coef_sos_tables(mut stay: LentAnswers, wide: Int, nsec: Int, steady: Bool, mut made: CoefTables) raises -> Int:
    """The sections as a float32 table, `steady`: and their steady states; sosfilt_zi's status, 0 without it."""
    var status = 0
    var zi = 0
    if steady:
        zi = _room(stay, 2 * nsec)
        status = coef_sos_steady(stay, wide, nsec, zi)
        made.c = stay.room(2 * nsec)
    made.b = stay.room(6 * nsec)
    var ctx = sequence_ctx()
    ctx.enqueue_function[gust_round_kernel](
        _words(wide), _F32P(unsafe_from_address=made.b), Int32(6 * nsec),
        grid_dim=(_grid(6 * nsec), 1, 1), block_dim=(_TPB, 1, 1),
    )
    if steady:
        ctx.enqueue_function[gust_round_kernel](
            _words(zi), _F32P(unsafe_from_address=made.c), Int32(2 * nsec),
            grid_dim=(_grid(2 * nsec), 1, 1), block_dim=(_TPB, 1, 1),
        )
    return status


def coef_taps(mut stay: LentAnswers, h: CoefArray) raises -> Int:
    """The taps h as a float32 table: a lent float32 array is that table."""
    if h.narrow:
        return h.address
    var ctx = sequence_ctx()
    var wide = _room(stay, h.count)
    _lay(ctx, stay, wide, h, False)
    var table = stay.room(h.count)
    ctx.enqueue_function[gust_round_kernel](
        _words(wide), _F32P(unsafe_from_address=table), Int32(h.count),
        grid_dim=(_grid(h.count), 1, 1), block_dim=(_TPB, 1, 1),
    )
    return table


# ---------------------------------------------------------------- the designs


def coef_ba_lead(mut stay: LentAnswers, b: CoefArray, a: CoefArray, mut wide: Int) raises -> Int:
    """b then a as float64 words at `wide`; how many zeros a begins with, which with the arrays' lengths says how many states
    lfilter_zi answers. Waits."""
    var ctx = sequence_ctx()
    wide = _room(stay, b.count + a.count)
    _lay(ctx, stay, wide, b, False)
    _lay(ctx, stay, wide + 8 * b.count, a, False)
    var lead = _room(stay, 1)
    ctx.enqueue_function[coef_lead_kernel](
        _words(wide + 8 * b.count), Int32(a.count), _SP(unsafe_from_address=lead), grid_dim=1, block_dim=1,
    )
    return Int(words_home[DType.int64](lead, 1)[0])


def coef_steady(mut stay: LentAnswers, wide: Int, lb: Int, la: Int, dst: Int) raises -> Int:
    """lfilter_zi of the raw b and a at `wide`, to device `dst`; its status. Waits."""
    var ctx = sequence_ctx()
    var status = _status_at(ctx, stay)
    ctx.enqueue_function[design_lzi_kernel](
        _words(wide), Int32(lb), Int32(la), _words(dst), _SP(unsafe_from_address=status), grid_dim=1, block_dim=1,
    )
    return Int(words_home[DType.int64](status, 1)[0])


def coef_zpk_words(mut stay: LentAnswers, z: CoefArray, p: CoefArray, k: List[Float64]) raises -> Int:
    """A zpk design's input: z then p as pairs, then the gains, which the caller keeps until the design's wait."""
    var ctx = sequence_ctx()
    var x = _room(stay, 2 * z.count + 2 * p.count + len(k))
    _lay(ctx, stay, x, z, True)
    _lay(ctx, stay, x + 16 * z.count, p, True)
    var gains = device_view[DType.uint64](ctx, x + 16 * (z.count + p.count), len(k))
    ctx.enqueue_copy(dst_buf=gains, src_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(k.unsafe_ptr())))
    _ = gains^
    return x


def coef_zpk2tf(mut stay: LentAnswers, x: Int, rows: Int, nz: Int, np: Int, nk: Int, count: Int,
                mut y: Int) raises -> List[UInt64]:
    """`zpk2tf_unit` of every row and of the denominator into `count` words at `y`; the flags that say which polynomials are
    complex, one a unit. Waits."""
    var ctx = sequence_ctx()
    y = _room(stay, count)
    var work = _room(stay, (rows + 1) * zpk2tf_ws_words(nz, np))
    ctx.enqueue_function[design_zpk2tf_kernel](
        _words(x), Int32(rows), Int32(nz), Int32(np), Int32(nk), _words(y), _words(work),
        grid_dim=_grid(rows + 1), block_dim=_TPB,
    )
    return words_home[DType.uint64](y, rows + 1)


def coef_zpk2sos(mut stay: LentAnswers, x: Int, nz: Int, np: Int, pairing: Int, analog: Bool, mut y: Int,
                 mut nsec: Int) raises -> Int:
    """`zpk2sos_unit` into the words at `y`; how many sections it made, and its status. Waits."""
    var ctx = sequence_ctx()
    y = _room(stay, 1 + 6 * zpk2sos_slots(nz, np))
    var work = _room(stay, zpk2sos_ws_words(nz, np))
    var status = _status_at(ctx, stay)
    ctx.enqueue_function[design_zpk2sos_kernel](
        _words(x), Int32(nz), Int32(np), Int32(pairing), Int32(1 if analog else 0), _words(y), _words(work),
        _SP(unsafe_from_address=status), grid_dim=1, block_dim=1,
    )
    nsec = Int(words_home[DType.uint64](y, 1)[0])
    return Int(words_home[DType.int64](status, 1)[0])


def coef_sos2tf(mut stay: LentAnswers, sos: CoefArray, mut y: Int) raises -> List[UInt64]:
    """`sos2tf_unit` of b and of a into the words at `y`; the two lengths. Waits."""
    var ctx = sequence_ctx()
    var nsec = sos.count // 6
    var wide = _room(stay, sos.count)
    _lay(ctx, stay, wide, sos, False)
    y = _room(stay, 2 + 2 * (2 * nsec + 1))
    ctx.enqueue_function[design_sos2tf_kernel](_words(wide), Int32(nsec), _words(y), grid_dim=1, block_dim=2)
    return words_home[DType.uint64](y, 2)


def coef_take(src: Int, dst: Int, count: Int, step: Int, dtype: Int) raises:
    """An answer of `count` numbers of MEMBER dtype `dtype` at device `dst` from every step-th word at `src`, published.
    Waits."""
    var words = count * (2 if dtype == MEMBER_C128 else 1)
    if words < 1:
        return
    var ctx = sequence_ctx()
    ctx.enqueue_function[coef_take_kernel](
        _words(src), _words(dst), Int32(words), Int32(step), grid_dim=_grid(words), block_dim=_TPB,
    )
    device_answer_end(ctx, dst, count, dtype)


def coef_pairs(mut stay: LentAnswers, array: CoefArray) raises -> Int:
    """An array's numbers as complex float64 words, two a number: their device address. Enqueued."""
    var made = _room(stay, 2 * array.count)
    _lay(sequence_ctx(), stay, made, array, True)
    return made


def coef_put(values: List[Float64], dst: Int) raises:
    """An answer the host made (a response's frequencies) to its field at device `dst`, beside the ones made there. Waits."""
    if len(values) == 0:
        return
    var ctx = sequence_ctx()
    var there = device_view[DType.uint64](ctx, dst, len(values))
    ctx.enqueue_copy(dst_buf=there, src_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(values.unsafe_ptr())))
    device_answer_end(ctx, dst, len(values), MEMBER_F64)
    _ = there^  # written by the copy above


def coef_answered(dst: Int, count: Int, dtype: Int) raises:
    """The end of an answer that its launch wrote where it stays."""
    device_answer_end(sequence_ctx(), dst, count, dtype)
