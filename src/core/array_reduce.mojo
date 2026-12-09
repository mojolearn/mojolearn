# SPDX-License-Identifier: Apache-2.0
"""THE ARRAY REDUCTIONS IN THE CORE (lane doors-device, 2026-12-09; P11 of
~/mojolearn-evidence/briefs-20261209/deleted-doors-audit-RESULT.md): `min`, `max`, `sum` and `argmax` of an array of
any rank, for the language packages' own array type (the Python adapter's `Array` without NumPy:
python_capi/mojolearn_capi/_runtime.py `Array.min` / `max` / `sum` / `argmax`, which computed them in Python over its
memoryview since the old package's core reduction, `base_reduce_stat` behind bindings/array_native_door.mojo:998,
was deleted with the doors). Reached through the runtime table (core/runtime_fn_entry.mojo RUNTIME_OP_ARRAY_REDUCE,
core/schema/functions/runtime.json `array_reduce`), so every generated adapter has it; the Python Array calls it.

THE ANSWERS (Python's builtins over the elements in storage order, the adapter's and the old core's contract):
  min / max  Python's `min` / `max`: from element 0, an element replaces the best only when strictly below / above
             it, so the first of equal values is kept (-0.0 before 0.0 stays -0.0) and a NaN is never taken, except
             a NaN at element 0, which no element compares below or above: the answer is then NaN.
  argmax     the index of that `max` (the first index holding it; 0 when element 0 is NaN).
  sum        an integer array's EXACT sum (a 128-bit total: no int64 overflow, Python's unbounded int); a float
             array's sum in float64.
  An empty array: min, max and argmax refused in the adapter's words; sum 0 (integers) or 0.0 (floats).
  A BF16 array (the Array of typestr "<u2": bfloat16 bits as uint16 words) is reduced as those uint16 integers, as
  the old door and the adapter's builtins did (doors-device-audit).
The answer is one JSON value (an integer, a float in Python's repr, NaN / Infinity / -Infinity as Python's json
reads them), so every adapter decodes it one way.

PARALLEL, FIXED ORDER. The elements are split in fixed chunks of ARRAY_REDUCE_CHUNK (never by the core count), one
task each across the host's cores; the chunks' answers are combined in chunk order. min / max / argmax: each chunk's
first strict best among its non-NaN elements, combined with the same strict compare in chunk order, is exactly
Python's sequential answer (bits unchanged). Integer sum: exact in any order (unchanged). FLOAT SUM: BITS CHANGE
against the adapter's left-to-right Python sum for an array of more than one chunk: each chunk is summed left to
right in float64, then the chunks' sums left to right; the same order on every vendor and the host column (the
array is host memory: every column reduces it on the host). Arrays of at most one chunk keep the exact
left-to-right sum.
"""
from core.host_parallel import host_parallelize
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8
from core.member_abi import MEMBER_BF16  # doors-device-audit: the "<u2" Array's uint16 words
from core.member_abi import MEMBER_I16, MEMBER_U16, MEMBER_U64, MEMBER_BOOL  # lane thin4-core: array_astype
from core.member_schema_text import schema_float_repr

comptime ARRAY_REDUCE_MIN = 0
comptime ARRAY_REDUCE_MAX = 1
comptime ARRAY_REDUCE_SUM = 2
comptime ARRAY_REDUCE_ARGMAX = 3
#: Elements per task: a FIXED split, so a float sum never depends on the host's core count.
comptime ARRAY_REDUCE_CHUNK = 1 << 16
#: MOJOLEARN_DTYPE_F16 (the one dtype table: core/member_abi.mojo, code 6)
comptime _F16 = 6


def _json_float(x: Float64) -> String:
    """A float as JSON the way Python's json module writes it: repr's digits, NaN / Infinity / -Infinity."""
    if x != x:
        return String("NaN")
    if x - x != x - x:
        return String("Infinity") if x > 0.0 else String("-Infinity")
    return schema_float_repr(x)


@always_inline
def _beats[dt: DType](v: Scalar[dt], best: Scalar[dt], want_max: Bool) -> Bool:
    if want_max:
        return Bool(v > best)
    return Bool(v < best)


@always_inline
def _is_nan[dt: DType](v: Scalar[dt]) -> Bool:
    comptime if dt.is_floating_point():
        return Bool(v != v)
    else:
        return False


def _first_extreme[dt: DType](address: Int, n: Int, want_max: Bool) -> Int:
    """The index of Python's `min` (`want_max` False) or `max` over the `n` >= 1 elements (module note)."""
    var p = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=address)
    if _is_nan[dt](p[0]):
        return 0
    var chunks = (n + ARRAY_REDUCE_CHUNK - 1) // ARRAY_REDUCE_CHUNK
    var found = List[Int](length=chunks, fill=-1)
    var fp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(found.unsafe_ptr()))  # task writes

    def one(c: Int) {imm p, imm n, imm fp, imm want_max}:
        var lo = c * ARRAY_REDUCE_CHUNK
        var hi = min(lo + ARRAY_REDUCE_CHUNK, n)
        var at = -1
        var best = p[lo]
        for i in range(lo, hi):  # one chunk's elements: this task's share
            var v = p[i]
            if _is_nan[dt](v):
                continue
            if at < 0 or _beats[dt](v, best, want_max):
                best = v
                at = i
        fp[c] = at

    host_parallelize(one, chunks, n)
    var at = -1
    for c in range(chunks):  # small-loop(the chunks' bests, in chunk order)
        var i = found[c]
        if i >= 0 and (at < 0 or _beats[dt](p[i], p[at], want_max)):
            at = i
    return at


def _float_sum[dt: DType](address: Int, n: Int) -> Float64:
    """Each fixed chunk summed left to right in float64 on its own task, the chunks' sums left to right."""
    var p = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=address)
    var chunks = (n + ARRAY_REDUCE_CHUNK - 1) // ARRAY_REDUCE_CHUNK
    var parts = List[Float64](length=chunks, fill=0.0)
    var pp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(parts.unsafe_ptr()))  # task writes

    def one(c: Int) {imm p, imm n, imm pp}:
        var lo = c * ARRAY_REDUCE_CHUNK
        var hi = min(lo + ARRAY_REDUCE_CHUNK, n)
        var total = Float64(0.0)
        for i in range(lo, hi):  # one chunk's elements, left to right
            total = total + p[i].cast[DType.float64]()
        pp[c] = total

    host_parallelize(one, chunks, n)
    var total = Float64(0.0)
    for c in range(chunks):  # small-loop(the chunks' sums, left to right)
        total = total + parts[c]
    return total


@always_inline
def _add128(mut hi: Int64, mut lo: UInt64, add_hi: Int64, add_lo: UInt64):
    """(hi, lo) += (add_hi, add_lo), two's complement over 128 bits."""
    var nlo = lo + add_lo
    if nlo < lo:
        hi += 1
    hi += add_hi
    lo = nlo


def _int_sum_text[dt: DType](address: Int, n: Int) -> String:
    """The exact sum of `n` integers as decimal text: a 128-bit total per chunk (lo unsigned, hi signed), the chunks'
    totals added in chunk order (exact: any order gives the same total)."""
    var p = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=address)
    var chunks = (n + ARRAY_REDUCE_CHUNK - 1) // ARRAY_REDUCE_CHUNK
    var his = List[Int64](length=max(chunks, 1), fill=Int64(0))
    var los = List[UInt64](length=max(chunks, 1), fill=UInt64(0))
    var hp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(his.unsafe_ptr()))  # task writes
    var lp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(los.unsafe_ptr()))  # task writes

    def one(c: Int) {imm p, imm n, imm hp, imm lp}:
        var lo_at = c * ARRAY_REDUCE_CHUNK
        var hi_at = min(lo_at + ARRAY_REDUCE_CHUNK, n)
        var hi = Int64(0)
        var lo = UInt64(0)
        for i in range(lo_at, hi_at):  # one chunk's elements
            var v = p[i].cast[DType.int64]()
            _add128(hi, lo, Int64(-1) if Bool(v < 0) else Int64(0), v.cast[DType.uint64]())
        hp[c] = hi
        lp[c] = lo

    host_parallelize(one, chunks, n)
    var hi = Int64(0)
    var lo = UInt64(0)
    for c in range(chunks):  # small-loop(the chunks' totals, in chunk order)
        _add128(hi, lo, his[c], los[c])
    var negative = Bool(hi < 0)
    var mhi = hi.cast[DType.uint64]()
    var mlo = lo
    if negative:
        # the magnitude: two's complement negation over 128 bits
        mlo = ~lo + UInt64(1)
        mhi = ~mhi + (UInt64(1) if Bool(mlo == UInt64(0)) else UInt64(0))
    # decimal digits by repeated division of four 32-bit limbs (most significant first) by 10
    var limbs: List[UInt64] = [mhi >> UInt64(32), mhi & UInt64(0xFFFFFFFF), mlo >> UInt64(32), mlo & UInt64(0xFFFFFFFF)]
    var digits = String("")
    while True:  # driver-loop: over the total's decimal digits (at most 39)
        var rem = UInt64(0)
        var zero = True
        for k in range(4):  # small-loop(the four limbs)
            var cur = (rem << UInt64(32)) | limbs[k]
            limbs[k] = cur // UInt64(10)
            rem = cur % UInt64(10)
            if limbs[k] != UInt64(0):
                zero = False
        digits = String(Int(rem)) + digits
        if zero:
            break
    if negative:
        return "-" + digits
    return digits


def _value_text[dt: DType](address: Int, i: Int) -> String:
    """Element i as Python's value: an int, or a float in repr (JSON's NaN / Infinity)."""
    var v = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=address)[i]
    comptime if dt.is_floating_point():
        return _json_float(v.cast[DType.float64]())
    else:
        return String(Int(v.cast[DType.int64]()))


def _reduce[dt: DType](address: Int, n: Int, what: Int) raises -> String:
    if what == ARRAY_REDUCE_SUM:
        comptime if dt.is_floating_point():
            if n == 0:
                return String("0.0")
            return _json_float(_float_sum[dt](address, n))
        else:
            if n == 0:
                return String("0")
            return _int_sum_text[dt](address, n)
    var name = String("min") if what == ARRAY_REDUCE_MIN else (String("max") if what == ARRAY_REDUCE_MAX
                                                                 else String("argmax"))
    if n == 0:
        raise Error("ValueError: " + name + " of an empty Array")
    var at = _first_extreme[dt](address, n, what != ARRAY_REDUCE_MIN)
    if what == ARRAY_REDUCE_ARGMAX:
        return String(at)
    return _value_text[dt](address, at)


def array_reduce_json(address: Int, dtype: Int, rank: Int, extents: MutPointer[Int, MutUntrackedOrigin],
                      what: Int) raises -> String:
    """`array_reduce(a, what)`'s answer as JSON text (module note): `a` the array at `address` of MOJOLEARN dtype
    `dtype`, `rank` 0 .. 8 and its extents (C order), `what` ARRAY_REDUCE_MIN / _MAX / _SUM / _ARGMAX (the schema's
    enum codes). Once per call; the pass over the elements splits across the host's cores."""
    if what < ARRAY_REDUCE_MIN or what > ARRAY_REDUCE_ARGMAX:
        raise Error("ValueError: array_reduce(): what is 'min', 'max', 'sum' or 'argmax', got code " + String(what))
    if rank < 0 or rank > 8:
        raise Error("ValueError: array_reduce(): an array's rank is 0 .. 8, got " + String(rank))
    var n = 1
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        n *= extents[k]
    if n > 0 and address == 0:
        raise Error("RuntimeError: array_reduce(): the array is not lent")
    if dtype == MEMBER_F32:
        return _reduce[DType.float32](address, n, what)
    if dtype == MEMBER_F64:
        return _reduce[DType.float64](address, n, what)
    if dtype == _F16:
        return _reduce[DType.float16](address, n, what)
    if dtype == MEMBER_I32:
        return _reduce[DType.int32](address, n, what)
    if dtype == MEMBER_I64:
        return _reduce[DType.int64](address, n, what)
    if dtype == MEMBER_I8:
        return _reduce[DType.int8](address, n, what)
    if dtype == MEMBER_U8:
        return _reduce[DType.uint8](address, n, what)
    if dtype == MEMBER_U32:
        return _reduce[DType.uint32](address, n, what)
    if dtype == MEMBER_BF16:
        # doors-device-audit: the Array of typestr "<u2" (bfloat16 bits travel as uint16 words) reduced as its uint16
        # words, as the old door did (bindings/mojolearn/_array.py at e8b04101e1^: "<u2" was "uint16", integer bounds
        # (0, 65535), its reductions the native helper's code 6 over those words) and as the adapter's Python builtins
        # over its memoryview ("H") did after it: the values `a.tolist()` shows
        return _reduce[DType.uint16](address, n, what)
    raise Error("TypeError: array_reduce(): an array of dtype code " + String(dtype) + " is not reduced here "
        + "(float32, float64, float16, int8, int32, int64, uint8, uint32 and bfloat16 bits as uint16 are)")


# ---- ARRAY.ASTYPE IN THE CORE (lane thin4-core, 2026-12-09; D1 (h) of the fourth adapter pass, thin3-core-RESULT.md
# "STILL A DECISION": python_capi/mojolearn_capi/_runtime.py `Array.astype` converted in Python, `tolist()`, `map(int,
# ...)` over every element and `_pack_values` through the array / struct modules). Reached through the runtime table
# (core/runtime_fn_entry.mojo RUNTIME_OP_ARRAY_ASTYPE, core/schema/functions/runtime.json `array_astype`), so every
# generated adapter has it; the Python Array calls it and wraps the bytes in its own container.
#
# THE SEMANTICS ARE THE OLD PYTHON METHOD'S, element for element (it is NOT NumPy's wrapping cast; stated here):
#   any -> the same dtype   a copy of the bytes.
#   float -> float          through float64 (Python's float), then rounded to nearest even into the target: float32
#                           overflows to +-inf (the array module's 'f' item: an unchecked C cast); float16 REFUSES a
#                           finite value that rounds past its range (the struct module's 'e': "float too large to pack
#                           with e format"); NaN and +-inf travel.
#   int -> float            the integer correctly rounded to float64 (Python's float(int)), then as float -> float.
#   float -> int            truncated toward zero (Python's int(x), numpy's cast); NaN refused ("cannot convert float
#                           NaN to integer"), +-inf refused ("cannot convert float infinity to integer"), a truncated
#                           value outside the target's range refused (the array module's OverflowError; the words are
#                           ours: "element i (value) is out of range for <dtype>").
#   int -> int              the value kept; outside the target's range refused (as above). Never wrapped.
#   bool source             its 0 / 1 (Python's True / False as ints).
#   a bool target           refused (the old method raised: the array module has no bool item).
# Sources: float32 / float64 / float16, int8 / int16 / int32 / int64, uint8 / uint16 (the "<u2" Array: bfloat16 bits
# as uint16 words, read as those integers, as the old `tolist()` did) / uint32 / uint64, bool. Targets: the same less
# bool and uint16.
# PARALLEL, FIXED CHUNKS: the elements in chunks of ARRAY_REDUCE_CHUNK, one task each across the host's cores; each
# element is written once by its own task (the bytes do not depend on the task count). A refusal is the FIRST refused
# element in storage order (each chunk records its first; the chunks are read in order), so the words are the same for
# any task count. Once per call: nothing here is on another operation's path.

comptime _ASTYPE_NAN = 1
comptime _ASTYPE_INF = 2
comptime _ASTYPE_RANGE = 3
comptime _ASTYPE_HALF = 4


def array_astype_dtype_name(dtype: Int) -> String:
    """NumPy's name of a dtype code the Array holds (refusal words)."""
    if dtype == MEMBER_F32:
        return String("float32")
    if dtype == MEMBER_F64:
        return String("float64")
    if dtype == _F16:
        return String("float16")
    if dtype == MEMBER_I8:
        return String("int8")
    if dtype == MEMBER_I16:
        return String("int16")
    if dtype == MEMBER_I32:
        return String("int32")
    if dtype == MEMBER_I64:
        return String("int64")
    if dtype == MEMBER_U8:
        return String("uint8")
    if dtype == MEMBER_BF16 or dtype == MEMBER_U16:
        return String("uint16")
    if dtype == MEMBER_U32:
        return String("uint32")
    if dtype == MEMBER_U64:
        return String("uint64")
    if dtype == MEMBER_BOOL:
        return String("bool")
    return String("dtype code ") + String(dtype)


@always_inline
def _astype_target_ok(dtype: Int) -> Bool:
    return (dtype == MEMBER_F32 or dtype == MEMBER_F64 or dtype == _F16 or dtype == MEMBER_I8 or dtype == MEMBER_I16
            or dtype == MEMBER_I32 or dtype == MEMBER_I64 or dtype == MEMBER_U8 or dtype == MEMBER_U32
            or dtype == MEMBER_U64)


@always_inline
def _put_int(dst: Int, q: Int, i: Int, v: Int64, over: Bool) -> Int:
    """Integer `v` (`over`: the uint64 value of v's bits, at least 2**63) as element i of the integer target `dst` at
    `q`; 0, or _ASTYPE_RANGE outside the target's range (nothing written)."""
    if dst == MEMBER_U64:
        if not over and Bool(v < 0):
            return _ASTYPE_RANGE
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=q)[i] = v.cast[DType.uint64]()
        return 0
    if over:
        return _ASTYPE_RANGE
    if dst == MEMBER_I64:
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=q)[i] = v
    elif dst == MEMBER_I32:
        if Bool(v < -2147483648) or Bool(v > 2147483647):
            return _ASTYPE_RANGE
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=q)[i] = v.cast[DType.int32]()
    elif dst == MEMBER_U32:
        if Bool(v < 0) or Bool(v > 4294967295):
            return _ASTYPE_RANGE
        MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=q)[i] = v.cast[DType.uint32]()
    elif dst == MEMBER_I16:
        if Bool(v < -32768) or Bool(v > 32767):
            return _ASTYPE_RANGE
        MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=q)[i] = v.cast[DType.int16]()
    elif dst == MEMBER_I8:
        if Bool(v < -128) or Bool(v > 127):
            return _ASTYPE_RANGE
        MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=q)[i] = v.cast[DType.int8]()
    else:  # MEMBER_U8 (the targets are checked before the pass)
        if Bool(v < 0) or Bool(v > 255):
            return _ASTYPE_RANGE
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=q)[i] = v.cast[DType.uint8]()
    return 0


@always_inline
def _put_float(dst: Int, q: Int, i: Int, f: Float64) -> Int:
    """Float64 `f` as element i of the target `dst` at `q` (module note: rounded into a float target, truncated toward
    zero into an integer one); 0 or the refusal code (nothing written)."""
    if dst == MEMBER_F64:
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=q)[i] = f
        return 0
    if dst == MEMBER_F32:
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q)[i] = f.cast[DType.float32]()
        return 0
    if dst == _F16:
        var h = f.cast[DType.float16]()
        var hf = h.cast[DType.float64]()
        if Bool(f == f) and Bool(f - f == f - f) and not Bool(hf - hf == hf - hf):
            return _ASTYPE_HALF  # a finite value rounded past float16's range (struct's 'e' refuses it)
        MutPointer[Float16, MutUntrackedOrigin](unsafe_from_address=q)[i] = h
        return 0
    if Bool(f != f):
        return _ASTYPE_NAN
    if not Bool(f - f == f - f):
        return _ASTYPE_INF
    if dst == MEMBER_U64:
        # the truncation of (-1, 2**64): 0 for (-1, 0]
        if Bool(f <= -1.0) or Bool(f >= 18446744073709551616.0):
            return _ASTYPE_RANGE
        var u = f.cast[DType.uint64]() if Bool(f >= 0.0) else UInt64(0)
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=q)[i] = u
        return 0
    # every other integer target fits int64: [-2**63, 2**63) truncates into int64, then its own range
    if Bool(f < -9223372036854775808.0) or Bool(f >= 9223372036854775808.0):
        return _ASTYPE_RANGE
    return _put_int(dst, q, i, f.cast[DType.int64](), False)


def _astype_pass[dt: DType](src: Int, n: Int, dst: Int, q: Int) -> Int:
    """Every element of the `n` at `src` (dtype `dt`) converted into target `dst` at `q`, across the host's cores by
    fixed chunks; answers -1, or the index of the first refused element in storage order (its code in `_astype_code`'s
    word: index * 8 + code)."""
    var p = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=src)
    var chunks = (n + ARRAY_REDUCE_CHUNK - 1) // ARRAY_REDUCE_CHUNK
    var faults = List[Int](length=max(chunks, 1), fill=-1)
    var fp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(faults.unsafe_ptr()))  # task writes

    def one(c: Int) {imm p, imm n, imm fp, imm dst, imm q}:
        var lo = c * ARRAY_REDUCE_CHUNK
        var hi = min(lo + ARRAY_REDUCE_CHUNK, n)
        for i in range(lo, hi):  # one chunk's elements: this task's share
            var code: Int
            comptime if dt.is_floating_point():
                code = _put_float(dst, q, i, p[i].cast[DType.float64]())
            elif dt == DType.uint64:
                var u = p[i].cast[DType.uint64]()
                var over = Bool(u >= UInt64(9223372036854775808))
                if dst == MEMBER_F64 or dst == MEMBER_F32 or dst == _F16:
                    code = _put_float(dst, q, i, u.cast[DType.float64]())
                else:
                    code = _put_int(dst, q, i, u.cast[DType.int64](), over)
            else:
                var v = p[i].cast[DType.int64]()
                if dst == MEMBER_F64 or dst == MEMBER_F32 or dst == _F16:
                    code = _put_float(dst, q, i, v.cast[DType.float64]())
                else:
                    code = _put_int(dst, q, i, v, False)
            if code != 0:
                fp[c] = i * 8 + code
                return

    host_parallelize(one, chunks, n)
    for c in range(chunks):  # small-loop(the chunks' first refusals, in storage order)
        if faults[c] >= 0:
            return faults[c]
    return -1


def array_astype_into(address: Int, dtype: Int, rank: Int, extents: MutPointer[Int, MutUntrackedOrigin], target: Int,
                      dst: Int, capacity: Int) raises -> Int:
    """`array_astype(a, dtype)` (module note above): the `a` at `address` (MOJOLEARN dtype `dtype`, rank 0 .. 8 and its
    extents, C order) converted element for element into `target`, written at `dst` (a buffer of `capacity` bytes, the
    caller's); answers the bytes written. Refused in words: an unknown source or target, a buffer too small, a value
    the target cannot hold (the first in storage order). Once per call; the pass splits across the host's cores."""
    if rank < 0 or rank > 8:
        raise Error("ValueError: array_astype(): an array's rank is 0 .. 8, got " + String(rank))
    if not _astype_target_ok(target):
        raise Error("TypeError: Array.astype: unsupported dtype " + array_astype_dtype_name(target) + " (one of "
            + "float32, float64, float16, int8, int16, int32, int64, uint8, uint32, uint64)")
    var n = 1
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        n *= extents[k]
    var item = 8 if (target == MEMBER_F64 or target == MEMBER_I64 or target == MEMBER_U64) else (
        4 if (target == MEMBER_F32 or target == MEMBER_I32 or target == MEMBER_U32) else (
            2 if (target == _F16 or target == MEMBER_I16) else 1))
    if n * item > capacity or (n > 0 and dst == 0):
        raise Error("RuntimeError: array_astype(): the answer has " + String(n * item) + " bytes, the buffer holds "
            + String(capacity))
    if n == 0:
        return 0
    if address == 0:
        raise Error("RuntimeError: array_astype(): the array is not lent")
    var fault: Int
    if dtype == MEMBER_F32:
        fault = _astype_pass[DType.float32](address, n, target, dst)
    elif dtype == MEMBER_F64:
        fault = _astype_pass[DType.float64](address, n, target, dst)
    elif dtype == _F16:
        fault = _astype_pass[DType.float16](address, n, target, dst)
    elif dtype == MEMBER_I8:
        fault = _astype_pass[DType.int8](address, n, target, dst)
    elif dtype == MEMBER_I16:
        fault = _astype_pass[DType.int16](address, n, target, dst)
    elif dtype == MEMBER_I32:
        fault = _astype_pass[DType.int32](address, n, target, dst)
    elif dtype == MEMBER_I64:
        fault = _astype_pass[DType.int64](address, n, target, dst)
    elif dtype == MEMBER_U8 or dtype == MEMBER_BOOL:
        fault = _astype_pass[DType.uint8](address, n, target, dst)
    elif dtype == MEMBER_BF16 or dtype == MEMBER_U16:
        fault = _astype_pass[DType.uint16](address, n, target, dst)
    elif dtype == MEMBER_U32:
        fault = _astype_pass[DType.uint32](address, n, target, dst)
    elif dtype == MEMBER_U64:
        fault = _astype_pass[DType.uint64](address, n, target, dst)
    else:
        raise Error("TypeError: array_astype(): an array of dtype " + array_astype_dtype_name(dtype) + " is not "
            + "converted here")
    if fault >= 0:
        var at = fault // 8
        var code = fault % 8
        if code == _ASTYPE_NAN:
            raise Error("ValueError: cannot convert float NaN to integer")
        if code == _ASTYPE_INF:
            raise Error("OverflowError: cannot convert float infinity to integer")
        if code == _ASTYPE_HALF:
            raise Error("OverflowError: float too large to pack with e format")
        raise Error("OverflowError: Array.astype: element " + String(at) + " (" + _astype_value_text(address, dtype, at)
            + ") is out of range for " + array_astype_dtype_name(target))
    return n * item


def _astype_value_text(address: Int, dtype: Int, i: Int) -> String:
    """Element i of the source as Python shows it (refusal words only)."""
    if dtype == MEMBER_F32:
        return _value_text[DType.float32](address, i)
    if dtype == MEMBER_F64:
        return _value_text[DType.float64](address, i)
    if dtype == _F16:
        return _value_text[DType.float16](address, i)
    if dtype == MEMBER_I8:
        return _value_text[DType.int8](address, i)
    if dtype == MEMBER_I16:
        return _value_text[DType.int16](address, i)
    if dtype == MEMBER_I32:
        return _value_text[DType.int32](address, i)
    if dtype == MEMBER_I64:
        return _value_text[DType.int64](address, i)
    if dtype == MEMBER_U32:
        return _value_text[DType.uint32](address, i)
    if dtype == MEMBER_U64:
        var u = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)[i]
        return String(u)
    if dtype == MEMBER_BF16 or dtype == MEMBER_U16:
        return _value_text[DType.uint16](address, i)
    return _value_text[DType.uint8](address, i)
