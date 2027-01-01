# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane core-admission's bodies (docs/plans/NOT_IN_CORE_2026-12-07.md rows 1, 2, 3, 10, 14, 22, 23,
32, 34): the one array admission (core/admission_array.mojo), the digest grammar's object rule
(core/runtime_digest_value.mojo node r), the device word (core/admission_words.mojo), the check of a result object
(core/check_entry.mojo `check_result_object_text`), the feature-name match (core/admission_feature_names.mojo) and the
densify limit's words (core/member_host_sparse.mojo).

Every expectation is the old adapters' own behaviour, stated by rule: python_capi `_shape_refusal`'s words; numpy's
astype for a bool, a negative-stride and a Fortran-order array; numpy's astype('datetime64[ns]') of seconds and
months (NaT kept); `_digest_parts`' object rule (a record hashes as the dict "__class__" + its public fields);
`_device_word`'s words; `_Record.check`'s report; R `.ml_by_name`'s order and words.

Light fixtures (tens of values); the tests run in order, each a few single calls: nothing to split.
The fault arms (tools/identity_lanes/native_faults.checks, faults-core-admission-*):
  core/sabotage/core_admission_datetime_seconds.patch  (seconds scaled as milliseconds: test_datetime_units fails)
  core/sabotage/core_admission_bool_cast.patch         (a bool converts to 2.0: test_bool_to_float fails)
  core/sabotage/core_admission_digest_private.patch    (a record keeps its "_" fields: test_digest_record fails)
  core/sabotage/core_admission_names_reorder.patch     (the reorder ignores the permutation: test_names_reorder fails)
"""
from std.testing import TestSuite
from core.admission_array import (
    admission_array, admission_rank_text, admission_target_dtype, admission_days_from_civil,
    ADMIT_ACCEPT_CORE_REALS, ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1, ADMIT_RANK_2, ADMIT_RANK_1_OR_2, ADMIT_DTYPE_BOOL,
    ADMIT_DTYPE_DATETIME, ADMIT_UNIT_S, ADMIT_UNIT_M, ADMIT_LAYOUT_COLUMN_MAJOR, ADMIT_STRIDED_WORDS,
    ADMIT_DTYPE_DATETIME_F64, ADMIT_UNIT_NS, ADMIT_UNIT_MS, ADMIT_STRIDED_EPOCH_RATA_DIE, ADMIT_STRIDED_INT_NA,
    ADMIT_STRIDED_SWAP,
)
from std.memory import bitcast
from core.admission_words import admission_device_word, ADMIT_DEVICE_GPU, ADMIT_DEVICE_CPU, ADMIT_DEVICE_DEFAULT
from core.admission_feature_names import (
    feature_names_kept, feature_names_order, feature_names_reorder, FEATURE_NAMES_EXACT, FEATURE_NAMES_BY_NAME,
)
from core.runtime_digest_value import runtime_digest_value
from recipe.check_entry import check_result_object_text
from core.member_host_sparse import member_densify_limit_text
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_C64, MEMBER_DATETIME_NS
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_FLOAT
from checks.native_tests.testsuite_cases import require as _require

comptime _NAT = Int64(-9223372036854775807) - Int64(1)


def _desc(data: Int, dtype: Int, extents: List[Int], strides: List[Int], unit: Int = 0) -> List[Int64]:
    """A `mojolearn_strided` descriptor (core/admission_array.mojo module note)."""
    var w = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    w[0] = Int64(data)
    w[1] = Int64(dtype)
    w[2] = Int64(len(extents))
    w[3] = Int64(unit)
    for a in range(len(extents)):
        w[6 + a] = Int64(extents[a])
        w[14 + a] = Int64(strides[a])
    return w^


def _refusal(desc: List[Int64], accept: Int, ndims: Int, arg: String) -> String:
    var held = List[UInt64]()
    try:
        _ = admission_array(Int(desc.unsafe_ptr()), accept, ndims, arg, False, False, held)
    except problem:
        return String(problem)
    return String("(admitted)")


def test_rank_words() raises:
    _require(admission_rank_text(String("X"), 1, ADMIT_RANK_2) == "ValueError: Expected a 2D array for X, got a 1D "
             + "array instead: reshape it with array.reshape(-1, 1) for one feature, or array.reshape(1, -1) for one "
             + "sample", "the 1-D hint")
    _require(admission_rank_text(String("y"), 3, ADMIT_RANK_1_OR_2) == "ValueError: y must have 1 or 2 dimensions, "
             + "got 3", "the plural form")
    _require(admission_rank_text(String("w"), 2, ADMIT_RANK_1) == "ValueError: w must have 1 dimension, got 2",
             "the singular form")
    var values: List[Float32] = [1.0, 2.0, 3.0]
    var shape: List[Int] = [3]
    var strides: List[Int] = [4]
    var d = _desc(Int(values.unsafe_ptr()), MEMBER_F32, shape, strides)
    var got = _refusal(d, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"))
    _require(got.startswith("ValueError: Expected a 2D array for X"), "a vector X is refused first: " + got)
    _ = values


def test_target_dtype() raises:
    _require(admission_target_dtype(CAST_KIND_SIGNED, ADMIT_ACCEPT_CORE_REALS, True) == MEMBER_I64,
             "integer data to int64 where taken")
    _require(admission_target_dtype(CAST_KIND_SIGNED, ADMIT_ACCEPT_CORE_REALS, False) == MEMBER_F64,
             "integer data to float64 otherwise")
    _require(admission_target_dtype(CAST_KIND_SIGNED, 1 << MEMBER_I32, False) == MEMBER_I32,
             "the only integer dtype of an argument that takes no float")
    _require(admission_target_dtype(CAST_KIND_FLOAT, 1 << MEMBER_F32, False) == MEMBER_F32, "float32 when only it")


def test_pointer_paths() raises:
    var m: List[Float32] = [1.0, 3.0, 2.0, 4.0]  # [[1, 2], [3, 4]] in Fortran order
    var shape: List[Int] = [2, 2]
    var f_strides: List[Int] = [4, 8]
    var held = List[UInt64]()
    var d = _desc(Int(m.unsafe_ptr()), MEMBER_F32, shape, f_strides)
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, False,
                              held)
    _require(got.address == Int(m.unsafe_ptr()) and not got.copied, "a Fortran-order float32 matrix by pointer")
    _require(got.dtype == (MEMBER_F32 | ADMIT_LAYOUT_COLUMN_MAJOR), "with the column-major bit")
    var c_strides: List[Int] = [8, 4]
    var dc = _desc(Int(m.unsafe_ptr()), MEMBER_F32, shape, c_strides)
    var gc = admission_array(Int(dc.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, False,
                             held)
    _require(gc.address == Int(m.unsafe_ptr()) and gc.dtype == MEMBER_F32 and gc.rows == 2 and gc.cols == 2,
             "a C-order float32 matrix by pointer, as it is")
    # lane native-fix (2026-12-08): every descriptor is named again after the call that reads it through an Int
    # address (AGENTS.md part 6: a local is freed at its last named use; the six tests that failed at de88929710 were
    # the ones whose descriptor's last named use was `Int(d.unsafe_ptr())`, so the core read freed words)
    _ = d
    _ = dc
    _ = m


def test_negative_stride() raises:
    var v: List[Int32] = [10, 20, 30, 40]
    var shape: List[Int] = [4]
    var strides: List[Int] = [-4]
    var held = List[UInt64]()
    var d = _desc(Int(v.unsafe_ptr()) + 12, MEMBER_I32, shape, strides)  # v[::-1]
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, String("y"), False, False,
                              held)
    _require(got.copied and got.dtype == MEMBER_I32 and got.rows == 4 and got.cols == 1, "copied in its own dtype")
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=got.address)
    _require(p[0] == 40 and p[1] == 30 and p[2] == 20 and p[3] == 10, "in C order")
    _ = d
    _ = held
    _ = v


def test_byte_swapped() raises:
    # python_capi/tests/test_runtime.py (git history) test_every_layout_predicts_as_the_array's big-endian X (numpy's
    # astype('>f8') on a little-endian host: the Python adapter describes it with ADMIT_STRIDED_SWAP in word 4,
    # test_stub_forms.py test_every_array_is_one_descriptor_of_the_callers_memory): never taken by pointer; copied in
    # the native byte order, the same values in C order
    var want: List[Float64] = [1.5, -2.0, 0.25, 8.0]  # [[1.5, -2.0], [0.25, 8.0]]
    var other = List[UInt8](length=32, fill=UInt8(0))
    for i in range(4):  # small-loop(the four elements of the fixture)
        var w = bitcast[DType.uint64](want[i])
        for b in range(8):  # small-loop(the bytes of one element, written in the other order)
            other[i * 8 + 7 - b] = UInt8(Int((w >> UInt64(8 * b)) & UInt64(255)))
    var shape: List[Int] = [2, 2]
    var strides: List[Int] = [16, 8]
    var held = List[UInt64]()
    var d = _desc(Int(other.unsafe_ptr()), MEMBER_F64, shape, strides)
    d[4] = Int64(ADMIT_STRIDED_SWAP)
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, False,
                              held)
    _require(got.copied and got.address != Int(other.unsafe_ptr()), "a byte-swapped array is copied, never by pointer")
    _require(got.dtype == MEMBER_F64 and got.rows == 2 and got.cols == 2, "float64, 2 x 2")
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=got.address)
    _require(p[0] == 1.5 and p[1] == -2.0 and p[2] == 0.25 and p[3] == 8.0, "the values in the native byte order")
    _ = d
    _ = held
    _ = other


def test_bool_to_float() raises:
    var b: List[UInt8] = [1, 0, 1, 0, 0, 1]
    var shape: List[Int] = [2, 3]
    var strides: List[Int] = [3, 1]
    var held = List[UInt64]()
    var d = _desc(Int(b.unsafe_ptr()), ADMIT_DTYPE_BOOL, shape, strides)
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, False,
                              held)
    _require(got.dtype == MEMBER_F64 and got.copied, "a bool matrix becomes float64 (numpy's astype)")
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=got.address)
    _require(p[0] == 1.0 and p[1] == 0.0 and p[2] == 1.0 and p[5] == 1.0 and p[4] == 0.0, "1.0 / 0.0")
    var f32 = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, True,
                              held)
    _require(f32.dtype == MEMBER_F32, "straight to float32 for a member X")
    var q = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f32.address)
    _require(q[0] == 1.0 and q[3] == 0.0 and q[5] == 1.0, "the same values")
    _ = d
    _ = held
    _ = b


def test_int_na_to_float() raises:
    # lane old-python-core r3 NA: R's integer / logical matrix (column-major int32, NA = INT32_MIN) with
    # ADMIT_STRIDED_INT_NA: never by pointer; NA is NaN, the rest their values, C order
    var na = Int32(-2147483647) - Int32(1)
    var m: List[Int32] = [1, na, 0, 7]  # [[1, 0], [NA, 7]] in Fortran order
    var shape: List[Int] = [2, 2]
    var strides: List[Int] = [4, 8]
    var held = List[UInt64]()
    var d = _desc(Int(m.unsafe_ptr()), MEMBER_I32, shape, strides)
    d[4] = Int64(ADMIT_STRIDED_INT_NA)
    var f32 = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, True,
                              held)
    _require(f32.copied and f32.dtype == MEMBER_F32 and f32.rows == 2 and f32.cols == 2, "float32 for a member X")
    var q = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f32.address)
    _require(q[0] == 1.0 and q[1] == 0.0 and q[2] != q[2] and q[3] == 7.0, "NA as NaN, C order")
    var f64 = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, False,
                              held)
    _require(f64.dtype == MEMBER_F64, "float64 where the argument is not cast next")
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f64.address)
    _require(p[0] == 1.0 and p[2] != p[2] and p[3] == 7.0, "the same values")
    # an int64 array with the flag is bit64::integer64's (its NA INT64_MIN): read the same way, NA as NaN (the
    # core's promise since the value rules moved R's NA into the core; this check refused int64 before, when only
    # int32 carried NA)
    var na64 = Int64(-9223372036854775807) - Int64(1)
    var m64: List[Int64] = [1, na64, 0, 7]  # [[1, 0], [NA, 7]] in Fortran order
    var strides64: List[Int] = [8, 16]
    var d64 = _desc(Int(m64.unsafe_ptr()), MEMBER_I64, shape, strides64)
    d64[4] = Int64(ADMIT_STRIDED_INT_NA)
    var w64 = admission_array(Int(d64.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, True,
                              held)
    var q64 = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=w64.address)
    _require(w64.copied and w64.dtype == MEMBER_F32 and q64[0] == 1.0 and q64[1] == 0.0 and q64[2] != q64[2]
             and q64[3] == 7.0, "an int64 NA (bit64) as NaN, C order")
    # any other dtype with the flag is refused in words (a float has no integer NA)
    var bad = _desc(Int(m.unsafe_ptr()), MEMBER_F64, shape, strides64)
    bad[4] = Int64(ADMIT_STRIDED_INT_NA)
    var got = _refusal(bad, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"))
    _require(got.startswith("TypeError: X: MOJOLEARN_STRIDED_INT_NA describes int32"), "another dtype refused: " + got)
    _ = d
    _ = d64
    _ = bad
    _ = held
    _ = m
    _ = m64


def test_int_na_as_integers() raises:
    # lane w64-r-int-arrays (wave54 C2): where the argument reads integers (not a float32-cast member X), an
    # ADMIT_STRIDED_INT_NA array with no NA is any caller's int32 array (by pointer, Fortran order kept); an NA is
    # refused where only whole numbers are taken; R's logical (BOOL32) becomes one-byte bools where bools are taken
    var na = Int32(-2147483647) - Int32(1)
    var m: List[Int32] = [1, 2, 0, 7]  # [[1, 0], [2, 7]] in Fortran order
    var shape: List[Int] = [2, 2]
    var strides: List[Int] = [4, 8]
    var held = List[UInt64]()
    var d = _desc(Int(m.unsafe_ptr()), MEMBER_I32, shape, strides)
    d[4] = Int64(ADMIT_STRIDED_INT_NA)
    var given = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_2, String("X"), False, False, held)
    _require(not given.copied and given.dtype == (MEMBER_I32 | ADMIT_LAYOUT_COLUMN_MAJOR)
             and given.address == Int(m.unsafe_ptr()), "int32 by pointer where the argument takes it as given")
    var cast = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("X"), False, True,
                               held)
    _require(cast.copied and cast.dtype == MEMBER_F32, "a float32-cast member X keeps the one conversion")
    var holes: List[Int32] = [1, na, 0, 7]
    var dn = _desc(Int(holes.unsafe_ptr()), MEMBER_I32, shape, strides)
    dn[4] = Int64(ADMIT_STRIDED_INT_NA)
    var got = _refusal(dn, (1 << MEMBER_I32) | (1 << MEMBER_I64), ADMIT_RANK_2, String("ids"))
    _require(got.startswith("ValueError: ids holds NA (a missing integer) at element 3"), "NA refused: " + got)
    var flags: List[Int32] = [1, 0, 0, 1]  # R's logical [[TRUE, FALSE], [FALSE, TRUE]], Fortran order
    var db = _desc(Int(flags.unsafe_ptr()), 22, shape, strides)  # MOJOLEARN_DTYPE_BOOL32
    db[4] = Int64(ADMIT_STRIDED_INT_NA)
    var bools = admission_array(Int(db.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS | (1 << ADMIT_DTYPE_BOOL), ADMIT_RANK_2,
                                String("X"), False, True, held)
    _require(bools.copied and bools.dtype == ADMIT_DTYPE_BOOL, "one-byte bools where bools are taken")
    var b = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bools.address)
    _require(b[0] == 1 and b[1] == 0 and b[2] == 0 and b[3] == 1, "C order, 0 / 1")
    # audit w64a-admission: a logical X taken as given converts as a Python bool X does (float64 where floats are
    # taken, never the int32 storage by pointer); a logical where only integers are taken goes to the bool kind's
    # integer target (int64 here); a float-only argument keeps the one conversion
    var as_given = admission_array(Int(db.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_2, String("X"), False, False,
                                   held)
    _require(as_given.copied and as_given.dtype == MEMBER_F64, "a logical given X as float64, as a Python bool X")
    var ints64 = admission_array(Int(db.unsafe_ptr()), (1 << MEMBER_I32) | (1 << MEMBER_I64), ADMIT_RANK_2,
                                 String("mask"), True, False, held)
    _require(ints64.copied and ints64.dtype == MEMBER_I64, "a logical where integers only are taken: int64")
    var q64 = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ints64.address)
    _require(q64[0] == 1 and q64[1] == 0 and q64[2] == 0 and q64[3] == 1, "int64 0 / 1, C order")
    var floats = admission_array(Int(d.unsafe_ptr()), (1 << MEMBER_F32) | (1 << MEMBER_F64), ADMIT_RANK_2,
                                 String("sample_weight"), False, False, held)
    _require(floats.copied and floats.dtype == MEMBER_F64, "float64 where only floats are taken")
    _ = d
    _ = dn
    _ = db
    _ = held
    _ = m
    _ = holes
    _ = flags


def test_datetime_units() raises:
    var t: List[Int64] = [1, -1, _NAT]
    var shape: List[Int] = [3]
    var strides: List[Int] = [8]
    var held = List[UInt64]()
    var d = _desc(Int(t.unsafe_ptr()), ADMIT_DTYPE_DATETIME, shape, strides, ADMIT_UNIT_S)
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"), False, False,
                              held)
    _require(got.dtype == MEMBER_DATETIME_NS, "a datetime64[s] becomes nanoseconds")
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=got.address)
    _require(p[0] == 1000000000 and p[1] == -1000000000 and p[2] == _NAT, "seconds to ns, NaT kept")
    var months: List[Int64] = [13]
    var one: List[Int] = [1]
    var dm = _desc(Int(months.unsafe_ptr()), ADMIT_DTYPE_DATETIME, one, strides, ADMIT_UNIT_M)
    var gm = admission_array(Int(dm.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"), False, False,
                             held)
    var pm = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=gm.address)
    _require(admission_days_from_civil(1971, 2, 1) == 396, "1971-02-01 is day 396")
    _require(pm[0] == Int64(396) * Int64(86400000000000), "month 13 is 1971-02-01")
    var refused = _refusal(d, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1_OR_2, String("X"))
    _require(refused == "TypeError: X holds datetime64[s] values: the core takes real numbers",
             "a datetime where none is taken: " + refused)
    _ = dm
    _ = held
    _ = t
    _ = months


def test_datetime_rata_die_epoch() raises:
    """lane adapters-cost round 2: ADMIT_STRIDED_EPOCH_RATA_DIE (Julia's DateTime milliseconds, counted from
    0000-12-31). Hand-derived: Dates.UNIXEPOCH = 719163 days = 62135683200000 ms; one second later
    (62135683201000 ms) is 1000000000 ns since 1970; one ms before the epoch is -1000000 ns; NaT is kept. The flag on a
    float64 array is refused in words."""
    var t: List[Int64] = [Int64(62135683201000), Int64(62135683199999), _NAT]
    var shape: List[Int] = [3]
    var strides: List[Int] = [8]
    var held = List[UInt64]()
    var d = _desc(Int(t.unsafe_ptr()), ADMIT_DTYPE_DATETIME, shape, strides, ADMIT_UNIT_MS)
    d[4] = Int64(ADMIT_STRIDED_EPOCH_RATA_DIE)
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"), False, False,
                              held)
    _require(got.dtype == MEMBER_DATETIME_NS and got.copied, "Rata Die milliseconds become nanoseconds since 1970")
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=got.address)
    _require(p[0] == 1000000000 and p[1] == -1000000 and p[2] == _NAT, "shifted by 719163 days, NaT kept")
    var f: List[Float64] = [1.0]
    var one: List[Int] = [1]
    var df = _desc(Int(f.unsafe_ptr()), MEMBER_F64, one, strides)
    df[4] = Int64(ADMIT_STRIDED_EPOCH_RATA_DIE)
    var refused = _refusal(df, ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"))
    _require(refused.startswith("TypeError: X: the Rata Die epoch flag describes int64 date-time ticks only"),
             "the flag on float64 values: " + refused)
    _ = d
    _ = held
    _ = t
    _ = f


def test_datetime_f64_seconds() raises:
    """lane core-asks (AC-2): R's POSIXct (float64 seconds) converted once in the core. Hand-derived: 1.5 s ->
    1500000000 ns; -0.25 s: floor -1, fraction 0.75 -> -1000000000 + 750000000 = -250000000; NaN -> NaT;
    1000000000.25 s (exact in float64) -> 1000000000250000000. In ns ticks the half rule: 2.5 -> 2 + 1 = 3 (a half
    up); -2.5: floor -3, fraction 0.5 up -> -2. 1e10 s is past int64 nanoseconds (about 9.2e9 s): refused."""
    var zero = Float64(0.0)
    var t: List[Float64] = [1.5, -0.25, zero / zero, 1000000000.25]
    var shape: List[Int] = [4]
    var strides: List[Int] = [8]
    var held = List[UInt64]()
    var d = _desc(Int(t.unsafe_ptr()), ADMIT_DTYPE_DATETIME_F64, shape, strides, ADMIT_UNIT_S)
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"), False, False,
                              held)
    _require(got.dtype == MEMBER_DATETIME_NS and got.copied, "float64 seconds become nanoseconds")
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=got.address)
    _require(p[0] == 1500000000 and p[1] == -250000000 and p[2] == _NAT and p[3] == 1000000000250000000,
             "whole seconds and the fraction apart, NaN is NaT")
    var halves: List[Float64] = [2.5, -2.5]
    var two: List[Int] = [2]
    var held_ns = List[UInt64]()
    var dn = _desc(Int(halves.unsafe_ptr()), ADMIT_DTYPE_DATETIME_F64, two, strides, ADMIT_UNIT_NS)
    var gn = admission_array(Int(dn.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"), False, False,
                             held_ns)
    var pn = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=gn.address)
    _require(pn[0] == 3 and pn[1] == -2, "the fraction rounded to the nearest nanosecond, a half up")
    var far: List[Float64] = [1.0e10]
    var one: List[Int] = [1]
    var df = _desc(Int(far.unsafe_ptr()), ADMIT_DTYPE_DATETIME_F64, one, strides, ADMIT_UNIT_S)
    var refused = _refusal(df, ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"))
    _require(refused == "ValueError: X: a date-time outside int64 nanoseconds (element 1)", "out of range: " + refused)
    var dm = _desc(Int(far.unsafe_ptr()), ADMIT_DTYPE_DATETIME_F64, one, strides, ADMIT_UNIT_M)
    var by_month = _refusal(dm, ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"))
    _require(by_month == "TypeError: X holds float64 date-times of unit 'M': the core takes float64 ticks of W, D, h, "
             + "m, s, ms, us or ns", "a calendar unit: " + by_month)
    # lane audit-core: the int64 edge exactly (INT64_MAX = 9223372036854775807 ns, INT64_MIN is NaT). Hand-derived:
    # 9.22e9 s (inside int64, refused by the old +-9.2e9 s bound) -> 9220000000000000000; -9223372036.5 s: floor
    # -9223372037, fraction 0.5 -> -9223372037000000000 + 500000000 = -9223372036500000000 (above INT64_MIN);
    # -9223372037 s -> -9223372037000000000, below INT64_MIN + 1: refused as element 3.
    var edge: List[Float64] = [9.22e9, -9223372036.5]
    var held_edge = List[UInt64]()
    var de = _desc(Int(edge.unsafe_ptr()), ADMIT_DTYPE_DATETIME_F64, two, strides, ADMIT_UNIT_S)
    var ge = admission_array(Int(de.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"), False, False,
                             held_edge)
    var pe = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ge.address)
    _require(pe[0] == 9220000000000000000 and pe[1] == -9223372036500000000, "the int64 edge, exactly")
    var past: List[Float64] = [9.22e9, -9223372036.5, -9223372037.0]
    var three: List[Int] = [3]
    var dp = _desc(Int(past.unsafe_ptr()), ADMIT_DTYPE_DATETIME_F64, three, strides, ADMIT_UNIT_S)
    var below = _refusal(dp, ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1_OR_2, String("X"))
    _require(below == "ValueError: X: a date-time outside int64 nanoseconds (element 3)", "below NaT: " + below)
    _ = d
    _ = dn
    _ = de
    _ = held
    _ = held_ns
    _ = held_edge
    _ = edge
    _ = past
    _ = t
    _ = halves
    _ = far


def test_kind_refusals() raises:
    var c: List[Float32] = [1.0, 0.0, 2.0, 0.0]
    var shape: List[Int] = [2]
    var strides: List[Int] = [8]
    var d = _desc(Int(c.unsafe_ptr()), MEMBER_C64, shape, strides)
    var got = _refusal(d, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, String("y"))
    _require(got == "ValueError: Complex data not supported: y holds complex64 values: the core takes real numbers",
             got)  # audit deleted-doors-audit: scikit-learn's class and lead words, as the deleted doors
    var f: List[Float32] = [1.0, 2.0]
    var fs: List[Int] = [4]
    var df = _desc(Int(f.unsafe_ptr()), MEMBER_F32, shape, fs)
    var gf = _refusal(df, 1 << MEMBER_I64, ADMIT_RANK_1, String("indices"))
    _require(gf == "TypeError: indices holds float32 values: the core takes <i8 here", gf)
    _ = c
    _ = f


def _digest(text: String) raises -> String:
    var copy = text.copy()
    var hex = runtime_digest_value(Int(copy.unsafe_ptr()), copy.byte_length(), 0)
    _ = copy
    return hex^


def test_digest_int8_word() raises:
    # an int8 array hashes under numpy's own dtype.str "|i1" (lane w886a: "<i1" until lane w886). The text is the documented
    # format's (core/fitted_digest.mojo THE FORMAT) of a Result whose value_ is int8 [1, -2], hashed by OpenSSL's sha256
    var values: List[Int8] = [1, -2]
    var shape: List[Int64] = [1, 2]
    var table: List[Int64] = [1, Int64(Int(values.unsafe_ptr())), 2, 10, Int64(Int(shape.unsafe_ptr()))]
    var text = String("a0;")
    var hex = runtime_digest_value(Int(text.unsafe_ptr()), text.byte_length(), Int(table.unsafe_ptr()))
    _ = text
    _ = values
    _ = shape
    _ = table
    _require(hex == "d427242e297b8792f952774e0da3c1f050ddb1f4e1115a10637f89eb9875d88b", hex)


def test_digest_record() raises:
    # Foo(a=1, _b=2) as the language holds it, and the dict Python's old encoder wrote for it
    var record = _digest(String("r466f6f;2;s61;i1;s5f62;i2;"))
    var as_dict = _digest(String("d2;s5f5f636c6173735f5f;s466f6f;s61;i1;"))
    _require(record == as_dict, "a record hashes as {'__class__': 'Foo', 'a': 1}: " + record + " vs " + as_dict)
    var other = _digest(String("d2;s5f5f636c6173735f5f;s466f6f;s61;i2;"))
    _require(record != other, "and a different field value moves it")


def test_device_word() raises:
    _require(admission_device_word(False, False, String("")) == ADMIT_DEVICE_DEFAULT, "None: the library's column")
    _require(admission_device_word(True, True, String("gpu")) == ADMIT_DEVICE_GPU, "'gpu'")
    _require(admission_device_word(True, True, String("cpu")) == ADMIT_DEVICE_CPU, "'cpu'")
    var got = String("")
    try:
        _ = admission_device_word(True, True, String("tpu"))
    except problem:
        got = String(problem)
    _require(got == "ValueError: device must be None, 'gpu' or 'cpu', got 'tpu'", got)
    try:
        _ = admission_device_word(True, False, String("3"))
    except problem:
        got = String(problem)
    _require(got == "ValueError: device must be None, 'gpu' or 'cpu', got 3", got)


def test_result_object_check() raises:
    var none = check_result_object_text(String("OptimizeResult"), False, String(""))
    _require(none == "{\"format\": \"mojolearn.check-both.v1\", \"ran\": false, \"estimator\": \"OptimizeResult\", "
             + "\"method\": null, \"form\": \"fitted-model\", \"reason\": \"OptimizeResult has none of predict, "
             + "transform, forward; name the method to check\"}", none)
    var named = check_result_object_text(String("QPInfo"), True, String("predict"))
    _require(named.find("\"method\": \"predict\"") >= 0 and named.find("QPInfo has no method 'predict'") >= 0, named)


def test_names_order() raises:
    # R's convention (FEATURE_NAMES_BY_NAME): matched by name and reordered, refused in R's words
    var r = FEATURE_NAMES_BY_NAME
    var fitted: List[String] = [String("a"), String("b"), String("c")]
    var same = feature_names_order(fitted, fitted, String("PCA"), String("transform"), r)
    _require(len(same) == 0, "the fitted order: X as it is")
    var given: List[String] = [String("c"), String("a"), String("b")]
    var order = feature_names_order(fitted, given, String("PCA"), String("transform"), r)
    _require(len(order) == 3 and order[0] == 1 and order[1] == 2 and order[2] == 0, "fitted name -> X's column")
    _require(len(feature_names_order(fitted, given, String("PCA"), String("inverse_transform"), r)) == 0,
             "a positional method is never matched")
    var bad: List[String] = [String("a"), String("d"), String("b")]
    var got = String("")
    try:
        _ = feature_names_order(fitted, bad, String("PCA"), String("transform"), r)
    except problem:
        got = String(problem)
    _require(got == "ValueError: newdata's columns do not match the names this PCA was fitted with (missing: 'c'; "
             + "not seen at fit: 'd')", got)
    var twice: List[String] = [String("a"), String("a"), String("b")]
    try:
        _ = feature_names_order(fitted, twice, String("PCA"), String("transform"), r)
    except problem:
        got = String(problem)
    _require(got == "ValueError: newdata names the column 'a' more than once", got)
    var dup_fit: List[String] = [String("x"), String("x")]
    _require(len(feature_names_kept(dup_fit, r)) == 0, "duplicated names are not kept (R)")


def test_names_exact() raises:
    # the old Python package's convention (FEATURE_NAMES_EXACT, the default): equal in order or refused; never reordered
    var e = FEATURE_NAMES_EXACT
    var fitted: List[String] = [String("a"), String("b"), String("c")]
    _require(len(feature_names_order(fitted, fitted, String("PCA"), String("transform"), e)) == 0, "equal names")
    var given: List[String] = [String("c"), String("a"), String("b")]
    var got = String("")
    try:
        _ = feature_names_order(fitted, given, String("PCA"), String("transform"), e)
    except problem:
        got = String(problem)
    _require(got == "ValueError: The feature names should match those that were passed during fit.", got)
    var narrow: List[String] = [String("a"), String("b")]
    _require(len(feature_names_order(fitted, narrow, String("PCA"), String("transform"), e)) == 0,
             "another width is the core's width refusal")
    var dup_fit: List[String] = [String("x"), String("x")]
    _require(len(feature_names_kept(dup_fit, e)) == 2, "Python keeps the names as given")


def test_names_reorder() raises:
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # 2 x 3 row-major, columns (c, a, b)
    var order: List[Int] = [1, 2, 0]
    var held = List[UInt64]()
    var at = feature_names_reorder(Int(x.unsafe_ptr()), 2, 3, 4, False, order, held)
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)
    _require(p[0] == 2.0 and p[1] == 3.0 and p[2] == 1.0 and p[3] == 5.0 and p[5] == 4.0, "row-major (a, b, c)")
    var at_f = feature_names_reorder(Int(x.unsafe_ptr()), 2, 3, 4, True, order, held)
    var q = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at_f)
    _require(q[0] == 3.0 and q[1] == 4.0 and q[2] == 5.0 and q[4] == 1.0, "column-major: whole columns moved")
    _ = held
    _ = x


def test_densify_limit_words() raises:
    var text = member_densify_limit_text(String("PCA"), 20000, 5000, 50000000)
    _require(text.startswith("ValueError: PCA: a sparse X of 20000 x 5000 (100000000 values) is made dense"), text)
    _require(text.find("about 0.4 GB, above the limit of 50000000 values") >= 0, text)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
