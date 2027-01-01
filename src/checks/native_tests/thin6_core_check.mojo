# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THIN6-CORE NATIVE CHECK (lane thin6-core, 2026-12-09): the decisions the sixth adapter pass moved out of every
hand-written runtime into the core, checked on the host column through the core bodies the C library calls:

  FUNCTION OUTPUT CONTAINERS (core/function_call.mojo `_contain_outputs`; was python_capi `_contain` / `.one`,
  "python_nested", "python_fields" and each language's wrap): model_selection.split_descriptor's fold_sizes as a LIST
  of LIST rows, causal.trim_propensity's band as a TUPLE leaf, chem.butina_clustering's members as a TUPLE of TUPLE
  parts, pharmacometrics.npde's npde_tests as a mapping by name; rows that are not whole and a wrong count refused.
  THE INDEX BASE (core/index_base.mojo, decided item 4): a position moves by the base, the none word -1 stays -1, at
  base 0 and at base 1, for every dtype a position is written in.

Cost: no state, no fit: RESULT fields built in memory and handed to the nesting step the call runs. The tests are
independent units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_F64, MEMBER_F32, MEMBER_I64, MEMBER_I32, MEMBER_BOOL
from core.function_call import _nest_outputs, FunctionView, _field_at
# lane w40-heavy-import (2026-12-12): the nesting step reads the function's schema only (a plan with no route) and the
# flag's sizing runs over linalg_fast's own rows file (checks/native_tests/function_plan_kit.mojo); was
# core/function_route.mojo `function_plan_at` / `function_sizes`, whose plan build imports every function family
# (this check's program: 4,464 s, 25.2 GB, job 0101)
from checks.native_tests.function_plan_kit import schema_plan, routed_plan, function_table, plan_sizes
from decomposition.function_rows_f3a import fn_f3a_route
from core.member_schema_types import SchemaValue
from core.result_store import ResultArray, RESULT_FORM_LIST, RESULT_FORM_TUPLE
from checks.native_tests.result_fields_kit import i64_field, nested_of
from core.index_base import index_base_add, index_base_position, index_base_take, index_base_given_ok, INDEX_NONE


def _f_field(name: String, dtype: Int, values: List[Float64]) -> ResultArray:
    """A rank-1 float32 / float64 field of `values`."""
    var item = 4 if dtype == MEMBER_F32 else 8
    var bytes = List[UInt8](length=max(len(values) * item, 8), fill=UInt8(0))
    for i in range(len(values)):  # small-loop(the fixture's values)
        if dtype == MEMBER_F32:
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[i] = Float32(values[i])
        else:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[i] = values[i]
    return ResultArray(name.copy(), dtype, 1, len(values), 0, bytes^)


def _run(path: String, mut fields: List[ResultArray]) raises:
    """The nesting step a call of function `path` runs on its RESULT fields."""
    var plan = schema_plan(path)
    _nest_outputs(plan, List[List[Int]](), fields)


def test_fold_sizes_rows() raises:
    var fields = List[ResultArray]()
    var sizes: List[Int64] = [4, 2, 4, 2, 4, 2]
    fields.append(i64_field(String("fold_sizes"), sizes))
    _run(String("model_selection.split_descriptor"), fields)
    require(_field_at(fields, String("fold_sizes")) < 0, "fold_sizes stays a flat field")
    var root = nested_of(fields, String("fold_sizes"))
    require(root[0] == RESULT_FORM_LIST and root[1] == 3, "fold_sizes is not a LIST of 3 rows")
    for r in range(3):  # small-loop(three folds)
        var at = _field_at(fields, "fold_sizes." + String(r))
        require(at >= 0 and fields[at].count() == 2 and fields[at].dtype == MEMBER_I64, "row " + String(r) + " missing")
        var row = nested_of(fields, "fold_sizes." + String(r))
        require(row[0] == RESULT_FORM_LIST and row[1] == 2, "row " + String(r) + " is not a LIST leaf of 2")


def test_fold_sizes_not_whole_rows_refused() raises:
    var fields = List[ResultArray]()
    var sizes: List[Int64] = [4, 2, 4]
    fields.append(i64_field(String("fold_sizes"), sizes))
    var refused = False
    try:
        _run(String("model_selection.split_descriptor"), fields)
    except error:
        refused = "not rows of 2" in String(error)
    require(refused, "three sizes are not refused as rows of 2")


def test_band_tuple_leaf() raises:
    var fields = List[ResultArray]()
    var band: List[Float64] = [0.1, 0.9]
    fields.append(_f_field(String("band"), MEMBER_F64, band))
    _run(String("causal.trim_propensity"), fields)
    var at = _field_at(fields, String("band"))
    require(at >= 0 and fields[at].rank == 1 and fields[at].count() == 2, "band is not one rank-1 leaf of 2")
    var leaf = nested_of(fields, String("band"))
    require(leaf[0] == RESULT_FORM_TUPLE and leaf[1] == 2, "band is not a TUPLE of 2")


def test_butina_parts_are_tuples() raises:
    var fields = List[ResultArray]()
    var members: List[Int64] = [0, 3, 1, 2, 4]
    var offsets: List[Int64] = [0, 2, 4, 5]
    fields.append(i64_field(String("members"), members))
    fields.append(i64_field(String("offsets"), offsets))
    _run(String("chem.butina_clustering"), fields)
    require(_field_at(fields, String("offsets")) < 0, "the offsets output stays in the RESULT")
    var root = nested_of(fields, String("members"))
    require(root[0] == RESULT_FORM_TUPLE and root[1] == 3, "members is not a TUPLE of 3 clusters")
    var counts: List[Int] = [2, 2, 1]
    for j in range(3):  # small-loop(three clusters)
        var part = nested_of(fields, "members." + String(j))
        require(part[0] == RESULT_FORM_TUPLE and part[1] == counts[j], "cluster " + String(j) + " is not a TUPLE")


def test_npde_tests_named() raises:
    var fields = List[ResultArray]()
    var values = List[Float64]()
    for i in range(11):  # small-loop(eleven statistics)
        values.append(Float64(i) + 0.5)
    fields.append(_f_field(String("npde_tests"), MEMBER_F32, values))
    _run(String("pharmacometrics.npde"), fields)
    require(_field_at(fields, String("npde_tests")) < 0, "npde_tests stays one array")
    var names: List[String] = [String("n"), String("mean"), String("p_global")]
    var expect: List[Float64] = [0.5, 1.5, 10.5]
    for k in range(3):  # small-loop(three of the names)
        var at = _field_at(fields, "npde_tests." + names[k])
        require(at >= 0 and fields[at].rank == 0 and fields[at].dtype == MEMBER_F64, names[k] + " is no rank-0 field")
        var v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(fields[at].data.unsafe_ptr()))[0]
        require(v == expect[k], names[k] + " holds " + String(v))
    _ = fields^  # (lane cxc-checks, 2026-12-11) the last read above goes through a field's address
    var short = List[ResultArray]()
    values.resize(10, 0.0)
    short.append(_f_field(String("npde_tests"), MEMBER_F32, values))
    var refused = False
    try:
        _run(String("pharmacometrics.npde"), short)
    except error:
        refused = "for its 11 names" in String(error)
    require(refused, "ten values for eleven names are not refused")


def test_scalar_flag_is_bool() raises:
    """lowbit.is_packed's `packed` (a scalar of "text": "bool"): sized rank 0 as MOJOLEARN_DTYPE_BOOL (was each adapter's
    map; was asked of linalg_fast.has_bf16, a field of linalg.profile() since a838d073c1)."""
    var path = String("lowbit.is_packed")
    var plan = routed_plan(path, fn_f3a_route(function_table(path)))
    var value: List[Float32] = [1.0, 2.0]
    var array_keys: List[String] = [String("value")]
    var arrays = List[FunctionView]()
    arrays.append(FunctionView(Int(value.unsafe_ptr()), 2, 0, MEMBER_F32))
    var sizes = plan_sizes(plan, List[String](), List[SchemaValue](), array_keys, arrays)
    _ = len(value)  # viewed by `arrays` above (AGENTS.md part 6)
    require(sizes[0] == 0 and sizes[1] == MEMBER_BOOL, "is_packed's flag is sized as rank " + String(sizes[0])
            + ", dtype " + String(sizes[1]) + ", not a BOOL scalar")


def test_empty_and_one_containers() raises:
    """Lane core-audit: a container of NO items and of ONE item keep their form (an empty tuple / list, a 1-tuple),
    never the bare item: band of 0 and 1 values, fold_sizes of no fold and one fold, butina of no cluster and one."""
    for n in range(2):  # small-loop(an empty band and a band of one)
        var fields = List[ResultArray]()
        var band = List[Float64]()
        if n == 1:
            band.append(0.25)
        fields.append(_f_field(String("band"), MEMBER_F64, band))
        _run(String("causal.trim_propensity"), fields)
        var leaf = nested_of(fields, String("band"))
        require(leaf[0] == RESULT_FORM_TUPLE and leaf[1] == n, "a band of " + String(n) + " is not a TUPLE of it")
    var no_folds = List[ResultArray]()
    var nothing = List[Int64]()
    no_folds.append(i64_field(String("fold_sizes"), nothing))
    _run(String("model_selection.split_descriptor"), no_folds)
    var none_root = nested_of(no_folds, String("fold_sizes"))
    require(none_root[0] == RESULT_FORM_LIST and none_root[1] == 0, "no fold is not an empty LIST")
    var one_fold = List[ResultArray]()
    var pair: List[Int64] = [4, 2]
    one_fold.append(i64_field(String("fold_sizes"), pair))
    _run(String("model_selection.split_descriptor"), one_fold)
    var one_root = nested_of(one_fold, String("fold_sizes"))
    var one_row = nested_of(one_fold, String("fold_sizes.0"))
    require(one_root[0] == RESULT_FORM_LIST and one_root[1] == 1 and one_row[0] == RESULT_FORM_LIST and one_row[1] == 2,
            "one fold is not a LIST of one LIST row of 2")
    var no_cluster = List[ResultArray]()
    var start: List[Int64] = [0]
    no_cluster.append(i64_field(String("members"), nothing))
    no_cluster.append(i64_field(String("offsets"), start))
    _run(String("chem.butina_clustering"), no_cluster)
    var nc_root = nested_of(no_cluster, String("members"))
    require(nc_root[0] == RESULT_FORM_TUPLE and nc_root[1] == 0, "no cluster is not an empty TUPLE")
    var one_cluster = List[ResultArray]()
    var members: List[Int64] = [2, 0]
    var ends: List[Int64] = [0, 2]
    one_cluster.append(i64_field(String("members"), members))
    one_cluster.append(i64_field(String("offsets"), ends))
    _run(String("chem.butina_clustering"), one_cluster)
    var oc_root = nested_of(one_cluster, String("members"))
    var oc_part = nested_of(one_cluster, String("members.0"))
    require(oc_root[0] == RESULT_FORM_TUPLE and oc_root[1] == 1 and oc_part[0] == RESULT_FORM_TUPLE
            and oc_part[1] == 2, "one cluster is not a TUPLE of one TUPLE of 2")


def test_index_base_none_stays() raises:
    require(index_base_position(Int64(0), 1) == 1 and index_base_position(Int64(INDEX_NONE), 1) == -1,
            "the position rule at base 1")
    require(index_base_position(Int64(5), 0) == 5 and index_base_position(Int64(INDEX_NONE), 0) == -1,
            "the position rule at base 0")
    for base in range(2):  # small-loop(base 0 and base 1)
        var w64: List[Int64] = [3, -1, 0]
        var w32: List[Int32] = [3, -1, 0]
        var f64: List[Float64] = [3.0, -1.0, 0.0]
        var f32: List[Float32] = [3.0, -1.0, 0.0]
        index_base_add(Int(w64.unsafe_ptr()), 3, MEMBER_I64, base)
        index_base_add(Int(w32.unsafe_ptr()), 3, MEMBER_I32, base)
        index_base_add(Int(f64.unsafe_ptr()), 3, MEMBER_F64, base)
        index_base_add(Int(f32.unsafe_ptr()), 3, MEMBER_F32, base)
        require(w64[0] == Int64(3 + base) and w64[1] == -1 and w64[2] == Int64(base), "int64 at base " + String(base))
        require(w32[0] == Int32(3 + base) and w32[1] == -1 and w32[2] == Int32(base), "int32 at base " + String(base))
        require(f64[0] == Float64(3 + base) and f64[1] == -1.0 and f64[2] == Float64(base),
                "float64 at base " + String(base))
        require(f32[0] == Float32(3 + base) and f32[1] == -1.0 and f32[2] == Float32(base),
                "float32 at base " + String(base))


def test_index_base_take_given_positions() raises:
    # (2026-12-16: row positions a user GIVES follow the base of the ones they receive: a 1-based caller's permutation
    # [3, 1, 2] is the core's [2, 0, 1], written to a second buffer, the given one untouched; -1 stays -1 where the value
    # takes a none word; a 1-based caller's 0, a negative, or a -1 without a none word is refused (its place answered),
    # never turned into -1 or the last row; base 0 copies as given)
    var p64: List[Int64] = [3, 1, 2, -1]
    var q64 = List[Int64](length=4, fill=Int64(7))
    require(index_base_take(Int(p64.unsafe_ptr()), Int(q64.unsafe_ptr()), 4, MEMBER_I64, 1, True) == -1,
            "int64 positions at base 1 refused")
    require(q64[0] == 2 and q64[1] == 0 and q64[2] == 1 and q64[3] == -1, "int64 given at base 1")
    require(p64[0] == 3 and p64[1] == 1 and p64[2] == 2 and p64[3] == -1, "the given buffer was written")
    var p32: List[Int32] = [3, 1, 2, -1]
    var q32 = List[Int32](length=4, fill=Int32(7))
    require(index_base_take(Int(p32.unsafe_ptr()), Int(q32.unsafe_ptr()), 4, MEMBER_I32, 1, True) == -1,
            "int32 positions at base 1 refused")
    require(q32[0] == 2 and q32[1] == 0 and q32[2] == 1 and q32[3] == -1, "int32 given at base 1")
    # (the graph functions' "no node", -9999, is kept as -1 is)
    var walk: List[Int32] = [-9999, 1, 2]
    require(index_base_take(Int(walk.unsafe_ptr()), Int(walk.unsafe_ptr()), 3, MEMBER_I32, 1, True) == -1,
            "a predecessor of none refused")
    require(walk[0] == -9999 and walk[1] == 0 and walk[2] == 1, "predecessors given at base 1")
    # refusals: the place of the first element with no position in base 1 (hand-derived: [2, 0, 5] -> place 1;
    # [2, 3, -1] without a none word -> place 2; [-4] -> place 0)
    var zero: List[Int64] = [2, 0, 5]
    var out3 = List[Int64](length=3, fill=Int64(0))
    require(index_base_take(Int(zero.unsafe_ptr()), Int(out3.unsafe_ptr()), 3, MEMBER_I64, 1, True) == 1,
            "a 1-based caller's 0 was not refused")
    var unmarked: List[Int32] = [2, 3, -1]
    var outn = List[Int32](length=3, fill=Int32(0))
    require(index_base_take(Int(unmarked.unsafe_ptr()), Int(outn.unsafe_ptr()), 3, MEMBER_I32, 1, False) == 2,
            "a -1 with no none word was not refused")
    var neg: List[Int64] = [-4]
    require(index_base_take(Int(neg.unsafe_ptr()), Int(neg.unsafe_ptr()), 1, MEMBER_I64, 1, True) == 0,
            "a negative position was not refused at base 1")
    require(index_base_given_ok(Int64(1), 1, False) and not index_base_given_ok(Int64(0), 1, True)
            and index_base_given_ok(Int64(-1), 1, True) and not index_base_given_ok(Int64(-1), 1, False)
            and index_base_given_ok(Int64(-3), 0, False), "index_base_given_ok")
    # base 0: the elements as given, negatives included (Python's), into the second buffer
    var z: List[Int64] = [3, -2, 2]
    var zo = List[Int64](length=3, fill=Int64(9))
    require(index_base_take(Int(z.unsafe_ptr()), Int(zo.unsafe_ptr()), 3, MEMBER_I64, 0, False) == -1, "base 0 refused")
    require(zo[0] == 3 and zo[1] == -2 and zo[2] == 2, "base 0 changed the given positions")
    # the round trip: what the core answers a 1-based caller (index_base_add) is taken back to the core's own rows
    var r: List[Int64] = [0, 4, -1, 2]
    index_base_add(Int(r.unsafe_ptr()), 4, MEMBER_I64, 1)
    require(index_base_take(Int(r.unsafe_ptr()), Int(r.unsafe_ptr()), 4, MEMBER_I64, 1, True) == -1, "round trip refused")
    require(r[0] == 0 and r[1] == 4 and r[2] == -1 and r[3] == 2, "add then take is not the identity")
    # (the lists are read and written through their addresses above: kept alive to here)
    _ = len(p64)
    _ = len(q64)
    _ = len(p32)
    _ = len(q32)
    _ = len(zero)
    _ = len(out3)
    _ = len(unmarked)
    _ = len(outn)
    _ = len(neg)
    _ = len(z)
    _ = len(zo)
    _ = len(r)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
