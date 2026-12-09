# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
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
from core.member_abi import MEMBER_F64, MEMBER_F32, MEMBER_I64, MEMBER_I32, MEMBER_BOOL
from core.function_call import _nest_outputs, FunctionView
from core.function_route import function_find, function_plan_at, function_sizes
from core.member_schema_types import SchemaValue
from core.result_store import (
    ResultArray, RESULT_NESTING, RESULT_NESTING_FORMS, RESULT_NESTING_COUNTS, RESULT_FORM_LIST, RESULT_FORM_TUPLE,
)
from core.index_base import index_base_add, index_base_position, INDEX_NONE


def _i64_field(name: String, values: List[Int64]) -> ResultArray:
    """A rank-1 int64 field of `values`."""
    var bytes = List[UInt8](length=max(len(values) * 8, 8), fill=UInt8(0))
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(the fixture's values)
        w[i] = values[i]
    return ResultArray(name.copy(), MEMBER_I64, 1, len(values), 0, bytes^)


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


def _at(fields: List[ResultArray], name: String) -> Int:
    for i in range(len(fields)):  # small-loop(the fields of one result)
        if fields[i].name == name:
            return i
    return -1


def _nested(fields: List[ResultArray], path: String) -> Tuple[Int, Int]:
    """(form, count) the "@nesting" fields declare for `path`; (0, -1) when not listed."""
    var p = _at(fields, String(RESULT_NESTING))
    var f = _at(fields, String(RESULT_NESTING_FORMS))
    var c = _at(fields, String(RESULT_NESTING_COUNTS))
    if p < 0 or f < 0 or c < 0:
        return (0, -1)
    var text = fields[p].data.copy()
    var start = 0
    var k = 0
    for b in range(len(text)):  # small-loop(the listed paths' bytes)
        if text[b] == 0:
            var span = Span(unsafe_ptr=text.unsafe_ptr() + start, length=b - start)
            var name = String(StringSlice(unsafe_from_utf8=span))
            if name == path:
                var forms = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[f].data.unsafe_ptr()))
                var counts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[c].data.unsafe_ptr()))
                return (Int(forms[k]), Int(counts[k]))
            start = b + 1
            k += 1
    _ = len(text)
    return (0, -1)


def _run(path: String, mut fields: List[ResultArray]) raises:
    """The nesting step a call of function `path` runs on its RESULT fields."""
    var plan = function_plan_at(function_find(path))
    _nest_outputs(plan[], List[List[Int]](), fields)


def test_fold_sizes_rows() raises:
    var fields = List[ResultArray]()
    var sizes: List[Int64] = [4, 2, 4, 2, 4, 2]
    fields.append(_i64_field(String("fold_sizes"), sizes))
    _run(String("model_selection.split_descriptor"), fields)
    require(_at(fields, String("fold_sizes")) < 0, "fold_sizes stays a flat field")
    var root = _nested(fields, String("fold_sizes"))
    require(root[0] == RESULT_FORM_LIST and root[1] == 3, "fold_sizes is not a LIST of 3 rows")
    for r in range(3):  # small-loop(three folds)
        var at = _at(fields, "fold_sizes." + String(r))
        require(at >= 0 and fields[at].count() == 2 and fields[at].dtype == MEMBER_I64, "row " + String(r) + " missing")
        var row = _nested(fields, "fold_sizes." + String(r))
        require(row[0] == RESULT_FORM_LIST and row[1] == 2, "row " + String(r) + " is not a LIST leaf of 2")


def test_fold_sizes_not_whole_rows_refused() raises:
    var fields = List[ResultArray]()
    var sizes: List[Int64] = [4, 2, 4]
    fields.append(_i64_field(String("fold_sizes"), sizes))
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
    var at = _at(fields, String("band"))
    require(at >= 0 and fields[at].rank == 1 and fields[at].count() == 2, "band is not one rank-1 leaf of 2")
    var leaf = _nested(fields, String("band"))
    require(leaf[0] == RESULT_FORM_TUPLE and leaf[1] == 2, "band is not a TUPLE of 2")


def test_butina_parts_are_tuples() raises:
    var fields = List[ResultArray]()
    var members: List[Int64] = [0, 3, 1, 2, 4]
    var offsets: List[Int64] = [0, 2, 4, 5]
    fields.append(_i64_field(String("members"), members))
    fields.append(_i64_field(String("offsets"), offsets))
    _run(String("chem.butina_clustering"), fields)
    require(_at(fields, String("offsets")) < 0, "the offsets output stays in the RESULT")
    var root = _nested(fields, String("members"))
    require(root[0] == RESULT_FORM_TUPLE and root[1] == 3, "members is not a TUPLE of 3 clusters")
    var counts: List[Int] = [2, 2, 1]
    for j in range(3):  # small-loop(three clusters)
        var part = _nested(fields, "members." + String(j))
        require(part[0] == RESULT_FORM_TUPLE and part[1] == counts[j], "cluster " + String(j) + " is not a TUPLE")


def test_npde_tests_named() raises:
    var fields = List[ResultArray]()
    var values = List[Float64]()
    for i in range(11):  # small-loop(eleven statistics)
        values.append(Float64(i) + 0.5)
    fields.append(_f_field(String("npde_tests"), MEMBER_F32, values))
    _run(String("pharmacometrics.npde"), fields)
    require(_at(fields, String("npde_tests")) < 0, "npde_tests stays one array")
    var names: List[String] = [String("n"), String("mean"), String("p_global")]
    var expect: List[Float64] = [0.5, 1.5, 10.5]
    for k in range(3):  # small-loop(three of the names)
        var at = _at(fields, "npde_tests." + names[k])
        require(at >= 0 and fields[at].rank == 0 and fields[at].dtype == MEMBER_F64, names[k] + " is no rank-0 field")
        var v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(fields[at].data.unsafe_ptr()))[0]
        require(v == expect[k], names[k] + " holds " + String(v))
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
    """linalg_fast.has_fused's `available` ("text": "bool"): sized as MOJOLEARN_DTYPE_BOOL (was each adapter's map)."""
    var id = function_find(String("linalg_fast.has_fused"))
    var sizes = function_sizes(id, List[String](), List[SchemaValue](), List[String](), List[FunctionView]())
    require(sizes[1] == MEMBER_BOOL, "has_fused's flag is sized as dtype " + String(sizes[1]) + ", not BOOL")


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
        var leaf = _nested(fields, String("band"))
        require(leaf[0] == RESULT_FORM_TUPLE and leaf[1] == n, "a band of " + String(n) + " is not a TUPLE of it")
    var no_folds = List[ResultArray]()
    var nothing = List[Int64]()
    no_folds.append(_i64_field(String("fold_sizes"), nothing))
    _run(String("model_selection.split_descriptor"), no_folds)
    var none_root = _nested(no_folds, String("fold_sizes"))
    require(none_root[0] == RESULT_FORM_LIST and none_root[1] == 0, "no fold is not an empty LIST")
    var one_fold = List[ResultArray]()
    var pair: List[Int64] = [4, 2]
    one_fold.append(_i64_field(String("fold_sizes"), pair))
    _run(String("model_selection.split_descriptor"), one_fold)
    var one_root = _nested(one_fold, String("fold_sizes"))
    var one_row = _nested(one_fold, String("fold_sizes.0"))
    require(one_root[0] == RESULT_FORM_LIST and one_root[1] == 1 and one_row[0] == RESULT_FORM_LIST and one_row[1] == 2,
            "one fold is not a LIST of one LIST row of 2")
    var no_cluster = List[ResultArray]()
    var start: List[Int64] = [0]
    no_cluster.append(_i64_field(String("members"), nothing))
    no_cluster.append(_i64_field(String("offsets"), start))
    _run(String("chem.butina_clustering"), no_cluster)
    var nc_root = _nested(no_cluster, String("members"))
    require(nc_root[0] == RESULT_FORM_TUPLE and nc_root[1] == 0, "no cluster is not an empty TUPLE")
    var one_cluster = List[ResultArray]()
    var members: List[Int64] = [2, 0]
    var ends: List[Int64] = [0, 2]
    one_cluster.append(_i64_field(String("members"), members))
    one_cluster.append(_i64_field(String("offsets"), ends))
    _run(String("chem.butina_clustering"), one_cluster)
    var oc_root = _nested(one_cluster, String("members"))
    var oc_part = _nested(one_cluster, String("members.0"))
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
