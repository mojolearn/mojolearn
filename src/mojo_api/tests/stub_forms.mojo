# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The light forms test of the Mojo adapter over the stub core library.

THE LIGHT FORMS TEST of the Mojo adapter (lane w18-stub, 2026-12-12): src/mojo_api linked against the STUB core library
(src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own; linked as
src/mojo_api/LINKING.md links the real library). No estimator math, no fixture: what the adapter SENDS is checked in the
stub's record of the call (stub.echo's TEXT output), what it READS in the canned answers of the stub's functions. Needs
the Mojo toolchain (the one adapter test of the light tier that does; tools/ops/adapter_forms.sh skips it, saying so,
where `mojo` is absent):

    mojo build -j 1 -I src -o stub_forms -Xlinker -L<stub> -Xlinker -lmojolearn_core -Xlinker -rpath -Xlinker <stub> \\
        src/mojo_api/tests/stub_forms.mojo && ./stub_forms

What it cannot catch: anything the core computes or decides (that stays with the conformance cases)."""
from std.sys import exit
from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call
from mojo_api.functions import function_call_in_place  # audit w682d: a function that writes an array it is given
from mojo_api.functions import dlpack_lend  # lane w691: a host array lent as a CPU DLPack tensor
from mojo_api.member import Member, named_float, named_int, named_text, named_bool, named_none, named_numbers
from mojo_api.capi_extern import mojolearn_member_free
from mojo_api.values import SchemaValue, DLPackTensor
from mojo_api.capi_extern import CAPI_LAYOUT_DLPACK, CAPI_DLPACK_VERSIONED, CAPI_ARRAY_INOUT
from mojo_api.verify_generated import verify
# THE ADAPTER'S OWN FORMS moved from the deleted mojo_api_smoke.mojo (the Mojo adapter's replay over the real library)
from std.collections import Optional
from std.memory import ArcPointer
from mojo_api.member import (
    named_bools, named_dict, named_integers, named_shaped, named_texts, named_tuple_texts, FoldPairs, Value, lend_f32, Table, notice_category_name,
    EstimatorList, TreeValue, _class_of,
)
from mojo_api.functions import DigestOf
from mojo_api.capi_pack import result_key_name, c_text
from mojo_api.capi_extern import (
    TABLE_X, TABLE_COLUMN_WORDS, TABLE_COLUMN_NUMBERS, TABLE_COLUMN_CELLS, TABLE_COLUMN_CODES, TREE_LIST,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, mojolearn_core_schema_hash,
)
from mojo_api.estimators_generated import (
    StandardScaler, LinearRegression, MinMaxScaler, RandomForestClassifier, LabelEncoder, Pipeline, ColumnTransformer,
    GridSearchCV, MOJO_API_SCHEMA_HASH, NearestNeighbors, RandomStream, KFold, MLPRegressor,
    Log1pTransformer, CauseSpecificCoxFitter, NonlinearConstraint, UserObjective,
)
from mojo_api.frozen_generated import StatsNormFrozen  # lane w705b: the frozen distributions' case
from mojo_api.objects_generated import (  # the objects that hold a fit
    BFGS, BarycentricInterpolator, LinearInterpolation, RegularGridInterpolator, StateSpace, cKDTree, interp1d,
)
from mojo_api.member import SparseInput, CSRAnswer, text_labels
from mojo_api.capi_extern import MEMBER_F64, MEMBER_I64


def record_line(record: String, head: String) -> String:
    var want = head + " "
    for l in record.split("\n"):
        var line = String(l)
        if line.startswith(want):
            return line
    return String("")


def has(line: String, part: String) -> Bool:
    return part in line


def call(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
         arrays: List[FunctionArray]) raises -> FunctionOutputs:
    # (audit w682d: function_call borrows its arrays read-only again; a function that writes one is called through
    # function_call_in_place, below)
    return function_call(function_id(path), keys, values, array_keys, arrays)


def echo(keys: List[String], values: List[SchemaValue], array_keys: List[String],
         arrays: List[FunctionArray]) raises -> String:
    var out = call("stub.echo", keys, values, array_keys, arrays)
    var texts = out.text("call")
    if len(texts) == 0:
        return String("")
    return texts[0].copy()


def check(mut failures: Int, ok: Bool, name: String):
    if ok:
        print("PASS", name)
    else:
        failures += 1
        print("FAIL", name)


def _word(address: Int, k: Int) -> Int64:
    """Word k of the int64 words at `address` (a descriptor read back)."""
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[k]


def _byte(address: Int, k: Int) -> UInt8:
    return MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)[k]


def last_member() raises -> String:
    """The stub's record of the last estimator call or construction (stub.last)."""
    var out = call("stub.last", List[String](), List[SchemaValue](), List[String](), List[FunctionArray]())
    var texts = out.text("call")
    if len(texts) == 0:
        return String("")
    return texts[0].copy()


def _one(value: Float64) raises -> FunctionArray:
    """A vector of one float64."""
    var values: List[Float64] = [value]
    return FunctionArray.f64(values^, 1, 0)


def frozen_forms(mut failures: Int) raises:
    """lane w705b: a frozen distribution's method makes exactly the call of its function form with the held arguments
    (the same record, stub.last, which keeps a schema function's call too), so the same answer, bit for bit: a method of
    an own array, of none, of an optional array and of values; the held arguments are the object's alone again after
    a call that added its own."""
    var held_keys: List[String] = ["loc", "scale"]
    var held = List[FunctionArray]()
    held.append(_one(1.0))
    held.append(_one(2.0))
    var none = List[String]()
    var no_values = List[SchemaValue]()
    var d = StatsNormFrozen(loc=_one(1.0), scale=_one(2.0))
    _ = call("stats.norm.mean", none, no_values, held_keys, held)
    var want = last_member()
    _ = d.mean()
    check(failures, want.startswith("function stats.norm.mean\n") and last_member() == want, "a frozen mean's call")
    var own_keys: List[String] = ["x", "loc", "scale"]
    var own = List[FunctionArray]()
    own.append(_one(0.5))
    own.append(_one(1.0))
    own.append(_one(2.0))
    _ = call("stats.norm.cdf", none, no_values, own_keys, own)
    want = last_member()
    _ = d.cdf(_one(0.5))
    check(failures, want.startswith("function stats.norm.cdf\n") and last_member() == want, "a frozen cdf's call")
    var expect_keys: List[String] = ["loc", "scale", "lb"]
    var expect_arrays = held.copy()
    expect_arrays.append(_one(0.0))
    _ = call("stats.norm.expect", none, no_values, expect_keys, expect_arrays)
    want = last_member()
    _ = d.expect(lb=_one(0.0))
    check(failures, want.startswith("function stats.norm.expect\n") and last_member() == want,
          "a frozen expect's call")
    var rvs_keys: List[String] = ["size", "random_state"]
    var size: List[Int64] = [2, 3]
    var rvs_values = List[SchemaValue]()
    rvs_values.append(named_integers(size, 0))
    rvs_values.append(named_int(7))
    _ = call("stats.norm.rvs", rvs_keys, rvs_values, held_keys, held)
    want = last_member()
    _ = d.rvs(size=size.copy(), random_state=7)
    check(failures, want.startswith("function stats.norm.rvs\n") and last_member() == want, "a frozen rvs's call")
    _ = call("stats.norm.mean", none, no_values, held_keys, held)
    want = last_member()
    _ = d.mean()
    check(failures, last_member() == want, "the held arguments alone after a call with own ones")


def _vector(values: List[Float64]) raises -> FunctionArray:
    """A vector of float64."""
    return FunctionArray.f64(values.copy(), len(values), 0)


def number_forms(mut failures: Int) raises:
    """An orbit's mu: a named number is an array of rank 0 under that name, None and one left out are not sent, and an array
    given among the arrays is itself."""
    var at: List[Float64] = [1.0, 2.0, 3.0]
    var speed: List[Float64] = [4.0, 5.0, 6.0]
    var arrays = List[FunctionArray]()
    arrays.append(_vector(at))
    arrays.append(_vector(speed))
    var array_keys: List[String] = ["r", "v"]
    var keys: List[String] = ["mu", "deg"]
    var values = List[SchemaValue]()
    values.append(named_float(2.5))
    values.append(named_bool(True))
    _ = call("astro.state_to_kepler", keys, values, array_keys, arrays)
    var rec = last_member()
    var line = record_line(rec, "array mu")
    check(failures, rec.startswith("function astro.state_to_kepler\n") and has(line, "rank=0") and has(line, "sum=2.5")
          and record_line(rec, "value mu") == "" and has(record_line(rec, "value deg"), "kind=BOOL")
          and has(record_line(rec, "array v"), "sum=15"), "a named number is an array of rank 0")
    values[0] = named_none()
    _ = call("astro.state_to_kepler", keys, values, array_keys, arrays)
    check(failures, record_line(last_member(), "array mu") == "", "None for a number is an array not given")
    var each: List[Float64] = [7.0, 8.0]
    arrays.append(_vector(each))
    var all_keys: List[String] = ["r", "v", "mu"]
    _ = call("astro.state_to_kepler", List[String](), List[SchemaValue](), all_keys, arrays)
    line = record_line(last_member(), "array mu")
    check(failures, has(line, "rank=1 shape=2") and has(line, "sum=15"), "an array in a number's place is itself")


def object_forms(mut failures: Int) raises:
    """lane w779: an interpolator object makes its function's call with the data it holds; a value of the call that is
    also held stands for the held one when it is given, None leaves it, and the held ones are the object's again after."""
    var x: List[Float64] = [0.0, 1.0, 3.0]
    var y: List[Float64] = [0.0, 10.0, 30.0]
    var at: List[Float64] = [0.5, 2.0]
    var kind_key: List[String] = ["kind"]
    var kind_value = List[SchemaValue]()
    kind_value.append(named_text(String("nearest")))
    var keys: List[String] = ["x", "y", "xnew"]
    var arrays = List[FunctionArray]()
    arrays.append(_vector(x))
    arrays.append(_vector(y))
    arrays.append(_vector(at))
    _ = call("interpolate.interp1d_values", kind_key, kind_value, keys, arrays)
    var want = last_member()
    var line = interp1d(_vector(x), _vector(y), kind=Value.text(String("nearest")))
    _ = line(_vector(at))
    check(failures, want.startswith("function interpolate.interp1d_values\n") and last_member() == want,
          "an interp1d object's call")
    _ = line(_vector(at))
    check(failures, last_member() == want, "an interp1d object's second call")
    var ends: List[Float64] = [0.0, 1.0]
    var corners: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var point: List[Float64] = [0.5, 0.5]
    var grid_keys: List[String] = ["points", "points", "values", "xi"]
    var grid_arrays = List[FunctionArray]()
    grid_arrays.append(_vector(ends))
    grid_arrays.append(_vector(ends))
    grid_arrays.append(FunctionArray.f64(corners.copy(), 2, 2))
    grid_arrays.append(FunctionArray.f64(point.copy(), 1, 2))
    var method_key: List[String] = ["method"]
    var axes = List[FunctionArray]()
    axes.append(_vector(ends))
    axes.append(_vector(ends))
    var grid = RegularGridInterpolator(axes^, FunctionArray.f64(corners.copy(), 2, 2), method=String("nearest"))
    var method = List[SchemaValue]()
    method.append(named_text(String("linear")))
    _ = call("interpolate.interpn", method_key, method, grid_keys, grid_arrays)
    want = last_member()
    _ = grid(FunctionArray.f64(point.copy(), 1, 2), method=String("linear"))
    check(failures, want.startswith("function interpolate.interpn\n") and last_member() == want,
          "a RegularGridInterpolator's call with its own method")
    method[0] = named_text(String("nearest"))
    _ = call("interpolate.interpn", method_key, method, grid_keys, grid_arrays)
    want = last_member()
    _ = grid(FunctionArray.f64(point.copy(), 1, 2))
    check(failures, last_member() == want, "a RegularGridInterpolator's call with the held method")
    # coordinate arrays, one per dimension: the key of the points once each
    grid_keys.append(String("xi"))
    grid_arrays[3] = _vector(x)
    grid_arrays.append(_vector(y))
    _ = call("interpolate.interpn", method_key, method, grid_keys, grid_arrays)
    want = last_member()
    var both = List[FunctionArray]()
    both.append(_vector(x))
    both.append(_vector(y))
    _ = grid(both^)
    check(failures, want.count("\narray xi ") == 2 and last_member() == want, "points as two coordinate arrays")
    # lane w785: a method that changes what the object holds (set_yi) answers the changed object, which then makes the calls
    # of one made with the new values; the first one stays as it is
    var other: List[Float64] = [5.0, 6.0, 8.0]
    var first = BarycentricInterpolator(_vector(x), _vector(y))
    var fresh = BarycentricInterpolator(_vector(x), _vector(other))
    _ = first(_vector(at))
    var old = last_member()
    _ = fresh(_vector(at))
    want = last_member()
    check(failures, want.startswith("function interpolate.barycentric_interpolate\n") and want != old,
          "an object made with other values")
    var changed = first.set_yi(_vector(other))
    var made = last_member()
    check(failures, made.startswith("function interpolate.barycentric_weights\n") and made.count("\narray yi ") == 1,
          "set_yi's call")
    _ = changed(_vector(at))
    check(failures, last_member() == want, "the changed object's call")
    _ = first(_vector(at))
    check(failures, last_member() == old, "the first object stays as it is")
    # lane w813: a BFGS object is its strategy where a function takes an array; StateSpace's operators are its methods' calls
    var rule = BFGS()
    var none = List[String]()
    var no_values = List[SchemaValue]()
    var rosen_keys: List[String] = ["x"]
    var strategy = List[FunctionArray]()
    strategy.append(rule.held.array("strategy"))
    _ = call("optimize.rosen", none, no_values, rosen_keys, strategy)
    want = last_member()
    strategy[0] = rule.given()
    _ = call("optimize.rosen", none, no_values, rosen_keys, strategy)
    check(failures, want.startswith("function optimize.rosen\n") and last_member() == want, "an object as its array")
    # lane w819: a k-d tree, which holds no fit, is the points it was made of
    strategy[0] = _one(1.0)
    _ = call("optimize.rosen", none, no_values, rosen_keys, strategy)
    want = last_member()
    var tree = cKDTree(_one(1.0))
    strategy[0] = tree.given()
    _ = call("optimize.rosen", none, no_values, rosen_keys, strategy)
    check(failures, last_member() == want, "a tree as its points")
    var a = StateSpace(_one(1.0), _one(1.0), _one(1.0), _one(1.0))
    var b = StateSpace(_one(1.0), _one(1.0), _one(1.0), _one(1.0))
    _ = a * b
    var product = last_member()
    check(failures, product.startswith("function signal.system_series\n") and product.count("\narray other_A ") == 1,
          "the product of two systems")
    _ = a.scaled(_one(2.0))
    want = last_member()
    _ = a * _one(2.0)
    check(failures, want.startswith("function signal.system_scaled\n") and last_member() == want, "a system times an array")
    _ = a.negated()
    want = last_member()
    _ = -a
    check(failures, want.startswith("function signal.system_negated\n") and last_member() == want, "a system's sign")
    path_forms(failures)


def path_forms(mut failures: Int) raises:
    """lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with
    them (`given` puts all three into the call's lists); one of the two that the call gives itself stands."""
    var program = UserObjective(Value.text(String("g.prog")))
    var coeffs: List[Float64] = [0.0, 1.0, 3.0]
    var times: List[Float64] = [0.0, 2.0]
    var knots: List[Float64] = [4.0, 5.0, 6.0, 7.0]
    var path = LinearInterpolation(_vector(coeffs))
    var records = List[String]()
    for form in range(3):  # small-loop(its parts by hand, the path, the path beside the call's own knots and interpolation)
        var keys: List[String] = ["func"]
        var values = List[SchemaValue]()
        var field = Value.estimator(program.core_words())
        values.append(field.held.copy())
        var array_keys: List[String] = ["z0", "t"]
        var arrays = List[FunctionArray]()
        arrays.append(_one(1.0))
        arrays.append(_vector(times))
        if form == 0:
            array_keys.append(String("X"))
            arrays.append(path.held.array("X"))
            array_keys.append(String("grid_points"))
            arrays.append(path.held.array("grid_points"))
        elif form == 2:
            array_keys.append(String("grid_points"))
            arrays.append(_vector(knots))
        if form != 1:
            keys.append(String("interpolation"))
            values.append(named_text(String("linear" if form == 0 else "cubic")))
        if form > 0:
            path.given("X", keys, values, array_keys, arrays)
        _ = call("cde.cdeint", keys, values, array_keys, arrays)
        records.append(last_member())
    _ = program.core_words()
    ref rec = records[1]
    var same = True
    var heads: List[String] = ["array X", "array grid_points", "value interpolation"]
    for k in range(len(heads)):  # small-loop(the three lines)
        var sent = record_line(rec, heads[k])
        same = same and sent != "" and sent == record_line(records[0], heads[k])
    check(failures, rec.startswith("function cde.cdeint\n") and same and has(record_line(rec, "value func"), "kind=ESTIMATOR")
          and has(record_line(rec, "value interpolation"), "text=linear"), "a path with its knots and its interpolation")
    check(failures, has(record_line(records[2], "array grid_points"), "sum=22")
          and has(record_line(records[2], "value interpolation"), "text=cubic"), "the call's own knots and interpolation stand")


def adapter_own_forms(mut failures: Int) raises:
    """THE MOJO ADAPTER'S OWN FORMS, moved from the deleted src/mojo_api/tests/mojo_api_smoke.mojo (the replay over the
    real library; Andrew, 2026-12-14: one replay, the C program's). What the adapter builds and sends, read back from
    its own descriptors or from the stub's record; what the core computes there is the C program's replay and
    verify's."""
    # (named_case) the generated structs are made from the schema the linked library serves
    check(failures, MOJO_API_SCHEMA_HASH == mojolearn_core_schema_hash(), "generated from the library's schema")
    # (abi10_case, second_wave_case) the INTEGERS, TEXTS and tuple-texts value forms
    var words: List[Int64] = [1, 2, 3, 4]
    var ints = named_integers(words, 2)
    check(failures, ints.cols == 2 and len(ints.exact) == 4 and ints.exact[3] == 4, "named_integers")
    var items: List[String] = ["a", "b"]
    var listed = named_texts(items)
    check(failures, len(listed.texts) == 2 and listed.texts[0] == "a" and listed.texts[1] == "b", "named_texts")
    var tuples = List[List[String]]()
    var t1: List[String] = ["w", "1"]
    var t2: List[String] = ["b", "2"]
    tuples.append(t1^)
    tuples.append(t2^)
    var tt = named_tuple_texts(tuples)
    check(failures, len(tt.texts) == 7 and tt.texts[2] == "w" and tt.texts[3] == "1" and tt.texts[6] == "2",
          "tuple texts: one TREE, a list of tuples of texts")
    # (second_wave_case) digest(value)'s ONE TREE: its node words as the C contract reads them
    var d = DigestOf()
    d.tree.list(3)
    d.tree.none()
    d.tree.integer(3)
    d.tree.text_value("ab")
    var tree = d.tree.value()
    var want_words: List[Int64] = [Int64(TREE_LIST | (3 << 8)), 0, Int64(SCHEMA_VALUE_NONE), 0, Int64(SCHEMA_VALUE_INT),
                                   3, Int64(SCHEMA_VALUE_TEXT), 3]
    var tree_ok = len(tree.numbers) == 4 and len(tree.texts) == 4 and len(tree.exact) == len(want_words)
    if tree_ok:
        for k in range(len(want_words)):  # small-loop(the 8 node words of one fixture value)
            tree_ok = tree_ok and tree.exact[k] == want_words[k]
    check(failures, tree_ok and tree.texts[3] == "ab", "digest TREE node words")
    # (forms_b_case) explicit folds and a fold of one side as the adapter hands them over, float32 values pinned and lent, a
    # nested output's items and an output's ints read
    var trains = List[List[Int]]()
    var tests = List[List[Int]]()
    var a: List[Int] = [0, 1, 2]
    var b: List[Int] = [3, 4]
    trains.append(a.copy())
    tests.append(b.copy())
    trains.append(b.copy())
    tests.append(a.copy())
    var folds = FoldPairs(trains, tests)
    _ = folds.value()
    check(failures, has(record_line(last_member(), "value cv"),
                        "nodes=L2,T2,L3,i0,i1,i2,L2,i3,i4,T2,L2,i3,i4,L3,i0,i1,i2"), "explicit folds as one TREE")
    # a fold of one side: the CORE refuses it (core/member_param_tree.mojo tree_fold_words, scikit-learn's words; the
    # C program's member case core_forms_fold_of_one_side_refused); the adapter hands the pair over as it is, a
    # tuple of one side, which is what is checked here
    var one = List[List[Int]]()
    one.append(a.copy())
    var one_sided = FoldPairs(one, List[List[Int]]())
    _ = one_sided.value()
    check(failures, has(record_line(last_member(), "value cv"), "nodes=L1,T1,L3,i0,i1,i2"),
          "a fold of one side handed over as a tuple of one side")
    var pins = List[ArcPointer[List[Float32]]]()
    var small: List[Float32] = [1.0, 2.0]
    var lent_small = lend_f32(pins, small^, 0)
    check(failures, len(pins) == 1 and lent_small.lent_data == Int(pins[0][].unsafe_ptr()), "a small value pinned and lent")
    var big = List[Float32](length=64, fill=0.5)
    var lent = lend_f32(pins, big^, 8)
    check(failures, len(pins) == 2 and lent.lent_data == Int(pins[1][].unsafe_ptr()), "a state-sized value pinned and lent")
    var outs = FunctionOutputs()
    outs.names.append(String("edges"))
    outs.names.append(String("n_bins"))
    var parts = List[List[Float64]]()
    var p0: List[Float64] = [1.0, 2.0]
    var p1: List[Float64] = [3.0, 4.0, 5.0]
    parts.append(p0^)
    parts.append(p1^)
    outs.lists.append(parts^)
    outs.lists.append(List[List[Float64]]())
    outs.values.append(List[Float64]())
    var n_bins: List[Float64] = [3.0, 2.0]
    outs.values.append(n_bins^)
    outs.present.append(True)
    outs.present.append(True)
    var cut = outs.list(String("edges"))
    check(failures, len(cut) == 2 and len(cut[0]) == 2 and cut[1][0] == 3.0, "a nested output's items")
    var n_ints = outs.ints(String("n_bins"))
    check(failures, len(n_ints) == 2 and n_ints[0] == 3, "an output's ints")
    # lane w791: a sparse answer goes back in as it is (splu's L and U to splu_solve): one descriptor of its own parts
    var no_arrays = List[FunctionArray]()
    var answered = call("stub.sparse", List[String](), List[SchemaValue](), List[String](), no_arrays)
    var back_keys: List[String] = ["a"]
    var back_arrays = List[FunctionArray]()
    back_arrays.append(answered.sparse("m"))
    var back = record_line(echo(List[String](), List[SchemaValue](), back_keys, back_arrays), "array a")
    check(failures, has(back, "layout=sparse format=csr rows=2 cols=3 nnz=3") and has(back, "counts=3,3,3"),
          "a sparse answer goes back in as a sparse array")
    # (forms_c_case) THE TABLE X as the header lays it out, read back from its words; the notice categories named
    var t = Table()
    var nums: List[Float64] = [1.5, 2.5, 3.5]
    var nums_at = Int(nums.unsafe_ptr())
    t.add_numbers(nums^)
    var cells = List[Optional[String]]()
    cells.append(Optional[String](String("red")))
    cells.append(Optional[String](None))
    cells.append(Optional[String](String("blu")))
    t.add_texts(cells)
    var codes: List[Int32] = [1, -1, 0]
    var categories: List[String] = ["a", "b"]
    t.add_codes(codes^, categories)
    var view = t.matrix()
    var table_ok = view.rows == 3 and view.cols == 3 and view.dtype == TABLE_X and _word(view.data, 0) == 3
    var pieces = Int(_word(view.data, 3))
    var s0 = Int(_word(pieces, 4))
    table_ok = table_ok and _word(pieces, 0) == TABLE_COLUMN_NUMBERS and Int(_word(s0, 0)) == nums_at
    var pc = pieces + 8 * TABLE_COLUMN_WORDS
    var tags = Int(_word(pc, 4))
    var offsets = Int(_word(pc, 7))
    table_ok = table_ok and _word(pc, 0) == TABLE_COLUMN_CELLS and _byte(tags, 0) == 3 and _byte(tags, 1) == 0
    table_ok = table_ok and _word(offsets, 1) == 3 and _word(offsets, 3) == 6
    var pk = pieces + 16 * TABLE_COLUMN_WORDS
    var cat = Int(_word(pk, 5))
    table_ok = table_ok and _word(pk, 0) == TABLE_COLUMN_CODES and _word(pk, 10) == 1 and _word(cat, 1) == 2
    _ = t^  # (the view borrows the table's descriptor and buffers: alive past its last read, AGENTS.md part 6)
    check(failures, table_ok, "the table X's words")
    check(failures, notice_category_name(4) == "DataConversionWarning" and notice_category_name(8) == "FitFailedWarning",
          "the notice categories named")
    # (THE KEY SEGMENTS) a RESULT field's keys as the core decodes them (mojolearn_result_key, the stand-in's forward of
    # the one decoder), the boundary between keys kept in the flat name: a key's own '.' or '%' stays "%2E" / "%25"
    # (a text key with a dot is one key, never two levels, and the two real levels "a" then "b" read differently; a
    # float key's repr has a dot), a text key of digits and a bool key read as their texts
    check(failures, result_key_name(String("npde_tests.a%2Eb")) == "npde_tests.a%2Eb" and
          result_key_name(String("npde_tests.a.b")) == "npde_tests.a.b" and
          result_key_name(String("t.%s7.%r1%2E5")) == "t.7.1%2E5" and result_key_name(String("plain.0")) == "plain.0"
          and result_key_name(String("m.x%25y.%T")) == "m.x%25y.True",
          "a dotted key decoded by the core, one key per '.'")
    # (minmax_case) feature_range is ONE tuple value of two numbers
    var range23: Tuple[Float64, Float64] = (2.0, 3.0)
    var mm = MinMaxScaler(feature_range=Optional[Tuple[Float64, Float64]](range23^))
    check(failures, has(record_line(last_member(), "value feature_range"), "kind=NUMBERS"), "a tuple value as NUMBERS")
    _ = mm^
    # (pipeline_case, nested_search_case, column_transformer_case) an estimator-valued parameter goes as the states'
    # handles: a list of named steps, an estimator, an estimator leaf in a TREE
    var scale = StandardScaler()
    var lr = LinearRegression()
    var steps = EstimatorList()
    steps.add_named(String("scale"), scale.core_words())
    steps.add_named(String("lr"), lr.core_words())
    var pipe = Pipeline(Value.estimators(steps))
    var steps_line = record_line(last_member(), "value steps")
    check(failures, has(steps_line, "kind=ESTIMATOR_LIST"), "Pipeline's steps as a list")
    # (lane w712: the names described with their byte count: "scale", "lr" and their NULs)
    check(failures, has(steps_line, "bytes=9") and has(steps_line, "texts=scale|lr"), "Pipeline's names described")
    var grid = TreeValue()
    grid.dict(1)
    grid.text_value(String("lr__fit_intercept"))
    grid.list(2)
    grid.boolean(True)
    grid.boolean(False)
    var search = GridSearchCV(Value.estimator(pipe.core_words()), Value.tree(grid), cv=Value.integer(3))
    var rec = last_member()
    check(failures, has(record_line(rec, "value estimator"), "kind=ESTIMATOR") and
          has(record_line(rec, "value param_grid"), "kind=TREE"), "a search's estimator and grid")
    _ = search^
    var ct_tree = TreeValue()
    ct_tree.list(1)
    ct_tree.tuple(3)
    ct_tree.text_value(String("s"))
    ct_tree.estimator(scale.core_words())
    ct_tree.list(1)
    ct_tree.integer(0)
    var ct = ColumnTransformer(Value.tree(ct_tree))
    check(failures, has(record_line(last_member(), "value transformers"), "kind=TREE"), "an estimator leaf in a TREE")
    _ = ct^
    # a RandomStream given as random_state (core/seed_stream.mojo): the stream itself, as any estimator-valued
    # parameter takes a model (a seed parameter is None, an int or a RandomStream: a Value), sent as its handle
    var rng = RandomStream(Value.integer(42))
    var split = KFold(3, shuffle=True, random_state=Value.estimator(rng.core_words()))
    check(failures, has(record_line(last_member(), "value random_state"), "kind=ESTIMATOR"),
          "a RandomStream as random_state")
    var fixed = KFold(3, shuffle=True, random_state=42)
    check(failures, has(record_line(last_member(), "value random_state"), "kind=INT"), "an int as random_state")
    _ = fixed^
    _ = split^
    _ = rng.core_words()
    _ = pipe.core_words()
    _ = scale.core_words()
    _ = lr.core_words()
    # lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones
    # too), keep_feasible as given
    var program = UserObjective(Value.text(String("g.prog")))
    var upper: List[Float64] = [2.0, Float64.MAX]
    var bound = NonlinearConstraint(Value.estimator(program.core_words()), Value.number(1.0), Value.numbers(upper),
                                    keep_feasible=Value.boolean(True))
    rec = last_member()
    check(failures, has(record_line(rec, "value fun"), "kind=ESTIMATOR") and has(record_line(rec, "value lb"), "kind=FLOAT")
          and has(record_line(rec, "value ub"), " count=2") and has(record_line(rec, "value keep_feasible"), "kind=BOOL"),
          "a nonlinear constraint sent whole")
    _ = bound^
    _ = program.core_words()
    # (y_only_fit_case) a fit whose one array is y sends no X
    var labels: List[Float64] = [3.0, 1.0, 3.0, 2.0]
    var enc = LabelEncoder()
    try:
        enc.fit(labels)
    except:
        pass  # (what the stub answers after the call is not this case's; the record is)
    var yrec = last_member()
    check(failures, yrec.find("array y ") >= 0 and yrec.find("array X ") < 0, "a fit of y alone sends no X")
    # (text_labels_case) text labels go as ONE packed TEXT array, described with its byte count
    var x = List[Float32](length=6, fill=1.0)
    var names: List[String] = ["b", "B", "a"]
    var forest = RandomForestClassifier(n_estimators=2, random_state=3)
    try:
        forest.fit(x, names, 3, 2)
    except:
        pass
    check(failures, has(record_line(last_member(), "array y"), "dtype=TEXT"), "text labels as one TEXT array")
    # the text labels of several outputs: one TEXT array of two extents, row by row; a count that is no whole number of
    # rows is refused here
    var several: List[String] = ["a", "x", "b", "yy", "a", "x"]
    try:
        forest.fit(x, several, 3, 2, outputs=2)
    except:
        pass
    check(failures, has(record_line(last_member(), "array y"), "rank=2 shape=3x2"), "text labels of two outputs")
    var uneven_refused = False
    try:
        _ = text_labels(names, 2)
    except:
        uneven_refused = True
    check(failures, uneven_refused, "3 labels are no whole number of rows of 2 outputs")
    var nul: List[String] = ["a", String("a") + chr(0) + String("b"), "c"]
    try:
        var other = RandomForestClassifier(n_estimators=2, random_state=3)
        other.fit(x, nul, 3, 2)
    except:
        pass
    # (the core refuses it: lane w712; the record's byte count shows it the NUL)
    check(failures, has(record_line(last_member(), "array y"), "bytes=8"), "a NUL in a text label sent with its bytes")
    _ = len(x)
    # a method output the core marks absent ("@present" 0: the stub's kneighbors under return_distance=False) is not in
    # the answer; the indices are read as before
    var nn = NearestNeighbors(n_neighbors=2)
    var fit_x = List[Float32](length=3, fill=1.0)
    nn.fit(fit_x, 3, 1)
    var q = List[Float32](length=2, fill=1.0)
    var both = nn.kneighbors(q, 2, 1)
    var both_d = both.f64("distances")
    check(failures, len(both_d) == 4 and both_d[3] == 3.5, "kneighbors: the distances read")
    var only = nn.kneighbors(q, 2, 1, return_distance=Optional[Bool](False))
    check(failures, has(last_member(), "value return_distance"), "kneighbors: return_distance sent")
    var only_i = only.ints("indices")
    check(failures, not only.has("distances") and len(only_i) == 4 and only_i[0] == 0 and only_i[3] == 3,
          "kneighbors(return_distance=False): the distances absent, the indices read")
    # (lane w712a) keyed states (the canned group "attribute:fitters_"): each item a new model of its class; `present`,
    # which hands out values, refuses them in words
    var causes = CauseSpecificCoxFitter()
    causes.fit(fit_x, fit_x, 3, 1)
    var second = causes.fitters_(1)
    check(failures, _class_of(second.handle) == c_text("CoxPHFitter"), "fitters_ item 1: a model of its class")
    var states_refused = False
    try:
        _ = causes.member.present(String("fitters_"))
    except error:
        states_refused = String(error).find("attribute_state") >= 0
    check(failures, states_refused, "present refuses an attribute that hands out states")
    # (lane w698c) a scalar attribute that may be Python's None is an Optional: None, and one with its number
    var mlp = MLPRegressor()
    mlp.fit(fit_x, fit_x, 3, 1)
    var no_loss = mlp.best_loss_()
    var held_score = mlp.best_validation_score_()
    check(failures, not no_loss and Bool(held_score) and held_score.value() == 0.75,
          "best_loss_ None, best_validation_score_ 0.75")
    _ = len(fit_x)
    _ = len(q)


def _csr_is(answer: CSRAnswer) raises -> Bool:
    """The stand-in's canned group "sparse_same": data 0.5, 1.5, 2.5, indices 0, 2, 1, indptr 0, 2, 3, shape 2 x 3."""
    var d = answer.data()
    var i = answer.indices()
    var p = answer.indptr()
    var s = answer.shape()
    return (len(d) == 3 and d[0] == 0.5 and d[1] == 1.5 and d[2] == 2.5 and len(i) == 3 and i[0] == 0.0 and i[1] == 2.0
            and i[2] == 1.0 and len(p) == 3 and p[0] == 0.0 and p[1] == 2.0 and p[2] == 3.0 and len(s) == 2
            and s[0] == 2.0 and s[1] == 3.0)


def sparse_x_forms(mut failures: Int) raises:
    """Lane w481: a sparse X's transform_sparse and fit_transform_sparse are each ONE call with no dst and a RESULT
    ("out dst=0 result=1" in the stand-in's record), op TRANSFORM and op FIT (its fit output in the flags), answered
    in CSR form. fit_transform_sparse was call_result of op FIT with no query: a plain fit that answered nothing."""
    var indptr: List[Int64] = [0, 2, 3]
    var indices: List[Int64] = [0, 2, 1]
    var values: List[Float64] = [1.0, 2.0, 3.0]
    var x = SparseInput(1, 2, 3, 3, Int(values.unsafe_ptr()), MEMBER_F64, Int(indices.unsafe_ptr()), MEMBER_I64,
                        Int(indptr.unsafe_ptr()), MEMBER_I64, 0)
    var m = Log1pTransformer()
    var fitted = m.fit_transform_sparse(x)
    var rec = last_member()
    check(failures, rec.startswith("member op=3\n") and record_line(rec, "out") == "out dst=0 result=1"
          and _csr_is(fitted), "fit_transform of a sparse X: one fit, no dst, a RESULT, the CSR answer")
    var out = m.transform_sparse(x)
    rec = last_member()
    check(failures, rec.startswith("member op=9\n") and record_line(rec, "out") == "out dst=0 result=1"
          and _csr_is(out), "transform of a sparse X: no dst, a RESULT, the CSR answer")
    _ = len(indptr)  # read by the core through x's descriptor during both calls (AGENTS.md part 6)
    _ = len(indices)
    _ = len(values)

def main() raises:
    var failures = 0
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var no_arrays = List[FunctionArray]()
    # SENT: a matrix and the named values
    var akeys: List[String] = ["a"]
    var arrays = List[FunctionArray]()
    var m: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    arrays.append(FunctionArray.f64(m^, 2, 3))
    var l = record_line(echo(no_keys, no_values, akeys, arrays), "array a")
    check(failures, has(l, "dtype=F64") and has(l, "rank=2 shape=2x3") and has(l, "sum=21") and has(l, "row0=1,2,3"),
          "matrix sent")
    # lane w682c (THE MOJO WRITABLE FORM): an array the core writes in place (clip_grad_norm_'s grads, the manifest's
    # "inplace") goes in the caller's own list, borrowed `mut` by function_call_in_place (audit w682d: the read-only
    # function_call refuses such a function), and is read back from that list after the call (the stand-in writes
    # nothing, so the elements are the ones given); the call's record names the array
    var gkeys: List[String] = ["max_norm"]
    var gvalues = List[SchemaValue]()
    gvalues.append(named_float(1.0))
    var gakeys: List[String] = ["grads"]
    var grads = List[FunctionArray]()
    var g0: List[Float32] = [3.0, 4.0]
    grads.append(FunctionArray.f32(g0^, 2, 0))
    _ = function_call_in_place(function_id("clip_grad_norm_"), gkeys, gvalues, gakeys, grads)
    var gl = record_line(last_member(), "array grads")
    check(failures, has(gl, "dtype=F32") and len(grads) == 1 and len(grads[0].f32s) == 2
          and grads[0].f32s[0] == Float32(3.0) and grads[0].f32s[1] == Float32(4.0),
          "an in-place array lent from the caller's mut list, read back from it")
    var keys: List[String] = ["alpha", "n", "name", "flag", "nothing"]
    var values = List[SchemaValue]()
    values.append(named_float(0.5))
    values.append(named_int(3))
    values.append(named_text("hi"))
    values.append(named_bool(True))
    values.append(named_none())
    var rec = echo(keys, values, List[String](), no_arrays)
    check(failures, has(record_line(rec, "value alpha"), "number=0.5"), "float value")
    check(failures, has(record_line(rec, "value n"), "integer=3"), "int value")
    check(failures, has(record_line(rec, "value name"), "text=hi"), "text value")
    check(failures, has(record_line(rec, "value flag"), "kind=BOOL"), "bool value")
    check(failures, has(record_line(rec, "value nothing"), "kind=NONE"), "none value")
    # lane w687 (L4; ABI 17): a DLPack tensor's owner gives the direct form's words (its address, MOJOLEARN_LAYOUT_DLPACK
    # | MOJOLEARN_DLPACK_VERSIONED; a run's output | MOJOLEARN_ARRAY_INOUT) and `release` disarms it (an owner of
    # address 0 frees nothing when dropped). (A tensor sent and freed once is the C++, Rust, Go and Julia forms tests':
    # a Mojo test has no C function pointer to count a deleter with.)
    var owner = DLPackTensor(0, versioned=True)
    var dv = owner.view()
    var ov = owner.output_view()
    check(failures, dv.dtype == (CAPI_LAYOUT_DLPACK | CAPI_DLPACK_VERSIONED) and
          ov.dtype == (CAPI_LAYOUT_DLPACK | CAPI_DLPACK_VERSIONED | CAPI_ARRAY_INOUT) and owner.release() == 0,
          "a DLPack owner's direct form")
    # lane w691 (ABI 17): A CPU DLPACK TENSOR IN. A host array lent as a DLPack tensor by the core (`dlpack_lend`,
    # mojolearn_dlpack_lend) goes to a function AS ITSELF (`FunctionArray.dlpack`, the direct form); the stand-in
    # describes it as the core does and records the host array's elements ("layout=dlpack", then the same dtype, shape
    # and sum as the host array's own record), and dropping the owner calls the tensor's deleter EXACTLY ONCE (stub.lends:
    # one more lent, one more released)
    var lend_akeys: List[String] = ["a"]
    var host_arrays = List[FunctionArray]()
    var host_values: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    host_arrays.append(FunctionArray.f64(host_values.copy(), 2, 2))
    var host_line = record_line(echo(no_keys, no_values, lend_akeys, host_arrays), "array a")
    var counts = call("stub.lends", no_keys, no_values, List[String](), no_arrays)
    var lent_before = counts.get("lent")[0]
    var released_before = counts.get("released")[0]
    var lent_from = FunctionArray.f64(host_values.copy(), 2, 2)
    var tensor = dlpack_lend(lent_from)
    var dl_arrays = List[FunctionArray]()
    dl_arrays.append(FunctionArray.dlpack(tensor))
    var dl_line = record_line(echo(no_keys, no_values, lend_akeys, dl_arrays), "array a")
    _ = tensor.address()  # (alive past the call that read it: AGENTS.md part 6)
    counts = call("stub.lends", no_keys, no_values, List[String](), no_arrays)
    var lent_once = counts.get("lent")[0] == lent_before + 1.0 and counts.get("released")[0] == released_before
    _ = tensor^  # the owner's drop: the deleter, once
    _ = lent_from.rows  # (the lent elements outlive the tensor)
    counts = call("stub.lends", no_keys, no_values, List[String](), no_arrays)
    check(failures, has(dl_line, "layout=dlpack") and has(dl_line, "dtype=F64") and has(dl_line, "shape=2x2")
          and has(dl_line, "sum=10") and has(dl_line, "read_only=1") and has(host_line, "dtype=F64") and has(host_line, "shape=2x2")
          and has(host_line, "sum=10"), "a lent CPU DLPack tensor in: the host array's elements")
    check(failures, lent_once and counts.get("released")[0] == released_before + 1.0
          and counts.get("lent")[0] == lent_before + 1.0, "a lent CPU DLPack tensor: the deleter once")
    # READ: the dtypes (every one as float64, the adapter's form), scalar / dst / absent / rank 3, text
    var d = call("stub.dtypes", no_keys, no_values, List[String](), no_arrays)
    var f32 = d.get("f32")
    check(failures, len(f32) == 2 and f32[0] == 1.5 and f32[1] == -2.0, "f32 read")
    var u8 = d.get("u8")
    check(failures, len(u8) == 2 and u8[1] == 255.0, "u8 read")
    var text = d.text("text")
    check(failures, len(text) == 3 and text[0] == "a" and text[1] == "bc" and text[2] == "", "text read")
    var r = call("stub.ranks", no_keys, no_values, List[String](), no_arrays)
    check(failures, r.get("r0")[0] == 1.5, "scalar read")
    var r2 = r.get("r2")
    check(failures, len(r2) == 6 and r2[3] == 4.0, "dst read")
    check(failures, len(r.get("r3")) == 8, "rank 3 read")
    check(failures, not r.present[r.index("absent")], "absent read")
    # READ: warnings and an error's class word
    var w = call("stub.warn", no_keys, no_values, List[String](), no_arrays)
    check(failures, len(w.notices) == 2 and w.notices[0] == "stub warning one" and w.notice_categories[1] == 2,
          "warnings read")
    var rkeys: List[String] = ["kind"]
    var rvalues = List[SchemaValue]()
    rvalues.append(named_text("TypeError"))
    var refused = String("")
    try:
        _ = call("stub.refuse", rkeys, rvalues, List[String](), no_arrays)
    except e:
        refused = String(e)
    check(failures, has(refused, "TypeError: stub refusal of kind TypeError"), "refusal read")
    # KEYWORDS: an empty array against an absent one, 2 against 2.0, NaN and -0.0 bits, an empty list against None
    var ekeys: List[String] = ["a"]
    var earrays = List[FunctionArray]()
    var empty = List[Float64]()
    earrays.append(FunctionArray.f64(empty^, 0, 0))
    var er = echo(no_keys, no_values, ekeys, earrays)
    check(failures, has(record_line(er, "array a"), "shape=0") and not has(er, "array b"), "empty against absent")
    # lane w712: a mask described as its bools, a shaped value in its list's own element type, a dict of text keys as ONE
    # TREE whose keys may hold any character
    var fkeys: List[String] = ["mask", "shaped", "dict"]
    var fvalues = List[SchemaValue]()
    var mask: List[Bool] = [True, False, True]
    fvalues.append(named_bools(mask))
    var small: List[Int16] = [1, 2, 3, 4]
    var small_shape: List[Int] = [2, 2]
    fvalues.append(named_shaped(small, small_shape))
    var dkeys: List[String] = ["a", String("b") + chr(31)]
    var dnumbers: List[Float64] = [1.0, 2.5]
    fvalues.append(named_dict(dkeys, dnumbers))
    var fr = echo(fkeys, fvalues, List[String](), no_arrays)
    var mask_line = record_line(fr, "value mask")
    check(failures, has(mask_line, "kind=INTEGERS") and has(mask_line, "dtype=BOOL") and has(mask_line, "sum=2"),
          "a mask described as its bools: " + mask_line)
    var shaped_line = record_line(fr, "value shaped")
    check(failures, has(shaped_line, "dtype=I16") and has(shaped_line, "shape=2x2") and has(shaped_line, "sum=10"),
          "a shaped value in its own element type: " + shaped_line)
    var dict_line = record_line(fr, "value dict")
    check(failures, has(dict_line, "kind=TREE") and has(dict_line, "=n:1;") and has(dict_line, "=n:2.5;"),
          "a dict of text keys as one TREE: " + dict_line)
    var kkeys: List[String] = ["i", "f", "nan", "zero", "items", "nothing"]
    var kvalues = List[SchemaValue]()
    kvalues.append(named_int(2))
    kvalues.append(named_float(2.0))
    kvalues.append(named_float(Float64(0.0) / Float64(0.0)))
    kvalues.append(named_float(-0.0))
    kvalues.append(named_numbers(List[Float64]()))
    kvalues.append(named_none())
    var kr = echo(kkeys, kvalues, List[String](), no_arrays)
    check(failures, has(record_line(kr, "value i"), "kind=INT") and has(record_line(kr, "value i"), "integer=2"),
          "2 as an int")
    check(failures, has(record_line(kr, "value f"), "kind=FLOAT") and has(record_line(kr, "value f"), "number=2 "),
          "2.0 as a float")
    check(failures, has(record_line(kr, "value nan"), "bits=7ff8") or has(record_line(kr, "value nan"), "bits=fff8"),
          "NaN keeps its bits")
    check(failures, has(record_line(kr, "value zero"), "bits=8000000000000000"), "-0.0 keeps its bits")
    check(failures, not has(record_line(kr, "value items"), "kind=NONE") and
          has(record_line(kr, "value nothing"), "kind=NONE"), "an empty list against None")
    # HANDLES: a function's new state above 2^53 is read as the exact int64 word of its RESULT field, freed once
    var counts0 = call("stub.counts", no_keys, no_values, List[String](), no_arrays)
    var live0 = counts0.get("live")[0]
    var doubles0 = counts0.get("double_frees")[0]
    var big = call("stub.big_state", no_keys, no_values, List[String](), no_arrays)
    var words = big.exact[big.index("model")].copy()
    var exact_ok = len(words) == 1 and words[0] > (Int64(1) << 53)
    check(failures, exact_ok, "a handle above 2^53 read exactly")
    if len(words) == 1:
        _ = mojolearn_member_free(0, Int(words[0]))
    var counts1 = call("stub.counts", no_keys, no_values, List[String](), no_arrays)
    check(failures, counts1.get("live")[0] == live0 and counts1.get("double_frees")[0] == doubles0,
          "the state freed exactly once by its exact word")
    # an unknown handle (one this library never made) is refused in words by the first call that sends it
    var unknown_refused = False
    try:
        var stranger = Member(family=0, minted=12345)
        _ = stranger.get_param("n_clusters")
    except e:
        unknown_refused = True
    check(failures, unknown_refused, "an unknown handle refused")
    # THE VERIFY'S FORMS: the verify entry sends every lane and the tamper flag as given and reads every row (the
    # stub's canned two-lane report, its second lane DIFFERS under the tamper flag)
    for t in range(2):
        var tamper = t == 1
        var rows = verify(tamper)
        var last = call("stub.last", no_keys, no_values, List[String](), no_arrays).text("call")
        var rec = String("")
        if len(last) > 0:
            rec = last[0].copy()
        var want = String("differs") if tamper else String("matched")
        check(failures, rec.startswith("verify_run lane=-1 flags=" + String(t)) and len(rows) == 2 and
              rows[0].lane == "StubEstimator" and rows[1].outcome == want, "the verify call and its rows")
    # the optional verify test (the manifest's verify_test): its name to mojolearn_verify_find as given, its lane to
    # mojolearn_verify_run; an unknown name refused by the core
    var named = verify(False, String("stub.function"))
    var named_last = call("stub.last", no_keys, no_values, List[String](), no_arrays).text("call")
    check(failures, len(named) == 2 and len(named_last) > 0 and named_last[0].startswith("verify_run lane=1 flags=0"),
          "a named verify test's lane")
    var unknown_test = False
    try:
        _ = verify(False, String("no_such_test"))
    except e:
        unknown_test = True
    check(failures, unknown_test, "an unknown verify test refused")
    adapter_own_forms(failures)
    sparse_x_forms(failures)
    frozen_forms(failures)
    number_forms(failures)
    object_forms(failures)
    print("mojo stub forms:", failures, "failure(s)")
    if failures > 0:
        exit(1)
