# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SHAP interaction values and the imported models' exactness on the host column (lane shap-interact-1,
2026-11-29; xtrees/shap.mojo, xtrees/shap_host.mojo, xtrees/shap_imported.mojo, xtrees/tree_import_shap_host.mojo,
xtrees/tree_import_decimal.mojo, xtrees/tree_import_units.mojo: the same units the device kernels run).

Known values (computed by hand, written below): the tree
    x0 <= 0.5 ? (x1 <= 0.5 ? 1 : 2) : 4      covers 4, 2, 2, 1, 1 (four background rows (0,0), (0,1), (1,0), (1,1))
has expected value 11/4; the conditional expectations E[f | S] of the row (0, 0) are 2.75, 1.5 (S = {0}), 2.5
(S = {1}), 1 (S = {0, 1}), so its SHAP values are (-1.375, -0.375) and its Shapley interaction index is
1/2 (1 - 1.5 - 2.5 + 2.75) = -0.125, whose matrix is [[-1.25, -0.125], [-0.125, -0.25]]; the row (1, 1) has
values (1.125, 0.125) and matrix [[1.25, -0.125], [-0.125, 0.25]]. The same tree as a flat forest, as an XGBoost
JSON model (its `sum_hessian` covers, data=None) and as a LightGBM text model (`internal_count` / `leaf_count`)
gives the same numbers.
Additivity (the native test the brief names): on a two-tree, two-output forest with a feature repeated on a path,
each row of every interaction matrix sums to that feature's SHAP value, the matrices are symmetric, and the whole
matrix plus the expected value is the model's output (an oracle walk below).
Exactness: XGBoost's float32 sequence (1 + 2^-24 + 2^-24 is 1 in float32, base first; a double sum would give
1 + 2^-23); LightGBM's double sum through the float-float pairs (1 + 2^-30 - 1 is 2^-30; a float32 sum gives 0);
the decimal parser's hard cases (a float32 midpoint one digit away, the double-rounding trap, subnormals,
overflow, ties to even).
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from xtrees.shap import shap_path_width
from xtrees.shap_host import shap_prepare, tree_shap_values, tree_shap_interactions
from xtrees.tree_import import IMP_FORMAT_AUTO, IMP_META_WORDS, IMP_META_COVERS
from xtrees.tree_import_kinds import IMP_KIND_MARGIN
from xtrees.tree_import_host import import_load, import_predict, import_release
from xtrees.tree_import_shap_host import (
    import_shap_prepare, import_shap_values, import_shap_interactions, import_shap_release, import_shap_contribs,
)
from xtrees.tree_import_decimal import imp_decimal_to_f32, imp_decimal_to_f64

comptime TOL = Float64(1e-6)


def _close(got: Float32, want: Float64, tol: Float64, what: String) raises:
    var g = Float64(got)
    require(abs(g - want) <= tol, what + " = " + String(got) + ", want " + String(want))


struct _Explained(Movable):
    var ev: List[Float32]
    var phi: List[Float32]
    var inter: List[Float32]

    def __init__(out self, var ev: List[Float32], var phi: List[Float32], var inter: List[Float32]):
        self.ev = ev^
        self.phi = phi^
        self.inter = inter^


def _flat_explain(offsets: List[Int32], colid: List[Int32], quesval: List[Float32], left: List[Int32],
                  leaves: List[Float32], tscale: List[Float32], bg: List[Float32], nb: Int, x: List[Float32], n: Int,
                  d: Int, k: Int) raises -> _Explained:
    """TreeExplainer's host path for a flat forest: `shap_prepare`, then `tree_shap_values` and
    `tree_shap_interactions` (bindings/trees_explainer_native_door.mojo `_construct`, `_interactions`)."""
    var nt = len(offsets) - 1
    var nn = len(colid)
    var model: List[Int] = [Int(offsets.unsafe_ptr()), Int(colid.unsafe_ptr()), Int(quesval.unsafe_ptr()),
                            Int(left.unsafe_ptr()), Int(leaves.unsafe_ptr())]
    var cover = List[Int32](length=nn, fill=0)
    var ev = List[Float32](length=k, fill=0.0)
    var meta = List[Int32](length=3, fill=0)
    shap_prepare(model, Int(tscale.unsafe_ptr()), Int(bg.unsafe_ptr()), Int(cover.unsafe_ptr()), Int(ev.unsafe_ptr()),
                 Int(meta.unsafe_ptr()), nb, d, nt, k, nn)
    var width = shap_path_width(Int(meta[1]), Int(meta[0]))
    require(width > 0, "flat path width")
    var phi = List[Float32](length=n * d * k, fill=-99.0)
    tree_shap_values(model, Int(tscale.unsafe_ptr()), Int(cover.unsafe_ptr()), Int(x.unsafe_ptr()), Int(phi.unsafe_ptr()),
                     n, d, nt, k, nn, Int(meta[0]), width)
    var inter = List[Float32](length=n * d * d * k, fill=-99.0)
    tree_shap_interactions(model, Int(tscale.unsafe_ptr()), Int(cover.unsafe_ptr()), Int(x.unsafe_ptr()),
                           Int(inter.unsafe_ptr()), n, d, nt, k, nn, Int(meta[0]), width)
    _ = cover^
    return _Explained(ev^, phi^, inter^)


def _imported_explain(text: String, bg: List[Float32], nb: Int, x: List[Float32], n: Int, d: Int,
                      k: Int) raises -> _Explained:
    """TreeExplainer over an imported model on the host image: covers from the nb background rows, or (nb == 0)
    the model file's."""
    var lmeta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(text, False, IMP_FORMAT_AUTO, Int(lmeta.unsafe_ptr()))
    if nb == 0:
        require(Int(lmeta[IMP_META_COVERS]) == 1, "the model keeps its node covers")
    var ev = List[Float32](length=k, fill=0.0)
    var meta = List[Int32](length=3, fill=0)
    var e = import_shap_prepare(h, Int(bg.unsafe_ptr()) if nb > 0 else 0, nb, d, Int(ev.unsafe_ptr()),
                                Int(meta.unsafe_ptr()))
    var width = shap_path_width(Int(meta[1]), Int(meta[0]))
    require(width > 0, "imported path width")
    var phi = List[Float32](length=n * d * k, fill=-99.0)
    import_shap_values(e, Int(x.unsafe_ptr()), Int(phi.unsafe_ptr()), n, Int(meta[0]), width)
    var inter = List[Float32](length=n * d * d * k, fill=-99.0)
    import_shap_interactions(e, Int(x.unsafe_ptr()), Int(inter.unsafe_ptr()), n, Int(meta[0]), width)
    import_shap_release(e)
    import_release(h)
    return _Explained(ev^, phi^, inter^)


def _known(r: _Explained, what: String) raises:
    """The hand-computed values of the module docstring (rows (0, 0) and (1, 1), d = 2, one output)."""
    _close(r.ev[0], 2.75, TOL, what + " expected value")
    var phi: List[Float64] = [-1.375, -0.375, 1.125, 0.125]
    var inter: List[Float64] = [-1.25, -0.125, -0.125, -0.25, 1.25, -0.125, -0.125, 0.25]
    for i in range(4):
        _close(r.phi[i], phi[i], TOL, what + " phi[" + String(i) + "]")
    for i in range(8):
        _close(r.inter[i], inter[i], TOL, what + " interaction[" + String(i) + "]")


def _known_flat() raises -> _Explained:
    var offsets: List[Int32] = [0, 5]
    var colid: List[Int32] = [0, 1, 0, 0, 0]
    var quesval: List[Float32] = [0.5, 0.5, 0.0, 0.0, 0.0]
    var left: List[Int32] = [1, 3, -1, -1, -1]
    var leaves: List[Float32] = [0.0, 0.0, 4.0, 1.0, 2.0]
    var tscale: List[Float32] = [1.0]
    var bg: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0]
    return _flat_explain(offsets, colid, quesval, left, leaves, tscale, bg, 4, x, 2, 2, 1)


comptime XGB_KNOWN = """{"learner":{"learner_model_param":{"base_score":"0E0","num_class":"0","num_feature":"2"},
"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{
"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"tree_info":[0],"trees":[
{"default_left":[0,0,0,0,0],"left_children":[1,3,-1,-1,-1],"right_children":[2,4,-1,-1,-1],
"split_indices":[0,1,0,0,0],"split_conditions":[5E-1,5E-1,4E0,1E0,2E0],"split_type":[0,0,0,0,0],
"sum_hessian":[4E0,2E0,2E0,1E0,1E0],"tree_param":{"num_nodes":"5"}}]}}},"version":[2,0,3]}"""

comptime LGB_KNOWN = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=regression

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
threshold=0.5 0.5
decision_type=2 2
left_child=1 -2
right_child=-1 -3
leaf_value=4 1 2
leaf_count=2 1 1
internal_count=4 2
is_linear=0
shrinkage=1

end of trees
"""


def test_known_values() raises:
    _known(_known_flat(), "flat forest")
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0]
    var bg: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    var none = List[Float32](length=1, fill=0.0)
    _known(_imported_explain(XGB_KNOWN, none, 0, x, 2, 2, 1), "XGBoost, file covers")
    _known(_imported_explain(XGB_KNOWN, bg, 4, x, 2, 2, 1), "XGBoost, background covers")
    _known(_imported_explain(LGB_KNOWN, none, 0, x, 2, 2, 1), "LightGBM, file covers")


def _walk(offsets: List[Int32], colid: List[Int32], quesval: List[Float32], left: List[Int32], leaves: List[Float32],
          tscale: List[Float32], x: List[Float32], r: Int, d: Int, k: Int, j: Int) -> Float64:
    """The oracle: the forest's output j for row r, one walk per tree (x <= q left), summed in float64."""
    var total = Float64(0.0)
    for t in range(len(offsets) - 1):
        var lo = Int(offsets[t])
        var node = 0
        while Int(left[lo + node]) != -1:
            var l = Int(left[lo + node])
            node = l if x[r * d + Int(colid[lo + node])] <= quesval[lo + node] else l + 1
        total += Float64(tscale[t]) * Float64(leaves[(lo + node) * k + j])
    return total


def test_additivity() raises:
    # tree 0: x0 <= 0.5 ? (x0 <= 0.25 ? A : B) : (x1 <= 0.5 ? C : D)   (x0 repeated on a path: the merge)
    # tree 1: x2 <= 0.5 ? (x1 <= 0.3 ? E : F) : G
    var offsets: List[Int32] = [0, 7, 12]
    var colid: List[Int32] = [0, 0, 1, 0, 0, 0, 0, 2, 1, 0, 0, 0]
    var quesval: List[Float32] = [0.5, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.3, 0.0, 0.0, 0.0]
    var left: List[Int32] = [1, 3, 5, -1, -1, -1, -1, 1, 3, -1, -1, -1]
    var leaves: List[Float32] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 2.0, 0.5, -0.5, 3.0, 0.25, 1.5,
                                 0.0, 0.0, 0.0, 0.0, 0.75, 0.25, -1.0, 2.0, 0.5, -0.5]
    var tscale: List[Float32] = [0.5, 0.5]
    var bg: List[Float32] = [0.1, 0.2, 0.9, 0.3, 0.6, 0.1, 0.7, 0.4, 0.6, 0.9, 0.8, 0.2,
                             0.2, 0.1, 0.4, 0.6, 0.7, 0.8, 0.4, 0.35, 0.3, 0.8, 0.25, 0.7]
    var x: List[Float32] = [0.1, 0.2, 0.9, 0.3, 0.6, 0.1, 0.7, 0.4, 0.6, 0.9, 0.8, 0.2,
                            0.5, 0.5, 0.5, 0.0, 1.0, 0.0, 0.25, 0.3, 0.55, 0.45, 0.05, 0.35]
    var n = 8
    var d = 3
    var k = 2
    var r = _flat_explain(offsets, colid, quesval, left, leaves, tscale, bg, 8, x, n, d, k)
    for row in range(n):
        for j in range(k):
            var total = Float64(r.ev[j])
            for c in range(d):
                var rowsum = Float64(0.0)
                for i in range(d):
                    var v = Float64(r.inter[((row * d + c) * d + i) * k + j])
                    rowsum += v
                    total += v
                    var w = Float64(r.inter[((row * d + i) * d + c) * k + j])
                    require(abs(v - w) <= 1e-5, "symmetry at row " + String(row) + " (" + String(c) + ", "
                            + String(i) + ")")
                _close(r.phi[(row * d + c) * k + j], rowsum, 1e-5,
                       "row " + String(row) + " feature " + String(c) + " output " + String(j)
                       + ": the interaction row sums to the SHAP value")
            var want = _walk(offsets, colid, quesval, left, leaves, tscale, x, row, d, k, j)
            require(abs(total - want) <= 1e-5, "row " + String(row) + " output " + String(j)
                    + ": interactions + expected value = " + String(total) + ", model output " + String(want))


def _margin(text: String, x: List[Float32], n: Int, d: Int, k: Int, t1: Int) raises -> List[Float32]:
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(text, False, IMP_FORMAT_AUTO, Int(meta.unsafe_ptr()))
    var out = List[Float32](length=n * k, fill=-1.0)
    import_predict(h, Int(x.unsafe_ptr()), Int(out.unsafe_ptr()), n, d, IMP_KIND_MARGIN, 0, t1, 0.0, False)
    import_release(h)
    _ = meta^  # import_load wrote the words through its address
    return out^


def _xgb_stumps(base: String, leaves: String, count: Int) -> String:
    var trees = String("")
    var info = String("")
    var parts = leaves.split(",")
    for i in range(count):
        if i > 0:
            trees += ","
            info += ","
        info += "0"
        trees += ("{\"default_left\":[0],\"left_children\":[-1],\"right_children\":[-1],\"split_indices\":[0],"
                  + "\"split_conditions\":[" + String(parts[i]) + "],\"split_type\":[0],\"tree_param\":{\"num_nodes\":\"1\"}}")
    return ("{\"learner\":{\"learner_model_param\":{\"base_score\":\"" + base + "\",\"num_class\":\"0\","
            + "\"num_feature\":\"1\"},\"objective\":{\"name\":\"reg:squarederror\"},\"gradient_booster\":{\"name\":"
            + "\"gbtree\",\"model\":{\"gbtree_model_param\":{\"num_parallel_tree\":\"1\",\"num_trees\":\""
            + String(count) + "\"},\"tree_info\":[" + info + "],\"trees\":[" + trees + "]}}},\"version\":[2,0,3]}")


def _lgb_stumps(values: String, count: Int) -> String:
    var text = String("tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nobjective=regression\n\n")
    var parts = values.split(",")
    for i in range(count):
        text += ("Tree=" + String(i) + "\nnum_leaves=1\nnum_cat=0\nleaf_value=" + String(parts[i])
                 + "\nis_linear=0\nshrinkage=1\n\n")
    return text + "end of trees\n"


def test_xgboost_float32_sequence() raises:
    var x: List[Float32] = [0.0]
    # base 1, then 2^-24 twice: each add ties to even and stays 1 (a double sum would be 1 + 2^-23)
    var m = _margin(_xgb_stumps("1E0", "5.9604645E-8,5.9604645E-8", 2), x, 1, 1, 1, 2)
    require(bitcast[DType.uint32](m[0]) == UInt32(0x3F800000), "XGBoost float32 sequence: " + String(m[0]))
    # trees in order from base 0: (0 + 1) + 2^-24 = 1, then - 1 = 0 (the double sum is 2^-24)
    var m2 = _margin(_xgb_stumps("0E0", "1E0,5.9604645E-8,-1E0", 3), x, 1, 1, 1, 3)
    require(bitcast[DType.uint32](m2[0]) == UInt32(0), "XGBoost tree order: " + String(m2[0]))


def test_lightgbm_double_sum() raises:
    var x: List[Float32] = [0.0]
    # 1 + 2^-30 - 1 in double is 2^-30 (float32 sequential: 0); the float-float pairs keep it
    var m = _margin(_lgb_stumps("1,9.3132257461547852e-10,-1", 3), x, 1, 1, 1, 3)
    require(bitcast[DType.uint32](m[0]) == UInt32(0x30800000), "LightGBM double sum: " + String(m[0]))


def _f32_is(text: String, bits: UInt32) raises:
    var v = imp_decimal_to_f32(text, 0, text.byte_length())
    require(bitcast[DType.uint32](v) == bits, "float32 '" + text + "' read as " + String(v))


def _f64_is(text: String, bits: UInt64) raises:
    var v = imp_decimal_to_f64(text, 0, text.byte_length())
    require(bitcast[DType.uint64](v) == bits, "float64 '" + text + "' read as " + String(v))


def test_decimal_parser() raises:
    # 1 + 2^-24 is the midpoint of 1 and 1 + 2^-23: exactly on it ties to even (1), a hair above rounds up
    _f32_is("1.000000059604644775390625", 0x3F800000)
    _f32_is("1.00000005960464477539062499", 0x3F800000)
    _f32_is("1.00000005960464477539062501", 0x3F800001)
    # the double-rounding trap: 10^-25 above the midpoint is the midpoint in float64 (decimal -> float64 ->
    # float32 would give 1), read directly it is above it
    _f32_is("1.0000000596046447753906251", 0x3F800001)
    _f32_is("0.1", 0x3DCCCCCD)
    _f32_is("5.9604645E-8", 0x33800000)
    _f32_is("3.4028235e38", 0x7F7FFFFF)
    _f32_is("3.5e38", 0x7F800000)
    _f32_is("1.4e-45", 0x00000001)
    _f32_is("7.0e-46", 0x00000000)
    _f32_is("-0", 0x80000000)
    _f32_is("1.17549435e-38", 0x00800000)
    _f64_is("0.1", 0x3FB999999999999A)
    _f64_is("9007199254740993", 0x4340000000000000)
    _f64_is("9007199254740993.0000000001", 0x4340000000000001)
    _f64_is("9.3132257461547852e-10", 0x3E10000000000000)
    _f64_is("2.2250738585072011e-308", 0x000FFFFFFFFFFFFF)
    _f64_is("4.9406564584124654e-324", 0x0000000000000001)
    _f64_is("1e-400", 0x0000000000000000)
    _f64_is("1.7976931348623157e308", 0x7FEFFFFFFFFFFFFF)
    _f64_is("1.7976931348623159e308", 0x7FF0000000000000)


def test_own_layout() raises:
    """Lane api-gaps-tab: `import_shap_contribs` (ImportedTreeModel.predict(pred_contribs / pred_interactions))
    gives the explainer's words in the n x k x (d + 1) [x (d + 1)] layout, the bias cells the expected value and
    the bias row and column of the interactions 0 elsewhere."""
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0]
    var none = List[Float32]()
    var r = _imported_explain(XGB_KNOWN, none, 0, x, 2, 2, 1)
    var lmeta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(XGB_KNOWN, False, IMP_FORMAT_AUTO, Int(lmeta.unsafe_ptr()))
    var ev = List[Float32](length=1, fill=0.0)
    var meta = List[Int32](length=3, fill=0)
    var e = import_shap_prepare(h, 0, 0, 2, Int(ev.unsafe_ptr()), Int(meta.unsafe_ptr()))
    var width = shap_path_width(Int(meta[1]), Int(meta[0]))
    var c = List[Float32](length=2 * 3, fill=-99.0)
    import_shap_contribs(e, Int(x.unsafe_ptr()), Int(c.unsafe_ptr()), 2, Int(meta[0]), width, False)
    var ci = List[Float32](length=2 * 3 * 3, fill=-99.0)
    import_shap_contribs(e, Int(x.unsafe_ptr()), Int(ci.unsafe_ptr()), 2, Int(meta[0]), width, True)
    import_shap_release(e)
    import_release(h)
    # the calls above take addresses: each buffer stays alive past the last call that reads it
    _ = lmeta^
    _ = ev^
    _ = x^
    for row in range(2):  # small-loop: the two rows
        for f in range(2):  # small-loop: the two features
            require(c[row * 3 + f] == r.phi[row * 2 + f], "contribution word " + String(row) + ", " + String(f))
            for i in range(2):  # small-loop: the interaction columns
                require(ci[(row * 3 + f) * 3 + i] == r.inter[(row * 2 + f) * 2 + i],
                        "interaction word " + String(row) + ", " + String(f) + ", " + String(i))
            require(ci[(row * 3 + f) * 3 + 2] == 0.0 and ci[(row * 3 + 2) * 3 + f] == 0.0, "bias row and column 0")
        require(c[row * 3 + 2] == r.ev[0], "the bias column is the expected value")
        require(ci[(row * 3 + 2) * 3 + 2] == r.ev[0], "the bias corner is the expected value")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
