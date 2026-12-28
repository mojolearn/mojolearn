# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TreeExplainer over GradientBoosting on the host column (lane shap-gbdt-1, 2026-11-29): the model text read
into the imported-model form (xtrees/tree_import.mojo `gbdt_text_load`), then the imported model's TreeSHAP host
runner (xtrees/tree_import_shap_host.mojo, the units the device kernels run too).

Known values (computed by hand, written below). The non-symmetric two-output tree
    x0 > 0.5 ? (x1 > 0.5 ? (4, -0.25) : (2, 0.5)) : (1, -1)     leaf weights 2, 1, 1 (bins 0, 1, 2)
with nan_mode 'Max' (`as_true`: a NaN goes right) and data=None (covers 4, 2, 2, 1, 1 from the weights) has
expected values (2, -0.4375); the row (1, 1) has margins (4, -0.25), SHAP values (1.25, 0.75) for output 0 and
(0.46875, -0.28125) for output 1, and interaction matrices [[1, 0.25], [0.25, 0.5]] and
[[0.5625, -0.09375], [-0.09375, -0.1875]]; the row (NaN, NaN) goes right twice and has the same values.
The oblivious tree of depth 1 `x0 > 0.5 ? 3 : 1` with bias 0.5 and nan_mode 'Min' (`as_false`: NaN left), over
the background rows (0, 0), (1, 0), (1, 0), (NaN, 0), has expected value 0.5 + (2 * 1 + 2 * 3) / 4 = 2.5 and
SHAP value -1 for x0 = 0 and for x0 = NaN, +1 for x0 = 1.
The model's own predict (an oracle written here from gbdt/gbdt_host_predict.mojo: the bin is the count of the
feature's borders x exceeds, a NaN replaced by -inf under as_false and +inf under as_true; an oblivious tree's leaf
is the sum of (bin > b) << level; the cursor starts at Float32(bias) and adds one float32 leaf per tree in tree
order) equals the converted forest's margin bit for bit on a two-tree, two-output oblivious model with a feature
repeated on a path and an unreachable leaf; on it each interaction row sums to its SHAP value and the SHAP values
plus the expected value are the margin. Refusals: a NaN on an `as_is` feature (X and the background, predict's
message), a categorical column that is not a one-hot one, statistics columns the features do not hold, a one-hot
(take_bin) split on a number, unsorted borders.
"""
from std.memory import bitcast
from std.math import inf
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from xtrees.shap import shap_path_width
from xtrees.tree_import import IMP_FORMAT_GBDT, IMP_META_WORDS, IMP_META_COVERS, IMP_META_GROUPS, IMP_META_TREES
from xtrees.tree_import_kinds import IMP_KIND_MARGIN
from xtrees.tree_import_host import import_load, import_predict, import_release
from xtrees.tree_import_shap_host import (
    import_shap_prepare, import_shap_values, import_shap_interactions, import_shap_release_model,
)

comptime TOL = Float64(1e-6)


def _close(got: Float32, want: Float64, tol: Float64, what: String) raises:
    var g = Float64(got)
    require(abs(g - want) <= tol, what + " = " + String(got) + ", want " + String(want))


def _hex(v: UInt64, digits: Int) -> String:
    var table = String("0123456789abcdef")
    var out = String("")
    for i in range(digits):
        var nib = Int((v >> UInt64((digits - 1 - i) * 4)) & UInt64(0xF))
        out += String(table[byte=nib])
    return out^


def _t32(v: Float32) -> String:
    """A model-text float token: the readable half, then the bits."""
    return String(v) + "/" + _hex(UInt64(bitcast[DType.uint32](v)), 8)


def _t64(v: Float64) -> String:
    return String(v) + "/" + _hex(bitcast[DType.uint64](v), 16)


struct _Explained(Movable):
    var ev: List[Float32]
    var phi: List[Float32]
    var inter: List[Float32]

    def __init__(out self, var ev: List[Float32], var phi: List[Float32], var inter: List[Float32]):
        self.ev = ev^
        self.phi = phi^
        self.inter = inter^


def _explain(text: String, bg: List[Float32], nb: Int, x: List[Float32], n: Int, d: Int,
             k: Int) raises -> _Explained:
    """TreeExplainer's host path for a GradientBoosting model (bindings/trees_explainer_native_door.mojo
    `_construct_gbdt`): the text loaded once, the imported prepare, values and interactions, one release."""
    var lmeta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(text, False, IMP_FORMAT_GBDT, Int(lmeta.unsafe_ptr()))
    require(Int(lmeta[IMP_META_GROUPS]) == k, "the converted forest has one group per output")
    if nb == 0:
        require(Int(lmeta[IMP_META_COVERS]) == 1, "a weighted model keeps its covers")
    var ev = List[Float32](length=k, fill=0.0)
    var meta = List[Int32](length=3, fill=0)
    var e = import_shap_prepare(h, Int(bg.unsafe_ptr()) if nb > 0 else 0, nb, d, Int(ev.unsafe_ptr()),
                                Int(meta.unsafe_ptr()))
    var width = shap_path_width(Int(meta[1]), Int(meta[0]))
    require(width > 0, "path width")
    var phi = List[Float32](length=n * d * k, fill=-99.0)
    import_shap_values(e, Int(x.unsafe_ptr()), Int(phi.unsafe_ptr()), n, Int(meta[0]), width)
    var inter = List[Float32](length=n * d * d * k, fill=-99.0)
    import_shap_interactions(e, Int(x.unsafe_ptr()), Int(inter.unsafe_ptr()), n, Int(meta[0]), width)
    # the explainer's release frees its converted forest too
    import_shap_release_model(e)
    var released = False
    try:
        import_release(h)
    except:
        released = True
    require(released, "import_shap_release_model released the converted forest")
    return _Explained(ev^, phi^, inter^)


comptime NS_KNOWN = """# a hand-written GradientBoosting model text (non-symmetric shape, two outputs, leaf weights)
format mojolearn-model 2
features 2 0
trees 1
losses 0
feature 0 folds 2 one_hot 0 type float nan as_true borders 2 0.25/3e800000 0.5/3f000000
feature 1 folds 1 one_hot 0 type float nan as_true borders 1 0.5/3f000000
ntree 0 nodes 2 dim 2 weights 1
node 0 0 0 1 1 2
node 0 1 1 0 1 1
leaf 0 0 1.0/3f800000
leaf 0 1 -1.0/bf800000
leaf 0 2 2.0/40000000
leaf 0 3 0.5/3f000000
leaf 0 4 4.0/40800000
leaf 0 5 -0.25/be800000
weight 0 0 2.0/4000000000000000
weight 0 1 1.0/3ff0000000000000
weight 0 2 1.0/3ff0000000000000
"""

comptime OBL_KNOWN = """format mojolearn-model 2
features 2 0
trees 1
losses 0
bias 0.5/3fe0000000000000
feature 0 folds 1 one_hot 0 type float nan as_false borders 1 0.5/3f000000
feature 1 folds 1 one_hot 0 type float nan as_is borders 1 0.0/00000000
tree 0 depth 1 dim 1 weights 0
split 0 0 0 0
leaf 0 0 1.0/3f800000
leaf 0 1 3.0/40400000
"""


def test_known_values() raises:
    var none = List[Float32](length=1, fill=0.0)
    var nan32 = Float32(0.0) / Float32(0.0)
    var x: List[Float32] = [1.0, 1.0, nan32, nan32]
    var r = _explain(NS_KNOWN, none, 0, x, 2, 2, 2)
    _close(r.ev[0], 2.0, TOL, "non-symmetric expected value 0")
    _close(r.ev[1], -0.4375, TOL, "non-symmetric expected value 1")
    # phi[(row * d + c) * k + j]
    var phi: List[Float64] = [1.25, 0.46875, 0.75, -0.28125]
    var inter: List[Float64] = [1.0, 0.5625, 0.25, -0.09375, 0.25, -0.09375, 0.5, -0.1875]
    for row in range(2):
        for i in range(4):
            _close(r.phi[row * 4 + i], phi[i], TOL, "non-symmetric row " + String(row) + " phi[" + String(i) + "]")
        for i in range(8):
            _close(r.inter[row * 8 + i], inter[i], TOL, "non-symmetric row " + String(row) + " interaction["
                   + String(i) + "]")
    var bg: List[Float32] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, nan32, 0.0]
    var xo: List[Float32] = [0.0, 0.0, nan32, 0.0, 1.0, 0.0]
    var o = _explain(OBL_KNOWN, bg, 4, xo, 3, 2, 1)
    _close(o.ev[0], 2.5, TOL, "oblivious expected value")
    var want: List[Float64] = [-1.0, 0.0, -1.0, 0.0, 1.0, 0.0]
    for i in range(6):
        _close(o.phi[i], want[i], TOL, "oblivious phi[" + String(i) + "]")


# ---- the two-tree, two-output oblivious model of the additivity and exactness checks --
# tree 0: level 0 x0 > border0[1] (0.6), level 1 x1 > border1[0] (0.5)
# tree 1: level 0 x0 > border0[0] (0.3), level 1 x2 > border2[0] (0.2), level 2 x0 > border0[1] (0.6)
#         (x0 twice on every path; leaf indices 0b100 and 0b110 are unreachable: x0 <= 0.3 and x0 > 0.6)

def _model_borders() -> List[List[Float32]]:
    var out = List[List[Float32]]()
    var b0: List[Float32] = [0.3, 0.6]
    var b1: List[Float32] = [0.5]
    var b2: List[Float32] = [0.2]
    out.append(b0^)
    out.append(b1^)
    out.append(b2^)
    return out^


comptime _BIAS = Float64(0.375)


def _model_treat() -> List[String]:
    var out: List[String] = ["as_false", "as_true", "as_is"]
    return out^


def _model_splits(t: Int) -> List[Int]:
    """(feature, bin) pairs per level."""
    if t == 0:
        var a: List[Int] = [0, 1, 1, 0]
        return a^
    var b: List[Int] = [0, 0, 2, 0, 0, 1]
    return b^


def _model_leaves(t: Int) -> List[Float32]:
    """[leaf * 2 + j]."""
    if t == 0:
        var a: List[Float32] = [0.5, -0.25, 1.5, 0.75, -1.0, 2.0, 0.25, -0.5]
        return a^
    var b: List[Float32] = [0.125, 1.0, -0.75, 0.5, 2.5, -1.5, 0.0625, 0.25, 1.75, -0.125, 9.0, 9.0, -2.0, 0.375,
                            0.625, -0.875]
    return b^


def _model_text() -> String:
    var borders = _model_borders()
    var treat = _model_treat()
    var text = String("format mojolearn-model 2\nfeatures 3 0\ntrees 2\nlosses 0\nbias ") + _t64(_BIAS) + "\n"
    for f in range(3):
        text += ("feature " + String(f) + " folds " + String(len(borders[f])) + " one_hot 0 type float nan "
                 + treat[f] + " borders " + String(len(borders[f])))
        for b in range(len(borders[f])):
            text += " " + _t32(borders[f][b])
        text += "\n"
    for t in range(2):
        var sp = _model_splits(t)
        var depth = len(sp) // 2
        text += "tree " + String(t) + " depth " + String(depth) + " dim 2 weights 0\n"
        for l in range(depth):
            text += ("split " + String(t) + " " + String(l) + " " + String(sp[2 * l]) + " " + String(sp[2 * l + 1])
                     + "\n")
        var lv = _model_leaves(t)
        for i in range(len(lv)):
            text += "leaf " + String(t) + " " + String(i) + " " + _t32(lv[i]) + "\n"
    return text^


def _bin(v: Float32, f: Int, borders: List[List[Float32]], treat: List[String]) -> Int:
    """predict's quantizer: NaN substituted (as_false -inf, as_true +inf), then the borders exceeded."""
    var u = v
    if u != u:
        u = -inf[DType.float32]() if treat[f] == "as_false" else inf[DType.float32]()
    var c = 0
    for b in range(len(borders[f])):
        if u > borders[f][b]:
            c += 1
    return c


def _oracle(x: List[Float32], r: Int, d: Int, j: Int) -> Float32:
    """predict's margin of row r, output j: Float32(bias), then each tree's leaf, float32, in tree order."""
    var borders = _model_borders()
    var treat = _model_treat()
    var acc = Float32(_BIAS)
    for t in range(2):
        var sp = _model_splits(t)
        var lv = _model_leaves(t)
        var leaf = 0
        for l in range(len(sp) // 2):
            if _bin(x[r * d + sp[2 * l]], sp[2 * l], borders, treat) > sp[2 * l + 1]:
                leaf += 1 << l
        acc = acc + lv[leaf * 2 + j]
    return acc


def _rows() -> List[Float32]:
    var nan32 = Float32(0.0) / Float32(0.0)
    var x: List[Float32] = [0.1, 0.2, 0.9, 0.3, 0.6, 0.1, 0.7, 0.4, 0.6, 0.6, 0.5, 0.2, 0.31, 0.51, 0.19,
                            nan32, 0.9, 0.0, 0.65, nan32, 0.3, nan32, nan32, 0.25]
    return x^


def test_margin_is_predicts() raises:
    var x = _rows()
    var n = 8
    var d = 3
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(_model_text(), False, IMP_FORMAT_GBDT, Int(meta.unsafe_ptr()))
    require(Int(meta[IMP_META_TREES]) == 4, "two trees of two outputs are four converted trees")
    require(Int(meta[IMP_META_COVERS]) == 0, "a model without leaf weights has no covers")
    var out = List[Float32](length=n * 2, fill=-1.0)
    import_predict(h, Int(x.unsafe_ptr()), Int(out.unsafe_ptr()), n, d, IMP_KIND_MARGIN, 0, 4, 0.0, False)
    import_release(h)
    for r in range(n):
        for j in range(2):
            var want = _oracle(x, r, d, j)
            require(bitcast[DType.uint32](out[r * 2 + j]) == bitcast[DType.uint32](want),
                    "row " + String(r) + " output " + String(j) + ": the converted margin " + String(out[r * 2 + j])
                    + " is not predict's " + String(want))


def test_additivity() raises:
    var x = _rows()
    var n = 8
    var d = 3
    var k = 2
    var bg: List[Float32] = [0.1, 0.2, 0.9, 0.3, 0.6, 0.1, 0.7, 0.4, 0.6, 0.9, 0.8, 0.2,
                             0.2, 0.1, 0.4, 0.6, 0.7, 0.8, 0.4, 0.35, 0.3, 0.8, 0.25, 0.7]
    var r = _explain(_model_text(), bg, 8, x, n, d, k)
    for row in range(n):
        for j in range(k):
            var total = Float64(r.ev[j])
            for c in range(d):
                var rowsum = Float64(0.0)
                for i in range(d):
                    var v = Float64(r.inter[((row * d + c) * d + i) * k + j])
                    rowsum += v
                    var w = Float64(r.inter[((row * d + i) * d + c) * k + j])
                    require(abs(v - w) <= 1e-5, "symmetry at row " + String(row) + " (" + String(c) + ", "
                            + String(i) + ")")
                _close(r.phi[(row * d + c) * k + j], rowsum, 1e-5,
                       "row " + String(row) + " feature " + String(c) + " output " + String(j)
                       + ": the interaction row sums to the SHAP value")
                total += Float64(r.phi[(row * d + c) * k + j])
            var want = Float64(_oracle(x, row, d, j))
            require(abs(total - want) <= 1e-5, "row " + String(row) + " output " + String(j)
                    + ": SHAP values + expected value = " + String(total) + ", predict " + String(want))


def _raises(text: String, needle: String) -> Bool:
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    try:
        var h = import_load(text, False, IMP_FORMAT_GBDT, Int(meta.unsafe_ptr()))
        _ = len(meta)  # import_load wrote the words through its address
        import_release(h)
    except e:
        return String(e).find(needle) >= 0
    return False


def test_refusals() raises:
    # a NaN on the as_is feature 2, in the explained rows and in the background
    var nan32 = Float32(0.0) / Float32(0.0)
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(_model_text(), False, IMP_FORMAT_GBDT, Int(meta.unsafe_ptr()))
    var bg: List[Float32] = [0.1, 0.2, 0.9, 0.3, 0.6, 0.1]
    var ev = List[Float32](length=2, fill=0.0)
    var sm = List[Int32](length=3, fill=0)
    var e = import_shap_prepare(h, Int(bg.unsafe_ptr()), 2, 3, Int(ev.unsafe_ptr()), Int(sm.unsafe_ptr()))
    var width = shap_path_width(Int(sm[1]), Int(sm[0]))
    var x: List[Float32] = [0.1, 0.2, 0.3, 0.4, 0.5, nan32]
    var phi = List[Float32](length=2 * 3 * 2, fill=0.0)
    var refused = False
    try:
        import_shap_values(e, Int(x.unsafe_ptr()), Int(phi.unsafe_ptr()), 2, Int(sm[0]), width)
    except err:
        refused = String(err).find("NaNs in feature number 2") >= 0
    require(refused, "a NaN on an as_is feature is refused, as predict refuses it")
    import_shap_release_model(e)
    var h2 = import_load(_model_text(), False, IMP_FORMAT_GBDT, Int(meta.unsafe_ptr()))
    var bad_bg: List[Float32] = [0.1, 0.2, nan32, 0.3, 0.6, 0.1]
    var refused_bg = False
    try:
        var e2 = import_shap_prepare(h2, Int(bad_bg.unsafe_ptr()), 2, 3, Int(ev.unsafe_ptr()), Int(sm.unsafe_ptr()))
        import_shap_release_model(e2)
    except err:
        refused_bg = String(err).find("NaNs in feature number 2") >= 0
    import_release(h2)
    require(refused_bg, "a background NaN on an as_is feature is refused")
    # the calls above take addresses: each buffer stays alive past the last call that reads it
    _ = meta^
    _ = bg^
    _ = ev^
    _ = sm^
    _ = x^
    _ = phi^
    _ = bad_bg^
    # inconsistent categorical records, unsorted borders
    var base = String(NS_KNOWN)
    require(_raises(base.replace("type float nan as_true borders 1", "type cat nan as_true borders 1"),
                    "categorical"), "a categorical column is refused by name")
    require(_raises(base.replace("losses 0\n", "losses 0\nctr_columns 1\n"), "categorical"),
            "a CTR model is refused by name")
    require(_raises(base.replace("node 0 1 1 0 1 1", "node 0 1 1 0 1 1 split_type take_bin"), "categorical"),
            "a one-hot (take_bin) split is refused by name")
    require(_raises(base.replace("0.25/3e800000 0.5/3f000000", "0.5/3f000000 0.25/3e800000"), "non-decreasing"),
            "unsorted borders are refused")
    require(_raises(base.replace("format mojolearn-model 2", "format mojolearn-model 3"), "version"),
            "another format version is refused")
    require(_raises(base.replace("weight 0 2 1.0/3ff0000000000000\n", "weight 0 2 1.0/3ff0000000000000\nbogus 1\n"),
                    "unknown record"), "an unknown record is refused")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
