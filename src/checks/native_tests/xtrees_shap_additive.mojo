# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TreeExplainer on a host DART regressor is additive (lane bm-rest-rte, 2026-11-23; ported from
python/mojolearn/tests/test_meta_members_native.py `test_dart_tree_explainer_is_additive`).

The inputs are the original's: X = default_rng(2).random((150, 4), float32), y = X[:, 0] - X[:, 2] in float32
(`fixtures/trees_rte/shap-*`, `tools/py2mojo_native_fixtures_bm_rest_rte.py`). The model is
DARTRegressor(n_estimators=DART_TREES, random_state=0) (the original's 10; check-trim-2, 2026-11-23: the DART fit is
this file's time, and additivity holds for any member count, so 5 rounds, with drops possible from round 1, prove it), fitted by the product's typed RUN through the host images
(`bm_rest_boost_fits.mojo` `dart_fit`). The explainer is what `TreeExplainer(d, data=X[:60])` builds for a DART
model (bindings/trees_explainer_native_door.mojo `_flat` and `_construct`): the members' node words joined into one
flat forest with the members' leaf values as its leaves, the tree coefficients as float32 tree scales, the starting
score as the float32 initial expected value, the cover of the 60 background rows (`shap_prepare` of
xtrees/shap_host.mojo); `shap_values(X[:20])` is `tree_shap_values`. The assertion is the original's: each row's
values summed plus the expected value equal the model's prediction (numpy assert_allclose rtol 1e-5, atol 1e-3).
The 20 explained rows are independent oracle rows across the host cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, fixture_f32, require
from checks.native_tests.bm_rest_boost_fits import publish_host_images, DartSpec, dart_fit, dart_raw, dart_trees
from gbdt.trees_dart_rounds_run import DART_M_OFF_START, DART_M_NODE_START, DART_M_VAL_START
from xtrees.shap import shap_path_width
from xtrees.shap_host import shap_prepare, tree_shap_values
from xtrees.shap_imported import SHAP_IMP_RULE_SOURCE, shap_imp_indep_unit, shap_indep_weights

comptime RTE_DIR = "src/checks/native_tests/fixtures/trees_rte/"
comptime N = 150
comptime D = 4
comptime BACKGROUND = 60
comptime ROWS = 20
comptime DART_TREES = 5


def test_dart_tree_explainer_is_additive() raises:
    publish_host_images()
    var x = fixture_f32(RTE_DIR + "shap-x.f32", N * D)
    var y = fixture_f32(RTE_DIR + "shap-y.f32", N)
    var m = dart_fit(DartSpec(DART_TREES, 0), x, N, D, y, 1, 0)
    var trees = m.trees()
    require(trees == DART_TREES, "DART trees " + String(trees))
    # the fitted members as the DART member exports them (what the public TreeExplainer reads of the model)
    var f = dart_trees(m)
    # `_flat`: each member's node words in tree order, its leaf values as the leaves (k = 1: no spread)
    var offsets = List[Int32](length=trees + 1, fill=Int32(0))
    var total = 0
    for t in range(trees):  # small-loop(the flat forest's offsets, trees-sized)
        total += f.size(t)
        offsets[t + 1] = Int32(total)
    var colid = List[Int32](length=total, fill=Int32(0))
    var quesval = List[Float32](length=total, fill=Float32(0))
    var left = List[Int32](length=total, fill=Int32(0))
    var leaves = List[Float32](length=total, fill=Float32(0))
    var tscale = List[Float32](length=trees, fill=Float32(0))
    for t in range(trees):  # small-loop(oracle staging: one copy of each member's nodes, as `_copy_into`)
        var at = Int(offsets[t])
        var node = f.word(t, DART_M_NODE_START) + Int(f.offsets[f.word(t, DART_M_OFF_START)])
        var val = f.word(t, DART_M_VAL_START)
        for i in range(f.size(t)):  # small-loop(the nodes of one member tree)
            colid[at + i] = f.colid[node + i]
            quesval[at + i] = f.quesval[node + i]
            left[at + i] = f.left[node + i]
            leaves[at + i] = f.values[val + i]
        # `_snapshot(tree_coefs_, "<f4")`: the float64 coefficient as float32
        tscale[t] = Float32(f.coefs[t])
    var model: List[Int] = [Int(offsets.unsafe_ptr()), Int(colid.unsafe_ptr()), Int(quesval.unsafe_ptr()),
                            Int(left.unsafe_ptr()), Int(leaves.unsafe_ptr())]
    var cover = List[Int32](length=total, fill=Int32(0))
    # the initial expected value: `init_score_` as float32; `shap_prepare` adds every tree's share
    var ev = List[Float32](length=1, fill=Float32(f.starts[0]))
    var meta = List[Int32](length=3, fill=Int32(0))
    shap_prepare(model, Int(tscale.unsafe_ptr()), Int(x.unsafe_ptr()), Int(cover.unsafe_ptr()), Int(ev.unsafe_ptr()),
                 Int(meta.unsafe_ptr()), BACKGROUND, D, trees, 1, total)
    var width = shap_path_width(Int(meta[1]), Int(meta[0]))
    require(width > 0, "shap path width")
    var phi = List[Float32](length=ROWS * D, fill=Float32(0))
    tree_shap_values(model, Int(tscale.unsafe_ptr()), Int(cover.unsafe_ptr()), Int(x.unsafe_ptr()),
                     Int(phi.unsafe_ptr()), ROWS, D, trees, 1, total, Int(meta[0]), width)
    var pred = dart_raw(m, x, ROWS)
    var expected = Float64(ev[0])
    var pp = phi.unsafe_ptr()
    var qp = pred.unsafe_ptr()

    def row(r: Int) raises {imm pp, imm qp, imm expected}:
        var got = expected
        for j in range(D):  # small-loop(oracle: the features of one row)
            got += Float64(pp[r * D + j])
        var want = qp[r]
        require(abs(got - want) <= 1e-3 + 1e-5 * abs(want), "row " + String(r) + ": phi sum + expected "
                + String(got) + ", predict " + String(want))

    check_cases("dart_tree_explainer_additive", ROWS, row)
    _ = x^
    _ = y^
    _ = phi^
    _ = pred^
    _ = cover^
    _ = tscale^
    _ = ev^
    _ = meta^
    _ = model^
    _ = offsets^
    _ = colid^
    _ = quesval^
    _ = left^
    _ = leaves^
    _ = f^
    _ = m^


def test_path_of_three_hundred_features() raises:
    """(lane w1089b) A path wider than the 256 the walks were compiled for: one tree that is a chain of 300 splits, split
    i on feature i at 0.5, its left child a leaf of 0 and the last right child a leaf of 900. The row of ones reaches
    that leaf and the background row of zeros the first one, so the rows part at every split and the leaf's value is
    shared by 300 features alike: 900 0! 299! / 300! = 3 each (the width 512, SHAP_PATH_WIDTHS)."""
    comptime F = 300
    comptime W = 512
    require(shap_path_width(F, F) == W, "the width of a path of 300 features")
    var nodes = 2 * F + 1
    var off: List[Int32] = [Int32(0), Int32(nodes)]
    var feat = List[Int32](length=nodes, fill=Int32(-1))
    var thr = List[Float32](length=nodes, fill=Float32(0.5))
    var left = List[Int32](length=nodes, fill=Int32(-1))
    var right = List[Int32](length=nodes, fill=Int32(-1))
    var none = List[Int32](length=nodes, fill=Int32(0))
    var cats = List[UInt32](length=1, fill=UInt32(0))
    var value = List[Float32](length=nodes, fill=Float32(0.0))
    var slot = List[Int32](length=F, fill=Int32(0))
    for i in range(F):  # small-loop(the splits of the one tree)
        feat[2 * i] = Int32(i)
        left[2 * i] = Int32(2 * i + 1)
        right[2 * i] = Int32(2 * i + 2)
        slot[i] = Int32(i)
    value[nodes - 1] = Float32(900.0)
    var scale = List[Float32](length=1, fill=Float32(1.0))
    var x = List[Float32](length=F, fill=Float32(1.0))
    var bg = List[Float32](length=F, fill=Float32(0.0))
    var cells = List[Float32](length=F, fill=Float32(-1.0))
    var meta = List[Int32](length=3, fill=Int32(0))
    var weights = shap_indep_weights(W)
    var ip = none.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    shap_imp_indep_unit[W, SHAP_IMP_RULE_SOURCE](
        0, 1, 1, F, F, F, off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ip, thr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        left.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), right.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        ip, ip, ip, cats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        value.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scale.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        slot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), bg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        cells.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), meta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    require(meta[2] == Int32(0), "the walk refused the path, reason " + String(meta[2]))
    for i in range(F):  # small-loop(the features of the one row)
        require(abs(Float64(cells[i]) - 3.0) <= 1e-5, "feature " + String(i) + ": " + String(cells[i]) + ", not 3")
    _ = off^
    _ = feat^
    _ = thr^
    _ = left^
    _ = right^
    _ = none^
    _ = cats^
    _ = value^
    _ = slot^
    _ = scale^
    _ = x^
    _ = bg^
    _ = weights^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
