# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SAFE INPUT, the saved models (lane w463, 2026-12-17): every reader of a loaded model's own words that this lane
touched, given a small valid input (it still loads), then every damaged case of it (checks/native_tests/damaged_bytes
.mojo `damaged_cases`: truncations, single-byte flips, 0xFF / 0x00 / 0x7F runs) and one hand-made case per gap fixed.
A damaged case ends in an error or an answer, never a crash; a hand-made case asserts the error.

Readers: the GBDT model text (gbdt/models/model_text.mojo `load_model_text`, both tree shapes, the non-symmetric walk
gbdt/models/non_symmetric_tree.mojo `visit_bins`); the IVF and CAGRA index imports (cluster/ann_member_form.mojo
`ann_member_import`); the HDBSCAN imported index words (hdbscan/hdbscan_import_check.mojo); the stored category map
(core/category_map.mojo `category_block_columns`); the SCVI parameter layout (core/scvi_types.mojo `ScviLayout`).
The damaged cases are split over the host cores (`check_cases`, one unit a stride of the cases). Light: a few hundred
small parses."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require as _require
from checks.native_tests.damaged_bytes import damaged_cases
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.category_map import category_block_columns, CategoryKeyPtr, CATEGORY_MAP_VERSION
from core.scvi_types import ScviConfig, ScviLayout
from scvi.scvi_schema import scvi_member_config, scvi_default_words
from gbdt.models.model_text import load_model_text, f32_token, nan_treatment_token
from gbdt.models.non_symmetric_tree import TNonSymmetricTreeStructure
from gbdt.gpu_data.gpu_structures import TTreeNode
from gbdt.data.quantization import NAN_TREATMENT_AS_IS
from cluster.ann_member_form import (
    AnnFitted, ann_member_import, ANN_FITTED_IVF, ANN_BLOCK_CENTERS, ANN_BLOCK_OFFSETS, ANN_BLOCK_INDICES,
    ANN_BLOCK_NORMS, ANN_BLOCK_LIST_DATA, ANN_BLOCK_DATASET, ANN_BLOCK_GRAPH,
)
from cluster.neighbors_ann_query_run import ANN_SEARCH_CAGRA
from hdbscan.hdbscan_import_check import hdbscan_owned_indices_check

comptime _UNITS = 16  # the damaged cases' strides, one unit each across the cores
comptime _CASES = 192  # damaged cases per reader
comptime _I32Ptr = MutPointer[Int32, MutUntrackedOrigin]


def _bytes_of(text: String) -> List[UInt8]:
    var out = List[UInt8]()
    for b in text.as_bytes():
        out.append(b)
    return out^


def _text_of(bytes: List[UInt8]) -> String:
    """Damaged bytes as ASCII text (the high bit dropped), so every case is a String the reader can split."""
    var out = String()
    for b in bytes:
        out += chr(Int(b) & 0x7F)
    return out^


def _refused(ok: Bool, what: String) raises:
    _require(not ok, what + ": the damaged input was accepted")


# ---------------------------------------------------------------- the GBDT model text


def _feature_line() raises -> String:
    return ("feature 0 folds 1 one_hot 0 type float nan " + nan_treatment_token(NAN_TREATMENT_AS_IS)
            + " borders 1 " + f32_token(Float32(0.5)) + "\n")


def _oblivious_text() raises -> String:
    return ("format mojolearn-model 2\nfeatures 1 0\ntrees 1\nlosses 0\n" + _feature_line()
            + "tree 0 depth 1 dim 1 weights 0\nsplit 0 0 0 0\n"
            + "leaf 0 0 " + f32_token(Float32(-1.25)) + "\nleaf 0 1 " + f32_token(Float32(2.5)) + "\n")


def _ns_text() raises -> String:
    return ("format mojolearn-model 2\nfeatures 1 0\ntrees 1\nlosses 0\n" + _feature_line()
            + "ntree 0 nodes 1 dim 1 weights 0\nnode 0 0 0 0 1 1\n"
            + "leaf 0 0 " + f32_token(Float32(-1.25)) + "\nleaf 0 1 " + f32_token(Float32(2.5)) + "\n")


def _parses(text: String) -> Bool:
    try:
        _ = load_model_text(text)
        return True
    except:
        return False


def test_gbdt_text_valid() raises:
    _require(_parses(_oblivious_text()), "the valid oblivious model text no longer loads")
    _require(_parses(_ns_text()), "the valid non-symmetric model text no longer loads")


def _gbdt_damaged(unit: Int) raises:
    var shape = unit % 2
    var base = _oblivious_text() if shape == 0 else _ns_text()
    var cases = damaged_cases(_bytes_of(base), 463 + shape, _CASES)
    var k = unit // 2
    while k < len(cases):  # driver-loop: over this unit's stride of the damaged cases
        _ = _parses(_text_of(cases[k]))  # an error or a model, never a crash
        k += _UNITS // 2


def test_gbdt_text_damaged() raises:
    check_cases("gbdt_text_damaged", _UNITS, _gbdt_damaged)


def _gbdt_gap(unit: Int) raises:
    var ob = _oblivious_text()
    var head = "format mojolearn-model 2\nfeatures 1 0\ntrees 1\nlosses 0\n" + _feature_line()
    var leaf = f32_token(Float32(1.0))
    if unit == 0:  # a tree index below 0 (it indexed the per-tree lists from their end)
        _refused(_parses(ob + "leaf -1 2 " + leaf + "\n"), "a leaf for tree -1")
    elif unit == 1:  # a short record (its fields were read past the end of the field list)
        _refused(_parses(ob + "leaf 0\n"), "a two-field leaf record")
    elif unit == 2:
        _refused(_parses(head + "tree 0 depth 1\n"), "a four-field tree record")
    elif unit == 3:
        _refused(_parses(head + "ntree 0\n"), "a two-field ntree record")
    elif unit == 4:
        _refused(_parses(head + "tree 0 depth 4 dim 1152921504606846976 weights 0\n"),
                 "a dim whose leaf count wraps to zero")
    elif unit == 5:  # the non-symmetric walk pushed a child past the node array
        _refused(_parses(head + "ntree 0 nodes 1 dim 1 weights 0\nnode 0 0 0 0 1 2\nleaf 0 0 " + leaf + "\nleaf 0 1 "
                         + leaf + "\nleaf 0 2 " + leaf + "\n"), "a right subtree past the nodes")
    elif unit == 6:
        _refused(_parses("format mojolearn-model 2\nfeatures 1\n"), "a two-field features record")


def test_gbdt_text_gaps() raises:
    check_cases("gbdt_text_gaps", 7, _gbdt_gap)


def test_ns_walk_bounded() raises:
    """`visit_bins` on hand-made sizes: a right child past the nodes is refused, never read."""
    var st = TNonSymmetricTreeStructure()
    st.nodes.append(TTreeNode(UInt16(0), UInt16(0), UInt32(2), UInt32(2)))
    st.nodes.append(TTreeNode(UInt16(0), UInt16(0), UInt32(1), UInt32(1)))
    st.split_types.append(Int32(1))
    st.split_types.append(Int32(1))
    var ok = True
    try:
        _ = st.visit_bins()
    except:
        ok = False
    _refused(ok, "a right child past the node array")


def test_ns_left_leaves() raises:
    """(w463a) `visit_bins` on a tree whose nodes are all in range but whose root claims 60000 left leaves for a left
    subtree of two: predict's right turn added 60000 to the leaf number and read past the three leaf values."""
    var st = TNonSymmetricTreeStructure()
    st.nodes.append(TTreeNode(UInt16(0), UInt16(0), UInt32(60000), UInt32(1)))
    st.nodes.append(TTreeNode(UInt16(0), UInt16(0), UInt32(1), UInt32(1)))
    st.split_types.append(Int32(1))
    st.split_types.append(Int32(1))
    var ok = True
    try:
        _ = st.visit_bins()
    except:
        ok = False
    _refused(ok, "a left subtree size that is not its leaf count")
    var good = TNonSymmetricTreeStructure()
    good.nodes.append(TTreeNode(UInt16(0), UInt16(0), UInt32(2), UInt32(1)))
    good.nodes.append(TTreeNode(UInt16(0), UInt16(0), UInt32(1), UInt32(1)))
    good.split_types.append(Int32(1))
    good.split_types.append(Int32(1))
    _require(len(good.visit_bins()) == 3, "the valid two-node tree no longer walks its three leaves")


# ---------------------------------------------------------------- the IVF index import


def _ivf_import(offsets: List[Int32], indices: List[Int32]) raises:
    """A 4-row, 2-feature, 2-list IVF-Flat state through the import (every block, then the completion)."""
    var f = AnnFitted()
    var scalars: List[Float64] = [4.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var centers: List[Float32] = [0.0, 0.0, 1.0, 1.0]
    var norms: List[Float32] = [0.0, 2.0]
    var data: List[Float32] = [0.0, 0.0, 0.1, 0.0, 1.0, 1.0, 1.1, 1.0]
    var off = offsets.copy()
    var ids = indices.copy()
    _ = ann_member_import(f, ANN_FITTED_IVF, -1, MemberMatrix(Int(scalars.unsafe_ptr()), 1, 8, MEMBER_F64), False)
    _ = ann_member_import(f, ANN_FITTED_IVF, ANN_BLOCK_CENTERS, MemberMatrix(Int(centers.unsafe_ptr()), 2, 2), False)
    _ = ann_member_import(f, ANN_FITTED_IVF, ANN_BLOCK_OFFSETS,
                          MemberMatrix(Int(off.unsafe_ptr()), 1, len(off), MEMBER_I32), False)
    _ = ann_member_import(f, ANN_FITTED_IVF, ANN_BLOCK_INDICES,
                          MemberMatrix(Int(ids.unsafe_ptr()), 1, len(ids), MEMBER_I32), False)
    _ = ann_member_import(f, ANN_FITTED_IVF, ANN_BLOCK_NORMS, MemberMatrix(Int(norms.unsafe_ptr()), 1, 2), False)
    _ = ann_member_import(f, ANN_FITTED_IVF, ANN_BLOCK_LIST_DATA, MemberMatrix(Int(data.unsafe_ptr()), 4, 2), True)
    _ = len(scalars)
    _ = len(centers)
    _ = len(off)
    _ = len(ids)
    _ = len(norms)
    _ = len(data)


def _ivf_ok(offsets: List[Int32], indices: List[Int32]) -> Bool:
    try:
        _ivf_import(offsets, indices)
        return True
    except:
        return False


def test_ivf_valid() raises:
    var offsets: List[Int32] = [0, 2, 4]
    var indices: List[Int32] = [0, 1, 2, 3]
    _require(_ivf_ok(offsets, indices), "the valid IVF index no longer imports")


def _ivf_words(bytes: List[UInt8], first: Int, count: Int) -> List[Int32]:
    var out = List[Int32]()
    for i in range(count):  # small-loop(a few test words)
        var w = UInt32(0)
        for b in range(4):
            w |= UInt32(bytes[4 * (first + i) + b]) << UInt32(8 * b)
        out.append(Int32(Int(w)) if w < 0x80000000 else Int32(Int(w) - 0x100000000))
    return out^


def _ivf_damaged(unit: Int) raises:
    var image = List[UInt8]()
    var words: List[Int] = [0, 2, 4, 0, 1, 2, 3]
    for w in words:
        for b in range(4):
            image.append(UInt8((w >> (8 * b)) & 0xFF))
    var cases = damaged_cases(image, 4631, _CASES)
    var k = unit
    while k < len(cases):  # driver-loop: over this unit's stride of the damaged cases
        if len(cases[k]) == len(image):  # a shorter image is a size the completion refuses first
            _ = _ivf_ok(_ivf_words(cases[k], 0, 3), _ivf_words(cases[k], 3, 4))
        k += _UNITS


def test_ivf_damaged() raises:
    check_cases("ivf_damaged", _UNITS, _ivf_damaged)


def _ivf_gap(unit: Int) raises:
    var offsets: List[Int32] = [0, 2, 4]
    var indices: List[Int32] = [0, 1, 2, 3]
    if unit == 0:
        offsets[1] = 5  # a list ending past the rows
    elif unit == 1:
        offsets[1] = 3
        offsets[2] = 2  # a list ending before it starts
    elif unit == 2:
        indices[2] = 9  # a row id past the rows (the keep mask is indexed by it)
    else:
        indices[0] = -1
    _refused(_ivf_ok(offsets, indices), "IVF stored lists case " + String(unit))


def test_ivf_gaps() raises:
    check_cases("ivf_gaps", 4, _ivf_gap)


# ---------------------------------------------------------------- the CAGRA graph at import (w463a)
# Every CAGRA search reads dataset rows at the graph's ids with no bound of its own: the ids are proven once, at the
# import (and after the build), cluster/ann_member_form.mojo `_cagra_graph_check`.


def _cagra_ok(graph: List[Int32]) -> Bool:
    """A 3-row, 2-feature, degree-2 CAGRA state through the import (scalars, dataset, then the graph completing)."""
    var f = AnnFitted()
    var scalars: List[Float64] = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]
    var data: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    var g = graph.copy()
    var ok = True
    try:
        _ = ann_member_import(f, ANN_SEARCH_CAGRA, -1, MemberMatrix(Int(scalars.unsafe_ptr()), 1, 8, MEMBER_F64), False)
        _ = ann_member_import(f, ANN_SEARCH_CAGRA, ANN_BLOCK_DATASET, MemberMatrix(Int(data.unsafe_ptr()), 3, 2), False)
        _ = ann_member_import(f, ANN_SEARCH_CAGRA, ANN_BLOCK_GRAPH,
                              MemberMatrix(Int(g.unsafe_ptr()), 3, 2, MEMBER_I32), True)
    except:
        ok = False
    _ = len(scalars)
    _ = len(data)
    _ = len(g)
    return ok


def test_cagra_graph() raises:
    var valid: List[Int32] = [1, 2, 0, 2, 0, 1]
    _require(_cagra_ok(valid), "the valid CAGRA index no longer imports")
    var past: List[Int32] = [1, 2, 0, 3, 0, 1]  # a row id past the dataset (every search read row 3)
    _refused(_cagra_ok(past), "a CAGRA graph id past the rows")
    var negative: List[Int32] = [1, 2, -1, 2, 0, 1]
    _refused(_cagra_ok(negative), "a CAGRA graph id below 0")


# ---------------------------------------------------------------- the HDBSCAN imported index words
# 4 points; clusters 4 (root), 5 and 6; edges 4->5, 4->6, 5->0, 5->1, 6->2, 6->3; selected 5 and 6.


def _hdb_words() -> List[Int32]:
    # labels (4), exemplar_idx (2), selected (2), offsets (3), index_into_children (7), parents (6)
    var w: List[Int32] = [0, 0, 1, 1, 0, 2, 5, 6, 0, 1, 2, 2, 3, 4, 5, -1, 0, 1, 4, 4, 5, 5, 6, 6]
    return w^


def _hdb_ok(words: List[Int32]) -> Bool:
    var p = Int(words.unsafe_ptr())
    try:
        hdbscan_owned_indices_check(p, 4, p + 16, 2, p + 24, 2, p + 32, p + 44, p + 72, 6, 3)
        _ = len(words)
        return True
    except:
        _ = len(words)
        return False


def test_hdbscan_valid() raises:
    _require(_hdb_ok(_hdb_words()), "the valid HDBSCAN index words are refused")


def _hdb_damaged(unit: Int) raises:
    var image = List[UInt8]()
    for w in _hdb_words():
        var u = UInt32(Int(w) & 0xFFFFFFFF)
        for b in range(4):
            image.append(UInt8(Int((u >> UInt32(8 * b)) & 0xFF)))
    var cases = damaged_cases(image, 4632, _CASES)
    var k = unit
    while k < len(cases):  # driver-loop: over this unit's stride of the damaged cases
        if len(cases[k]) == len(image):  # a shorter image is a block size the import refuses first
            _ = _hdb_ok(_ivf_words(cases[k], 0, 24))
        k += _UNITS


def test_hdbscan_damaged() raises:
    check_cases("hdbscan_damaged", _UNITS, _hdb_damaged)


def _hdb_gap(unit: Int) raises:
    var w = _hdb_words()
    if unit == 0:
        w[0] = 2  # a label past the selected clusters
    elif unit == 1:
        w[5] = 4  # an exemplar past the rows
    elif unit == 2:
        w[6] = 3  # a selected cluster below the cluster ids
    elif unit == 3:
        w[9] = 3  # offsets out of order
    elif unit == 4:
        w[16] = 6  # a cluster's edge past the edges
    elif unit == 5:
        w[18] = 9  # a parent outside the clusters
    else:
        w[18] = 6  # cluster 5's parent above it: the climb would never reach the root
    _refused(_hdb_ok(w), "HDBSCAN index words case " + String(unit))


def test_hdbscan_gaps() raises:
    check_cases("hdbscan_gaps", 7, _hdb_gap)


# ---------------------------------------------------------------- the stored category map and the SCVI layout


def _map_ok(words: List[UInt64]) -> Bool:
    try:
        _ = category_block_columns(CategoryKeyPtr(unsafe_from_address=Int(words.unsafe_ptr())), len(words), 1)
        _ = len(words)
        return True
    except:
        _ = len(words)
        return False


def test_category_map() raises:
    var valid: List[UInt64] = [UInt64(CATEGORY_MAP_VERSION), 1, 0, 2, 10, 20]
    _require(_map_ok(valid), "the valid category map is refused")
    # a column count whose 2 + 2 * c wrapped round below the words
    var wrapped: List[UInt64] = [UInt64(CATEGORY_MAP_VERSION), UInt64(1) << 62, 0, 0]
    _refused(_map_ok(wrapped), "a category map count near 2**62")


def test_scvi_layout() raises:
    var small = scvi_member_config(scvi_default_words(), 100, 1, 1)
    _require(ScviLayout(ScviConfig(small[0], small[1])).total > 0, "a 100-gene SCVI layout has no parameters")
    var huge = scvi_member_config(scvi_default_words(), 1 << 62, 1, 1)
    _require(ScviLayout(ScviConfig(huge[0], huge[1])).total == -1,
             "a 2**62-gene SCVI layout's parameter count wrapped instead of reading -1")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
