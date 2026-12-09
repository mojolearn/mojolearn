# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native checks of lane extras-into-core (formats/single_cell_names.mojo, formats/anndata_plan.mojo): the AnnData /
MuData front-ends' decisions now in core. Every expectation follows from the inputs written here (light fixtures: a
handful of names, a 3 x 4 table, one plan per input form checked member by member), not from a run of the old Python:

  name_positions   names found in order; a mask's set entries; every position; the refusal naming the first unknown
                   name and the first five ({first}, {unknown}); a TEXTS whose separators disagree with its count
  intersect_names  three lists with a duplicate: the common names (pandas' unique intersection), each name's keep
                   flag, the starts and the subset flags; an empty list keeps nothing
  long_frame       every cell of a 3 x 4 table (bins tiled, the row index repeated, the values in C order), float32 in
  anndata_plan     pp.pca's keywords and outputs (the uns 'pca' root reset once); tl.leiden's objective refusals in
                   Scanpy's order; the codes refusals (no column, not categorical); tl.paga's groups default written
                   back; tl.umap's inherited neighbors parameters and graph keyword; MuData's joint refusals

The core verify's lanes for the same functions are core/schema/verify_lanes.d/G16.json."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.labels_score_keys import ScoreLabelKey
from core.native_json_value import (
    JsonDoc, json_parse, json_member, json_count, json_item, json_string_is, json_truthy, json_number_int,
)
from formats.single_cell_names import names_keys, name_positions, intersect_names, long_frame_into, NAMES_F32, NAMES_F64
from formats.anndata_plan import anndata_plan


def _texts(items: List[String]) -> List[UInt8]:
    """A TEXTS value's bytes: the items' UTF-8 bytes joined by chr(31)."""
    var out = List[UInt8]()
    for i in range(len(items)):  # small-loop(a light fixture's names)
        if i:
            out.append(UInt8(31))
        var bytes = items[i].as_bytes()
        for k in range(len(bytes)):  # small-loop(one name's bytes)
            out.append(bytes[k])
    if len(out) == 0:
        out.append(UInt8(0))  # an address to lend; its length says 0
    return out^


def _length(items: List[String]) -> Int:
    var n = 0
    for i in range(len(items)):  # small-loop(a light fixture's names)
        n += items[i].byte_length()
    return n + max(len(items) - 1, 0)


def _keys(items: List[String], bytes: List[UInt8]) raises -> List[ScoreLabelKey]:
    return names_keys(Int(bytes.unsafe_ptr()), _length(items), len(items))


def test_name_positions_names() raises:
    var index: List[String] = [String("a"), String("bb"), String("c")]
    var names: List[String] = [String("c"), String("a"), String("bb")]
    var ib = _texts(index)
    var nb = _texts(names)
    var got = name_positions(_keys(index, ib), _keys(names, nb), True, 0, 0, False, String("unused {first}"))
    require(len(got) == 3 and got[0] == 2 and got[1] == 0 and got[2] == 1, "the names' positions, in their order")
    _ = ib^
    _ = nb^


def test_name_positions_mask_and_every() raises:
    var index: List[String] = [String("g1"), String("g2"), String("g3"), String("g4")]
    var ib = _texts(index)
    var mask: List[UInt8] = [0, 1, 0, 1]
    var none = List[ScoreLabelKey]()
    var got = name_positions(_keys(index, ib), none, False, Int(mask.unsafe_ptr()), 4, True, String(""))
    require(len(got) == 2 and got[0] == 1 and got[1] == 3, "a mask's set entries")
    var every = name_positions(_keys(index, ib), none, False, 0, 0, False, String(""))
    require(len(every) == 4 and every[3] == 3, "every position when neither names nor a mask is given")
    var refused = False
    try:
        _ = name_positions(_keys(index, ib), none, False, Int(mask.unsafe_ptr()), 3, True, String(""))
    except error:
        refused = String(error).find("the mask has 3 entries, the index 4") >= 0
    require(refused, "a mask of another length is refused")
    _ = ib^
    _ = mask^


def test_name_positions_refused() raises:
    var index: List[String] = [String("a"), String("b")]
    var names: List[String] = [String("z"), String("a"), String("y")]
    var ib = _texts(index)
    var nb = _texts(names)
    var words = String("")
    try:
        _ = name_positions(_keys(index, ib), _keys(names, nb), True, 0, 0, False,
                           String("ValueError: first {first}; unknown {unknown}"))
    except error:
        words = String(error)
    require(words.find("first 'z'; unknown ['z', 'y']") >= 0, "the refusal names the first and the unknown names: "
        + words)
    _ = ib^
    _ = nb^


def test_names_keys_count() raises:
    var items: List[String] = [String("a"), String("b")]
    var bytes = _texts(items)
    var refused = False
    try:
        _ = names_keys(Int(bytes.unsafe_ptr()), _length(items), 3)
    except error:
        refused = String(error).find("lent 2 items, its count says 3") >= 0
    require(refused, "a TEXTS value whose separators disagree with its count is refused")
    var one: List[String] = [String("")]
    var empty = _texts(one)
    var keys = names_keys(Int(empty.unsafe_ptr()), 0, 1)
    require(len(keys) == 1 and keys[0].count == 0, "one empty name")
    _ = bytes^
    _ = empty^


def test_intersect_names() raises:
    var names: List[String] = [String("c1"), String("c2"), String("c3"), String("c1"), String("c3"), String("c1"),
                               String("c9"), String("c1"), String("c3"), String("c2")]
    var bytes = _texts(names)
    var counts: List[Int] = [4, 3, 3]
    var got = intersect_names(_keys(names, bytes), counts)
    var want: List[UInt8] = [1, 0, 1, 1, 1, 1, 0, 1, 1, 0]
    for i in range(len(want)):  # small-loop(ten fixture names)
        require(got.keep[i] == want[i], "keep flag of name " + String(i))
    require(got.common == 2, "two distinct common names (c1, c3)")
    require(got.starts[0] == 0 and got.starts[1] == 4 and got.starts[2] == 7 and got.starts[3] == 10, "the starts")
    require(got.subset[0] == 1 and got.subset[1] == 1 and got.subset[2] == 1, "every list loses names")
    var two: List[Int] = [4, 0]
    var short: List[String] = [String("c1"), String("c2"), String("c3"), String("c1")]
    var sb = _texts(short)
    var none = intersect_names(_keys(short, sb), two)
    require(none.common == 0 and none.keep[0] == 0 and none.subset[0] == 1 and none.subset[1] == 0,
            "an empty list leaves nothing common")
    _ = bytes^
    _ = sb^


def test_long_frame() raises:
    var values: List[Float32] = [0.5, 1.5, 2.5, 3.5, 0.25, 0.75, 1.25, 1.75, 4.0, 3.0, 2.0, 1.0]
    var bins: List[Float64] = [0.0, 10.0, 20.0, 30.0]
    var bo = List[Float64](length=12, fill=-1.0)
    var ro = List[Int64](length=12, fill=-1)
    var vo = List[Float64](length=12, fill=-1.0)
    long_frame_into(Int(values.unsafe_ptr()), NAMES_F32, 3, 4, Int(bins.unsafe_ptr()), NAMES_F64,
                    Int(bo.unsafe_ptr()), Int(ro.unsafe_ptr()), Int(vo.unsafe_ptr()))
    for i in range(12):  # small-loop(twelve cells)
        require(bo[i] == bins[i % 4], "the bins tiled, cell " + String(i))
        require(ro[i] == Int64(i // 4), "the row index repeated, cell " + String(i))
        require(vo[i] == Float64(values[i]), "the values in C order, cell " + String(i))
    _ = values^
    _ = bins^


def _plan(function: String, arguments: String, container: String, joint: Bool, mut doc: JsonDoc) raises -> Int:
    var bytes = anndata_plan(function, arguments, container, joint)
    return json_parse(doc, bytes)


def _refusal(function: String, arguments: String, container: String, joint: Bool) -> String:
    try:
        _ = anndata_plan(function, arguments, container, joint)
    except error:
        return String(error)
    return String("")


comptime _EMPTY = "{\"obsm\": [], \"obsp\": {}, \"obs\": {}, \"var\": [], \"layers\": [], \"uns\": {}}"


def test_plan_pca() raises:
    var doc = JsonDoc()
    var plan = _plan(String("pp.pca"), String("{\"n_comps\": 30}"), String(_EMPTY), False, doc)
    require(json_string_is(doc, json_member(doc, plan, "api"), "PCA"), "pp.pca runs PCA")
    require(json_string_is(doc, json_member(doc, plan, "method"), "fit_transform"), "its fit_transform")
    var keywords = json_member(doc, plan, "keywords")
    require(json_number_int(doc, json_member(doc, keywords, "n_components")) == 30, "n_comps to n_components")
    require(json_string_is(doc, json_member(doc, keywords, "svd_solver"), "auto"), "Scanpy's default svd_solver")
    var inputs = json_member(doc, plan, "inputs")
    require(json_count(doc, inputs) == 1, "one input")
    require(json_string_is(doc, json_member(doc, json_item(doc, inputs, 0), "@read"), "matrix"), "X read")
    var outputs = json_member(doc, plan, "outputs")
    require(json_count(doc, outputs) == 5, "five outputs")
    var first = json_item(doc, outputs, 0)
    require(json_string_is(doc, json_member(doc, first, "slot"), "obsm")
            and json_string_is(doc, json_member(doc, first, "key"), "X_pca"), "obsm['X_pca']")
    var variance = json_item(doc, outputs, 2)
    require(json_truthy(doc, json_member(doc, variance, "reset")), "uns 'pca' reset at its first write")
    require(not json_truthy(doc, json_member(doc, json_item(doc, outputs, 3), "reset")), "and only there")
    var params = json_member(doc, json_item(doc, outputs, 4), "pack")
    require(json_string_is(doc, json_member(doc, params, "kind"), "json"), "pca params answered as JSON")


def test_plan_leiden_refusals() raises:
    var words = _refusal(String("tl.leiden"), String("{\"flavor\": \"bad\"}"), String(_EMPTY), False)
    require(words == "ValueError: flavor must be None, 'leidenalg' or 'igraph', got 'bad'", "flavor refused: " + words)
    words = _refusal(String("tl.leiden"), String("{\"flavor\": \"igraph\", \"directed\": true}"), String(_EMPTY), False)
    require(words.find("directed graph") >= 0, "igraph with directed refused: " + words)
    words = _refusal(String("tl.leiden"), String("{}"), String(_EMPTY), False)
    require(words.find("has no 'connectivities' graph") >= 0, "no neighbors graph refused: " + words)


def test_plan_codes_refusals() raises:
    var words = _refusal(String("tl.rank_genes_groups"), String("{\"groupby\": \"cell_type\"}"), String(_EMPTY), False)
    require(words == "ValueError: adata.obs has no column 'cell_type'", "a missing obs column refused: " + words)
    var container = String("{\"obsm\": [], \"obsp\": {}, \"obs\": {\"cell_type\": false}, \"var\": [], \"layers\": [], \"uns\": {}}")
    words = _refusal(String("tl.rank_genes_groups"), String("{\"groupby\": \"cell_type\"}"), container, False)
    require(words.find("must be categorical") >= 0, "a column that is not categorical refused: " + words)


def test_plan_paga_and_umap() raises:
    var doc = JsonDoc()
    var box = String("{\"obsm\": [\"X_pca\"], \"obsp\": {\"connectivities\": true, \"distances\": true}, \"obs\": "
        + "{\"leiden\": true}, \"var\": [], \"layers\": [], \"uns\": {\"neighbors\": {\"params\": {\"n_neighbors\": 12, "
        + "\"metric\": \"cosine\"}}}}")
    var paga = _plan(String("tl.paga"), String("{}"), box, False, doc)
    require(json_string_is(doc, json_member(doc, json_member(doc, paga, "arguments"), "groups"), "leiden"),
            "groups None takes 'leiden' when obs holds it")
    var umap = _plan(String("tl.umap"), String("{\"init_pos\": \"pca\"}"), box, False, doc)
    var keywords = json_member(doc, umap, "keywords")
    require(json_number_int(doc, json_member(doc, keywords, "n_neighbors")) == 12, "n_neighbors inherited")
    require(json_string_is(doc, json_member(doc, keywords, "metric"), "cosine"), "metric inherited")
    var extra = json_member(doc, umap, "extra")
    require(json_string_is(doc, json_member(doc, json_member(doc, extra, "graph"), "key"), "connectivities"),
            "the stored graph laid out")
    var rows = json_item(doc, json_member(doc, umap, "inputs"), 0)
    require(json_string_is(doc, json_member(doc, rows, "key"), "X_pca"), "init_pos 'pca' reads X_pca")


def test_plan_mudata_joint() raises:
    var box = String("{\"obsm\": [], \"obsp\": {}, \"obs\": {}, \"var\": [], \"layers\": [], \"uns\": {}, "
        + "\"modalities\": [\"rna\", \"atac\"]}")
    var words = _refusal(String("pp.pca"), String("{}"), box, True)
    require(words == "ValueError: pp.pca reads a modality's matrix: name the modality with mod= (one of ['rna', 'atac'])",
            "a matrix row refused on the joint slots: " + words)
    words = _refusal(String("tl.leiden"), String("{}"), box, True)
    require(words.find("pp.neighbors(mdata, use_rep=...) or pass adjacency=") >= 0
            and words.find("muon's multiplex tl.leiden") >= 0, "no joint graph refused: " + words)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
