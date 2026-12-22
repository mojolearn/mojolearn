# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane extras-into-core, the single-cell planner (formats/single_cell_plan.mojo): every single-cell front-end's
decisions now in core, one plan per input form checked member by member against Scanpy's and Squidpy's documented
defaults and the table's refusal words (written out here by hand, not taken from a run of the old Python):

  pp.pca's keywords and outputs (the uns 'pca' root reset once); tl.leiden's objective refusals in Scanpy's order; the
  codes refusals (no column, not categorical); tl.paga's groups default written back; tl.umap's inherited neighbors
  parameters and graph keyword; MuData's joint refusals; the same plans under the sce table's vocabulary (reducedDims, colData, logcounts) and words

Split from checks/native_tests/single_cell_names_check.mojo (audit 2026-12-09) so the two files run as two processes
side by side (tools/ops/native_testsuite.sh deals one process per file across the cores). The core verify's lanes
for the same function are identity.extras-anndata-plan.* of core/schema/verify_lanes.d/G23.json."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.native_json_value import JsonDoc, json_parse, json_member, json_count, json_item, json_string_is, json_truthy, json_number_int
from formats.single_cell_plan import single_cell_plan


def _plan(function: String, arguments: String, contents: String, container: String, mut doc: JsonDoc) raises -> Int:
    var bytes = single_cell_plan(function, arguments, contents, container)
    return json_parse(doc, bytes)


def _refusal(function: String, arguments: String, contents: String, container: String) -> String:
    try:
        _ = single_cell_plan(function, arguments, contents, container)
    except error:
        return String(error)
    return String("")


comptime _EMPTY = "{\"obsm\": [], \"obsp\": {}, \"obs\": {}, \"var\": [], \"layers\": [], \"uns\": {}}"


def test_plan_pca() raises:
    var doc = JsonDoc()
    var plan = _plan(String("pp.pca"), String("{\"n_comps\": 30}"), String(_EMPTY), String("anndata"), doc)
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
    var words = _refusal(String("tl.leiden"), String("{\"flavor\": \"bad\"}"), String(_EMPTY), String("anndata"))
    require(words == "ValueError: flavor must be None, 'leidenalg' or 'igraph', got 'bad'", "flavor refused: " + words)
    words = _refusal(String("tl.leiden"), String("{\"flavor\": \"igraph\", \"directed\": true}"), String(_EMPTY), String("anndata"))
    require(words.find("directed graph") >= 0, "igraph with directed refused: " + words)
    words = _refusal(String("tl.leiden"), String("{}"), String(_EMPTY), String("anndata"))
    require(words.find("has no 'connectivities' graph") >= 0, "no neighbors graph refused: " + words)


def test_plan_codes_refusals() raises:
    var words = _refusal(String("tl.rank_genes_groups"), String("{\"groupby\": \"cell_type\"}"), String(_EMPTY), String("anndata"))
    require(words == "ValueError: adata.obs has no column 'cell_type'", "a missing obs column refused: " + words)
    var container = String("{\"obsm\": [], \"obsp\": {}, \"obs\": {\"cell_type\": false}, \"var\": [], \"layers\": [], \"uns\": {}}")
    words = _refusal(String("tl.rank_genes_groups"), String("{\"groupby\": \"cell_type\"}"), container, String("anndata"))
    require(words.find("must be categorical") >= 0, "a column that is not categorical refused: " + words)


def test_plan_paga_and_umap() raises:
    var doc = JsonDoc()
    var box = String("{\"obsm\": [\"X_pca\"], \"obsp\": {\"connectivities\": true, \"distances\": true}, \"obs\": "
        + "{\"leiden\": true}, \"var\": [], \"layers\": [], \"uns\": {\"neighbors\": {\"params\": {\"n_neighbors\": 12, "
        + "\"metric\": \"cosine\"}}}}")
    var paga = _plan(String("tl.paga"), String("{}"), box, String("anndata"), doc)
    require(json_string_is(doc, json_member(doc, json_member(doc, paga, "arguments"), "groups"), "leiden"),
            "groups None takes 'leiden' when obs holds it")
    var umap = _plan(String("tl.umap"), String("{\"init_pos\": \"pca\"}"), box, String("anndata"), doc)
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
    var words = _refusal(String("pp.pca"), String("{}"), box, String("mudata"))
    require(words == "ValueError: pp.pca reads a modality's matrix: name the modality with mod= (one of ['rna', 'atac'])",
            "a matrix row refused on the joint slots: " + words)
    words = _refusal(String("tl.leiden"), String("{}"), box, String("mudata"))
    require(words.find("pp.neighbors(mdata, use_rep=...) or pass adjacency=") >= 0
            and words.find("muon's multiplex tl.leiden") >= 0, "no joint graph refused: " + words)


def test_plan_sce() raises:
    # the same rows under the sce table (core/schema/adapters/single_cell_containers.json): its slot names, its key
    # names, its words; expected values written out from that table
    var doc = JsonDoc()
    var box = String("{\"reducedDims\": [\"PCA\"], \"colPairs\": {\"connectivities\": true}, \"colData\": "
        + "{\"cluster\": false}, \"rowData\": [], \"assays\": [\"counts\", \"logcounts\"], \"metadata\": {}}")
    var pca = _plan(String("pp.pca"), String("{\"n_comps\": 10}"), box, String("sce"), doc)
    var read = json_item(doc, json_member(doc, pca, "inputs"), 0)
    require(json_string_is(doc, json_member(doc, read, "slot"), "assays")
            and json_string_is(doc, json_member(doc, read, "key"), "logcounts"), "the logcounts assay read")
    var first = json_item(doc, json_member(doc, pca, "outputs"), 0)
    require(json_string_is(doc, json_member(doc, first, "slot"), "reducedDims")
            and json_string_is(doc, json_member(doc, first, "key"), "PCA"), "reducedDims 'PCA' written")
    var layered = _plan(String("pp.pca"), String("{\"layer\": \"counts\"}"), box, String("sce"), doc)
    var counts = json_item(doc, json_member(doc, layered, "inputs"), 0)
    require(json_string_is(doc, json_member(doc, counts, "key"), "counts"), "layer= names another assay")
    var umap = _plan(String("tl.umap"), String("{}"), box, String("sce"), doc)
    var rows = json_item(doc, json_member(doc, umap, "inputs"), 0)
    require(json_member(doc, rows, "@read") < 0, "init_pos 'spectral': no rows read when the graph is laid out")
    var extra = json_member(doc, umap, "extra")
    require(json_string_is(doc, json_member(doc, json_member(doc, extra, "graph"), "slot"), "colPairs"),
            "the colPairs graph laid out")
    var words = _refusal(String("tl.rank_genes_groups"), String("{\"groupby\": \"cluster\"}"), box, String("sce"))
    require(words == "ValueError: colData(x)[['cluster']] must be a factor (colData(x)[['cluster']] <- "
            + "factor(colData(x)[['cluster']]))", "the sce words: " + words)
    words = _refusal(String("pp.pca"), String("{}"), box, String("nope"))
    require(words.find("container must be one of 'anndata', 'mudata', 'sce', got 'nope'") >= 0,
            "an unknown container refused: " + words)


def _read_is(doc: JsonDoc, reads: Int, i: Int, slot: String, key: String) -> Bool:
    var pair = json_item(doc, reads, i)
    return json_string_is(doc, json_item(doc, pair, 0), slot) and json_string_is(doc, json_item(doc, pair, 1), key)


def test_plan_reads() raises:
    # lane w657a: the plan's "reads", every element the run reads, once, in the container's slot words (the elements a
    # front-end lends for one step); expected pairs written out from the rows' inputs and packs
    var doc = JsonDoc()
    var pca = _plan(String("pp.pca"), String("{}"), String(_EMPTY), String("anndata"), doc)
    var reads = json_member(doc, pca, "reads")
    require(json_count(doc, reads) == 1 and _read_is(doc, reads, 0, String("X"), String("")), "pp.pca reads X only")
    var box = String("{\"obsm\": [\"X_pca\"], \"obsp\": {\"connectivities\": true, \"distances\": true}, \"obs\": "
        + "{\"leiden\": true, \"batch\": true}, \"var\": [], \"layers\": [\"counts\"], \"uns\": {\"neighbors\": "
        + "{\"params\": {\"n_neighbors\": 12}}}}")
    var umap = _plan(String("tl.umap"), String("{\"init_pos\": \"pca\"}"), box, String("anndata"), doc)
    reads = json_member(doc, umap, "reads")
    require(json_count(doc, reads) == 2, "tl.umap with init_pos 'pca' reads two elements")
    var graph = _read_is(doc, reads, 0, String("obsp"), String("connectivities")) or _read_is(
        doc, reads, 1, String("obsp"), String("connectivities"))
    var rows = _read_is(doc, reads, 0, String("obsm"), String("X_pca")) or _read_is(
        doc, reads, 1, String("obsm"), String("X_pca"))
    require(graph and rows, "the connectivities graph and X_pca, each once")
    var layered = _plan(String("pp.normalize_total"), String("{\"layer\": \"counts\"}"), box, String("anndata"), doc)
    reads = json_member(doc, layered, "reads")
    require(json_count(doc, reads) == 1 and _read_is(doc, reads, 0, String("layers"), String("counts")),
            "layer= reads that layer, not X")
    var ranked = _plan(String("tl.rank_genes_groups"), String("{\"groupby\": \"leiden\"}"), box, String("anndata"), doc)
    reads = json_member(doc, ranked, "reads")
    var groupby = False
    var names = False
    for i in range(json_count(doc, reads)):  # small-loop(the elements the step reads)
        groupby = groupby or _read_is(doc, reads, i, String("obs"), String("leiden"))
        names = names or _read_is(doc, reads, i, String("var"), String(""))
    require(groupby and names, "rank_genes_groups reads its groupby column and the gene names (its frames' layout)")
    var sce = String("{\"reducedDims\": [], \"colPairs\": {}, \"colData\": {}, \"rowData\": [], \"assays\": "
        + "[\"logcounts\"], \"metadata\": {}}")
    var on_sce = _plan(String("pp.pca"), String("{}"), sce, String("sce"), doc)
    reads = json_member(doc, on_sce, "reads")
    require(json_count(doc, reads) == 1 and _read_is(doc, reads, 0, String("assays"), String("logcounts")),
            "an SCE's pp.pca reads the logcounts assay, in the sce table's words")


def test_plan_scvi() raises:
    # lane w657a: tl.scvi exposed (SCVI left docs-site/api_exclude.txt): SCVI.fit_transform on X, batch_key's codes as
    # the batch array, labels absent; obsm['X_scVI'] written (scvi-tools' key)
    var doc = JsonDoc()
    var box = String("{\"obsm\": [], \"obsp\": {}, \"obs\": {\"batch\": true}, \"var\": [], \"layers\": [], \"uns\": {}}")
    var plan = _plan(String("tl.scvi"), String("{\"batch_key\": \"batch\", \"max_epochs\": 2}"), box,
                     String("anndata"), doc)
    require(json_string_is(doc, json_member(doc, plan, "api"), "SCVI"), "tl.scvi runs SCVI")
    require(json_string_is(doc, json_member(doc, plan, "method"), "fit_transform"), "its fit_transform")
    var inputs = json_member(doc, plan, "inputs")
    require(json_count(doc, inputs) == 3, "X, batch and labels")
    require(json_string_is(doc, json_member(doc, json_item(doc, inputs, 1), "@read"), "codes"), "batch_key's codes")
    var first = json_item(doc, json_member(doc, plan, "outputs"), 0)
    require(json_string_is(doc, json_member(doc, first, "slot"), "obsm")
            and json_string_is(doc, json_member(doc, first, "key"), "X_scVI"), "obsm['X_scVI']")
    require(json_number_int(doc, json_member(doc, json_member(doc, plan, "keywords"), "max_epochs")) == 2,
            "max_epochs to SCVI")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
