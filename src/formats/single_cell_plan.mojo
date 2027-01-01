# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SINGLE-CELL PLANNER (lane extras-into-core, 2026-12-09; Andrew: "The [torch] and [anndata] extras: these need to
be put into core"; made container-neutral by its audit, orchestrator section H: logic more than one language's
front-end needs is core). Every decision the single-cell front-ends made themselves (the old
`mojolearn.adapters.anndata` driver `_run`, its `_SOURCES`, rules and packers, `mojolearn.adapters.mudata`'s
`_joint_input`; the R SingleCellExperiment front-end's choices) made ONCE in core, for every container, from the
core's own tables (core/schema/adapters/anndata.json: the Scanpy / Squidpy rows; mudata.json: the joint refusals;
single_cell_containers.json: each container's VOCABULARY), embedded by tools/ops/embed_framework_tables.py as
formats/framework_tables_data.mojo. A front-end in any language names its container ('anndata', 'mudata', 'sce'),
describes it under the container's own slot names, asks for the plan (the C function
`adapters.single_cell.single_cell_plan`), reads the slots the plan names, makes the ONE call the plan names, and writes
each result where the plan says. It decides nothing.

CONTAINER-NEUTRAL. The plan's logic works on ROLES (matrix, matrices, embeddings, feature_embeddings, graphs,
cell_columns, feature_columns, metadata: single_cell_containers.json "note"); the container's table gives the slot
that holds each role (anndata obsm, sce reducedDims), the key names the plan chooses by default ('X_pca' / 'PCA'), the
matrix's key in its slot (an SCE's 'logcounts' assay) and the refusal words its front-end raises. No branch here names
a container's slot: every slot and key the plan reads or writes comes from that table.

THE REQUEST. `function`: a row's name ("pp.pca"). `arguments`: the call's arguments as a JSON object, Scanpy's names
(a parameter left out takes the table's default); a value that is no JSON value (an array, a sparse graph, a random
generator) is the marker {"@object": i, "sparse": bool}, the front-end's i-th object, passed through untouched.
`contents`: the container's description, a JSON object keyed by ITS slot names: the embeddings slot (its keys), the
graphs slot ({key: whether the graph is sparse}), the cell_columns slot ({column: whether it is categorical}), the
feature_columns slot (its column names), the matrices slot (its keys), the metadata slot ({key: the entry's scalar
members and the scalar members of its dict members, or true for any other value}), and "modalities" (a MuData's
modality names). `container`: the container's word (its table: single_cell_containers.json "containers"). The core
makes this description itself from its native container (lane w630, task L7: formats/single_cell_data.mojo
`scd_describe`, the C method SingleCellData.describe(container, modalities) in every language), so no front-end has
to write it; L9's entry `adapters.single_cell.run(function, arguments, container)` reads it from the container it is
given (until then the Python and R front-ends pass their own, the same words).

THE PLAN (a JSON object): "api" and "method" (the public name and its method; null: a function), "keywords" (the
estimator's or function's keywords), "inputs" (the positional inputs), "extra" (keywords of the method call),
"outputs" ([{"slot", "key", "path", "reset", "pack"}]: `slot` the container's slot; `key` null: the slot itself is
written; `path` (the metadata role) the nested keys, its first part reset when `reset`), "arguments" (the call's
arguments after the plan's write-backs), "input_names" / "array_keywords" (the row's words the run needs), and
"reads" (lane w657a): [[slot, key], ...], every element of the container the run reads, once, in the container's own
slot words (key '' the slot's own value, X; in the feature columns' slot, the feature names), so a front-end that
wraps a language object onto a SingleCellData for one step lends exactly those (Python's AnnData, R's
SingleCellExperiment: adapters.single_cell.run's `contents`). A value in keywords, inputs, extra or a "json" pack is a JSON value, an
@object marker, or a READ the front-end makes of its container (`slot` always the container's slot name):
  {"@read": "matrix", "slot", "key"}          the slot itself (key null) or slot[key]
  {"@read": "rep", "slot", "key", "columns"}  as matrix, its first `columns` columns when given (a view)
  {"@read": "embedding", "slot", "key"} / {"@read": "graph", "slot", "key"}
  {"@read": "structure", "graph"}             the graph's (indptr, indices, n_cells): every edge weighs 1
  {"@read": "codes", "slot", "key"}           the int codes of a categorical cell column (its categories / levels)
  {"@read": "columns", "slot", "keys"}        the cell columns as one (n_cells, n_keys) array
  {"@read": "positions", "in", "names", "mask", "one", "text"}
                                              the core's `name_positions` over the feature names ("in": "features":
                                              positions, in the caller's index base, as spatial_autocorr's genes take
                                              them) or the core's `category_codes` over a cell column's categories
                                              ({"categories": column, "slot"}: codes, values from 0 in every language,
                                              as rank_genes_groups' groups and reference take them); `mask` null
                                              or {"slot", "key"}, a feature column of 0 / 1 entries; `one`: the one
                                              position as an int
A pack is {"kind": "json", "value"} (an answer the arguments alone give: args, params, const, key, args1, spatial_meta,
the rank_genes params) or the result-dependent kinds the front-end wraps as its framework's containers ("result",
"attr", "attr?", "attr_T", "mask", "label_values", "labels", "csr_item", "csr_result", "csr_attr", "csr_result_item",
"result_item", "result_item?", "dict_result", "attrs", "rank_genes", "ripley_frames", "autocorr_frame"; rank_genes and ripley_frames
carry the cell_columns slot they read the categories from, autocorr_frame the frame's "columns" in order).

ORDER (the old driver's): the joint refusals (a container whose table says joint), then each parameter in the row's
order (a default for a value left out, the value inherited from pp.neighbors' recorded params when null, then the
row's rule), the fixed keywords first; then the input form (its refusals); then the outputs. Each metadata path's first
part is reset once per call.

CARE: once per public call: the tables parsed once (about 25 KB), a few dozen members read; nothing here runs per row
of the data. Serial by nature: one small JSON document in and one out. No state."""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse,
    json_member, json_kind, json_count, json_item, json_string, json_string_is, json_truthy, json_add_null,
    json_add_bool, json_add_number, json_add_string, json_add_array, json_add_object, json_push, json_put, json_write,
)
from core.py_str_repr import py_str_repr
from formats.framework_tables_data import ANNDATA_TABLE_JSON, MUDATA_TABLE_JSON, CONTAINERS_TABLE_JSON


def _bytes_of(text: String) -> List[UInt8]:
    var view = text.as_bytes()
    var out = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(one text's bytes, once per call)
        out.append(view[i])
    return out^


def _null(doc: JsonDoc, node: Int) -> Bool:
    """Absent or null (Python's None)."""
    return node < 0 or json_kind(doc, node) == JSON_NULL


def _is_text(doc: JsonDoc, node: Int) -> Bool:
    return node >= 0 and json_kind(doc, node) == JSON_STRING


def _at(doc: JsonDoc, node: Int, name: String) -> Int:
    return json_member(doc, node, name)


def _word(doc: JsonDoc, node: Int, name: String) -> String:
    """A text member of a table object (the table's own words)."""
    return json_string(doc, json_member(doc, node, name))


def _number_text(token: String) -> String:
    """Python's str of a number given by its JSON token (the non-finite tokens as Python prints them)."""
    if token == "Infinity":
        return String("inf")
    if token == "-Infinity":
        return String("-inf")
    if token == "NaN":
        return String("nan")
    return token.copy()


def _repr(doc: JsonDoc, node: Int) -> String:
    """Python's repr of a JSON value (an @object marker as an object's placeholder)."""
    var kind = json_kind(doc, node)
    if kind == JSON_NULL:
        return String("None")
    if kind == JSON_TRUE:
        return String("True")
    if kind == JSON_FALSE:
        return String("False")
    if kind == JSON_NUMBER:
        return _number_text(doc.text[node])
    if kind == JSON_STRING:
        return py_str_repr(doc.text[node])
    var count = json_count(doc, node)
    if kind == JSON_ARRAY:
        var out = String("[")
        for i in range(count):  # small-loop(the items of one argument)
            if i:
                out += ", "
            out += _repr(doc, json_item(doc, node, i))
        return out + "]"
    if json_member(doc, node, "@object") >= 0:
        return String("<object>")
    var members = String("{")
    for i in range(count):  # small-loop(the members of one argument)
        if i:
            members += ", "
        members += py_str_repr(doc.names[node][i]) + ": " + _repr(doc, doc.kids[node][i])
    return members + "}"


def _str(doc: JsonDoc, node: Int) -> String:
    """Python's str of a JSON value: a text as it is, anything else its repr."""
    if _is_text(doc, node):
        return doc.text[node].copy()
    return _repr(doc, node)


def _has(doc: JsonDoc, holder: Int, name: String) -> Bool:
    """`name in holder`: a member of an object, or an item of a list of texts (the container's key lists)."""
    var kind = json_kind(doc, holder)
    if kind == JSON_OBJECT:
        return json_member(doc, holder, name) >= 0
    if kind == JSON_ARRAY:
        for i in range(json_count(doc, holder)):  # small-loop(the keys of one container slot)
            if json_string_is(doc, json_item(doc, holder, i), name):
                return True
    return False


def _value_or_null(mut doc: JsonDoc, node: Int) -> Int:
    if node < 0:
        return json_add_null(doc)
    return node


def _arg(mut doc: JsonDoc, args: Int, name: String) -> Int:
    """The call's argument `name` (a null node when the call has none)."""
    var found = json_member(doc, args, name)
    return _value_or_null(doc, found)


def _put_arg(mut doc: JsonDoc, target: Int, member: String, args: Int, name: String):
    """target[member] = the call's argument `name` (null when the call has none)."""
    var value = _arg(doc, args, name)
    json_put(doc, target, member, value)


# ------------------------------------------------------------------------------------------------ the vocabulary


def _slot(doc: JsonDoc, cx: Int, role: String) -> String:
    """The container's slot that holds `role` (its table's "slots")."""
    return json_string(doc, json_member(doc, json_member(doc, cx, "slots"), role))


def _held(doc: JsonDoc, box: Int, cx: Int, role: String) -> Int:
    """The container description's entry for `role` (keyed by the container's slot name), or -1."""
    var name = _slot(doc, cx, role)
    return json_member(doc, box, name)


def _ck(doc: JsonDoc, cx: Int, key: String) -> String:
    """The container's own name for a key the plan chooses or a row writes (its table's "keys"; else the key)."""
    var mapped = json_member(doc, json_member(doc, cx, "keys"), key)
    if _is_text(doc, mapped):
        return json_string(doc, mapped)
    return key.copy()


def _add_slot(mut doc: JsonDoc, cx: Int, role: String) -> Int:
    """A text node of the container's slot for `role` (its name held in a local before `doc` is lent mutably)."""
    var name = _slot(doc, cx, role)
    return json_add_string(doc, name)


def _words(doc: JsonDoc, table: Int, cx: Int, section: String, group: String) -> Int:
    """The refusal words of `section` / `group` ("reads", "rules", "sources"): the container's own when its table
    gives them, else the rows table's (Scanpy's words)."""
    var own = json_member(doc, json_member(doc, cx, section), group)
    if own >= 0:
        return own
    return _at(doc, _at(doc, table, section), group)


def _read(mut doc: JsonDoc, kind: String) -> Int:
    """A READ of the front-end's container (module note)."""
    var node = json_add_object(doc)
    var word = json_add_string(doc, kind)
    json_put(doc, node, "@read", word)
    return node


def _read_slot(mut doc: JsonDoc, kind: String, slot: String, key: Int) -> Int:
    """A READ of slot[key] (key a node: null reads the slot itself)."""
    var node = _read(doc, kind)
    var named = json_add_string(doc, slot)
    json_put(doc, node, "slot", named)
    json_put(doc, node, "key", key)
    return node


def _read_role(mut doc: JsonDoc, kind: String, cx: Int, role: String, key: Int) -> Int:
    var slot = _slot(doc, cx, role)
    return _read_slot(doc, kind, slot, key)


def _read_role_text(mut doc: JsonDoc, kind: String, cx: Int, role: String, key: String) -> Int:
    var value = json_add_string(doc, key)
    return _read_role(doc, kind, cx, role, value)


def _matrix_place(mut doc: JsonDoc, cx: Int, args: Int, mut slot: String) -> Int:
    """The matrix the call reads and writes back: (slot, key node). layer None: the matrix role (its slot itself, or
    its table's matrix_key in it); else the matrices role's slot[layer]."""
    var layer = json_member(doc, args, "layer")
    if _null(doc, layer):
        slot = _slot(doc, cx, "matrix")
        var key = json_member(doc, cx, "matrix_key")
        return _value_or_null(doc, key)
    slot = _slot(doc, cx, "matrices")
    return layer


# ------------------------------------------------------------------------------------------------ the table's reads


def _neighbors_meta(doc: JsonDoc, cx: Int, args: Int, box: Int) -> Int:
    """The old `_neighbors_meta`: metadata[neighbors_key or 'neighbors'] when the container describes it as a dict;
    -1."""
    var key = _ck(doc, cx, String("neighbors"))
    var given = json_member(doc, args, "neighbors_key")
    if _is_text(doc, given) and json_truthy(doc, given):
        key = json_string(doc, given)
    var meta = json_member(doc, _held(doc, box, cx, String("metadata")), key)
    if json_kind(doc, meta) != JSON_OBJECT:
        return -1
    return meta


def _meta_key(doc: JsonDoc, cx: Int, meta: Int, name: String, default: String) -> String:
    """`meta.get(name, default)` for a key name (the default in the container's own name)."""
    var found = json_member(doc, meta, name)
    if _is_text(doc, found):
        return json_string(doc, found)
    return _ck(doc, cx, default)


def _matrix(mut doc: JsonDoc, cx: Int, args: Int) -> Int:
    """The old `_matrix`: the matrix, or the matrices slot's [layer]."""
    var slot = String("")
    var key = _matrix_place(doc, cx, args, slot)
    return _read_slot(doc, "matrix", slot, key)


def _representation(mut doc: JsonDoc, cx: Int, args: Int, box: Int) -> Int:
    """The old `_representation`: use_rep None reads the PCA embedding when the container holds it, else the matrix
    ('X'); n_pcs columns."""
    var key = json_member(doc, args, "use_rep")
    if _null(doc, key):
        var pca = _ck(doc, cx, String("X_pca"))
        var chosen = pca.copy() if _has(doc, _held(doc, box, cx, String("embeddings")), pca) else String("X")
        key = json_add_string(doc, chosen)
    var node = -1
    if json_string_is(doc, key, "X"):
        var slot = String("")
        var no_layer = json_add_object(doc)  # 'X': the matrix role itself (no layer)
        var place = _matrix_place(doc, cx, no_layer, slot)
        node = _read_slot(doc, "rep", slot, place)
    else:
        node = _read_role(doc, "rep", cx, String("embeddings"), key)
    var columns = _arg(doc, args, "n_pcs")
    json_put(doc, node, "columns", columns)
    return node


def _graph_sparse(doc: JsonDoc, cx: Int, box: Int, key: String) -> Bool:
    return json_truthy(doc, json_member(doc, _held(doc, box, cx, String("graphs")), key))


def _graph(mut doc: JsonDoc, table: Int, cx: Int, args: Int, box: Int) raises -> Int:
    """The old `_graph`: adjacency, else graphs[obsp], else the neighbors graph; use_weights False: its structure."""
    var words = _words(doc, table, cx, String("reads"), String("graph"))
    var graph = json_member(doc, args, "adjacency")
    var sparse = False
    if not _null(doc, graph):
        sparse = json_truthy(doc, json_member(doc, graph, "sparse"))
    else:
        var named = json_member(doc, args, "obsp")
        if not _null(doc, named):
            graph = _read_role(doc, "graph", cx, String("graphs"), named)
            sparse = _graph_sparse(doc, cx, box, _str(doc, named))
        else:
            var meta = _neighbors_meta(doc, cx, args, box)
            var key = _meta_key(doc, cx, meta, String("connectivities_key"), String("connectivities"))
            if not _has(doc, _held(doc, box, cx, String("graphs")), key):
                raise Error(_word(doc, words, "missing_text").replace("{key!r}", py_str_repr(key)))
            graph = _read_role_text(doc, "graph", cx, String("graphs"), key)
            sparse = _graph_sparse(doc, cx, box, key)
    var weights = json_member(doc, args, "use_weights")
    if weights < 0 or json_truthy(doc, weights):
        return graph
    if not sparse:
        raise Error(_word(doc, words, "dense_unweighted_text"))
    var node = _read(doc, "structure")
    json_put(doc, node, "graph", graph)
    return node


def _knn(mut doc: JsonDoc, table: Int, cx: Int, args: Int, box: Int) raises -> Int:
    """The old `_knn`: the neighbors' distances graph."""
    var meta = _neighbors_meta(doc, cx, args, box)
    var key = _meta_key(doc, cx, meta, String("distances_key"), String("distances"))
    if not _has(doc, _held(doc, box, cx, String("graphs")), key):
        var words = _words(doc, table, cx, String("reads"), String("knn"))
        raise Error(_word(doc, words, "missing_text").replace("{key!r}", py_str_repr(key)))
    return _read_role_text(doc, "graph", cx, String("graphs"), key)


def _codes(mut doc: JsonDoc, table: Int, cx: Int, box: Int, key: Int) raises -> Int:
    """The old `_codes`: the codes of a categorical cell column, refused when none is named, absent or not
    categorical."""
    var words = _words(doc, table, cx, String("reads"), String("codes"))
    if _null(doc, key):
        raise Error(_word(doc, words, "none_text"))
    var shown = _repr(doc, key)
    var flag = json_member(doc, _held(doc, box, cx, String("cell_columns")), _str(doc, key))
    if flag < 0:
        raise Error(_word(doc, words, "missing_text").replace("{key!r}", shown))
    if not json_truthy(doc, flag):
        raise Error(_word(doc, words, "not_categorical_text").replace("{key!r}", shown))
    return _read_role(doc, "codes", cx, String("cell_columns"), key)


def _batches(mut doc: JsonDoc, table: Int, cx: Int, box: Int, key: Int) raises -> Int:
    """The old `_batches`: one key's codes, or one code array per key of a list (Harmony's covariates)."""
    if json_kind(doc, key) != JSON_ARRAY:
        return _codes(doc, table, cx, box, key)
    var out = json_add_array(doc)
    for i in range(json_count(doc, key)):  # small-loop(the named cell columns)
        var item = json_item(doc, key, i)
        var one = _codes(doc, table, cx, box, item)
        json_push(doc, out, one)
    return out


def _covariates(mut doc: JsonDoc, table: Int, cx: Int, keys: Int) raises -> Int:
    """The old `_covariates`: the numeric cell columns named (a str is one key)."""
    if _null(doc, keys):
        raise Error(_word(doc, _words(doc, table, cx, String("reads"), String("covariates")), "none_text"))
    var listed = keys
    if json_kind(doc, keys) != JSON_ARRAY:
        listed = json_add_array(doc)
        json_push(doc, listed, keys)
    var node = _read(doc, "columns")
    var slot = _add_slot(doc, cx, String("cell_columns"))
    json_put(doc, node, "slot", slot)
    json_put(doc, node, "keys", listed)
    return node


def _positions(mut doc: JsonDoc, where: Int, names: Int, mask: Int, one: Bool, text: String) -> Int:
    """A positions READ (module note): the core's name_positions, made by the front-end."""
    var node = _read(doc, "positions")
    json_put(doc, node, "in", where)
    json_put(doc, node, "names", names)
    json_put(doc, node, "mask", mask)
    var single = json_add_bool(doc, one)
    json_put(doc, node, "one", single)
    var words = json_add_string(doc, text)
    json_put(doc, node, "text", words)
    return node


def _category_positions(mut doc: JsonDoc, table: Int, cx: Int, args: Int, names: Int, one: Bool) -> Int:
    """Category names of the groupby cell column as their codes (the old `_reference_code` / `_groups_codes`),
    refused in the reference rule's words, the first unknown name standing for {value!r}. The front-end answers this
    read with `category_codes` (its "in" is an object, never "features"): codes are values, never shifted by an index
    base, where name_positions' answer is positions in the caller's base (2026-12-16)."""
    var groupby = _arg(doc, args, "groupby")
    var text = _word(doc, _words(doc, table, cx, String("rules"), String("reference_code")), "text").replace(
        "{groupby!r}", _repr(doc, groupby)).replace("{value!r}", "{first}")
    var where = json_add_object(doc)
    json_put(doc, where, "categories", groupby)
    var slot = _add_slot(doc, cx, String("cell_columns"))
    json_put(doc, where, "slot", slot)
    var none = json_add_null(doc)
    return _positions(doc, where, names, none, one, text)


# ------------------------------------------------------------------------------------------------ the rules


def _objective_function(mut doc: JsonDoc, table: Int, cx: Int, args: Int, value: Int) raises -> Int:
    """The old `_objective_function` (tl.leiden; scanpy tools/_leiden.py:218-228): its refusals in order, then the
    objective, or the partition_type given."""
    var refusals = _at(doc, _words(doc, table, cx, String("rules"), String("objective_function")), "refusals")
    var flavor = json_member(doc, args, "flavor")
    var igraph = json_string_is(doc, flavor, "igraph")
    if not (_null(doc, flavor) or json_string_is(doc, flavor, "leidenalg") or igraph):
        raise Error(_word(doc, json_item(doc, refusals, 0), "text").replace("{flavor!r}", _repr(doc, flavor)))
    var partition = json_member(doc, args, "partition_type")
    if igraph and not _null(doc, partition):
        raise Error(_word(doc, json_item(doc, refusals, 1), "text"))
    if igraph and json_truthy(doc, json_member(doc, args, "directed")):
        raise Error(_word(doc, json_item(doc, refusals, 2), "text"))
    if not _null(doc, json_member(doc, args, "restrict_to")):
        raise Error(_word(doc, json_item(doc, refusals, 3), "text"))
    if _null(doc, partition):
        return value
    if not json_string_is(doc, value, "modularity"):
        raise Error(_word(doc, json_item(doc, refusals, 4), "text"))
    return partition


def _rule(mut doc: JsonDoc, table: Int, cx: Int, rule: String, args: Int, box: Int, value: Int) raises -> Int:
    """A row's rule applied to a non-null value (the table's `rules`)."""
    if rule == "reference_code":
        if json_string_is(doc, value, "rest"):
            return value
        var names = json_add_array(doc)
        json_push(doc, names, value)
        return _category_positions(doc, table, cx, args, names, True)
    if rule == "groups_codes":
        if json_string_is(doc, value, "all"):
            return value
        var names = value
        if json_kind(doc, value) != JSON_ARRAY:
            names = json_add_array(doc)
            json_push(doc, names, value)
        return _category_positions(doc, table, cx, args, names, False)
    if rule == "library_codes":
        return _codes(doc, table, cx, box, value)
    if rule == "objective_function":
        return _objective_function(doc, table, cx, args, value)
    if rule == "init_pos":
        if _is_text(doc, value):
            var key = json_string(doc, value)
            if _has(doc, _held(doc, box, cx, String("embeddings")), key):
                return _read_role(doc, "embedding", cx, String("embeddings"), value)
        return value
    raise Error("RuntimeError: single_cell_plan: the table names a rule the core does not know: " + rule)


# ------------------------------------------------------------------------------------------------ the input forms


def _source(mut doc: JsonDoc, table: Int, cx: Int, row: Int, args: Int, box: Int, inputs: Int, extra: Int) raises:
    """The positional inputs (and the keywords of the call) of the row's input form (the table's `sources`)."""
    var source = _word(doc, row, "source")
    if source == "X":
        var m = _matrix(doc, cx, args)
        json_push(doc, inputs, m)
        return
    if source == "rep":
        var r = _representation(doc, cx, args, box)
        json_push(doc, inputs, r)
        return
    if source == "graph":
        var g = _graph(doc, table, cx, args, box)
        json_push(doc, inputs, g)
        return
    if source == "knn":
        var k = _knn(doc, table, cx, args, box)
        json_push(doc, inputs, k)
        return
    if source == "knn+groups":
        var k = _knn(doc, table, cx, args, box)
        json_push(doc, inputs, k)
        var words = _at(doc, _words(doc, table, cx, String("sources"), String("knn+groups")), "paga_groups")
        if json_truthy(doc, json_member(doc, args, "use_rna_velocity")):
            raise Error(_word(doc, json_item(doc, _at(doc, words, "refusals"), 0), "text"))
        if _null(doc, json_member(doc, args, "groups")):
            var leiden = _ck(doc, cx, String("leiden"))
            var louvain = _ck(doc, cx, String("louvain"))
            var cells = _held(doc, box, cx, String("cell_columns"))
            var chosen = leiden.copy() if _has(doc, cells, leiden) else louvain.copy()
            var named = json_add_string(doc, chosen)
            json_put(doc, args, "groups", named)  # written back, as the old driver did (metadata 'paga/groups')
        var groups = json_member(doc, args, "groups")
        var c = _codes(doc, table, cx, box, groups)
        json_push(doc, inputs, c)
        return
    if source == "X+groups":
        var m = _matrix(doc, cx, args)
        json_push(doc, inputs, m)
        var groupby = _arg(doc, args, "groupby")
        var c = _codes(doc, table, cx, box, groupby)
        json_push(doc, inputs, c)
        return
    if source == "X+batch":
        var m = _matrix(doc, cx, args)
        json_push(doc, inputs, m)
        var batch = json_member(doc, args, "batch_key")
        if not _null(doc, batch):
            var c = _codes(doc, table, cx, box, batch)
            json_push(doc, inputs, c)
        return
    if source == "X+covariates":
        var m = _matrix(doc, cx, args)
        json_push(doc, inputs, m)
        var keys = _arg(doc, args, "keys")
        var c = _covariates(doc, table, cx, keys)
        json_push(doc, inputs, c)
        return
    if source == "X+batch+labels":
        var m = _matrix(doc, cx, args)
        json_push(doc, inputs, m)
        var names: List[String] = [String("batch_key"), String("labels_key")]
        for i in range(2):  # small-loop(the two optional cell columns)
            var key = json_member(doc, args, names[i])
            var item = json_add_null(doc)
            if not _null(doc, key):
                item = _codes(doc, table, cx, box, key)
            json_push(doc, inputs, item)
        return
    if source == "rep+batch":
        var basis_key = _arg(doc, args, "basis")
        var basis = _read_role(doc, "embedding", cx, String("embeddings"), basis_key)
        json_push(doc, inputs, basis)
        var batch_keys = _arg(doc, args, "key")
        var b = _batches(doc, table, cx, box, batch_keys)
        json_push(doc, inputs, b)
        return
    if source == "clusters+spatial_graph":
        var cluster_key = _arg(doc, args, "cluster_key")
        var c = _codes(doc, table, cx, box, cluster_key)
        json_push(doc, inputs, c)
        var key = json_member(doc, args, "connectivity_key")
        var name = _ck(doc, cx, String("spatial_connectivities"))
        if json_truthy(doc, key):
            name = _str(doc, key)
        var g = _read_role_text(doc, "graph", cx, String("graphs"), name)
        json_push(doc, inputs, g)
        return
    if source == "spatial+clusters":
        var spatial_key = _arg(doc, args, "spatial_key")
        var s = _read_role(doc, "embedding", cx, String("embeddings"), spatial_key)
        json_push(doc, inputs, s)
        var cluster_key = _arg(doc, args, "cluster_key")
        var c = _codes(doc, table, cx, box, cluster_key)
        json_push(doc, inputs, c)
        return
    if source == "umap":
        # the old `_umap_inputs`: Scanpy's tl.umap lays out the stored graph
        var meta = _neighbors_meta(doc, cx, args, box)
        var key = _meta_key(doc, cx, meta, String("connectivities_key"), String("connectivities"))
        if not _has(doc, _held(doc, box, cx, String("graphs")), key):
            var r = _representation(doc, cx, args, box)
            json_push(doc, inputs, r)
            return
        var rows = json_add_null(doc)
        if json_string_is(doc, json_member(doc, args, "init_pos"), "pca"):
            rows = _representation(doc, cx, args, box)
        json_push(doc, inputs, rows)
        var g = _read_role_text(doc, "graph", cx, String("graphs"), key)
        json_put(doc, extra, "graph", g)
        return
    if source == "spatial_nb":
        # the old `_spatial_nb_inputs`: coord_type resolved as Squidpy does
        var refusals = _at(doc, _words(doc, table, cx, String("sources"), String("spatial_nb")), "refusals")
        if not _null(doc, json_member(doc, args, "library_key")):
            raise Error(_word(doc, json_item(doc, refusals, 0), "text"))
        var coord = json_member(doc, args, "coord_type")
        if _null(doc, coord):
            var spatial = _ck(doc, cx, String("spatial"))
            var grid = _has(doc, _held(doc, box, cx, String("metadata")), spatial)
            coord = json_add_string(doc, String("grid") if grid else String("generic"))
            json_put(doc, args, "coord_type", coord)  # written back (metadata '<key_added>_neighbors' params)
        var spatial_key = _arg(doc, args, "spatial_key")
        var s = _read_role(doc, "embedding", cx, String("embeddings"), spatial_key)
        json_push(doc, inputs, s)
        json_put(doc, extra, "coord_type", coord)
        return
    if source == "autocorr":
        # the old `_autocorr_inputs`: Squidpy's genes as column positions
        var refusals = _at(doc, _words(doc, table, cx, String("sources"), String("autocorr")), "refusals")
        var attr = json_member(doc, args, "attr")
        if attr >= 0 and not json_string_is(doc, attr, "X"):
            raise Error(_word(doc, json_item(doc, refusals, 0), "text").replace("{attr!r}", _repr(doc, attr)))
        if json_truthy(doc, json_member(doc, args, "use_raw")):
            raise Error(_word(doc, json_item(doc, refusals, 1), "text"))
        var genes = json_member(doc, args, "genes")
        var columns = json_add_null(doc)
        var features = json_add_string(doc, "features")
        var unknown = _word(doc, json_item(doc, refusals, 2), "text").replace("{unknown!r}", "{unknown}")
        if _null(doc, genes):
            var hvg = _ck(doc, cx, String("highly_variable"))
            if _has(doc, _held(doc, box, cx, String("feature_columns")), hvg):
                var none = json_add_null(doc)
                var mask = json_add_object(doc)
                var mask_slot = _add_slot(doc, cx, String("feature_columns"))
                json_put(doc, mask, "slot", mask_slot)
                var mask_key = json_add_string(doc, hvg)
                json_put(doc, mask, "key", mask_key)
                columns = _positions(doc, features, none, mask, False, unknown)
        else:
            var names = genes
            if json_kind(doc, genes) != JSON_ARRAY:
                names = json_add_array(doc)
                json_push(doc, names, genes)
            var no_mask = json_add_null(doc)
            columns = _positions(doc, features, names, no_mask, False, unknown)
        var mode_moran = json_string_is(doc, json_member(doc, args, "mode"), "moran")
        var uns_key = json_add_string(doc, String("moranI") if mode_moran else String("gearyC"))
        json_put(doc, args, "_uns_key", uns_key)
        var m = _matrix(doc, cx, args)
        json_push(doc, inputs, m)
        var connectivity_key = _arg(doc, args, "connectivity_key")
        var g = _read_role(doc, "graph", cx, String("graphs"), connectivity_key)
        json_push(doc, inputs, g)
        json_put(doc, extra, "genes", columns)
        return
    raise Error("RuntimeError: single_cell_plan: the table names an input form the core does not know: " + source)


# ------------------------------------------------------------------------------------------------ the outputs


def _format(doc: JsonDoc, template: String, args: Int) raises -> String:
    """Python's `template.format(**args)` for plain {name} fields (the table's keys)."""
    var bytes = template.as_bytes()
    var out = String("")
    var start = 0
    var i = 0
    while i < len(bytes):  # small-loop(the bytes of one key template)
        if Int(bytes[i]) == 123:
            var j = i + 1
            while j < len(bytes) and Int(bytes[j]) != 125:  # small-loop(one field name's bytes)
                j += 1
            if j >= len(bytes):
                raise Error("ValueError: Single '{' encountered in format string")
            var name = String(template[byte=i + 1:j])
            out += String(template[byte=start:i])
            var value = json_member(doc, args, name)
            if value < 0:
                raise Error("KeyError: " + py_str_repr(name))
            out += _str(doc, value)
            i = j + 1
            start = i
        else:
            i += 1
    out += String(template[byte=start:len(bytes)])
    return out^


def _key(doc: JsonDoc, key: Int, added: Int, args: Int) raises -> String:
    """The old `_key`: the key, or `added` when the table gives one and key_added is given, formatted over the call's
    arguments."""
    var template = json_string(doc, key)
    if not _null(doc, added) and not _null(doc, json_member(doc, args, "key_added")):
        template = json_string(doc, added)
    return _format(doc, template, args)


def _json_pack(mut doc: JsonDoc, value: Int) -> Int:
    var node = json_add_object(doc)
    var kind = json_add_string(doc, "json")
    json_put(doc, node, "kind", kind)
    json_put(doc, node, "value", value)
    return node


def _spatial_meta(mut doc: JsonDoc, args: Int) -> Int:
    """Squidpy's uns[key_added + '_neighbors'] (squidpy gr/neighbors.py; the old `_spatial_meta`)."""
    var radius = _arg(doc, args, "radius")
    var params = json_add_object(doc)
    var grid = json_string_is(doc, json_member(doc, args, "coord_type"), "grid")
    var delaunay = json_truthy(doc, json_member(doc, args, "delaunay"))
    var coord = json_add_string(doc, String("grid") if grid else String("generic"))
    json_put(doc, params, "coord_type", coord)
    if grid:
        _put_arg(doc, params, "n_neighbors", args, "n_neighs")
        _put_arg(doc, params, "n_rings", args, "n_rings")
        _put_arg(doc, params, "delaunay", args, "delaunay")
    elif delaunay:
        var interval = radius if json_kind(doc, radius) == JSON_ARRAY else json_add_null(doc)
        json_put(doc, params, "radius", interval)
    elif not _null(doc, radius):
        json_put(doc, params, "radius", radius)
    else:
        _put_arg(doc, params, "n_neighbors", args, "n_neighs")
    _put_arg(doc, params, "transform", args, "transform")
    var key_added = _arg(doc, args, "key_added")
    var added = _str(doc, key_added)
    var meta = json_add_object(doc)
    var connectivities = json_add_string(doc, added + "_connectivities")
    json_put(doc, meta, "connectivities_key", connectivities)
    var distances = json_add_string(doc, added + "_distances")
    json_put(doc, meta, "distances_key", distances)
    json_put(doc, meta, "params", params)
    return meta


def _pack(mut doc: JsonDoc, cx: Int, value: Int, args: Int) raises -> Int:
    """An output's pack: the answer the arguments give, as JSON, or the result-dependent kind the front-end wraps."""
    var kind = json_string(doc, json_item(doc, value, 0))
    var what = json_item(doc, value, 1)
    if kind == "args":
        var given = json_add_object(doc)
        for i in range(json_count(doc, what)):  # small-loop(the named arguments)
            var name = json_string(doc, json_item(doc, what, i))
            _put_arg(doc, given, name, args, name)
        return _json_pack(doc, given)
    if kind == "params":
        var names = json_item(doc, what, 0)
        var constants = json_item(doc, what, 1)
        var given = json_add_object(doc)
        for i in range(json_count(doc, names)):  # small-loop(the named arguments)
            var name = json_string(doc, json_item(doc, names, i))
            var v = json_member(doc, args, name)
            if not _null(doc, v):
                json_put(doc, given, name, v)
        for i in range(json_count(doc, constants)):  # small-loop(the constant members)
            var name = doc.names[constants][i].copy()
            var v = doc.kids[constants][i]
            json_put(doc, given, name, v)
        return _json_pack(doc, given)
    if kind == "const":
        return _json_pack(doc, what)
    if kind == "args1":
        var named = json_string(doc, what)  # held in a local: `doc` is lent mutably to `_arg` below
        var one = _arg(doc, args, named)
        return _json_pack(doc, one)
    if kind == "key":
        var text = _key(doc, json_item(doc, what, 0), json_item(doc, what, 1), args)
        var formatted = json_add_string(doc, text)
        return _json_pack(doc, formatted)
    if kind == "spatial_meta":
        var meta = _spatial_meta(doc, args)
        return _json_pack(doc, meta)
    var node = json_add_object(doc)
    var word = json_add_string(doc, kind)
    json_put(doc, node, "kind", word)
    if kind == "rank_genes" or kind == "ripley_frames":
        # the categories / levels of these packs are read from the cell_columns slot (container access)
        var cells = _add_slot(doc, cx, String("cell_columns"))
        json_put(doc, node, "slot", cells)
    if kind == "rank_genes":
        # Scanpy's params: {the names given} and use_raw False; the groups are the result's codes of the groupby column
        var params = json_add_object(doc)
        for i in range(json_count(doc, what)):  # small-loop(the named arguments)
            var name = json_string(doc, json_item(doc, what, i))
            _put_arg(doc, params, name, args, name)
        var raw = json_add_bool(doc, False)
        json_put(doc, params, "use_raw", raw)
        json_put(doc, node, "params", params)
        _put_arg(doc, node, "groupby", args, "groupby")
        return node
    if kind == "ripley_frames":
        _put_arg(doc, node, "mode", args, "mode")
        _put_arg(doc, node, "cluster_key", args, "cluster_key")
        return node
    if kind == "autocorr_frame":
        # Squidpy's frame: the frame's columns, in spatial_autocorr's output order (core/schema/functions/graph.json),
        # every one but 'genes' (the row index) and the pval_rand* / var_rand* columns. A front-end takes each column
        # the result holds, in this order; it selects nothing itself (lane w603, 2026-12-22: the plan gave `drop` and
        # `drop_prefixes` and the Python and R front-ends each filtered the result's names by them)
        var names: List[String] = [
            "I", "C", "pval_norm", "var_norm", "pval_z_sim", "pval_sim", "var_sim", "pval_norm_fdr_bh",
            "pval_z_sim_fdr_bh", "pval_sim_fdr_bh", "pval_norm_bonferroni", "pval_z_sim_bonferroni",
            "pval_sim_bonferroni"]
        var columns = json_add_array(doc)
        for i in range(len(names)):  # small-loop(the frame's thirteen column names)
            var column = json_add_string(doc, names[i])
            json_push(doc, columns, column)
        json_put(doc, node, "columns", columns)
        return node
    json_put(doc, node, "what", what)
    return node


def _outputs(mut doc: JsonDoc, roles: Int, cx: Int, row: Int, args: Int) raises -> Int:
    """The old `_write`: each output's slot and key (the matrix the call read, or a role's slot[key]; a metadata key a
    path whose first part is reset once per call when the path is longer than one part) and its pack."""
    var out = json_add_array(doc)
    var roots = List[String]()
    var outputs = json_member(doc, row, "outputs")
    for k in range(json_count(doc, outputs)):  # small-loop(the row's output slots)
        var o = json_item(doc, outputs, k)
        var role = _word(doc, roles, _word(doc, o, "slot"))
        if role == "":
            raise Error("RuntimeError: single_cell_plan: the table names an output slot no role translates: "
                + _word(doc, o, "slot"))
        var w = json_add_object(doc)
        if role == "matrix":
            # written back where the input was read (the matrix, or the matrices slot's [layer])
            var slot = String("")
            var place = _matrix_place(doc, cx, args, slot)
            var named = json_add_string(doc, slot)
            json_put(doc, w, "slot", named)
            json_put(doc, w, "key", place)
        else:
            var key = _ck(doc, cx, _key(doc, json_member(doc, o, "key"), json_member(doc, o, "added"), args))
            var named = _add_slot(doc, cx, role)
            json_put(doc, w, "slot", named)
            var keyed = json_add_string(doc, key)
            json_put(doc, w, "key", keyed)
            if role == "metadata":
                var parts = key.split("/")
                var path = json_add_array(doc)
                for p in range(len(parts)):  # small-loop(the parts of one metadata path)
                    var part = json_add_string(doc, String(parts[p]))
                    json_push(doc, path, part)
                json_put(doc, w, "path", path)
                var root = String(parts[0])
                var fresh = True
                for r in range(len(roots)):  # small-loop(the metadata roots this call wrote)
                    if roots[r] == root:
                        fresh = False
                var reset = json_add_bool(doc, fresh and len(parts) > 1)
                json_put(doc, w, "reset", reset)
                if fresh:
                    roots.append(root^)
        var value = json_member(doc, o, "value")
        var pack = _pack(doc, cx, value, args)
        json_put(doc, w, "pack", pack)
        json_push(doc, out, w)
    return out


# ------------------------------------------------------------------------------------------------ MuData's joint call


def _joint(mut doc: JsonDoc, cx: Int, row: Int, args: Int, box: Int) raises:
    """mudata.json's refusals of a row on the MuData object itself (the old `_joint_input` and the matrix refusal), for
    a container whose table says joint."""
    var mu = json_parse(doc, _bytes_of(String(MUDATA_TABLE_JSON)))
    var name = _word(doc, row, "name")
    var source = _word(doc, row, "source")
    if not _has(doc, json_member(doc, mu, "joint_sources"), source):
        var modalities = _arg(doc, box, "modalities")
        raise Error(_word(doc, mu, "matrix_text").replace("{row}", name).replace(
            "{modalities}", _repr(doc, modalities)))
    var why = String("")
    var offered = json_member(doc, json_member(doc, mu, "not_offered"), name)
    if _is_text(doc, offered):
        why = "; " + json_string(doc, offered)
    var joint = json_member(doc, mu, "joint")
    var meta = _neighbors_meta(doc, cx, args, box)
    var key = _meta_key(doc, cx, meta, String("connectivities_key"), String("connectivities"))
    var graphs = _held(doc, box, cx, String("graphs"))
    if source == "umap":
        source = String("rep") if not _has(doc, graphs, key) else String("umap")
    if source == "rep":
        var use_rep = json_member(doc, args, "use_rep")
        if _null(doc, use_rep):
            var params = json_member(doc, row, "params")
            for i in range(json_count(doc, params)):  # small-loop(the row's parameters)
                var p = json_item(doc, params, i)
                if json_string_is(doc, json_member(doc, p, "name"), "use_rep") and json_truthy(
                        doc, json_member(doc, p, "inherit")):
                    use_rep = json_member(doc, json_member(doc, meta, "params"), "use_rep")
        if _null(doc, use_rep) or json_string_is(doc, use_rep, "X"):
            raise Error(_word(doc, json_member(doc, joint, "rep"), "text").replace("{row}", name).replace(
                "{why}", why))
    elif source == "graph" and _null(doc, json_member(doc, args, "adjacency")):
        if not _has(doc, graphs, key):
            # " or pass adjacency=" when the row takes adjacency (the old `"adjacency" in arguments`)
            var takes = False
            var params = json_member(doc, row, "params")
            for i in range(json_count(doc, params)):  # small-loop(the row's parameters)
                if json_string_is(doc, json_member(doc, json_item(doc, params, i), "name"), "adjacency"):
                    takes = True
            var adjacency = String(" or pass adjacency=") if takes else String("")
            raise Error(_word(doc, json_member(doc, joint, "graph"), "text").replace(
                "{key!r}", py_str_repr(key)).replace("{adjacency}", adjacency).replace("{why}", why))


# ------------------------------------------------------------------------------------------------ the plan


def _parse_object(mut doc: JsonDoc, text: String, what: String) raises -> Int:
    return _parse_bytes(doc, _bytes_of(text), what)


def _parse_bytes(mut doc: JsonDoc, raw: List[UInt8], what: String) raises -> Int:
    var node = -1
    try:
        node = json_parse(doc, raw)
    except problem:
        raise Error("ValueError: single_cell_plan: " + what + " is not JSON text (" + String(problem) + ")")
    if json_kind(doc, node) != JSON_OBJECT:
        raise Error("TypeError: single_cell_plan: " + what + " must be a JSON object")
    return node


def _row(doc: JsonDoc, table: Int, function: String) raises -> Int:
    """The table's row of `function`, when it is exposed (lane "main")."""
    var rows = json_member(doc, table, "functions")
    for i in range(json_count(doc, rows)):  # small-loop(the table's rows)
        var row = json_item(doc, rows, i)
        if json_string_is(doc, json_member(doc, row, "name"), function):
            if json_string_is(doc, json_member(doc, row, "lane"), "main"):
                return row
            break
    raise Error("ValueError: single_cell_plan: no single-cell function " + py_str_repr(function) + " is offered")


def _container(doc: JsonDoc, containers: Int, container: String) raises -> Int:
    """The container's vocabulary (single_cell_containers.json "containers"), refused for an unknown word."""
    var held = json_member(doc, json_member(doc, containers, "containers"), container)
    if held < 0:
        var known = String("")
        var listed = json_member(doc, containers, "containers")
        for i in range(json_count(doc, listed)):  # small-loop(the known containers: a few)
            if i:
                known += ", "
            known += py_str_repr(doc.names[listed][i])
        raise Error("ValueError: single_cell_plan: container must be one of " + known + ", got "
            + py_str_repr(container))
    return held


def _default(mut doc: JsonDoc, p: Int) -> Int:
    """A parameter's table default ({"float": "inf"} as the number token)."""
    var value = json_member(doc, p, "default")
    if value < 0:
        return json_add_null(doc)
    var spelled = json_member(doc, value, "float")
    if _is_text(doc, spelled):
        var word = json_string(doc, spelled)
        if word == "inf":
            return json_add_number(doc, String("Infinity"))
        if word == "-inf":
            return json_add_number(doc, String("-Infinity"))
        return json_add_number(doc, String("NaN"))
    return value


def single_cell_plan(function: String, arguments: String, contents: String, container: String) raises -> List[UInt8]:
    """The plan of one call of a single-cell front-end function on the container named `container`, as JSON text
    (module note): what adapters.single_cell.run executes (formats/single_cell_exec.mojo), as a description of it."""
    var doc = JsonDoc()
    var plan = single_cell_plan_build(doc, function, arguments, _bytes_of(contents), container)
    var dst = List[UInt8]()
    json_write(doc, plan, dst)
    return dst^


def single_cell_plan_build(mut doc: JsonDoc, function: String, arguments: String, contents: List[UInt8],
                           container: String) raises -> Int:
    """The plan (module note) as a node of `doc`: the one body of the C function single_cell_plan (its JSON text) and
    of the run the core executes (formats/single_cell_exec.mojo reads the node in place: no text in between).
    `contents` is the description's JSON bytes (formats/single_cell_data.mojo `scd_describe` for a run). Lane w657
    (task L9): the plan also carries the row's `inputs` (the positional inputs' names) and `array_keywords` (the
    call's keywords that are arrays), the table's words the executor needs and no front-end reads."""
    var table = json_parse(doc, _bytes_of(String(ANNDATA_TABLE_JSON)))
    var containers = json_parse(doc, _bytes_of(String(CONTAINERS_TABLE_JSON)))
    var cx = _container(doc, containers, container)
    var roles = json_member(doc, containers, "roles")
    var args = _parse_object(doc, arguments, String("arguments"))
    var box = _parse_bytes(doc, contents, String("contents"))
    var row = _row(doc, table, function)
    if json_truthy(doc, json_member(doc, cx, "joint")):
        _joint(doc, cx, row, args, box)
    var keywords = json_add_object(doc)
    var fixed = json_member(doc, row, "fixed")
    if json_kind(doc, fixed) == JSON_OBJECT:
        for i in range(json_count(doc, fixed)):  # small-loop(the row's constant keywords)
            var name = doc.names[fixed][i].copy()
            var v = doc.kids[fixed][i]
            json_put(doc, keywords, name, v)
    var params = json_member(doc, row, "params")
    var inherits = False
    for i in range(json_count(doc, params)):  # small-loop(the row's parameters)
        if json_truthy(doc, json_member(doc, json_item(doc, params, i), "inherit")):
            inherits = True
    var recorded = -1
    if inherits:
        recorded = json_member(doc, _neighbors_meta(doc, cx, args, box), "params")
    for i in range(json_count(doc, params)):  # small-loop(the row's parameters)
        var p = json_item(doc, params, i)
        var name = _word(doc, p, "name")
        var value = json_member(doc, args, name)
        if value < 0:
            value = _default(doc, p)
            json_put(doc, args, name, value)
        var inherit = json_truthy(doc, json_member(doc, p, "inherit"))
        if _null(doc, value) and inherit:
            var inherited = json_member(doc, recorded, name)
            value = _value_or_null(doc, inherited)
            json_put(doc, args, name, value)
        var target = json_member(doc, p, "target")
        if _is_text(doc, target) and not (_null(doc, value) and inherit):
            var rule = json_member(doc, p, "rule")
            var given = value
            if _is_text(doc, rule) and not _null(doc, value):
                var rule_name = json_string(doc, rule)
                given = _rule(doc, table, cx, rule_name, args, box, value)
            var target_name = json_string(doc, target)
            json_put(doc, keywords, target_name, given)
    var inputs = json_add_array(doc)
    var extra = json_add_object(doc)
    _source(doc, table, cx, row, args, box, inputs, extra)
    var outputs = _outputs(doc, roles, cx, row, args)
    var plan = json_add_object(doc)
    # (lane w657a: the "function" and "container" members, the request's own two words echoed back, are gone: no
    # front-end, the run or a check read them; the verify lanes' digests judge the decisions below)
    var api = json_member(doc, row, "api")
    json_put(doc, plan, "api", api)
    var method = json_member(doc, row, "method")
    method = _value_or_null(doc, method)
    json_put(doc, plan, "method", method)
    json_put(doc, plan, "keywords", keywords)
    json_put(doc, plan, "inputs", inputs)
    json_put(doc, plan, "extra", extra)
    json_put(doc, plan, "outputs", outputs)
    json_put(doc, plan, "arguments", args)
    var input_names = json_member(doc, row, "inputs")
    input_names = _value_or_null(doc, input_names)
    json_put(doc, plan, "input_names", input_names)
    var array_names = json_member(doc, row, "array_keywords")
    array_names = _value_or_null(doc, array_names)
    json_put(doc, plan, "array_keywords", array_names)
    # lane w657a: the elements the run reads, so a front-end that wraps a language object for one step lends exactly
    # those (module note, THE PLAN: "reads")
    var reads = json_add_array(doc)
    var seen = List[String]()
    _collect_reads(doc, cx, keywords, reads, seen)
    _collect_reads(doc, cx, extra, reads, seen)
    _collect_reads(doc, cx, inputs, reads, seen)
    for k in range(json_count(doc, outputs)):  # small-loop(the plan's output slots: a few)
        var pack = json_member(doc, json_item(doc, outputs, k), "pack")
        _collect_pack_reads(doc, cx, pack, reads, seen)
    json_put(doc, plan, "reads", reads)
    return plan


# ------------------------------------------------------------------------------------------------ what a run reads


def _read_pair(mut doc: JsonDoc, reads: Int, mut seen: List[String], slot: String, key: String):
    """[slot, key] into `reads`, once (lane w657a): an element the run reads, in the container's own slot words; key
    '' is the slot's own value (X) or, in the feature columns' slot, the feature names (the frame's index)."""
    var name = slot + "\x1f" + key
    for i in range(len(seen)):  # small-loop(the elements one step reads: a few)
        if seen[i] == name:
            return
    seen.append(name^)
    var pair = json_add_array(doc)
    var s = json_add_string(doc, slot)
    json_push(doc, pair, s)
    var k = json_add_string(doc, key)
    json_push(doc, pair, k)
    json_push(doc, reads, pair)


def _text_or_empty(doc: JsonDoc, node: Int) -> String:
    """A key node's text; '' for null (the slot itself)."""
    if _is_text(doc, node):
        return json_string(doc, node)
    return String("")


def _collect_reads(mut doc: JsonDoc, cx: Int, node: Int, reads: Int, mut seen: List[String]) raises:
    """Every element a plan value READS (module note: the @read forms), into `reads`. An @object marker reads the
    caller's own value (set under uns '@object/<i>'), not the container's. Self-recursive over the value's lists and
    objects (a few nodes: the plan's keywords, inputs and extra)."""
    if node < 0:
        return
    var kind = json_kind(doc, node)
    if kind == JSON_ARRAY:
        for i in range(json_count(doc, node)):  # small-loop(a plan list's items)
            var item = json_item(doc, node, i)
            _collect_reads(doc, cx, item, reads, seen)
        return
    if kind != JSON_OBJECT or json_member(doc, node, "@object") >= 0:
        return
    var read_at = json_member(doc, node, "@read")
    if read_at < 0:
        for i in range(json_count(doc, node)):  # small-loop(a plan object's members)
            var kid = doc.kids[node][i]
            _collect_reads(doc, cx, kid, reads, seen)
        return
    # (each slot and key held in a local before `doc` is lent mutably to _read_pair, as `_add_slot` does)
    var what = json_string(doc, read_at)
    if what == "structure":
        var graph = json_member(doc, node, "graph")
        if json_member(doc, graph, "@object") < 0:
            var slot = _word(doc, graph, "slot")
            var key = _text_or_empty(doc, json_member(doc, graph, "key"))
            _read_pair(doc, reads, seen, slot, key)
        return
    if what == "columns":
        var slot = _word(doc, node, "slot")
        var keys = json_member(doc, node, "keys")
        for i in range(json_count(doc, keys)):  # small-loop(the named cell columns: a few)
            var key = json_string(doc, json_item(doc, keys, i))
            _read_pair(doc, reads, seen, slot, key)
        return
    if what == "positions":
        var where = json_member(doc, node, "in")
        if _is_text(doc, where):
            var features = _slot(doc, cx, String("feature_columns"))
            _read_pair(doc, reads, seen, features, String(""))
        else:
            var slot = _word(doc, where, "slot")
            var key = _word(doc, where, "categories")
            _read_pair(doc, reads, seen, slot, key)
        var mask = json_member(doc, node, "mask")
        if mask >= 0 and json_kind(doc, mask) == JSON_OBJECT:
            var slot = _word(doc, mask, "slot")
            var key = _word(doc, mask, "key")
            _read_pair(doc, reads, seen, slot, key)
        return
    # matrix, rep, embedding, graph, codes: slot[key]
    var slot = _word(doc, node, "slot")
    var key = _text_or_empty(doc, json_member(doc, node, "key"))
    _read_pair(doc, reads, seen, slot, key)


def _collect_pack_reads(mut doc: JsonDoc, cx: Int, pack: Int, reads: Int, mut seen: List[String]) raises:
    """The elements an output's layout reads (lane w657a): rank_genes_groups' groupby column (its categories) and the
    feature names, Ripley's cluster column, the autocorrelation frame's feature names. Every other pack reads the
    call's answer only."""
    var kind = _word(doc, pack, "kind")
    var features = _slot(doc, cx, String("feature_columns"))
    if kind == "rank_genes":
        var slot = _word(doc, pack, "slot")
        var key = _text_or_empty(doc, json_member(doc, pack, "groupby"))
        _read_pair(doc, reads, seen, slot, key)
        _read_pair(doc, reads, seen, features, String(""))
    elif kind == "ripley_frames":
        var slot = _word(doc, pack, "slot")
        var key = _text_or_empty(doc, json_member(doc, pack, "cluster_key"))
        _read_pair(doc, reads, seen, slot, key)
    elif kind == "autocorr_frame":
        _read_pair(doc, reads, seen, features, String(""))
