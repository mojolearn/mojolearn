# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SAFE INPUT: models and tokenizers made by other programs (lane w464, 2026-12-17; brief
~/mojolearn-evidence/briefs-20261217/w464.md).

Every reader this lane touched is given a small valid input, which must still load, then every damaged copy of it
(checks/native_tests/damaged_bytes.mojo `damaged_cases`: truncations, single-byte changes, 0xFF / 0x00 / 0x7F words):
each ends in an answer or an error, never a crash. The readers:

  0 safetensors        transformer/safetensors_core.mojo `st_file_open` and `st_file_read` of every tensor
  1 JSON               core/native_json_value.mojo `json_parse`, then `json_number_int` of every number
  2 ONNX               autograd/import_reader.mojo `onnx_read_file` (the graph reader) and core/onnx_model_proto.mojo
                       `onnx_raw_model` + `onnx_tensor_reals` (the classical importer's tensor reader)
  3 XGBoost JSON       xtrees/tree_import.mojo `imported_forest_load`
  4 LightGBM text      the same
  5 Sequential record  autograd/model_checkpoint.mojo `model_checkpoint_info_of` (the record behind the container's
                       hashes is damaged itself: the container would refuse every damaged copy at its hash)
  6 checkpoint file    training/checkpoint.mojo `read_checkpoint_bytes`

then one hand-made case per gap the lane fixed, each asserting the refusal (or, for the JSON exponent, the answer).
Hand cases 20-25 (audit lane w464a): a Reshape whose other axes' product wraps, a training array position whose
batch * batch size wraps, added token ids far past the vocabulary (kept in a sorted list: decoded, no 16 GB table), an
integer ConstantOfShape far larger than its file (left unfolded, never allocated at import), an integer Range whose
bounds' difference wraps, and safetensors layouts of other writers (zero-size tensors at one offset, an unsorted header).
The units are independent (each writes its own files) and run across the host cores (`check_cases`); the whole check
is a few hundred small reads.
"""
from std.os import getenv
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.damaged_bytes import damaged_cases
from tokenizer.lm_corpus_files_run import corpus_run_write_bytes, corpus_run_mkdirs
from tokenizer.encoding import string_bytes
from core.text_utf8 import text_of_file_replaced
from core.native_json_value import JsonDoc, JSON_NUMBER, json_parse, json_number_int
from core.onnx_proto_writer import (
    OnnxAttr, onnx_tensor_f32, onnx_tensor_i64, onnx_node, onnx_value_info, onnx_graph, onnx_model, pbw_int, pbw_text, pbw_bytes,
)
from core.onnx_model_proto import RawTensor, onnx_raw_model, onnx_tensor_reals
from autograd.import_reader import onnx_read_file, onnx_read, onnx_close, ONNX_OK
from autograd.import_resolve import onnx_resolve
from autograd.program_training_checkpoint import program_training_array_position_ok
from transformer.safetensors_core import st_file_open, st_file_read
from transformer.hf_tokenizer_core import hf_tok_merge_pairs
from tokenizer.impl.pretokenize import PATTERN_SPACE_LED
from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.impl.vocab_build import table_from_tokens
from tokenizer.vocab import VocabTokenizer
from xtrees.tree_import import imported_forest_load, IMP_FORMAT_AUTO, IMP_FORMAT_GBDT
from training.checkpoint import (
    Checkpoint, CKPT_SECTION_SEQUENTIAL, CKPT_SECTION_SESSION, checkpoint_body, read_checkpoint_bytes,
)
from autograd.fit_state_words import FIT_STATE_WORDS
from autograd.model_description import LAYER_LINEAR, SPEC_VERSION
from autograd.nn_optim import NN_SCHED_ARGS
from autograd.model_checkpoint import (
    SEQ_RECORD_VERSION, SESSION_RECORD_VERSION, SEQ_OPT_INTS, SEQ_MODEL_INTS, SEQ_OPT_FLOATS, model_checkpoint_info_of,
    _session_record,
)
from autograd.program import PROGRAM_RECORD_VERSION, PROGRAM_IN_FLOAT, program_from_words
from autograd.weight_import import wi_record_starts, wi_source


comptime _READERS = 7
comptime _DAMAGED = 32
comptime _PER_READER = _DAMAGED + 1  # unit 0 of each reader: the valid input
comptime _HAND = 26
comptime SAFE_INPUT_IMPORT_UNITS = _READERS * _PER_READER + _HAND
comptime _SEED = 464
comptime _BIG = 9223372036854775807


# ------------------------------------------------------------------------------------------------ the valid inputs

comptime _ST_HEADER = ('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
                       '"b":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},'
                       '"c":{"dtype":"BF16","shape":[1,2],"data_offsets":[12,16]},'
                       '"d":{"dtype":"I64","shape":[1],"data_offsets":[16,24]},'
                       '"__metadata__":{"format":"pt"}}')

comptime _JSON = '{"a":[1,2.5,-3e2,{"b":null,"c":"x\\u00e9"}],"n":12345678901234,"z":0e5,"t":true}'

comptime XGB_REG = """{"learner":{"attributes":{},"feature_names":[],"feature_types":[],
"gradient_booster":{"model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"2"},
"iteration_indptr":[0,1,2],"tree_info":[0,0],"trees":[
{"base_weights":[0,1,2],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],
"default_left":[1,0,0],"id":0,"left_children":[1,-1,-1],"loss_changes":[1,0,0],"parents":[2147483647,0,0],
"right_children":[2,-1,-1],"split_conditions":[5E-1,1E0,2E0],"split_indices":[0,0,0],"split_type":[0,0,0],
"sum_hessian":[2,1,1],"tree_param":{"num_deleted":"0","num_feature":"2","num_nodes":"3","size_leaf_vector":"1"}},
{"base_weights":[0,0.25,-0.5],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],
"default_left":[0,0,0],"id":1,"left_children":[1,-1,-1],"loss_changes":[1,0,0],"parents":[2147483647,0,0],
"right_children":[2,-1,-1],"split_conditions":[0E0,2.5E-1,-5E-1],"split_indices":[1,0,0],"split_type":[0,0,0],
"sum_hessian":[2,1,1],"tree_param":{"num_deleted":"0","num_feature":"2","num_nodes":"3","size_leaf_vector":"1"}}
]},"name":"gbtree"},
"learner_model_param":{"base_score":"5E-1","boost_from_average":"1","num_class":"0","num_feature":"2","num_target":"1"},
"objective":{"name":"reg:squarederror","reg_loss_param":{"scale_pos_weight":"1"}}},"version":[2,0,3]}"""

comptime XGB_CAT = """{"learner":{"learner_model_param":{"base_score":"0E0","num_class":"0","num_feature":"1"},
"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{
"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"tree_info":[0],"trees":[
{"default_left":[0,0,0],"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[0,0,0],
"split_conditions":[0E0,1E1,2E1],"split_type":[1,0,0],"categories":[1,3],"categories_nodes":[0],
"categories_segments":[0],"categories_sizes":[2],"tree_param":{"num_nodes":"3"}}]}}},"version":[2,0,3]}"""

comptime LGB_REG = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=regression
feature_names=a b
feature_infos=[0:1] [-1:5]
tree_sizes=400

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
split_gain=1 1
threshold=0.30000000000000004 0
decision_type=2 6
left_child=1 -2
right_child=-1 -3
leaf_value=0.5 -0.25 1
leaf_weight=1 1 1
leaf_count=1 1 1
internal_value=0 0
internal_weight=0 0
internal_count=2 2
is_linear=0
shrinkage=1


end of trees

feature_importances:
a=1
b=1

parameters:
[boosting: gbdt]
end of parameters
"""


def _st_bytes(header: String) -> List[UInt8]:
    """A safetensors file: the 8-byte little-endian header length, the header, 24 data bytes."""
    var h = string_bytes(header)
    var out = List[UInt8]()
    var n = len(h)
    for i in range(8):  # small-loop(the 8-byte header length)
        out.append(UInt8((n >> (8 * i)) & 255))
    out.extend(h^)
    var d: List[UInt8] = [0, 0, 128, 63, 0, 0, 0, 192, 0, 60, 0, 192, 128, 63, 0, 63, 7, 0, 0, 0, 0, 0, 0, 0]
    out.extend(d^)
    return out^


def _onnx_bytes(var init: List[UInt8]) raises -> List[UInt8]:
    """A model y = x + w (opset 17): x a float input of two values, w the given initializer."""
    var no_attrs = List[OnnxAttr]()
    var ins: List[String] = ["x", "w"]
    var outs: List[String] = ["y"]
    var nodes = List[List[UInt8]]()
    nodes.append(onnx_node(String("Add"), String(""), String("add"), ins, outs, no_attrs))
    var inits = List[List[UInt8]]()
    inits.append(init^)
    var dims: List[Int] = [2]
    var inputs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("x"), 1, dims))
    var outputs = List[List[UInt8]]()
    outputs.append(onnx_value_info(String("y"), 1, dims))
    var graph = onnx_graph(String("g"), nodes, inits, inputs, outputs)
    var domains: List[String] = [""]
    var versions: List[Int] = [17]
    return onnx_model(8, domains, versions, String("w464"), String("1"), graph, List[String](), List[String]())


def _onnx_one_node(op: String, var inputs: List[String], attrs: List[OnnxAttr], var inits: List[List[UInt8]],
                   in_dims: List[Int]) raises -> List[UInt8]:
    """A model of one node `op` (opset 17) from `inputs` to y: a float graph input x of `in_dims` when `inputs` names
    it, the given initializers, y declared an int64 of one axis."""
    var nodes = List[List[UInt8]]()
    var outs: List[String] = ["y"]
    nodes.append(onnx_node(op, String(""), String("n"), inputs, outs, attrs))
    var graph_inputs = List[List[UInt8]]()
    for k in range(len(inputs)):  # small-loop(the node's inputs)
        if inputs[k] == "x":
            graph_inputs.append(onnx_value_info(String("x"), 1, in_dims))
    var one: List[Int] = [1]
    var outputs = List[List[UInt8]]()
    outputs.append(onnx_value_info(String("y"), 7, one))
    var graph = onnx_graph(String("g"), nodes, inits, graph_inputs, outputs)
    var domains: List[String] = [""]
    var versions: List[Int] = [17]
    return onnx_model(8, domains, versions, String("w464a"), String("1"), graph, List[String](), List[String]())


def _resolve_text(path: String, var model: List[UInt8]) raises -> String:
    """Resolve the model's shapes (autograd/import_resolve.mojo `onnx_resolve`): "fatal" or "ok", then every string
    the resolution holds (its problems' words among them)."""
    corpus_run_write_bytes(path, model)
    var h = onnx_read(path)
    var r = onnx_resolve(h, List[String](), List[Int]())
    onnx_close(h)
    var text = String("fatal") if r.words[2] != 0 else String("ok")
    for i in range(len(r.strs)):  # small-loop(the resolution's strings)
        text += " | " + r.strs[i]
    return text^


def _onnx_valid() raises -> List[UInt8]:
    var dims: List[Int] = [2]
    var values: List[Float32] = [0.5, -1.0]
    return _onnx_bytes(onnx_tensor_f32(String("w"), dims, values))


def _seq_words(mut xf: List[Float32]) -> List[Int64]:
    """A Sequential record (autograd/model_checkpoint.mojo module note) of one Linear layer (2 -> 3, with bias), an
    export (no optimizer buffers), no epochs run, no classes."""
    var xi = List[Int64]()
    xi.append(Int64(SEQ_RECORD_VERSION))
    xi.append(1)  # an export
    var prog: List[Int] = [SPEC_VERSION, 2, 1, LAYER_LINEAR, 3, 1, 0]
    xi.append(Int64(len(prog)))
    for k in range(len(prog)):  # small-loop(the description words)
        xi.append(Int64(prog[k]))
    for _ in range(SEQ_OPT_INTS + SEQ_MODEL_INTS + 1 + FIT_STATE_WORDS + NN_SCHED_ARGS + SEQ_OPT_FLOATS + 1):
        xi.append(0)  # options, tol, state, schedule, option floats, the layer's float
    for _ in range(4):  # small-loop(epochs run, class count, class kind, class item size)
        xi.append(0)
    xf = List[Float32](length=SEQ_OPT_FLOATS + 1, fill=Float32(0.0))
    return xi^


def _seq_at_n_run() -> Int:
    """The word of the record that holds the epochs run (the class count follows it)."""
    return 3 + 7 + SEQ_OPT_INTS + SEQ_MODEL_INTS + 1 + FIT_STATE_WORDS + NN_SCHED_ARGS + SEQ_OPT_FLOATS + 1


def _seq_checkpoint(var xi: List[Int64], var xf: List[Float32]) -> Checkpoint:
    var ck = Checkpoint()
    ck.section_kind = CKPT_SECTION_SEQUENTIAL
    ck.ext_ints = xi^
    ck.ext_floats = xf^
    return ck^


def _words_bytes(xi: List[Int64]) -> List[UInt8]:
    var out = List[UInt8](capacity=8 * len(xi))
    for k in range(len(xi)):  # small-loop(the record's words)
        var w = bitcast[DType.uint64](xi[k])
        for b in range(8):  # small-loop(one word's bytes)
            out.append(UInt8((w >> UInt64(8 * b)) & UInt64(255)))
    return out^


def _bytes_words(bytes: List[UInt8]) -> List[Int64]:
    var out = List[Int64]()
    for k in range(len(bytes) // 8):  # small-loop(the damaged record's whole words)
        var w = UInt64(0)
        for b in range(8):  # small-loop(one word's bytes)
            w |= UInt64(bytes[8 * k + b]) << UInt64(8 * b)
        out.append(bitcast[DType.int64](w))
    return out^


def _container_valid() raises -> List[UInt8]:
    var ck = Checkpoint()
    ck.names.append(String("p0"))
    ck.offsets = [0, 2]
    ck.buf_initialized.append(False)
    ck.param = [1.0, 2.0]
    ck.m_state = [0.0, 0.0]
    ck.v_state = [0.0, 0.0]
    var body = List[UInt8]()
    _ = checkpoint_body(ck, body)
    return body^


def _valid(reader: Int) raises -> List[UInt8]:
    if reader == 0:
        return _st_bytes(_ST_HEADER)
    if reader == 1:
        return string_bytes(_JSON)
    if reader == 2:
        return _onnx_valid()
    if reader == 3:
        return string_bytes(XGB_REG)
    if reader == 4:
        return string_bytes(LGB_REG)
    if reader == 5:
        var xf = List[Float32]()
        return _words_bytes(_seq_words(xf))
    return _container_valid()


def _dir(unit: Int) raises -> String:
    var path = getenv("TMPDIR", "/tmp") + "/mojolearn-safe-input-import-" + String(unit)
    corpus_run_mkdirs(path)
    return path^


# ------------------------------------------------------------------------------------------------ the readers

def _read(reader: Int, var bytes: List[UInt8], dir: String) raises:
    """Give `bytes` to reader `reader` (module note); raises what the reader raises."""
    if reader == 0:
        var path = dir + "/model.safetensors"
        corpus_run_write_bytes(path, bytes)
        var f = st_file_open(path)
        for i in range(len(f.infos)):  # small-loop(the file's tensors)
            _ = st_file_read(f, f.infos[i].name, String("widen"))
        return
    if reader == 1:
        var doc = JsonDoc()
        _ = json_parse(doc, bytes)
        for node in range(len(doc.kind)):  # small-loop(the document's nodes)
            if doc.kind[node] == JSON_NUMBER:
                try:
                    _ = json_number_int(doc, node)
                except:
                    pass  # a number that is no integer, or past the native word: an answer, not a crash
        return
    if reader == 2:
        var path = dir + "/model.onnx"
        corpus_run_write_bytes(path, bytes)
        var g = onnx_read_file(path)
        var m = onnx_raw_model(Span(bytes))
        if m.has_graph:
            for i in range(len(m.graph[0].inits)):  # small-loop(the model's initializers)
                var dst = List[Float64]()
                onnx_tensor_reals(Span(bytes), m.graph[0].inits[i], String("an initializer"), dst)
        if g.status != ONNX_OK:
            raise Error("ONNX reader status " + String(g.status) + ": " + g.message)
        return
    if reader == 3 or reader == 4:
        var first_bad = -1
        var forest = imported_forest_load(text_of_file_replaced(bytes^, first_bad), IMP_FORMAT_AUTO)
        require(forest.n_trees() >= 1, "a loaded forest holds a tree")
        return
    if reader == 5:
        var xf = List[Float32]()
        _ = _seq_words(xf)
        var ck = _seq_checkpoint(_bytes_words(bytes), xf^)
        _ = model_checkpoint_info_of(ck, String("the damaged record"))
        return
    _ = read_checkpoint_bytes(bytes^, String("the damaged checkpoint"))


def _fuzz(unit: Int) raises:
    var reader = unit // _PER_READER
    var k = unit % _PER_READER
    var dir = _dir(unit)
    var valid = _valid(reader)
    if k == 0:
        _read(reader, valid^, dir)  # the valid input still loads
        return
    var cases = damaged_cases(valid, _SEED + reader, _DAMAGED)
    try:
        _read(reader, cases[k - 1].copy(), dir)
    except:
        pass  # a damaged input ends in an error or an answer; reaching here is the test


# ------------------------------------------------------------------------------------------------ the gaps fixed

def _refused(what: String, needle: String, got: String) raises:
    require(got.find(needle) >= 0, what + ": wanted a refusal holding '" + needle + "', got '" + got + "'")


def _forest_refusal(text: String, format: Int) -> String:
    try:
        _ = imported_forest_load(text, format)
    except e:
        return String(e)
    return String("<no refusal>")


def _hand(index: Int) raises:
    var dir = _dir(_READERS * _PER_READER + index)
    var got = String("<no refusal>")
    if index == 0:
        # two tensors over one byte range (transformer/safetensors_core.mojo `_st_spans_disjoint`)
        var path = dir + "/overlap.safetensors"
        corpus_run_write_bytes(path, _st_bytes('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
                                               '"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}'))
        try:
            _ = st_file_open(path)
        except e:
            got = String(e)
        _refused("overlapping tensors", "two tensors' data_offsets overlap", got)
        return
    if index == 1:
        # a zero with an exponent of a million (core/native_json_value.mojo `_json_token_int`): answered at once
        var doc = JsonDoc()
        var root = json_parse(doc, string_bytes("[0e999999]"))
        require(json_number_int(doc, doc.kids[root][0]) == 0, "0e999999 is 0")
        return
    if index == 2:
        # an ONNX tensor whose element count wraps to the raw bytes present (core/onnx_model_proto.mojo)
        var t = RawTensor.empty()
        t.data_type = 1
        t.dims = [4294967296, 4294967296]
        t.has_raw = True
        t.raw_n = 0
        var dst = List[Float64]()
        var none = List[UInt8]()
        try:
            onnx_tensor_reals(Span(none), t, String("w"), dst)
        except e:
            got = String(e)
        _refused("a wrapping ONNX element count", "larger than any memory", got)
        return
    if index == 3 or index == 4:
        # the graph reader: an initializer whose count wraps (3), external data past any Int (4)
        var init = List[UInt8]()
        if index == 3:
            pbw_int(init, 1, 4294967296)
            pbw_int(init, 1, 4294967296)
            pbw_int(init, 2, 1)
            pbw_text(init, 8, String("w"))
            pbw_bytes(init, 9, List[UInt8]())
        else:
            corpus_run_write_bytes(dir + "/w.bin", List[UInt8](length=8, fill=0))
            pbw_int(init, 1, 2)
            pbw_int(init, 2, 1)
            pbw_text(init, 8, String("w"))
            var keys: List[String] = ["location", "offset"]
            var values: List[String] = ["w.bin", "99999999999999999999999"]
            for k in range(2):  # small-loop(two external data entries)
                var entry = List[UInt8]()
                pbw_text(entry, 1, keys[k])
                pbw_text(entry, 2, values[k])
                pbw_bytes(init, 13, entry)
            pbw_int(init, 14, 1)
        var path = dir + "/model.onnx"
        corpus_run_write_bytes(path, _onnx_bytes(init^))
        var g = onnx_read_file(path)
        var reasons = String("")
        for i in range(len(g.problems)):  # small-loop(the model's problems)
            reasons += g.st.text(g.problems[i].reason) + " | "
        _refused("an ONNX initializer", "larger than any memory" if index == 3 else "does not hold the", reasons)
        return
    if index == 5:
        # XGBoost: a num_class no tree backs is refused by the tree count, not walked (xtrees/tree_import.mojo)
        var text = String(XGB_REG).replace('"num_class":"0"', '"num_class":"1000000000000000"')
        got = _forest_refusal(text, IMP_FORMAT_AUTO)
        _refused("an XGBoost num_class of 10**15", "not a whole number of iterations", got)
        return
    if index == 6:
        var text = String(XGB_REG).replace('"num_class":"0"', '"num_class":"4294967296"')
        got = _forest_refusal(text.replace('"num_parallel_tree":"1"', '"num_parallel_tree":"4294967296"'),
                              IMP_FORMAT_AUTO)
        _refused("an XGBoost trees-per-iteration that wraps", "larger than any memory", got)
        return
    if index == 7:
        var text = String(XGB_CAT).replace('"categories_segments":[0]', '"categories_segments":[4611686018427387904]')
        got = _forest_refusal(text.replace('"categories_sizes":[2]', '"categories_sizes":[4611686018427387904]'),
                              IMP_FORMAT_AUTO)
        _refused("an XGBoost category span that wraps", "has no category set", got)
        return
    if index == 8:
        var text = String(LGB_REG).replace("threshold=0.30000000000000004 0", "threshold=1e30 0")
        got = _forest_refusal(text.replace("decision_type=2 6", "decision_type=3 6"), IMP_FORMAT_AUTO)
        _refused("a LightGBM categorical index past every Int", "index is out of range", got)
        return
    if index == 9:
        got = _forest_refusal(String(LGB_REG).replace("num_class=1\nnum_tree_per_iteration=1\n", "num_class=0\n"),
                              IMP_FORMAT_AUTO)
        _refused("a LightGBM num_class of 0", "bad header", got)
        return
    if index == 10:
        got = _forest_refusal(String(LGB_REG).replace("is_linear=0", "is_linear=1\nleaf_const=0 0 0\n"
                              + "num_features=9223372036854775807 9223372036854775807 2\nleaf_features=\nleaf_coeff="),
                              IMP_FORMAT_AUTO)
        _refused("LightGBM linear term counts that wrap", "for more terms than that", got)
        return
    if index == 11:
        var text = String("format mojolearn-model 2\nfeatures 1 0\n")
        text += "feature 0 folds 0 one_hot 0 type float nan as_is borders 0\ntrees 1\n"
        text += "tree 0 depth 2 dim 4611686018427387904 weights 0\nsplit 0 0 0 0\nsplit 0 1 0 0\n"
        got = _forest_refusal(text, IMP_FORMAT_GBDT)
        _refused("GradientBoosting leaf outputs that wrap", "larger than any memory", got)
        return
    if index >= 12 and index <= 14:
        # the Sequential record: a description length (12), a class count (13) and an epoch count (14) that wrap
        var xf = List[Float32]()
        var xi = _seq_words(xf)
        if index == 12:
            xi[2] = Int64(_BIG - 2)
        elif index == 13:
            xi[_seq_at_n_run() + 1] = Int64(_BIG)
        else:
            xi[_seq_at_n_run()] = Int64(_BIG - 4)
        var ck = _seq_checkpoint(xi^, xf^)
        try:
            _ = model_checkpoint_info_of(ck, String("rec"))
        except e:
            got = String(e)
        _refused("a Sequential record count that wraps", "damaged Sequential record", got)
        return
    if index == 15:
        # an operation-session record whose rows * cols wraps to the count its layout holds (0)
        var ck = Checkpoint()
        ck.section_kind = CKPT_SECTION_SESSION
        ck.names.append(String("p0"))
        ck.offsets = [0, 0]
        var xi: List[Int64] = [Int64(SESSION_RECORD_VERSION), 1, 4294967296, 4294967296, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        ck.ext_ints = xi^
        ck.ext_floats = [0.0, 0.0, 0.0]
        try:
            _ = _session_record(ck, String("session"))
        except e:
            got = String(e)
        _refused("a session shape that wraps", "does not hold its recorded shape", got)
        return
    if index == 16 or index == 17:
        # a program record: a float count that wraps past the floats (16), a shape whose count wraps (17)
        var xi = List[Int64]()
        var xf: List[Float32] = [0.0]
        xi.append(Int64(PROGRAM_RECORD_VERSION))
        xi.append(1)  # one input
        if index == 16:
            xi.append(1)
            xi.append(2)
        else:
            xi.append(2)
            xi.append(4294967296)
            xi.append(4294967296)
        xi.append(Int64(PROGRAM_IN_FLOAT))
        xi.append(0)  # no parameter
        xi.append(2)  # two nodes, each [code, args, ints, floats]
        var nodes: List[Int] = [1, 0, 0, 1, 1, 0, 0, _BIG]
        for k in range(len(nodes)):  # small-loop(the two nodes' words)
            xi.append(Int64(nodes[k]))
        try:
            _ = program_from_words(xi, xf, String("program"))
        except e:
            got = String(e)
        _refused("a program record", "a damaged float count" if index == 16 else "larger than any memory", got)
        return
    if index == 18:
        # a weight import record whose rank wraps the walk (autograd/weight_import.mojo)
        var recs: List[Int] = [0, 0, 0, 4096, 0, 11, 4, 4611686018427387904, 2, 0, 0]
        try:
            _ = wi_record_starts(recs, 1, String("load"))
        except e:
            got = String(e)
        _refused("a record rank past its words", "end inside record 0", got)
        got = String("<no refusal>")
        try:
            _ = wi_source(recs, 0, String("w"))
        except e:
            got = String(e)
        _refused("a record rank past its words", "runs past its words", got)
        return
    if index >= 20:
        _hand_audit(index, dir)
        return
    # 19: added tokens (tokenizer/vocab.mojo `set_specials`) and merge parts (transformer/hf_tokenizer_core.mojo)
    var arena = List[UInt8]()
    var lengths = List[Int]()
    for b in range(256):  # small-loop(the byte tokens)
        arena.append(UInt8(b))
        lengths.append(1)
    var tok = VocabTokenizer(table_from_tokens(arena, lengths), builtin_unicode_classes(), PATTERN_SPACE_LED)
    var sp_arena: List[UInt8] = [60, 62]
    var special: List[Bool] = [True]
    var strip = List[Int]()
    var too_long: List[Int] = [5]
    var ids: List[Int] = [300]
    try:
        tok.set_specials(sp_arena, too_long, ids, special, strip)
    except e:
        got = String(e)
    _refused("an added token past its bytes", "runs past the token bytes given", got)
    got = String("<no refusal>")
    var two: List[Int] = [2]
    var huge: List[Int] = [_BIG]
    try:
        tok.set_specials(sp_arena, two, huge, special, strip)
    except e:
        got = String(e)
    _refused("an added token id of 2**63 - 1", "has an id of 2^31 or more", got)
    got = String("<no refusal>")
    var items: List[String] = ["a", "b"]
    var sizes: List[Int64] = [1, 1000]
    var lefts = List[List[UInt8]]()
    var rights = List[List[UInt8]]()
    try:
        hf_tok_merge_pairs(items, sizes, lefts, rights)
    except e:
        got = String(e)
    _refused("a merge part longer than its bytes", "declares more bytes than it holds", got)


def _byte_tokenizer() raises -> VocabTokenizer:
    var arena = List[UInt8]()
    var lengths = List[Int]()
    for b in range(256):  # small-loop(the byte tokens)
        arena.append(UInt8(b))
        lengths.append(1)
    return VocabTokenizer(table_from_tokens(arena, lengths), builtin_unicode_classes(), PATTERN_SPACE_LED)


def _hand_audit(index: Int, dir: String) raises:
    """The cases of the audit lane w464a (module note)."""
    var got = String("<no refusal>")
    if index == 20:
        # Reshape(x, (-1, 2**32, 2**32)): the other axes' product wraps (autograd/import_resolve.mojo `_r_reshape`)
        var inits = List[List[UInt8]]()
        var tdims: List[Int] = [3]
        var target: List[Int] = [-1, 4294967296, 4294967296]
        inits.append(onnx_tensor_i64(String("t"), tdims, target))
        var ins: List[String] = ["x", "t"]
        var xdims: List[Int] = [2]
        got = _resolve_text(dir + "/reshape.onnx", _onnx_one_node(String("Reshape"), ins^, List[OnnxAttr](), inits^,
                                                                   xdims))
        _refused("a Reshape whose other axes wrap", "larger than any memory", got)
        return
    if index == 21:
        # a training array position (autograd/program_training_checkpoint.mojo): batch 2**62 of 4 rows wraps to 0
        require(program_training_array_position_ok(0, 1, 5, 4, 0, 0), "batch 1 of 5 rows by 4 is a position")
        require(not program_training_array_position_ok(0, 2, 5, 4, 0, 0), "batch 2 of 5 rows by 4 is past the epoch")
        require(not program_training_array_position_ok(0, 4611686018427387904, 5, 4, 0, 0),
                "a batch whose product with the batch size wraps is refused")
        return
    if index == 22:
        # added ids past the vocabulary (tokenizer/vocab.mojo `added_far`): kept, decoded, no table to the largest id
        var tok = _byte_tokenizer()
        var sp_arena: List[UInt8] = [60, 97, 62, 60, 98, 62]  # "<a>" "<b>"
        var lengths: List[Int] = [3, 3]
        var ids: List[Int] = [300, 2147483647]
        var special: List[Bool] = [True, True]
        tok.set_specials(sp_arena, lengths, ids, special, List[Int]())
        require(tok.n_vocab() == 2147483648, "n_vocab is one past the largest added id")
        require(len(tok.added_of) <= 256 + 2 + 2 * 2, "the id table follows the tokens given")
        var out = List[UInt8]()
        tok.append_decoded(out, 2147483647, 0)
        tok.append_decoded(out, 97, 1)
        tok.append_decoded(out, 300, 2)
        tok.append_decoded(out, 299, 3)  # no token: nothing
        var want: List[UInt8] = [60, 98, 62, 97, 60, 97, 62]
        require(out == want, "far added ids decode to their contents")
        var text: List[UInt8] = [60, 98, 62, 120, 60, 97, 62]  # "<b>x<a>"
        var enc = tok.encode(text, True)
        require(len(enc) == 3 and enc[0] == 2147483647 and enc[2] == 300, "far added ids encode")
        var dup = _byte_tokenizer()
        var same: List[Int] = [400, 400]
        try:
            dup.set_specials(sp_arena, lengths, same, special, List[Int]())
        except e:
            got = String(e)
        _refused("two far added tokens on one id", "two added tokens share id 400", got)
        return
    if index == 23:
        # an integer ConstantOfShape of (10**12,) in a file of a few bytes: resolved, never folded at import
        var inits = List[List[UInt8]]()
        var one: List[Int] = [1]
        var big: List[Int] = [1000000000000]
        inits.append(onnx_tensor_i64(String("s"), one, big))
        var seven: List[Int] = [7]
        var attrs = List[OnnxAttr]()
        attrs.append(OnnxAttr.of_tensor(String("value"), onnx_tensor_i64(String("v"), one, seven)))
        var ins: List[String] = ["s"]
        got = _resolve_text(dir + "/cos.onnx", _onnx_one_node(String("ConstantOfShape"), ins^, attrs, inits^, one))
        require(got.startswith("ok"), "a ConstantOfShape far larger than its file resolves: " + got)
        return
    if index == 24:
        # an integer Range from the least to the largest Int64: the bounds' difference wraps (`_r_range`)
        var inits = List[List[UInt8]]()
        var scalar = List[Int]()
        var lo: List[Int] = [-9223372036854775807 - 1]
        var hi: List[Int] = [_BIG]
        var step: List[Int] = [1]
        inits.append(onnx_tensor_i64(String("a"), scalar, lo))
        inits.append(onnx_tensor_i64(String("b"), scalar, hi))
        inits.append(onnx_tensor_i64(String("d"), scalar, step))
        var ins: List[String] = ["a", "b", "d"]
        got = _resolve_text(dir + "/range.onnx", _onnx_one_node(String("Range"), ins^, List[OnnxAttr](), inits^,
                                                                scalar))
        _refused("an integer Range whose bounds' difference wraps", "does not fit this machine's memory", got)
        # a Range past the fold budget, from the same few bytes, is a valid model and resolves (no size limit)
        var inits2 = List[List[UInt8]]()
        var from0: List[Int] = [0]
        var past: List[Int] = [(1 << 24) + 5]
        inits2.append(onnx_tensor_i64(String("a"), scalar, from0))
        inits2.append(onnx_tensor_i64(String("b"), scalar, past))
        inits2.append(onnx_tensor_i64(String("d"), scalar, step))
        var ins2: List[String] = ["a", "b", "d"]
        got = _resolve_text(dir + "/range_long.onnx", _onnx_one_node(String("Range"), ins2^, List[OnnxAttr](), inits2^,
                                                                     scalar))
        require(got.startswith("ok"), "an integer Range past the fold budget resolves: " + got)
        return
    # 25: safetensors as other writers lay them out: zero-size tensors at one offset (inside another's range and at the
    # end), entries out of offset order; they load (transformer/safetensors_core.mojo `_st_spans_disjoint`)
    var path = dir + "/layouts.safetensors"
    corpus_run_write_bytes(path, _st_bytes('{"d":{"dtype":"I64","shape":[1],"data_offsets":[16,24]},'
                                           '"e":{"dtype":"F32","shape":[0],"data_offsets":[4,4]},'
                                           '"f":{"dtype":"F32","shape":[0,3],"data_offsets":[4,4]},'
                                           '"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
                                           '"g":{"dtype":"F32","shape":[0],"data_offsets":[24,24]},'
                                           '"b":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},'
                                           '"c":{"dtype":"BF16","shape":[1,2],"data_offsets":[12,16]}}'))
    var f = st_file_open(path)
    require(len(f.infos) == 7, "every tensor of the layout is admitted")
    for i in range(len(f.infos)):  # small-loop(the file's tensors)
        _ = st_file_read(f, f.infos[i].name, String("widen"))


def run_case(unit: Int) raises:
    if unit < _READERS * _PER_READER:
        _fuzz(unit)
    else:
        _hand(unit - _READERS * _PER_READER)


def _host_fixture(unit: Int) raises:
    run_case(unit)


def test_safe_input_import() raises:
    check_cases("safe_input_import", SAFE_INPUT_IMPORT_UNITS, _host_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
