# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTION ENTRY OF THE HUGGING FACE MODEL FUNCTIONS (lane LM3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md
2.7, 14 row LM3): `models.tokenizer.pattern_name`, `models.tokenizer.pretokenize`, `models.plan_for` and
`models.catalog` whole in core, with no Python (core/schema/functions/lm_models.json; the route row
core/function_rows_lm3.mojo).

  operation 0 PATTERN_NAME   address 1 the value's UTF-8 bytes (0: not a str), int 1 their count; address 0 the
                             output, int 0 its capacity; the result word the JSON's byte count: the pattern's name as
                             a JSON string, or null (bindings/tokenizer_public_native_door.mojo "vocab_pattern": a value
                             that is not an exact str, or no known spelling, is None; the spellings are the core's
                             generated table core/import_formats_table.mojo `import_tokenizer_spelling_row`, the rows
                             the Python package's PATTERNS holds)
  operation 1 PRETOKENIZE    address 1 the data (uint8, int 1 its byte count n), int 2 the pattern code (0 gpt2,
                             1 llama3, 2 qwen2: tokenizer/impl/pretokenize.mojo PATTERN_*); address 0 the boundaries
                             (int64, int 0 their capacity n + 1); the result word their count m + 1. The host cut is
                             tokenizer/impl/pretokenize.mojo `pretokenize_pattern` (the door's "vocab_cut" host route);
                             a GPU library's entry (transformer/hf_models_fn_device.mojo) runs the GPU cut instead
                             (tokenizer/gpu/pretokenize_gpu.mojo `pretokenize_gpu_into`, the door's `_cut_gpu`): every
                             device returns the same offsets (the function's docstring)
  operation 2 PLAN_FOR       address 1 the configuration's JSON text (int 1 its byte count); address 0 the output (int
                             0 its capacity); the result word the plan's JSON byte count (transformer/hf_config_plan.mojo
                             `hf_plan_for`: the door's planner, ONE BODY)
  operation 3 CATALOG        address 0 the output (int 0 its capacity); the result word the JSON's byte count: the
                             catalog's `models` list (bindings/model_catalog_native_door.mojo `_catalog_load`: the schema
                             word checked, the records as they are), from the catalog's bytes in core
                             (transformer/model_catalog_data.mojo, written by tools/ops/embed_model_catalog.py)

Typed Mojo only. MODULE STATE: none. Cost (AGENTS.md "Care"): once per public call: one copy of the caller's bytes
into the cut's list (the door's `_bytes` copies the same), the plan (a few dozen comparisons and one JSON document),
the catalog parsed once per call (28 KB). Serial by nature: one text, one configuration, one catalog per call.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_json_value import JsonDoc, JSON_ARRAY, JSON_OBJECT, json_parse, json_member, json_kind, json_write
from core.import_formats_table import import_tokenizer_spelling_row, import_tokenizer_pattern
from tokenizer.impl.pretokenize import pretokenize_pattern
from tokenizer.impl.unicode_class import builtin_unicode_classes
from transformer.hf_config_plan import hf_plan_for
from transformer.model_catalog_data import MODEL_CATALOG_JSON, MODEL_CATALOG_SCHEMA

comptime HF_MODELS_ABI = "mojolearn.models.hf.v1"
comptime HF_MODELS_OPERATIONS = "0 pattern_name -; 1 pretokenize -; 2 plan_for -; 3 catalog -; 4 verify_catalog_entry -;"
comptime HF_MODELS_OPERATION_COUNT = 5
comptime HF_MODELS_ADDRESSES = 2
comptime HF_MODELS_INTS = 3
comptime HF_MODELS_FLOATS = 0
comptime HF_OP_PATTERN_NAME = 0
comptime HF_OP_PRETOKENIZE = 1
comptime HF_OP_PLAN_FOR = 2
comptime HF_OP_CATALOG = 3
#: c_pending in the schema (refused by the reader before the entry): kept as an operation of the table so the schema
#: names a real one; the entry refuses it in the same words should a caller reach it
comptime HF_OP_VERIFY_CATALOG = 4
#: the pattern codes the schema's enum packs (tokenizer/impl/pretokenize.mojo PATTERN_GPT2 .. PATTERN_QWEN2)
comptime HF_PATTERN_COUNT = 3

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct HfModelsRequest(Copyable, Movable):
    """The request's words, read once: the two addresses and the three ints."""
    var out_at: Int
    var in_at: Int
    var capacity: Int
    var length: Int
    var word: Int

    def __init__(out self, aa: Int, na: Int, pp: Int, np: Int, nf: Int) raises:
        if na != HF_MODELS_ADDRESSES or np != HF_MODELS_INTS or nf != HF_MODELS_FLOATS or aa == 0 or pp == 0:
            raise Error("RuntimeError: models entry ABI: invalid request spans")
        var a = _IntP(unsafe_from_address=aa)
        var p = _I64P(unsafe_from_address=pp)
        self.out_at = a[0]
        self.in_at = a[1]
        self.capacity = Int(p[0])
        self.length = Int(p[1])
        self.word = Int(p[2])
        if self.capacity < 0 or self.length < 0 or (self.length > 0 and self.in_at == 0):
            raise Error("RuntimeError: models entry ABI: invalid input or output")


def hf_models_text(r: HfModelsRequest) -> String:
    """The lent text (address 1, int 1 bytes); "" for none."""
    var bytes = List[UInt8](capacity=r.length)
    var src = _U8P(unsafe_from_address=r.in_at)
    for i in range(r.length):  # small-loop(the argument's bytes, once per call)
        bytes.append(src[i])
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def hf_models_put(r: HfModelsRequest, bytes: List[UInt8], what: String) raises -> Int:
    """Copy an answer's bytes into the output (address 0, int 0 its capacity); its byte count."""
    var n = len(bytes)
    if n > r.capacity:
        raise Error("ValueError: mojolearn core: " + what + " has " + String(n) + " bytes, more than its output bound "
                    + String(r.capacity))
    if n > 0 and r.out_at == 0:
        raise Error("RuntimeError: models entry ABI: no output")
    var dst = _U8P(unsafe_from_address=r.out_at)
    for i in range(n):  # small-loop(the answer's bytes, once per call)
        dst[i] = bytes[i]
    return n


def _string_bytes(s: String) -> List[UInt8]:
    var view = s.as_bytes()
    var out = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the bytes of one short answer)
        out.append(view[i])
    return out^


def hf_pattern_name_json(r: HfModelsRequest) -> String:
    """`pattern_name(regex)` as JSON: the pattern's name as a JSON string (the names are ASCII words), or null."""
    if r.in_at == 0:
        return String("null")
    var row = import_tokenizer_spelling_row(hf_models_text(r))
    if row < 0:
        return String("null")
    return "\"" + import_tokenizer_pattern(row) + "\""


def hf_pretokenize_host(r: HfModelsRequest) raises -> Int:
    """The host cut (the door's "vocab_cut" CPU route): m + 1 boundaries into the int64 output."""
    if r.word < 0 or r.word >= HF_PATTERN_COUNT:
        raise Error("RuntimeError: models entry ABI: unknown pattern code " + String(r.word))
    var data = List[UInt8](capacity=r.length)
    var src = _U8P(unsafe_from_address=r.in_at)
    for i in range(r.length):  # small-loop(the data's bytes, once per call: the door's `_bytes` copy)
        data.append(src[i])
    var offsets = pretokenize_pattern(data, builtin_unicode_classes(), r.word)
    var m = len(offsets)
    if m > r.capacity or r.out_at == 0:
        raise Error("RuntimeError: the pre-tokenizer returned " + String(m) + " boundaries, more than its output holds")
    var dst = _I64P(unsafe_from_address=r.out_at)
    for i in range(m):  # small-loop(the m + 1 boundaries, once per call)
        dst[i] = Int64(offsets[i])
    return m


def hf_catalog_json() raises -> List[UInt8]:
    """The catalog's `models` list as JSON (`_catalog_load`: the schema word checked first)."""
    var text = String(MODEL_CATALOG_JSON)
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the catalog's bytes, once per call)
        raw.append(view[i])
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    var schema = json_member(doc, root, "schema")
    if schema < 0 or doc.text[schema] != MODEL_CATALOG_SCHEMA:
        raise Error("RuntimeError: the model catalog has an unsupported schema")
    var models = json_member(doc, root, "models")
    var dst = List[UInt8]()
    if models < 0:
        dst.append(UInt8(91))  # "[]": `py_get(doc, "models", [])`
        dst.append(UInt8(93))
        return dst^
    if json_kind(doc, models) != JSON_ARRAY:
        raise Error("TypeError: model metadata requires exact list or tuple storage")
    json_write(doc, models, dst)
    return dst^


def hf_models_common(operation: Int, r: HfModelsRequest) raises -> Int:
    """Operations 0, 2 and 3 (the same on every column); -1 for operation 1, which the column's entry runs."""
    if operation == HF_OP_PATTERN_NAME:
        return hf_models_put(r, _string_bytes(hf_pattern_name_json(r)), "pattern_name's answer")
    if operation == HF_OP_PLAN_FOR:
        return hf_models_put(r, hf_plan_for(hf_models_text(r)), "the model plan")
    if operation == HF_OP_CATALOG:
        return hf_models_put(r, hf_catalog_json(), "the model catalog")
    if operation == HF_OP_PRETOKENIZE:
        return -1
    if operation == HF_OP_VERIFY_CATALOG:
        raise Error("NotImplementedError: mojolearn core C API: models.verify_catalog_entry imports the exported ONNX "
                    "artifact (or takes a GraphIR) and runs it as an imported program: import_model, "
                    "importers.onnx.read (lane NN2b) and ImportedProgram (lane NN1) are not served by this library "
                    "yet; it is served when they are")
    raise Error("RuntimeError: models entry: unknown operation " + String(operation))


def hf_models_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry on the CPU column (module note). The result word: the answer's byte or element count."""
    try:
        var r = HfModelsRequest(aa, na, pp, np, nf)
        var n = hf_models_common(operation, r)
        if n < 0:
            n = hf_pretokenize_host(r)
        if result:
            _IntP(unsafe_from_address=result)[] = n
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
