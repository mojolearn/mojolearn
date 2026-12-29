# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed planning of a causal model configuration (RUN, no Python).

`causal_config_plan` decides a `ModelPlan` from the consumed configuration
fields: the family refusals by name, the integer and number checks, the
attention head arithmetic, the block options, the Mamba profile constants
and the phi3 fused-projection row split. `causal_layer_weights` expands one
layer's checkpoint names; `causal_checkpoint_names` enumerates every
checkpoint name of a plan in insertion order without duplicates.

The boundary door (`bindings/causal_model_config_door.mojo`) is UNPACK and
PACK: it reads each consumed field of the captured configuration once into a
`CausalConfigValue` (its exact JSON type, value and truth), and builds the
Python plan from the `CausalConfigPlan` this file returns. A refusal by name
is returned as words (`refused`, field, reason) because its message quotes
the Python repr of the field's value, which PACK renders.

CORE HOME (lane LM3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.7, 14
row LM3): this file was bindings/causal_model_config_run.mojo (moved whole by
`git mv`, ONE BODY: the Python door imports it from here through the shim of
that name, the C library's `models.plan_for` below). The second half of this
file is the planner's C form with no Python: the configuration is a JSON
document parsed by the core (core/native_json_value.mojo), its consumed fields
read into the same `CausalConfigRequest` the door's `_config_request` fills
(`hf_plan_request`, the door's UNPACK as typed Mojo), the layer tables and the
byte-LM fixed fields typed from the core's generated import tables
(core/import_formats_table.mojo, the rows the Python package's
`_import_formats` holds: no second copy), the refusal rendered with Python's
repr of the field's value (`hf_py_repr`), and the plan written as JSON
(`hf_plan_json`: the ModelPlan fields in the door's PACK order).

Parallel plan: none. One configuration is planned per model construction and
each step reads the previous step's words (serial by nature, a few dozen
comparisons); the checkpoint name enumeration is a dedupe in insertion order,
one pass over layers x entries.
"""
from std.collections import Set
from std.collections.string import chr
from std.math import inf
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
    json_parse, json_member, json_kind, json_count, json_item, json_string, json_truthy, json_number_int,
    json_add_null, json_add_bool, json_add_int, json_add_number, json_add_string, json_add_array, json_add_object,
    json_push, json_put, json_write,
)
from core.json_schema_value import json_integer_token
from core.member_schema_text import schema_float_repr, schema_parse_float
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
from transformer.rope_scaling_words import (
    ROPE_SCALING_TYPES, rope_scaling_at, rope_scaling_node, rope_scaling_number, rope_scaling_type, rope_scaling_whole,
)
from core.py_str_repr import py_str_repr
from core.import_formats_table import (
    IMPORT_VALUE_ABSENT, IMPORT_VALUE_NONE, IMPORT_VALUE_BOOL, IMPORT_VALUE_INT, IMPORT_VALUE_FLOAT,
    IMPORT_VALUE_TEXT, IMPORT_HF_OPTION_ROWS, IMPORT_HF_LAYER_TABLES, IMPORT_BYTE_LM_FORMAT,
    IMPORT_BYTE_LM_TOKENIZER, IMPORT_BYTE_LM_NOTE, IMPORT_BYTE_LM_FIXED_ROWS, IMPORT_BYTE_LM_LAYER_ROWS,
    import_hf_row, import_hf_tokenizer, import_hf_note, import_hf_option, import_hf_default_kind,
    import_hf_default_int, import_hf_default_float, import_hf_default_text, import_hf_layer_entries,
    import_hf_layer_key, import_hf_layer_name, import_byte_lm_fixed, import_byte_lm_fixed_kind,
    import_byte_lm_fixed_int, import_byte_lm_fixed_float, import_byte_lm_fixed_text, import_byte_lm_layer_key,
    import_byte_lm_layer_name,
)

comptime CONFIG_ABSENT = 0
comptime CONFIG_NULL = 1
comptime CONFIG_BOOL = 2
comptime CONFIG_INT = 3
comptime CONFIG_FLOAT = 4
comptime CONFIG_STR = 5
comptime CONFIG_OTHER = 6

# Layer tables connected at import (`config.py` `_NATIVE_CONTEXT`).
comptime CONFIG_TABLE_LLAMA = 0
comptime CONFIG_TABLE_QKV_BIAS = 1
comptime CONFIG_TABLE_QK_NORM = 2
comptime CONFIG_TABLE_MAMBA1 = 3
comptime CONFIG_TABLE_MAMBA2 = 4
comptime CONFIG_TABLE_BYTE = 5


struct CausalConfigValue(Copyable, Movable):
    """One configuration field as UNPACK read it: its exact JSON type (`tag`),
    its integer / number / text value and its Python truth."""
    var tag: Int
    var i: Int
    var f: Float64
    var s: String
    var truthy: Bool

    def __init__(out self):
        self.tag = CONFIG_ABSENT
        self.i = 0
        self.f = 0.0
        self.s = String()
        self.truthy = False

    def __init__(out self, tag: Int, i: Int, f: Float64, var s: String, truthy: Bool):
        self.tag = tag
        self.i = i
        self.f = f
        self.s = s^
        self.truthy = truthy

    def present(self) -> Bool:
        """Python `data.get(field) is not None`."""
        return self.tag != CONFIG_ABSENT and self.tag != CONFIG_NULL

    def numeric(self) -> Bool:
        return self.tag == CONFIG_BOOL or self.tag == CONFIG_INT or self.tag == CONFIG_FLOAT


def config_equal_int(v: CausalConfigValue, n: Int) -> Bool:
    """Python `v == n` for a JSON value and an int (bool and float compare by value)."""
    if v.tag == CONFIG_BOOL or v.tag == CONFIG_INT:
        return v.i == n
    if v.tag == CONFIG_FLOAT:
        return v.f == Float64(n)
    return False


def config_equal(a: CausalConfigValue, b: CausalConfigValue) -> Bool:
    """Python `a == b` for two JSON scalars (lists and dicts never equal a scalar)."""
    if a.numeric() and b.numeric():
        if a.tag != CONFIG_FLOAT and b.tag != CONFIG_FLOAT:
            return a.i == b.i
        return a.f == b.f
    if a.tag == CONFIG_STR and b.tag == CONFIG_STR:
        return a.s == b.s
    if a.tag == CONFIG_NULL and b.tag == CONFIG_NULL:
        return True
    return False


struct CausalLayerEntry(Copyable, Movable):
    """One `(block_key, checkpoint_name, row_slice_or_None)` layer map entry."""
    var key: String
    var name: String
    var has_rows: Bool
    var begin: Int
    var end: Int

    def __init__(out self, var key: String, var name: String, has_rows: Bool, begin: Int, end: Int):
        self.key = key^
        self.name = name^
        self.has_rows = has_rows
        self.begin = begin
        self.end = end


@fieldwise_init
struct CausalFixedField(Copyable, Movable):
    """A byte-LM config field and the one value the stack spells."""
    var name: String
    var value: CausalConfigValue


struct CausalConfigTables(Defaultable, Movable):
    """The static layer tables and byte-LM fixed fields, typed once at connect."""
    var tables: List[List[CausalLayerEntry]]
    var byte_fixed: List[CausalFixedField]

    def __init__(out self):
        self.tables = List[List[CausalLayerEntry]]()
        for _ in range(6):  # small-loop(the six connected layer tables)
            self.tables.append(List[CausalLayerEntry]())
        self.byte_fixed = List[CausalFixedField]()


struct CausalConfigRequest(Movable):
    """The consumed fields of one configuration, read once by UNPACK.

    `fields` holds every consumed name of `source` (the configuration, or
    for the byte-LM format its renamed HF view); `fixed_got` the byte-LM
    fixed names as the configuration spells them; `present` the names whose
    key exists (for gemma's `hidden_activation` choice)."""
    var model_type: String
    var byte_lm: Bool
    var fields: Dict[String, CausalConfigValue]
    var fixed_got: Dict[String, CausalConfigValue]
    var hidden_activation_key: Bool
    var layer_kinds: Int
    var dt_limit_given: Bool
    var dt_lo: Float64
    var dt_hi: Float64
    # the rotary dict as a DICT value, and the field it came from (`_hf_rope_node`)
    var rope_given: Bool
    var rope_field: String
    var rope: SchemaValue

    def __init__(out self):
        self.rope_given = False
        self.rope_field = String()
        self.rope = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String())
        self.model_type = String()
        self.byte_lm = False
        self.fields = Dict[String, CausalConfigValue]()
        self.fixed_got = Dict[String, CausalConfigValue]()
        self.hidden_activation_key = False
        self.layer_kinds = 0
        self.dt_limit_given = False
        self.dt_lo = 0.0
        self.dt_hi = 0.0

    def get(self, name: String) -> CausalConfigValue:
        var found = self.fields.get(name)
        if found:
            return found.value().copy()
        return CausalConfigValue()


struct CausalConfigPlan(Movable):
    """The plan words PACK publishes as the `ModelPlan` fields."""
    var refused: Bool
    var refuse_field: String
    var refuse_why: String
    # When set, PACK appends repr(source.get(refuse_suffix_field)) + ")" to the reason.
    var refuse_suffix_field: String
    var kind: String
    var transformer: Bool
    var n_layers: Int
    var d_model: Int
    var n_heads: Int
    var n_kv_heads: Int
    var head_dim: Int
    var intermediate: Int
    var vocab_size: Int
    var tied: Bool
    var norm_eps: Float64
    var max_positions: Int
    # Block options (transformer): -1 publishes None.
    var opt_n_kv_heads: Int
    var opt_head_dim: Int
    var window: Int
    var rope_theta: Float64
    var qkv_bias: Bool
    var mlp_bias: Bool
    var qk_norm: Bool
    # The rotary scaling ("" none): its type, the trained length and the factor written over the dict's own (0: not), and
    # the rotated columns of a head (-1: all).
    var rope_type: String
    var rope_original: Int
    var rope_factor: Float64
    var rope_dim: Int
    # Block kwargs (Mamba-2).
    var has_dt_limit: Bool
    var dt_lo: Float64
    var dt_hi: Float64
    var layer_map: List[CausalLayerEntry]
    var embed_name: String
    var norm_name: String
    var has_norm_name: Bool
    var head_name: String
    var has_head_name: Bool

    def __init__(out self):
        self.refused = False
        self.refuse_field = String()
        self.refuse_why = String()
        self.refuse_suffix_field = String()
        self.kind = String()
        self.transformer = False
        self.n_layers = 0
        self.d_model = 0
        self.n_heads = 0
        self.n_kv_heads = 0
        self.head_dim = 0
        self.intermediate = 0
        self.vocab_size = 0
        self.tied = False
        self.norm_eps = 0.0
        self.max_positions = 0
        self.opt_n_kv_heads = -1
        self.opt_head_dim = -1
        self.window = 0
        self.rope_theta = 0.0
        self.qkv_bias = False
        self.mlp_bias = False
        self.qk_norm = False
        self.rope_type = String()
        self.rope_original = 0
        self.rope_factor = 0.0
        self.rope_dim = -1
        self.has_dt_limit = False
        self.dt_lo = 0.0
        self.dt_hi = 0.0
        self.layer_map = List[CausalLayerEntry]()
        self.embed_name = String()
        self.norm_name = String()
        self.has_norm_name = False
        self.head_name = String()
        self.has_head_name = False

    def refuse(mut self, field: String, why: String, suffix_field: String):
        self.refused = True
        self.refuse_field = field
        self.refuse_why = why
        self.refuse_suffix_field = suffix_field

    def refuse(mut self, field: String, why: String):
        self.refuse(field, why, String())


def _config_int(r: CausalConfigRequest, field: String, default: Int, has_default: Bool) raises -> Int:
    # `_config_int` of the door before this split: an absent field takes the
    # default; a null or absent-without-default field is required; the value
    # must be an exact int (a bool is refused).
    var v = r.get(field)
    if v.tag == CONFIG_ABSENT and has_default:
        return default
    if v.tag == CONFIG_ABSENT or v.tag == CONFIG_NULL:
        raise Error("model config: " + field + ": the field is required and the config lacks it")
    if v.tag != CONFIG_INT:
        raise Error("model config: " + field + ": an integer is required")
    return v.i


def _config_int(r: CausalConfigRequest, field: String) raises -> Int:
    return _config_int(r, field, 0, False)


def _config_number(r: CausalConfigRequest, field: String, default: Float64) raises -> Float64:
    var v = r.get(field)
    if v.tag == CONFIG_ABSENT:
        return default
    if v.tag == CONFIG_INT:
        return Float64(v.i)
    if v.tag == CONFIG_FLOAT:
        return v.f
    raise Error("model config: " + field + " requires a number")


def _config_truth(r: CausalConfigRequest, field: String, default: Bool) -> Bool:
    var v = r.get(field)
    if v.tag == CONFIG_ABSENT:
        return default
    return v.truthy


def _config_text_is(r: CausalConfigRequest, field: String, default: String, a: String, b: String) -> Bool:
    # Python `String(data.get(field, default)) in (a, b)`: only a JSON string can spell a or b.
    var v = r.get(field)
    if v.tag == CONFIG_ABSENT:
        return default == a or default == b
    return v.tag == CONFIG_STR and (v.s == a or v.s == b)


def _config_fixed(r: CausalConfigRequest, mut plan: CausalConfigPlan, names: List[String], values: List[Int]) -> Bool:
    for i in range(len(names)):  # small-loop(fixed config field words)
        var v = r.get(names[i])
        if v.tag != CONFIG_ABSENT and not config_equal_int(v, values[i]):
            plan.refuse(names[i], "fixed at " + String(values[i]))
            return False
    return True


def _config_rope(r: CausalConfigRequest, mut plan: CausalConfigPlan, maxpos: Int, mut theta: Float64) raises -> Bool:
    """The configuration's rotary scaling (`rope_scaling`, or `rope_parameters`, which holds the base too) into the plan,
    with what Hugging Face takes from beside the dict: the trained length of dynamic and yarn is max_position_embeddings
    where the dict names none, and of longrope the configuration's own original_max_position_embeddings, whose ratio to
    max_position_embeddings is then its factor. False: refused. A dynamic model is planned for the length its factor
    names, max_position_embeddings x factor, for its table grows with a sequence past the trained length. Provenance:
    transformer/PROVENANCE.md."""
    if not r.rope_given:
        return True
    ref dict = r.rope
    if rope_scaling_at(dict, "rope_theta") >= 0:
        theta = rope_scaling_number(dict, "rope_theta", "rope_theta")
    if rope_scaling_at(dict, "type") < 0 and rope_scaling_at(dict, "rope_type") < 0:
        if r.rope_field == "rope_parameters":
            return True  # (the base alone: the default rotary)
        plan.refuse(r.rope_field, "it names no 'rope_type'")
        return False
    var kind = rope_scaling_type(dict)
    if kind == "default":
        return True
    if kind == "su" or (kind == "yarn" and r.model_type == "phi3"):
        kind = "longrope"  # (its two older names in Phi-3's files)
    if kind != "linear" and kind != "llama3" and kind != "dynamic" and kind != "yarn" and kind != "longrope":
        plan.refuse(r.rope_field, "the rotary scalings served are " + String(ROPE_SCALING_TYPES))
        return False
    var stated = r.get("original_max_position_embeddings")
    var original = maxpos
    if rope_scaling_at(dict, "original_max_position_embeddings") >= 0:
        original = rope_scaling_whole(dict, "original_max_position_embeddings")
    elif kind == "longrope" and stated.tag == CONFIG_INT:
        original = stated.i
    if original < 1:
        plan.refuse("original_max_position_embeddings", "a positive length is required")
        return False
    plan.rope_type = kind.copy()
    if kind == "dynamic" or kind == "yarn" or kind == "longrope":
        plan.rope_original = original
    if kind == "longrope":
        if stated.tag == CONFIG_INT or rope_scaling_at(dict, "factor") < 0:
            plan.rope_factor = Float64(maxpos) / Float64(original)
    elif kind == "dynamic" and original == maxpos:
        var stretched = rope_scaling_number(dict, "factor", "rope_scaling factor") * Float64(maxpos)
        if stretched >= Float64(maxpos) and stretched < 2147483648.0:
            plan.max_positions = Int(stretched)
    return True


def _config_transformer(r: CausalConfigRequest, tables: CausalConfigTables, mut plan: CausalConfigPlan) raises:
    var mt = r.model_type
    for field in [String("num_local_experts"), String("num_experts"), String("num_experts_per_tok"), String("n_routed_experts")]:  # small-loop(the four mixture-of-experts field names)
        var v = r.get(field)
        if v.present() and not config_equal_int(v, 0) and not config_equal_int(v, 1):
            plan.refuse(field, "mixture of experts")
            return
    var rt = r.get("rope_type")
    if rt.tag != CONFIG_ABSENT and rt.tag != CONFIG_NULL and not (rt.tag == CONFIG_STR and rt.s == "default"):
        plan.refuse("rope_type", "default only")
        return
    if not _config_text_is(r, "hidden_act", "silu", "silu", "swish"):
        plan.refuse("hidden_act", "requires silu/swish SwiGLU")
        return
    if _config_truth(r, "use_sliding_window", False):
        plan.refuse("use_sliding_window", "sliding-window-alternating layers (max_window_layers=", "max_window_layers")
        return
    if r.layer_kinds > 1:
        raise Error("model config: layer_types requests alternating attention kinds")
    var dm = _config_int(r, "hidden_size")
    var nh = _config_int(r, "num_attention_heads")
    var n_kv = _config_int(r, "num_key_value_heads", nh, True)
    if dm < 1 or nh < 1 or n_kv < 1:
        raise Error("model config: hidden_size and attention head counts must be positive")
    var hd_field = r.get("head_dim")
    var hd: Int
    if hd_field.tag == CONFIG_ABSENT or hd_field.tag == CONFIG_NULL:
        hd = dm // nh
    elif hd_field.tag != CONFIG_INT:
        raise Error("model config: head_dim: an integer is required")
    else:
        hd = hd_field.i
    if nh * hd != dm:
        raise Error("model config: head_dim * num_attention_heads must equal hidden_size")
    if nh % n_kv != 0:
        plan.refuse("num_key_value_heads", "num_attention_heads is not a multiple of it (must divide num_attention_heads)")
        return
    if hd % 2 != 0:
        raise Error("model config: head_dim must be even")
    var inter = _config_int(r, "intermediate_size")
    var layers = _config_int(r, "num_hidden_layers")
    var vocab = _config_int(r, "vocab_size")
    var eps = _config_number(r, "rms_norm_eps", 1e-6)
    var theta = _config_number(r, "rope_theta", 10000.0)
    var window_value = r.get("sliding_window")
    var window = 0
    if window_value.tag == CONFIG_INT:
        window = window_value.i
    elif window_value.tag != CONFIG_ABSENT and window_value.tag != CONFIG_NULL:
        raise Error("model config: sliding_window requires an integer width or null")
    if window < 0:
        raise Error("model config: sliding_window requires an integer width or null")
    var bias = _config_truth(r, "attention_bias", mt == "qwen2")
    var mlp_bias = _config_truth(r, "mlp_bias", False)
    var dropout = r.get("attention_dropout")
    if dropout.tag != CONFIG_ABSENT and dropout.tag != CONFIG_NULL and (not dropout.numeric() or dropout.f != 0):
        raise Error("model config: attention_dropout must be zero: inference has no dropout")
    var tied = _config_truth(r, "tie_word_embeddings", False)
    var maxpos = _config_int(r, "max_position_embeddings", 8192, True)
    plan.max_positions = maxpos
    if not _config_rope(r, plan, maxpos, theta):
        return
    var rotated = _config_number(r, "partial_rotary_factor", 1.0) if r.get("partial_rotary_factor").present() else 1.0
    if rotated != 1.0:
        plan.rope_dim = Int(Float64(hd) * rotated)
        if plan.rope_dim < 2 or plan.rope_dim > hd or plan.rope_dim % 2 != 0:
            plan.refuse("partial_rotary_factor", "it must rotate an even number of head_dim's columns, at least 2")
            return
    plan.transformer = True
    plan.kind = "transformer"
    plan.n_layers = layers
    plan.d_model = dm
    plan.n_heads = nh
    plan.n_kv_heads = n_kv
    plan.head_dim = hd
    plan.intermediate = inter
    plan.vocab_size = vocab
    plan.tied = tied
    plan.norm_eps = eps
    plan.opt_n_kv_heads = n_kv if n_kv != nh else -1
    plan.opt_head_dim = hd if hd != dm // nh else -1
    plan.window = window
    plan.rope_theta = theta
    plan.qkv_bias = bias
    plan.mlp_bias = mlp_bias
    plan.qk_norm = mt == "qwen3"
    plan.layer_map = tables.tables[CONFIG_TABLE_LLAMA].copy()
    if bias:
        plan.layer_map.extend(tables.tables[CONFIG_TABLE_QKV_BIAS].copy())
    if mt == "qwen3":
        plan.layer_map.extend(tables.tables[CONFIG_TABLE_QK_NORM].copy())
    plan.embed_name = "model.embed_tokens.weight"
    plan.norm_name = "model.norm.weight"
    plan.has_norm_name = True
    plan.has_head_name = not tied
    plan.head_name = "lm_head.weight"


def _config_mamba(r: CausalConfigRequest, tables: CausalConfigTables, mut plan: CausalConfigPlan) raises:
    var two = r.model_type == "mamba2"
    var dm = _config_int(r, "hidden_size")
    var layers = _config_int(r, "num_hidden_layers")
    var vocab = _config_int(r, "vocab_size")
    if not _config_fixed(r, plan, ["state_size", "conv_kernel", "expand", "use_bias", "use_conv_bias"],
                         [128 if two else 16, 4, 2, 0, 1]):
        return
    if two:
        if not _config_fixed(r, plan, ["head_dim", "n_groups", "chunk_size", "rms_norm"], [64, 1, 256, 1]):
            return
        if _config_truth(r, "norm_before_gate", False):
            raise Error("model config: norm_before_gate must be false")
        if dm % 32 != 0:
            plan.refuse("hidden_size", "must be a multiple of 32")
            return
        var nh = r.get("num_heads")
        if nh.present() and not config_equal_int(nh, 2 * dm // 64):
            raise Error("model config: num_heads must equal expand*hidden_size/head_dim")
        plan.has_dt_limit = True
        if r.dt_limit_given:
            plan.dt_lo = r.dt_lo
            plan.dt_hi = r.dt_hi
        else:
            plan.dt_lo = 0.0
            plan.dt_hi = inf[DType.float64]()  # Python float("inf")
    else:
        var rank = r.get("time_step_rank")
        var auto = rank.tag == CONFIG_ABSENT or (rank.tag == CONFIG_STR and rank.s == "auto")
        if not auto and not config_equal_int(rank, (dm + 15) // 16):
            raise Error("model config: time_step_rank must be auto or ceil(hidden_size/16)")
        if not _config_text_is(r, "hidden_act", "silu", "silu", "silu"):
            raise Error("model config: hidden_act requires silu")
    var eps = _config_number(r, "layer_norm_epsilon", 1e-5)
    if eps != 1e-5:
        plan.refuse("layer_norm_epsilon", "fixed at 1e-5")
        return
    var tied = _config_truth(r, "tie_word_embeddings", True)
    plan.transformer = False
    plan.kind = "mamba2" if two else "mamba1"
    plan.n_layers = layers
    plan.d_model = dm
    plan.vocab_size = vocab
    plan.tied = tied
    plan.norm_eps = eps
    plan.layer_map = tables.tables[CONFIG_TABLE_MAMBA2 if two else CONFIG_TABLE_MAMBA1].copy()
    plan.embed_name = "backbone.embeddings.weight"
    plan.norm_name = "backbone.norm_f.weight"
    plan.has_norm_name = True
    plan.has_head_name = not tied
    plan.head_name = "lm_head.weight"


def _config_phi3(r: CausalConfigRequest, mut plan: CausalConfigPlan) raises:
    var original = r.get("original_max_position_embeddings")
    if plan.rope_type != "longrope" and original.present() and not config_equal_int(original, plan.max_positions):
        raise Error("model config: original_max_position_embeddings requests longrope extended context")
    var qr = plan.n_heads * plan.head_dim
    var kr = plan.n_kv_heads * plan.head_dim
    var it = plan.intermediate
    for ref entry in plan.layer_map:  # driver-loop: over model layer descriptors
        var key = entry.key
        var begin = -1
        var end = -1
        if key == "q_proj.weight" or key == "k_proj.weight" or key == "v_proj.weight":
            entry.name = "model.layers.{i}.self_attn.qkv_proj.weight"
            begin = 0 if key == "q_proj.weight" else (qr if key == "k_proj.weight" else qr + kr)
            end = qr if key == "q_proj.weight" else (qr + kr if key == "k_proj.weight" else qr + 2 * kr)
        elif key == "gate_proj.weight" or key == "up_proj.weight":
            entry.name = "model.layers.{i}.mlp.gate_up_proj.weight"
            begin = 0 if key == "gate_proj.weight" else it
            end = it if key == "gate_proj.weight" else 2 * it
        if begin >= 0:
            entry.has_rows = True
            entry.begin = begin
            entry.end = end


def causal_config_plan(r: CausalConfigRequest, tables: CausalConfigTables) raises -> CausalConfigPlan:
    """Plan one admitted configuration (model_type and family row already admitted)."""
    var plan = CausalConfigPlan()
    var mt = r.model_type
    if mt == "gemma2":
        for field in [String("attn_logit_softcapping"), String("final_logit_softcapping"), String("query_pre_attn_scalar")]:  # small-loop(the three fixed gemma2 field names)
            if r.get(field).present():
                plan.refuse(field, "unsupported for gemma2")
                return plan^
    if mt == "gemma" or mt == "gemma2":
        plan.refuse("hidden_activation" if r.hidden_activation_key else "hidden_act", "unsupported GeGLU, RMSNorm offset and embedding scale")
        return plan^
    if r.byte_lm:
        for ref fixed in tables.byte_fixed:  # small-loop(the fixed byte-LM config fields)
            var got = r.fixed_got.get(fixed.name)
            if got and got.value().tag != CONFIG_ABSENT and not config_equal(got.value(), fixed.value):
                raise Error("model config: byte-LM " + fixed.name + " differs from required value")
        _config_transformer(r, tables, plan)
        if plan.refused:
            return plan^
        plan.layer_map = tables.tables[CONFIG_TABLE_BYTE].copy()
        plan.embed_name = "embed"
        plan.has_norm_name = False
        plan.head_name = "lm_head"
        plan.has_head_name = True
    elif mt == "mamba" or mt == "mamba2":
        _config_mamba(r, tables, plan)
    else:
        _config_transformer(r, tables, plan)
        if not plan.refused and mt == "phi3":
            _config_phi3(r, plan)
    return plan^


def causal_layer_weights(entries: List[CausalLayerEntry], layer: Int) -> List[CausalLayerEntry]:
    """One layer's `(block_key, checkpoint_name, rows)` entries, `{i}` replaced by `layer`."""
    var result = List[CausalLayerEntry](capacity=len(entries))
    var index = String(layer)
    for ref entry in entries:  # driver-loop: expand admitted checkpoint names for one model layer
        result.append(CausalLayerEntry(entry.key, entry.name.replace("{i}", index), entry.has_rows, entry.begin, entry.end))
    return result^


def causal_checkpoint_names(outer: List[String], entries: List[CausalLayerEntry], n_layers: Int) -> List[String]:
    """Every checkpoint name of a plan: the outer names, then each layer's, first occurrence kept."""
    var names = List[String]()
    var seen = Set[String]()
    for ref name in outer:  # small-loop(three outer checkpoint weight names)
        names.append(name)
        seen.add(name)
    for i in range(n_layers):  # driver-loop: enumerate complete model checkpoint names
        var index = String(i)
        for ref entry in entries:  # driver-loop: deduplicate native checkpoint names in insertion order
            var name = entry.name.replace("{i}", index)
            if name not in seen:
                seen.add(name)
                names.append(name^)
    return names^


# =====================================================================================================================
# THE C FORM OF `models.plan_for` (lane LM3, 2026-12-07): the door's UNPACK and PACK
# (bindings/causal_model_config_door.mojo `model_plan_for_binding`, `_config_request`, `_config_value`,
# `_config_refusal`, `_config_plan_fields`) as typed Mojo over a JSON document, with no Python object.
# =====================================================================================================================

#: The exception class of every planner refusal (the door's op 6 raises its errors as the connected
#: `UnsupportedModel`, a ValueError: bindings/causal_model_config_door.mojo:614-618)
comptime HF_UNSUPPORTED = "UnsupportedModel: "
#: the byte-LM view's names: the HF field the planner reads <- the byte-LM config field (door :562-563)
comptime _HF_BYTE_FIELDS = 10


def _hf_byte_target(i: Int) -> String:
    if i == 0:
        return String("hidden_size")
    if i == 1:
        return String("num_attention_heads")
    if i == 2:
        return String("num_key_value_heads")
    if i == 3:
        return String("head_dim")
    if i == 4:
        return String("intermediate_size")
    if i == 5:
        return String("num_hidden_layers")
    if i == 6:
        return String("vocab_size")
    if i == 7:
        return String("rms_norm_eps")
    if i == 8:
        return String("rope_theta")
    return String("max_position_embeddings")


def _hf_byte_source(i: Int) -> String:
    if i == 0:
        return String("d_model")
    if i == 1:
        return String("n_heads")
    if i == 2:
        return String("n_kv")
    if i == 3:
        return String("head_dim")
    if i == 4:
        return String("intermediate")
    if i == 5:
        return String("n_layers")
    if i == 6:
        return String("vocab_size")
    if i == 7:
        return String("rms_norm_eps")
    if i == 8:
        return String("rope_theta")
    return String("max_position_embeddings")


def _hf_token_float(token: String) -> Float64:
    """A float token's value, read as Python's float() reads the text json.loads hands it."""
    return schema_parse_float(token).number


def hf_import_value(kind: Int, i: Int, f: Float64, s: String) -> CausalConfigValue:
    """A value of the generated import tables (IMPORT_VALUE_*: the CONFIG_* numbering) as the door's
    `_config_value` types the same Python value."""
    if kind == IMPORT_VALUE_NONE:
        return CausalConfigValue(CONFIG_NULL, 0, 0.0, String(), False)
    if kind == IMPORT_VALUE_BOOL:
        return CausalConfigValue(CONFIG_BOOL, i, Float64(i), String(), i != 0)
    if kind == IMPORT_VALUE_INT:
        return CausalConfigValue(CONFIG_INT, i, Float64(i), String(), i != 0)
    if kind == IMPORT_VALUE_FLOAT:
        return CausalConfigValue(CONFIG_FLOAT, 0, f, String(), f != 0)
    if kind == IMPORT_VALUE_TEXT:
        return CausalConfigValue(CONFIG_STR, 0, 0.0, s.copy(), s.byte_length() > 0)
    return CausalConfigValue()


def hf_config_tables() -> CausalConfigTables:
    """The planner's layer tables and byte-LM fixed fields from the core's generated import tables (the rows
    config.py hands the door at connect, from the same generated data). Once per plan."""
    var t = CausalConfigTables()
    for table in range(IMPORT_HF_LAYER_TABLES):  # small-loop(the five HF layer tables, CONFIG_TABLE_* order)
        for e in range(import_hf_layer_entries(table)):  # small-loop(one layer table's entries)
            t.tables[table].append(CausalLayerEntry(import_hf_layer_key(table, e), import_hf_layer_name(table, e),
                                                    False, 0, 0))
    for e in range(IMPORT_BYTE_LM_LAYER_ROWS):  # small-loop(the byte-LM layer table)
        t.tables[CONFIG_TABLE_BYTE].append(CausalLayerEntry(import_byte_lm_layer_key(e), import_byte_lm_layer_name(e),
                                                            False, 0, 0))
    for row in range(IMPORT_BYTE_LM_FIXED_ROWS):  # small-loop(the fixed byte-LM config fields)
        t.byte_fixed.append(CausalFixedField(import_byte_lm_fixed(row), hf_import_value(
            import_byte_lm_fixed_kind(row), import_byte_lm_fixed_int(row), import_byte_lm_fixed_float(row),
            import_byte_lm_fixed_text(row))))
    return t^


def hf_json_value(doc: JsonDoc, node: Int) -> CausalConfigValue:
    """The door's `_config_value` of one JSON node (-1: the key is absent): its exact JSON type, value and Python
    truth. A list or an object is CONFIG_OTHER (truth: not empty)."""
    if node < 0:
        return CausalConfigValue()
    var kind = doc.kind[node]
    if kind == JSON_NULL:
        return CausalConfigValue(CONFIG_NULL, 0, 0.0, String(), False)
    if kind == JSON_TRUE or kind == JSON_FALSE:
        var b = kind == JSON_TRUE
        return CausalConfigValue(CONFIG_BOOL, Int(b), Float64(Int(b)), String(), b)
    if kind == JSON_NUMBER:
        ref token = doc.text[node]
        if json_integer_token(token):
            try:
                var i = json_number_int(doc, node)
                return CausalConfigValue(CONFIG_INT, i, Float64(i), String(), i != 0)
            except:
                pass  # an integer past int64: Python keeps it exact; read as its float (no planner field takes one)
        var f = _hf_token_float(token)
        return CausalConfigValue(CONFIG_FLOAT, 0, f, String(), f != 0)
    if kind == JSON_STRING:
        var s = doc.text[node].copy()
        var truthy = s.byte_length() > 0
        return CausalConfigValue(CONFIG_STR, 0, 0.0, s^, truthy)
    return CausalConfigValue(CONFIG_OTHER, 0, 0.0, String(), json_count(doc, node) > 0)


struct HfPlanSource(Movable):
    """The parsed configuration and the view the planner reads (`source` of the door: the configuration itself, or
    for the byte-LM format its fields under their HF names, door :557-568). `false_node` is the view's
    tie_word_embeddings=False of the byte-LM format."""
    var doc: JsonDoc
    var root: Int
    var byte_lm: Bool
    var model_type: String
    var false_node: Int

    def __init__(out self):
        self.doc = JsonDoc()
        self.root = -1
        self.byte_lm = False
        self.model_type = String()
        self.false_node = -1

    def data(self, name: String) -> Int:
        """`data[name]`'s node in the configuration itself, -1 absent."""
        return json_member(self.doc, self.root, name)

    def source(self, name: String) -> Int:
        """`source[name]`'s node, -1 absent (the byte-LM view holds only the renamed fields whose value is not
        None, and tie_word_embeddings=False)."""
        if not self.byte_lm:
            return json_member(self.doc, self.root, name)
        if name == "tie_word_embeddings":
            return self.false_node
        for i in range(_HF_BYTE_FIELDS):  # small-loop(the ten renamed byte-LM fields)
            if _hf_byte_target(i) == name:
                var node = json_member(self.doc, self.root, _hf_byte_source(i))
                if node >= 0 and self.doc.kind[node] == JSON_NULL:
                    return -1
                return node
        return -1


def hf_plan_source(text: String) raises -> HfPlanSource:
    """UNPACK of a configuration's JSON text (the dict an HFConfig holds; door :539-568): the document, whether it
    is the byte-LM format, its model_type, and the family row check, in the door's order and words."""
    var src = HfPlanSource()
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the configuration's bytes, once per plan)
        raw.append(view[i])
    try:
        src.root = json_parse(src.doc, raw)
    except error:
        raise Error("ValueError: plan_for: the config is not JSON text (" + String(error) + ")")
    if src.doc.kind[src.root] != JSON_OBJECT:
        raise Error("TypeError: model metadata requires an exact dictionary")
    var mt = src.data("model_type")
    var fmt = src.data("format")
    var mt_none = mt < 0 or src.doc.kind[mt] == JSON_NULL
    var fmt_byte = fmt >= 0 and src.doc.kind[fmt] == JSON_STRING and src.doc.text[fmt] == IMPORT_BYTE_LM_FORMAT
    src.byte_lm = mt_none and fmt_byte
    if not src.byte_lm and (mt < 0 or src.doc.kind[mt] != JSON_STRING):
        raise Error(String(HF_UNSUPPORTED) + "model config has no string model_type")
    src.model_type = String("mojolearn-byte-lm") if src.byte_lm else src.doc.text[mt].copy()
    if not src.byte_lm and import_hf_row(src.model_type) < 0:
        raise Error(String(HF_UNSUPPORTED) + "model_type '" + src.model_type + "' is not in the option matrix")
    if src.byte_lm:
        src.false_node = json_add_bool(src.doc, False)
    return src^


def _hf_distinct(doc: JsonDoc, node: Int) raises -> Int:
    """`len(set(value))` of a JSON value: a list's distinct scalars (each container distinct), a str's distinct
    characters, an object's keys; a scalar is not iterable (Python's TypeError words)."""
    var kind = doc.kind[node]
    var seen = Set[String]()
    if kind == JSON_ARRAY:
        for k in range(json_count(doc, node)):  # small-loop(the layer kinds of one config)
            var item = json_item(doc, node, k)
            var ik = doc.kind[item]
            if ik == JSON_ARRAY or ik == JSON_OBJECT:
                raise Error("TypeError: unhashable type: '" + (String("list") if ik == JSON_ARRAY else String("dict"))
                            + "'")
            # a JSON number and a bool of the same value are one set member in Python (1 == True): keyed by value
            var key = String(ik) + ":" + doc.text[item]
            if ik == JSON_TRUE or ik == JSON_FALSE or ik == JSON_NUMBER:
                var v = hf_json_value(doc, item)
                key = String("n:") + String(v.f)
            seen.add(key^)
        return len(seen)
    if kind == JSON_STRING:
        for cp in doc.text[node].codepoints():  # small-loop(the characters of one config string)
            seen.add(String(Int(cp)))
        return len(seen)
    if kind == JSON_OBJECT:
        return json_count(doc, node)
    var name = String("NoneType") if kind == JSON_NULL else (
        String("bool") if kind == JSON_TRUE or kind == JSON_FALSE else (
        String("int") if json_integer_token(doc.text[node]) else String("float")))
    raise Error("TypeError: '" + name + "' object is not iterable")


def _hf_float_of(doc: JsonDoc, node: Int) raises -> Float64:
    """Python's float() of a JSON value (a number, a bool, a numeric str)."""
    if node < 0:
        raise Error("TypeError: float() argument must be a string or a real number, not 'NoneType'")
    var kind = doc.kind[node]
    if kind == JSON_NUMBER or kind == JSON_TRUE or kind == JSON_FALSE:
        return hf_json_value(doc, node).f
    if kind == JSON_STRING:
        var parsed = schema_parse_float(doc.text[node])
        if not parsed.ok:
            raise Error("ValueError: could not convert string to float: " + hf_py_repr(doc, node))
        return parsed.number
    raise Error("TypeError: float() argument must be a string or a real number")


def _hf_rope_field(src: HfPlanSource) -> String:
    """The field that holds the rotary dict: `rope_scaling`, or `rope_parameters`, its name in newer files; "" for
    neither (a null one is absent, as Hugging Face reads it)."""
    for name in [String("rope_scaling"), String("rope_parameters")]:  # small-loop(the dict's two names)
        var node = src.source(name)
        if node >= 0 and src.doc.kind[node] != JSON_NULL:
            return name.copy()
    return String()


def _hf_rope_json(mut src: HfPlanSource, plan: CausalConfigPlan) -> Int:
    """The plan's rope_scaling, the dict TransformerBlock takes: the type, the file's own keys but those the plan has read
    elsewhere or Hugging Face does not read, and the trained length and factor the plan states."""
    var dict = json_add_object(src.doc)
    json_put(src.doc, dict, "rope_type", json_add_string(src.doc, plan.rope_type))
    var given = src.source(_hf_rope_field(src))
    for k in range(json_count(src.doc, given)):  # small-loop(the rotary dict's keys)
        var key = src.doc.names[given][k].copy()
        if (key == "type" or key == "rope_type" or key == "rope_theta" or key == "partial_rotary_factor"
                or key == "finetuned"):
            continue
        var node = src.doc.kids[given][k]
        json_put(src.doc, dict, key, node)
    if plan.rope_original > 0:
        json_put(src.doc, dict, "original_max_position_embeddings", json_add_int(src.doc, plan.rope_original))
    if plan.rope_factor > 0.0:
        json_put(src.doc, dict, "factor", _hf_json_float(src.doc, plan.rope_factor))
    return dict


def hf_plan_request(src: HfPlanSource, tables: CausalConfigTables) raises -> CausalConfigRequest:
    """The door's `_config_request` (:446-480) over the JSON view: every field the planner consumes, read once."""
    var r = CausalConfigRequest()
    r.model_type = src.model_type.copy()
    r.byte_lm = src.byte_lm
    var names = [String("num_local_experts"), String("num_experts"), String("num_experts_per_tok"), String("n_routed_experts"),
                 String("partial_rotary_factor"), String("rope_type"), String("hidden_act"), String("use_sliding_window"),
                 String("hidden_size"), String("num_attention_heads"), String("num_key_value_heads"), String("head_dim"),
                 String("intermediate_size"), String("num_hidden_layers"), String("vocab_size"), String("rms_norm_eps"),
                 String("rope_theta"), String("sliding_window"), String("attention_bias"), String("mlp_bias"),
                 String("attention_dropout"), String("tie_word_embeddings"), String("max_position_embeddings"),
                 String("state_size"), String("conv_kernel"), String("expand"), String("use_bias"), String("use_conv_bias"),
                 String("n_groups"), String("chunk_size"), String("rms_norm"), String("norm_before_gate"), String("num_heads"),
                 String("time_step_rank"), String("layer_norm_epsilon"), String("original_max_position_embeddings"),
                 String("attn_logit_softcapping"), String("final_logit_softcapping"), String("query_pre_attn_scalar")]
    for ref name in names:  # small-loop(the fixed consumed configuration field names)
        r.fields[name] = hf_json_value(src.doc, src.source(name))
    r.hidden_activation_key = src.data("hidden_activation") >= 0
    r.rope_field = _hf_rope_field(src)
    if r.rope_field.byte_length() > 0:
        r.rope_given = True
        r.rope = rope_scaling_node(src.doc, src.source(r.rope_field))
        var rotated = rope_scaling_at(r.rope, "partial_rotary_factor")
        if rotated >= 0 and not r.fields["partial_rotary_factor"].present():
            var part = rope_scaling_number(r.rope, "partial_rotary_factor", "partial_rotary_factor")
            r.fields["partial_rotary_factor"] = CausalConfigValue(CONFIG_FLOAT, 0, part, String(), part != 0.0)
    var types = src.source("layer_types")
    if types >= 0 and src.doc.kind[types] != JSON_NULL:
        r.layer_kinds = _hf_distinct(src.doc, types)
    if src.model_type == "mamba2":
        var limit = src.source("time_step_limit")
        if limit >= 0 and src.doc.kind[limit] != JSON_NULL:
            if (src.doc.kind[limit] != JSON_ARRAY and src.doc.kind[limit] != JSON_OBJECT) or json_count(src.doc, limit) < 2:
                raise Error("TypeError: model config: time_step_limit requires two numbers")
            if src.doc.kind[limit] == JSON_OBJECT:
                raise Error("KeyError: 0")
            r.dt_limit_given = True
            r.dt_lo = _hf_float_of(src.doc, json_item(src.doc, limit, 0))
            r.dt_hi = _hf_float_of(src.doc, json_item(src.doc, limit, 1))
    if src.byte_lm:
        for ref fixed in tables.byte_fixed:  # small-loop(the fixed byte-LM config fields)
            r.fixed_got[fixed.name] = hf_json_value(src.doc, src.data(fixed.name))
    return r^


# ---------------------------------------------------------------- Python's repr of a JSON value (the refusal words)


# lane lm1b (2026-12-07): `hf_str_repr` and its `_hf_hex2` (a partial copy of repr(str): Latin-1 controls only) are
# the core's ONE helper now, core/py_str_repr.mojo `py_str_repr` (every non-printable code point as CPython escapes it)


def hf_py_repr(doc: JsonDoc, node: Int) -> String:
    """Python's repr of the value json.loads makes of a node (-1: None, an absent key's `get`)."""
    if node < 0:
        return String("None")
    var kind = doc.kind[node]
    if kind == JSON_NULL:
        return String("None")
    if kind == JSON_TRUE:
        return String("True")
    if kind == JSON_FALSE:
        return String("False")
    if kind == JSON_NUMBER:
        ref token = doc.text[node]
        if not json_integer_token(token):
            return schema_float_repr(_hf_token_float(token))
        try:
            return String(json_number_int(doc, node))
        except:
            return token.copy()
    if kind == JSON_STRING:
        return py_str_repr(doc.text[node])
    var out = String("[") if kind == JSON_ARRAY else String("{")
    for k in range(json_count(doc, node)):  # small-loop(the items of one config value)
        if k > 0:
            out += ", "
        if kind == JSON_OBJECT:
            out += py_str_repr(doc.names[node][k]) + ": "
        out += hf_py_repr(doc, json_item(doc, node, k))
    out += "]" if kind == JSON_ARRAY else "}"
    return out^


def hf_plan_refusal(src: HfPlanSource, plan: CausalConfigPlan) -> String:
    """The door's `_config_refusal` (:483-490): the refusal by name, quoting the field's Python repr."""
    var why = plan.refuse_why.copy()
    if plan.refuse_suffix_field.byte_length() > 0:
        why += hf_py_repr(src.doc, src.source(plan.refuse_suffix_field)) + ")"
    var mt = src.source("model_type")
    var mt_text = hf_py_repr(src.doc, mt) if mt >= 0 else String("'mojolearn-byte-lm'")
    return (String(HF_UNSUPPORTED) + "model_type " + mt_text + ": " + plan.refuse_field + "="
            + hf_py_repr(src.doc, src.source(plan.refuse_field)) + " is not honored: " + why)


# ---------------------------------------------------------------- PACK: the plan as JSON


def _hf_json_float(mut doc: JsonDoc, x: Float64) -> Int:
    """A float as json.dumps writes it: repr(float), Infinity / -Infinity / NaN."""
    if x != x:
        return json_add_number(doc, String("NaN"))
    if x - x != 0.0:
        return json_add_number(doc, String("Infinity") if x > 0.0 else String("-Infinity"))
    return json_add_number(doc, schema_float_repr(x))


def _hf_layer_json(mut doc: JsonDoc, entries: List[CausalLayerEntry]) -> Int:
    """A layer map as the plan's list of `[block_key, checkpoint_name, [begin, end] or null]`."""
    var out = json_add_array(doc)
    for ref entry in entries:  # driver-loop: over the plan's layer map entries
        var item = json_add_array(doc)
        json_push(doc, item, json_add_string(doc, entry.key))
        json_push(doc, item, json_add_string(doc, entry.name))
        if entry.has_rows:
            var rows = json_add_array(doc)
            json_push(doc, rows, json_add_int(doc, entry.begin))
            json_push(doc, rows, json_add_int(doc, entry.end))
            json_push(doc, item, rows)
        else:
            json_push(doc, item, json_add_null(doc))
        json_push(doc, out, item)
    return out


def _hf_default_json(mut doc: JsonDoc, row: Int) -> Int:
    """An interface default (INTERFACE_DEFAULTS' row) as its JSON node."""
    var kind = import_hf_default_kind(row)
    if kind == IMPORT_VALUE_BOOL:
        return json_add_bool(doc, import_hf_default_int(row) != 0)
    if kind == IMPORT_VALUE_INT:
        return json_add_int(doc, import_hf_default_int(row))
    if kind == IMPORT_VALUE_FLOAT:
        return _hf_json_float(doc, import_hf_default_float(row))
    if kind == IMPORT_VALUE_TEXT:
        return json_add_string(doc, import_hf_default_text(row))
    return json_add_null(doc)


def hf_plan_json(mut src: HfPlanSource, plan: CausalConfigPlan) raises -> List[UInt8]:
    """The ModelPlan as JSON (the door's `_config_plan_fields` and :576-578, in that order): kind, n_layers, d_model,
    [n_heads, n_kv_heads, head_dim, intermediate], vocab_size, tie_embeddings, norm_eps, max_position_embeddings,
    block_options, block_kwargs, layer_map (Python's `_layer_map`), embed_name, norm_name, head_name, model_type,
    config (the configuration itself), family (the row without its first element, a Python function: [tokenizer,
    note]); and what the plan's methods answer, so no adapter expands a name: layer_weights (`layer_weights(i)` of
    every layer) and checkpoint_names (`checkpoint_names()`)."""
    var scaling = _hf_rope_json(src, plan) if plan.rope_type.byte_length() > 0 else -1
    ref doc = src.doc
    var o = json_add_object(doc)
    json_put(doc, o, "kind", json_add_string(doc, plan.kind))
    json_put(doc, o, "n_layers", json_add_int(doc, plan.n_layers))
    json_put(doc, o, "d_model", json_add_int(doc, plan.d_model))
    var options = json_add_object(doc)
    var kwargs = json_add_object(doc)
    if plan.transformer:
        json_put(doc, o, "n_heads", json_add_int(doc, plan.n_heads))
        json_put(doc, o, "n_kv_heads", json_add_int(doc, plan.n_kv_heads))
        json_put(doc, o, "head_dim", json_add_int(doc, plan.head_dim))
        json_put(doc, o, "intermediate", json_add_int(doc, plan.intermediate))
        for row in range(IMPORT_HF_OPTION_ROWS):  # small-loop(the sixteen interface options, defaults' order)
            json_put(doc, options, import_hf_option(row), _hf_default_json(doc, row))
        json_put(doc, options, "n_kv_heads", json_add_int(doc, plan.opt_n_kv_heads) if plan.opt_n_kv_heads >= 0
                 else json_add_null(doc))
        json_put(doc, options, "head_dim", json_add_int(doc, plan.opt_head_dim) if plan.opt_head_dim >= 0
                 else json_add_null(doc))
        json_put(doc, options, "window", json_add_int(doc, plan.window))
        json_put(doc, options, "rope_theta", _hf_json_float(doc, plan.rope_theta))
        if scaling >= 0:
            json_put(doc, options, "rope_scaling", scaling)
        if plan.rope_dim >= 0:
            json_put(doc, options, "rope_dim", json_add_int(doc, plan.rope_dim))
        json_put(doc, options, "norm_eps", _hf_json_float(doc, plan.norm_eps))
        json_put(doc, options, "qkv_bias", json_add_bool(doc, plan.qkv_bias))
        json_put(doc, options, "o_bias", json_add_bool(doc, False))
        json_put(doc, options, "mlp_bias", json_add_bool(doc, plan.mlp_bias))
        json_put(doc, options, "qk_norm", json_add_bool(doc, plan.qk_norm))
    elif plan.has_dt_limit:
        var limit = json_add_array(doc)
        json_push(doc, limit, _hf_json_float(doc, plan.dt_lo))
        json_push(doc, limit, _hf_json_float(doc, plan.dt_hi))
        json_put(doc, kwargs, "dt_limit", limit)
    json_put(doc, o, "vocab_size", json_add_int(doc, plan.vocab_size))
    json_put(doc, o, "tie_embeddings", json_add_bool(doc, plan.tied))
    json_put(doc, o, "norm_eps", _hf_json_float(doc, plan.norm_eps))
    json_put(doc, o, "max_position_embeddings", json_add_int(doc, plan.max_positions) if plan.transformer
             else json_add_null(doc))
    json_put(doc, o, "block_options", options)
    json_put(doc, o, "block_kwargs", kwargs)
    json_put(doc, o, "layer_map", _hf_layer_json(doc, plan.layer_map))
    json_put(doc, o, "embed_name", json_add_string(doc, plan.embed_name))
    json_put(doc, o, "norm_name", json_add_string(doc, plan.norm_name) if plan.has_norm_name else json_add_null(doc))
    json_put(doc, o, "head_name", json_add_string(doc, plan.head_name) if plan.has_head_name else json_add_null(doc))
    json_put(doc, o, "model_type", json_add_string(doc, src.model_type))
    json_put(doc, o, "config", src.root)
    var family = json_add_array(doc)
    if src.byte_lm:
        json_push(doc, family, json_add_string(doc, String(IMPORT_BYTE_LM_TOKENIZER)))
        json_push(doc, family, json_add_string(doc, String(IMPORT_BYTE_LM_NOTE)))
    else:
        var row = import_hf_row(src.model_type)
        json_push(doc, family, json_add_string(doc, import_hf_tokenizer(row)))
        json_push(doc, family, json_add_string(doc, import_hf_note(row)))
    json_put(doc, o, "family", family)
    var per_layer = json_add_array(doc)
    for i in range(plan.n_layers):  # driver-loop: over the model's layers (each layer's checkpoint names)
        json_push(doc, per_layer, _hf_layer_json(doc, causal_layer_weights(plan.layer_map, i)))
    json_put(doc, o, "layer_weights", per_layer)
    var outer = List[String]()
    outer.append(plan.embed_name)
    if plan.has_norm_name:
        outer.append(plan.norm_name)
    if plan.has_head_name:
        outer.append(plan.head_name)
    var names_node = json_add_array(doc)
    var names = causal_checkpoint_names(outer, plan.layer_map, plan.n_layers)
    for ref name in names:  # driver-loop: over the plan's checkpoint names
        json_push(doc, names_node, json_add_string(doc, name))
    json_put(doc, o, "checkpoint_names", names_node)
    var dst = List[UInt8]()
    json_write(doc, o, dst)
    return dst^


def hf_plan_for(text: String) raises -> List[UInt8]:
    """`models.plan_for(config)` with the configuration as its JSON text: UNPACK (`hf_plan_source`,
    `hf_plan_request`), RUN (`causal_config_plan`, the door's body), PACK (`hf_plan_json`) or the refusal by name.
    Every planner error is raised as UnsupportedModel, as the door's op 6 raises it."""
    var src = hf_plan_source(text)
    var tables = hf_config_tables()
    var plan = CausalConfigPlan()
    try:
        var request = hf_plan_request(src, tables)
        plan = causal_config_plan(request, tables)
    except error:
        var message = String(error)
        if message.startswith("TypeError:") or message.startswith("KeyError:") or message.startswith(HF_UNSUPPORTED):
            raise error^
        raise Error(String(HF_UNSUPPORTED) + message)
    if plan.refused:
        raise Error(hf_plan_refusal(src, plan))
    return hf_plan_json(src, plan)
