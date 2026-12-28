# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LOADED-MODEL CAPTURES IN CORE (lane core-verify-commands, 2026-12-07; Andrew: "everything behind the C
interface"): the old package's `python -m mojolearn verify-generation` (bindings/mojolearn/_verify_generation.py) and
`python -m mojolearn verify-causal-lm` (bindings/mojolearn/_verify_causal_lm.py) as core bodies every adapter reaches
through the generic C function call (core/verify_commands_entry.mojo, table mojolearn.verify_commands.v1). No Python;
no call into any language. The old Python commands are protected and stay as they are (AGENTS.md "The verify command is
protected"): the wheel's package does not load this library.

THE FIXTURES are the old ones (bindings/mojolearn/_causal_lm_fixtures.py), byte for byte: the same configs (config.json
written as Python's json.dump writes it), the same 64-bit LCG weights (`_lcg_floats`: hashed, not random, the same
bytes on every machine), the same sorted two-shard safetensors checkpoint and index. Each case's checkpoint is written
into the verify's scratch directory (core/verify_scratch.mojo) and LOADED by the core's own loader
(transformer/causal_lm_core.mojo `causal_core_load`, the body of CausalLM.load), so the loader is exercised as the old
commands exercised it; the files are removed after the case.

verify-generation (PROFILE "native-generation-core-v1"; four cases: llama fp32_v1, mamba fp32_v1, mamba2 fp32_v1,
llama fixed15_v1): forward, greedy generate, a sampled generate and its repeat (seed 0xFEDCBA9876543210, temperature
0.8, top_k 9, top_p 0.91), a stream read 2 then checkpointed then read 8, the checkpoint resumed and read 8, a
generate with every id an EOS, and a checkpoint whose `produced` moved by one refused by its checksum. Checks:
repeat, stream, resume, eos, no_python (the core runs no Python: always true), corruption_detected.

verify-causal-lm (PROFILE "loaded-causal-lm-core-v1"; eight architectures (llama, llama tied, mistral, qwen2, qwen3,
phi3, mamba, mamba2) times the formats asked): forward of a (2, 5) prompt, a prefill of 3 on an allocated state then
two steps, each row alone, a reset state, a reload of the same files, two greedy generates; checks prefill_step,
batch, reset, reload, greedy_repeat, state_positions, tensor_mapping and composition_fault_detected (THE COMPOSITION
FAULT: the same weights with the first block bypassed, built in memory from a one-layer config of the same model
with layer 1's tensors as its layer 0: the old `lm._blocks = original[1:]`, which a core model cannot do to itself).

The parts are SHA-256 digests of the output bytes (float32 logits, int32 ids); the state part hashes every layer
state's arrays and counters (the capacity-sized buffers: the state of capacity 8 on every column). A capture compared
with another (`expect` / `compare`) must be of the same profile and source (this library's version and schema hash)
and agree on every case's checkpoint digests and parts (CPU against GPU: the state part recorded, not required, as
the old comparison did).

CARE: a verification tool, once per call; nothing here is in a loop of the product. Serial by nature: each case loads
one model whose own kernels run parallel inside (the column's GEMM and its host splits); the cases share the
process's device lock and scratch directory, so they run one after another.
"""
from std.os import mkdir, remove, rmdir
from std.os.path import exists, isdir
from core.sha256 import sha256_hex, sha256_hex_addr, sha256_hex_text, Sha256
from checks.numerics import pinned_mul_f64
from core.member_abi import MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.package_version_read import schema_hash  # the library's schema word, read at run time (no generated module)
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.verify_scratch import verify_scratch_dir
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_TRUE, JSON_FALSE, json_parse, json_member, json_kind,
    json_count, json_item, json_string, json_add_object, json_add_array, json_add_string, json_add_bool, json_add_int,
    json_add_null, json_put, json_push, json_write, json_escape_into,
)
from transformer.hf_config_plan import hf_plan_for
from transformer.causal_lm_core import (
    CausalCoreModel, CausalCoreState, CausalCoreStream, CausalOptions, CausalTensor, CausalCkField, CausalNamedArray,
    causal_plan_view, causal_core_build, causal_core_load, causal_core_close, causal_core_allocate, causal_core_reset,
    causal_core_forward, causal_core_generate, causal_core_read_ids, causal_stream_new, causal_stream_snapshot,
    causal_stream_resume, causal_state_counter_names, _counter_value,
)

comptime _WORDS = "mojolearn verify: "
#: the capture profiles (the old PROFILE words with "core": a core capture is never compared with a Python one)
comptime GENERATION_PROFILE = "native-generation-core-v1"
comptime CAUSAL_LM_PROFILE = "loaded-causal-lm-core-v1"
#: the old fixtures' LCG (bindings/mojolearn/_causal_lm_fixtures.py `_lcg_floats`)
comptime _LCG_A = UInt64(6364136223846793005)
comptime _LCG_C = UInt64(1442695040888963407)
#: models/safetensors.py INDEX_NAME
comptime _INDEX_NAME = "model.safetensors.index.json"
#: the old generation sampling options (`_case` :66)
comptime _SAMPLE_SEED = UInt64(0xFEDCBA9876543210)


# ---------------------------------------------------------------- small JSON and text helpers


def _bytes_text(bytes: List[UInt8]) -> String:
    """A UTF-8 byte list as a String (one copy)."""
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _quoted(text: String) raises -> String:
    """`text` as a JSON string (quotes and escapes)."""
    var out = List[UInt8]()
    json_escape_into(out, text)
    return _bytes_text(out)


def _text_list(text: String) -> List[UInt8]:
    """A String's UTF-8 bytes as a list."""
    var out = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one small text's bytes: a config, a header)
        out.append(view[i])
    return out^


def _write_file(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def _read_file_text(path: String) raises -> String:
    with open(path, "r") as fh:
        return fh.read()


def _file_sha256(path: String) raises -> String:
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        var bytes = List[UInt8](capacity=len(body))
        for i in range(len(body)):  # small-loop(one light checkpoint file's bytes)
            bytes.append(body[i])
        return sha256_hex(bytes)


def _less(a: String, b: String) -> Bool:
    """Python's `sorted` order of two ASCII names: byte order."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var n = min(len(x), len(y))
    for i in range(n):  # small-loop(one name's bytes)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _sorted(var names: List[String]) -> List[String]:
    """Insertion sort in byte order (a checkpoint's tens of names)."""
    for i in range(1, len(names)):  # small-loop(the checkpoint's names: tens)
        var j = i
        while j > 0 and _less(names[j], names[j - 1]):  # small-loop(one insertion)
            var t = names[j].copy()
            names[j] = names[j - 1].copy()
            names[j - 1] = t^
            j -= 1
    return names^


# ---------------------------------------------------------------- THE FIXTURES (_causal_lm_fixtures.py, byte for byte)


struct _Fixture(Movable):
    """One checkpoint: its config.json text and its tensors by name (float32 values, shapes)."""
    var config: String
    var names: List[String]
    var shapes: List[List[Int]]
    var values: List[List[Float32]]
    var layers: Int
    var prefix: String     # "model.layers." or "backbone.layers."

    def __init__(out self, var config: String, layers: Int, var prefix: String):
        self.config = config^
        self.names = List[String]()
        self.shapes = List[List[Int]]()
        self.values = List[List[Float32]]()
        self.layers = layers
        self.prefix = prefix^

    def add(mut self, var name: String, var shape: List[Int], var values: List[Float32]):
        self.names.append(name^)
        self.shapes.append(shape^)
        self.values.append(values^)

    def find(self, name: String) -> Int:
        for k in range(len(self.names)):  # small-loop(the checkpoint's names)
            if self.names[k] == name:
                return k
        return -1

    def pop(mut self, name: String) raises -> Int:
        """The index of `name` (the caller reads it, then `drop` removes it)."""
        var k = self.find(name)
        if k < 0:
            raise Error("RuntimeError: " + _WORDS + "the fixture has no tensor " + name)
        return k

    def drop(mut self, k: Int):
        _ = self.names.pop(k)
        _ = self.shapes.pop(k)
        _ = self.values.pop(k)


def _count(shape: List[Int]) -> Int:
    var n = 1
    for a in range(len(shape)):  # small-loop(a tensor's rank)
        n *= shape[a]
    return n


def _lcg(shape: List[Int], seed: Int, lo: Float64 = -0.125, hi: Float64 = 0.125) -> List[Float32]:
    """`_f32(shape, seed, lo, hi)`: `n` float32 values in [lo, hi) from the 64-bit LCG (Python's float64 arithmetic,
    then float32 storage, as array('f').append rounds)."""
    var n = _count(shape)
    var x = UInt64(seed) * _LCG_A + _LCG_C
    var out = List[Float32](capacity=n)
    for _ in range(n):  # small-loop(one fixture tensor's values: at most a few thousand)
        x = x * _LCG_A + _LCG_C
        var u = (x >> 11).cast[DType.float64]() / Float64(9007199254740992.0)
        # lane w102-census-rest (2026-12-14, census cpc1-0022 LINE :200): Python's two roundings, pinned (every caller's
        # hi - lo is a power of two, so the product is exact and the words are unchanged; a later caller's is not).
        out.append((lo + pinned_mul_f64(hi - lo, u)).cast[DType.float32]())
    return out^


def _ones(shape: List[Int]) -> List[Float32]:
    return List[Float32](length=_count(shape), fill=Float32(1.0))


def _llama_config(architecture: String, tied: Bool, layers: Int) -> String:
    """`_llama_config(model_type=architecture, tie_word_embeddings=tied)` as json.dump writes it (", " and ": "),
    the keys in the dict's order; qwen2 has no attention_bias key; mistral adds sliding_window 3 last."""
    var t = String('{"model_type": "') + architecture + '", "architectures": ["LlamaForCausalLM"], "hidden_size": 32, '
    t += '"num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 64, "num_hidden_layers": '
    t += String(layers) + ', "vocab_size": 64, "rms_norm_eps": 1e-06, "rope_theta": 10000.0, '
    t += '"max_position_embeddings": 128, "tie_word_embeddings": ' + ("true" if tied else "false")
    t += ', "hidden_act": "silu"'
    if architecture != "qwen2":
        t += ', "attention_bias": false'
    t += ', "mlp_bias": false, "torch_dtype": "float32"'
    if architecture == "mistral":
        t += ', "sliding_window": 3'
    t += "}"
    return t^


def _mamba_config(layers: Int) -> String:
    var t = String('{"model_type": "mamba", "hidden_size": 32, "num_hidden_layers": ') + String(layers)
    t += ', "vocab_size": 64, "state_size": 16, "conv_kernel": 4, "expand": 2, "time_step_rank": "auto", '
    t += '"layer_norm_epsilon": 1e-05, "use_bias": false, "use_conv_bias": true, "tie_word_embeddings": true, '
    t += '"hidden_act": "silu"}'
    return t^


def _mamba2_config(layers: Int) -> String:
    return (String('{"model_type": "mamba2", "hidden_size": 32, "num_hidden_layers": ') + String(layers)
            + ', "vocab_size": 64, "tie_word_embeddings": true, "time_step_limit": [0.0, 1.5]}')


def _fixture(architecture: String, tied: Bool, layers: Int = 2) raises -> _Fixture:
    """`family_fixture(architecture, tied)`. `layers` < 2: the composition fault's config (the same model, one layer
    fewer; the caller moves layer 1's tensors into layer 0)."""
    if architecture == "mamba":
        var f = _Fixture(_mamba_config(layers), 2, String("backbone.layers."))
        var seed = 5
        f.add(String("backbone.embeddings.weight"), [64, 32], _lcg([64, 32], seed + 1, -0.5, 0.5))
        f.add(String("backbone.norm_f.weight"), [32], _ones([32]))
        for i in range(2):  # small-loop(the fixture's two layers)
            var p = String("backbone.layers.") + String(i) + "."
            var s = seed + 10 * (i + 1)
            f.add(p + "norm.weight", [32], _ones([32]))
            f.add(p + "mixer.in_proj.weight", [128, 32], _lcg([128, 32], s + 1))
            f.add(p + "mixer.conv1d.weight", [64, 1, 4], _lcg([64, 1, 4], s + 2))
            f.add(p + "mixer.conv1d.bias", [64], _lcg([64], s + 3))
            f.add(p + "mixer.x_proj.weight", [34, 64], _lcg([34, 64], s + 4))
            f.add(p + "mixer.dt_proj.weight", [64, 2], _lcg([64, 2], s + 5))
            f.add(p + "mixer.dt_proj.bias", [64], _lcg([64], s + 6))
            f.add(p + "mixer.A_log", [64, 16], _lcg([64, 16], s + 7, 0.0, 1.0))
            f.add(p + "mixer.D", [64], _lcg([64], s + 8))
            f.add(p + "mixer.out_proj.weight", [32, 64], _lcg([32, 64], s + 9))
        return f^
    if architecture == "mamba2":
        var f = _Fixture(_mamba2_config(layers), 2, String("backbone.layers."))
        f.add(String("backbone.embeddings.weight"), [64, 32], _lcg([64, 32], 6, -0.5, 0.5))
        f.add(String("backbone.norm_f.weight"), [32], _ones([32]))
        for i in range(2):  # small-loop(the fixture's two layers)
            var p = String("backbone.layers.") + String(i) + "."
            var seed = 20 + 10 * i
            f.add(p + "norm.weight", [32], _ones([32]))
            var names: List[String] = [String("in_proj.weight"), String("conv1d.weight"), String("conv1d.bias"),
                                       String("dt_bias"), String("A_log"), String("D"), String("out_proj.weight")]
            var shapes: List[List[Int]] = [[385, 32], [320, 1, 4], [320], [1], [1], [1], [32, 64]]
            for k in range(len(names)):  # small-loop(a Mamba-2 mixer's seven tensors)
                f.add(p + "mixer." + names[k], shapes[k].copy(), _lcg(shapes[k], seed))
                seed += 1
            f.add(p + "mixer.norm.weight", [64], _ones([64]))
        return f^
    var f = _Fixture(_llama_config(architecture, tied, layers), 2, String("model.layers."))
    # _llama_tensors(cfg, seed=1): dm 32, nh 2, nkv 1, hd 16, it 64, v 64
    var seed = 1
    f.add(String("model.embed_tokens.weight"), [64, 32], _lcg([64, 32], seed + 1, -0.5, 0.5))
    f.add(String("model.norm.weight"), [32], _ones([32]))
    if not tied:
        f.add(String("lm_head.weight"), [64, 32], _lcg([64, 32], seed + 2, -0.5, 0.5))
    for i in range(2):  # small-loop(the fixture's two layers)
        var p = String("model.layers.") + String(i) + "."
        var s = seed + 10 * (i + 1)
        f.add(p + "input_layernorm.weight", [32], _ones([32]))
        f.add(p + "post_attention_layernorm.weight", [32], _ones([32]))
        f.add(p + "self_attn.q_proj.weight", [32, 32], _lcg([32, 32], s + 1))
        f.add(p + "self_attn.k_proj.weight", [16, 32], _lcg([16, 32], s + 2))
        f.add(p + "self_attn.v_proj.weight", [16, 32], _lcg([16, 32], s + 3))
        f.add(p + "self_attn.o_proj.weight", [32, 32], _lcg([32, 32], s + 4))
        f.add(p + "mlp.gate_proj.weight", [64, 32], _lcg([64, 32], s + 5))
        f.add(p + "mlp.up_proj.weight", [64, 32], _lcg([64, 32], s + 6))
        f.add(p + "mlp.down_proj.weight", [32, 64], _lcg([32, 64], s + 7))
    for i in range(2):  # small-loop(the fixture's two layers): the architecture's own tensors
        var p = String("model.layers.") + String(i) + "."
        if architecture == "qwen2":
            f.add(p + "self_attn.q_proj.bias", [32], _lcg([32], 30 + i + 32))
            f.add(p + "self_attn.k_proj.bias", [16], _lcg([16], 30 + i + 16))
            f.add(p + "self_attn.v_proj.bias", [16], _lcg([16], 30 + i + 16))
        elif architecture == "qwen3":
            f.add(p + "self_attn.q_norm.weight", [16], _lcg([16], 40 + i, 0.75, 1.25))
            f.add(p + "self_attn.k_norm.weight", [16], _lcg([16], 40 + i, 0.75, 1.25))
        elif architecture == "phi3":
            _fuse(f, p + "self_attn.qkv_proj.weight",
                  [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"])
            _fuse(f, p + "mlp.gate_up_proj.weight", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"])
    return f^


def _fuse(mut f: _Fixture, var name: String, keys: List[String]) raises:
    """phi3's fused tensors: the pieces popped in order, their rows stacked (`sum(x[1][0])` rows of 32)."""
    var rows = 0
    var values = List[Float32]()
    for k in range(len(keys)):  # small-loop(the fused pieces: two or three)
        var at = f.pop(keys[k])
        rows += f.shapes[at][0]
        values.extend(f.values[at].copy())
        f.drop(at)
    f.add(name^, [rows, 32], values^)


def _bypassed(architecture: String, tied: Bool) raises -> _Fixture:
    """THE COMPOSITION FAULT's checkpoint (module note): the one-layer config of the same model, the outer tensors as
    they are and layer 1's tensors renamed as layer 0 (the old `lm._blocks = original[1:]`)."""
    var full = _fixture(architecture, tied)
    var out = _fixture(architecture, tied, 1)
    out.names = List[String]()
    out.shapes = List[List[Int]]()
    out.values = List[List[Float32]]()
    var zero = full.prefix + "0."
    var one = full.prefix + "1."
    for k in range(len(full.names)):  # small-loop(the checkpoint's names)
        ref name = full.names[k]
        if name.startswith(zero):
            continue
        var renamed = name.copy()
        if name.startswith(one):
            renamed = zero + String(name[byte = one.byte_length() : name.byte_length()])
        out.add(renamed^, full.shapes[k].copy(), full.values[k].copy())
    return out^


def _f32_bytes(values: List[Float32]) -> List[UInt8]:
    var n = len(values)
    var out = List[UInt8](length=4 * n, fill=UInt8(0))
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))
    for i in range(4 * n):  # small-loop(one light tensor's bytes)
        out[i] = src[unsafe_offset=i]
    _ = len(values)
    return out^


def _shape_json(shape: List[Int]) -> String:
    var t = String("[")
    for a in range(len(shape)):  # small-loop(a tensor's rank)
        if a > 0:
            t += ","
        t += String(shape[a])
    return t + "]"


def _write_safetensors(path: String, f: _Fixture, names: List[String]) raises:
    """`write_safetensors(path, {n: tensors[n] for n in names})` (names already sorted): the 8-byte little-endian header
    length, the compact JSON header padded with spaces to a multiple of 8, the payloads in the header's order."""
    var header = String("{")
    var offset = 0
    for k in range(len(names)):  # small-loop(the shard's names)
        var at = f.find(names[k])
        var size = 4 * len(f.values[at])
        if k > 0:
            header += ","
        header += _quoted(names[k]) + ':{"dtype":"F32","shape":' + _shape_json(f.shapes[at]) + ',"data_offsets":['
        header += String(offset) + "," + String(offset + size) + "]}"
        offset += size
    header += "}"
    var encoded = _text_list(header)
    while len(encoded) % 8 != 0:  # small-loop(at most seven pad bytes)
        encoded.append(UInt8(32))
    var out = List[UInt8](capacity=8 + len(encoded) + offset)
    var length = UInt64(len(encoded))
    for b in range(8):  # small-loop(the little-endian header length)
        out.append(((length >> UInt64(8 * b)) & UInt64(255)).cast[DType.uint8]())
    out.extend(encoded^)
    for k in range(len(names)):  # small-loop(the shard's names): their payloads
        out.extend(_f32_bytes(f.values[f.find(names[k])]))
    _write_file(path, out)


struct _Written(Movable):
    """A checkpoint directory written for one case, and its files (removed by `_remove`)."""
    var root: String
    var files: List[String]

    def __init__(out self, var root: String):
        self.root = root^
        self.files = List[String]()


def _write_checkpoint(root: String, f: _Fixture) raises -> _Written:
    """`_write_checkpoint(root, cfg, tensors)` with its defaults (two shards, no bf16): config.json, the two shards of
    the sorted names (ceil(n / 2) each) and the index."""
    if not isdir(root):
        mkdir(root, 0o700)
    var w = _Written(root.copy())
    var config_path = root + "/config.json"
    _write_file(config_path, _text_list(f.config))
    w.files.append(config_path^)
    var names = _sorted(f.names.copy())
    var per = (len(names) + 1) // 2
    var index = String('{"metadata": {"total_size": 0}, "weight_map": {')
    var first = True
    for k in range(2):  # small-loop(the two shards)
        var part = List[String]()
        for j in range(k * per, min((k + 1) * per, len(names))):  # small-loop(one shard's names)
            part.append(names[j].copy())
        if len(part) == 0:
            continue
        var fname = String("model-0000") + String(k + 1) + "-of-00002.safetensors"
        _write_safetensors(root + "/" + fname, f, part)
        w.files.append(root + "/" + fname)
        for j in range(len(part)):  # small-loop(one shard's names)
            if not first:
                index += ", "
            index += _quoted(part[j]) + ": " + _quoted(fname)
            first = False
    index += "}}"
    var index_path = root + "/" + _INDEX_NAME
    _write_file(index_path, _text_list(index))
    w.files.append(index_path^)
    return w^


def _remove(w: _Written):
    """The case's files and directory removed (a missing one left alone); never raises."""
    for k in range(len(w.files)):  # small-loop(the case's files: four)
        try:
            remove(w.files[k])
        except:
            pass
    try:
        rmdir(w.root)
    except:
        pass


def _checkpoint_digests(w: _Written) raises -> List[Tuple[String, String]]:
    """`{p.name: sha256(p) for p in sorted(root.iterdir())}`: (file name, digest) in name order."""
    var names = List[String]()
    for k in range(len(w.files)):  # small-loop(the case's files)
        var parts = w.files[k].split("/")
        names.append(String(parts[len(parts) - 1]))
    var order = _sorted(names.copy())
    var out = List[Tuple[String, String]]()
    for k in range(len(order)):  # small-loop(the case's files)
        out.append((order[k].copy(), _file_sha256(w.root + "/" + order[k])))
    return out^


# ---------------------------------------------------------------- loading and running


def _plan_text(config: String) raises -> String:
    return _bytes_text(hf_plan_for(config))


def _load(root: String, config: String, weight_format: String, profile: String, model_id: Int) raises -> CausalCoreModel:
    """`CausalLM.load(root, weight_format=..., numeric_profile=profile or None)` through the core's own loader."""
    var m = causal_core_load(root, weight_format, False, 0, String(""), profile, profile.byte_length() > 0,
                             _plan_text(config))
    m.model_id = model_id
    return m^


def _build(f: _Fixture, weight_format: String, model_id: Int) raises -> CausalCoreModel:
    """A model built in memory from the fixture's tensors (the composition fault's)."""
    var plan = _plan_text(f.config)
    var tensors = Dict[String, CausalTensor]()
    for k in range(len(f.names)):  # small-loop(the checkpoint's names)
        tensors[f.names[k]] = CausalTensor(f.shapes[k].copy(), f.values[k].copy())
    var m = causal_core_build(causal_plan_view(plan), tensors^, weight_format, False, 0, String(""), String(""),
                              False, List[String](), plan)
    m.model_id = model_id
    return m^


def _ids(rows: List[List[Int]], begin: Int, end: Int) -> List[Int32]:
    """Columns begin .. end of the integer prompt rows, row-major int32."""
    var out = List[Int32]()
    for b in range(len(rows)):  # small-loop(the prompt's rows: two)
        for j in range(begin, end):  # small-loop(one row's ids)
            out.append(Int32(rows[b][j]))
    return out^


def _forward(mut m: CausalCoreModel, ids: List[Int32], b: Int, l: Int) raises -> List[Float32]:
    """forward(ids) with no state: fresh caches of capacity l; (b, l, V) logits."""
    var st = causal_core_allocate(m, b, l)
    var logits = List[Float32](length=b * l * m.v, fill=Float32(0))
    causal_core_forward(m, st, ids, b, l, Int(logits.unsafe_ptr()))
    return logits^


def _forward_on(mut m: CausalCoreModel, mut st: CausalCoreState, ids: List[Int32], b: Int,
                l: Int) raises -> List[Float32]:
    var logits = List[Float32](length=b * l * m.v, fill=Float32(0))
    causal_core_forward(m, st, ids, b, l, Int(logits.unsafe_ptr()))
    return logits^


def _digest_f32(values: List[Float32]) -> String:
    """`sha256(value.tobytes())` of a float32 array."""
    var d = sha256_hex_addr(Int(values.unsafe_ptr()), 4 * len(values))
    _ = len(values)
    return d^


def _digest_i32(values: List[Int32]) -> String:
    var d = sha256_hex_addr(Int(values.unsafe_ptr()), 4 * len(values))
    _ = len(values)
    return d^


def _state_digest(m: CausalCoreModel, st: CausalCoreState) raises -> String:
    """The state part (module note): every layer's arrays (their float32 bytes) and counters, in layer order."""
    var h = Sha256()
    var counters = causal_state_counter_names(m.kind)
    for i in range(len(st.layers)):  # driver-loop: over the state's layers
        ref ls = st.layers[i]
        for k in range(len(ls.pieces)):  # small-loop(a layer state's arrays)
            h.update(Int(ls.pieces[k].unsafe_ptr()), 4 * len(ls.pieces[k]))
        for k in range(len(counters)):  # small-loop(a layer state's counters)
            h.update_text(counters[k] + "=" + String(_counter_value(m.kind, ls, k)) + ";")
    return h.hexdigest()


def _join_rows(b: Int, blocks: List[List[Int32]], widths: List[Int]) -> List[Int32]:
    """`np.concatenate(blocks, axis=1)` of row-major int32 blocks (b rows each, widths[k] columns)."""
    var out = List[Int32]()
    for r in range(b):  # small-loop(the rows: two)
        for k in range(len(blocks)):  # small-loop(the blocks: three)
            for j in range(widths[k]):  # small-loop(one block row's ids)
                out.append(blocks[k][r * widths[k] + j])
    return out^


def _this_device() -> String:
    return String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")


def _device_admit(device: String) raises -> String:
    """The old --device: None (this library's column) or this column's word; a C library is one column."""
    if device.byte_length() == 0:
        return _this_device()
    if device != "cpu" and device != "gpu":
        raise Error("ValueError: " + _WORDS + "device must be 'cpu' or 'gpu', got '" + device + "'")
    if device != _this_device():
        raise Error("ValueError: " + _WORDS + "device='" + device + "' runs on the " + device + " column, and this "
            + "library is the " + _this_device() + " column: load that column's library to capture it")
    return device.copy()


def _admit_identical(what: String) raises:
    if member_used_mode_name(MEMBER_ROUTE_MODE) != "identical":
        raise Error("ValueError: " + what)


def capture_source() -> String:
    """The capture's source identity (the old source_sha256: the bytes that decide comparability): this library's
    version and schema hash."""
    return sha256_hex_text(String("mojolearn ") + package_version() + " schema " + String(schema_hash()))


def _scratch_case(label: String) raises -> String:
    return verify_scratch_dir() + "/lmcap-" + label


# ---------------------------------------------------------------- verify-generation


struct _GenCase(Movable):
    var family: String
    var profile: String
    var vendor: String
    var checkpoints: List[Tuple[String, String]]
    var parts: List[Tuple[String, String]]
    var checks: List[Tuple[String, Bool]]

    def __init__(out self, var family: String, var profile: String):
        self.family = family^
        self.profile = profile^
        self.vendor = String("")
        self.checkpoints = List[Tuple[String, String]]()
        self.parts = List[Tuple[String, String]]()
        self.checks = List[Tuple[String, Bool]]()


def _generation_case(family: String, profile: String, k: Int) raises -> _GenCase:
    """`_case(path, family, profile, device)` (module note)."""
    var f = _fixture(family, False)
    var root = _scratch_case(String("gen-") + family + "-" + profile)
    var w = _write_checkpoint(root, f)
    var out = _GenCase(family.copy(), profile.copy())
    try:
        var m = _load(root, f.config, String("float32"), profile, 100 + k)
        out.vendor = member_used_vendor_name(MEMBER_ROUTE_VENDOR)
        var rows: List[List[Int]] = [[1, 3, 5], [2, 4, 6]]
        var ids = _ids(rows, 0, 3)
        var logits = _forward(m, ids, 2, 3)
        var greedy_options = CausalOptions()
        var wrote = 0
        var greedy = causal_core_generate(m, ids.copy(), 2, 3, 5, greedy_options, wrote)
        var o = CausalOptions()
        o.greedy = False
        o.seed_given = True
        o.seed = _SAMPLE_SEED
        o.temperature = 0.8
        o.top_k = 9
        o.top_p = 0.91
        var sampled = causal_core_generate(m, ids.copy(), 2, 3, 5, o, wrote)
        var repeated = causal_core_generate(m, ids.copy(), 2, 3, 5, o, wrote)
        var s = causal_stream_new(m, ids.copy(), 2, 3, 5, o)
        var first = causal_core_read_ids(m, s, 2)
        var snapshot = causal_stream_snapshot(m, s)
        var tail = causal_core_read_ids(m, s, 8)
        var resumed = causal_stream_resume(m, _views(snapshot), 0, String(""))
        var restored_tail = causal_core_read_ids(m, resumed, 8)
        var widths_first = len(first) // 2
        var blocks: List[List[Int32]] = [ids.copy(), first.copy(), tail.copy()]
        var streamed = _join_rows(2, blocks, [3, widths_first, len(tail) // 2])
        var blocks2: List[List[Int32]] = [ids.copy(), first.copy(), restored_tail.copy()]
        var restored = _join_rows(2, blocks2, [3, widths_first, len(restored_tail) // 2])
        var eos_options = o.copy()
        eos_options.eos = List[Int]()
        for t in range(m.v):  # small-loop(the vocabulary: every id an EOS)
            eos_options.eos.append(t)
        var eos_wrote = 0
        var eos = causal_core_generate(m, ids.copy(), 2, 3, 5, eos_options, eos_wrote)
        # a checkpoint whose `produced` moved by one: refused by its checksum
        var detected = False
        for i in range(len(snapshot)):  # small-loop(the checkpoint's fields)
            if snapshot[i].name == "produced" and len(snapshot[i].data) > 0:
                snapshot[i].data[0] = snapshot[i].data[0] + 1
        try:
            _ = causal_stream_resume(m, _views(snapshot), 0, String(""))
        except error:
            detected = String(error).find("checksum") >= 0
        _ = len(snapshot)  # the views above read its bytes
        out.parts.append((String("logits"), _digest_f32(logits)))
        out.parts.append((String("greedy"), _digest_i32(greedy)))
        out.parts.append((String("sampled"), _digest_i32(sampled)))
        out.parts.append((String("streamed"), _digest_i32(streamed)))
        out.parts.append((String("resumed"), _digest_i32(restored)))
        out.parts.append((String("eos"), _digest_i32(eos)))
        out.checks.append((String("repeat"), _digest_i32(sampled) == _digest_i32(repeated)))
        out.checks.append((String("stream"), _digest_i32(sampled) == _digest_i32(streamed)))
        out.checks.append((String("resume"), _digest_i32(sampled) == _digest_i32(restored)))
        out.checks.append((String("eos"), eos_wrote == 1 and len(eos) == 2 * 4))
        out.checks.append((String("no_python"), True))
        out.checks.append((String("corruption_detected"), detected))
        out.checkpoints = _checkpoint_digests(w)
        causal_core_close(m)
    except error:
        _remove(w)
        raise error^
    _remove(w)
    return out^


def _views(fields: List[CausalCkField]) -> List[CausalNamedArray]:
    """The checkpoint's fields as the caller's named arrays (views of `fields`' bytes, which the caller keeps)."""
    var out = List[CausalNamedArray]()
    for i in range(len(fields)):  # small-loop(the checkpoint's fields)
        out.append(CausalNamedArray(fields[i].name.copy(), Int(fields[i].data.unsafe_ptr()), fields[i].shape.copy(),
                                    fields[i].dtype))
    return out^


def _pairs_object(mut doc: JsonDoc, pairs: List[Tuple[String, String]]) -> Int:
    var node = json_add_object(doc)
    for k in range(len(pairs)):  # small-loop(a case's digests)
        json_put(doc, node, pairs[k][0], json_add_string(doc, pairs[k][1]))
    return node


def _checks_object(mut doc: JsonDoc, checks: List[Tuple[String, Bool]]) -> Int:
    var node = json_add_object(doc)
    for k in range(len(checks)):  # small-loop(a case's checks)
        json_put(doc, node, checks[k][0], json_add_bool(doc, checks[k][1]))
    return node


def _all_true(checks: List[Tuple[String, Bool]]) -> Bool:
    for k in range(len(checks)):  # small-loop(a case's checks)
        if not checks[k][1]:
            return False
    return True


def _doc_text(doc: JsonDoc, root: Int) raises -> String:
    var dst = List[UInt8]()
    json_write(doc, root, dst)
    dst.append(UInt8(10))
    return _bytes_text(dst)


def _answer(lines: List[String], code: Int, report_text: String) raises -> String:
    """THE ANSWER of a verify command (the form of verify_recipe's): {"lines": the old command's printed lines,
    "exit": its exit code, "report": the report}. An adapter's CLI prints the lines and exits with the code."""
    var t = String('{"lines": [')
    for k in range(len(lines)):  # small-loop(the printed lines: one or two)
        if k > 0:
            t += ", "
        t += _quoted(lines[k])
    t += '], "exit": ' + String(code) + ', "report": '
    t += report_text if report_text.byte_length() > 0 else String("null")
    t += "}"
    return t^


def generation_capture(device: String) raises -> String:
    """`capture(device)` of the old verify-generation: the report (module note) as JSON text."""
    _admit_identical("generation verification requires identical mode")
    var dev = _device_admit(device)
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("profile"), json_add_string(doc, String(GENERATION_PROFILE)))
    json_put(doc, root, String("source_sha256"), json_add_string(doc, capture_source()))
    json_put(doc, root, String("device"), json_add_string(doc, dev))
    json_put(doc, root, String("platform"), json_add_string(doc, String("mojolearn-core C library ")
        + package_version()))
    var families: List[String] = [String("llama"), String("mamba"), String("mamba2"), String("llama")]
    var profiles: List[String] = [String("fp32_v1"), String("fp32_v1"), String("fp32_v1"), String("fixed15_v1")]
    var cases = json_add_array(doc)
    var ok = True
    var failure = String("")
    for k in range(len(families)):  # driver-loop: over the four cases (each loads one model)
        try:
            var c = _generation_case(families[k], profiles[k], k)
            var node = json_add_object(doc)
            json_put(doc, node, String("family"), json_add_string(doc, c.family))
            json_put(doc, node, String("numeric_profile"), json_add_string(doc, c.profile))
            json_put(doc, node, String("vendor"), json_add_string(doc, c.vendor))
            json_put(doc, node, String("mode"), json_add_int(doc, 1))
            json_put(doc, node, String("checkpoints"), _pairs_object(doc, c.checkpoints))
            json_put(doc, node, String("parts"), _pairs_object(doc, c.parts))
            json_put(doc, node, String("checks"), _checks_object(doc, c.checks))
            json_push(doc, cases, node)
            if not _all_true(c.checks):
                ok = False
        except error:
            ok = False
            failure = String(error)
            break
    json_put(doc, root, String("cases"), cases)
    json_put(doc, root, String("status"), json_add_string(doc, String("CAPTURED_UNQUALIFIED") if ok
                                                           else String("FAILED")))
    if failure.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, failure))
    json_put(doc, root, String("native_arithmetic_fault"), json_add_string(doc, String("PENDING")))
    json_put(doc, root, String("cross_vendor_evidence"), json_add_string(doc, String("PENDING")))
    return _doc_text(doc, root)


def _parse(text: String, mut doc: JsonDoc, what: String) raises -> Int:
    var raw = _text_list(text)
    var root = -1
    try:
        root = json_parse(doc, raw)
    except problem:
        raise Error("ValueError: " + _WORDS + what + " is not JSON: " + String(problem))
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("ValueError: " + _WORDS + what + " is not a capture")
    return root


def _member_text(doc: JsonDoc, node: Int, name: String) -> String:
    var m = json_member(doc, node, name)
    if m < 0 or json_kind(doc, m) != JSON_STRING:
        return String("")
    return json_string(doc, m)


def _is_hex64(text: String) -> Bool:
    var raw = text.as_bytes()
    if len(raw) != 64:
        return False
    for i in range(64):  # small-loop(one digest's digits)
        var c = Int(raw[i])
        if not ((c >= 48 and c <= 57) or (c >= 97 and c <= 102)):
            return False
    return True


def _object_lines(doc: JsonDoc, node: Int, what: String, skip: String = "") raises -> List[String]:
    """An object of digests as "name=hex" lines in its order (every value 64 hex digits, else refused); `skip` a name
    left out."""
    if node < 0 or json_kind(doc, node) != JSON_OBJECT:
        raise Error("ValueError: " + what)
    var out = List[String]()
    for i in range(json_count(doc, node)):  # small-loop(one case's digests)
        var name = doc.names[node][i].copy()
        var value = json_item(doc, node, i)
        if json_kind(doc, value) != JSON_STRING or not _is_hex64(json_string(doc, value)):
            raise Error("ValueError: missing or invalid retained digest")
        if name == skip:
            continue
        out.append(name + "=" + json_string(doc, value))
    return out^


def _names_of(doc: JsonDoc, node: Int) -> List[String]:
    var out = List[String]()
    if node >= 0 and json_kind(doc, node) == JSON_OBJECT:
        for i in range(json_count(doc, node)):  # small-loop(an object's names)
            out.append(doc.names[node][i].copy())
    return out^


def _same_set(have: List[String], want: List[String]) -> Bool:
    if len(have) != len(want):
        return False
    for i in range(len(want)):  # small-loop(a set's names)
        var found = False
        for j in range(len(have)):  # small-loop(a set's names)
            if have[j] == want[i]:
                found = True
        if not found:
            return False
    return True


def _all_checks_true(doc: JsonDoc, node: Int) -> Bool:
    for i in range(json_count(doc, node)):  # small-loop(a case's checks)
        if json_kind(doc, json_item(doc, node, i)) != JSON_TRUE:
            return False
    return True


def _generation_cells(doc: JsonDoc, root: Int) raises -> List[String]:
    """`_cells(report)`: one line per case, "family/profile|checkpoints|parts", sorted; refused as the old one refuses."""
    if (_member_text(doc, root, String("profile")) != GENERATION_PROFILE
            or _member_text(doc, root, String("status")) != "CAPTURED_UNQUALIFIED"):
        raise Error("ValueError: incomplete or failed generation capture")
    var device = _member_text(doc, root, String("device"))
    if device != "cpu" and device != "gpu":
        raise Error("ValueError: missing execution device")
    var want_parts: List[String] = [String("logits"), String("greedy"), String("sampled"), String("streamed"),
                                    String("resumed"), String("eos")]
    var want_checks: List[String] = [String("repeat"), String("stream"), String("resume"), String("eos"),
                                     String("no_python"), String("corruption_detected")]
    var cases = json_member(doc, root, String("cases"))
    var rows = List[String]()
    for i in range(json_count(doc, cases) if cases >= 0 else 0):  # small-loop(the capture's cases: four)
        var c = json_item(doc, cases, i)
        var key = _member_text(doc, c, String("family")) + "/" + _member_text(doc, c, String("numeric_profile"))
        var known = (key == "llama/fp32_v1" or key == "mamba/fp32_v1" or key == "mamba2/fp32_v1"
                     or key == "llama/fixed15_v1")
        for j in range(len(rows)):  # small-loop(the cases seen)
            if rows[j].startswith(key + "|"):
                known = False
        if not known:
            raise Error("ValueError: duplicate or unexpected generation case")
        var parts = json_member(doc, c, String("parts"))
        var checks = json_member(doc, c, String("checks"))
        if (not _same_set(_names_of(doc, parts), want_parts) or not _same_set(_names_of(doc, checks), want_checks)
                or not _all_checks_true(doc, checks)):
            raise Error("ValueError: missing or failed generation checks/outputs")
        var vendor = _member_text(doc, c, String("vendor"))
        var mode = json_member(doc, c, String("mode"))
        var vendor_ok = vendor == "cpu" if device == "cpu" else (vendor == "metal" or vendor == "cuda"
                                                                  or vendor == "hip")
        if mode < 0 or doc.text[mode] != "1" or not vendor_ok:
            raise Error("ValueError: native vendor/mode readback differs from requested execution")
        var ck = json_member(doc, c, String("checkpoints"))
        if ck < 0 or json_count(doc, ck) == 0:
            raise Error("ValueError: missing or invalid retained digest")
        var line = key + "|"
        var a = _object_lines(doc, ck, String("missing or invalid retained digest"))
        var b = _object_lines(doc, parts, String("missing or invalid retained digest"))
        for j in range(len(a)):  # small-loop(the case's checkpoint files)
            line += a[j] + ";"
        line += "|"
        for j in range(len(b)):  # small-loop(the case's parts)
            line += b[j] + ";"
        rows.append(line^)
    if len(rows) != 4:
        raise Error("ValueError: generation capture is missing requested cases")
    return _sorted(rows^)


def generation_compare(left_text: String, right_text: String) raises -> Bool:
    """`compare(left, right)` of the old verify-generation: the same source, then every case's checkpoints and parts."""
    var ld = JsonDoc()
    var lr = _parse(left_text, ld, String("the expected capture"))
    var rd = JsonDoc()
    var rr = _parse(right_text, rd, String("the capture"))
    var source = _member_text(ld, lr, String("source_sha256"))
    if source.byte_length() == 0 or source != _member_text(rd, rr, String("source_sha256")):
        raise Error("ValueError: generation source differs")
    var a = _generation_cells(ld, lr)
    var b = _generation_cells(rd, rr)
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the cases)
        if a[k] != b[k]:
            return False
    return True


def verify_generation(device: String, out_path: String, expect_path: String) raises -> String:
    """`python -m mojolearn verify-generation --device D --out PATH [--expect CAPTURE]` (cmd_verify_generation): the
    capture written to `out_path` (its directory made), checked as `_cells` checks it, compared with `expect_path`'s
    capture when given (comparison MATCH / DIFFER written into the report); the answer's lines are the old printed
    JSON line, its exit 0 (captured, matched) or 1 (failed or differs)."""
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "verify-generation: --out is required")
    var lines = List[String]()
    var report = String("")
    try:
        report = generation_capture(device)
        var doc = JsonDoc()
        var root = _parse(report, doc, String("the capture"))
        var failed = _member_text(doc, root, String("error"))
        if failed.byte_length() > 0:
            raise Error(failed)  # the case's own refusal, as the old capture re-raised it (the report is still written)
        _ = _generation_cells(doc, root)
        var comparison = String("PENDING")
        var code = 0
        if expect_path.byte_length() > 0:
            var matched = generation_compare(_read_file_text(expect_path), report)
            comparison = String("MATCH") if matched else String("DIFFER")
            json_put(doc, root, String("comparison"), json_add_string(doc, comparison))
            report = _doc_text(doc, root)
            code = 0 if matched else 1
        _write_file(out_path, _text_list(report))
        var cases = json_member(doc, root, String("cases"))
        lines.append(String('{"status": ') + _quoted(_member_text(doc, root, String("status"))) + ', "cases": '
            + String(json_count(doc, cases)) + ', "comparison": ' + _quoted(comparison) + ', "out": '
            + _quoted(out_path) + "}")
        return _answer(lines, code, report)
    except error:
        if report.byte_length() > 0:
            try:
                _write_file(out_path, _text_list(report))
            except:
                pass
        lines.append(String('{"status": "FAILED", "error": ') + _quoted(String(error)) + ', "out": '
            + _quoted(out_path) + "}")
        return _answer(lines, 1, report)


# ---------------------------------------------------------------- verify-causal-lm


def _architectures() -> List[Tuple[String, Bool]]:
    """ARCHITECTURES of the old command, in its order."""
    return [(String("llama"), False), (String("llama"), True), (String("mistral"), False), (String("qwen2"), False),
            (String("qwen3"), False), (String("phi3"), False), (String("mamba"), True), (String("mamba2"), True)]


def _formats_of(text: String) raises -> List[String]:
    """The --formats words (comma-separated; "" the old CLI's default, all three), distinct and supported."""
    var out = List[String]()
    var given = text.copy() if text.byte_length() > 0 else String("float32,bfloat16,int8")
    var parts = given.split(",")
    for k in range(len(parts)):  # small-loop(the formats: three at most)
        var word = String(String(parts[k]).strip())
        if word != "float32" and word != "bfloat16" and word != "int8":
            raise Error("ValueError: formats must be distinct supported formats")
        for j in range(len(out)):  # small-loop(the formats so far)
            if out[j] == word:
                raise Error("ValueError: formats must be distinct supported formats")
        out.append(word^)
    if len(out) == 0:
        raise Error("ValueError: formats must be distinct supported formats")
    return out^


struct _LmCase(Movable):
    var architecture: String
    var tied: Bool
    var weight_format: String
    var checks: List[Tuple[String, Bool]]
    var parts: List[Tuple[String, String]]
    var checkpoints: List[Tuple[String, String]]

    def __init__(out self, var architecture: String, tied: Bool, var weight_format: String):
        self.architecture = architecture^
        self.tied = tied
        self.weight_format = weight_format^
        self.checks = List[Tuple[String, Bool]]()
        self.parts = List[Tuple[String, String]]()
        self.checkpoints = List[Tuple[String, String]]()


def _lm_case(architecture: String, tied: Bool, weight_format: String, k: Int) raises -> _LmCase:
    """`capture_case(root, architecture, tied, weight_format, device)` (module note)."""
    var f = _fixture(architecture, tied)
    var label = architecture + "-" + (String("True") if tied else String("False")) + "-" + weight_format
    var root = _scratch_case(String("lm-") + label)
    var w = _write_checkpoint(root, f)
    var out = _LmCase(architecture.copy(), tied, weight_format.copy())
    try:
        var lm = _load(root, f.config, weight_format, String(""), 1000 + 4 * k)
        var rows: List[List[Int]] = [[1, 7, 3, 11, 5], [2, 9, 2, 4, 8]]
        var v = lm.v
        var full = _forward(lm, _ids(rows, 0, 5), 2, 5)
        var state = causal_core_allocate(lm, 2, 8)
        var prefill = _forward_on(lm, state, _ids(rows, 0, 3), 2, 3)
        var step1 = _forward_on(lm, state, _ids(rows, 3, 4), 2, 1)
        var step2 = _forward_on(lm, state, _ids(rows, 4, 5), 2, 1)
        var joined = List[Float32](capacity=2 * 5 * v)
        for b in range(2):  # small-loop(the rows: two)
            for j in range(3 * v):  # small-loop(one row's prefill logits)
                joined.append(prefill[b * 3 * v + j])
            for j in range(v):  # small-loop(one row's first step logits)
                joined.append(step1[b * v + j])
            for j in range(v):  # small-loop(one row's second step logits)
                joined.append(step2[b * v + j])
        var batches = List[Float32](capacity=2 * 5 * v)
        for b in range(2):  # small-loop(each row alone)
            var one: List[List[Int]] = [rows[b].copy()]
            batches.extend(_forward(lm, _ids(one, 0, 5), 1, 5))
        causal_core_reset(lm, state)
        var reset = _forward_on(lm, state, _ids(rows, 0, 5), 2, 5)
        var again = _load(root, f.config, weight_format, String(""), 1000 + 4 * k + 1)
        var reloaded = _forward(again, _ids(rows, 0, 5), 2, 5)
        causal_core_close(again)
        var o = CausalOptions()
        var wrote = 0
        var greedy = causal_core_generate(lm, _ids(rows, 0, 3), 2, 3, 2, o, wrote)
        var repeated = causal_core_generate(lm, _ids(rows, 0, 3), 2, 3, 2, o, wrote)
        var fault_model = _build(_bypassed(architecture, tied), weight_format, 1000 + 4 * k + 2)
        var fault = _forward(fault_model, _ids(rows, 0, 5), 2, 5)
        causal_core_close(fault_model)
        var d_full = _digest_f32(full)
        out.checks.append((String("prefill_step"), d_full == _digest_f32(joined)))
        out.checks.append((String("batch"), d_full == _digest_f32(batches)))
        out.checks.append((String("reset"), d_full == _digest_f32(reset)))
        out.checks.append((String("reload"), d_full == _digest_f32(reloaded)))
        out.checks.append((String("greedy_repeat"), _digest_i32(greedy) == _digest_i32(repeated)))
        out.checks.append((String("state_positions"), state.positions == 5))
        out.checks.append((String("tensor_mapping"), len(lm.unused) == 0))
        out.checks.append((String("composition_fault_detected"), _digest_f32(fault) != d_full))
        out.parts.append((String("logits"), d_full))
        out.parts.append((String("prefill"), _digest_f32(prefill)))
        out.parts.append((String("decode_1"), _digest_f32(step1)))
        out.parts.append((String("decode_2"), _digest_f32(step2)))
        out.parts.append((String("greedy"), _digest_i32(greedy)))
        out.parts.append((String("state"), _state_digest(lm, state)))
        out.checkpoints = _checkpoint_digests(w)
        causal_core_close(lm)
    except error:
        _remove(w)
        raise error^
    _remove(w)
    return out^


def causal_lm_capture(device: String, formats_text: String) raises -> String:
    """`capture(device, formats)` of the old verify-causal-lm: the report (module note) as JSON text."""
    _admit_identical("loaded-model proof requires numeric_mode=identical")
    var dev = _device_admit(device)
    var formats = _formats_of(formats_text)
    var doc = JsonDoc()
    var root = json_add_object(doc)
    var fl = json_add_array(doc)
    for k in range(len(formats)):  # small-loop(the formats)
        json_push(doc, fl, json_add_string(doc, formats[k]))
    json_put(doc, root, String("formats"), fl)
    json_put(doc, root, String("repeats"), json_add_int(doc, 2))
    json_put(doc, root, String("platform"), json_add_string(doc, String("mojolearn-core C library ")
        + package_version()))
    json_put(doc, root, String("backend"), json_add_string(doc, member_used_vendor_name(MEMBER_ROUTE_VENDOR)))
    json_put(doc, root, String("layer_devices"), json_add_null(doc))
    json_put(doc, root, String("profile"), json_add_string(doc, String(CAUSAL_LM_PROFILE)))
    json_put(doc, root, String("device"), json_add_string(doc, dev))
    var cases = json_add_array(doc)
    var ok = True
    var archs = _architectures()
    var k = 0
    for a in range(len(archs)):  # driver-loop: over the architectures (each loads its models)
        for fm in range(len(formats)):  # driver-loop: over the formats
            var c = _lm_case(archs[a][0], archs[a][1], formats[fm], k)
            k += 1
            var node = json_add_object(doc)
            json_put(doc, node, String("architecture"), json_add_string(doc, c.architecture))
            json_put(doc, node, String("tied"), json_add_bool(doc, c.tied))
            json_put(doc, node, String("weight_format"), json_add_string(doc, c.weight_format))
            json_put(doc, node, String("checks"), _checks_object(doc, c.checks))
            json_put(doc, node, String("parts"), _pairs_object(doc, c.parts))
            json_put(doc, node, String("checkpoint_sha256"), _pairs_object(doc, c.checkpoints))
            json_push(doc, cases, node)
            if not _all_true(c.checks):
                ok = False
    json_put(doc, root, String("status"), json_add_string(doc, String("CAPTURED_UNQUALIFIED") if ok
                                                           else String("PROPERTY_FAILURE")))
    json_put(doc, root, String("native_fault"), json_add_string(doc, String("OWED")))
    json_put(doc, root, String("physical_execution"), json_add_string(doc, String("OWED")))
    json_put(doc, root, String("cases"), cases)
    json_put(doc, root, String("source_sha256"), json_add_string(doc, capture_source()))
    json_put(doc, root, String("capture_commit"), json_add_null(doc))
    return _doc_text(doc, root)


def _causal_cells(doc: JsonDoc, root: Int, drop_state: Bool) raises -> List[String]:
    """`cells(report)` of the old comparison: one line per case "architecture/tied/format|checkpoints|parts", sorted;
    `drop_state` leaves the state part out (CPU against GPU)."""
    if _member_text(doc, root, String("status")) != "CAPTURED_UNQUALIFIED":
        raise Error("ValueError: incomplete or failed capture")
    var cases = json_member(doc, root, String("cases"))
    if cases < 0 or json_count(doc, cases) == 0:
        raise Error("ValueError: incomplete or failed capture")
    var fl = json_member(doc, root, String("formats"))
    var formats = List[String]()
    for i in range(json_count(doc, fl) if fl >= 0 else 0):  # small-loop(the formats)
        formats.append(json_string(doc, json_item(doc, fl, i)))
    var repeats = json_member(doc, root, String("repeats"))
    var joined = String("")
    for i in range(len(formats)):  # small-loop(the formats)
        if i > 0:
            joined += ","
        joined += formats[i]
    try:
        _ = _formats_of(joined)
    except:
        raise Error("ValueError: invalid capture scope or repetitions")
    if len(formats) == 0 or repeats < 0 or doc.text[repeats] != "2":
        raise Error("ValueError: invalid capture scope or repetitions")
    var want_checks: List[String] = [String("prefill_step"), String("batch"), String("reset"), String("reload"),
                                     String("greedy_repeat"), String("state_positions"), String("tensor_mapping"),
                                     String("composition_fault_detected")]
    var want_parts: List[String] = [String("logits"), String("prefill"), String("decode_1"), String("decode_2"),
                                    String("greedy"), String("state")]
    var rows = List[String]()
    for i in range(json_count(doc, cases)):  # small-loop(the capture's cases)
        var c = json_item(doc, cases, i)
        var tied = json_member(doc, c, String("tied"))
        var key = (_member_text(doc, c, String("architecture")) + "/"
                   + (String("True") if tied >= 0 and json_kind(doc, tied) == JSON_TRUE else String("False")) + "/"
                   + _member_text(doc, c, String("weight_format")))
        for j in range(len(rows)):  # small-loop(the cases seen)
            if rows[j].startswith(key + "|"):
                raise Error("ValueError: duplicate or failed case")
        var checks = json_member(doc, c, String("checks"))
        var parts = json_member(doc, c, String("parts"))
        var ck = json_member(doc, c, String("checkpoint_sha256"))
        if (not _same_set(_names_of(doc, checks), want_checks) or not _all_checks_true(doc, checks)
                or not _same_set(_names_of(doc, parts), want_parts) or ck < 0 or json_count(doc, ck) == 0):
            raise Error("ValueError: duplicate or failed case")
        var line = key + "|"
        var a = _object_lines(doc, ck, String("invalid numerical or checkpoint digest"))
        var b = _object_lines(doc, parts, String("invalid numerical or checkpoint digest"),
                              String("state") if drop_state else String(""))
        for j in range(len(a)):  # small-loop(the case's checkpoint files)
            line += a[j] + ";"
        line += "|"
        for j in range(len(b)):  # small-loop(the case's parts)
            line += b[j] + ";"
        rows.append(line^)
    var archs = _architectures()
    if len(rows) != len(archs) * len(formats):
        raise Error("ValueError: capture missing requested architecture/format cases")
    return _sorted(rows^)


def causal_lm_compare(left_text: String, right_text: String, mut notes: String) raises -> Bool:
    """`compare(left, right, notes)` of the old verify-causal-lm. CPU against GPU: every part but the state, whose
    agreement is recorded in `notes` (a JSON object text) and not required."""
    var ld = JsonDoc()
    var lr = _parse(left_text, ld, String("the left capture"))
    var rd = JsonDoc()
    var rr = _parse(right_text, rd, String("the right capture"))
    var source = _member_text(ld, lr, String("source_sha256"))
    if (_member_text(ld, lr, String("profile")) != CAUSAL_LM_PROFILE
            or _member_text(rd, rr, String("profile")) != CAUSAL_LM_PROFILE or source.byte_length() == 0
            or source != _member_text(rd, rr, String("source_sha256"))):
        raise Error("ValueError: profile mismatch")
    var devices_differ = _member_text(ld, lr, String("device")) != _member_text(rd, rr, String("device"))
    var a = _causal_cells(ld, lr, devices_differ)
    var b = _causal_cells(rd, rr, devices_differ)
    if devices_differ:
        var with_a = _causal_cells(ld, lr, False)
        var with_b = _causal_cells(rd, rr, False)
        var differ = List[String]()
        for k in range(min(len(with_a), len(with_b))):  # small-loop(the cases)
            if with_a[k] != with_b[k] and a[k] == b[k]:
                differ.append(String(with_a[k].split("|")[0]))
        notes = String('{"host_device_state": ') + (_quoted(String("DIFFERS")) if len(differ) > 0
                                                     else _quoted(String("EQUAL")))
        notes += ', "cases": ' + String(len(a)) + ', "state_differs": ['
        for k in range(len(differ)):  # small-loop(the cases whose state differs)
            if k > 0:
                notes += ", "
            notes += _quoted(differ[k])
        notes += "]}"
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the cases)
        if a[k] != b[k]:
            return False
    return True


def verify_causal_lm(device: String, formats_text: String, out_path: String, left_path: String,
                     right_path: String) raises -> String:
    """`python -m mojolearn verify-causal-lm (--output PATH | --compare LEFT RIGHT) [--device D] [--formats F...]`
    (`_causal_lm_dispatch`): with LEFT and RIGHT, the two captures compared without executing anything (the printed
    status NUMERICAL_MATCH_UNQUALIFIED or DIVERGENT, exit 0 or 1); else a fresh capture written to `out_path`, which
    must not exist (evidence is never overwritten), status printed, exit 0 when CAPTURED_UNQUALIFIED else 1."""
    var lines = List[String]()
    if left_path.byte_length() > 0 or right_path.byte_length() > 0:
        if left_path.byte_length() == 0 or right_path.byte_length() == 0:
            raise Error("ValueError: " + _WORDS + "verify-causal-lm: --compare takes LEFT and RIGHT")
        # 2026-12-16: a comparison runs nothing, so device, formats and output (a capture's) are refused beside it;
        # they were ignored
        if device.byte_length() > 0 or formats_text.byte_length() > 0 or out_path.byte_length() > 0:
            raise Error("ValueError: " + _WORDS + "verify-causal-lm: a comparison (compare_left, compare_right) "
                + "runs nothing; device, formats and output are a capture's and are not taken with it")
        var notes = String("")
        var equal = causal_lm_compare(_read_file_text(left_path), _read_file_text(right_path), notes)
        var line = String('{"status": ') + _quoted(String("NUMERICAL_MATCH_UNQUALIFIED") if equal
                                                   else String("DIVERGENT")) + ', "release_qualified": false'
        if notes.byte_length() > 0:
            line += ', "recorded": [' + notes + "]"
        line += "}"
        lines.append(line^)
        return _answer(lines, 0 if equal else 1, String(""))
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "verify-causal-lm: one of --output or --compare is required")
    if exists(out_path):
        raise Error("ValueError: capture output already exists; choose a new path to preserve evidence")
    var report = causal_lm_capture(device, formats_text)
    _write_file(out_path, _text_list(report))
    var doc = JsonDoc()
    var root = _parse(report, doc, String("the capture"))
    var status = _member_text(doc, root, String("status"))
    lines.append(String('{"status": ') + _quoted(status) + ', "output": ' + _quoted(out_path)
        + ', "release_qualified": false}')
    return _answer(lines, 0 if status == "CAPTURED_UNQUALIFIED" else 1, report)
