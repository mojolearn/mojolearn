# SPDX-License-Identifier: Apache-2.0
"""The UNPACK of `mojolearn.LanguageModel(...)` (lane p090n-bytelm, 2026-12-01): the decoder language model of
`LanguageModelConfig` (the byte language model's architecture, training/byte_lm.mojo) as a compiled Sequential of
the model's existing public layers, as `UNet` is (bindings/sequential_unet_unpack.mojo).

    embedding(vocab_size, d_model)
    transformer_block(n_heads, intermediate, n_kv_heads=n_kv)   n_layers times, every other option the default:
        pre-RMSNorm (eps 1e-6), grouped-query causal attention with rotary embeddings (theta 10000), residual,
        RMSNorm, SwiGLU MLP, residual; no biases (the Llama decoder layer, transformers modeling_llama.py)
    lm_head(vocab_size)                                         untied, no final norm (the byte LM's head)
    compile(loss="token_cross_entropy", optimizer="adamw", lr, beta1, beta2, eps, weight_decay)

Why `transformer_block` and not composed layers: the byte LM's block (training/byte_lm.mojo `_block_weights`) and
the transformer_block kind (autograd/nn_block_kinds.mojo, through autograd/block_step_ops.mojo `_run_attn_on`) both
run `llama_decoder_layer_forward` over a `LlamaDeviceWeights` of the same nine tensors in the same constructor
order (norm1, norm2, q, k, v, o, gate, up, down), with the defaults of `BlockOptions` (rmsnorm, eps 1e-6, rope theta
10000, swiglu, no biases, no qk-norm): the FUSED block kernels ("Fused kernels stay"). The composed form
(rms_norm + attention + gated linears) would replace them with the generic layers.

The parameter registry and the layout map. `LanguageModelTrainer.parameter_registry(shape)` names
`embed`, `block{i}.{norm1_w, w_q, w_k, w_v, w_o, norm2_w, w_gate, w_up, w_down}` and `lm_head`, every tensor in
PyTorch's (out, in) layout; the Sequential's `params_` is

    [0, V*d)                       layer 0 embedding.weight (V, d)                     <- embed
    V*d + i*R + at[k]              layer 1+i transformer_block piece k               <- block{i}.<registry name>
    V*d + n*R                      layer n+1 lm_head.weight (V, d)                     <- lm_head

with R the block's packed weights (block_part_floats: the twenty-piece layout of `Session.attention_block`, absent
pieces and the alignment gaps zero) and at[k] = block_offsets(block_weight_sizes(...))[k], piece k of the block in
the order input_layernorm, post_attention_layernorm, q, k, v, o, gate, up, down. Registry tensor local index
(norm1_w 0, w_q 1, w_k 2, w_v 3, w_o 4, norm2_w 5, w_gate 6, w_up 7, w_down 8) is block piece
_LM_PIECE[local] = (0, 2, 3, 4, 5, 1, 6, 7, 8). Every tensor keeps its (out, in) layout: no transpose. `parameters=`
(a flat registry vector or a dict by registry name) is copied once through this map at construction; the map's
total is checked against the model's own parameter count, so a layout that drifted is refused, never misread.

Construction only (one call per model, before any fit): no kernel runs here."""
from std.python import Python, PythonObject
from std.memory import unsafe_memcpy
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_contains, py_fields, py_item, py_setitem, py_type
from bindings.sequential_description_unpack import sequential_fields, SequentialDescription, _positive, _integer
from bindings.sequential_description_pack import sequential_add, sequential_compile, sequential_native_description
from bindings.sequential_keys_unpack import sequential_keys
from bindings.sequential_arrays_door import sequential_array, sequential_address, sequential_input
from bindings.admitted_sequence_door import admit_nd_f32
from bindings.byte_lm_metadata_pyapi_run import _config_names
from bindings.py_balanced import py_get
from bindings.sequential_arrays_door import sequential_x_snapshot
from bindings.sequential_execution_pack import sequential_entries, _sequential_lengths, _sequential_resident_block
from core.cast_in import CastIn
from autograd.block_step_ops import OPS_ATTN_STEP, block_weight_sizes, block_offsets, block_guard
from autograd.model_execution import model_counts_native
from autograd.model import OUT_NEXT_TOKEN
from autograd.model_blocks import LAYER_LM_HEAD
from autograd.model_descriptor import MODEL_PREDICT, model_descriptor_words
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_execute

# LanguageModel's argument tuple, as python/mojolearn/_x_sequence_language_model.py passes it
comptime LM_ARG_CONFIG = 0
comptime LM_ARG_PARAMETERS = 1
comptime LM_ARG_LR = 2
comptime LM_ARG_BETAS = 3
comptime LM_ARG_EPS = 4
comptime LM_ARG_WEIGHT_DECAY = 5
comptime LM_ARG_MODE = 6
comptime LM_ARG_DEVICE = 7
comptime LM_ARG_IGNORE_INDEX = 8  # lane p090n-sambafix: compile's ignore_index for token_cross_entropy (None: none)
comptime LM_ARGS = 9

#: the key of the language model's config class in its call context (python/mojolearn/_x_sequence_language_model.py
#: copies the Sequential context and adds it; bindings/sequential_admission_door.mojo admits the config by it)
comptime LM_CONFIG_CLASS_KEY = "language_model_config_class"

#: LanguageModelConfig's limit on the sequence length (training/byte_lm_config.mojo validate)
comptime LM_MAX_LENGTH = 8192

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct LanguageModelPlan(Copyable, Movable):
    """The admitted LanguageModel arguments: the config's nine dimensions (batch, length, d_model, n_heads, n_kv,
    head_dim, intermediate, n_layers, vocab_size) and the optimizer's words."""
    var d: List[Int]
    var lr: PythonObject
    var beta1: PythonObject
    var beta2: PythonObject
    var eps: PythonObject
    var weight_decay: PythonObject
    var ignore_index: PythonObject  # None, or the int compile admits (bindings/nn_optim_compile_pack.mojo)

    def __init__(out self):
        self.d = [2, 32, 32, 4, 2, 8, 64, 2, 256]  # LanguageModelConfig's defaults
        self.lr = PythonObject(1e-3)
        self.beta1 = PythonObject(0.9)
        self.beta2 = PythonObject(0.999)
        self.eps = PythonObject(1e-8)
        self.weight_decay = PythonObject(0.01)
        self.ignore_index = PythonObject(None)

    def length(self) -> Int:
        return self.d[1]

    def d_model(self) -> Int:
        return self.d[2]

    def n_heads(self) -> Int:
        return self.d[3]

    def n_kv(self) -> Int:
        return self.d[4]

    def head_dim(self) -> Int:
        return self.d[5]

    def intermediate(self) -> Int:
        return self.d[6]

    def n_layers(self) -> Int:
        return self.d[7]

    def vocab(self) -> Int:
        return self.d[8]


def language_model_plan(mut mods: NativeModules, args: PythonObject, context: PythonObject) raises -> LanguageModelPlan:
    """Admit LanguageModel's arguments (the refusals a user meets before any layer is appended). The config's
    type was admitted by the door's admission (exactly the connected LanguageModelConfig class, or None)."""
    if len(args) != LM_ARGS:
        raise Error("TypeError: LanguageModel takes a config and its keyword options")
    var b = mods.module("builtins")
    var plan = LanguageModelPlan()
    var config = args[LM_ARG_CONFIG]
    if config is not None:
        var fields = py_fields(config)
        var names = _config_names()
        for k in range(len(names)):  # small-loop(9 config dimensions): admission, no data
            plan.d[k] = _positive(py_item(fields, PythonObject(names[k])), names[k], 1, context)
    if plan.length() > LM_MAX_LENGTH:
        raise Error("LanguageModel: length must be at most " + String(LM_MAX_LENGTH))
    if plan.d_model() != plan.n_heads() * plan.head_dim():
        raise Error("LanguageModel: d_model must equal n_heads * head_dim")
    if plan.n_heads() % plan.n_kv() != 0:
        raise Error("LanguageModel: n_heads must be a multiple of n_kv")
    if plan.head_dim() % 2 != 0:
        raise Error("LanguageModel: head_dim must be even (rotary embeddings rotate pairs)")
    if plan.vocab() < 2:
        raise Error("LanguageModel: vocab_size must be at least 2")
    # the optimizer's words: checked here for their kind, and by compile's own admission for their range
    var betas = args[LM_ARG_BETAS]
    if not Bool(py=py_call(b.isinstance, betas, Python.tuple(b.tuple, b.list))) or len(betas) != 2:
        raise Error("betas must be a pair of floats")
    plan.lr = args[LM_ARG_LR]
    plan.beta1 = betas[0]
    plan.beta2 = betas[1]
    plan.eps = args[LM_ARG_EPS]
    plan.weight_decay = args[LM_ARG_WEIGHT_DECAY]
    plan.ignore_index = args[LM_ARG_IGNORE_INDEX]
    return plan^


def language_model_input_shape(plan: LanguageModelPlan) raises -> PythonObject:
    """The model's input_shape: one sample is `length` token ids."""
    return Python.tuple(plan.length())


def _lm_add(mut mods: NativeModules, model: PythonObject, kind: String, layer_args: PythonObject,
            keywords: PythonObject, context: PythonObject) raises:
    """Append one layer through `sequential_add` (as `model.add(kind, *layer_args)`)."""
    _ = sequential_add(mods, model, PythonObject(kind), layer_args, keywords, context)


def _put(items: PythonObject, value: PythonObject) raises:
    _ = py_call(items.append, value)


def _lm_compile_parts(mut mods: NativeModules, plan: LanguageModelPlan) raises -> PythonObject:
    """compile(loss="token_cross_entropy", optimizer="adamw", lr, beta1, beta2, eps, weight_decay) as
    Sequential.compile hands its options to the door: its first two tuples (options 0..19 and 20..44) with every
    option this call does not set at compile's own default (python/mojolearn/_x_sequence_model.py compile)."""
    var b = mods.module("builtins")
    var none = PythonObject(None)
    var first = Python.list()
    _put(first, PythonObject("token_cross_entropy"))  # loss
    _put(first, PythonObject("adamw"))                # optimizer
    _put(first, plan.lr)                              # lr
    _put(first, none)                                 # momentum
    _put(first, PythonObject(False))                  # nesterov
    _put(first, plan.beta1)                           # beta1
    _put(first, plan.beta2)                           # beta2
    _put(first, plan.eps)                             # eps
    _put(first, plan.weight_decay)                    # weight_decay
    _put(first, PythonObject("constant"))             # schedule (the byte LM's constant rate)
    _put(first, PythonObject(1))                      # step_size
    _put(first, none)                                 # gamma
    _put(first, PythonObject(1.0))                    # huber_delta
    _put(first, PythonObject(1e-4))                   # tol
    _put(first, PythonObject(0))                      # n_iter_no_change
    _put(first, PythonObject("mean"))                 # reduction (the mean over every token)
    _put(first, PythonObject(1.0))                    # pos_weight
    _put(first, PythonObject(1.0))                    # beta
    _put(first, PythonObject(0))                      # blank
    _put(first, PythonObject(False))                  # zero_infinity
    var second = Python.list()
    _put(second, PythonObject(0.99))                  # alpha
    _put(second, PythonObject(False))                 # centered
    _put(second, PythonObject(0.0))                   # lr_decay
    _put(second, PythonObject(0.0))                   # initial_accumulator_value
    _put(second, none)                                # max_grad_norm (no clipping, as the byte LM)
    _put(second, PythonObject(False))                 # trust_clip
    _put(second, PythonObject(False))                 # always_adapt
    _put(second, none)                                # milestones
    _put(second, none)                                # T_max
    _put(second, PythonObject(0.0))                   # eta_min
    _put(second, none)                                # T_0
    _put(second, PythonObject(1))                     # T_mult
    _put(second, PythonObject(0))                     # warmup_steps
    _put(second, none)                                # total_steps
    _put(second, PythonObject(0.3))                   # pct_start
    _put(second, PythonObject("cos"))                 # anneal_strategy
    _put(second, PythonObject(25.0))                  # div_factor
    _put(second, PythonObject(1e4))                   # final_div_factor
    _put(second, PythonObject(False))                 # three_phase
    _put(second, none)                                # factor
    _put(second, PythonObject(10))                    # patience
    _put(second, PythonObject(1e-4))                  # threshold
    _put(second, PythonObject(0))                     # cooldown
    _put(second, PythonObject(0.0))                   # min_lr
    _put(second, PythonObject(True))                  # cycle_momentum
    if plan.ignore_index is None:
        return Python.tuple(py_call(b.tuple, first), py_call(b.tuple, second))
    # lane p090n-sambafix: an ignore_index given to LanguageModel reaches compile's fourth tuple
    # (bindings/nn_optim_compile_pack.mojo NN_COMPILE_EXTRA) beside compile's defaults of every other value; a
    # model built without it compiles from the two tuples above, the words it had
    var extra = Python.list()
    _put(extra, PythonObject(1.0 / 3))                # start_factor
    _put(extra, PythonObject(1.0))                    # end_factor
    _put(extra, PythonObject(5))                      # total_iters
    _put(extra, PythonObject(1.0))                    # power
    _put(extra, none)                                 # base_lr
    _put(extra, none)                                 # max_lr
    _put(extra, PythonObject(2000))                   # step_size_up
    _put(extra, none)                                 # step_size_down
    _put(extra, PythonObject("triangular"))           # mode
    _put(extra, none)                                 # scale_fn
    _put(extra, PythonObject("cycle"))                # scale_mode
    _put(extra, PythonObject(4e-3))                   # momentum_decay
    _put(extra, PythonObject(False))                  # decoupled_weight_decay
    _put(extra, PythonObject(0.9))                    # rho
    _put(extra, none)                                 # clip_grad_value
    _put(extra, PythonObject(1))                      # accumulation_steps
    _put(extra, PythonObject(True))                   # log_input
    _put(extra, PythonObject(False))                  # full
    _put(extra, PythonObject(1.0))                    # margin
    _put(extra, plan.ignore_index)                    # ignore_index
    _put(extra, PythonObject(1))                      # p
    return Python.tuple(py_call(b.tuple, first), py_call(b.tuple, second), Python.tuple(none, none),
                        py_call(b.tuple, extra))


def sequential_language_model_layers(mut mods: NativeModules, model: PythonObject, plan: LanguageModelPlan,
                                     context: PythonObject) raises:
    """Append the decoder of `plan` to `model` (a Sequential just constructed with language_model_input_shape)
    and compile it."""
    var keywords = Python.dict()
    var none = PythonObject(None)
    _lm_add(mods, model, "embedding", Python.tuple(plan.vocab(), plan.d_model()), keywords, context)
    for _ in range(plan.n_layers()):  # driver-loop: over the decoder layers (model structure, no data)
        # transformer_block's sixteen arguments in its order (n_heads, intermediate_size, n_kv_heads, window,
        # rope_theta, rope_dim, rope_scaling, qkv_bias, o_bias, norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm,
        # attn_softcap): the byte LM's block, every option the block's default
        var block = Python.list()
        _put(block, PythonObject(plan.n_heads()))
        _put(block, PythonObject(plan.intermediate()))
        _put(block, PythonObject(plan.n_kv()))
        _put(block, PythonObject(0))
        _put(block, PythonObject(10000.0))
        _put(block, none)
        _put(block, none)
        _put(block, PythonObject(False))
        _put(block, PythonObject(False))
        _put(block, PythonObject("rmsnorm"))
        _put(block, PythonObject(1e-6))
        _put(block, PythonObject(False))
        _put(block, PythonObject("swiglu"))
        _put(block, PythonObject(False))
        _put(block, PythonObject(False))
        _put(block, none)
        _lm_add(mods, model, "transformer_block", py_call(mods.module("builtins").tuple, block), keywords, context)
    _lm_add(mods, model, "lm_head", Python.tuple(plan.vocab(), none), keywords, context)
    _ = sequential_compile(mods, model, _lm_compile_parts(mods, plan), context)


# ---------------------------------------------------------------- the registry <-> params_ map
comptime _LM_BLOCK_TENSORS = 9


def _lm_piece(local: Int) -> Int:
    """The transformer_block piece of registry tensor `local` of a block (module note: _LM_PIECE)."""
    if local == 0:
        return 0  # norm1_w -> input_layernorm.weight
    if local == 5:
        return 1  # norm2_w -> post_attention_layernorm.weight
    if local >= 1 and local <= 4:
        return local + 1  # w_q, w_k, w_v, w_o -> q_proj, k_proj, v_proj, o_proj
    return local  # w_gate, w_up, w_down -> gate_proj, up_proj, down_proj


struct LanguageModelLayout(Copyable, Movable):
    """Per registry tensor j (registry order): its offset in params_, its element count and its shape."""
    var offsets: List[Int]
    var counts: List[Int]
    var shapes: List[List[Int]]
    var names: List[String]
    var registry_total: Int
    var params_total: Int

    def __init__(out self, plan: LanguageModelPlan) raises:
        var dm = plan.d_model()
        var kd = plan.n_kv() * plan.head_dim()
        var ff = plan.intermediate()
        var v = plan.vocab()
        var n = plan.n_layers()
        # the block's packed layout as the transformer_block kind lays it in params_ (autograd/nn_block_kinds.mojo
        # _padded): b and s_max do not change the sizes; the defaults' options are the eight-word form
        var ints: List[Int] = [1, dm, plan.n_heads(), plan.n_kv(), plan.head_dim(), ff, plan.length(), 0]
        var sizes = block_weight_sizes(OPS_ATTN_STEP, ints)
        var at = block_offsets(sizes, block_guard(OPS_ATTN_STEP))
        var region = at[len(at) - 1]
        var block_shapes: List[List[Int]] = [[dm], [dm, dm], [kd, dm], [kd, dm], [dm, dm], [dm], [ff, dm], [ff, dm],
                                             [dm, ff]]
        var block_names = [String("norm1_w"), String("w_q"), String("w_k"), String("w_v"), String("w_o"),
                           String("norm2_w"), String("w_gate"), String("w_up"), String("w_down")]
        self.offsets = List[Int]()
        self.counts = List[Int]()
        self.shapes = List[List[Int]]()
        self.names = List[String]()
        self.registry_total = 0
        self.params_total = 0
        self.offsets.append(0)
        self.counts.append(v * dm)
        self.shapes.append([v, dm])
        self.names.append(String("embed"))
        var total = v * dm
        for layer in range(n):  # driver-loop: over the decoder layers (model structure)
            var base = v * dm + layer * region
            for local in range(_LM_BLOCK_TENSORS):  # small-loop(the nine tensors of one block)
                var piece = _lm_piece(local)
                var count = block_shapes[local][0] * (block_shapes[local][1] if len(block_shapes[local]) > 1 else 1)
                if sizes[piece] != count:
                    raise Error("LanguageModel: block piece " + String(piece) + " holds " + String(sizes[piece])
                                + " values, the registry's " + block_names[local] + " " + String(count))
                self.offsets.append(base + at[piece])
                self.counts.append(count)
                self.shapes.append(block_shapes[local].copy())
                self.names.append(String("block") + String(layer) + "." + block_names[local])
                total += count
        self.offsets.append(v * dm + n * region)
        self.counts.append(v * dm)
        self.shapes.append([v, dm])
        self.names.append(String("lm_head"))
        total += v * dm
        self.registry_total = total
        self.params_total = 2 * v * dm + n * region


def _lm_copy(dst: Int, src: Int, count: Int):
    unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=src), count=count)


def _lm_same_shape(value: PythonObject, shape: List[Int]) raises -> Bool:
    if Int(py=value.ndim) != len(shape):
        return False
    for k in range(len(shape)):  # small-loop(rank <= 2): a tensor's shape words
        if Int(py=value.shape[k]) != shape[k]:
            return False
    return True


def sequential_language_model_parameters(mut mods: NativeModules, model: PythonObject, plan: LanguageModelPlan,
                                         parameters: PythonObject, context: PythonObject) raises:
    """Write `parameters` (the registry's flat float32 vector of n_total values, or a dict of every registry name
    to its tensor) into the model's params_ through the layout map, and set the fields load_state_dict sets, so
    predict, train_step and fit (without resume) start from them. One copy a tensor, once per model."""
    var nk = sequential_keys()
    var b = mods.module("builtins")
    var fields = sequential_fields(model)
    var layout = LanguageModelLayout(plan)
    var sample = py_item(fields, nk[].k_input_shape)
    var description_owner = sequential_native_description(mods, model, PythonObject(plan.length()), sample)
    var description = description_owner.downcast_value_ptr[SequentialDescription]()
    if not description[].counts_ready:
        var counts = model_counts_native(description[].program, description[].scalars)
        description[].parameter_count = counts[0]
        description[].output_count = counts[1]
        description[].counts_ready = True
    var n_params = description[].parameter_count
    var n_out = description[].output_count
    _ = description_owner^
    if n_params != layout.params_total:
        raise Error("LanguageModel: the model holds " + String(n_params) + " parameters where the registry map lays "
                    + String(layout.params_total) + "; the transformer_block layout changed")
    var f32 = py_item(context, nk[].k_float32)
    var params = sequential_array(mods, Python.tuple(n_params), f32, context)
    var dst = Int(py=sequential_address(params))
    var tensors = len(layout.names)
    if Bool(py=py_call(b.isinstance, parameters, b.dict)):
        if len(parameters) != tensors:
            raise Error("parameters must name exactly the " + String(tensors) + " registry tensors (embed, "
                        + "block{i}.norm1_w .. block{i}.w_down, lm_head)")
        for j in range(tensors):  # driver-loop: over the registry tensors (model structure)
            var key = PythonObject(layout.names[j])
            if not py_contains(parameters, key):
                raise Error("parameters is missing " + layout.names[j])
            var given = sequential_input(py_item(parameters, key), context)
            if not _lm_same_shape(given, layout.shapes[j]):
                raise Error("parameters[" + layout.names[j] + "] has the wrong shape")
            var values = admit_nd_f32(given, layout.names[j], False, context)
            _lm_copy(dst + 4 * layout.offsets[j], Int(py=sequential_address(values)), layout.counts[j])
            _ = values  # the copy above read its storage
    else:
        var given = sequential_input(parameters, context)
        if Int(py=given.ndim) != 1 or Int(py=given.shape[0]) != layout.registry_total:
            raise Error("parameters must be one flat vector of " + String(layout.registry_total)
                        + " values (the registry's order) or a dict of the registry's tensors")
        var values = admit_nd_f32(given, "parameters", False, context)
        var src = Int(py=sequential_address(values))
        var at = 0
        for j in range(tensors):  # driver-loop: over the registry tensors (model structure)
            _lm_copy(dst + 4 * layout.offsets[j], src + 4 * at, layout.counts[j])
            at += layout.counts[j]
        _ = values  # the copies above read its storage
    _ = params  # dst writes its storage
    py_setitem(fields, nk[].k_params_, params)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(plan.length()))
    py_setitem(fields, nk[].k_n_outputs_, PythonObject(n_out))
    py_setitem(fields, nk[].k__sample_shape, sample)
    py_setitem(fields, nk[].k_n_iter_, 0)
    py_setitem(fields, nk[].k_loss_curve_, Python.list())
    py_setitem(fields, nk[].k__fit_state, PythonObject(None))
    py_setitem(fields, nk[].k__imported, True)


# ---------------------------------------------------------------- next_tokens
def sequential_next_tokens(mut mods: NativeModules, model: PythonObject, args: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    """`Sequential.next_tokens(X, lengths)`: the (n_samples,) int32 greedy next token of each row of a fitted model
    ending in lm_head: at the row's last position, or with `lengths` at position lengths[i] - 1, the vocabulary id
    of the largest logit, the lowest id on ties. One native predict with OUT_NEXT_TOKEN (autograd/model.mojo): the
    logits stay on the executor and only the ids come down. X is admitted as the label predict admits it
    (sequential_predict_seg_labels); `lengths` are whole numbers from 1 to the sequence length, checked here."""
    var nk = sequential_keys()
    var fields = sequential_fields(model)
    if len(args) != 2:
        raise Error("TypeError: Sequential.next_tokens received the wrong number of arguments")
    if not py_contains(fields, nk[].k_params_):
        raise Error("call fit, train_step or load_state_dict before next_tokens")
    var layers = py_item(fields, nk[].k__layers)
    var sample = py_get(fields, nk[].k__sample_shape)
    var refusal = String("next_tokens needs a language model: input_shape (length,) token ids and a final lm_head")
    if sample is None or len(sample) != 1 or len(layers) < 1:
        raise Error(refusal)
    if Int(py=layers[len(layers) - 1][0]) != LAYER_LM_HEAD:
        raise Error(refusal)
    var length = Int(py=sample[0])
    var x_snapshot = sequential_x_snapshot(mods, args[0], "X", context)
    var x = x_snapshot.keep
    if len(x_snapshot.shape) != 2 or x_snapshot.source.cols != length:
        raise Error("X must be (n_samples, " + String(length) + ") token ids")
    var rows = x_snapshot.source.rows
    var positions = _sequential_lengths(args[1], rows, context)
    if positions is not None:
        var p = _F32P(unsafe_from_address=Int(py=sequential_address(positions)))
        for r in range(rows):  # driver-loop: over the caller's row lengths (host admission, before any launch)
            var v = p[r]
            if not (v >= Float32(1)) or v > Float32(length) or Float32(Int(v)) != v:
                raise Error("lengths must be whole numbers from 1 to " + String(length))
        _ = positions  # p reads its storage
    var entries = sequential_entries(model, context)
    mods.released()
    var params = py_item(fields, nk[].k_params_)
    var description_owner = sequential_native_description(mods, model, py_item(fields, nk[].k_n_features_in_), sample)
    var description = description_owner.downcast_value_ptr[SequentialDescription]()
    ref native_program = description[].program
    ref native_table = description[].scalars
    var sources: List[CastIn] = [x_snapshot.source]
    var provider = py_item(entries, nk[].k_native_model_provider)
    var out = sequential_array(mods, Python.tuple(rows), py_item(context, nk[].k_int32), context)
    var addresses: List[Int] = [0, Int(py=sequential_address(params)), Int(py=sequential_address(out))]
    if positions is not None:
        addresses.append(Int(py=sequential_address(positions)))
    var options: List[Int] = [rows, 4096, OUT_NEXT_TOKEN]
    # the model's resident float32 weight block, as every predict names it
    options.extend(_sequential_resident_block(mods, model, fields, params, context, False))
    var words = model_descriptor_words(native_program, options, sources)
    _ = neural_descriptor_execute(provider, MODEL_PREDICT, addresses, words, native_table)
    mods.released()
    _ = description_owner^
    _ = x^
    _ = params^
    _ = positions^
    return out
