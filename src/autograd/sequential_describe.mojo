# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEQUENTIAL'S DESCRIPTION, BUILT IN CORE (lane NN2a, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 4.2): the record
list a Sequential model keeps and the words its fit and predict hand the model entry, for the C library's Sequential
member (sequence/sequential_member.mojo). The admission of every layer's arguments, in the door's order and words,
is autograd/sequential_admit.mojo (the layer methods' schema hook); this file appends what it admitted.

THE RECORD (the door's `_layers` tuple (code, a0, a1, f, args), bindings/sequential_description_unpack.mojo
`sequential_append` :26): `SeqLayer`. THE DESCRIPTION: `SeqDesc` (the layers and the model's input_shape).

THE PROGRAM (`seq_program`, the door's SequentialDescription words, bindings/sequential_description_unpack.mojo:58-124
and pack `sequential_native_description` / `_segmentation_output` :1541-1592): without a sample shape SPEC1 [1, width,
count, (code, a0, a1, 0) per layer]; with one SPEC2 [2, rank, d0 .. d7 (1 past the rank), count, (code, args[6], 0)
per layer]; the scalars one f per layer. A ranked description ending in a convolution ends in SPEC2_SEG_OUTPUT when
the model is a segmentation model.

THE FORMS (autograd/sequential_admit.mojo's module note): a record, or the multi-record layers that read the model's
last index (the recurrent stack, the transformer encoder and decoder layers) or its layers (multiply, lm_head).

Python-free; once per added layer or per built description (never inside a fit's loop). Serial by nature.
"""
from autograd.model_description import SPEC2_SEG_OUTPUT, parse_model_v2, parse_model
from autograd.nn_conv_blocks import UPSAMPLE_RANK_LATE  # lane w995: a scalar upsample whose rank is read at the build
from autograd.sequential_admit import (
    SEQ_FORM_RECORD, SEQ_FORM_RECURRENT, SEQ_FORM_MULTIPLY, SEQ_FORM_LM_HEAD, SEQ_FORM_ENCODER, SEQ_FORM_DECODER,
    SEQ_FORM_SPEC, SEQ_FORM_LAYOUT, SEQ_FORM_PADDED_CONV, SEQ_RECORD_WORDS, SEQ_MHA_SELF, SEQ_LINEAR, SEQ_RELU, SEQ_GELU, SEQ_LAYER_NORM, SEQ_DROPOUT,
    SEQ_RESIDUAL, SEQ_BRANCH, SEQ_CONCAT, SEQ_MULTIPLY, SEQ_EMBEDDING, SEQ_LM_HEAD, SEQ_MHA, SEQ_CONV1D, SEQ_CONV2D,
    SEQ_CONV3D, SEQ_FLATTEN, SEQ_SPEC_CONV3D, SEQ_SPEC_WORDS, SEQ_SPEC_RECORD, SEQ_SPEC_RECORD3, seq_spec_class, seq_spec_method,
    seq_layer_words,
    # lane w640 (S4): the layer declarations
    SEQ_DECL_W_QUERY, SEQ_DECL_W_SIZE, SEQ_DECL_SIZE_IN_CHANNELS, seq_is_decl_kind, seq_layer_method_of_query,
    seq_decl_size_name, seq_decl_size_last_axis, seq_decl_form,
    # lane w719: the layers whose parameters and output follow from the input's width alone (`seq_width_layer`)
    SEQ_SILU, SEQ_RMS_NORM, SEQ_IDENTITY, SEQ_HARDSIGMOID, SEQ_LOG_SOFTMAX, SEQ_RELU6, SEQ_SOFTMIN, SEQ_GLU,
    SEQ_SPARSEMAX,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS,
)

#: the UNet builder's mark on its final convolution's scalar (bindings/sequential_description_pack.mojo:38
#: SEQUENTIAL_UNET_OUTPUT_MARK): a description ending in that convolution is a segmentation model before compile
comptime SEQ_UNET_OUTPUT_MARK: Float64 = 1.0


struct SeqLayer(Copyable, Movable):
    """One description record: the door's (code, a0, a1, f, args) tuple, and (lane w677, PYTORCH_ALIGNMENT S6) the
    name its tensors take in `state_dict`: `module` the index of the module the caller added it with (PyTorch's
    `nn.Sequential` index: a stacked or bidirectional LSTM, a transformer layer and a container are one module of
    several records), `path` its place inside that module ("" for a one-record module; ".self_attn", ".linear1",
    ".norm2" in a transformer layer; ".layers.0.self_attn" in a transformer stack) and `suffix` what follows its
    tensors' names (a stacked recurrent record's "_l1" / "_l0_reverse"; "" otherwise, a recurrent record without one
    being layer 0). `seq_append` makes every record its own module; `seq_module_close` makes the records one caller's
    call added one module. Read only by state_dict / load_state_dict and the checkpoint's layout names, never by the
    program, a fit or a predict."""
    var code: Int
    var a0: Int
    var a1: Int
    var f: Float64
    var args: List[Int]
    var module: Int
    var path: String
    var suffix: String

    def __init__(out self, code: Int, a0: Int, a1: Int, f: Float64, var args: List[Int]):
        self.code = code
        self.a0 = a0
        self.a1 = a1
        self.f = f
        self.args = args^
        self.module = 0
        self.path = String("")
        self.suffix = String("")


@fieldwise_init
struct SeqDeclared(Copyable, Movable):
    """A declared input size not checkable when its layer was added (lane w640, S4: `nn.Linear(784, 128)` first, no
    input_shape): layer `layer`'s input must have `size` on the axis `code` names (SEQ_DECL_SIZE_*), checked once
    when a fit or predict builds the program (`seq_check_declared`). `name` the layer method, for the refusal."""
    var layer: Int
    var size: Int
    var code: Int
    var name: String


struct SeqDesc(Copyable, Movable):
    """A Sequential model's description: its layers in order and its input_shape (`has_shape` False: None), and the
    declared input sizes still to check (`declared`; lane w640: empty unless a declaration gave one the layers so far
    could not check)."""
    var layers: List[SeqLayer]
    var shape: List[Int]
    var has_shape: Bool
    var declared: List[SeqDeclared]
    # lane w640b (PyTorch's batch_first at the model boundary): SEQ_LAYOUT_NONE (no sequence layer said),
    # SEQ_LAYOUT_BATCH (batch_first=True: X is (batch, length, ...)) or SEQ_LAYOUT_TIME (batch_first=False, PyTorch's
    # default: X is (length, batch, ...), read transposed by the input's cast); `layout_by` the layer that set it
    var layout: Int
    var layout_by: String

    def __init__(out self):
        self.layers = List[SeqLayer]()
        self.shape = List[Int]()
        self.has_shape = False
        self.declared = List[SeqDeclared]()
        self.layout = SEQ_LAYOUT_NONE
        self.layout_by = String("")

    def time_major(self) -> Bool:
        """Whether the model's sequence inputs are (length, batch, ...) (batch_first=False). One compare a call."""
        return self.layout == SEQ_LAYOUT_TIME


comptime SEQ_LAYOUT_NONE = 0
comptime SEQ_LAYOUT_BATCH = 1
comptime SEQ_LAYOUT_TIME = 2


def seq_note_layout(mut d: SeqDesc, time_major: Bool, layer: String) raises:
    """A sequence layer's batch_first noted on the model (lane w640b): every sequence layer of one model reads the
    same layout (PyTorch's per-module flag; a Sequential's input has one), else refused in words. Once per layer."""
    var want = SEQ_LAYOUT_TIME if time_major else SEQ_LAYOUT_BATCH
    if d.layout != SEQ_LAYOUT_NONE and d.layout != want:
        raise Error("ValueError: " + layer + ": batch_first=" + ("False" if time_major else "True") + " but "
            + d.layout_by + " has batch_first=" + ("True" if time_major else "False") + "; the sequence layers of "
            + "one Sequential take one input layout")
    d.layout = want
    d.layout_by = layer.copy()


# ---------------------------------------------------------------------------------------------------------------
# the description edits (bindings/sequential_description_unpack.mojo `sequential_append`, pack `_append_code`)


def seq_append(mut d: SeqDesc, code: Int, a0: Int, a1: Int, f: Float64, args: List[Int]) -> Int:
    """Append one record; its index. The record is a module of its own (the one after the last record's module:
    lane w677) until `seq_module_close` joins the records of one call."""
    var at = len(d.layers)
    var layer = SeqLayer(code, a0, a1, f, args.copy())
    if at > 0:
        layer.module = d.layers[at - 1].module + 1
    d.layers.append(layer^)
    return at


def seq_module_close(mut d: SeqDesc, start: Int):
    """The records from `start` on are ONE module (lane w677, state_dict's names: what one layer method, one
    declaration or one container call added), the module after the record before `start`. Once per added module,
    over that module's own records (a few)."""
    if start < 0 or start >= len(d.layers):
        return
    var m = 0
    if start > 0:
        m = d.layers[start - 1].module + 1
    for k in range(start, len(d.layers)):  # small-loop(the records one call added)
        d.layers[k].module = m


def seq_add_module(mut d: SeqDesc, w: List[Float64]) raises:
    """`seq_add_form` of one caller's layer (a layer method, a declaration, Sequential(*layers)'s item): its records
    one module (lane w677). Once per added layer."""
    var start = len(d.layers)
    seq_add_form(d, w)
    seq_module_close(d, start)


def seq_simple(mut d: SeqDesc, code: Int, a0: Int, a1: Int, f: Float64) -> Int:
    """Append (code, a0, a1, f, (a0, a1, 0, 0, 0, 0)) (the door's `_nn_simple` / `sequential_append` with no args)."""
    var args: List[Int] = [a0, a1, 0, 0, 0, 0]
    return seq_append(d, code, a0, a1, f, args)


def seq_entry(d: SeqDesc) -> Int:
    """The index of the last layer, -1 the model input (the door's `_block_entry`)."""
    return len(d.layers) - 1



def seq_add_record(mut d: SeqDesc, w: List[Float64]) raises -> Int:
    """Append the record a SEQ_FORM_RECORD's words carry; its index."""
    if len(w) < 1 + SEQ_RECORD_WORDS:
        raise Error("RuntimeError: mojolearn core: a Sequential layer record is " + String(1 + SEQ_RECORD_WORDS)
            + " words, got " + String(len(w)))
    var args = List[Int](capacity=6)
    for k in range(6):  # small-loop(the six argument words)
        args.append(Int(w[5 + k]))
    return seq_append(d, Int(w[1]), Int(w[2]), Int(w[3]), w[4], args)


def seq_recurrent_stack(mut d: SeqDesc, code: Int, hidden: Int, cell: Int, stack: Int, both: Bool, p: Float64,
                        final: Bool, projection: Int, bare: Int):
    """PyTorch's multi-layer, bidirectional recurrent module as records (the door's `_recurrent_stack`, :1382): per
    layer a forward recurrent layer and, when bidirectional, a branch back to the layer's input, a reverse recurrent
    layer (a2 = 1) and a concat of the two; a dropout after every layer but the last when p > 0; with output
    'final' the last layer outputs its final state (a3 = 1) and the concat joins on the first axis. `bare` 1:
    bias=False, every record's sixth word (lane w1369)."""
    var entry = seq_entry(d)
    for l in range(stack):  # driver-loop: over the stacked layers (description only)
        var top = l == stack - 1
        var fin = 1 if (final and top) else 0
        var fwd_args: List[Int] = [hidden, cell, 0, fin, projection, bare]
        var fwd = seq_append(d, code, hidden, cell, 0.0, fwd_args)
        # lane w677: PyTorch's names of layer l's tensors (weight_ih_l<l>, ..., weight_ih_l<l>_reverse)
        d.layers[fwd].suffix = "_l" + String(l)
        var last = fwd
        if both:
            _ = seq_simple(d, SEQ_BRANCH, entry, 0, 0.0)
            var rev_args: List[Int] = [hidden, cell, 1, fin, projection, bare]
            var rev = seq_append(d, code, hidden, cell, 0.0, rev_args)
            d.layers[rev].suffix = "_l" + String(l) + "_reverse"
            var cat: List[Int] = [fwd, rev, -2, -2, -2, -2]
            last = seq_append(d, SEQ_CONCAT, fwd, rev, 0.0 if fin == 1 else 1.0, cat)
        if not top and p > 0.0:
            last = seq_append(d, SEQ_DROPOUT, 0, 0, p, List[Int](length=6, fill=0))
        entry = last


def seq_multiply(mut d: SeqDesc, source: Int) raises:
    """multiply(source) (the door :515-527): the source refused at add when it is no earlier layer."""
    var here = len(d.layers)
    if source < -1 or source >= here:
        raise Error("ValueError: source must be -1 or the index of an earlier layer (this layer is " + String(here)
            + ")")
    _ = seq_simple(d, SEQ_MULTIPLY, source, 0, 0.0)


def seq_lm_head(mut d: SeqDesc, w: List[Float64]) raises:
    """lm_head(vocab, tie) (the door :581-606), every check in the door's order against the model's layers."""
    var tie_none = w[1] != 0.0
    var tie_int = w[2] != 0.0
    var tie = Int(w[3])
    var vocab_none = w[4] != 0.0
    var vocab_bad = w[5] != 0.0
    var vocab = Int(w[6])
    if tie_none:
        if vocab_none:
            raise Error("TypeError: lm_head is missing vocab")
        if vocab_bad:
            raise Error("ValueError: vocab must be an integer >= 2")
        var args: List[Int] = [vocab, 0, 0, 0, 0, 0]
        _ = seq_append(d, SEQ_LM_HEAD, vocab, 0, 0.0, args)
        return
    if not tie_int or tie < 0 or tie >= len(d.layers):
        raise Error("ValueError: tie must be the index of an earlier layer")
    ref tied = d.layers[tie]
    if tied.code != SEQ_EMBEDDING:
        raise Error("ValueError: tie must name an embedding layer")
    var table_rows = tied.args[0]
    if not vocab_none:
        if vocab_bad:
            raise Error("ValueError: vocab must be an integer >= 2")
        if vocab != table_rows:
            raise Error("ValueError: vocab must equal the tied embedding's num_embeddings")
    var args: List[Int] = [table_rows, tie, 1, 0, 0, 0]
    _ = seq_append(d, SEQ_LM_HEAD, table_rows, tie, 0.0, args)


def _mha(mut d: SeqDesc, dm: Int, heads: Int, flags: Int, source: Int, p: Float64) -> Int:
    var args: List[Int] = [heads, flags, source, dm, 0, 0]
    return seq_append(d, SEQ_MHA, heads, flags, p, args)


def _ffn(mut d: SeqDesc, dm: Int, dff: Int, gelu: Bool, p: Float64):
    """linear1, activation, dropout, linear2, dropout2 (PyTorch's _ff_block; the door's `_nn_ffn`)."""
    _ = seq_simple(d, SEQ_LINEAR, dff, 1, 0.0)
    _ = seq_simple(d, SEQ_GELU if gelu else SEQ_RELU, 0, 0, 0.0)
    _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)
    _ = seq_simple(d, SEQ_LINEAR, dm, 1, 0.0)
    _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)


def seq_transformer_layer(mut d: SeqDesc, w: List[Float64]):
    """transformer_encoder_layer / transformer_decoder_layer (the door :1863-1941) from their admitted words (module
    note); the records of PyTorch's TransformerEncoderLayer / TransformerDecoderLayer, module for module, each record
    with a tensor named as PyTorch's submodule (lane w677, `_transformer_paths`)."""
    var start = len(d.layers)
    _transformer_records(d, w)
    _transformer_paths(d, start)
    if Int(w[8]) & 1 == 0:
        _transformer_bare(d, start)


def _transformer_bare(mut d: SeqDesc, start: Int):
    """bias=False of a transformer layer's records from `start` (lane w1369): its linears (a1 0) and its layer norms
    (a0 1, autograd/model.mojo `ln_bare`) hold no bias, as PyTorch's; the attentions' flags say it already."""
    for k in range(start, len(d.layers)):  # small-loop(the dozen records of one transformer layer)
        if d.layers[k].code == SEQ_LINEAR:
            d.layers[k].a1 = 0
            d.layers[k].args[1] = 0
        elif d.layers[k].code == SEQ_LAYER_NORM:
            d.layers[k].a0 = 1
            d.layers[k].args[0] = 1


def _transformer_paths(mut d: SeqDesc, start: Int):
    """PyTorch's submodule names of a transformer layer's records from `start` (lane w677, state_dict's keys;
    torch/nn/modules/transformer.py TransformerEncoderLayer / TransformerDecoderLayer __init__): the attentions in
    the order they appear are self_attn then multihead_attn (the decoder's cross attention), the two linears linear1
    and linear2, the layer norms norm1, norm2 (and norm3); the order of appearance is the same with norm_first True
    or False (norm1 belongs to the self attention, norm2 to the cross attention or the feed-forward block). Once per
    added layer, over its own records."""
    var attn = 0
    var lin = 0
    var norm = 0
    for k in range(start, len(d.layers)):  # small-loop(the dozen records of one transformer layer)
        var code = d.layers[k].code
        if code == SEQ_MHA:
            d.layers[k].path = String(".self_attn") if attn == 0 else String(".multihead_attn")
            attn += 1
        elif code == SEQ_LINEAR:
            lin += 1
            d.layers[k].path = ".linear" + String(lin)
        elif code == SEQ_LAYER_NORM:
            norm += 1
            d.layers[k].path = ".norm" + String(norm)


def _transformer_records(mut d: SeqDesc, w: List[Float64]):
    """The records of seq_transformer_layer (the body it had before lane w677)."""
    var decoder = Int(w[0]) == SEQ_FORM_DECODER
    var dm = Int(w[1])
    var heads = Int(w[2])
    var dff = Int(w[3])
    var p = w[4]
    var gelu = w[5] != 0.0
    var eps = w[6]
    var norm_first = w[7] != 0.0
    var self_flags = Int(w[8])
    var memory = Int(w[9])
    var cross_flags = Int(w[10])
    var entry = seq_entry(d)
    if not decoder:
        if norm_first:
            _ = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
            _ = _mha(d, dm, heads, self_flags, SEQ_MHA_SELF, p)
            _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)
            var r1 = seq_simple(d, SEQ_RESIDUAL, entry, 0, 0.0)
            _ = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
            _ffn(d, dm, dff, gelu, p)
            _ = seq_simple(d, SEQ_RESIDUAL, r1, 0, 0.0)
        else:
            _ = _mha(d, dm, heads, self_flags, SEQ_MHA_SELF, p)
            _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)
            _ = seq_simple(d, SEQ_RESIDUAL, entry, 0, 0.0)
            var n1 = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
            _ffn(d, dm, dff, gelu, p)
            _ = seq_simple(d, SEQ_RESIDUAL, n1, 0, 0.0)
            _ = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
        return
    if norm_first:
        _ = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
        _ = _mha(d, dm, heads, self_flags, SEQ_MHA_SELF, p)
        _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)
        var r1 = seq_simple(d, SEQ_RESIDUAL, entry, 0, 0.0)
        _ = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
        _ = _mha(d, dm, heads, cross_flags, memory, p)
        _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)
        var r2 = seq_simple(d, SEQ_RESIDUAL, r1, 0, 0.0)
        _ = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
        _ffn(d, dm, dff, gelu, p)
        _ = seq_simple(d, SEQ_RESIDUAL, r2, 0, 0.0)
    else:
        _ = _mha(d, dm, heads, self_flags, SEQ_MHA_SELF, p)
        _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)
        _ = seq_simple(d, SEQ_RESIDUAL, entry, 0, 0.0)
        var n1 = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
        _ = _mha(d, dm, heads, cross_flags, memory, p)
        _ = seq_simple(d, SEQ_DROPOUT, 0, 0, p)
        _ = seq_simple(d, SEQ_RESIDUAL, n1, 0, 0.0)
        var n2 = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)
        _ffn(d, dm, dff, gelu, p)
        _ = seq_simple(d, SEQ_RESIDUAL, n2, 0, 0.0)
        _ = seq_simple(d, SEQ_LAYER_NORM, 0, 0, eps)


def seq_form_layer_name(w: List[Float64]) -> String:
    """The layer method a sequence layer's form came from, for the layout refusal (lane w640b)."""
    var form = Int(w[0]) if len(w) > 0 else 0
    if form == SEQ_FORM_ENCODER:
        return "transformer_encoder_layer"
    if form == SEQ_FORM_DECODER:
        return "transformer_decoder_layer"
    if form == SEQ_FORM_RECORD and len(w) > 1 and Int(w[1]) == SEQ_MHA:
        return "multihead_attention"
    # a recurrent layer: the stacked form's cell is word 3, a record's a1 (word 3) too: 0 rnn, 1 lstm, 2 gru,
    # 3 rnn with 'relu'
    var cell = Int(w[3]) if len(w) > 3 else 1
    if cell == 0 or cell == 3:
        return "rnn"
    return "gru" if cell == 2 else "lstm"


def seq_add_form(mut d: SeqDesc, w: List[Float64]) raises:
    """Append what a layer method's option words describe (module note's FORMS). Once per added layer."""
    if len(w) < 1:
        raise Error("RuntimeError: mojolearn core: a Sequential layer method packed no words")
    var form = Int(w[0])
    if form == SEQ_FORM_RECORD:
        _ = seq_add_record(d, w)
    elif form == SEQ_FORM_RECURRENT:
        seq_recurrent_stack(d, Int(w[1]), Int(w[2]), Int(w[3]), Int(w[4]), w[5] != 0.0, w[6], w[7] != 0.0,
                            Int(w[8]), Int(w[9]))
    elif form == SEQ_FORM_MULTIPLY:
        seq_multiply(d, Int(w[1]))
    elif form == SEQ_FORM_LM_HEAD:
        seq_lm_head(d, w)
    elif form == SEQ_FORM_ENCODER or form == SEQ_FORM_DECODER:
        seq_transformer_layer(d, w)
    elif form == SEQ_FORM_SPEC:
        seq_add_spec(d, w)
    elif form == SEQ_FORM_LAYOUT:
        # lane w640b: [8, time_major, the layer's own form ...] (autograd/sequential_admit.mojo `seq_layout_form`)
        if len(w) < 3:
            raise Error("RuntimeError: mojolearn core: a Sequential layout form holds no layer")
        var inner = List[Float64](capacity=len(w) - 2)
        for k in range(2, len(w)):  # small-loop(one layer's form words)
            inner.append(w[k])
        seq_note_layout(d, w[1] != 0.0, seq_form_layer_name(inner))
        seq_add_form(d, inner)
    elif form == SEQ_FORM_PADDED_CONV:
        # lane w1369: the input padded by a pad layer, then the convolution with no padding of its own
        if len(w) < 6 + SEQ_RECORD_WORDS:
            raise Error("RuntimeError: mojolearn core: a Sequential padded convolution holds no convolution")
        var pad = Int(w[2])
        var side = pad if w[3] == 2.0 else 0
        var pads: List[Int] = [pad, pad, side, side, Int(w[3]), Int(w[4])]
        if w[3] == 3.0:
            # conv3d: the padding packs the depth's, the height's and the width's, 10 bits each (nn_conv_blocks.mojo reads
            # [width, height, depth, 0, 3, circular])
            pads = [(pad >> 20) & 1023, (pad >> 10) & 1023, pad & 1023, 0, 3, Int(w[4])]
        _ = seq_append(d, Int(w[1]), pads[0], pads[1], 0.0, pads)
        var convolution = List[Float64](capacity=1 + SEQ_RECORD_WORDS)
        for k in range(1 + SEQ_RECORD_WORDS):  # small-loop(one record's form words)
            convolution.append(w[5 + k])
        _ = seq_add_record(d, convolution)
    else:
        raise Error("RuntimeError: mojolearn core: unknown Sequential layer form " + String(form))


# ---------------------------------------------------------------------------------------------------------------
# the program (bindings/sequential_description_unpack.mojo SequentialDescription.__init__, pack
# `sequential_native_description` / `_segmentation_output`)


def seq_program(d: SeqDesc, width: Int, sample: List[Int], ranked: Bool, seg: Bool,
                mut program: List[Int], mut scalars: List[Float64]):
    """The program words and the layer scalars of the description (module note). `ranked` False: SPEC1 over
    `width` features. `seg`: the model is a segmentation model (compiled with dice / dice_ce): a ranked description
    ending in a convolution carries SPEC2_SEG_OUTPUT in its last word."""
    program.clear()
    scalars.clear()
    var count = len(d.layers)
    if not ranked:
        program.append(1)
        program.append(width)
        program.append(count)
    else:
        var rank = len(sample)
        program.append(2)
        program.append(rank)
        for k in range(rank):  # small-loop(the sample's dimensions, at most seven)
            program.append(sample[k])
        for _ in range(rank, 8):  # small-loop(the unused dimension slots)
            program.append(1)
        program.append(count)
    for k in range(count):  # driver-loop: over the layers once per built description
        ref layer = d.layers[k]
        program.append(layer.code)
        if not ranked:
            program.append(layer.a0)
            program.append(layer.a1)
        else:
            for j in range(len(layer.args)):  # small-loop(the six argument words)
                program.append(layer.args[j])
        program.append(0)
        scalars.append(layer.f)
    if ranked and count > 0 and seg:
        var code = d.layers[count - 1].code
        if code == SEQ_CONV2D or code == SEQ_CONV1D or code == SEQ_CONV3D:
            program[len(program) - 1] = SPEC2_SEG_OUTPUT


def seq_needs_shape(d: SeqDesc) -> Bool:
    """Whether a layer of the description changes the sample's shape (code >= 9: the door's `sequential_sample_shape`
    walk)."""
    for k in range(len(d.layers)):  # driver-loop: over the layers until a shape-changing one
        if d.layers[k].code >= 9:
            return True
    return False


def _keeps_width(code: Int) -> Bool:
    """Whether a layer's answer has its input's shape, whatever that shape is: the activations, the normalizations of
    the last axis, dropout and a residual sum; a branch marker too, before which every layer keeps the width (it
    answers the model's input or an earlier layer's output)."""
    return ((code >= SEQ_RELU and code <= SEQ_RESIDUAL) or code == SEQ_BRANCH
            or (code >= SEQ_SILU and code <= SEQ_RMS_NORM) or (code >= SEQ_IDENTITY and code <= SEQ_HARDSIGMOID)
            or code == SEQ_LOG_SOFTMAX or (code >= SEQ_RELU6 and code <= SEQ_SOFTMIN) or code == SEQ_SPARSEMAX)


def seq_width_layer(d: SeqDesc) -> Int:
    """Lane w719 (run r18: a linear with a log_softmax, an elu or a parallel block was refused by load_state_dict
    without input_shape, which PyTorch loads): the layer whose input width is the model's own and whose weight states
    it (a linear, a layer_norm, an rms_norm with only `_keeps_width` layers before it), when that width alone sizes
    the whole model for a matrix X; -1 when some layer needs more of the sample's shape (a reshape, a convolution, a
    pool, attention) or no such layer leads. Once per state_dict / load_state_dict of a model without parameters."""
    var first = -1
    var led = False  # a layer that may change the width has passed
    for k in range(len(d.layers)):  # driver-loop: over the layers (model structure)
        var code = d.layers[k].code
        var keeps = _keeps_width(code)
        if not (keeps or code == SEQ_LINEAR or code == SEQ_CONCAT or code == SEQ_MULTIPLY or code == SEQ_GLU):
            return -1
        if first < 0 and not led and (code == SEQ_LINEAR or code == SEQ_LAYER_NORM or code == SEQ_RMS_NORM):
            first = k
        led = led or not keeps
    return first


def seq_sample_shape(d: SeqDesc, dims: List[Int], mut sample: List[Int]) raises -> Bool:
    """The sample shape of a fit or predict input of shape `dims` (n first), as `sequential_sample_shape`: False
    (none: the matrix form) when the model has no input_shape, X is a matrix and no layer changes the shape."""
    sample.clear()
    var nd = len(dims)
    var needed = d.has_shape or nd > 2 or seq_needs_shape(d)
    if not needed:
        return False
    if d.has_shape and nd <= 2:
        for k in range(len(d.shape)):  # small-loop(the input_shape's dimensions)
            sample.append(d.shape[k])
        return True
    if not d.has_shape:
        if nd - 1 > 7:
            raise Error("ValueError: a sample has at most 7 dimensions")
        for k in range(1, nd):  # small-loop(the input's sample rank)
            sample.append(dims[k])
        return True
    var same = nd - 1 == len(d.shape)
    if same:
        for k in range(1, nd):  # small-loop(the input's sample rank)
            if dims[k] != d.shape[k - 1]:
                same = False
    if not same:
        raise Error("ValueError: X samples have a different shape from the model's input_shape")
    for k in range(len(d.shape)):  # small-loop(the input_shape's dimensions)
        sample.append(d.shape[k])
    return True




# ---------------------------------------------------------------------------------------------------------------
# Sequential.add(layer specification) (the door's `_add_layer_object` :291 and `_sample_shape_here` :263)


def seq_sample_shape_here(d: SeqDesc, mut shape: List[Int]) raises -> Bool:
    """The per-sample shape the layers so far give, False when the model has no input_shape: the description with a
    flatten and a linear(1) appended (so a partial model parses) through parse_model_v2, as the door's
    `_sample_shape_here`. Once per added specification."""
    shape.clear()
    if not d.has_shape:
        return False
    var count = len(d.layers)
    if count == 0:
        for k in range(len(d.shape)):  # small-loop(the input_shape's dimensions)
            shape.append(d.shape[k])
        return True
    var probe = d.copy()
    _ = seq_simple(probe, SEQ_FLATTEN, 0, 0, 0.0)
    var linear_args: List[Int] = [1, 1, 0, 0, 0, 0]
    _ = seq_append(probe, SEQ_LINEAR, 1, 1, 0.0, linear_args)
    var program = List[Int]()
    var scalars = List[Float64]()
    seq_program(probe, 0, d.shape, True, False, program, scalars)
    var table = List[Float32](capacity=len(scalars))
    for k in range(len(scalars)):  # driver-loop: over the layers' scalars (model structure)
        table.append(Float32(scalars[k]))
    var spec = parse_model_v2(program, table)
    ref o = spec.out_shape[count - 1]
    for k in range(o.ndim):  # small-loop(the sample rank, at most 7)
        shape.append(o.d[k])
    return True


def seq_declared_text(name: String, size_name: String, size: Int, have: Int) -> String:
    """The refusal of a declared input size its input does not have (PyTorch raises at the first forward)."""
    return ("ValueError: " + name + ": " + size_name + "=" + String(size) + " but its input has " + String(have)
        + (" features" if size_name == "in_features" or size_name == "input_size" or size_name == "normalized_shape"
           else " channels"))


def seq_check_declared(d: SeqDesc, program: List[Int], scalars: List[Float64]) raises:
    """The declared input sizes `seq_add_spec` could not check (SeqDesc.declared), against the program built for the
    data (lane w640, S4): one parse of the program, only for a model that has such a size (others pay one length
    test); once per program rebuild (the fit's or predict's first call on a new shape), never per batch."""
    if len(d.declared) == 0:
        return
    var table = List[Float32](capacity=len(scalars))
    for k in range(len(scalars)):  # driver-loop: over the layers' scalars (model structure)
        table.append(Float32(scalars[k]))
    var spec = parse_model(program, table, True)  # (its sizes only: whether it holds parameters is the caller's)
    for k in range(len(d.declared)):  # driver-loop: over the declared sizes (model structure)
        ref want = d.declared[k]
        var have: Int
        if seq_decl_size_last_axis(want.code):
            # the last axis: every description form records its layers' input widths
            if want.layer < 0 or want.layer >= len(spec.in_width):
                continue
            have = spec.in_width[want.layer]
        else:
            # the first sample axis: a ranked description's input shapes (a channel layer needs one)
            if want.layer < 0 or want.layer >= len(spec.in_shape):
                continue
            have = spec.in_shape[want.layer].d[0]
        if have != want.size:
            raise Error(seq_declared_text(want.name, seq_decl_size_name(want.code), want.size, have))


def seq_add_spec(mut d: SeqDesc, w: List[Float64]) raises:
    """Append the layer a specification's words describe (SEQ_FORM_SPEC: [7, its 26 words]), in_channels checked
    against the channels its input has, an Upsample of a scalar size taking its 3-D kind on a (channels, depth,
    height, width) input; the door's words."""
    if len(w) < 1 + SEQ_SPEC_WORDS:
        raise Error("RuntimeError: mojolearn core: a Sequential.add specification is " + String(1 + SEQ_SPEC_WORDS)
            + " words")
    var kind = Int(w[1])
    var decl = seq_is_decl_kind(kind)
    var method = seq_layer_method_of_query(Int(w[1 + SEQ_DECL_W_QUERY])) if decl else seq_spec_method(kind)
    var name = method.copy() if decl else seq_spec_class(kind)
    var has_in = w[2] != 0.0
    var in_size = Int(w[3])
    var by_rank = (not decl) and w[4] != 0.0
    # (lane w685: word [3] = 2, the method upsample's call stating no rank (autograd/sequential_admit.mojo
    # `seq_upsample_by_rank_words`): an input not known when added keeps the 1-D / 2-D record, read at the build,
    # marked below so a volume met there is served too)
    var lazy = by_rank and w[4] == 2.0
    # the explicit size's name and the input axis it is checked on: a declaration's word 18; a specification's
    # in_channels on the channels
    var size_code = Int(w[1 + SEQ_DECL_W_SIZE]) if decl else SEQ_DECL_SIZE_IN_CHANNELS
    var shape = List[Int]()
    var known = False
    if has_in or by_rank:
        try:
            known = seq_sample_shape_here(d, shape)
        except error:
            if by_rank and not lazy:
                raise Error("ValueError: " + name + ": the layer's input is read when it is added, and the layers so "
                    + "far do not form a model on their own (" + String(error) + "); add the layer by its method "
                    + "(Sequential." + method + "), which takes its input when the whole model is built")
            known = False  # lane w640 (S4): the explicit size is checked when the model is built (below)
    if has_in:
        var size_name = seq_decl_size_name(size_code)
        if not known:
            # lane w640 (S4, PYTORCH_ALIGNMENT part 4 "Inferred and explicit sizes"): the input is not known yet (no
            # input_shape, or the layers so far need X's shape): the size is checked once, when the fit or predict
            # builds the model's program (`seq_check_declared`); was refused here
            d.declared.append(SeqDeclared(len(d.layers), in_size, size_code, name.copy()))
        else:
            var have = shape[len(shape) - 1] if seq_decl_size_last_axis(size_code) else shape[0]
            if have != in_size:
                raise Error(seq_declared_text(name, size_name, in_size, have))
    if decl:
        seq_add_form(d, seq_decl_form(w, 1))
        return
    var first = 1 + SEQ_SPEC_RECORD
    if by_rank and known and len(shape) == 4:
        first = 1 + SEQ_SPEC_RECORD3
        if w[first] == 0.0:
            # the 3-D kind of a mode the volume does not take: the door adds it by its own body, which refuses it
            raise Error("ValueError: mode must be 'nearest' or 'trilinear'")
    if kind == SEQ_SPEC_CONV3D:
        # the method's own form: a record, or with a padding_mode SEQ_FORM_PADDED_CONV
        var form = List[Float64](capacity=SEQ_SPEC_WORDS - SEQ_SPEC_RECORD)
        for k in range(SEQ_SPEC_RECORD, SEQ_SPEC_WORDS):  # small-loop(one layer's form words)
            form.append(w[1 + k])
        seq_add_form(d, form)
        return
    var record = List[Float64](capacity=1 + SEQ_RECORD_WORDS)
    for k in range(1 + SEQ_RECORD_WORDS):  # small-loop(one record's form words)
        record.append(w[first + k])
    if lazy and not known:
        # lane w995 (plan B.1 S6 e): the call stated no rank and the input is not known yet: the 1-D / 2-D record
        # carries the mark (its argument word 4, a record's word 5 + 4) that its rank is the built input's, so a
        # (channels, depth, height, width) input met at the build takes the three axes as PyTorch's Upsample does
        # (autograd/nn_conv_blocks.mojo UPSAMPLE_RANK_LATE; was refused there). One store, once per added layer.
        record[5 + 4] = Float64(UPSAMPLE_RANK_LATE)
    _ = seq_add_record(d, record)


# ---------------------------------------------------------------------------------------------------------------
# UNet's layers (bindings/sequential_unet_unpack.mojo `sequential_unet_layers` :189-225, `_unet3d_layers` :255-286):
# every layer appended by the method form's own body (`seq_layer_words`), as the door appends each through
# `sequential_add`; the final convolution's scalar carries the builder's mark (SEQUENTIAL_UNET_OUTPUT_MARK 1.0).


def _v_int(x: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))


def _v_float(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _v_bool(x: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if x else 0.0, String(""))


def _v_text(x: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, x)


def _v_none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _v_pair(a: Int, b: Int) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    v.numbers.append(Float64(a))
    v.numbers.append(Float64(b))
    # rt-cnn (C smoke cfcc7709c5 p3nn2a :372): a tuple of INTS, as the old builder's Python tuple (a, b): its exact
    # elements (autograd/sequential_admit.mojo `_items` reads a NUMBERS value without them as floats since lane
    # NN2a2, so UNet's concat sources were refused "sources must hold -1 or indices of earlier layers")
    v.exact.append(Int64(a))
    v.exact.append(Int64(b))
    return v^


def _add(mut d: SeqDesc, name: String, o: List[SchemaValue]) raises -> Int:
    """Append layer `name` with arguments `o` through its method form's body; the index of its last record."""
    seq_add_form(d, seq_layer_words(name, o))
    return len(d.layers) - 1


def _unet_double(mut d: SeqDesc, w: List[Float64], channels: Int, three: Bool) raises -> Int:
    """[conv(c, 3, padding=1, bias=norm is None), norm(c), relu] twice; the index of the last relu."""
    var norm = Int(w[10])
    var bias = norm == 0
    var last = -1
    for _ in range(2):  # driver-loop: over the two convolutions of a level (model structure, no data)
        if three:
            _ = _add(d, "conv3d", [_v_int(channels), _v_int(3), _v_int(1), _v_int(1), _v_int(1), _v_int(1),
                                   _v_bool(bias), _v_text("zeros")])
        else:
            # conv2d's arguments in PyTorch's order (lane w640): out_channels, kernel_size, stride, padding,
            # dilation, groups, bias, padding_mode
            _ = _add(d, "conv2d", [_v_int(channels), _v_int(3), _v_int(1), _v_int(1), _v_int(1), _v_int(1),
                                   _v_bool(bias), _v_text("zeros")])
        if norm == 1:
            _ = _add(d, "batch_norm3d" if three else "batch_norm2d",
                     [_v_int(channels), _v_float(1e-5), _v_float(0.1), _v_bool(True), _v_bool(True)])
        elif norm == 2:
            _ = _add(d, "group_norm", [_v_int(Int(w[11])), _v_int(channels), _v_float(1e-5), _v_bool(True)])
        elif norm == 3:
            _ = _add(d, "instance_norm3d" if three else "instance_norm2d",
                     [_v_int(channels), _v_float(1e-5), _v_float(0.1), _v_bool(True), _v_bool(False)])
        last = seq_simple(d, SEQ_RELU, 0, 0, 0.0)
    return last


def seq_unet(w: List[Float64]) raises -> SeqDesc:
    """The U-Net of THE UNET WORDS (autograd/sequential_admit.mojo), as a Sequential description with its input_shape
    ((in_channels, height, width) or (in_channels, depth, height, width)). Once per construction."""
    var d = SeqDesc()
    var vdepth = Int(w[5])
    var three = vdepth > 0
    d.has_shape = True
    d.shape.append(Int(w[1]))
    if three:
        d.shape.append(vdepth)
    d.shape.append(Int(w[3]))
    d.shape.append(Int(w[4]))
    var depth = Int(w[6])
    var base = Int(w[7])
    var transposed = w[8] != 0.0
    var trilinear = w[9] != 0.0
    if three and not transposed and not trilinear:
        raise Error("ValueError: upsampling must be 'transposed' or 'trilinear' for a 3-D U-Net (a (depth, height, "
            + "width) size)")
    var skips = List[Int]()
    for level in range(depth + 1):  # driver-loop: over the encoder levels (model structure, no data)
        if level > 0:
            if three:
                _ = _add(d, "max_pool3d", [_v_int(2), _v_none(), _v_int(0), _v_int(1), _v_bool(False),
                                           _v_bool(False)])
            else:
                _ = _add(d, "max_pool2d", [_v_int(2), _v_none()])
        var skip = _unet_double(d, w, base << level, three)
        if level < depth:
            skips.append(skip)
    for step in range(depth):  # driver-loop: over the decoder levels (model structure, no data)
        var level = depth - 1 - step
        var channels = base << level
        var up: Int
        if transposed:
            up = _add(d, "conv_transpose3d" if three else "conv_transpose2d",
                      [_v_int(channels), _v_int(2), _v_int(2), _v_int(0), _v_int(0), _v_int(1), _v_bool(True),
                       _v_int(1)])
        elif three:
            # (lane w685: upsample, 'trilinear' stating three spatial axes: the 3-D record upsample3d built)
            up = _add(d, "upsample", [_v_none(), _v_int(2), _v_text("trilinear"), _v_bool(True)])
        else:
            up = _add(d, "upsample", [_v_none(), _v_int(2), _v_text("bilinear"), _v_bool(True)])
        _ = _add(d, "concat", [_v_pair(skips[level], up), _v_int(0)])
        _ = _unet_double(d, w, channels, three)
    var output: Int
    if three:
        output = _add(d, "conv3d", [_v_int(Int(w[2])), _v_int(1), _v_int(1), _v_int(0), _v_int(1), _v_int(1),
                                    _v_bool(True), _v_text("zeros")])
    else:
        output = _add(d, "conv2d", [_v_int(Int(w[2])), _v_int(1), _v_int(1), _v_int(0), _v_int(1), _v_int(1),
                                    _v_bool(True), _v_text("zeros")])
    d.layers[output].f = SEQ_UNET_OUTPUT_MARK
    return d^


# ---------------------------------------------------------------------------------------------------------------
# FNO's layers (lane S7; Li et al., Fourier Neural Operator for Parametric Partial Differential Equations, 2021): every
# layer by its method form's body, a pointwise linear map a convolution of width 1.


def _fno_pointwise(mut d: SeqDesc, axes: Int, channels: Int) raises:
    """A linear map over the channels at every point of the grid."""
    _ = _add(d, "conv" + String(axes) + "d", [_v_int(channels), _v_int(1), _v_int(1), _v_int(0), _v_int(1), _v_int(1),
                                              _v_bool(True), _v_text("zeros")])


def _fno_map(mut d: SeqDesc, axes: Int, middle: Int, channels: Int) raises:
    """The lifting or the projection: through `middle` channels with a GELU between, or one map (0)."""
    if middle > 0:
        _fno_pointwise(d, axes, middle)
        _ = _add(d, "gelu", [_v_text("none")])
    _fno_pointwise(d, axes, channels)


def seq_fno(w: List[Float64]) raises -> SeqDesc:
    """The operator of THE FNO WORDS (autograd/sequential_admit.mojo): the lifting, n_layers blocks v -> K(v) + W v, K the
    spectral convolution and W a pointwise map, a GELU between two of them, and the projection. Once per construction."""
    var d = SeqDesc()
    var axes = Int(w[1])
    if w[11] != 0.0:
        d.has_shape = True
        d.shape.append(Int(w[2]))
        for k in range(axes):  # small-loop(the grid's axes)
            d.shape.append(Int(w[11 + k]))
    var hidden = Int(w[4])
    _fno_map(d, axes, Int(w[6]), hidden)
    var count = Int(w[5])
    for block in range(count):  # driver-loop: over the blocks (model structure, no data)
        var entry = len(d.layers) - 1
        var spectral_args: List[SchemaValue] = [_v_int(hidden)]
        for k in range(axes):  # small-loop(the grid's axes)
            spectral_args.append(_v_int(Int(w[8 + k])))
        var spectral = _add(d, "spectral_conv" + String(axes) + "d", spectral_args)
        _ = _add(d, "branch", [_v_int(entry)])
        _fno_pointwise(d, axes, hidden)
        _ = _add(d, "residual", [_v_int(spectral)])
        if block < count - 1:
            _ = _add(d, "gelu", [_v_text("none")])
    _fno_map(d, axes, Int(w[7]), Int(w[3]))
    return d^


# ---------------------------------------------------------------------------------------------------------------
# LanguageModel's layers (bindings/sequential_language_model_unpack.mojo `sequential_language_model_layers`
# :260-290): embedding(vocab, d_model); transformer_block(n_heads, intermediate, n_kv) n_layers times, every other
# option the block's default; lm_head(vocab, None); every layer by its method form's body. Its compile words are THE
# LANGUAGE MODEL WORDS' (autograd/sequential_compile_admit.mojo), kept by the member.


def seq_language_model(dims: List[Int]) raises -> SeqDesc:
    """The decoder of the config dimensions `dims` (batch, length, d_model, n_heads, n_kv, head_dim, intermediate,
    n_layers, vocab_size), input_shape (length,). Once per construction."""
    var d = SeqDesc()
    d.has_shape = True
    d.shape.append(dims[1])
    _ = _add(d, "embedding", [_v_int(dims[8]), _v_int(dims[2])])
    for _ in range(dims[7]):  # driver-loop: over the decoder layers (model structure, no data)
        _ = _add(d, "transformer_block", [
            _v_int(dims[3]), _v_int(dims[6]), _v_int(dims[4]), _v_int(0), _v_float(10000.0), _v_none(), _v_none(),
            _v_bool(False), _v_bool(False), _v_text("rmsnorm"), _v_float(1e-6), _v_bool(False), _v_text("swiglu"),
            _v_bool(False), _v_bool(False), _v_none()])
    _ = _add(d, "lm_head", [_v_int(dims[8]), _v_none()])
    return d^
