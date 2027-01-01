# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential.layers AS THE OLD PYTHON PACKAGE'S TUPLES (lane wire6, 2026-12-07; genfix3's open item: "Sequential
`layers` answering the layer NAMES as old Python's tuples hold them"). Python-free; no call into any language.

The old package's read-only property (bindings/mojolearn/_x_sequence_model.py `Sequential.layers`, its body
bindings/sequential_description_pack.mojo `sequential_layers`) answered a LIST with one TUPLE per layer:

    (name, arg0, arg1, float_arg)        a layer whose code is below 9 (linear, the activations, layer_norm, dropout,
                                         residual)
    (name, arguments, float_arg)         every other layer (reshape, permute, flatten, conv2d, the pools, ...), with
                                         `arguments` the tuple of its six integer arguments

and `name` the layer's public name from the code (the old context's `layer_names`, LAYER_NAMES below). The C method
answered the description's records as float64 rows of ten codes, so each adapter would have mapped codes to names
and chosen the tuple form: a decision and a table, the core's. `sequential_layers_result` answers the whole value as
ONE dotted RESULT with its form declared (core/result_store.mojo "THE NESTING OF A DOTTED RESULT"):

    "<i>.0"   TEXT, rank 0: layer i's name
    "<i>.1"   int64 rank 0 (arg0), or int64 [6] (the arguments, declared a TUPLE)
    "<i>.2"   int64 rank 0 (arg1), or float64 rank 0 (float_arg) for the second form
    "<i>.3"   float64 rank 0 (float_arg), first form only
    "@nesting" / "@nesting_forms" / "@nesting_counts": "" a LIST of n, each "<i>" a TUPLE of 4 or 3, each "<i>.1" of
              the second form a TUPLE of 6

An adapter lays it out by the declared nesting (Python: python_result "flat_dict", `_nest_flat`); nothing is decided
there. Answered by the host door for Sequential's `layers` method (core/member_host_door.mojo `member_host_call`).

COST: once per read of the property; one member call (the method's own: it refreshes the records) and one export
view, then a driver loop over the layers (model structure), a handful of small fields each. Nothing per call of any
other method.
"""
from core.abi.abi_core import (
    MemberPlan, MemberCall, member_call, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_FAMILY_QUERY,
    MEMBER_BLOCK_FAMILY,
)
from core.member_dtypes import MEMBER_I64, MEMBER_F64
from core.result_array import ResultArray, ResultNesting, RESULT_DTYPE_TEXT

#: The method's query (autograd/sequential_admit.mojo SEQ_QUERY_LAYERS: SEQUENTIAL_LAYERS_QUERY, moved unchanged to
#: core/seam_front_words.mojo by lane untangle-front, 2026-12-09, and imported back: the host door compares it before
#: calling this module through core/seam_door_family.mojo) and the member's export block of the records
#: (sequence/sequential_member.mojo `_BLOCK_LAYERS`: FAMILY+7, rows of ten float64 words)
from core.seam_front_words import SEQUENTIAL_LAYERS_QUERY
comptime _BLOCK_LAYERS = MEMBER_BLOCK_FAMILY + 7
comptime _WORDS = 10
#: The codes below this take the four-item form (the old `sequential_layers`: `layer[0] >= 9` the three-item one)
comptime _ARGUMENT_FORM_FIRST = 9


def sequential_layer_name(code: Int) -> String:
    """The old package's `layer_names[code]` (bindings/mojolearn/_x_sequence_model.py `_SEQUENTIAL_CONTEXT`, with the
    later lanes' additions): "" for a code it never named (21 .. 31, 68 .. 71, past 109)."""
    var names: List[String] = [
        "", "linear", "relu", "sigmoid", "tanh", "softmax", "layer_norm", "dropout", "residual", "reshape", "permute",
        "flatten", "conv2d", "max_pool2d", "avg_pool2d", "conv1d", "max_pool1d", "avg_pool1d", "adaptive_avg_pool1d",
        "branch", "concat",
        "", "", "", "", "", "", "", "", "", "", "",
        "silu", "gelu", "softplus", "rms_norm",
        "rotary", "multiply", "narrow", "embedding", "attention", "recurrent",
        "selective_scan", "ssd_scan", "trapezoid_scan", "lm_head", "batch_norm",
        "identity", "leaky_relu", "elu", "prelu", "mish", "hardswish",
        "hardsigmoid",
        "group_norm", "instance_norm",
        "conv_transpose1d", "conv_transpose2d", "adaptive_avg_pool2d",
        "adaptive_max_pool2d", "adaptive_max_pool1d", "global_max_pool",
        "constant_pad", "reflection_pad", "replication_pad", "upsample",
        "pixel_shuffle",
        "multihead_attention",
        "", "", "", "",
        "positional_encoding",
        "conv3d", "max_pool3d", "avg_pool3d", "adaptive_avg_pool3d",
        "log_softmax", "projected_lstm",
        "conv_transpose3d", "upsample3d",
        "flip",
        "afno2d",
        "relu6", "hardtanh", "selu", "celu", "softsign", "tanhshrink",
        "logsigmoid", "hardshrink", "softshrink", "threshold", "softmin", "glu",
        "mamba1_block", "mamba2_block", "mamba3_block", "transformer_block",
        "moe",
        "gcn_conv", "sage_conv", "gat_conv", "gin_conv", "spectral_conv1d",
        "sparsemax", "quadratic_program", "equilibrium", "spectral_conv2d", "spectral_conv3d",
    ]
    if code < 0 or code >= len(names):
        return String("")
    return names[code].copy()


def _text0(var name: String, text: String) -> ResultArray:
    """A rank-0 TEXT field: one NUL-ended value."""
    var data = List[UInt8]()
    var bytes = text.as_bytes()
    for k in range(len(bytes)):  # small-loop(one layer name's bytes)
        data.append(bytes[k])
    data.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 0, 1, 0, data^)


def _int0(var name: String, value: Int) -> ResultArray:
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(value)
    return ResultArray(name^, MEMBER_I64, 0, 1, 0, data^)


def _float0(var name: String, value: Float64) -> ResultArray:
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = value
    return ResultArray(name^, MEMBER_F64, 0, 1, 0, data^)


def sequential_layers_result(plan: MemberPlan, state: Int, mut result: List[ResultArray]) raises:
    """Every layer of the Sequential state `state` as the old property's tuples, appended to `result` (module note)."""
    var ask = MemberCall(plan.route, state)
    ask.flags = MEMBER_FAMILY_QUERY
    ask.block = SEQUENTIAL_LAYERS_QUERY
    _ = member_call(plan.member, MEMBER_OP_TRANSFORM, ask)  # the method's own body: the records made anew
    var view = MemberCall(plan.route, state)
    view.block = _BLOCK_LAYERS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, view)
    var n = view.dst.rows if view.dst.given() else 0
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.dst.data)
    var nesting = ResultNesting()
    nesting.as_list(String(""), n)
    for i in range(n):  # driver-loop: over the model's layers (model structure)
        var at = i * _WORDS
        var code = Int(words[unsafe_offset=at])
        var p = String(i)
        result.append(_text0(p + ".0", sequential_layer_name(code)))
        if code >= _ARGUMENT_FORM_FIRST:
            nesting.as_tuple(p, 3)
            var data = List[UInt8](length=6 * 8, fill=UInt8(0))
            var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
            for j in range(6):  # small-loop(the six argument words)
                w[unsafe_offset=j] = Int64(Int(words[unsafe_offset=at + 4 + j]))
            result.append(ResultArray(p + ".1", MEMBER_I64, 1, 6, 0, data^))
            nesting.as_tuple(p + ".1", 6)
            result.append(_float0(p + ".2", words[unsafe_offset=at + 3]))
        else:
            nesting.as_tuple(p, 4)
            result.append(_int0(p + ".1", Int(words[unsafe_offset=at + 1])))
            result.append(_int0(p + ".2", Int(words[unsafe_offset=at + 2])))
            result.append(_float0(p + ".3", words[unsafe_offset=at + 3]))
    var forms = nesting.fields()
    for k in range(len(forms)):  # small-loop(the three reserved fields)
        result.append(forms[k].copy())
