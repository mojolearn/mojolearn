# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF A MIXTURE-OF-EXPERTS BLOCK'S ACTIVATION (hidden_act): its codes, the code of a spelling, and the options
word a block's entries take. Moved unchanged out of sequence/moe_act.mojo, whose cells compute the activations: the admission
of a layer (autograd/sequential_admit.mojo, which core/member_schema_hooks.mojo and x_cnn/nn_cnn_admit.mojo compile too)
reads a code without compiling a kernel's arithmetic. A LEAF: no import, no state.

The codes are MoEBlock's `hidden_act` spellings (core/schema/nn_graph_layers.json) in Hugging Face's ACT2FN meaning.
A block's options travel in ONE word beside its sizes: norm_topk_prob + 2 * code (`moe_options`)."""

comptime MOE_ACT_SILU = 0
comptime MOE_ACT_SWISH = 1         # silu's other name: the fused body
comptime MOE_ACT_GELU = 2          # the erf form
comptime MOE_ACT_GELU_TANH = 3     # 'gelu_pytorch_tanh'
comptime MOE_ACT_RELU = 4
comptime MOE_ACT_RELU6 = 5
comptime MOE_ACT_LEAKY_RELU = 6    # slope 0.01
comptime MOE_ACT_SIGMOID = 7
comptime MOE_ACT_TANH = 8
comptime MOE_ACT_MISH = 9
comptime MOE_ACT_LINEAR = 10
comptime MOE_ACT_QUICK_GELU = 11   # x * sigmoid(1.702 x)
comptime MOE_ACT_LAST = 11


def moe_act_code(name: String) -> Int:
    """The code of a `hidden_act` spelling for Sequential's moe layer (MoEBlock's are its schema's), -1 for none."""
    var names: List[String] = ["silu", "swish", "gelu", "gelu_pytorch_tanh", "relu", "relu6", "leaky_relu", "sigmoid",
                               "tanh", "mish", "linear", "quick_gelu"]
    for i in range(len(names)):  # small-loop(the activation names, once a layer added)
        if names[i] == name:
            return i
    return -1


def moe_options(word: Int) raises -> Tuple[Int, Int]:
    """(norm_topk_prob as 0 or 1, the activation's code) of a block's options word; 'swish' is silu's code."""
    if word < 0 or (word >> 1) > MOE_ACT_LAST:
        raise Error("moe: unknown options word " + String(word))
    var code = word >> 1
    return (word & 1, MOE_ACT_SILU if code == MOE_ACT_SWISH else code)
