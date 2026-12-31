# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN GAPS (lane nn-gaps, 2026-12-09; checks-c PRODUCT GAPS 1-4): what the old package's Sequential did that the
core had lost, pinned against the old package's own words and defaults (e8b04101e1^
bindings/sequential_description_pack.mojo, bindings/mojolearn/_mode.py; old tests
test_sequential_nn_extra_boundary.py, test_sequential_ctc.py). No data, no kernel: the description and the schema.

  1  `add('<name>')` with a name alone takes the kind's defaults (autograd/sequential_admit.mojo seq_kind_defaults):
     add('hardshrink') is hardshrink(0.5) word for word (old test_method_and_name_defaults_agree); add('leaky_relu')
     carries 0.01, add('log_softmax') dim -1, add('celu') alpha 1.0; every all-defaults kind is accepted
  2  add('nope') answers "ValueError: kind must name a supported Sequential layer"; a 0.9.0 kind missing a required
     argument "TypeError: <kind> is missing <parameter>" (`_arguments` :357-359); parallel "takes 1 to 6 branches"
  3  add('threshold') is accepted (the zero-word record, code 92) and refused where the old package refused it, when
     the model is built: "threshold and value are required" (autograd/nn_extra.mojo nn_extra_shape); the other kinds
     added after 0.9.0 with a required argument are the same zero-word record of their code
  4  Sequential has a `check` method in the schema table (old CheckMixin.check :570), answered by the C root

Host column; each case independent of the others.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT
from autograd.sequential_admit import (
    seq_add_named_words, seq_layer_words, SEQ_FORM_RECORD, SEQ_FORM_LM_HEAD, SEQ_THRESHOLD, SEQ_CONV_TRANSPOSE3D,
    SEQ_TRANSFORMER_BLOCK, SEQ_GCN_CONV, SEQ_HARDSHRINK, SEQ_LEAKY_RELU, SEQ_LOG_SOFTMAX, SEQ_CELU, SEQ_MAMBA2_BLOCK,
)
from autograd.nn_extra import nn_extra_shape
from autograd.rankn import ShapeN
from core.member_schema_cache import schema_find_cached, schema_estimator_ref


def _refusal(name: String) -> String:
    """The refusal text of add(name), "" when it is accepted."""
    try:
        _ = seq_add_named_words(name)
    except error:
        return String(error)
    return String("")


def _same_words(a: List[Float64], b: List[Float64], label: String) raises:
    require(len(a) == len(b), label + ": " + String(len(a)) + " words, want " + String(len(b)))
    for k in range(len(a)):  # small-loop(one layer's words)
        require(a[k] == b[k], label + " word " + String(k) + ": " + String(a[k]) + ", want " + String(b[k]))


def test_add_name_takes_the_defaults() raises:
    # old test_method_and_name_defaults_agree: add("hardshrink") == hardshrink() == hardshrink(0.5)
    var half: List[SchemaValue] = [SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, String(""))]
    _same_words(seq_add_named_words("hardshrink"), seq_layer_words("hardshrink", half), "add('hardshrink')")
    var w = seq_add_named_words("hardshrink")
    require(Int(w[0]) == SEQ_FORM_RECORD and Int(w[1]) == SEQ_HARDSHRINK and w[4] == 0.5, "hardshrink: lambd 0.5")
    w = seq_add_named_words("leaky_relu")
    require(Int(w[1]) == SEQ_LEAKY_RELU and w[4] == 0.01, "leaky_relu: negative_slope 0.01, got " + String(w[4]))
    w = seq_add_named_words("log_softmax")
    require(Int(w[1]) == SEQ_LOG_SOFTMAX and Int(w[2]) == -1, "log_softmax: dim -1")  # old test_sequential_ctc
    w = seq_add_named_words("celu")
    require(Int(w[1]) == SEQ_CELU and w[4] == 1.0, "celu: alpha 1.0")
    w = seq_add_named_words("mamba2_block")
    require(Int(w[1]) == SEQ_MAMBA2_BLOCK and w[4] == 0.0, "mamba2_block: dt_limit (0, inf)")
    # upper case, as the old add lower-cased the kind
    _same_words(seq_add_named_words(String("HardShrink").lower()), seq_add_named_words("hardshrink"), "add('HardShrink')")
    var accepted: List[String] = [
        "relu", "layer_norm", "residual", "branch", "adaptive_avg_pool1d", "gelu", "rms_norm", "multiply",
        "selective_scan", "leaky_relu", "elu", "prelu", "log_softmax", "hardtanh", "celu", "hardshrink",
        "softshrink", "softmin", "glu", "sparsemax", "mamba1_block", "mamba2_block", "mamba3_block", "lm_head"]
    for i in range(len(accepted)):  # small-loop(the all-defaults kinds)
        var said = _refusal(accepted[i])
        require(said.byte_length() == 0, "add('" + accepted[i] + "') refused: " + said)
    # lm_head's defaults (vocab None, tie None) travel to the model's check, "lm_head is missing vocab"
    w = seq_add_named_words("lm_head")
    require(Int(w[0]) == SEQ_FORM_LM_HEAD and w[1] == 1.0 and w[4] == 1.0, "lm_head: tie None, vocab None")


def test_add_refusals_in_the_old_words() raises:
    require(_refusal("nope") == "ValueError: kind must name a supported Sequential layer", "add('nope'): "
        + _refusal("nope"))
    # (lane w640, S4: linear's first argument is PyTorch's out_features (was units); dropout takes PyTorch's default
    # p=0.5, so add('dropout') adds it and is no refusal any more)
    var missing: List[String] = ["linear", "conv2d", "embedding", "multihead_attention",
                                 "transformer_encoder", "gated", "lstm"]
    var first: List[String] = ["out_features", "out_channels", "num_embeddings", "embed_dim", "encoder_layer", "gate",
                               "hidden_size"]
    for i in range(len(missing)):  # small-loop(the 0.9.0 kinds with a required argument)
        var want = "TypeError: " + missing[i] + " is missing " + first[i]
        require(_refusal(missing[i]) == want, "add('" + missing[i] + "'): " + _refusal(missing[i]))
    require(_refusal("parallel") == "ValueError: parallel takes 1 to 6 branches", "add('parallel')")
    # upsample's defaults are its own refusal, as the old add's were
    require(_refusal("upsample") == "ValueError: upsample takes either size or scale_factor", "add('upsample')")


def test_add_threshold_refused_when_built() raises:
    var w = seq_add_named_words("threshold")
    require(len(w) == 11 and Int(w[0]) == SEQ_FORM_RECORD and Int(w[1]) == SEQ_THRESHOLD, "threshold record")
    for k in range(2, 11):  # small-loop(the record's words after the code)
        require(w[k] == 0.0, "threshold: zero word " + String(k))
    var said = String("")
    try:
        _ = nn_extra_shape(SEQ_THRESHOLD, Int(w[2]), Int(w[3]), Float32(w[4]), ShapeN.matrix(4, 3), "layer 1")
    except error:
        said = String(error)
    require(said.find("threshold and value are required") >= 0, "threshold built: " + said)
    var late: List[String] = ["conv_transpose3d", "transformer_block", "gcn_conv"]
    var codes: List[Int] = [SEQ_CONV_TRANSPOSE3D, SEQ_TRANSFORMER_BLOCK, SEQ_GCN_CONV]
    for i in range(len(late)):  # small-loop(three later kinds with a required argument)
        var r = seq_add_named_words(late[i])
        require(Int(r[1]) == codes[i] and r[2] == 0.0 and r[4] == 0.0, "add('" + late[i] + "'): zero record")


def test_sequential_has_check() raises:
    var index = schema_find_cached("Sequential")
    require(index >= 0, "Sequential in the schema table")
    ref e = schema_estimator_ref(index)[]
    var found = -1
    for k in range(len(e.methods)):  # small-loop(Sequential's methods)
        if e.methods[k].name == "check":
            found = k
    require(found >= 0, "Sequential.check in the schema table")
    require(e.methods[found].query == 127, "Sequential.check query " + String(e.methods[found].query))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
