# SPDX-License-Identifier: Apache-2.0
"""SEQUENTIAL'S CONTAINERS, ATTENTION, BLOCKS, MoE AND RECURRENT STACKS AT THE CORE'S BOUNDARY (lane checks-c,
2026-12-09), from old tests with no successor check (parity-audit-E, verdict MISSING): test_sequential_blocks_boundary,
test_sequential_attention_boundary, test_sequential_block_kinds_boundary, test_sequential_moe_boundary and
test_nn_recurrent_boundary (the Sequential rows; the Session.lstm rows are in parity_c_session). The old tests are at
216b2387dc (bindings/mojolearn/tests/<file>.py); each check names its old test and takes its expected values and
`match=` words. Driven by name through checks/native_tests/parity_c_common.mojo; nested Sequential states are passed
to the containers by handle (sequence/sequential_member.mojo ADMIT METHODS 29, 30, 88, 89: borrowed and copied).

  check_one_d_and_containers   1-D layer words; residual_block with and without a shortcut flattened; parallel's
                               concat of the branch ends; nested references renumbered; container refusals
  check_batch_norm_lengths     batch_norm1d / 2d words and state names; its refusals; validation_data with and
                               without lengths refused in the old words
  check_selective_scan         concat([0, 3, 5], axis=1) then selective_scan(4); d_state 5 refused
  check_attention_describe     multihead_attention words, attn_mask='causal' == is_causal, positional_encoding's
                               record, the encoder layer's post-norm and pre-norm module lists, the decoder layer's
                               memory, the encoder / decoder stacks
  check_attention_refusals     the add-time refusals (attn_mask as an array is the Python form) and the six fit-time
  check_attention_state        the stacked cross-attention weights load back to the same predictions; the encoder
                               stack's state_dict round trip (bias=False biases zero) and checkpoint layers
  check_block_kinds            block names in order; transformer_block option words; mamba2 dt_limit words; the
                               refusals; mamba2 / mamba3 widths; Mamba-1 parameter names and shapes; options refused
                               at fit; tied head (no tensor, trains, the head reads the embedding); tie refusals; a
                               tied head inside a container renumbered; state_dict / checkpoint round trips
  check_moe                    moe words and MoEBlock defaults; refusals; parameter names and shapes; two moe layers
                               train and round-trip a checkpoint
  check_recurrent              defaults write one record; bidirectional two layers in PyTorch's order; stacked ==
                               one by one; final-output shapes and the 61 weights of the head; refusals (and gru's
                               unknown proj_size); save / export / load and load_state_dict round trips; the projected
                               bidirectional stack's weight shapes and checkpoint; proj_size refusals

Light: fixtures of at most 24 rows and one or two epochs; serial.
"""
from std.memory import bitcast
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, has_words, shown, same_texts
from native.parity_c_common import (
    Block, seq_new, add_ok, add0, add_refusal, compile_ok, layers_of, Layers, names_are, same_layers,
    same_model_layers, state_dict, state_names, state_shape, load_state, params_of, predict, predict_lengths,
    fit_y, fit_codes, fit_lengths, fit_y_refusal, pc_fit, pc_fit_refusal, kw_int, kw_float, kw_text, kw_bool,
    kw_ints, put_ints, put_handle, put_handles, ints1, ints2, ints3, ints4, refused_with, accepted, all_finite,
    same64, same_ints, shown_ints, scratch_path, drop_file, save_model,
    load_model, grid, labels, field_values, field_at, data_names, call0_refusal, shape_of,
)


def _six(a: Int, b: Int, c: Int, d: Int, e: Int, f: Int) -> List[Int]:
    var out: List[Int] = [a, b, c, d, e, f]
    return out^


def _bits(x: Float64) -> Int:
    return Int(bitcast[DType.int32](Float32(x)))


def _close(a: Float64, b: Float64) -> Bool:
    return abs(a - b) <= 1e-6 * (1.0 + abs(b))


def _x(n: Int, d: Int) -> List[Float32]:
    return grid(n * d, 7, 13, 16)


def _y(n: Int) -> List[Float32]:
    return grid(n, 5, 11, 16)


def _conv1d(m: Int, channels: Int, kernel: Int, padding: Int) raises:
    var k = kw_int("out_channels", channels)
    k.put_int("kernel_size", kernel)
    k.put_int("padding", padding)
    add_ok(m, "conv1d", k)


def _container_refusal(m: Int, method: String, kw: Kw) raises -> String:
    return call0_refusal(m, method, kw)


def check_one_d_and_containers() raises:
    """test_sequential_blocks_boundary test_one_d_layers_describe_their_arguments,
    test_residual_block_with_shortcut_is_flattened, test_identity_residual_block_adds_the_block_input,
    test_parallel_concatenates_branch_ends, test_nested_references_are_renumbered and test_container_refusals."""
    var m = seq_new(ints2(2, 16))
    try:
        _conv1d(m, 4, 3, 1)
        var mp = kw_int("kernel_size", 3)
        mp.put_int("stride", 1)
        mp.put_int("padding", 1)
        add_ok(m, "max_pool1d", mp)
        add_ok(m, "avg_pool1d", kw_int("kernel_size", 2))
        add_ok(m, "adaptive_avg_pool1d", kw_int("output_size", 2))
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",2))
        var l = layers_of(m)
        var want: List[String] = ["conv1d", "max_pool1d", "avg_pool1d", "adaptive_avg_pool1d", "flatten", "linear"]
        names_are(l, want, "1-D layers")
        require(same_ints(l.args[0], _six(4, 3, 1, 1, 1, 1)), "conv1d words " + shown_ints(l.args[0]))
        require(same_ints(l.args[1], _six(3, 1, 1, 0, 0, 0)), "max_pool1d words " + shown_ints(l.args[1]))
        require(same_ints(l.args[2], _six(2, 2, 0, 0, 0, 0)), "avg_pool1d words " + shown_ints(l.args[2]))
        require(same_ints(l.args[3], _six(2, 0, 0, 0, 0, 0)), "adaptive_avg_pool1d words")
    finally:
        pb_free(m)
    # residual_block(body, shortcut)
    var body = seq_new(List[Int]())
    var shortcut = seq_new(List[Int]())
    var r = seq_new(ints2(2, 16))
    try:
        _conv1d(body, 8, 3, 1)
        add0(body, "relu")
        _conv1d(body, 8, 3, 1)
        _conv1d(shortcut, 8, 1, 0)
        _conv1d(r, 4, 1, 0)
        var k = Kw()
        put_handle(k, "body", body)
        put_handle(k, "shortcut", shortcut)
        accepted(_container_refusal(r, "residual_block", k), "residual_block(body, shortcut)")
        add0(r, "relu")
        var l = layers_of(r)
        var want: List[String] = ["conv1d", "conv1d", "relu", "conv1d", "branch", "conv1d", "residual", "relu"]
        names_are(l, want, "residual_block with a shortcut")
        require(l.args[4][0] == 0, "the branch returns to layer " + String(l.args[4][0]) + ", want 0")
        require(l.args[6][0] == 3, "the residual adds layer " + String(l.args[6][0]) + ", want 3")
        require(layers_of(body).count() == 3 and layers_of(shortcut).count() == 1, "the nested models changed")
    finally:
        pb_free(body)
        pb_free(shortcut)
        pb_free(r)
    var ib = seq_new(List[Int]())
    var ir = seq_new(ints2(4, 16))
    try:
        _conv1d(ib, 4, 3, 1)
        var k = Kw()
        put_handle(k, "body", ib)
        accepted(_container_refusal(ir, "residual_block", k), "residual_block(body)")
        var l = layers_of(ir)
        var want: List[String] = ["conv1d", "residual"]
        names_are(l, want, "the identity residual block")
        require(l.args[1][0] == -1, "the identity residual reads " + String(l.args[1][0]) + ", want -1")
    finally:
        pb_free(ib)
        pb_free(ir)
    # parallel(a, b, c)
    var a = seq_new(List[Int]())
    var b = seq_new(List[Int]())
    var c = seq_new(List[Int]())
    var p = seq_new(ints2(2, 16))
    try:
        _conv1d(a, 4, 9, 4)
        _conv1d(b, 4, 5, 2)
        var mp = kw_int("kernel_size", 3)
        mp.put_int("stride", 1)
        mp.put_int("padding", 1)
        add_ok(c, "max_pool1d", mp)
        _conv1d(c, 4, 1, 0)
        _conv1d(p, 3, 1, 0)
        var hs: List[Int] = [a, b, c]
        var k = Kw()
        put_handles(k, "branches", hs)
        accepted(_container_refusal(p, "parallel", k), "parallel(a, b, c)")
        var l = layers_of(p)
        var want: List[String] = ["conv1d", "conv1d", "branch", "conv1d", "branch", "max_pool1d", "conv1d", "concat"]
        names_are(l, want, "parallel")
        require(same_ints(l.args[7], _six(1, 3, 6, -2, -2, -2)), "parallel's concat " + shown_ints(l.args[7]))
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(c)
        pb_free(p)
    # nested references renumbered
    var inner = seq_new(List[Int]())
    var empty = seq_new(List[Int]())
    var n = seq_new(ints2(4, 16))
    try:
        _conv1d(inner, 4, 3, 1)
        add_ok(inner, "residual", kw_int("source", -1))
        add0(n, "relu")
        var hs: List[Int] = [inner, empty]
        var k = Kw()
        put_handles(k, "branches", hs)
        accepted(_container_refusal(n, "parallel", k), "parallel(inner, Sequential())")
        var l = layers_of(n)
        require(l.names[2] == "residual" and l.args[2][0] == 0 and l.args[2][1] == 0 and l.floats[2] == 0.0,
                "the inner residual is not ('residual', 0, 0, 0.0)")
        require(same_ints(l.args[3], _six(2, 0, -2, -2, -2, -2)), "the nested concat " + shown_ints(l.args[3]))
    finally:
        pb_free(inner)
        pb_free(empty)
        pb_free(n)
    # container refusals
    var cr = seq_new(ints2(2, 16))
    var none = seq_new(List[Int]())
    try:
        refused_with(_container_refusal(cr, "residual_block", kw_text("body", "conv")), "Sequential",
                     "residual_block('conv')")
        var k = Kw()
        put_handle(k, "body", none)
        refused_with(_container_refusal(cr, "residual_block", k), "at least one layer", "residual_block(empty)")
        var seven = List[Int]()
        for i in range(7):  # small-loop(7 branches)
            var h = seq_new(List[Int]())
            add0(h, "relu")
            seven.append(h)
        var pk = Kw()
        put_handles(pk, "branches", seven)
        var said = _container_refusal(cr, "parallel", pk)
        for i in range(7):  # small-loop(7 branches)
            pb_free(seven[i])
        refused_with(said, "1 to 6 branches", "parallel(7 branches)")
        var mp = kw_int("kernel_size", 2)
        mp.put_int("padding", 2)
        refused_with(add_refusal(cr, "max_pool1d", mp), "half of kernel_size", "max_pool1d(2, padding=2)")
    finally:
        pb_free(cr)
        pb_free(none)


def _tracks_x() -> List[Float32]:
    return grid(24 * 12, 7, 13, 8)


def _tracks_y() -> List[Int32]:
    var y = List[Int32](length=24, fill=Int32(0))
    var x = _tracks_x()
    for i in range(24):  # small-loop(fixture)
        y[i] = Int32(1) if x[i * 12] > Float32(0) else Int32(0)
    return y^


def _tracks_lengths() -> List[Int]:
    var out = List[Int](length=24, fill=1)
    for i in range(24):  # small-loop(fixture)
        out[i] = i % 6 + 1
    return out^


def _gru_model() raises -> Int:
    """test_sequential_blocks_boundary `_gru()`: gru(4).narrow(0, 5, 1).flatten().linear(2), cross_entropy."""
    var m = seq_new(ints2(6, 2))
    add_ok(m, "gru", kw_int("hidden_size", 4))
    var nk = kw_int("axis", 0)
    nk.put_int("start", 5)
    nk.put_int("length", 1)
    add_ok(m, "narrow", nk)
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",2))
    compile_ok(m, "cross_entropy", "adam", 0.01)
    return m


def check_batch_norm_lengths() raises:
    """test_sequential_blocks_boundary test_batch_norm_describes_its_arguments_and_state, test_batch_norm_refusals
    and test_lengths_need_a_recurrent_layer_and_validation_lengths (the two validation rows)."""
    var m = seq_new(ints2(3, 8))
    try:
        _conv1d(m, 4, 3, 1)
        var bn = kw_int("num_features", 4)
        bn.put_float("eps", 1e-3)
        bn.put_float("momentum", 0.25)
        add_ok(m, "batch_norm1d", bn)
        add0(m, "relu")
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",2))
        var l = layers_of(m)
        var want: List[String] = ["conv1d", "batch_norm", "relu", "flatten", "linear"]
        names_are(l, want, "batch norm model")
        require(l.args[1][0] == 4 and l.args[1][2] == 1 and l.args[1][1] == _bits(0.25)
                and _close(l.floats[1], 1e-3), "batch_norm1d(4, eps=1e-3, momentum=0.25)")
    finally:
        pb_free(m)
    var m2 = seq_new(ints3(2, 3, 3))
    try:
        add_ok(m2, "batch_norm2d", kw_int("num_features", 2))
        require(layers_of(m2).args[0][2] == 2, "batch_norm2d's rank word")
    finally:
        pb_free(m2)
    var s = seq_new(ints2(2, 8))
    try:
        var bn = kw_int("num_features", 2)
        bn.put_float("momentum", 0.5)
        add_ok(s, "batch_norm1d", bn)
        add0(s, "flatten")
        add_ok(s, "linear", kw_int("out_features",1))
        compile_ok(s, "mse", "adam", 0.01)
        fit_y(s, _x(16, 16), 16, 16, 1, _y(16), 1, 1, 16, 0)
        var names = state_names(s)
        var need: List[String] = ["0.weight", "0.bias", "0.running_mean", "0.running_var"]
        for k in range(4):  # small-loop(4 names)
            var found = False
            for i in range(len(names)):  # small-loop(a model's tensors)
                if names[i] == need[k]:
                    found = True
            require(found, "batch_norm1d's state_dict has no " + need[k])
    finally:
        pb_free(s)
    var r = seq_new(ints2(2, 8))
    try:
        var a = kw_int("num_features", 2)
        a.put_float("momentum", 1.5)
        refused_with(add_refusal(r, "batch_norm1d", a), "momentum", "batch_norm1d momentum 1.5")
        var e = kw_int("num_features", 2)
        e.put_float("eps", 0.0)
        refused_with(add_refusal(r, "batch_norm1d", e), "eps", "batch_norm1d eps 0")
        add_ok(r, "batch_norm1d", kw_int("num_features", 3))
        add0(r, "flatten")
        add_ok(r, "linear", kw_int("out_features",1))
        compile_ok(r, "mse", "adam", 0.001)
        refused_with(fit_y_refusal(r, List[Float32](length=64, fill=Float32(0)), 4, 16, 1,
                                   List[Float32](length=4, fill=Float32(0)), 1), "num_features",
                     "batch_norm1d(3) on 2 channels")
    finally:
        pb_free(r)
    var x = _tracks_x()
    var y = _tracks_y()
    var lengths = _tracks_lengths()
    var g = _gru_model()
    try:
        var kw = kw_int("epochs", 1)
        var block = Block()
        block.i64(lengths, ints1(24))
        block.absent()
        block.absent()
        block.absent()
        block.f32(x, ints3(24, 6, 2))
        var yl = List[Int]()
        for i in range(24):  # small-loop(fixture)
            yl.append(Int(y[i]))
        block.i64(yl, ints1(24))
        refused_with(pc_fit_refusal(g, x, 24, 12, 1, List[Float32](), 0, y, kw, block),
                     "validation_data takes (X, y, lengths)", "validation (X, y) with lengths")
    finally:
        pb_free(g)
    var g2 = _gru_model()
    try:
        var kw = kw_int("epochs", 1)
        var block = Block()
        block.absent()
        block.absent()
        block.absent()
        block.absent()
        block.f32(x, ints3(24, 6, 2))
        var yl = List[Int]()
        for i in range(24):  # small-loop(fixture)
            yl.append(Int(y[i]))
        block.i64(yl, ints1(24))
        block.i64(lengths, ints1(24))
        refused_with(pc_fit_refusal(g2, x, 24, 12, 1, List[Float32](), 0, y, kw, block),
                     "needs the training lengths", "validation (X, y, lengths) without lengths")
    finally:
        pb_free(g2)


def check_selective_scan() raises:
    """test_sequential_blocks_boundary test_selective_scan_and_feature_concat_describe_their_arguments."""
    var m = seq_new(ints2(6, 4))
    try:
        add_ok(m, "linear", kw_int("out_features",3))
        add_ok(m, "branch", kw_int("source", -1))
        add_ok(m, "linear", kw_int("out_features",3))
        add0(m, "softplus")
        add_ok(m, "branch", kw_int("source", -1))
        add_ok(m, "linear", kw_int("out_features",8))
        var c = kw_ints("sources", ints3(0, 3, 5))
        c.put_int("axis", 1)
        add_ok(m, "concat", c)
        add_ok(m, "selective_scan", kw_int("d_state", 4))
        var l = layers_of(m)
        var n = l.count()
        require(l.names[n - 2] == "concat" and l.names[n - 1] == "selective_scan", "the last two layers")
        require(same_ints(l.args[n - 1], _six(4, 0, 0, 0, 0, 0)), "selective_scan(4) words")
        require(l.floats[n - 2] == 1.0, "concat's axis rides in its float: " + String(l.floats[n - 2]))
    finally:
        pb_free(m)
    var r = seq_new(ints2(6, 14))
    try:
        refused_with(add_refusal(r, "selective_scan", kw_int("d_state", 5)), "d_state must be 4, 8 or 16",
                     "selective_scan(5)")
    finally:
        pb_free(r)


def _mha(m: Int, embed: Int, heads: Int, kw: Kw) raises -> String:
    var k = kw.copy()
    k.put_int("embed_dim", embed)
    k.put_int("num_heads", heads)
    return add_refusal(m, "multihead_attention", k)


def _encoder_layer(m: Int, d: Int, heads: Int, ff: Int, kw: Kw) raises -> String:
    var k = kw.copy()
    k.put_int("d_model", d)
    k.put_int("nhead", heads)
    k.put_int("dim_feedforward", ff)
    return add_refusal(m, "transformer_encoder_layer", k)


def _decoder_layer(m: Int, d: Int, heads: Int, ff: Int, kw: Kw) raises -> String:
    var k = kw.copy()
    k.put_int("d_model", d)
    k.put_int("nhead", heads)
    k.put_int("dim_feedforward", ff)
    return add_refusal(m, "transformer_decoder_layer", k)


def check_attention_describe() raises:
    """test_sequential_attention_boundary test_multihead_attention_describes_its_arguments,
    test_attn_mask_causal_is_is_causal, test_positional_encoding_describes_its_arguments,
    test_encoder_layer_post_norm_is_pytorch_module_order, test_encoder_layer_pre_norm_and_gelu,
    test_decoder_layer_reads_its_memory and test_stacks_copy_the_layer_and_set_memory."""
    var m = seq_new(ints2(5, 4))
    try:
        add_ok(m, "linear", kw_int("out_features",8))
        var a = kw_float("dropout", 0.25)
        a.put_bool("is_causal", True)
        accepted(_mha(m, 8, 2, a), "multihead_attention(8, 2, dropout=0.25, is_causal)")
        var b = kw_bool("bias", False)
        b.put_int("kdim", 4)
        b.put_int("vdim", 4)
        b.put_int("source", -1)
        b.put_bool("key_padding_mask", True)
        accepted(_mha(m, 8, 4, b), "multihead_attention(8, 4, bias=False, kdim=4, ...)")
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        var l = layers_of(m)
        var want: List[String] = ["linear", "multihead_attention", "multihead_attention", "flatten", "linear"]
        names_are(l, want, "attention model")
        require(same_ints(l.args[1], _six(2, 3, -2, 8, 0, 0)) and l.floats[1] == 0.25,
                "the causal attention words " + shown_ints(l.args[1]))
        require(same_ints(l.args[2], _six(4, 4, -1, 8, 4, 0)), "the cross attention words " + shown_ints(l.args[2]))
    finally:
        pb_free(m)
    var ca = seq_new(ints2(5, 8))
    var cb = seq_new(ints2(5, 8))
    try:
        accepted(_mha(ca, 8, 2, kw_text("attn_mask", "causal")), "attn_mask='causal'")
        accepted(_mha(cb, 8, 2, kw_bool("is_causal", True)), "is_causal=True")
        require(same_model_layers(ca, cb), "attn_mask='causal' is not is_causal=True")
    finally:
        pb_free(ca)
        pb_free(cb)
    var pe = seq_new(ints1(6))
    try:
        var e = kw_int("num_embeddings", 10)
        e.put_int("embedding_dim", 8)
        add_ok(pe, "embedding", e)
        var p = kw_int("d_model", 8)
        p.put_float("dropout", 0.0)
        p.put_int("max_len", 64)
        add_ok(pe, "positional_encoding", p)
        var l = layers_of(pe)
        require(l.names[1] == "positional_encoding" and same_ints(l.args[1], _six(64, 8, 0, 0, 0, 0))
                and l.floats[1] == 0.0, "positional_encoding(8, 0, 64)'s record")
    finally:
        pb_free(pe)
    var post = seq_new(ints2(6, 8))
    try:
        accepted(_encoder_layer(post, 8, 2, 16, kw_float("dropout", 0.1)), "transformer_encoder_layer post-norm")
        var l = layers_of(post)
        var want: List[String] = [
            "multihead_attention", "dropout", "residual", "layer_norm", "linear", "relu", "dropout", "linear",
            "dropout", "residual", "layer_norm",
        ]
        names_are(l, want, "the post-norm encoder layer")
        require(l.args[2][0] == -1 and l.args[9][0] == 3, "the post-norm residual sources")
        require(same_ints(l.args[0], _six(2, 1, -2, 8, 0, 0)) and _close(l.floats[0], 0.1), "its attention words")
    finally:
        pb_free(post)
    var pre = seq_new(ints2(6, 8))
    try:
        add_ok(pre, "linear", kw_int("out_features",8))
        var k = kw_text("activation", "gelu")
        k.put_bool("norm_first", True)
        accepted(_encoder_layer(pre, 8, 2, 16, k), "transformer_encoder_layer pre-norm gelu")
        var l = layers_of(pre)
        var want: List[String] = [
            "linear", "layer_norm", "multihead_attention", "dropout", "residual", "layer_norm", "linear", "gelu",
            "dropout", "linear", "dropout", "residual",
        ]
        names_are(l, want, "the pre-norm encoder layer")
        require(l.args[4][0] == 0 and l.args[11][0] == 4, "the pre-norm residual sources")
    finally:
        pb_free(pre)
    var dec = seq_new(ints2(6, 8))
    try:
        add_ok(dec, "linear", kw_int("out_features",8))
        var k = kw_int("memory", 0)
        k.put_bool("tgt_is_causal", True)
        accepted(_decoder_layer(dec, 8, 2, 16, k), "transformer_decoder_layer(memory=0)")
        var l = layers_of(dec)
        var attn = List[Int]()
        var norms = 0
        for i in range(l.count()):  # small-loop(a model's layers)
            if l.names[i] == "multihead_attention":
                attn.append(i)
            if l.names[i] == "layer_norm":
                norms += 1
        require(len(attn) == 2 and norms == 3, "the decoder layer's attention / norm counts")
        require(l.args[attn[0]][1] == 3 and l.args[attn[0]][2] == -2, "the causal self-attention words")
        require(l.args[attn[1]][1] == 1 and l.args[attn[1]][2] == 0, "the attention to layer 0")
    finally:
        pb_free(dec)
    var enc = seq_new(List[Int]())
    var norm = seq_new(List[Int]())
    var st = seq_new(ints2(6, 8))
    var dl = seq_new(List[Int]())
    try:
        accepted(_encoder_layer(enc, 8, 2, 16, kw_float("dropout", 0.0)), "the encoder template")
        add_ok(norm, "layer_norm", Kw())
        add_ok(st, "linear", kw_int("out_features",8))
        var k = kw_int("num_layers", 3)
        put_handle(k, "encoder_layer", enc)
        put_handle(k, "norm", norm)
        accepted(_container_refusal(st, "transformer_encoder", k), "transformer_encoder(enc, 3, norm)")
        var l = layers_of(st)
        require(l.count() == 1 + 3 * 11 + 1 and layers_of(enc).count() == 11, "the encoder stack's size "
                + String(l.count()))
        require(l.args[3][0] == 0 and l.args[14][0] == 11, "each copy's first residual reads its input")
        var memory = l.count() - 1
        var dk = kw_float("dropout", 0.0)
        dk.put_bool("tgt_is_causal", True)
        accepted(_decoder_layer(dl, 8, 2, 16, dk), "the decoder template")
        var sk = kw_int("num_layers", 2)
        put_handle(sk, "decoder_layer", dl)
        sk.put_int("memory", memory)
        accepted(_container_refusal(st, "transformer_decoder", sk), "transformer_decoder(dec, 2, memory)")
        var l2 = layers_of(st)
        var cross = 0
        var at_memory = 0
        for i in range(memory + 1, l2.count()):  # small-loop(a model's layers)
            if l2.names[i] == "multihead_attention" and l2.args[i][2] != -2:
                cross += 1
                if l2.args[i][2] == memory:
                    at_memory += 1
        require(cross == 2 and at_memory == 2, "the decoder copies' cross attentions read the memory")
        var tl = layers_of(dl)
        var seen = 0
        var template_memory = 0
        for i in range(tl.count()):  # small-loop(a template's layers)
            if tl.names[i] == "multihead_attention":
                seen += 1
                if seen == 2:
                    template_memory = tl.args[i][2]
        require(template_memory == -3, "the decoder template's memory changed: " + String(template_memory))
    finally:
        pb_free(enc)
        pb_free(norm)
        pb_free(st)
        pb_free(dl)


def _attention_fit_refusal(scenario: Int) raises -> String:
    var m = seq_new(ints2(5, 8))
    try:
        if scenario == 0:
            accepted(_mha(m, 6, 2, Kw()), "multihead_attention(6, 2)")
        elif scenario == 1:
            accepted(_mha(m, 8, 2, kw_int("source", 5)), "multihead_attention(source=5)")
        elif scenario == 2:
            add_ok(m, "linear", kw_int("out_features",8))
            var k = kw_int("source", -1)
            k.put_int("kdim", 4)
            k.put_int("vdim", 4)
            accepted(_mha(m, 8, 2, k), "multihead_attention(kdim=4)")
        elif scenario == 3:
            var nk = kw_int("axis", 0)
            nk.put_int("start", 0)
            nk.put_int("length", 3)
            add_ok(m, "narrow", nk)
            var k = kw_int("source", -1)
            k.put_bool("is_causal", True)
            accepted(_mha(m, 8, 2, k), "multihead_attention(source=-1, is_causal)")
        elif scenario == 4:
            accepted(_decoder_layer(m, 8, 2, 16, Kw()), "transformer_decoder_layer without memory")
        else:
            var p = kw_int("d_model", 8)
            p.put_int("max_len", 4)
            add_ok(m, "positional_encoding", p)
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        compile_ok(m, "mse", "adam", 0.01)
        var kw = kw_int("epochs", 1)
        kw.put_int("batch_size", 8)
        kw.put_bool("shuffle", False)
        var block = Block()
        return pc_fit_refusal(m, _x(16, 40), 16, 40, 1, _y(16), 1, List[Int32](), kw, block)
    finally:
        pb_free(m)


def check_attention_refusals() raises:
    """test_sequential_attention_boundary test_refusals_at_add (attn_mask as an array is the Python form) and
    test_refusals_at_fit."""
    var m = seq_new(ints2(5, 8))
    var empty = seq_new(List[Int]())
    var enc = seq_new(List[Int]())
    var dec = seq_new(List[Int]())
    try:
        refused_with(_mha(m, 8, 3, Kw()), "divisible", "multihead_attention(8, 3)")
        # lane w640b: batch_first=False is served (PyTorch's default; the model's input layout), so it is no refusal:
        # the refusal case is a model whose sequence layers disagree (autograd/sequential_describe.mojo
        # seq_note_layout), judged in verify (identity.sequential-batch-first.mixed-refused)
        var served = seq_new(List[Int]())
        try:
            require(_mha(served, 8, 2, kw_bool("batch_first", False)) == "", "batch_first=False is served")
        finally:
            pb_free(served)
        refused_with(_mha(m, 8, 2, kw_bool("add_bias_kv", True)), "add_bias_kv", "add_bias_kv=True")
        var kv = kw_int("kdim", 4)
        kv.put_int("vdim", 5)
        kv.put_int("source", -1)
        refused_with(_mha(m, 8, 2, kv), "kdim and vdim must be equal", "kdim 4, vdim 5")
        refused_with(_mha(m, 8, 2, kw_int("kdim", 4)), "self-attention takes kdim", "self-attention kdim 4")
        refused_with(_mha(m, 8, 2, kw_text("attn_mask", "full")), "attn_mask takes None or 'causal'",
                     "attn_mask='full'")
        refused_with(_mha(m, 8, 2, kw_float("dropout", 1.0)), "dropout must be in", "dropout=1.0")
        refused_with(add_refusal(m, "positional_encoding", kw_int("d_model", 7)), "even", "positional_encoding(7)")
        var ml = kw_int("d_model", 8)
        ml.put_int("max_len", 10000)
        refused_with(add_refusal(m, "positional_encoding", ml), "max_len", "max_len=10000")
        refused_with(_encoder_layer(m, 8, 2, 2048, kw_text("activation", "tanh")), "activation", "activation=tanh")
        refused_with(_encoder_layer(m, 8, 2, 2048, kw_bool("bias", False)), "bias=False", "bias=False")
        var k = kw_int("num_layers", 2)
        put_handle(k, "encoder_layer", empty)
        refused_with(_container_refusal(m, "transformer_encoder", k), "at least one layer", "an empty encoder")
        accepted(_encoder_layer(enc, 8, 2, 2048, Kw()), "the encoder layer template")
        var dk = kw_int("num_layers", 2)
        put_handle(dk, "decoder_layer", enc)
        dk.put_int("memory", -1)
        refused_with(_container_refusal(m, "transformer_decoder", dk), "transformer_decoder_layer",
                     "transformer_decoder of an encoder layer")
        accepted(_decoder_layer(dec, 8, 2, 2048, kw_int("memory", 0)), "the decoder layer with memory")
        var dm = kw_int("num_layers", 2)
        put_handle(dm, "decoder_layer", dec)
        dm.put_int("memory", -1)
        refused_with(_container_refusal(m, "transformer_decoder", dm), "without memory",
                     "transformer_decoder of a layer with its memory set")
    finally:
        pb_free(m)
        pb_free(empty)
        pb_free(enc)
        pb_free(dec)
    var words: List[String] = ["embed_dim is 6", "key/value source", "kdim is 4", "causal mask", "memory is not set",
                               "longer than max_len"]
    for c in range(len(words)):  # small-loop(6 cases)
        refused_with(_attention_fit_refusal(c), words[c], "attention fit case " + String(c))


def _cross_model() raises -> Int:
    """test_sequential_attention_boundary test_cross_attention_stacked_weights_match_numpy_and_load `build()`."""
    var m = seq_new(ints2(5, 4))
    add_ok(m, "linear", kw_int("out_features",8))
    add_ok(m, "branch", kw_int("source", -1))
    add_ok(m, "linear", kw_int("out_features",8))
    var nk = kw_int("axis", 0)
    nk.put_int("start", 0)
    nk.put_int("length", 3)
    add_ok(m, "narrow", nk)
    add_ok(m, "branch", kw_int("source", 0))
    accepted(_mha(m, 8, 2, kw_int("source", 3)), "multihead_attention(source=3)")
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "adam", 0.01)
    return m


def _stack_model(enc: Int) raises -> Int:
    var m = seq_new(ints2(5, 8))
    add_ok(m, "positional_encoding", kw_int("d_model", 8))
    var k = kw_int("num_layers", 2)
    put_handle(k, "encoder_layer", enc)
    accepted(_container_refusal(m, "transformer_encoder", k), "transformer_encoder(enc, 2)")
    accepted(_mha(m, 8, 2, kw_bool("bias", False)), "multihead_attention(bias=False)")
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "adam", 0.01)
    return m


def check_attention_state() raises:
    """test_sequential_attention_boundary test_cross_attention_stacked_weights_match_numpy_and_load (the stacked
    (24, 8) weight and the load) and test_state_dict_round_trip."""
    var x = _x(16, 20)
    var y = _y(16)
    var m = _cross_model()
    var fresh = _cross_model()
    try:
        fit_y(m, x, 16, 20, 1, y, 1, 1, 8, 0)
        require(same_ints(state_shape(m, "5.in_proj_weight"), ints2(24, 8)), "5.in_proj_weight (24, 8)")
        load_state(fresh, state_dict(m))
        require(same64(predict(fresh, x, 16, 20, 1), predict(m, x, 16, 20, 1)), "the loaded weights predict others")
    finally:
        pb_free(m)
        pb_free(fresh)
    var enc = seq_new(List[Int]())
    var path = scratch_path("attention.ckpt")
    try:
        accepted(_encoder_layer(enc, 8, 2, 16, kw_float("dropout", 0.0)), "the encoder template")
        var s = _stack_model(enc)
        var other = _stack_model(enc)
        try:
            var xs = _x(16, 40)
            fit_y(s, xs, 16, 40, 1, _y(16), 1, 1, 8, 0)
            var want = predict(s, xs, 16, 40, 1)
            var fields = state_dict(s)
            var names = data_names(fields)
            # the two encoder layers' biases; the attention without bias (module 2) has none, as PyTorch registers none
            # (lane w677, dfe9c9b234: its zeros were listed before)
            var count = 0
            for i in range(len(names)):  # small-loop(a model's tensors)
                if names[i].endswith("in_proj_bias"):
                    count += 1
            require(count == 2, "in_proj_bias tensors: " + String(count) + ", want 2")
            require(field_at(fields, String("2.in_proj_weight")) >= 0, "no 2.in_proj_weight")
            require(field_at(fields, String("2.in_proj_bias")) < 0, "bias=False: 2.in_proj_bias is listed")
            require(field_at(fields, String("2.out_proj.bias")) < 0, "bias=False: 2.out_proj.bias is listed")
            load_state(other, fields)
            require(same64(predict(other, xs, 16, 40, 1), want), "the loaded stack predicts other bits")
            require(same_model_layers(other, s), "the loaded stack's layers differ")
            save_model(s, path)
            var back = load_model(path)
            try:
                require(same_model_layers(back, s), "the checkpoint's layers differ")
            finally:
                pb_free(back)
        finally:
            pb_free(s)
            pb_free(other)
    finally:
        pb_free(enc)
        drop_file(path)


def _tokens_x() -> List[Float32]:
    var x = List[Float32](length=64, fill=Float32(0))
    for i in range(64):  # small-loop(fixture)
        x[i] = Float32((i * 13 + i // 8) % 32)
    return x^


def _tokens_t() -> List[Int32]:
    var t = List[Int32](length=64, fill=Int32(0))
    for i in range(64):  # small-loop(fixture)
        t[i] = Int32(((i + 1) * 13 + (i + 1) // 8) % 32)
    return t^


def _lm(tie: Bool) raises -> Int:
    """test_sequential_block_kinds_boundary `_lm(tie)`."""
    var m = seq_new(ints1(8))
    var e = kw_int("num_embeddings", 32)
    e.put_int("embedding_dim", 32)
    add_ok(m, "embedding", e)
    add0(m, "mamba3_block")
    var t = kw_int("n_heads", 2)
    t.put_int("intermediate_size", 64)
    t.put_int("n_kv_heads", 1)
    add_ok(m, "transformer_block", t)
    add_ok(m, "rms_norm", Kw())
    if tie:
        add_ok(m, "lm_head", kw_int("tie", 0))
    else:
        add_ok(m, "lm_head", kw_int("vocab", 32))
    compile_ok(m, "token_cross_entropy", "adamw", 0.01)
    return m


def _fit_tokens(m: Int) raises:
    var kw = kw_int("epochs", 1)
    kw.put_int("batch_size", 8)
    kw.put_bool("shuffle", False)
    kw.put_int("seed", 0)
    var block = Block()
    pc_fit(m, _tokens_x(), 8, 8, 1, List[Float32](), 8, _tokens_t(), kw, block)


def _block_fit_refusal(width: Int, which: Int) raises -> String:
    var m = seq_new(ints2(8, width))
    try:
        var said = String("")
        if which == 0:
            said = add_refusal(m, "transformer_block", _tb(3, 64))
        elif which == 1:
            var k = _tb(4, 64)
            k.put_int("n_kv_heads", 3)
            said = add_refusal(m, "transformer_block", k)
        elif which == 2:
            var k = _tb(4, 64)
            k.put_float("attn_softcap", 30.0)
            said = add_refusal(m, "transformer_block", k)
        elif which == 3:
            var k = _tb(4, 64)
            k.put_text("norm", "batchnorm")
            said = add_refusal(m, "transformer_block", k)
        elif which == 4:
            var k = _tb(4, 64)
            k.put_text("mlp", "relu")
            said = add_refusal(m, "transformer_block", k)
        elif which == 5:
            var k = _tb(4, 64)
            k.put_int("qkv_bias", 1)
            said = add_refusal(m, "transformer_block", k)
        elif which == 6:
            var dl: List[Float64] = [0.1, 0.01]
            var k = Kw()
            k.put_numbers("dt_limit", dl^)
            said = add_refusal(m, "mamba2_block", k)
        elif which == 7:
            add_ok(m, "mamba2_block", Kw())
        else:
            add0(m, "mamba3_block")
        if said.byte_length() > 0:
            return said
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        compile_ok(m, "mse", "adam", 0.001)
        return fit_y_refusal(m, _x(4, 8 * width), 4, 8 * width, 1, _y(4), 1)
    finally:
        pb_free(m)


def _tb(heads: Int, inter: Int) -> Kw:
    var k = kw_int("n_heads", heads)
    k.put_int("intermediate_size", inter)
    return k^


def check_block_kinds() raises:
    """test_sequential_block_kinds_boundary: every test (the rope_scaling dict refusal is the Python dict form)."""
    var lm = _lm(True)
    try:
        var want: List[String] = ["embedding", "mamba3_block", "transformer_block", "rms_norm", "lm_head"]
        names_are(layers_of(lm), want, "the language model")
    finally:
        pb_free(lm)
    var mm = seq_new(ints2(8, 32))
    try:
        add0(mm, "mamba1_block")
        add_ok(mm, "mamba2_block", Kw())
        var want: List[String] = ["mamba1_block", "mamba2_block"]
        names_are(layers_of(mm), want, "mamba1 / mamba2 blocks")
    finally:
        pb_free(mm)
    var tb = seq_new(ints2(8, 32))
    try:
        var k = _tb(4, 64)
        k.put_int("n_kv_heads", 2)
        k.put_int("window", 3)
        k.put_float("rope_theta", 500000.0)
        k.put_bool("qkv_bias", True)
        k.put_text("norm", "layernorm")
        k.put_bool("norm_bias", True)
        k.put_text("mlp", "gelu")
        k.put_float("norm_eps", 1e-5)
        add_ok(tb, "transformer_block", k)
        var l = layers_of(tb)
        var w = l.args[0].copy()
        require(w[0] == 4 and w[1] == 2 and w[2] == 64 and w[3] == 3, "transformer_block words " + shown_ints(w))
        require((w[4] & 1) != 0 and (w[4] & 4) != 0, "qkv_bias / norm_bias flags")
        require(((w[4] >> 5) & 3) == 1 and ((w[4] >> 7) & 7) == 1, "layernorm / gelu kinds")
        require(w[5] == _bits(1e-5), "norm_eps bits")
        require(_close(l.floats[0], 500000.0), "rope_theta " + String(l.floats[0]))
    finally:
        pb_free(tb)
    var dt = seq_new(ints2(8, 32))
    var dd = seq_new(ints2(8, 32))
    try:
        var lim: List[Float64] = [0.001, 0.1]
        var k = Kw()
        k.put_numbers("dt_limit", lim^)
        add_ok(dt, "mamba2_block", k)
        var l = layers_of(dt)
        require(_close(l.floats[0], 0.001) and l.args[0][1] == _bits(0.1), "mamba2_block(dt_limit=(0.001, 0.1))")
        add_ok(dd, "mamba2_block", Kw())
        var hi = bitcast[DType.float32](Int32(layers_of(dd).args[0][1]))
        require(hi > Float32(3.0e38), "mamba2_block()'s dt_limit high is not inf")
    finally:
        pb_free(dt)
        pb_free(dd)
    var words: List[String] = ["multiple of n_heads", "n_kv_heads", "attn_softcap", "norm", "mlp", "qkv_bias",
                               "dt_limit"]
    for c in range(len(words)):  # small-loop(7 cases)
        refused_with(_block_fit_refusal(32, c), words[c], "block refusal " + String(c))
    require(_block_fit_refusal(16, 7).byte_length() > 0, "mamba2_block on 16 features was not refused")
    require(_block_fit_refusal(16, 8).byte_length() > 0, "mamba3_block on 16 features was not refused")
    # Mamba-1's parameter names and shapes
    var m1 = seq_new(ints2(8, 16))
    try:
        add0(m1, "mamba1_block")
        add0(m1, "flatten")
        add_ok(m1, "linear", kw_int("out_features",1))
        compile_ok(m1, "mse", "adam", 0.001)
        fit_y(m1, _x(4, 128), 4, 128, 1, _y(4), 1, 1, 4, 0)
        var names = state_names(m1)
        var pieces: List[String] = ["norm.weight", "in_proj.weight", "conv1d.weight", "conv1d.bias", "x_proj.weight",
                                    "dt_proj.weight", "dt_proj.bias", "A_log", "D", "out_proj.weight"]
        for k in range(len(pieces)):  # small-loop(10 names)
            var found = False
            for i in range(len(names)):  # small-loop(a model's tensors)
                if names[i] == "0." + pieces[k]:
                    found = True
            require(found, "Mamba-1 has no 0." + pieces[k])
        require(same_ints(state_shape(m1, "0.in_proj.weight"), ints2(64, 16)), "0.in_proj.weight")
        require(same_ints(state_shape(m1, "0.A_log"), ints2(32, 16)), "0.A_log")
        require(same_ints(state_shape(m1, "0.conv1d.weight"), ints3(32, 1, 4)), "0.conv1d.weight")
    finally:
        pb_free(m1)
    # options refused at fit before any work
    var op = seq_new(ints2(8, 32))
    try:
        var k = _tb(2, 64)
        k.put_bool("qkv_bias", True)
        k.put_text("mlp", "gelu")
        add_ok(op, "transformer_block", k)
        add0(op, "flatten")
        add_ok(op, "linear", kw_int("out_features",1))
        compile_ok(op, "mse", "adam", 0.001)
        refused_with(fit_y_refusal(op, _x(4, 256), 4, 256, 1, _y(4), 1),
                     "has no backward for its options: fit trains the default decoder block", "block options at fit")
    finally:
        pb_free(op)
    # the tied head
    var tied = _lm(True)
    var untied = _lm(False)
    var path = scratch_path("blocks.ckpt")
    try:
        _fit_tokens(tied)
        _fit_tokens(untied)
        var tn = state_names(tied)
        for i in range(len(tn)):  # small-loop(a model's tensors)
            require(not tn[i].startswith("4."), "the tied head owns " + tn[i])
        var un = state_names(untied)
        var has = False
        for i in range(len(un)):  # small-loop(a model's tensors)
            if un[i] == "4.weight":
                has = True
        require(has, "the untied head has no 4.weight")
        require(len(params_of(tied)) + 32 * 32 == len(params_of(untied)), "the tied head's parameter count")
        var p = predict(tied, _tokens_x(), 8, 8, 1)
        require(len(p) == 8 * 8 * 32 and all_finite(p), "the tied model's predict is not (8, 256) finite")
        var fresh = _lm(True)
        try:
            load_state(fresh, state_dict(tied))
            require(same64(predict(fresh, _tokens_x(), 8, 8, 1), p), "the loaded blocks predict other bits")
        finally:
            pb_free(fresh)
        save_model(tied, path)
        var again = load_model(path)
        try:
            require(same64(predict(again, _tokens_x(), 8, 8, 1), p), "the checkpoint predicts other bits")
        finally:
            pb_free(again)
    finally:
        pb_free(tied)
        pb_free(untied)
        drop_file(path)
    # tie refusals
    var tie_words: List[String] = ["embedding", "num_embeddings", "earlier layer", "vocab"]
    for c in range(4):  # small-loop(4 cases)
        var t = seq_new(ints1(8))
        try:
            var said = String("")
            if c == 0:
                add_ok(t, "linear", kw_int("out_features",8))
                said = add_refusal(t, "lm_head", kw_int("tie", 0))
            else:
                var e = kw_int("num_embeddings", 32)
                e.put_int("embedding_dim", 16)
                add_ok(t, "embedding", e)
                if c == 1:
                    var h = kw_int("vocab", 16)
                    h.put_int("tie", 0)
                    said = add_refusal(t, "lm_head", h)
                elif c == 2:
                    said = add_refusal(t, "lm_head", kw_int("tie", 5))
                else:
                    said = add_refusal(t, "lm_head", Kw())
            refused_with(said, tie_words[c], "tie refusal " + String(c))
        finally:
            pb_free(t)
    # a tied head inside a container
    var body = seq_new(List[Int]())
    var outer = seq_new(ints1(8))
    try:
        var e = kw_int("num_embeddings", 32)
        e.put_int("embedding_dim", 32)
        add_ok(body, "embedding", e)
        add_ok(body, "lm_head", kw_int("tie", 0))
        add0(outer, "identity")
        var k = Kw()
        put_handle(k, "body", body)
        accepted(_container_refusal(outer, "residual_block", k), "residual_block(embedding / tied head)")
        var l = layers_of(outer)
        var head = -1
        var heads = 0
        for i in range(l.count()):  # small-loop(a model's layers)
            if l.names[i] == "lm_head":
                head = i
                heads += 1
        require(heads == 1, "lm_head count " + String(heads))
        require(l.args[head][2] == 1 and l.args[head][1] == 1, "the tied head names layer " + String(l.args[head][1]))
        require(l.names[l.args[head][1]] == "embedding", "the tied head does not name the copied embedding")
    finally:
        pb_free(body)
        pb_free(outer)


def _moe(m: Int, inter: Int, kw: Kw) raises -> String:
    var k = kw.copy()
    k.put_int("intermediate_size", inter)
    return add_refusal(m, "moe", k)


def check_moe() raises:
    """test_sequential_moe_boundary test_moe_describes_moe_block_arguments, test_refusals,
    test_parameters_carry_moe_block_names_and_shapes and test_two_moe_layers_train_and_survive_a_checkpoint."""
    var m = seq_new(ints2(8, 16))
    try:
        var k = kw_int("num_experts", 4)
        k.put_int("top_k", 1)
        k.put_bool("norm_topk_prob", False)
        accepted(_moe(m, 32, k), "moe(32, 4, 1, False)")
        var l = layers_of(m)
        require(l.names[0] == "moe" and l.args[0][0] == 32 and l.args[0][1] == 4 and l.args[0][2] == 1
                and l.args[0][3] == 0, "moe words " + shown_ints(l.args[0]))
    finally:
        pb_free(m)
    var d = seq_new(ints2(8, 16))
    try:
        accepted(_moe(d, 32, Kw()), "moe(32)")
        var a = layers_of(d).args[0].copy()
        require(a[1] == 8 and a[2] == 2 and a[3] == 1, "MoEBlock's defaults " + shown_ints(a))
    finally:
        pb_free(d)
    var r = seq_new(ints2(8, 16))
    try:
        var a = kw_int("num_experts", 2)
        a.put_int("top_k", 3)
        refused_with(_moe(r, 32, a), "top_k", "moe top_k 3 of 2")
        refused_with(_moe(r, 0, Kw()), "intermediate_size", "moe(0)")
        refused_with(_moe(r, 32, kw_int("num_experts", 0)), "num_experts", "moe num_experts 0")
        refused_with(_moe(r, 32, kw_text("hidden_act", "glu")), "'silu'", "moe glu")
        refused_with(_moe(r, 32, kw_text("hidden_act", "prelu")), "'prelu' learns its slope", "moe prelu")
        refused_with(_moe(r, 32, kw_int("norm_topk_prob", 1)), "norm_topk_prob", "moe norm_topk_prob=1")
        # hidden_act='gelu' is served: the options word is norm_topk_prob (True: 1) + 2 x the activation's code (gelu: 2)
        accepted(_moe(r, 32, kw_text("hidden_act", "gelu")), "moe gelu")
        var gelu = layers_of(r)
        require(len(gelu.args) == 1 and gelu.args[0][3] == 5, "moe gelu's options word is not 1 + 2 * 2 = 5")
    finally:
        pb_free(r)
    var p = seq_new(ints2(8, 16))
    try:
        accepted(_moe(p, 32, kw_int("num_experts", 4)), "moe(32, num_experts=4)")
        add0(p, "flatten")
        add_ok(p, "linear", kw_int("out_features",1))
        compile_ok(p, "mse", "sgd", 0.01)
        fit_y(p, _x(4, 128), 4, 128, 1, _y(4), 1, 1, 4, 0)
        require(same_ints(state_shape(p, "0.router"), ints2(4, 16)), "0.router")
        require(same_ints(state_shape(p, "0.gate_up_proj"), ints3(4, 64, 16)), "0.gate_up_proj")
        require(same_ints(state_shape(p, "0.down_proj"), ints3(4, 16, 32)), "0.down_proj")
    finally:
        pb_free(p)
    var two = seq_new(ints2(8, 16))
    var path = scratch_path("moe.ckpt")
    try:
        accepted(_moe(two, 32, kw_int("num_experts", 4)), "moe 1")
        add_ok(two, "rms_norm", Kw())
        var k = kw_int("num_experts", 2)
        k.put_int("top_k", 1)
        accepted(_moe(two, 16, k), "moe 2")
        add0(two, "flatten")
        add_ok(two, "linear", kw_int("out_features",1))
        compile_ok(two, "mse", "adam", 0.01)
        var fk = kw_int("epochs", 2)
        fk.put_int("batch_size", 2)
        fk.put_bool("shuffle", False)
        fk.put_int("seed", 0)
        var block = Block()
        pc_fit(two, _x(4, 128), 4, 128, 1, _y(4), 1, List[Int32](), fk, block)
        var before = predict(two, _x(4, 128), 4, 128, 1)
        require(all_finite(before), "two moe layers predict non-finite")
        save_model(two, path)
        var again = load_model(path)
        try:
            require(same64(predict(again, _x(4, 128), 4, 128, 1), before), "the moe checkpoint predicts other bits")
        finally:
            pb_free(again)
    finally:
        pb_free(two)
        drop_file(path)


def _rnn(m: Int, kind: String, hidden: Int, kw: Kw) raises -> String:
    var k = kw.copy()
    k.put_int("hidden_size", hidden)
    return add_refusal(m, kind, k)


def _bigru() raises -> Int:
    var m = seq_new(ints2(6, 2))
    var k = kw_int("num_layers", 2)
    k.put_bool("bidirectional", True)
    k.put_float("dropout", 0.1)
    k.put_text("output", "final")
    accepted(_rnn(m, "gru", 4, k), "gru(4, 2 layers, bidirectional, final)")
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",2))
    compile_ok(m, "cross_entropy", "adam", 0.001)
    return m


def check_recurrent() raises:
    """test_nn_recurrent_boundary test_defaults_write_the_one_layer_they_always_wrote,
    test_bidirectional_two_layers_are_flattened_in_pytorch_order, test_stacked_unidirectional_equals_layers_added_one_by_one,
    test_final_output_shapes, test_refusals, test_unknown_option_is_refused, test_save_load_round_trip,
    test_projected_stack_widths_and_checkpoint and test_projected_lstm_rejects_invalid_width."""
    var kinds: List[String] = ["lstm", "gru", "rnn"]
    for c in range(3):  # small-loop(3 kinds)
        var a = seq_new(ints2(6, 2))
        var b = seq_new(ints2(6, 2))
        try:
            accepted(_rnn(a, kinds[c], 4, Kw()), kinds[c] + "(4)")
            var k = kw_int("num_layers", 1)
            k.put_bool("bidirectional", False)
            k.put_float("dropout", 0.0)
            k.put_text("output", "sequence")
            accepted(_rnn(b, kinds[c], 4, k), kinds[c] + "(4, explicit defaults)")
            require(same_model_layers(a, b) and layers_of(a).count() == 1, kinds[c] + "'s defaults")
        finally:
            pb_free(a)
            pb_free(b)
    var bi = seq_new(ints2(6, 2))
    try:
        var k = kw_int("num_layers", 2)
        k.put_bool("bidirectional", True)
        k.put_float("dropout", 0.25)
        accepted(_rnn(bi, "gru", 4, k), "gru(4, 2 layers, bidirectional, dropout)")
        var l = layers_of(bi)
        require(l.count() == 9, "the bidirectional stack has " + String(l.count()) + " records, want 9")
        var r = l.names[0].copy()
        require(l.names[1] == "branch" and l.names[2] == r and l.names[3] == "concat", "the first layer's records")
        require(l.names[4] == "dropout" and l.names[5] == r and l.names[6] == "branch" and l.names[7] == r
                and l.names[8] == "concat", "the second layer's records")
        require(l.args[1][0] == -1 and l.args[6][0] == 4, "the reverse directions' inputs")
        require(l.args[3][0] == 0 and l.args[3][1] == 2 and l.args[8][0] == 5 and l.args[8][1] == 7, "the joins")
    finally:
        pb_free(bi)
    var st = seq_new(ints2(6, 2))
    var one = seq_new(ints2(6, 2))
    try:
        accepted(_rnn(st, "lstm", 4, kw_int("num_layers", 3)), "lstm(4, num_layers=3)")
        for _ in range(3):  # small-loop(3 layers)
            accepted(_rnn(one, "lstm", 4, Kw()), "lstm(4)")
        require(same_model_layers(st, one), "lstm(4, num_layers=3) is not lstm(4) three times")
    finally:
        pb_free(st)
        pb_free(one)
    var x = _tracks_x()
    var y = _tracks_y()
    var lengths = _tracks_lengths()
    for both in range(2):  # small-loop(2 directions)
        var f = seq_new(ints2(6, 2))
        try:
            var k = kw_int("num_layers", 2)
            k.put_bool("bidirectional", both == 1)
            k.put_text("output", "final")
            accepted(_rnn(f, "lstm", 5, k), "lstm(5, final)")
            add0(f, "flatten")
            add_ok(f, "linear", kw_int("out_features",2))
            compile_ok(f, "cross_entropy", "adam", 0.001)
            fit_lengths(f, x, 24, 12, 1, List[Float32](), 0, y, lengths, 1, 8, 0)
            var proba = predict_lengths(f, String("predict_proba"), x, 24, 12, 1, lengths)
            require(len(proba) == 48 and all_finite(proba), "the final-output proba is not (24, 2) finite")
        finally:
            pb_free(f)
    var seqm = seq_new(ints2(6, 2))
    try:
        accepted(_rnn(seqm, "gru", 5, kw_bool("bidirectional", True)), "gru(5, bidirectional)")
        add0(seqm, "flatten")
        add_ok(seqm, "linear", kw_int("out_features",1))
        compile_ok(seqm, "mse", "adam", 0.001)
        var yf = List[Float32](length=24, fill=Float32(0))
        for i in range(24):  # small-loop(fixture)
            yf[i] = Float32(Int(y[i]))
        fit_lengths(seqm, x, 24, 12, 1, yf, 1, List[Int32](), lengths, 1, 8, 0)
        var fields = state_dict(seqm)
        var total = 0
        var names = data_names(fields)
        for i in range(len(names)):  # small-loop(a model's tensors)
            # the modules are GRU, Flatten, Linear: the GRU's records are one module (lane w677), as in PyTorch
            if names[i].startswith("2."):
                total += len(field_values(fields, names[i]))
        require(total == 61, "the head after a bidirectional GRU holds " + String(total) + " values, want 61")
    finally:
        pb_free(seqm)
    var rf = seq_new(ints2(6, 2))
    try:
        refused_with(_rnn(rf, "lstm", 4, kw_int("num_layers", 0)), "num_layers", "num_layers=0")
        refused_with(_rnn(rf, "lstm", 4, kw_float("num_layers", 1.5)), "num_layers", "num_layers=1.5")
        refused_with(_rnn(rf, "lstm", 4, kw_int("bidirectional", 1)), "bidirectional must be True or False",
                     "bidirectional=1")
        refused_with(_rnn(rf, "lstm", 4, kw_float("dropout", 1.0)), "dropout must be in [0, 1)", "dropout=1.0")
        refused_with(_rnn(rf, "lstm", 4, kw_float("dropout", -0.1)), "dropout must be in [0, 1)", "dropout=-0.1")
        refused_with(_rnn(rf, "lstm", 4, kw_text("output", "last")), "output must be 'sequence' or 'final'",
                     "output='last'")
        var on = Kw()
        on.put_none("output")
        refused_with(_rnn(rf, "lstm", 4, on), "output must be 'sequence' or 'final'", "output=None")
        require(_rnn(rf, "gru", 4, kw_int("proj_size", 2)).byte_length() > 0, "gru(4, proj_size=2) was not refused")
        var widths: List[Int] = [-1, 4, 5]
        for w in range(3):  # small-loop(3 widths)
            refused_with(_rnn(rf, "lstm", 4, kw_int("proj_size", widths[w])), "proj_size",
                         "proj_size=" + String(widths[w]))
        refused_with(_rnn(rf, "lstm", 4, kw_float("proj_size", 1.25)), "proj_size", "proj_size=1.25")
    finally:
        pb_free(rf)
    var m = _bigru()
    var fresh = _bigru()
    var ckpt = scratch_path("gru.ckpt")
    var mlx = scratch_path("gru.export")
    try:
        fit_lengths(m, x, 24, 12, 1, List[Float32](), 0, y, lengths, 2, 8, 3)
        var want = predict_lengths(m, String("predict_proba"), x, 24, 12, 1, lengths)
        save_model(m, ckpt)
        save_model(m, mlx, False)
        var paths: List[String] = [ckpt, mlx]
        for k in range(2):  # small-loop(2 file forms)
            var again = load_model(paths[k])
            try:
                require(same_model_layers(again, m), "the loaded layers differ (form " + String(k) + ")")
                require(same64(params_of(again), params_of(m)), "the loaded params_ differ (form " + String(k) + ")")
                require(same64(predict_lengths(again, String("predict_proba"), x, 24, 12, 1, lengths), want),
                        "the loaded model predicts other bits (form " + String(k) + ")")
            finally:
                pb_free(again)
        load_state(fresh, state_dict(m))
        require(same64(params_of(fresh), params_of(m)), "load_state_dict gives other params_")
    finally:
        pb_free(m)
        pb_free(fresh)
        drop_file(ckpt)
        drop_file(mlx)
    var pj = seq_new(ints2(3, 2))
    var ppath = scratch_path("projected.ckpt")
    try:
        var k = kw_int("num_layers", 2)
        k.put_bool("bidirectional", True)
        k.put_int("proj_size", 2)
        k.put_text("output", "final")
        accepted(_rnn(pj, "lstm", 4, k), "the projected bidirectional LSTM")
        add0(pj, "flatten")
        add_ok(pj, "linear", kw_int("out_features",2))
        compile_ok(pj, "cross_entropy", "adam", 0.001)
        var xs = grid(6 * 6, 7, 13, 8)
        var ys = List[Int32](length=6, fill=Int32(0))
        for i in range(6):  # small-loop(fixture)
            ys[i] = Int32(i % 2)
        var ls: List[Int] = [1, 2, 3, 3, 2, 1]
        fit_lengths(pj, xs, 6, 6, 1, List[Float32](), 0, ys, ls, 1, 6, 5)
        var fields = state_dict(pj)
        var names = data_names(fields)
        var ih = 0
        var hh = 0
        var hr = 0
        for i in range(len(names)):  # small-loop(a model's tensors)
            var at = field_at(fields, names[i])
            var shape = shape_of(fields[at])
            # (lane w690: lane w677's state_dict keys are torch's, `.weight_ih_l0` .. `.weight_hr_l1_reverse`)
            if ".weight_ih_l" in names[i]:
                require(shape[0] == 16 and (shape[1] == 2 or shape[1] == 4), "weight_ih " + shown_ints(shape))
                ih += 1
            elif ".weight_hh_l" in names[i]:
                require(same_ints(shape, ints2(16, 2)), "weight_hh " + shown_ints(shape))
                hh += 1
            elif ".weight_hr_l" in names[i]:
                require(same_ints(shape, ints2(2, 4)), "weight_hr " + shown_ints(shape))
                hr += 1
        require(ih == 4 and hh == 4 and hr == 4, "the projected stack's weight counts")
        save_model(pj, ppath)
        var restored = load_model(ppath)
        try:
            require(same_model_layers(restored, pj), "the projected checkpoint's layers differ")
            require(same64(params_of(restored), params_of(pj)), "the projected checkpoint's params_ differ")
            require(same64(predict_lengths(restored, String("predict_proba"), xs, 6, 6, 1, ls),
                           predict_lengths(pj, String("predict_proba"), xs, 6, 6, 1, ls)),
                    "the projected checkpoint predicts other bits")
        finally:
            pb_free(restored)
    finally:
        pb_free(pj)
        drop_file(ppath)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_one_d_and_containers()
        elif which == 1:
            check_batch_norm_lengths()
        elif which == 2:
            check_selective_scan()
        elif which == 3:
            check_attention_describe()
        elif which == 4:
            check_attention_refusals()
        elif which == 5:
            check_attention_state()
        elif which == 6:
            check_block_kinds()
        elif which == 7:
            check_moe()
        else:
            check_recurrent()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        "one_d_and_containers", "batch_norm_lengths", "selective_scan", "attention_describe", "attention_refusals",
        "attention_state", "block_kinds", "moe", "recurrent",
    ]
    for k in range(len(names)):  # small-loop(9 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c blocks"))
