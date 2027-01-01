# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SEQUENTIAL AS AN ONNX GRAPH (lane onnx-port, 2026-12-10): the neural half of `exporters.onnx.write`. The fitted
Sequential's own model file (its MLCKPT01 checkpoint, the one writer: core/archive_member_entry.mojo
`archive_model_save`) is read back by the one checkpoint reader (autograd/model_checkpoint.mojo
`model_checkpoint_read_bytes`) and its layers written as default-domain ONNX operators by the one ONNX writer
(core/onnx_proto_writer.mojo), operators the importer lowers (core/schema/imports/onnx_ops.json), so `import_model`
reads the file back:

  layer        ONNX (opset 17)
  Linear       MatMul by the (in, out) weight, then Add of the bias when the layer has one
  ReLU         Relu            Sigmoid  Sigmoid          Tanh     Tanh
  Softmax      Softmax, axis -1
  LayerNorm    LayerNormalization over the last axis, its epsilon, scale and bias
  Dropout      Identity (inference)
  Residual     Add of the layer's input and the named earlier output (or the model's input)

The graph is the model's FORWARD: X float [N, n_features] -> the last layer's raw output float [N, width] (the
predict's own transform, a softmax / sigmoid / argmax the compiled loss chooses, is not part of it). The weights are
the model's float32 parameters, bit for bit. Refused in words (this version): a Sequential with an input shape (the
version-2 description: convolutions, pooling, reshape, permute, flatten, branches, blocks), a float64 or float16 model
(its float32 copy would not be the model), an unfitted model (the save's own refusal).

Cost: once per export; nothing per row or per call of any other operation.
"""
from autograd.model_checkpoint import model_checkpoint_read_bytes, _seq_record
from autograd.model_description import (
    ModelSpec, parse_model, ln_bare, LAYER_LINEAR, LAYER_RELU, LAYER_SIGMOID, LAYER_TANH, LAYER_SOFTMAX, LAYER_LAYER_NORM,
    LAYER_DROPOUT, LAYER_RESIDUAL,
)
from core.onnx_proto_writer import (
    OnnxAttr, onnx_tensor_f32, onnx_node, onnx_value_info, onnx_graph, onnx_model, ONNX_DT_FLOAT,
)

comptime _SEQ_ONNX_IR_VERSION = 8
comptime _SEQ_ONNX_OPSET = 17  # LayerNormalization is an opset-17 operator


def _refuse(what: String) -> Error:
    return Error("ValueError: mojolearn: exporters.onnx.write: a Sequential " + what)


def _slice(values: List[Float32], start: Int, count: Int) -> List[Float32]:
    var out = List[Float32](capacity=count)
    for i in range(count):  # cpu-route: model file writing (one parameter tensor, once per export)
        out.append(values[start + i])
    return out^


def sequential_onnx_bytes(var raw: List[UInt8]) raises -> List[UInt8]:
    """The ONNX model of a Sequential's model file bytes (module note)."""
    var name = String("the model bytes")
    var ck = model_checkpoint_read_bytes(raw^, name)
    var r = _seq_record(ck, name)
    if r.wide_at != 0:
        raise _refuse("of float64 or float16 parameters has no float32 ONNX form in this version")
    var spec = parse_model(r.prog, r.table)
    if spec.version != 1:
        raise _refuse("with an input shape (convolutions, pooling, reshape, blocks) is not written as ONNX in this "
            + "version; a model of Linear, activation, LayerNorm, Dropout and Residual layers is")
    var nodes = List[List[UInt8]]()
    var inits = List[List[UInt8]]()
    var outs = List[String]()  # each layer's output name
    var current = String("X")
    for i in range(spec.n_layers()):  # driver-loop: over layers, once per export
        var k = spec.kinds[i]
        var tag = "l" + String(i)
        var out_name = tag + ".out"
        var no_attrs = List[OnnxAttr]()
        if k == LAYER_LINEAR:
            var width_in = spec.in_width[i]
            var width_out = spec.arg0[i]
            var off = spec.param_off[i]
            var w_name = tag + ".weight"
            inits.append(onnx_tensor_f32(w_name, [width_in, width_out], _slice(ck.param, off, width_in * width_out)))
            var mm_in: List[String] = [current.copy(), w_name.copy()]
            if spec.arg1[i] == 1:
                var mm_out: List[String] = [tag + ".matmul"]
                nodes.append(onnx_node(String("MatMul"), String(""), tag + ".matmul", mm_in, mm_out, no_attrs))
                var b_name = tag + ".bias"
                inits.append(onnx_tensor_f32(b_name, [width_out], _slice(ck.param, off + width_in * width_out,
                                                                          width_out)))
                var add_in: List[String] = [tag + ".matmul", b_name.copy()]
                var add_out: List[String] = [out_name.copy()]
                nodes.append(onnx_node(String("Add"), String(""), tag + ".add", add_in, add_out, no_attrs))
            else:
                var mm_out: List[String] = [out_name.copy()]
                nodes.append(onnx_node(String("MatMul"), String(""), tag + ".matmul", mm_in, mm_out, no_attrs))
        elif k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_DROPOUT:
            var op = String("Relu")
            if k == LAYER_SIGMOID:
                op = String("Sigmoid")
            elif k == LAYER_TANH:
                op = String("Tanh")
            elif k == LAYER_DROPOUT:
                op = String("Identity")
            var ins: List[String] = [current.copy()]
            var outn: List[String] = [out_name.copy()]
            nodes.append(onnx_node(op, String(""), tag, ins, outn, no_attrs))
        elif k == LAYER_SOFTMAX:
            var attrs = List[OnnxAttr]()
            attrs.append(OnnxAttr.of_int(String("axis"), -1))
            var ins: List[String] = [current.copy()]
            var outn: List[String] = [out_name.copy()]
            nodes.append(onnx_node(String("Softmax"), String(""), tag, ins, outn, attrs))
        elif k == LAYER_LAYER_NORM:
            var width = spec.in_width[i]
            var off = spec.param_off[i]
            inits.append(onnx_tensor_f32(tag + ".weight", [width], _slice(ck.param, off, width)))
            var attrs = List[OnnxAttr]()
            attrs.append(OnnxAttr.of_int(String("axis"), -1))
            attrs.append(OnnxAttr.of_float(String("epsilon"), spec.farg[i]))
            var ins: List[String] = [current.copy(), tag + ".weight"]
            if not ln_bare(spec, i):  # LayerNormalization's B is an optional input
                inits.append(onnx_tensor_f32(tag + ".bias", [width], _slice(ck.param, off + width, width)))
                ins.append(tag + ".bias")
            var outn: List[String] = [out_name.copy()]
            nodes.append(onnx_node(String("LayerNormalization"), String(""), tag, ins, outn, attrs))
        elif k == LAYER_RESIDUAL:
            var src = String("X") if spec.arg0[i] == -1 else outs[spec.arg0[i]].copy()
            var ins: List[String] = [current.copy(), src^]
            var outn: List[String] = [out_name.copy()]
            nodes.append(onnx_node(String("Add"), String(""), tag, ins, outn, no_attrs))
        else:
            raise _refuse("layer " + String(i) + " (code " + String(k) + ") has no ONNX form in this version")
        outs.append(out_name.copy())
        current = out_name^
    var inputs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("X"), ONNX_DT_FLOAT, [-1, spec.n_inputs]))
    var outputs = List[List[UInt8]]()
    outputs.append(onnx_value_info(current, ONNX_DT_FLOAT, [-1, spec.out_features()]))
    var graph = onnx_graph(String("Sequential"), nodes, inits, inputs, outputs)
    var domains: List[String] = [""]
    var versions: List[Int] = [_SEQ_ONNX_OPSET]
    var keys: List[String] = ["mojolearn.estimator"]
    var values: List[String] = ["Sequential"]
    return onnx_model(_SEQ_ONNX_IR_VERSION, domains, versions, String("mojolearn"), String("1"), graph, keys, values)
