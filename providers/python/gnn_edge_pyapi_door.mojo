# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# UNPACK of the Session operations of lane gnn-edge-1 (2026-11-29): nn_conv, dmpnn, mesh_block (frontend codes
# 1300..1302, session codes 300..302; autograd/gnn_edge.mojo). Every argument is read here once, from the caller's
# own objects, into the session call's handles, integers and floats, in the Python methods' argument order
# (python/mojolearn/ops.py, the gnn-edge-1 group); the operation itself runs in Mojo (OpsSession._gnn_op). Options
# that cannot be honoured are refused by name. Reached only on the ops door's no-match path.
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_type
from providers.python.autograd_program_pyapi_door import _integer
from providers.python.autograd_program_arrays_pyapi_door import (
    is_integer_input, uint64_input, program_numeric_scalar,
)
from autograd.autograd_ops_frontend_run import _SOP_GNN_NN_CONV, _SOP_GNN_DMPNN, _SOP_GNN_MESH_BLOCK
from autograd.gnn_edge import (
    OPS_GNN_NN_CONV, OPS_GNN_DMPNN, OPS_GNN_MESH_BLOCK, GNN_ACT_RELU, GNN_ACT_LEAKY_RELU, GNN_ACT_TANH,
    GNN_ACT_ELU, GNN_ACT_SELU, GNN_ACT_SILU, GNN_ACT_GELU, GNN_ACT_SIGMOID, GNN_READ_MEAN, GNN_READ_SUM,
    GNN_READ_NORM,
)
from autograd.gnn_rules import GNN_AGG_SUM, GNN_AGG_MEAN, GNN_AGG_MAX


def _gnn_nil(x: PythonObject) -> Bool:
    return x is PythonObject(None)


def _gnn_handle(x: PythonObject, name: String) raises -> Int:
    return _integer(x, name, 1)


def _gnn_int(x: PythonObject, name: String, low: Int) raises -> Int:
    return _integer(x, name, low)


def _gnn_number(x: PythonObject, name: String) raises -> Float32:
    if not program_numeric_scalar(x):
        raise Error("TypeError: " + name + " must be a real number")
    return Float32(py=x)


def _gnn_flag(x: PythonObject, name: String) raises -> Int:
    """An exact bool (or the integers 0 and 1) as 0 / 1."""
    var bt = builtin_types()
    var kind = py_type(x)
    if kind is bt[].t_bool:
        return 1 if Bool(py=x) else 0
    if kind is bt[].t_int:
        var v = Int(py=x)
        if v == 0 or v == 1:
            return v
    raise Error("TypeError: " + name + " must be True or False")


def _gnn_word(x: PythonObject, name: String) raises -> String:
    var bt = builtin_types()
    if not (py_type(x) is bt[].t_str):
        raise Error("TypeError: " + name + " must be a string")
    return String(py=x)


def _gnn_activation(x: PythonObject, name: String) raises -> Int:
    """chemprop's activation names (v1 'ReLU', 'LeakyReLU', 'PReLU', 'tanh', 'SELU', 'ELU'; v2 lower case) and
    GraphCast's 'swish' (= 'silu'), 'gelu', 'sigmoid'. PReLU has a learned slope this operation does not hold:
    refused by name."""
    var w = _gnn_word(x, name).lower()
    if w == "relu":
        return GNN_ACT_RELU
    if w == "leakyrelu" or w == "leaky_relu":
        return GNN_ACT_LEAKY_RELU
    if w == "tanh":
        return GNN_ACT_TANH
    if w == "elu":
        return GNN_ACT_ELU
    if w == "selu":
        return GNN_ACT_SELU
    if w == "silu" or w == "swish":
        return GNN_ACT_SILU
    if w == "gelu":
        return GNN_ACT_GELU
    if w == "sigmoid":
        return GNN_ACT_SIGMOID
    if w == "prelu":
        raise Error("ValueError: " + name + ": 'prelu' has a learned slope this operation does not hold; use "
                    + "'leakyrelu', or compose Session.prelu yourself")
    raise Error("ValueError: " + name + " must be one of 'relu', 'leakyrelu', 'tanh', 'elu', 'selu', 'silu' "
                + "('swish'), 'gelu' or 'sigmoid'")


def _gnn_seed(x: PythonObject, mut ints: List[Int]) raises:
    if not is_integer_input(x):
        raise Error("TypeError: seed must be an integer")
    var seed = uint64_input(x, "seed")
    ints.append(Int(seed & 0xffffffff))
    ints.append(Int(seed >> 32))


def _gnn_edge_set(x: PythonObject, name: String, mut hs: List[Int]) raises:
    """One edge set (features, src, dst): three handles."""
    if len(x) != 3:
        raise Error("ValueError: mesh_block: " + name + " must be a (features, src, dst) triple")
    hs.append(_gnn_handle(x[0], name + " features"))
    hs.append(_gnn_handle(x[1], name + " src"))
    hs.append(_gnn_handle(x[2], name + " dst"))


def gnn_unpack(op: Int, args: PythonObject, mut hs: List[Int], mut ints: List[Int], mut fs: List[Float32]) raises -> Int:
    """The session code of frontend code `op` (1300..1302) and its operands, integers and floats."""
    if op == _SOP_GNN_NN_CONV:
        # (x, src, dst, weight, aggr, root_weight, bias): PyG NNConv's aggr names; x one handle or PyG's bipartite
        # (x_src, x_dst) pair
        var b = native_loaded_module("builtins")
        var kind_x = py_type(args[0])
        var pair = kind_x is b.tuple or kind_x is b.list
        var x_dst = -1
        if pair:
            if len(args[0]) != 2:
                raise Error("ValueError: nn_conv: x must be a tensor or an (x_src, x_dst) pair")
            hs = [_gnn_handle(args[0][0], "x_src")]
            x_dst = _gnn_handle(args[0][1], "x_dst")
        else:
            hs = [_gnn_handle(args[0], "x")]
        hs.append(_gnn_handle(args[1], "src"))
        hs.append(_gnn_handle(args[2], "dst"))
        hs.append(_gnn_handle(args[3], "weight"))
        var aggr = _gnn_word(args[4], "nn_conv: aggr")
        var kind = -1
        if aggr == "add" or aggr == "sum":
            kind = GNN_AGG_SUM
        elif aggr == "mean":
            kind = GNN_AGG_MEAN
        elif aggr == "max":
            kind = GNN_AGG_MAX
        else:
            raise Error("ValueError: nn_conv: aggr must be 'add', 'sum', 'mean' or 'max'")
        var has_root = 0 if _gnn_nil(args[5]) else 1
        var has_bias = 0 if _gnn_nil(args[6]) else 1
        if has_root == 1:
            hs.append(_gnn_handle(args[5], "root_weight"))
        if has_bias == 1:
            hs.append(_gnn_handle(args[6], "bias"))
        if pair:
            hs.append(x_dst)
        ints = [kind, has_root, has_bias, 1 if pair else 0]
        return OPS_GNN_NN_CONV
    if op == _SOP_GNN_DMPNN:
        # (atom_features, bond_features, src, dst, rev, batch, num_molecules, W_i, W_h, W_o, b_o, b_i, b_h, depth,
        #  activation, aggregation, aggregation_norm, atom_messages, undirected, dropout, training, seed, counter,
        #  ffn, ffn_activation, V_d, W_d, b_d, X_d, batch_norm, ffn_dropout)
        if _gnn_flag(args[29], "batch_norm") == 1:
            raise Error("ValueError: dmpnn: batch_norm=True is not part of this operation; pass ffn=() and X_d=None, "
                        + "apply Session.batch_norm to the fingerprints, join X_d, then the head's Session.linear "
                        + "layers")
        hs = [_gnn_handle(args[0], "atom_features"), _gnn_handle(args[1], "bond_features"),
              _gnn_handle(args[2], "src"), _gnn_handle(args[3], "dst")]
        var has_rev = 0 if _gnn_nil(args[4]) else 1
        if has_rev == 1:
            hs.append(_gnn_handle(args[4], "rev"))
        hs.append(_gnn_handle(args[5], "batch"))
        hs.append(_gnn_handle(args[7], "W_i"))
        var has_b_i = 0 if _gnn_nil(args[11]) else 1
        if has_b_i == 1:
            hs.append(_gnn_handle(args[11], "b_i"))
        hs.append(_gnn_handle(args[8], "W_h"))
        var has_b_h = 0 if _gnn_nil(args[12]) else 1
        if has_b_h == 1:
            hs.append(_gnn_handle(args[12], "b_h"))
        hs.append(_gnn_handle(args[9], "W_o"))
        hs.append(_gnn_handle(args[10], "b_o"))
        # chemprop v2's atom descriptors: V_d with its layer W_d, b_d (all three or none)
        var has_vd = 0 if _gnn_nil(args[25]) else 1
        if has_vd == 1:
            if _gnn_nil(args[26]) or _gnn_nil(args[27]):
                raise Error("ValueError: dmpnn: V_d needs W_d and b_d")
            hs.append(_gnn_handle(args[25], "V_d"))
            hs.append(_gnn_handle(args[26], "W_d"))
            hs.append(_gnn_handle(args[27], "b_d"))
        elif not _gnn_nil(args[26]) or not _gnn_nil(args[27]):
            raise Error("ValueError: dmpnn: W_d and b_d are the layer of the atom descriptors V_d; pass V_d too")
        var has_xd = 0 if _gnn_nil(args[28]) else 1
        if has_xd == 1:
            hs.append(_gnn_handle(args[28], "X_d"))
        var ffn = args[23]
        var n_ffn = len(ffn)
        for j in range(n_ffn):  # driver-loop: over the head's (weight, bias) pairs (model structure), handle metadata
            var layer = ffn[j]
            if len(layer) != 2:
                raise Error("ValueError: dmpnn: each ffn layer must be a (weight, bias) pair")
            hs.append(_gnn_handle(layer[0], "ffn weight"))
            hs.append(_gnn_handle(layer[1], "ffn bias"))
        var act = _gnn_activation(args[14], "dmpnn: activation")
        var ffn_act = act if _gnn_nil(args[24]) else _gnn_activation(args[24], "dmpnn: ffn_activation")
        var agg = _gnn_word(args[15], "dmpnn: aggregation")
        var readout = -1
        if agg == "mean":
            readout = GNN_READ_MEAN
        elif agg == "sum":
            readout = GNN_READ_SUM
        elif agg == "norm":
            readout = GNN_READ_NORM
        else:
            raise Error("ValueError: dmpnn: aggregation must be 'mean', 'sum' or 'norm'")
        ints = [_gnn_int(args[13], "depth", 1), act, readout, _gnn_flag(args[17], "atom_messages"),
                _gnn_flag(args[18], "undirected"), has_rev, has_b_i, has_b_h,
                _gnn_int(args[6], "num_molecules", 1), n_ffn, ffn_act, _gnn_flag(args[20], "training"), has_vd,
                has_xd]
        _gnn_seed(args[21], ints)
        ints.append(_gnn_int(args[22], "counter", 0))
        var p = _gnn_number(args[19], "dropout")
        var p_ffn = p if _gnn_nil(args[30]) else _gnn_number(args[30], "ffn_dropout")
        fs = [p, _gnn_number(args[16], "aggregation_norm"), p_ffn]
        return OPS_GNN_DMPNN
    if op == _SOP_GNN_MESH_BLOCK:
        # (grid_nodes, mesh_nodes, grid2mesh, mesh, mesh2grid, weights, activation, eps, gnn_msg_steps)
        hs = [_gnn_handle(args[0], "grid_nodes"), _gnn_handle(args[1], "mesh_nodes")]
        _gnn_edge_set(args[2], "grid2mesh", hs)
        _gnn_edge_set(args[3], "mesh", hs)
        _gnn_edge_set(args[4], "mesh2grid", hs)
        var weights = args[5]
        for j in range(len(weights)):  # driver-loop: over the block's weight handles (model structure)
            hs.append(_gnn_handle(weights[j], "weight"))
        ints = [_gnn_activation(args[6], "mesh_block: activation"),
                -1 if _gnn_nil(args[8]) else _gnn_int(args[8], "gnn_msg_steps", 1)]
        fs = [_gnn_number(args[7], "eps")]
        return OPS_GNN_MESH_BLOCK
    raise Error("unknown native session operation code " + String(op))
