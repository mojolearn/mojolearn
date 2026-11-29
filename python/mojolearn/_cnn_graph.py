# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The graph layers GCNConv and SAGEConv over the compiled layer owner (bindings/xcnn_graph_native_door.mojo).

Moved whole out of `_expansion_cnn.py` (lane py-algo-b3, 2026-11-28); `_expansion_cnn` and
`mojolearn.<name>` still name these classes.
"""
from . import _device_table, _native_xcnn_bridge
from ._cnn_common import _Layer, _XCNN, _XCNN_CONTEXT
# glue: SAGEConv's compiled owner builds its Linear layers from `xcnn_linear_class`, which the layer module
# enters in the owner's context (bindings/xcnn_graph_native_door.mojo :913, :950), so that module is connected
# first, as `_cnn_classifier` does. Before, a process that loaded only the graph layers refused every
# SAGEConv with ValueError 'xcnn_linear_class' (verify smoke 681314a2cc x-cnn-sage, x-cnn-gnn-*). Once per import.
from . import _cnn_layers  # noqa: F401

__all__ = ["GCNConv", "SAGEConv"]


class GCNConv(_Layer):
    """PyG `torch_geometric.nn.GCNConv` (flow source_to_target):
    out = D^-1/2 (A + I) D^-1/2 (X W^T) + b, the degree over the targets'
    incoming edge weights (self loops via add_remaining_self_loops with
    fill 1, or 2 when improved). The propagation is a CSR SpMM in fixed row
    and column order, the transform the pinned GEMM. `forward(x,
    edge_index, edge_weight=None)`; `backward(grad_out)` returns grad_x and
    sets `grad_weight_` and `grad_bias_`.

    The normalized graph is built on the first forward and reused while the
    same `edge_index` (and `edge_weight`) arrays are passed again.

    Parameters
    ----------
    cached : bool, default False
        With ``False`` every forward checks that the contents of
        `edge_index` and `edge_weight` are unchanged, so an array edited in
        place rebuilds the graph. With ``True`` (as in PyG) the graph is
        reused whenever the same array objects are passed again, without
        reading their contents; pass new arrays for new edges.

    Example
    -------
    >>> conv = GCNConv(16, 8, cached=True)
    >>> y = conv.forward(x, edge_index)
    """

    def __init__(self, in_channels, out_channels, improved=False, add_self_loops=True, normalize=True, bias=True,
                 random_state=0, numeric_mode=None, cached=False, device=None):
        _XCNN(self, "gcn_init", (in_channels, out_channels, improved, add_self_loops, normalize, bias, random_state, numeric_mode, cached, device), _XCNN_CONTEXT)

    _device_io = True

    def forward(self, x, edge_index, edge_weight=None):
        # the graph, its cache and the propagation in one native call
        # (bindings/xcnn_graph_native_door.mojo)
        return _XCNN(self, "gcn_forward", (x, edge_index, edge_weight), _XCNN_CONTEXT)

    # lane gap-neural-overhead2 (2026-10-02): on the GPU binding the layer
    # runs on resident arrays: x goes up once and y comes down once; the
    # transform, the propagation (its CSR views and values resident with
    # the cached graph, checked once) and the bias add never visit the
    # host, nor does the backward's propagated gradient. It made a host
    # round trip of an (n, out) array per call (and uploaded a broadcast
    # bias of that size). The same entries' bodies on the same words; the
    # bias add is `bias_rows_at`, the same IEEE add per element as the
    # broadcast `add_at`. No bit moves.

    # TOMBSTONE: the Python _backward_dev body (a dead copy of the native resident backward, 0 callers; removed)
    # deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
    # Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch

    def backward(self, grad_out):
        return _XCNN(self, "gcn_backward", (grad_out,), _XCNN_CONTEXT)

    def state_dict(self):
        """The layer's tensors by PyTorch Geometric's names, as copies.

        Returns
        -------
        dict of str to ndarray
            ``lin.weight`` ``(out_channels, in_channels)`` and, with ``bias=True``, ``bias``.
        """
        return _XCNN(self, "graph_state_dict", (False,), _XCNN_CONTEXT)

    def parameters(self):
        """An iterator over the trainable arrays, in :meth:`state_dict` order, as ``torch.nn.Module.parameters``; copies."""
        return _XCNN(self, "graph_parameters", (False,), _XCNN_CONTEXT)

    def named_parameters(self):
        """An iterator over ``(name, array)`` pairs with PyTorch Geometric's names; copies, as :meth:`state_dict` returns."""
        return _XCNN(self, "graph_named_parameters", (False,), _XCNN_CONTEXT)

    def load_state_dict(self, state_dict):
        """Load tensors named as :meth:`state_dict` names them.

        Every name the layer has must be given and no other (PyTorch's
        ``strict=True``); every shape is checked before the layer changes.

        Returns
        -------
        self
        """
        return _XCNN(self, "graph_load_state_dict", (False, state_dict), _XCNN_CONTEXT)

    # fx-audit-fixes (2026-11-18): the forward reads `cached` only at a graph
    # cache miss (the cached key carries it), so setting it drops the cache
    # natively and the next forward keys the graph under the new setting.
    @property
    def cached(self):
        return _XCNN(self, "gcn_cached", (), _XCNN_CONTEXT)

    @cached.setter
    def cached(self, value):
        return _XCNN(self, "gcn_cached_set", (value,), _XCNN_CONTEXT)


class SAGEConv(_Layer):
    """PyG `torch_geometric.nn.SAGEConv` (aggr 'mean', 'sum' or 'max',
    root_weight, normalize, project): out = lin_l(aggr_{j->i} p(x_j)) +
    lin_r(x_i), lin_l with the bias, then an optional row L2 normalization.
    p is the identity, or with project=True relu(lin(x)) for a biased
    in_channels -> in_channels Linear (PyG applies it to the source
    features only; the root term keeps the unprojected x_i).
    The mean is the fixed-order CSR sum divided by the in-degree; the max
    splits its gradient evenly among tied entries (scatter_reduce 'amax');
    an isolated node aggregates +0.0.

    The graph's sparse views are built on the first forward and reused
    while the same `edge_index` array is passed again.

    Parameters
    ----------
    cached : bool, default False
        With ``False`` every forward checks that the contents of
        `edge_index` are unchanged, so an array edited in place rebuilds
        the graph. With ``True`` the graph is reused whenever the same
        array object is passed again, without reading its contents; pass a
        new array for new edges.

    Example
    -------
    >>> conv = SAGEConv(16, 8, aggr="mean", cached=True)
    >>> y = conv.forward(x, edge_index)
    """

    def __init__(self, in_channels, out_channels, aggr="mean", normalize=False, root_weight=True, bias=True,
                 project=False, random_state=0, numeric_mode=None, cached=False, device=None):
        _XCNN(self, "sage_init", (in_channels, out_channels, aggr, normalize, root_weight, bias, project, random_state, numeric_mode, cached, device), _XCNN_CONTEXT)

    _device_io = True

    def forward(self, x, edge_index):
        # the graph, its cache, the aggregation and the transforms in one
        # native call (bindings/xcnn_graph_native_door.mojo)
        return _XCNN(self, "sage_forward", (x, edge_index), _XCNN_CONTEXT)

    # lane gap-neural-overhead2 (2026-10-02): on the GPU binding (aggr mean
    # or sum, no projection, no normalization) the layer runs on resident
    # arrays: x up once, y down once; the aggregation (the CSR views and
    # values resident with the cached graph), lin_l, the root transform and
    # their sum stay on the device, and the mean backward divides by the
    # in-degree read from the resident CSR offsets (spmm mode 3). The same
    # entries' bodies on the same words: no bit moves.

    # TOMBSTONE: the Python _backward_dev body (a dead copy of the native resident backward, 0 callers; removed)
    # deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
    # Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch

    def backward(self, grad_out):
        return _XCNN(self, "sage_backward", (grad_out,), _XCNN_CONTEXT)

    def state_dict(self):
        """The layer's tensors by PyTorch Geometric's names, as copies.

        Returns
        -------
        dict of str to ndarray
            ``lin_l.weight``, ``lin_l.bias`` (``bias=True``), ``lin_r.weight`` (``root_weight=True``) and, with ``project=True``, ``lin.weight``, ``lin.bias``.
        """
        return _XCNN(self, "graph_state_dict", (True,), _XCNN_CONTEXT)

    def parameters(self):
        """An iterator over the trainable arrays, in :meth:`state_dict` order, as ``torch.nn.Module.parameters``; copies."""
        return _XCNN(self, "graph_parameters", (True,), _XCNN_CONTEXT)

    def named_parameters(self):
        """An iterator over ``(name, array)`` pairs with PyTorch Geometric's names; copies, as :meth:`state_dict` returns."""
        return _XCNN(self, "graph_named_parameters", (True,), _XCNN_CONTEXT)

    def load_state_dict(self, state_dict):
        """Load tensors named as :meth:`state_dict` names them.

        Every name the layer has must be given and no other (PyTorch's
        ``strict=True``); every shape is checked before the layer changes.

        Returns
        -------
        self
        """
        return _XCNN(self, "graph_load_state_dict", (True, state_dict), _XCNN_CONTEXT)

    # fx-audit-fixes (2026-11-18): the forward reads `cached` only at a graph
    # cache miss (the cached key carries it), so setting it drops the cache
    # natively and the next forward keys the graph under the new setting.
    @property
    def cached(self):
        return _XCNN(self, "sage_cached", (), _XCNN_CONTEXT)

    @cached.setter
    def cached(self, value):
        return _XCNN(self, "sage_cached_set", (value,), _XCNN_CONTEXT)


# glue: these classes' rows of the device="cpu" answer (`_device_table.answer`),
# once at import, into the owner's one table (lane py-algo-b3).
_native_xcnn_bridge.register(xcnn_device_cpu={cls: _device_table.answer(cls) for cls in (GCNConv, SAGEConv)})


