# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Graph neural network layers and neural operators, as functions of their parameters.

Graph convolutions over an edge list in PyTorch Geometric's convention (``edge_index`` of shape ``(2, E)``, row 0
the source nodes, row 1 the target nodes): `gcn_conv` (Kipf and Welling), `sage_conv` (GraphSAGE with mean
aggregation), `gat_conv` (graph attention, one or several heads) and `gin_conv` (the graph isomorphism network with
a two-layer perceptron). A molecular message-passing network, `mpnn` (edge network, GRU update, Set2Set readout),
over the molecular graphs that :func:`mojolearn.chem.read_smiles` returns. Two neural operators: the Fourier neural
operator's spectral convolution, `spectral_conv1d` and `spectral_conv2d`, and `deeponet`.

Each layer has a ``*_backward`` function that returns the gradients of a loss with respect to the inputs and the
parameters, given the gradient with respect to the output, so a training loop can be written around them. The
parameters are passed as arrays with the shapes and names of the PyTorch Geometric, neuraloperator and DeepXDE
modules, so trained weights can be moved in and out.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Every neighbourhood sum runs over a node's incoming edges in one fixed order (ascending neighbour, then edge
position) and every sum over channels, nodes or batch rows in one fixed tree, so a call returns the same words on
every device. Inputs are float32 (another real dtype is converted once). Every function takes
``device=None | "gpu" | "cpu"``: None runs on this installation's device, "cpu" on the CPU, "gpu" requires a GPU
installation.

Examples
--------
>>> import numpy as np
>>> from mojolearn import neuralops
>>> x = np.ones((3, 4), dtype=np.float32)
>>> edge_index = np.array([[0, 1, 2], [1, 2, 0]])
>>> w = np.full((2, 4), 0.5, dtype=np.float32)
>>> y = np.asarray(neuralops.gcn_conv(x, edge_index, w))
"""
from . import _backend as _no_backend
from . import _native_family_bridge as _no_bridge

__all__ = [
    "gcn_conv", "gcn_conv_backward", "sage_conv", "sage_conv_backward", "gat_conv", "gat_conv_backward",
    "gin_conv", "gin_conv_backward", "mpnn", "mpnn_backward", "spectral_conv1d", "spectral_conv1d_backward",
    "spectral_conv2d", "spectral_conv2d_backward", "deeponet", "deeponet_backward",
]

# The neural-operator bindings (the GPU image and its CPU identical image), connected once, at this module's
# import, never on a call. Every public function below is ONE native call of the door,
# `x_neuralops_call(op, args, context)` (bindings/neuralops_door.mojo): it reads the arguments, admits the arrays
# and the device, builds the program and runs it.
_no_bridge.connect_bindings("_mojolearn_x_neuralops")
_CONTEXT = _no_bridge.shared_context()


def _connect():
    # glue: the door of the selected tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_neuralops"][_no_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.neuralops needs the compiled _mojolearn_x_neuralops binding: " + reason)
        return unavailable
    return record[0].x_neuralops_call


_DOOR = _connect()

# The operation codes of the door (bindings/neuralops_door.mojo NOP_*).
_GCN = 1
_GCN_BACKWARD = 2
_SAGE = 3
_SAGE_BACKWARD = 4
_GAT = 5
_GAT_BACKWARD = 6
_GIN = 7
_GIN_BACKWARD = 8
_MPNN = 9
_MPNN_BACKWARD = 10
_SPECTRAL = 11
_SPECTRAL_BACKWARD = 12
_DEEPONET = 13
_DEEPONET_BACKWARD = 14
_SPECTRAL2D = 15
_SPECTRAL2D_BACKWARD = 16


def gcn_conv(x, edge_index, weight, bias=None, *, edge_weight=None, improved=False, add_self_loops=True,
             normalize=True, device=None):
    """The graph convolution of Kipf and Welling, as PyTorch Geometric's ``GCNConv``.

    ``out = D^-1/2 (A + I) D^-1/2 (x @ weight.T) + bias``, the degree ``D`` summed over each target's incoming edge
    weights. With `normalize` (and `add_self_loops`), self loops are added to the nodes that have none (weight 1,
    or 2 when `improved`) and a node's existing self loop keeps its weight; without `normalize` the edge weights
    are used as given, as in PyTorch Geometric.

    Parameters
    ----------
    x : array of shape (nodes, in_channels)
        The node features.
    edge_index : int array of shape (2, edges)
        Row 0 the source node of each edge, row 1 its target.
    weight : array of shape (out_channels, in_channels)
        ``lin.weight``.
    bias : array of shape (out_channels,) or None
        ``bias``.
    edge_weight : array of shape (edges,) or None
        One weight per edge (1 when None).
    improved : bool, default False
        Self loops of weight 2.
    add_self_loops : bool, default True
        Add the self loops (when normalizing).
    normalize : bool, default True
        Apply the symmetric normalisation; without it the edge weights are used as they are.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array of shape (nodes, out_channels)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> y = neuralops.gcn_conv(x, np.array([[0, 1], [1, 2]]), np.ones((2, 3), np.float32))
    """
    return _DOOR(_GCN, (x, edge_index, weight, bias, edge_weight, improved, add_self_loops, normalize, device),
                 _CONTEXT)


def gcn_conv_backward(grad_out, x, edge_index, weight, *, bias=True, edge_weight=None, improved=False,
                      add_self_loops=True, normalize=True, device=None):
    """The gradients of :func:`gcn_conv`.

    Parameters
    ----------
    grad_out : array of shape (nodes, out_channels)
        The gradient of the loss with respect to the layer's output.
    x, edge_index, weight, edge_weight, improved, add_self_loops, normalize, device
        As for :func:`gcn_conv`.
    bias : bool, default True
        Whether the layer has a bias (its gradient is returned).

    Returns
    -------
    grad_x : mojolearn.Array of shape (nodes, in_channels)
    grad_weight : mojolearn.Array of shape (out_channels, in_channels)
    grad_bias : mojolearn.Array of shape (out_channels,), or None without a bias

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> ei = np.array([[0, 1], [1, 2]])
    >>> gx, gw, gb = neuralops.gcn_conv_backward(np.ones((3, 2), np.float32), x, ei, np.ones((2, 3), np.float32))
    """
    return _DOOR(_GCN_BACKWARD, (grad_out, x, edge_index, weight, bias, edge_weight, improved, add_self_loops,
                                 normalize, device), _CONTEXT)


def sage_conv(x, edge_index, lin_l_weight, lin_l_bias, lin_r_weight, *, device=None):
    """GraphSAGE with mean aggregation, as PyTorch Geometric's ``SAGEConv`` (``aggr="mean"``, ``root_weight=True``).

    ``out = mean_{j -> i} x_j @ lin_l_weight.T + lin_l_bias + x_i @ lin_r_weight.T``; a node with no incoming edge
    aggregates zeros.

    Parameters
    ----------
    x : array of shape (nodes, in_channels)
    edge_index : int array of shape (2, edges)
    lin_l_weight : array of shape (out_channels, in_channels)
        ``lin_l.weight``.
    lin_l_bias : array of shape (out_channels,) or None
        ``lin_l.bias``.
    lin_r_weight : array of shape (out_channels, in_channels)
        ``lin_r.weight``.
    device : {None, "gpu", "cpu"}, default None

    Returns
    -------
    mojolearn.Array of shape (nodes, out_channels)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> w = np.ones((2, 3), np.float32)
    >>> y = neuralops.sage_conv(x, np.array([[0, 1], [1, 2]]), w, None, w)
    """
    return _DOOR(_SAGE, (x, edge_index, lin_l_weight, lin_l_bias, lin_r_weight, device), _CONTEXT)


def sage_conv_backward(grad_out, x, edge_index, lin_l_weight, lin_r_weight, *, bias=True, device=None):
    """The gradients of :func:`sage_conv`.

    Returns
    -------
    grad_x : mojolearn.Array of shape (nodes, in_channels)
    grad_lin_l_weight : mojolearn.Array of shape (out_channels, in_channels)
    grad_lin_l_bias : mojolearn.Array of shape (out_channels,), or None when `bias` is False
    grad_lin_r_weight : mojolearn.Array of shape (out_channels, in_channels)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> w = np.ones((2, 3), np.float32)
    >>> grads = neuralops.sage_conv_backward(np.ones((3, 2), np.float32), x, np.array([[0, 1], [1, 2]]), w, w)
    """
    return _DOOR(_SAGE_BACKWARD, (grad_out, x, edge_index, lin_l_weight, lin_r_weight, bias, device), _CONTEXT)


def gat_conv(x, edge_index, weight, att_src, att_dst, bias=None, *, heads=1, concat=True, negative_slope=0.2,
             add_self_loops=True, device=None):
    """Graph attention, as PyTorch Geometric's ``GATConv`` (no dropout).

    Each head projects the nodes, scores every edge with ``leaky_relu(a_src . z_j + a_dst . z_i)``, normalises the
    scores over each target's incoming edges with a softmax and sums the projected sources with those weights. The
    heads are concatenated, or averaged when `concat` is False. Existing self loops are removed and one is added
    to every node when `add_self_loops`.

    Parameters
    ----------
    x : array of shape (nodes, in_channels)
    edge_index : int array of shape (2, edges)
    weight : array of shape (heads * out_channels, in_channels)
        ``lin.weight``.
    att_src, att_dst : arrays of heads * out_channels entries
        ``att_src`` and ``att_dst`` (shape ``(1, heads, out_channels)`` in PyTorch Geometric).
    bias : array or None
        ``bias``: heads * out_channels entries, or out_channels when `concat` is False.
    heads : int, default 1
    concat : bool, default True
    negative_slope : float, default 0.2
        The leaky ReLU's slope, >= 0.
    add_self_loops : bool, default True
    device : {None, "gpu", "cpu"}, default None

    Returns
    -------
    mojolearn.Array of shape (nodes, heads * out_channels), or (nodes, out_channels) when `concat` is False

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> w = np.ones((4, 3), np.float32)
    >>> a = np.ones(4, np.float32)
    >>> y = neuralops.gat_conv(x, np.array([[0, 1], [1, 2]]), w, a, a, heads=2)
    """
    return _DOOR(_GAT, (x, edge_index, weight, att_src, att_dst, bias, heads, concat, negative_slope,
                        add_self_loops, device), _CONTEXT)


def gat_conv_backward(grad_out, x, edge_index, weight, att_src, att_dst, *, bias=True, heads=1, concat=True,
                      negative_slope=0.2, add_self_loops=True, device=None):
    """The gradients of :func:`gat_conv`.

    Returns
    -------
    grad_x : mojolearn.Array of shape (nodes, in_channels)
    grad_weight : mojolearn.Array of shape (heads * out_channels, in_channels)
    grad_att_src, grad_att_dst : mojolearn.Array of shape (1, heads, out_channels)
    grad_bias : mojolearn.Array, or None when `bias` is False

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> w = np.ones((2, 3), np.float32)
    >>> a = np.ones(2, np.float32)
    >>> grads = neuralops.gat_conv_backward(np.ones((3, 2), np.float32), x, np.array([[0, 1], [1, 2]]), w, a, a)
    """
    return _DOOR(_GAT_BACKWARD, (grad_out, x, edge_index, weight, att_src, att_dst, bias, heads, concat,
                                 negative_slope, add_self_loops, device), _CONTEXT)


def gin_conv(x, edge_index, weight1, bias1, weight2, bias2, *, eps=0.0, device=None):
    """The graph isomorphism network layer, as PyTorch Geometric's ``GINConv`` with
    ``nn = Sequential(Linear, ReLU, Linear)``.

    ``out = nn((1 + eps) x_i + sum_{j -> i} x_j)``.

    Parameters
    ----------
    x : array of shape (nodes, in_channels)
    edge_index : int array of shape (2, edges)
    weight1 : array of shape (hidden, in_channels)
        ``nn.0.weight``.
    bias1 : array of shape (hidden,)
        ``nn.0.bias``.
    weight2 : array of shape (out_channels, hidden)
        ``nn.2.weight``.
    bias2 : array of shape (out_channels,)
        ``nn.2.bias``.
    eps : float, default 0.0
    device : {None, "gpu", "cpu"}, default None

    Returns
    -------
    mojolearn.Array of shape (nodes, out_channels)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> w1, b1 = np.ones((4, 3), np.float32), np.zeros(4, np.float32)
    >>> w2, b2 = np.ones((2, 4), np.float32), np.zeros(2, np.float32)
    >>> y = neuralops.gin_conv(x, np.array([[0, 1], [1, 2]]), w1, b1, w2, b2)
    """
    return _DOOR(_GIN, (x, edge_index, weight1, bias1, weight2, bias2, eps, device), _CONTEXT)


def gin_conv_backward(grad_out, x, edge_index, weight1, bias1, weight2, *, eps=0.0, device=None):
    """The gradients of :func:`gin_conv`.

    Returns
    -------
    grad_x : mojolearn.Array of shape (nodes, in_channels)
    grad_weight1 : mojolearn.Array of shape (hidden, in_channels)
    grad_bias1 : mojolearn.Array of shape (hidden,)
    grad_weight2 : mojolearn.Array of shape (out_channels, hidden)
    grad_bias2 : mojolearn.Array of shape (out_channels,)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.eye(3, dtype=np.float32)
    >>> w1, b1 = np.ones((4, 3), np.float32), np.zeros(4, np.float32)
    >>> w2 = np.ones((2, 4), np.float32)
    >>> grads = neuralops.gin_conv_backward(np.ones((3, 2), np.float32), x, np.array([[0, 1], [1, 2]]), w1, b1, w2)
    """
    return _DOOR(_GIN_BACKWARD, (grad_out, x, edge_index, weight1, bias1, weight2, eps, device), _CONTEXT)


def mpnn(graph, params, *, steps=3, processing_steps=3, aggr="mean", device=None):
    """The message-passing neural network of Gilmer et al. over molecular graphs, as PyTorch Geometric's QM9
    example (``NNConv`` + ``GRU`` + ``Set2Set``): one prediction per molecule.

    Each atom starts from 16 features (the one-hot element among H, B, C, N, O, F, Si, P, S, Cl, Se, Br and I, the
    aromatic flag, the formal charge and the hydrogen count) and each bond from 4 (single, double, triple,
    aromatic); every bond carries a message in both directions. ``h = relu(lin0(x))``; each of the `steps` rounds
    runs the edge network ``m = relu(NNConv(h))`` (each bond's (hidden, hidden) matrix is ``conv.nn`` of its
    features; messages are aggregated by `aggr`, then the root term and the bias are added) and the GRU update
    ``h = GRU(m, h)``; Set2Set pools each molecule's atoms over `processing_steps` attention steps into a vector of
    width 2 hidden; then ``lin2(relu(lin1(.)))``.

    Parameters
    ----------
    graph : record
        The molecular graph record of :func:`mojolearn.chem.read_smiles`.
    params : dict of str to array
        The network's arrays by their PyTorch state_dict names (H the hidden width, O the outputs):
        ``lin0.weight`` (H, 16), ``lin0.bias`` (H), ``conv.nn.weight`` (H * H, 4), ``conv.nn.bias`` (H * H),
        ``conv.lin.weight`` (H, H), ``conv.bias`` (H), ``gru.weight_ih_l0`` (3 H, H), ``gru.weight_hh_l0``
        (3 H, H), ``gru.bias_ih_l0`` (3 H), ``gru.bias_hh_l0`` (3 H), ``set2set.lstm.weight_ih_l0`` (4 H, 2 H),
        ``set2set.lstm.weight_hh_l0`` (4 H, H), ``set2set.lstm.bias_ih_l0`` (4 H), ``set2set.lstm.bias_hh_l0``
        (4 H), ``lin1.weight`` (H, 2 H), ``lin1.bias`` (H), ``lin2.weight`` (O, H), ``lin2.bias`` (O).
    steps : int, default 3
        The message-passing rounds (the weights are shared between rounds).
    processing_steps : int, default 3
        Set2Set's attention steps.
    aggr : {"mean", "add"}, default "mean"
        How the edge network's messages into an atom are combined.
    device : {None, "gpu", "cpu"}, default None

    Returns
    -------
    mojolearn.Array of shape (molecules, O)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import chem, neuralops
    >>> g = chem.read_smiles(["CCO", "c1ccccc1"])
    >>> h = 4
    >>> shapes = {"lin0.weight": (h, 16), "lin0.bias": (h,), "conv.nn.weight": (h * h, 4),
    ...           "conv.nn.bias": (h * h,), "conv.lin.weight": (h, h), "conv.bias": (h,),
    ...           "gru.weight_ih_l0": (3 * h, h), "gru.weight_hh_l0": (3 * h, h), "gru.bias_ih_l0": (3 * h,),
    ...           "gru.bias_hh_l0": (3 * h,), "set2set.lstm.weight_ih_l0": (4 * h, 2 * h),
    ...           "set2set.lstm.weight_hh_l0": (4 * h, h), "set2set.lstm.bias_ih_l0": (4 * h,),
    ...           "set2set.lstm.bias_hh_l0": (4 * h,), "lin1.weight": (h, 2 * h), "lin1.bias": (h,),
    ...           "lin2.weight": (1, h), "lin2.bias": (1,)}
    >>> params = {k: np.full(s, 0.1, np.float32) for k, s in shapes.items()}
    >>> y = neuralops.mpnn(g, params, steps=2)
    """
    return _DOOR(_MPNN, (graph, params, steps, processing_steps, aggr, device), _CONTEXT)


def mpnn_backward(grad_out, graph, params, *, steps=3, processing_steps=3, aggr="mean", device=None):
    """The gradients of :func:`mpnn` with respect to its parameters.

    Parameters
    ----------
    grad_out : array of shape (molecules, out_features)
        The gradient of the loss with respect to the predictions.
    graph, params, steps, processing_steps, aggr, device
        As for :func:`mpnn`.

    Returns
    -------
    dict of str to mojolearn.Array
        One gradient per parameter, under the parameter's name.

    Examples
    --------
    >>> # with g and params as in the example of mpnn
    >>> grads = neuralops.mpnn_backward(np.ones((2, 1), np.float32), g, params, steps=2)  # doctest: +SKIP
    """
    return _DOOR(_MPNN_BACKWARD, (grad_out, graph, params, steps, processing_steps, aggr, device), _CONTEXT)


def spectral_conv1d(x, weight, *, device=None):
    """The Fourier neural operator's spectral convolution in one dimension, as neuraloperator's ``SpectralConv``.

    The discrete Fourier transform of each input channel is truncated to its lowest ``modes`` frequencies, each kept
    frequency is mixed across channels by a learned complex matrix, and the inverse transform gives the output:
    ``y = irfft(sum_i rfft(x)[:, i, k] * weight[i, :, k])`` for ``k < modes``.

    Parameters
    ----------
    x : array of shape (batch, in_channels, points)
    weight : array of shape (in_channels, out_channels, modes, 2)
        The complex weight as (real, imaginary) pairs (``torch.view_as_real`` of the module's weight);
        ``modes <= points // 2``.
    device : {None, "gpu", "cpu"}, default None

    Returns
    -------
    mojolearn.Array of shape (batch, out_channels, points)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.random.default_rng(0).standard_normal((2, 3, 16)).astype(np.float32)
    >>> w = np.zeros((3, 4, 5, 2), np.float32)
    >>> y = neuralops.spectral_conv1d(x, w)
    """
    return _DOOR(_SPECTRAL, (x, weight, device), _CONTEXT)


def spectral_conv1d_backward(grad_out, x, weight, *, device=None):
    """The gradients of :func:`spectral_conv1d`.

    Returns
    -------
    grad_x : mojolearn.Array of shape (batch, in_channels, points)
    grad_weight : mojolearn.Array of shape (in_channels, out_channels, modes, 2)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.ones((1, 2, 8), np.float32)
    >>> w = np.zeros((2, 3, 4, 2), np.float32)
    >>> gx, gw = neuralops.spectral_conv1d_backward(np.ones((1, 3, 8), np.float32), x, w)
    """
    return _DOOR(_SPECTRAL_BACKWARD, (grad_out, x, weight, device), _CONTEXT)


def spectral_conv2d(x, weight, *, device=None):
    """The Fourier neural operator's spectral convolution in two dimensions, as neuraloperator's ``SpectralConv``
    with ``n_modes=(modes1, modes2)``.

    ``y = irfft2(sum_i rfft2(x)[:, i, k1, k2] * weight[i, :, r(k1), k2])`` over the kept modes: the frequencies
    ``k1 < modes1`` and the ``modes1`` highest (the negative ones) along the height, ``k2 < modes2`` along the
    width.

    Parameters
    ----------
    x : array of shape (batch, in_channels, height, width)
    weight : array of shape (in_channels, out_channels, 2 * modes1, modes2, 2)
        The complex weight as (real, imaginary) pairs; rows ``0 .. modes1 - 1`` are the low frequencies along the
        height, rows ``modes1 ..`` the negative ones (FNO2d's ``weights1`` and ``weights2`` stacked);
        ``2 * modes1 <= height`` and ``modes2 <= width // 2``.
    device : {None, "gpu", "cpu"}, default None

    Returns
    -------
    mojolearn.Array of shape (batch, out_channels, height, width)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.ones((1, 2, 8, 8), np.float32)
    >>> w = np.zeros((2, 3, 4, 3, 2), np.float32)
    >>> y = neuralops.spectral_conv2d(x, w)
    """
    return _DOOR(_SPECTRAL2D, (x, weight, device), _CONTEXT)


def spectral_conv2d_backward(grad_out, x, weight, *, device=None):
    """The gradients of :func:`spectral_conv2d`.

    Returns
    -------
    grad_x : mojolearn.Array of shape (batch, in_channels, height, width)
    grad_weight : mojolearn.Array of shape (in_channels, out_channels, 2 * modes1, modes2, 2)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> x = np.ones((1, 2, 8, 8), np.float32)
    >>> w = np.zeros((2, 3, 4, 3, 2), np.float32)
    >>> gx, gw = neuralops.spectral_conv2d_backward(np.ones((1, 3, 8, 8), np.float32), x, w)
    """
    return _DOOR(_SPECTRAL2D_BACKWARD, (grad_out, x, weight, device), _CONTEXT)


def deeponet(u, y, branch_weights, branch_biases, trunk_weights, trunk_biases, bias=0.0, *, activation="relu",
             device=None):
    """DeepONet, the deep operator network of Lu et al., as DeepXDE's unstacked ``DeepONet``.

    The branch net reads the input function at its sensors, the trunk net reads the query coordinates, and the
    output is their dot product plus a scalar bias: ``G(u)(y) = sum_k branch(u)_k trunk(y)_k + bias``. The branch
    net's hidden layers and every trunk layer apply `activation`; the branch net's last layer is linear.

    Parameters
    ----------
    u : array of shape (batch, sensors)
        The input functions at the sensors.
    y : array of shape (points, dims)
        The query coordinates.
    branch_weights, trunk_weights : list of arrays of shape (out_features, in_features)
        Each net's layer weights in order (``linears.<l>.weight``).
    branch_biases, trunk_biases : list of arrays of shape (out_features,)
    bias : float, default 0.0
        The output bias ``b``.
    activation : {"relu", "tanh"}, default "relu"
    device : {None, "gpu", "cpu"}, default None

    Returns
    -------
    mojolearn.Array of shape (batch, points)

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> u = np.ones((2, 5), np.float32)
    >>> y = np.linspace(0, 1, 7, dtype=np.float32).reshape(7, 1)
    >>> bw = [np.full((4, 5), 0.1, np.float32)]
    >>> tw = [np.full((4, 1), 0.1, np.float32)]
    >>> out = neuralops.deeponet(u, y, bw, [np.zeros(4, np.float32)], tw, [np.zeros(4, np.float32)])
    """
    return _DOOR(_DEEPONET, (u, y, branch_weights, branch_biases, trunk_weights, trunk_biases, bias, activation,
                             device), _CONTEXT)


def deeponet_backward(grad_out, u, y, branch_weights, branch_biases, trunk_weights, trunk_biases, bias=0.0, *,
                      activation="relu", device=None):
    """The gradients of :func:`deeponet` with respect to its parameters.

    Returns
    -------
    grad_branch_weights, grad_branch_biases, grad_trunk_weights, grad_trunk_biases : lists of mojolearn.Array
        One gradient per layer, in layer order.
    grad_bias : float

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import neuralops
    >>> u = np.ones((2, 5), np.float32)
    >>> y = np.linspace(0, 1, 7, dtype=np.float32).reshape(7, 1)
    >>> bw, bb = [np.full((4, 5), 0.1, np.float32)], [np.zeros(4, np.float32)]
    >>> tw, tb = [np.full((4, 1), 0.1, np.float32)], [np.zeros(4, np.float32)]
    >>> grads = neuralops.deeponet_backward(np.ones((2, 7), np.float32), u, y, bw, bb, tw, tb)
    """
    return _DOOR(_DEEPONET_BACKWARD, (grad_out, u, y, branch_weights, branch_biases, trunk_weights, trunk_biases,
                                      bias, activation, device), _CONTEXT)
