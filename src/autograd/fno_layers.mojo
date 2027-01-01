# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LAYERS OF A FOURIER NEURAL OPERATOR (audit lane S7a, 2027-01-01; Li et al., Fourier Neural Operator for Parametric Partial
Differential Equations, 2021), said once for its two users: `nn.FNO`, a Sequential (autograd/sequential_describe.mojo `seq_fno`), and
`neuralops.PINO`, a graph of a Session (autograd/pino_fit.mojo). A LEAF: no import.

  the lifting      P, a pointwise map to the hidden channels, through more of them with a GELU between where that is asked
  each block       h = g(K v + S v), K the spectral convolution, S the skip, g a GELU in every block but the last
                   with a channel MLP, v' = g(M h + T v), M two pointwise maps with a GELU between, T its skip, of the block's own input;
                   without one v' = h
  the projection   Q, as the lifting, to the output channels

A SKIP is 'linear', a pointwise map with a bias, 'identity', or 'soft-gating', one weight a channel.

THE ORDER OF THE WEIGHTS is the order of the layers, each its weight and then its bias, so the weights of one user are the other's.

CARE: once a construction or a graph; the loops are over blocks. State: none. Unsafe memory operations: none."""

#: what a layer is
comptime FNO_MAP = 0       # a pointwise linear map with a bias, `inputs` channels to `outputs`
comptime FNO_GATE = 1      # one weight a channel, no bias
comptime FNO_SPECTRAL = 2  # the spectral convolution, `inputs` channels to `outputs`
comptime FNO_GELU = 3
comptime FNO_FROM = 4      # go on from what layer `source` answered
comptime FNO_ADD = 5       # add what layer `source` answered

#: the skips
comptime FNO_SKIP_LINEAR = 0
comptime FNO_SKIP_IDENTITY = 1
comptime FNO_SKIP_GATE = 2


struct FnoLayer(Copyable, Movable):
    """One layer of the list."""
    var kind: Int
    var inputs: Int
    var outputs: Int
    var source: Int

    def __init__(out self, kind: Int, inputs: Int, outputs: Int, source: Int = 0):
        self.kind = kind
        self.inputs = inputs
        self.outputs = outputs
        self.source = source


def _mapped(mut layers: List[FnoLayer], inputs: Int, middle: Int, outputs: Int):
    """A pointwise map, through `middle` channels with a GELU between them where that is not 0."""
    if middle > 0:
        layers.append(FnoLayer(FNO_MAP, inputs, middle))
        layers.append(FnoLayer(FNO_GELU, middle, middle))
        layers.append(FnoLayer(FNO_MAP, middle, outputs))
        return
    layers.append(FnoLayer(FNO_MAP, inputs, outputs))


def _skipped(mut layers: List[FnoLayer], hidden: Int, skip: Int, entry: Int):
    """What the last layer answered plus the skip of what layer `entry` did."""
    if skip == FNO_SKIP_IDENTITY:
        layers.append(FnoLayer(FNO_ADD, hidden, hidden, entry))
        return
    var main = len(layers) - 1
    layers.append(FnoLayer(FNO_FROM, hidden, hidden, entry))
    layers.append(FnoLayer(FNO_GATE if skip == FNO_SKIP_GATE else FNO_MAP, hidden, hidden))
    layers.append(FnoLayer(FNO_ADD, hidden, hidden, main))


def fno_layers(
    in_channels: Int, out_channels: Int, hidden: Int, blocks: Int, lifting: Int, projection: Int, mlp: Int, fno_skip: Int, mlp_skip: Int,
) -> List[FnoLayer]:
    """The layers in order. `lifting`, `projection`: the channels between their two maps (0: one map); `mlp`: the channel MLP's (0: no
    channel MLP)."""
    var layers = List[FnoLayer]()
    _mapped(layers, in_channels, lifting, hidden)
    for block in range(blocks):  # driver-loop: over the blocks (model structure, no data)
        var bent = block < blocks - 1
        var entry = len(layers) - 1
        layers.append(FnoLayer(FNO_SPECTRAL, hidden, hidden))
        _skipped(layers, hidden, fno_skip, entry)
        if bent:
            layers.append(FnoLayer(FNO_GELU, hidden, hidden))
        if mlp > 0:
            _mapped(layers, hidden, mlp, hidden)
            _skipped(layers, hidden, mlp_skip, entry)
            if bent:
                layers.append(FnoLayer(FNO_GELU, hidden, hidden))
    _mapped(layers, hidden, projection, out_channels)
    return layers^


def fno_mlp_channels(expansion: Float64, hidden: Int) -> Int:
    """The channel MLP's hidden channels: expansion * hidden to the nearest whole number, a half to the even one; 1 or more."""
    var exact = expansion * Float64(hidden)
    var whole = Int(exact)
    var rest = exact - Float64(whole)
    if rest > 0.5 or (rest == 0.5 and whole % 2 == 1):
        whole += 1
    return max(whole, 1)


def fno_kept(n_modes: Int, last: Bool) -> Int:
    """The modes a spectral layer keeps of ONE sign along an axis for `n_modes` frequencies kept in all: along an axis before the last
    n / 2, the frequencies -n / 2 to n / 2 - 1; along the last, whose negative ones are the conjugates, n // 2 + 1, those of 0 to n // 2."""
    return n_modes // 2 + 1 if last else n_modes // 2
