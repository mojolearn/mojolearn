# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The recurrent network's shape (`Net`), moved UNCHANGED out of sequence/recurrent.mojo (which imports it back) by
sub-lane split-stack-nn (round 3 untangle, 2026-12-08): the recurrent estimators' admission (sequence/xseq_neural_run.mojo
`net_of`: parameter counts and layout, once per fit or predict call) reads it without compiling the recurrent kernels.
A LEAF: the struct and its index arithmetic (inlined into every caller, the kernels' too)."""
from sequence.ops import gates_of


struct Net(ImplicitlyCopyable, Movable):
    """The recurrent network's shape and its flat parameter layout, PyTorch's
    order: per layer, per direction (lane rnn-parity: `dirs` 2 is
    `bidirectional=True`, the reverse direction's block after the forward
    one, torch's `_reverse` names), weight_ih, weight_hh, bias_ih, bias_hh;
    then the head [O, dirs H] and its bias. Layer l > 0 reads the previous
    layer's dirs H features (the directions concatenated, forward first)."""

    var cell: Int
    var D: Int
    var H: Int
    var L: Int
    var O: Int
    var dirs: Int

    def __init__(out self, cell: Int, D: Int, H: Int, L: Int, O: Int):
        self.cell = cell
        self.D = D
        self.H = H
        self.L = L
        self.O = O
        self.dirs = 1

    def __init__(out self, cell: Int, D: Int, H: Int, L: Int, O: Int, dirs: Int):
        self.cell = cell
        self.D = D
        self.H = H
        self.L = L
        self.O = O
        self.dirs = dirs

    def G(self) -> Int:
        return gates_of(self.cell)

    def din(self, l: Int) -> Int:
        return self.D if l == 0 else self.dirs * self.H

    def layer_size(self, l: Int) -> Int:
        """One direction's block of layer l."""
        var gh = self.G() * self.H
        return gh * self.din(l) + gh * self.H + 2 * gh

    def w_ih(self, l: Int, d: Int = 0) -> Int:
        var off = 0
        for k in range(l):
            off += self.dirs * self.layer_size(k)
        if d != 0:
            off += self.layer_size(l)
        return off

    def w_hh(self, l: Int, d: Int = 0) -> Int:
        return self.w_ih(l, d) + self.G() * self.H * self.din(l)

    def b_ih(self, l: Int, d: Int = 0) -> Int:
        return self.w_hh(l, d) + self.G() * self.H * self.H

    def b_hh(self, l: Int, d: Int = 0) -> Int:
        return self.b_ih(l, d) + self.G() * self.H

    def slots(self) -> Int:
        """Layer-direction blocks (the Work's buffer slots), l dirs + d."""
        return self.L * self.dirs

    def head_in(self) -> Int:
        """The head's input width: the top layer's directions concatenated."""
        return self.dirs * self.H

    def head(self) -> Int:
        return self.w_ih(self.L)

    def n_params(self) -> Int:
        return self.head() + self.O * self.head_in() + self.O

    def tensor_offsets(self) -> List[Int]:
        """Where each parameter tensor of the flat vector starts, then its end: PyTorch's tensors in PyTorch's order
        (weight_ih, weight_hh, bias_ih, bias_hh a layer and direction; the head's weight and bias). Once a fit."""
        var offs = List[Int](capacity=4 * self.slots() + 3)
        for l in range(self.L):  # driver-loop: over recurrent layers
            for d in range(self.dirs):  # driver-loop: over directions
                offs.append(self.w_ih(l, d))
                offs.append(self.w_hh(l, d))
                offs.append(self.b_ih(l, d))
                offs.append(self.b_hh(l, d))
        offs.append(self.head())
        offs.append(self.head() + self.O * self.head_in())
        offs.append(self.n_params())
        return offs^
