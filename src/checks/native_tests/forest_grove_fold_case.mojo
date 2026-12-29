# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One forest whose mean says in which order the 32 grove lanes were added (forest_grove_fold_host.mojo and
forest_grove_fold_device.mojo run it).

Five trees, each one leaf of value v = 1 + 2^-23. Tree t is lane t's only tree, so lanes 0 to 4 hold v and the others
0. By hand, in units of 2^-23 (v = 8388609; a float32 number from 2^24 units up is a multiple of 2, from 2^25 up of 4;
a tie goes to the even multiple):
  the 16/8/4/2/1 fold: step 4 adds lane 4 to lane 0: 2v = 16777218, exact. Step 2 adds lane 2 to lane 0: 3v = 25165827,
  a tie between ..826 and ..828, to 25165828 = 2 x 12582914; and lane 3 to lane 1: 2v = 16777218. Step 1 adds lane 1 to
  lane 0: 25165828 + 16777218 = 41943046, a tie between ..044 and ..048, to 41943048 = 4 x 10485762. The mean is
  41943048 / 5 = 8388609.6, to 8388610: v and one unit, 1 + 2^-22.
  a fold in lane order: 2v = 16777218; 3v = 25165828; + v = 33554437, to 33554436; + v = 41943045, to 41943044; the
  mean is 8388608.8, to 8388609: v itself."""
from std.memory import bitcast


struct GroveFoldCase(Movable):
    """The five one-leaf trees as the flat arrays both engines take."""

    var offsets: List[Int32]
    var columns: List[Int32]
    var thresholds: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]

    def __init__(out self, outputs: Int):
        self.offsets = [0, 1, 2, 3, 4, 5]
        self.columns = List[Int32](length=5, fill=Int32(0))
        self.thresholds = List[Float32](length=5, fill=Float32(0.0))
        self.left = List[Int32](length=5, fill=Int32(-1))
        self.leaves = List[Float32](length=5 * outputs, fill=bitcast[DType.float32](UInt32(0x3F800001)))


def grove_fold_judge(y: List[Float32], engine: String) raises:
    """Every output is 1 + 2^-22 (0x3F800002)."""
    for i in range(len(y)):  # small-loop(one or two outputs)
        var bits = bitcast[DType.uint32](y[i])
        if bits != UInt32(0x3F800002):
            raise Error(engine + ": the mean of five trees of 1 + 2^-23 has the bits " + String(bits)
                + ", by hand 1065353218 (1 + 2^-22); 1065353217 is the lanes added in lane order")
