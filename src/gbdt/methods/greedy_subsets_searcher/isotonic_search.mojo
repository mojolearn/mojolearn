# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The buffers one tree's search takes from a fit with monotone constraints on
SYMMETRIC trees (lane w1089d, 2026-12-28): handle copies of the fit's
`TIsotonicWorkspace` (`isotonic_device.mojo`, which says what each holds),
handed to `greedy_search_helper.run_tree_layout_traced`'s `monotone`
instantiation. A file of its own so that the searcher imports no estimator
module. No kernel, no launch."""
from max.gpu.host import DeviceBuffer


struct IsotonicSearchBuffers(Movable):
    """One tree's handles (the same device memory as the fit's workspace)."""

    #: the sign of every histogram cell's column, staged for the tree's layout
    var d_cell_sign: DeviceBuffer[DType.int32]
    #: the level's linear order, written by the level's order launch
    var d_order: DeviceBuffer[DType.uint32]
    #: `[0]`: the length of a subtree's line at the level
    var d_meta: DeviceBuffer[DType.uint32]
    #: the score threads' pools
    var d_stack: DeviceBuffer[DType.float32]
    #: the blocks of the score launch and the pools a thread holds
    var score_blocks: Int
    var stack_pools: Int

    def __init__(
        out self,
        var d_cell_sign: DeviceBuffer[DType.int32],
        var d_order: DeviceBuffer[DType.uint32],
        var d_meta: DeviceBuffer[DType.uint32],
        var d_stack: DeviceBuffer[DType.float32],
        score_blocks: Int,
        stack_pools: Int,
    ):
        self.d_cell_sign = d_cell_sign^
        self.d_order = d_order^
        self.d_meta = d_meta^
        self.d_stack = d_stack^
        self.score_blocks = score_blocks
        self.stack_pools = stack_pools
