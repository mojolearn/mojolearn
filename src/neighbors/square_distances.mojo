# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE n x n DISTANCES A FIT READS AS A PRECOMPUTED MATRIX, and their owner (lane w1050): `pairwise_distances(X, metric,
**metric_params)` for a metric the estimator has no kernel of its own for, formed ONCE per fit by that function's run
(spatial/seam_pairwise.mojo). On a GPU library they stay on the device in a hand-off slot this value owns
(neighbors/handed_slot.mojo); on a CPU library they are a list.

THE LIFETIME RULE is HandedSlot's: the fit that reads the word names this value again after the stage that reads it has
returned. Imports no device code and no kernel. Cost: one slot or one list, once per fit that names such a metric."""
from core.device_route import DeviceRoute
from core.member_device_io import member_handoff_route
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from neighbors.handed_slot import HandedSlot
from core.pairwise_ask import PairwiseAsk
from spatial.seam_pairwise import seam_pairwise_between, seam_pairwise_rows


struct SquareDistances(Movable):
    """The distances of one fit (module note); empty until `form`."""
    var slot: HandedSlot
    var home: List[Float32]

    def __init__(out self):
        self.slot = HandedSlot()
        self.home = List[Float32]()

    def form(mut self, route: DeviceRoute, x: Int, n: Int, d: Int, ask: PairwiseAsk) raises -> Int:
        """The distances of the n x d float32 rows at `x` (a host address, or on a GPU library a slot's word) to each
        other; the address word a fit reads them at."""
        var word = 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if member_handoff_route(route):
                word = self.slot.make(route, n, n)
        if word == 0:
            self.home = List[Float32](length=max(n * n, 1), fill=Float32(0.0))
            word = Int(self.home.unsafe_ptr())
        seam_pairwise_rows(x, n, d, 0, n, ask, word)
        return word

    def between(mut self, route: DeviceRoute, x: Int, n: Int, d: Int, others: Int, m: Int, ask: PairwiseAsk) raises -> Int:
        """`form`'s distances of the n rows at `x` to the m rows at `others`, n x m words (a predict's; lane w1289d)."""
        var word = 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if member_handoff_route(route):
                word = self.slot.make(route, n, m)
        if word == 0:
            self.home = List[Float32](length=max(n * m, 1), fill=Float32(0.0))
            word = Int(self.home.unsafe_ptr())
        seam_pairwise_between(x, n, d, others, m, ask, word)
        return word
