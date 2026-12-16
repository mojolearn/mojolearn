# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The k-means host RNG (`HostRng`, splitmix64), moved unchanged out of cluster/impl/detail/kmeans.mojo by the audit of
lane untangle2-map (2026-12-09, section I), which imports it back (its importers keep reading it there). A words leaf
of the cluster family (tools/ops/layering.json): no imports, so the nbr stack's k-means++ seeding
(x_ann/kpp_seed_device.mojo, the IVF-PQ / IVF-Flat device seeds) draws the same stream without linking the k-means
fit. Words only; no state beyond the value."""


@fieldwise_init
struct HostRng(Copyable, Movable):
    """A documented LCG, because cuVS's `std::mt19937` is not reproducible here.

    DEVIATION. Their host RNG picks the first k-means++
    centroid (`detail/kmeans.cuh:152-157`) and the per-restart seeds
    (`:885`, `:890`), and
    their device RNG (`raft::random::discrete`) draws the k-means||
    candidates. Neither has a Mojo counterpart that would produce the same
    stream, so matching cuVS draw for draw is impossible and pretending
    otherwise would be worse than saying so.

    What IS preserved is the property that matters for validation: the same
    seed gives the same fit, so a disagreement with scikit-learn is an
    algorithm disagreement and not a coin flip. Cross-implementation
    comparison has to be over several seeds, which is what
    `tools/oracle/cluster_kmeans_inertia_sklearn.py` does.
    """

    var state: UInt64

    def next_u64(mut self) -> UInt64:
        # splitmix64, chosen because it is short enough to audit here.
        self.state += 0x9E3779B97F4A7C15
        var z = self.state
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    def next_index(mut self, n: Int) -> Int:
        return Int(self.next_u64() % UInt64(n))

    def next_unit(mut self) -> Float64:
        return Float64(self.next_u64() >> 11) * (1.0 / 9007199254740992.0)
