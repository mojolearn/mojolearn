# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE INTERFACE FILE between the random survival forest and the forest builder (lane nf-portfolio-rsf,
2026-12-01). The device builder (ensemble/decisiontree/batched_levelalgo/builder.mojo `Builder[O: ObjectiveLike]`,
driven by ensemble/randomforest.mojo `fit_forest[O]`) takes its split rule as a type parameter; `RsfObjective` is that
type for survival: the classification objective over the time-slot codes (survx/rsf_body.mojo "THE ENCODING") for
everything (the histogram, the bins, the leaf vector, purity), with its gain replaced by the log-rank statistic
(`rsf_lr_step` / `rsf_lr_value`, the same body the host builder's log-rank branch calls). No second builder, no copy
of the tree growth: the builder, its level-wise histograms, its quantile thresholds, its bootstrap streams and its
pinned split order are the random forest's, unchanged.

The candidate loop below is the classification objective's `GainStrided` (ensemble/.../objectives.mojo), the same
bins, the same `count_left`, the same min_samples_leaf and min_impurity_decrease tests in the same order, and the
same `Split.update_bin`; only the statistic differs. The host builder's branch (survx/registration/
rf_oracle_logrank.patch) makes the same tests around `rsf_host_logrank_gain`.
"""
from max.gpu import block_dim, thread_idx
from max.gpu.memory import AddressSpace
from ensemble.decisiontree.batched_levelalgo.bins import BinScales, ClassificationBin
from ensemble.decisiontree.batched_levelalgo.dataset import DatasetView
from ensemble.decisiontree.batched_levelalgo.split import Split, count_left
from ensemble.decisiontree.batched_levelalgo.objectives import ObjectiveLike, ClassificationObjectiveFunction
from ensemble.rsf_body import RsfLogRank, rsf_lr_step, rsf_lr_value

comptime _RsfCls = ClassificationObjectiveFunction[DType.float32, DType.int32, ClassificationBin]


struct RsfObjective(ObjectiveLike):
    """The log-rank split rule over the classification histogram of the time-slot codes."""

    comptime DataT = DType.float32
    comptime LabelT = DType.int32
    comptime BinT = ClassificationBin
    # `ObjectiveLike.labels_are_planes` (lane trees-multioutput): a time-slot code is its class plane.
    comptime labels_are_planes = True
    # `ObjectiveLike.leaf_reads_self` (lane trees-multi2): the static leaf.
    comptime leaf_reads_self = False

    var inner: _RsfCls

    @always_inline
    def __init__(
        out self,
        nclasses: Int32,
        min_samples_leaf: Int32,
        criterion: Int32,
        min_impurity_decrease: Scalar[Self.DataT],
        scales: BinScales,
    ):
        """The classification objective's state; `criterion` is not read (the statistic is always log-rank)."""
        self.inner = _RsfCls(nclasses, min_samples_leaf, criterion, min_impurity_decrease, scales)

    @always_inline
    def NumClasses(self) -> Int32:
        return self.inner.NumClasses()

    @always_inline
    def SetMinWeightLeaf(mut self, min_weight_leaf: Float32):
        self.inner.SetMinWeightLeaf(min_weight_leaf)

    @always_inline
    def SetLabelCodes(mut self, codes_addr: Int):
        """`ObjectiveLike.SetLabelCodes`: a time-slot code is its class plane; nothing to bind."""
        pass

    @always_inline
    def PureNodeIsTerminal(self) -> Bool:
        """A node whose rows share one code has a zero log-rank variance at every threshold (F2): no split."""
        return self.inner.PureNodeIsTerminal()

    @always_inline
    def Scales(self) -> BinScales:
        return self.inner.Scales()

    @always_inline
    def IncrementHistogram[
        ho: MutOrigin, aspace: AddressSpace, //
    ](
        self,
        histogram: MutPointer[Self.BinT, ho, address_space=aspace],
        n_bins: Int32,
        bin: Int32,
        label: Scalar[Self.LabelT],
        dataset: DatasetView[Self.DataT, Self.LabelT],
        row: Int32,
    ):
        self.inner.IncrementHistogram(histogram, n_bins, bin, label, dataset, row)

    @always_inline
    def Gain[
        ho: MutOrigin, aspace: AddressSpace, qo: MutOrigin, qs: AddressSpace, //
    ](
        self,
        shist: MutPointer[Self.BinT, ho, address_space=aspace],
        squantiles: MutPointer[Scalar[Self.DataT], qo, address_space=qs],
        col: Int32,
        len: Int64,
        n_bins: Int32,
    ) -> Split[Self.DataT]:
        return self.GainStrided(
            shist, squantiles, col, len, n_bins, Int32(Int(thread_idx.x)), Int32(Int(block_dim.x))
        )

    @always_inline
    def GainStrided[
        ho: MutOrigin, aspace: AddressSpace, qo: MutOrigin, qs: AddressSpace, //
    ](
        self,
        shist: MutPointer[Self.BinT, ho, address_space=aspace],
        squantiles: MutPointer[Scalar[Self.DataT], qo, address_space=qs],
        col: Int32,
        len: Int64,
        n_bins: Int32,
        first: Int32,
        step: Int32,
    ) -> Split[Self.DataT]:
        """The classification `GainStrided` with the log-rank statistic (survx/rsf_body.mojo F1 to F3)."""
        var sp = Split[Self.DataT]()
        var nb = Int(n_bins)
        var slots = Int(self.inner.nclasses) // 2
        var msl = Int64(Int(self.inner.min_samples_leaf))
        var i = first
        while i < n_bins:
            var nLeft = count_left(shist, i, n_bins, self.inner.nclasses)
            var nRight = len - nLeft
            if nLeft >= msl and nRight >= msl:
                var a = RsfLogRank()
                var s = slots - 1
                while s >= 0:  # small-loop(over the time slots of one candidate split, last first: F1)
                    var c0 = (2 * s) * nb
                    var c1 = (2 * s + 1) * nb
                    rsf_lr_step(
                        a,
                        s,
                        Int(shist[unsafe_offset = c0 + Int(i)].Count()),
                        Int(shist[unsafe_offset = c1 + Int(i)].Count()),
                        Int(shist[unsafe_offset = c0 + nb - 1].Count()),
                        Int(shist[unsafe_offset = c1 + nb - 1].Count()),
                    )
                    s -= 1
                var gain = rsf_lr_value(a)
                if gain > self.inner.min_impurity_decrease:
                    _ = sp.update_bin(squantiles[unsafe_offset = Int(i)], col, gain, nLeft, i)
            i += step
        return sp

    # `ObjectiveLike.monotonic_ok` (lane w652): the survival forest takes no monotonic_cst; the two methods below are
    # never instantiated (`fit_forest_prepared` selects the constrained body under `comptime if O.monotonic_ok` only)
    comptime monotonic_ok = False

    @always_inline
    def MonoChildValues[
        ho: MutOrigin, aspace: AddressSpace, //
    ](
        self,
        hist: MutPointer[Self.BinT, ho, address_space=aspace],
        i: Int32,
        n_bins: Int32,
    ) -> SIMD[DType.float32, 2]:
        """`ObjectiveLike.MonoChildValues`: not served (`monotonic_ok` False; never instantiated)."""
        return SIMD[DType.float32, 2](0.0, 0.0)

    @always_inline
    def GainStridedMono[
        ho: MutOrigin, aspace: AddressSpace, qo: MutOrigin, qs: AddressSpace, //
    ](
        self,
        shist: MutPointer[Self.BinT, ho, address_space=aspace],
        squantiles: MutPointer[Scalar[Self.DataT], qo, address_space=qs],
        col: Int32,
        len: Int64,
        n_bins: Int32,
        first: Int32,
        step: Int32,
        cst: Int32,
        lower: Float32,
        upper: Float32,
    ) -> Split[Self.DataT]:
        """`ObjectiveLike.GainStridedMono`: not served (`monotonic_ok` False; never instantiated): no candidate."""
        return Split[Self.DataT]()

    @staticmethod
    @always_inline
    def SetLeafVector[
        ho: MutOrigin, aspace: AddressSpace, oo: MutOrigin, os: AddressSpace, //
    ](
        shist: MutPointer[Self.BinT, ho, address_space=aspace],
        nclasses: Int32,
        out_ptr: MutPointer[Scalar[Self.DataT], oo, address_space=os],
        scales: BinScales,
    ):
        """The classification leaf (the class shares); the curves follow from them (survx/rsf_body.mojo F4)."""
        _RsfCls.SetLeafVector(shist, nclasses, out_ptr, scales)

    @always_inline
    def SetLeafVectorOwn[
        ho: MutOrigin, aspace: AddressSpace, oo: MutOrigin, os: AddressSpace, //
    ](
        self,
        shist: MutPointer[Self.BinT, ho, address_space=aspace],
        nclasses: Int32,
        out_ptr: MutPointer[Scalar[Self.DataT], oo, address_space=os],
        scales: BinScales,
    ):
        """`ObjectiveLike.SetLeafVectorOwn` (lane trees-multi2): never reached (`leaf_reads_self` is False)."""
        Self.SetLeafVector(shist, nclasses, out_ptr, scales)

    @always_inline
    def TargetValue(self, label: Scalar[Self.LabelT], target: Int) -> Float32:
        """`ObjectiveLike.TargetValue` (lane w702): never reached (`leaf_reads_self` is False)."""
        return Float32(0)

    @always_inline
    def TargetScale(self, target: Int) -> Float32:
        """`ObjectiveLike.TargetScale` (lane w702): never reached (`leaf_reads_self` is False)."""
        return Float32(0)
