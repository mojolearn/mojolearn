# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MULTI-OUTPUT CLASSIFICATION SPLIT RULE (lane trees-multioutput, 2026-12-09): scikit-learn's tree classifiers on a
y of shape (n_samples, n_outputs), on the forest builder (ensemble/decisiontree/batched_levelalgo/builder.mojo
`Builder[O: ObjectiveLike]`, driven by ensemble/randomforest.mojo `fit_forest[O]`). One tree serves every output; a
node's impurity is the MEAN over the outputs of each output's Gini (or entropy) from that output's class histogram
(scikit-learn `_criterion.pyx` ClassificationCriterion: `node_impurity` sums over `n_outputs` and divides by it); the
split is chosen once for all outputs; a leaf holds one class distribution per output.

THE LAYOUT. Every output has `stride` class planes (the LARGEST class count over the outputs, scikit-learn's
`max_n_classes`; an output with fewer classes leaves its upper planes empty). The histogram of a (node, column) is
`n_outputs * stride` planes of `n_bins` bins, output after output (planes `o * stride .. o * stride + stride - 1` are
output o's classes), and the leaf vector is `n_outputs * stride` values in the same order (scikit-learn's
`tree_.value[node]`, (n_outputs, max_n_classes), flattened). `NumClasses()` answers `n_outputs * stride`: the builder
sizes its histogram and leaf workspaces from it, so no builder line knows about outputs.

THE LABEL STREAM (audit trees-multioutput, 2026-12-09: per-output codes, no joint code). The builder moves ONE label
word per row through the bootstrap, the sampled-order gathers and the partitions (DEVIATION 2001). For this objective
that word is the row's ORIGINAL INDEX (the fit writes `y[i] = i` on the device, ensemble/mojolearn_rf_multi_run.mojo
`rf_multi_row_ids_kernel`; the zero-weight compaction and the bootstrap carry it like any label). The per-output
class codes stay where the core put them, one int32 per row per output (rows x n_outputs, row-major, on the device),
and the builder hands their address to the objective (`ObjectiveLike.SetLabelCodes`, `Builder.label_codes`,
`fit_forest(label_codes=...)`). `IncrementHistogram` reads row r's code of output o at `codes[r * n_outputs + o]` and
adds the row to one plane per output, output 0 first. There is no packed joint code, so no limit grows with the
number of outputs: the only limits are the leaf's planes (`n_outputs * stride`, the leaf kernel's shared histogram,
the same cap a single-output fit's class count has) and device memory (the codes buffer's allocation refuses).
The lane's first version packed the codes into one int32 (`stride^n_outputs <= 2^31`, at most 31 binary outputs):
replaced by this.

ONE BODY PER OPERATION. The Gini and entropy arithmetic is the single-output objective's own: each output's gain is
`ClassificationObjectiveFunction.GainPerSplit` over that output's planes (the inner objective is built with
`nclasses = stride`; an empty plane adds an exact zero to the Gini sums and is skipped by entropy), and each output's
leaf is its `SetLeafVector`. What is new is only the fold over outputs: the outputs' gains summed in output order
0, 1, ..., n_outputs - 1, each partial through `_ftz_seam`, then divided by `n_outputs` through `_ftz_seam`. That
fold is the same on every vendor and in the host column (ensemble/host/rf_oracle.mojo `host_multi_output_gain`,
which calls the host spelling of the same per-output gains in the same order).

THE STRIDE TRAVELS IN `BinScales.label_scale`. The trait's `SetLeafVector` is static and receives only the plane
count and the scales; the classification bins never read `label_scale` (ensemble/decisiontree/batched_levelalgo/
bins.mojo: only `weight_scale` is read, by `WeightedClassificationBin`), so a multi-output fit passes the stride
there (`multi_output_scales`), and both the constructor and the leaf read it back. The single-output objectives never
see such scales.

PURITY. The split kernel's DEVIATION 2502 mark compares the largest plane total with the node's sample count; here
the planes sum to `n_outputs` times the count, so the mark never fires (`PureNodeIsTerminal` is False as well).
Instead `GainStrided` publishes NO candidate when every output is pure (each output's largest class total equals the
node's count), which is scikit-learn's `impurity <= EPSILON` leaf for an exact count: the node is then a leaf after
the builder's column retries, which find no candidate either. The host column applies the same rule.

`labels_are_planes` is False: the column-tile histogram's warp-aggregated count route (kernels/builder_kernels_impl
.mojo `build_histograms_binned_columns_kernel`, AGG) indexes a plane by the raw label word, which a row index is
not; that route is compiled out for this objective, which then takes the same kernel's per-row `IncrementHistogram`
loop (integer counts in any order: the same histogram).

Nothing here is reached by a single-output fit: the single-output objectives, their kernels and their launches are
unchanged.
"""
from max.gpu import block_dim, thread_idx
from max.gpu.memory import AddressSpace
from ensemble.decisiontree.batched_levelalgo.bins import Bin, BinScales, RegressionBinLike
from ensemble.decisiontree.batched_levelalgo.dataset import DatasetView
from ensemble.decisiontree.batched_levelalgo.split import Split, count_left
from ensemble.decisiontree.batched_levelalgo.objectives import (
    ObjectiveLike,
    ClassificationObjectiveFunction,
    RegressionObjectiveFunction,
    _ftz_seam,
)


def multi_output_scales(stride: Int, weight_scale: Float32) -> BinScales:
    """The scales a multi-output fit hands the builder: the stride in `label_scale` (module note), the weighted bin's
    `weight_scale` as the single-output fit computes it (1.0 unweighted)."""
    return BinScales(Float32(stride), weight_scale)


struct MultiOutputClassificationObjective[
    dtype: DType, label_dtype: DType, B: Bin
](ObjectiveLike) where dtype.is_floating_point():
    """The multi-output Gini / entropy rule over `n_outputs * stride` class planes (module docstring)."""

    comptime DataT = Self.dtype
    comptime LabelT = Self.label_dtype
    comptime BinT = Self.B
    #: a row's label word is its original index, not a plane (module note)
    comptime labels_are_planes = False
    #: the static leaf reads the stride from the scales (`ObjectiveLike.leaf_reads_self`, lane trees-multi2)
    comptime leaf_reads_self = False

    #: one output's objective: `nclasses = stride`, the fit's criterion, min_samples_leaf, min_impurity_decrease
    var inner: ClassificationObjectiveFunction[Self.dtype, Self.label_dtype, Self.B]
    var n_outputs: Int32
    var stride: Int32
    #: the device address of the per-output codes (rows x n_outputs int32, row-major; `SetLabelCodes`)
    #: A POINTER, not an address word: a Metal kernel that makes a pointer from an integer of its argument does not read
    #: the buffer (every row read code 0, 2026-12-16: the Apple forests of a multi-output fit were one leaf)
    var codes: MutPointer[Int32, MutUntrackedOrigin]

    @always_inline
    def __init__(
        out self,
        nclasses: Int32,
        min_samples_leaf: Int32,
        criterion: Int32,
        min_impurity_decrease: Scalar[Self.DataT],
        scales: BinScales,
    ):
        """`nclasses` is the builder's plane count (`n_outputs * stride`); the stride is `scales.label_scale`
        (`multi_output_scales`). A stride below 1 (scales not made for a multi-output fit) is read as one plane per
        output, so nothing divides by zero; the fit's own checks refuse such a request before the builder."""
        var stride = Int32(Int(scales.label_scale))
        if stride < Int32(1):
            stride = Int32(1)
        self.stride = stride
        self.n_outputs = nclasses // stride
        if self.n_outputs < Int32(1):
            self.n_outputs = Int32(1)
        self.codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=4)  # aligned, never read: SetLabelCodes first
        self.inner =ClassificationObjectiveFunction[Self.dtype, Self.label_dtype, Self.B](
            stride, min_samples_leaf, criterion, min_impurity_decrease, scales
        )

    @always_inline
    def NumClasses(self) -> Int32:
        return self.n_outputs * self.stride

    @always_inline
    def SetMinWeightLeaf(mut self, min_weight_leaf: Float32):
        self.inner.SetMinWeightLeaf(min_weight_leaf)

    @always_inline
    def SetLabelCodes(mut self, codes_addr: Int):
        """The per-output codes' device address (module note, THE LABEL STREAM)."""
        self.codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_addr if codes_addr != 0 else 4)

    @always_inline
    def PureNodeIsTerminal(self) -> Bool:
        """False: purity is every output's, decided in `GainStrided` (module note)."""
        return False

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
        """The row added to one plane per output: output o's code (`codes[label * n_outputs + o]`, `label` the row's
        original index) in output o's planes, output 0 first. `row` (the weight's index) is passed through as the
        single-output objective reads it."""
        var codes = self.codes
        var n_out = Int(self.n_outputs)
        var base = Int(label) * n_out
        var plane_span = Int(n_bins) * Int(self.stride)
        for o in range(n_out):  # small-loop(the outputs of one row)
            self.inner.IncrementHistogram(
                histogram.unsafe_offset(plane_span * o), n_bins, bin,
                Scalar[Self.LabelT](Int(codes[unsafe_offset=base + o])), dataset, row
            )

    @always_inline
    def AllOutputsPure[
        ho: MutOrigin, aspace: AddressSpace, //
    ](self, shist: MutPointer[Self.BinT, ho, address_space=aspace], n_bins: Int32, count: Int64) -> Bool:
        """Every output pure: in each output, one class holds the node's whole count (the cumulative histogram's last
        bin is a class's node total)."""
        if count <= Int64(0):
            return False
        var nb = Int(n_bins)
        var k = Int(self.stride)
        for o in range(Int(self.n_outputs)):  # small-loop(the outputs)
            var largest = Int64(0)
            for c in range(k):  # small-loop(one output's classes)
                var total = Int64(Int(shist[unsafe_offset=(o * k + c) * nb + nb - 1].Count()))
                if total > largest:
                    largest = total
            if largest != count:
                return False
        return True

    @always_inline
    def GainPerSplit[
        ho: MutOrigin, aspace: AddressSpace, //
    ](
        self,
        hist: MutPointer[Self.BinT, ho, address_space=aspace],
        i: Int32,
        n_bins: Int32,
        len: Int64,
        nLeft: Int64,
        nRight: Int64,
    ) -> Scalar[Self.DataT]:
        """The mean over outputs of each output's `GainPerSplit` (the single-output body over that output's
        planes), folded in output order, each partial through `_ftz_seam`. A candidate any output rejects (its
        sentinel) is rejected."""
        var plane_span = Int(n_bins) * Int(self.stride)
        var total = Scalar[Self.DataT](0)
        for o in range(Int(self.n_outputs)):  # small-loop(the outputs: the fixed fold order 0 .. n_outputs - 1)
            var g = self.inner.GainPerSplit(hist.unsafe_offset(plane_span * o), i, n_bins, len, nLeft, nRight)
            if g == -Scalar[Self.DataT].MAX_FINITE:
                return -Scalar[Self.DataT].MAX_FINITE
            total = _ftz_seam(total + g)
        return _ftz_seam(total / Scalar[Self.DataT](Int(self.n_outputs)))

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
        """The classification `GainStrided` (objectives.mojo) on the node's count: the kernel's `len` sums every
        plane, `n_outputs` times the node's rows, so the count is `len / n_outputs`; the left count is output 0's
        (`count_left` over its `stride` planes; every output's planes hold the same rows). No candidate when every
        output is pure (module note)."""
        var sp = Split[Self.DataT]()
        var count = len // Int64(Int(self.n_outputs))
        if self.inner.min_impurity_decrease >= Scalar[Self.DataT](0) and self.AllOutputsPure(shist, n_bins, count):
            return sp
        var msl = Int64(Int(self.inner.min_samples_leaf))
        var i = first
        while i < n_bins:
            var nLeft = count_left(shist, i, n_bins, self.stride)
            var nRight = count - nLeft
            if nLeft >= msl and nRight >= msl:
                var gain = self.GainPerSplit(shist, i, n_bins, count, nLeft, nRight)
                if gain > self.inner.min_impurity_decrease:
                    _ = sp.update_bin(squantiles[unsafe_offset=Int(i)], col, gain, nLeft, i)
            i += step
        return sp

    # `ObjectiveLike.monotonic_ok` (lane w652): scikit-learn refuses monotonic_cst with several outputs
    # (_classes.py:390-393, the forest member's refusal); the two methods below are never instantiated
    # (`fit_forest_prepared` selects the constrained body under `comptime if O.monotonic_ok` only)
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
        """Each output's class distribution: the single-output `SetLeafVector` over that output's `stride` planes,
        output after output (the stride from `scales.label_scale`)."""
        var stride = Int(scales.label_scale)
        if stride < 1:
            stride = 1
        for o in range(Int(nclasses) // stride):  # small-loop(the outputs of one leaf)
            ClassificationObjectiveFunction[Self.dtype, Self.label_dtype, Self.B].SetLeafVector(
                shist.unsafe_offset(o * stride), Int32(stride), out_ptr.unsafe_offset(o * stride), scales
            )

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


# ------------------------------------------------------------------------------------------------------------------
# THE MULTI-OUTPUT REGRESSION SPLIT RULE (lane trees-multi2, 2026-12-09; audit trees-multioutput D)
# ------------------------------------------------------------------------------------------------------------------


def multi_output_reg_scales(weight_scale: Float32) -> BinScales:
    """The scales a multi-output regressor's builder holds: the weighted bin's `weight_scale` as the single-output
    weighted fit computes it (1.0 unweighted); `label_scale` 1.0, unread (every output's label scale is the objective's
    own, `MultiOutputRegressionObjective.scale_of`)."""
    return BinScales(Float32(1.0), weight_scale)


struct MultiOutputRegressionObjective[
    dtype: DType, label_dtype: DType, B: RegressionBinLike
](ObjectiveLike) where dtype.is_floating_point():
    """scikit-learn's tree regressors on a y of shape (n_samples, n_outputs) (lane trees-multi2): one tree serves
    every output; a node's impurity is the MEAN over the outputs of each output's criterion (scikit-learn
    `_criterion.pyx` RegressionCriterion sums over `n_outputs` and divides by it), the split chosen once for all
    outputs, a leaf holds one mean per output.

    THE LAYOUT. One regression plane per output: the histogram of a (node, column) is `n_outputs` planes of `n_bins`
    bins (`NumClasses()` answers `n_outputs`, so the builder sizes it with no line knowing about outputs: the
    classification layout with one "class" a output), the leaf vector `n_outputs` means in output order.

    THE LABEL STREAM AND THE TARGETS. As the multi-output classifier: the builder's one label word a row is the row's
    ORIGINAL index (int32, `label_dtype`), carried through the bootstrap, gathers, partitions and the zero-weight
    compaction. The targets stay on the device in ONE float32 buffer whose address the builder hands the objective
    (`SetLabelCodes`): `n_outputs` per-output label scales first, then the targets row-major (output o of original
    row r at `n_outputs + r * n_outputs + o`, a row's outputs side by side as the core hands them). The fit computes
    each output's sum of magnitudes (for its scale) once, before the builder, over a column-major copy
    (ensemble/mojolearn_rf_multi_run.mojo `rf_multi_reg_columns_kernel`: each output's column one contiguous span for
    the blocked device sum the single-output fit takes, core/abs_sum_blocked.mojo).

    THE SCALES. Every output has its own fixed-point label scale (`ensemble/label_scale.mojo` over that
    output's magnitudes; DEVIATION 101b): a common scale would truncate a small-valued output to nothing next
    to a large one. The per-output gain and leaf therefore read their output's scale; the static `SetLeafVector`
    cannot (it is handed the builder's scales only), so this objective sets `leaf_reads_self` and the leaf kernel
    calls `SetLeafVectorOwn`.

    ONE BODY PER OPERATION. Each output's gain is `RegressionObjectiveFunction.GainPerSplit` (MSE, Poisson, Gamma,
    inverse Gaussian, the weighted bin's min_weight_leaf) over that output's plane with that output's scale, each
    output's leaf its `SetLeafVector`; the bins' own `IncrementHistogram` adds a row to each plane. New is only the
    fold: the outputs' gains summed in output order 0, 1, ..., n_outputs - 1, each partial through `_ftz_seam`, then
    divided by `n_outputs` through `_ftz_seam` (the multi-output classifier's fold); the host column
    (ensemble/host/rf_oracle.mojo `host_multi_output_reg_gain`) the same per-output gains in the same order.

    No purity: a regression plane shows none (`PureNodeIsTerminal` False, as single-output regression). The column-tile
    histogram's warp-aggregated count route keys a cell by the raw label word, so `labels_are_planes` is False and the
    per-row `IncrementHistogram` loop runs (integer fixed-point sums in any order: the same histogram)."""

    comptime DataT = Self.dtype
    comptime LabelT = Self.label_dtype
    comptime BinT = Self.B
    comptime labels_are_planes = False
    comptime leaf_reads_self = True

    #: one output's objective (its scales replaced by the output's own at each use: `_of`)
    var inner: RegressionObjectiveFunction[Self.dtype, Self.label_dtype, Self.B]
    var n_outputs: Int32
    #: the device address of [n_outputs scales | targets row-major] (`SetLabelCodes`), 0 until set
    #: a pointer, not an address word (`MultiOutputClassificationObjective.codes`)
    var targets: MutPointer[Float32, MutUntrackedOrigin]

    @always_inline
    def __init__(
        out self,
        nclasses: Int32,
        min_samples_leaf: Int32,
        criterion: Int32,
        min_impurity_decrease: Scalar[Self.DataT],
        scales: BinScales,
    ):
        """`nclasses` is the builder's plane count, the outputs."""
        self.n_outputs = nclasses if nclasses > Int32(0) else Int32(1)
        self.targets = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=4)  # aligned, never read: SetLabelCodes first
        self.inner = RegressionObjectiveFunction[Self.dtype, Self.label_dtype, Self.B](
            Int32(1), min_samples_leaf, criterion, min_impurity_decrease, scales
        )

    @always_inline
    def NumClasses(self) -> Int32:
        return self.n_outputs

    @always_inline
    def SetMinWeightLeaf(mut self, min_weight_leaf: Float32):
        self.inner.SetMinWeightLeaf(min_weight_leaf)

    @always_inline
    def SetLabelCodes(mut self, codes_addr: Int):
        """The [scales | targets] buffer's device address (module note). Called on the host at construction; the
        address is only stored here and read by the device methods."""
        self.targets = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=codes_addr if codes_addr != 0 else 4)

    @always_inline
    def scale_of(self, o: Int) -> Float32:
        """Output o's fixed-point label scale (the buffer's first `n_outputs` words)."""
        var p = self.targets
        return p[unsafe_offset=o]

    @always_inline
    def TargetValue(self, label: Scalar[Self.LabelT], target: Int) -> Float32:
        """`ObjectiveLike.TargetValue` (lane w702): output `target` of original row `label`, the word
        `IncrementHistogram` adds to plane `target` (the targets row-major behind the `n_outputs` scales)."""
        var p = self.targets
        var n_out = Int(self.n_outputs)
        return p[unsafe_offset=n_out + Int(label) * n_out + target]

    @always_inline
    def TargetScale(self, target: Int) -> Float32:
        """`ObjectiveLike.TargetScale` (lane w702): `scale_of`."""
        return self.scale_of(target)

    @always_inline
    def _of(self, o: Int) -> RegressionObjectiveFunction[Self.dtype, Self.label_dtype, Self.B]:
        """The single-output objective of output o: the inner one with output o's label scale."""
        var one = self.inner.copy()
        one.scales = BinScales(self.scale_of(o), self.inner.scales.weight_scale)
        return one^

    @always_inline
    def PureNodeIsTerminal(self) -> Bool:
        return False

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
        """The row added to one plane per output, output 0 first: output o's target (original row `label`) into
        plane o with output o's scale, through the bin's own `IncrementHistogram` (the single-output objective's body;
        the weight read as it reads it)."""
        var weight = Float32(1.0)
        comptime if Self.BinT.weighted:
            if dataset.has_sample_weight:
                weight = dataset.sample_weight[unsafe_offset=Int(row)]
        var p = self.targets
        var n_out = Int(self.n_outputs)
        var at = n_out + Int(label) * n_out
        var wscale = self.inner.scales.weight_scale
        for o in range(n_out):  # small-loop(the outputs of one row)
            Self.BinT.IncrementHistogram(
                histogram.unsafe_offset(Int(n_bins) * o), n_bins, bin,
                Scalar[DType.float32](p[unsafe_offset=at + o]), weight,
                BinScales(p[unsafe_offset=o], wscale),
            )

    @always_inline
    def GainPerSplit[
        ho: MutOrigin, aspace: AddressSpace, //
    ](
        self,
        hist: MutPointer[Self.BinT, ho, address_space=aspace],
        i: Int32,
        n_bins: Int32,
        len: Int64,
        nLeft: Int64,
        nRight: Int64,
    ) -> Scalar[Self.DataT]:
        """The mean over outputs of each output's `GainPerSplit` (the single-output body over that output's plane and
        scale), folded in output order, each partial through `_ftz_seam`. A candidate any output rejects is
        rejected."""
        var total = Scalar[Self.DataT](0)
        for o in range(Int(self.n_outputs)):  # small-loop(the outputs: the fixed fold order 0 .. n_outputs - 1)
            var g = self._of(o).GainPerSplit(hist.unsafe_offset(Int(n_bins) * o), i, n_bins, len, nLeft, nRight)
            if g == -Scalar[Self.DataT].MAX_FINITE:
                return -Scalar[Self.DataT].MAX_FINITE
            total = _ftz_seam(total + g)
        return _ftz_seam(total / Scalar[Self.DataT](Int(self.n_outputs)))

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
        """The regression `GainStrided` (objectives.mojo) on the node's count: the kernel's `len` sums every plane,
        `n_outputs` times the node's rows, so the count is `len / n_outputs`; the left count is plane 0's (every
        output's plane holds the same rows)."""
        var sp = Split[Self.DataT]()
        var count = len // Int64(Int(self.n_outputs))
        var msl = Int64(Int(self.inner.min_samples_leaf))
        var i = first
        while i < n_bins:
            var nLeft = count_left(shist, i, n_bins, Int32(1))
            var nRight = count - nLeft
            if nLeft >= msl and nRight >= msl:
                var gain = self.GainPerSplit(shist, i, n_bins, count, nLeft, nRight)
                if gain > self.inner.min_impurity_decrease:
                    _ = sp.update_bin(squantiles[unsafe_offset=Int(i)], col, gain, nLeft, i)
            i += step
        return sp

    # `ObjectiveLike.monotonic_ok` (lane w652): scikit-learn refuses monotonic_cst with several outputs
    # (_classes.py:390-393, the forest member's refusal); the two methods below are never instantiated
    # (`fit_forest_prepared` selects the constrained body under `comptime if O.monotonic_ok` only)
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
        """The trait's static leaf, never called for this objective (`leaf_reads_self`: the leaf kernel calls
        `SetLeafVectorOwn`, which knows each output's scale); the single-output leaf over the planes with the given
        scales."""
        RegressionObjectiveFunction[Self.dtype, Self.label_dtype, Self.B].SetLeafVector(
            shist, nclasses, out_ptr, scales
        )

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
        """Each output's mean: the single-output `SetLeafVector` over output o's plane with output o's scale, output
        after output."""
        for o in range(Int(nclasses)):  # small-loop(the outputs of one leaf)
            RegressionObjectiveFunction[Self.dtype, Self.label_dtype, Self.B].SetLeafVector(
                shist.unsafe_offset(o), Int32(1), out_ptr.unsafe_offset(o),
                BinScales(self.scale_of(o), scales.weight_scale),
            )
