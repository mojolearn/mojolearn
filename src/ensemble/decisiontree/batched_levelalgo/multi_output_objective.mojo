# SPDX-License-Identifier: Apache-2.0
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
from ensemble.decisiontree.batched_levelalgo.bins import Bin, BinScales
from ensemble.decisiontree.batched_levelalgo.dataset import DatasetView
from ensemble.decisiontree.batched_levelalgo.split import Split, count_left
from ensemble.decisiontree.batched_levelalgo.objectives import (
    ObjectiveLike,
    ClassificationObjectiveFunction,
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

    #: one output's objective: `nclasses = stride`, the fit's criterion, min_samples_leaf, min_impurity_decrease
    var inner: ClassificationObjectiveFunction[Self.dtype, Self.label_dtype, Self.B]
    var n_outputs: Int32
    var stride: Int32
    #: the device address of the per-output codes (rows x n_outputs int32, row-major; `SetLabelCodes`)
    var codes_addr: Int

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
        self.codes_addr = 0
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
        self.codes_addr = codes_addr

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
        var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=self.codes_addr)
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
