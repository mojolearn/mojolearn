# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WARM START on the host column (lane w707): what a warm fit takes from the model it continues, the device's
`WarmStart` (gbdt/methods/doc_parallel_boosting.mojo) restated. The kept model's borders are the fit's grid; the training
and the held-out scores start at its raw predictions (gbdt/gbdt_host_predict.mojo, the bias and one float32 add a tree
in tree order: the words the kept fit's own cursors held); the random streams go on where its stages left them. HOST
ONLY; built once per warm fit, and a cold fit reads one list length per hook."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_predict_chunk
from gbdt.data.permutation import TRandom
from gbdt.fit_request import gbdt_string_at
from gbdt.gpu_util.bootstrap_body import bootstrap_skip_bernoulli
from gbdt.host.gbdt_host_entries_impl import _parse_model, gbdt_host_predict_multi_into
from gbdt.host.gbdt_oracle import GBDT_BOOT_BLOCK, GBDT_BOOT_SEEDS, GbdtHostGrid, GbdtU64Ptr, _gbdt_units, _sample_tree_folds
from gbdt.options.stage_options import GbdtStageOptions


def gbdt_start_planes(starts: List[Float64], dim: Int, n_rows: Int) -> List[Float32]:
    """A cursor of `dim` planes of `n_rows` at the starting point, `seed_cursor`'s words (gbdt/methods/
    doc_parallel_boosting.mojo; lane w707b): `starts` one value for every plane, or one a plane; empty: 0. Once per fit
    or held-out set; the planes across the host workers where they differ."""
    var first = starts[0] if len(starts) > 0 else Float64(0.0)
    var planes = List[Float32](length=dim * n_rows, fill=Float32(first))
    if len(starts) > 1:
        var sp = Pointer(to=starts)
        var pp = Pointer(to=planes)

        def fill(d: Int) {imm sp, imm pp, imm n_rows}:
            var v = Float32(sp[][d])
            for r in range(d * n_rows, (d + 1) * n_rows):  # native data loop (one plane's rows)
                pp[][r] = v

        host_parallelize(fill, min(dim, len(starts)), dim * n_rows)
    return planes^


struct GbdtHostWarm(Movable):
    var borders: List[List[Float32]]
    var fold_counts: List[Int]
    var nan_treatment: List[Int]
    var bias: Float64
    var dim: Int
    var stages: Int
    #: `dim` planes of the training rows' scores, then of the held-out rows' (empty without a held-out set)
    var start: List[Float32]
    var test_start: List[Float32]
    var test_losses: List[Float64]

    def __init__(out self, var borders: List[List[Float32]], var fold_counts: List[Int], var nan_treatment: List[Int],
                 bias: Float64, dim: Int, stages: Int, var start: List[Float32], var test_start: List[Float32],
                 var test_losses: List[Float64]):
        self.borders = borders^
        self.fold_counts = fold_counts^
        self.nan_treatment = nan_treatment^
        self.bias = bias
        self.dim = dim
        self.stages = stages
        self.start = start^
        self.test_start = test_start^
        self.test_losses = test_losses^

    def grid(self) -> GbdtHostGrid:
        """The fit's grid: the kept model's borders. Copied once per warm fit."""
        return GbdtHostGrid(self.borders.copy(), self.fold_counts.copy(), self.nan_treatment.copy())


def gbdt_given_planes(start: Int, dim: Int, n_rows: Int) -> List[Float32]:
    """(lane w1072) A cursor of `dim` planes of `n_rows` at the rows' own starting scores, the float32 planes at the host
    address `start` (`GbdtStageOptions.start`): `seed_cursor`'s copy. Once per fit or held-out set of a boosting that
    starts from an estimator."""
    var planes = List[Float32](length=dim * n_rows, fill=Float32(0.0))
    unsafe_memcpy(dest=planes.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=start),
                  count=dim * n_rows)
    return planes^


def _kept_scores(text: String, x_address: Int, n_rows: Int, n_features: Int, dim: Int, start: Int) raises -> List[Float32]:
    """The kept model's raw scores of `n_rows` column-major rows, `dim` planes of n_rows (the predict writes them row
    by row; more than one plane is laid out once, rows split over the host workers). `start`: the rows' own starting
    scores (`gbdt_given_planes`), 0 none."""
    var model = _parse_model(text)
    var trees = len(model.tree_offsets) - 1
    var rows = List[Float32](length=n_rows * dim, fill=Float32(0.0))
    gbdt_host_predict_multi_into(
        model^, x_address, n_rows, n_features, trees, dim, 0,
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(rows.unsafe_ptr())), 0, 0, start,
    )
    if dim == 1:
        return rows^
    var planes = List[Float32](length=n_rows * dim, fill=Float32(0.0))
    var units = _gbdt_units(n_rows, n_rows * dim)
    var chunk = host_predict_chunk(n_rows, units)
    var src = rebind[HostF32Ptr](rows.unsafe_ptr())
    var dst = rebind[HostF32Ptr](planes.unsafe_ptr())

    def lay(unit: Int) {imm chunk, imm n_rows, imm dim, imm src, imm dst}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            for d in range(dim):
                dst[unsafe_offset=d * n_rows + r] = src[unsafe_offset=r * dim + d]

    host_parallelize(lay, units)
    _ = len(rows)
    _ = len(planes)
    return planes^


def gbdt_host_warm(
    options: GbdtStageOptions, x_address: Int, n_rows: Int, n_features: Int, eval_x_address: Int, n_eval: Int, dim: Int,
) raises -> GbdtHostWarm:
    """`GbdtHostWarm` of the kept model `options` names; its refusals are the device fit's (gbdt/train.mojo)."""
    var text = gbdt_string_at(options.kept_text, options.kept_bytes)
    var model = _parse_model(text)
    var columns = len(model.fold_counts)
    if columns != n_features:
        raise Error("a warm start needs the kept model's columns: it has " + String(columns) + " and this fit "
            + String(n_features))
    if model.dim != dim:
        raise Error("a warm start needs the kept model's output dimension: it has " + String(model.dim)
            + " and this fit " + String(dim))
    var borders = List[List[Float32]]()
    var fold_counts = List[Int]()
    var nan_treatment = List[Int]()
    for f in range(columns):  # driver-loop: over the features (the kept grid)
        if model.one_hot[f] != Int32(0):
            raise Error("a warm start continues a model of numeric columns only")
        var row = List[Float32]()
        for b in range(Int(model.border_offsets[f]), Int(model.border_offsets[f + 1])):
            row.append(model.borders[b])
        borders.append(row^)
        fold_counts.append(Int(model.fold_counts[f]))
        nan_treatment.append(Int(model.nan_treatment[f]))
    var bias = model.bias
    var start = _kept_scores(text, x_address, n_rows, n_features, dim, options.start)
    var test_start = List[Float32]()
    if n_eval > 0:
        test_start = _kept_scores(text, eval_x_address, n_eval, n_features, dim, options.start_held)
    return GbdtHostWarm(borders^, fold_counts^, nan_treatment^, bias, dim, options.kept_stages, start^, test_start^,
                        options.kept_test_losses())


def gbdt_host_skip_bootstrap(mut seeds: List[UInt64], n_rows: Int, trees: Int):
    """`launch_bootstrap_skip` (gbdt/gpu_util/kernel/bootstrap.mojo): every used seed slot past `trees` Bernoulli
    passes, the slots split over the host workers."""
    var by_rows = (n_rows + GBDT_BOOT_BLOCK - 1) // GBDT_BOOT_BLOCK
    var stride = max(1, min(GBDT_BOOT_SEEDS // GBDT_BOOT_BLOCK, by_rows)) * GBDT_BOOT_BLOCK
    var units = _gbdt_units(stride, 4 * n_rows * trees)
    var chunk = host_predict_chunk(stride, units)
    var seeds_p = rebind[GbdtU64Ptr](seeds.unsafe_ptr())

    def skip(unit: Int) {imm chunk, imm stride, imm n_rows, imm trees, imm seeds_p}:
        for slot in range(unit * chunk, min(stride, (unit + 1) * chunk)):
            seeds_p[unsafe_offset=slot] = bootstrap_skip_bernoulli(seeds_p[unsafe_offset=slot], slot, stride, n_rows, trees)

    host_parallelize(skip, units)
    _ = len(seeds)


def gbdt_host_skip_trees(
    mut noise: TRandom, mut features: TRandom, fold_counts: List[Int], feature_fraction: Float64, trees: Int,
) raises:
    """The searcher seeds and the feature samples of `trees` kept trees, drawn and dropped (serial RNG chains)."""
    for _ in range(trees):  # driver-loop: over the kept trees' draws
        _ = noise.next_uniform_l()
        if feature_fraction < 1.0:
            _ = _sample_tree_folds(fold_counts, feature_fraction, features)
