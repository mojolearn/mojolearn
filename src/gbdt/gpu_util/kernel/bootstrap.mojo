# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The row-sampling draws: Bayesian, Bernoulli and Poisson.

Reference: `BayesianBootstrapImpl` (`catboost/cuda/cuda_util/kernel/
bootstrap.cu:35-49`), `UniformBootstrapImpl` (`:51-62`) and
`PoissonBootstrapImpl` (`:7-19`), and the weight application around them
(`gpu_data/bootstrap.h`: `BootstrappedWeights` fills ones, `Bootstrap`
draws, `BootstrapAndFilter` multiplies BOTH the der plane and the weight
plane by the same draw; Bayesian never produces zero weights, so their
zero-filter/gather branch is never taken -- `AreZeroWeightsAfterBootstrap`
is false for it and this implementation carries none of that machinery).

Their GPU oblivious searcher takes Bayesian by default and ASSERTS MVS
away (`greedy_subsets_searcher/weak_objective_impl.h:30`), so Bayesian is
the parity target; Bernoulli and Poisson are the two other arms of the
same `Bootstrap` dispatch (`gpu_data/bootstrap.h:41-92`), and
`GammaBootstrapImpl` (`:21-33`) is NOT implemented because their own
`BayesianBootstrap` has the only call to it COMMENTED OUT (`:82`).

WHAT BERNOULLI IS, since the name differs from their kernel's:
`EBootstrapType::Bernoulli` dispatches to `UniformBootstrap`
(`bootstrap.h:60-66`), whose kernel draws `w * (u < sampleRate ? 1 : 0)`.
It is the `subsample` knob every GBDT user knows: each tree sees a
different random `subsample` fraction of the rows. It is REGULARIZATION,
not speed -- see DEVIATION 69 for why it is not speed HERE in particular. CatBoost's own CPU and GPU
produce DIFFERENT models under bootstrap (different RNG streams), so a
split-level oracle against CPU CatBoost cannot exist for this feature
even in principle; the gates are instead: the device stream is their
kernel's stream (same arithmetic, same per-thread seed walk), a seeded
fit is bit-reproducible, the draw distribution is Exp(1) at temperature
1, and `temperature = 0` collapses the whole path to an EXACT identity
(their `powf(tmp, 0) == 1`), which pins the wiring against the
bootstrap-off fit bit for bit.

================= DEVIATION BLOCK =================
DEVIATION 69: THE ZERO-WEIGHT ROWS ARE NOT FILTERED OUT.

For Bernoulli and Poisson their `BootstrapAndFilter` does not stop at the
multiply. `AreZeroWeightsAfterBootstrap` is true for exactly those two
(`enum_helpers.cpp:849-856`), so they run `FilterZeroEntries`, gather the
der/weight/index columns down to the surviving rows, and return
`isContinuousIndices = false` (`gpu_data/bootstrap.h:126-153`,
`weak_objective_impl.h:30-45`). The searcher then works on a SMALLER row
set addressed through a non-contiguous index list.

This implementation multiplies and stops. THE MODEL IS THE SAME MODEL: a row whose
bootstrap weight is zero contributes `0` to its weight plane and `0` to
its gradient plane, so it adds nothing to any histogram cell, nothing to
any leaf sum, and nothing to either fixed-point magnitude (`|0| == 0`, so
the scale is unchanged too). Filtering is a way of not paying for those
rows, not a way of getting a different answer.

WHAT IT COSTS: at `subsample = 0.66` we stream 100% of the rows through
the histogram where they stream 66%, so the sampling buys accuracy here
and buys accuracy AND about a third of the histogram time there. That is
the whole of the difference and it is a real one to close.

THE ONE PLACE THE ANSWER WOULD DIVERGE is a test that counts ROWS rather
than summing WEIGHTS: it sees the filtered count on their side and the
full count of a leaf's partition on ours. `min_data_in_leaf` is that test,
wired in the non-symmetric searcher (Depthwise, Lossguide), and above 1 it
counts the drawn rows as theirs does (lane w707c): the draw kernel keeps
each row's draw in one plane more (`BOOTSTRAP_KEEP_DRAWS`; no other fit
allocates or writes it) and the search counts them a leaf
(NS_VARIANT_DRAWN, greedy_subsets_searcher/kernel/drawn_rows.mojo).
scikit-learn's classes, whose `min_samples_split` it is, count the rows of
nonzero weight (`GbdtStageOptions.drawn_rows`, lane w707b).

ONE kernel where they launch three. Theirs: `BayesianBootstrapImpl` over
a ones buffer, then `MultiplyVector` twice (der, weights). Ours folds the
two multiplies into the draw loop -- the draw stream is UNCHANGED (same
grid shape, same per-thread seed sequence, one draw per row) -- and, when
the build quantizes (`fixed_point.mojo`), accumulates the two plane
magnitudes the reference never needs: the bootstrapped plane is what the
histogram accumulates, a Bayesian weight reaches ~46 at the tail of
`-log(u + 1e-20)`, and a scale bounded by the UN-bootstrapped magnitudes
would overflow Int32 silently. Same block-reduce-plus-one-atomicAdd shape
as `mse_kernel`'s magnitude reduce.

The SEED FILL is host-side splitmix64 from the caller's seed where theirs
is 65536 draws of their host `TRandom::NextUniformL`
(`gpu_random.cpp:258-267`): their host RNG is not implemented, every
per-thread DEVICE walk from those seeds is. An exact replay of a specific
CatBoost-GPU run was never available on this machine to compare against;
reproducibility of OUR seeded runs is what the fill must provide.
===================================================
"""

from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
# DEVIATION 258: the Bayesian weight -log(u) and its temperature power
# were the device stdlib (E2 round 1: gbdt_rmse_bayesian DIVERGENT at
# tree000.depth00.hist, the FIRST histogram, on NVIDIA); routed
from checks.numerics import identical_log, identical_pow
from std.memory import stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from gbdt.gpu_util.bootstrap_body import bootstrap_draw, bootstrap_seed, bootstrap_skip_bernoulli

#: lane/fam2-gbdt F1, made unconditional by cpu2-l6-bindings (2026-10-04):
#: the 65,536 splitmix64 seeds are written by one device launch on EVERY
#: tier and vendor (FAST included) instead of a host loop, an upload and a
#: drain. Seed `i` is the mix of `base_seed + (i + 1) * golden`, which IS
#: the old host loop's running `x` at step `i` (wrapping mod 2^64 the same
#: way), so every seed keeps its value: integer work only, no bit moves,
#: the host column (`gbdt/host/gbdt_oracle.mojo`) is untouched. The host
#: loop and its `MOJOLEARN_IDN_GBDT_BOOT_SEEDS_DEVICE_OFF` arm are removed
#: (CPU work on a GPU route, owner decision 2026-10-04).

#: the three arms of their `Bootstrap` dispatch this file draws
#: (`gpu_data/bootstrap.h:41-92`). The names are their `EBootstrapType`
#: spellings, not their kernel names: `Bernoulli` dispatches to
#: `UniformBootstrap`.
comptime BOOTSTRAP_KERNEL_BAYESIAN = 0
comptime BOOTSTRAP_KERNEL_BERNOULLI = 1
comptime BOOTSTRAP_KERNEL_POISSON = 2
#: (lane w707c) added to BERNOULLI or POISSON: the same draw, each row's also
#: stored behind the caller's `stat_count` planes (`stats` holds one more)
comptime BOOTSTRAP_KEEP_DRAWS = 16

#: their launch shape (`bootstrap.cu:79-84`): block 256, grid
#: `min(ceil(seeds/256), ceil(rows/256))`.
comptime BOOTSTRAP_BLOCK_SIZE = 256

#: `TGpuAwareRandom::CreateSeeds` default `maxCountPerDevice = 256 * 256`.
comptime BOOTSTRAP_SEED_COUNT = 65536


def bootstrap_kernel[bootstrap_type: Int, keep_draws: Bool](
    seeds: MutPointer[UInt64, MutAnyOrigin],
    stats: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    param: Float32,
    mags: MutPointer[Float32, MutAnyOrigin],
    compute_mags_in: Int32,
    stat_count_in: Int32,
):
    """Their three draw kernels, with the two `MultiplyVector`s folded in.

    Their three loops, term for term:

      BAYESIAN (`bootstrap.cu:41-47`), `param` is `bagging_temperature`
        const float tmp = (-log(NextUniform(&s) + 1e-20f));
        weights[i] = w * (temperature != 1.0f
                          ? powf(tmp, temperature) : tmp);

      BERNOULLI (`UniformBootstrapImpl`, `:56-60`), `param` is `subsample`
        const float flag = (NextUniform(&s) < sampleRate) ? 1.0f : 0.0f;
        weights[i] = w * flag;

      POISSON (`PoissonBootstrapImpl`, `:12-16`), `param` is `lambda`
        weights[i] = w * NextPoisson(&s, lambda);

    One draw per ROW in one grid-stride walk, per-thread seed advanced in
    registers and written back at the end -- the write-back is the RNG
    state between trees. `stats` is the two-plane layout `mse_kernel`
    (now `pointwise_target_kernel`) writes: plane 0 (weights) and plane 1
    (der) are both multiplied by the same draw, their
    `BootstrapAndFilter`'s two `MultiplyVector`s.

    NOTE THE SEED BASE DIFFERS BETWEEN THEIR OWN ARMS and is copied:
    Bayesian and Poisson do `seeds += blockIdx.x * blockDim.x +
    threadIdx.x` (`:9`, `:37`), Uniform does `seeds += i` where `i` is the
    same expression (`:53-54`). Same address, written twice.

    `keep_draws` (BOOTSTRAP_KEEP_DRAWS): plane `stat_count` of `stats` takes
    each row's draw; neither magnitude reads it.
    """
    var n = Int(n_rows_in)
    var tid = Int(thread_idx.x)
    var gid = Int(block_idx.x) * BOOTSTRAP_BLOCK_SIZE + tid
    var s = seeds.unsafe_load(gid)

    var mag_w = Float32(0.0)
    var mag_g = Float32(0.0)

    var i = gid
    var stride = Int(grid_dim.x) * BOOTSTRAP_BLOCK_SIZE
    while i < n:
        # the one draw body (gbdt/gpu_util/bootstrap_body.mojo); the kind is
        # this kernel's comptime parameter, so its branch folds away
        var bw = bootstrap_draw(bootstrap_type, param, s)
        comptime if keep_draws:
            stats.unsafe_store(Int(stat_count_in) * n + i, bw)

        # EVERY DERIVATIVE PLANE, NOT JUST THE FIRST. This loop used to be
        # two hard-coded loads, `stats[i]` and `stats[n + i]`, and
        # `launch_bootstrap` had no plane count at all. That is correct for
        # a single-target loss, where `stat_count == 2`, and SILENTLY WRONG
        # for MultiClass / MultiClassOneVsAll, where it is
        # `1 + approx_dim`: planes 2..N kept their un-bootstrapped values,
        # so a row was sampled OUT of one class and fully present in the
        # others. `train()` accepts `objective="MultiClass"` together with
        # `bootstrap_type` and refused neither.
        #
        # Their draw is a per-row WEIGHT, and it scales every column:
        # `MultiplyVector(der, tmp); MultiplyVector(weights, tmp)`
        # (`gpu_data/bootstrap.h:96-98`), and on the greedy arm it is folded
        # into the weight BEFORE `Approximate` writes any der column
        # (`pointwise_target_impl.h:181-183`).
        var w = stats.unsafe_load(i) * bw
        stats.unsafe_store(i, w)
        mag_w += abs(w)

        # THE GRADIENT MAGNITUDE FOLLOWS DEVIATION 79's CONVENTION:
        # `sum over rows of max over classes |der_k|`, one bound valid for
        # every plane at once, because `choose_scale` takes ONE scale for
        # the whole histogram. The old two-plane code also bounded the
        # fixed-point scale from 2 of N planes, which under-bounded it for
        # multiclass. At `stat_count == 2` this reduces to `abs(g)` exactly,
        # so nothing about a single-target fit changes.
        var gmax = Float32(0.0)
        for k in range(1, Int(stat_count_in)):
            var g = stats.unsafe_load(k * n + i) * bw
            stats.unsafe_store(k * n + i, g)
            var a = abs(g)
            if a > gmax:
                gmax = a
        mag_g += gmax
        i += stride
    seeds.unsafe_store(gid, s)

    if compute_mags_in != Int32(0):
        # the same reduce shape as `mse_kernel`'s magnitude tail; the
        # block total is STORED at this block's slot and folded in one
        # fixed order by `deterministic_sum_lanes_kernel`, because these
        # magnitudes feed `fixed_scale` and a float-atomic combine made
        # same-seed fits differ (caught by bootstrap_check 2026-08-21).
        var red = stack_allocation[
            2 * BOOTSTRAP_BLOCK_SIZE,
            Scalar[DType.float32],
            address_space = AddressSpace.SHARED,
        ]()
        red[unsafe_offset=tid] = mag_w
        red[unsafe_offset=BOOTSTRAP_BLOCK_SIZE + tid] = mag_g
        barrier()
        var step = BOOTSTRAP_BLOCK_SIZE // 2
        while step > 0:
            if tid < step:
                red[unsafe_offset=tid] = red[unsafe_offset=tid] + red[unsafe_offset=tid + step]
                red[unsafe_offset=BOOTSTRAP_BLOCK_SIZE + tid] = (
                    red[unsafe_offset=BOOTSTRAP_BLOCK_SIZE + tid]
                    + red[unsafe_offset=BOOTSTRAP_BLOCK_SIZE + tid + step]
                )
            barrier()
            step //= 2
        if tid == 0:
            mags.unsafe_store(2 * Int(block_idx.x), red[unsafe_offset=0])
            mags.unsafe_store(
                2 * Int(block_idx.x) + 1, red[unsafe_offset=BOOTSTRAP_BLOCK_SIZE]
            )


def bootstrap_seed_fill_kernel(
    seeds: MutPointer[UInt64, MutAnyOrigin], base_seed: UInt64
):
    """Seed `i` is splitmix64 of `base_seed +
    (i + 1) * 0x9E3779B97F4A7C15`, the old host loop's `x` at step `i`."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= BOOTSTRAP_SEED_COUNT:
        return
    seeds.unsafe_store(i, bootstrap_seed(base_seed, i))


def create_bootstrap_seeds(
    ctx: DeviceContext, base_seed: UInt64
) raises -> DeviceBuffer[DType.uint64]:
    """The 65536-seed buffer of `TGpuAwareRandom::CreateSeeds`, filled by
    splitmix64 from `base_seed` (see the DEVIATION BLOCK)."""
    var seeds = ctx.enqueue_create_buffer[DType.uint64](
        BOOTSTRAP_SEED_COUNT
    )
    # one launch, no host loop, no upload, no drain: the first kernel
    # that reads the seeds is enqueued behind this one on the stream
    ctx.enqueue_function[bootstrap_seed_fill_kernel](
        seeds.unsafe_ptr(), base_seed,
        grid_dim=(BOOTSTRAP_SEED_COUNT // BOOTSTRAP_BLOCK_SIZE, 1, 1),
        block_dim=(BOOTSTRAP_BLOCK_SIZE, 1, 1),
    )
    return seeds^


def bootstrap_grid_blocks(n_rows: Int) -> Int:
    """Their grid formula, exported so the caller sizes the partials
    buffer the reduce reads."""
    var by_seeds = BOOTSTRAP_SEED_COUNT // BOOTSTRAP_BLOCK_SIZE
    var by_rows = (n_rows + BOOTSTRAP_BLOCK_SIZE - 1) // BOOTSTRAP_BLOCK_SIZE
    var blocks = by_seeds
    if by_rows < blocks:
        blocks = by_rows
    if blocks < 1:
        blocks = 1
    return blocks


def bootstrap_skip_kernel(
    seeds: MutPointer[UInt64, MutAnyOrigin], n_rows_in: Int32, trees_in: Int32
):
    """Every seed slot the draws of `n_rows` rows use, advanced past `trees`
    whole Bernoulli passes (`bootstrap_skip_bernoulli`, the host column's
    body). The grid is the draw kernel's, so slot and stride are its own."""
    var gid = Int(block_idx.x) * BOOTSTRAP_BLOCK_SIZE + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * BOOTSTRAP_BLOCK_SIZE
    seeds.unsafe_store(
        gid,
        bootstrap_skip_bernoulli(
            seeds.unsafe_load(gid), gid, stride, Int(n_rows_in), Int(trees_in)
        ),
    )


def launch_bootstrap_skip(
    ctx: DeviceContext,
    mut seeds: DeviceBuffer[DType.uint64],
    n_rows: Int,
    trees: Int,
) raises:
    """The fit's seeds as `trees` Bernoulli draws over `n_rows` rows leave
    them (lane w707: scikit-learn's warm_start keeps the random stream of
    the stages it continues). One launch, once per warm fit; enqueue only.
    The largest slot written is below BOOTSTRAP_SEED_COUNT, the buffer's
    length."""
    ctx.enqueue_function[bootstrap_skip_kernel](
        seeds.unsafe_ptr(), Int32(n_rows), Int32(trees),
        grid_dim=(bootstrap_grid_blocks(n_rows), 1, 1),
        block_dim=(BOOTSTRAP_BLOCK_SIZE, 1, 1),
    )


def bootstrap_gated_kernel[bootstrap_type: Int](
    gate: MutPointer[Int32, MutAnyOrigin],
    seeds: MutPointer[UInt64, MutAnyOrigin],
    stats: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    param: Float32,
    mags: MutPointer[Float32, MutAnyOrigin],
    compute_mags_in: Int32,
    stat_count_in: Int32,
):
    """`bootstrap_kernel` behind the executor gate (lane t1-tree-builder-ops,
    plan EXECUTOR_T1_TREE_OPS (git history)): while word 0 of `gate` is 0 the
    body runs unchanged (same draws, same seed write-back, same partials);
    once the loop is done nothing is written, so the carried seeds stay as
    the stopping round left them. Every thread reads the same word before
    any barrier, so the early return is block-uniform."""
    if gate.unsafe_load(0) != Int32(0):
        return
    bootstrap_kernel[bootstrap_type, False](
        seeds, stats, n_rows_in, param, mags, compute_mags_in, stat_count_in
    )


def _launch_bootstrap_arm[bootstrap_type: Int, GATED: Bool, keep_draws: Bool = False](
    ctx: DeviceContext,
    gate: MutPointer[Int32, MutAnyOrigin],
    mut seeds: DeviceBuffer[DType.uint64],
    mut stats: DeviceBuffer[DType.float32],
    n_rows: Int,
    param: Float32,
    mut mags: DeviceBuffer[DType.float32],
    compute_mags: Bool,
    stat_count: Int,
) raises:
    """One draw arm's launch, ungated (`launch_bootstrap`) or gated
    (`tree_op_bootstrap`): the same grid, block and arguments."""
    var blocks = bootstrap_grid_blocks(n_rows)
    comptime if GATED:
        ctx.enqueue_function[bootstrap_gated_kernel[bootstrap_type]](
            gate, seeds.unsafe_ptr(), stats.unsafe_ptr(), Int32(n_rows), param,
            mags.unsafe_ptr(), Int32(1) if compute_mags else Int32(0),
            Int32(stat_count),
            grid_dim=(blocks, 1, 1),
            block_dim=(BOOTSTRAP_BLOCK_SIZE, 1, 1),
        )
    else:
        ctx.enqueue_function[bootstrap_kernel[bootstrap_type, keep_draws]](
            seeds.unsafe_ptr(), stats.unsafe_ptr(), Int32(n_rows), param,
            mags.unsafe_ptr(), Int32(1) if compute_mags else Int32(0),
            Int32(stat_count),
            grid_dim=(blocks, 1, 1),
            block_dim=(BOOTSTRAP_BLOCK_SIZE, 1, 1),
        )


def _launch_bootstrap_impl[GATED: Bool](
    ctx: DeviceContext,
    gate: MutPointer[Int32, MutAnyOrigin],
    bootstrap_type: Int,
    mut seeds: DeviceBuffer[DType.uint64],
    mut stats: DeviceBuffer[DType.float32],
    n_rows: Int,
    param: Float32,
    mut mags: DeviceBuffer[DType.float32],
    compute_mags: Bool,
    stat_count: Int,
) raises:
    if bootstrap_type == BOOTSTRAP_KERNEL_BAYESIAN:
        _launch_bootstrap_arm[BOOTSTRAP_KERNEL_BAYESIAN, GATED](
            ctx, gate, seeds, stats, n_rows, param, mags, compute_mags, stat_count
        )
    elif bootstrap_type == BOOTSTRAP_KERNEL_BERNOULLI:
        _launch_bootstrap_arm[BOOTSTRAP_KERNEL_BERNOULLI, GATED](
            ctx, gate, seeds, stats, n_rows, param, mags, compute_mags, stat_count
        )
    elif bootstrap_type == BOOTSTRAP_KERNEL_POISSON:
        _launch_bootstrap_arm[BOOTSTRAP_KERNEL_POISSON, GATED](
            ctx, gate, seeds, stats, n_rows, param, mags, compute_mags, stat_count
        )
    else:
        # the kept draws (lane w707c), after the three kinds, whose tests are
        # unchanged; the gated executor grows no non-symmetric tree
        comptime if not GATED:
            if len(stats) >= (stat_count + 1) * n_rows:
                if bootstrap_type == BOOTSTRAP_KERNEL_BERNOULLI + BOOTSTRAP_KEEP_DRAWS:
                    _launch_bootstrap_arm[BOOTSTRAP_KERNEL_BERNOULLI, GATED, True](
                        ctx, gate, seeds, stats, n_rows, param, mags, compute_mags, stat_count
                    )
                    return
                if bootstrap_type == BOOTSTRAP_KERNEL_POISSON + BOOTSTRAP_KEEP_DRAWS:
                    _launch_bootstrap_arm[BOOTSTRAP_KERNEL_POISSON, GATED, True](
                        ctx, gate, seeds, stats, n_rows, param, mags, compute_mags, stat_count
                    )
                    return
        raise Error(
            "unknown bootstrap kernel type " + String(bootstrap_type)
        )


def launch_bootstrap(
    ctx: DeviceContext,
    bootstrap_type: Int,
    mut seeds: DeviceBuffer[DType.uint64],
    mut stats: DeviceBuffer[DType.float32],
    n_rows: Int,
    param: Float32,
    mut mags: DeviceBuffer[DType.float32],
    compute_mags: Bool,
    stat_count: Int,
) raises:
    """`TBootstrap::Bootstrap`'s switch (`gpu_data/bootstrap.h:41-92`)
    over their three launches (`bootstrap.cu:64-84`), each grid
    `min(ceil(seeds/256), ceil(rows/256))` blocks of 256.

    `param` is whichever of their three scalars the arm takes:
    `bagging_temperature`, `subsample`, or `lambda`. Their config reads
    them from three different option fields and hands each kernel one
    float, which is the shape kept here.
    """
    # the ungated arm never reads the gate; the seed pointer stands in
    var no_gate = seeds.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin]()
    _launch_bootstrap_impl[False](
        ctx, no_gate, bootstrap_type, seeds, stats, n_rows, param, mags,
        compute_mags, stat_count,
    )


def tree_op_bootstrap(
    ctx: DeviceContext,
    mut gate: DeviceBuffer[DType.int32],
    bootstrap_type: Int,
    mut seeds: DeviceBuffer[DType.uint64],
    mut stats: DeviceBuffer[DType.float32],
    n_rows: Int,
    param: Float32,
    mut mags: DeviceBuffer[DType.float32],
    compute_mags: Bool,
    stat_count: Int,
) raises:
    """Tree op TREE_OP_BOOTSTRAP (gbdt/tree_ops.mojo): `launch_bootstrap`
    behind the executor gate (word 0 of `gate`: the loop's done word, or
    `core.step_gate.step_gate_open_word`). The seeds are carried state, so
    the draw is gated; the same kernel body, so the same words. Enqueue
    only."""
    _launch_bootstrap_impl[True](
        ctx, gate.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), bootstrap_type, seeds, stats, n_rows, param,
        mags, compute_mags, stat_count,
    )


def seed_snapshot_gated_kernel(
    gate: MutPointer[Int32, MutAnyOrigin],
    seeds: MutPointer[UInt64, MutAnyOrigin],
    n_in: Int32,
    snapshot: MutPointer[UInt64, MutAnyOrigin],
):
    """While the gate is open: `snapshot[i] = seeds[i]`, grid-stride. Past
    the stop nothing is written, so the snapshot holds the seeds as they
    were before the stopping round's draw."""
    if gate.unsafe_load(0) != Int32(0):
        return
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while i < n:
        snapshot.unsafe_store(i, seeds.unsafe_load(i))
        i += stride


def tree_op_seed_snapshot(
    ctx: DeviceContext,
    mut gate: DeviceBuffer[DType.int32],
    mut seeds: DeviceBuffer[DType.uint64],
    mut snapshot: DeviceBuffer[DType.uint64],
) raises:
    """Tree op TREE_OP_SEED_SNAPSHOT (gbdt/tree_ops.mojo, lane
    t1b-tree-leaf-and-node-ops): the bootstrap seeds copied into `snapshot`
    behind the gate, enqueued right before TREE_OP_BOOTSTRAP. When a round
    stops on TREE_OP_LEAF_ESTIMATE's LEAF_STATUS_HOST_TAIL, `snapshot` is
    the seeds that round started from (the snapshot and the draw of every
    later round are gated off), so the driver copies it back and reruns the
    round on the host-driven path. Integer copy only. Enqueue only."""
    var n = len(seeds)
    if len(snapshot) < n:
        raise Error("tree_op_seed_snapshot: the snapshot holds fewer than " + String(n) + " seeds")
    var blocks = (n + 255) // 256
    if blocks > 1024:
        blocks = 1024
    if blocks < 1:
        blocks = 1
    ctx.enqueue_function[seed_snapshot_gated_kernel](
        gate.unsafe_ptr(), seeds.unsafe_ptr(), Int32(n), snapshot.unsafe_ptr(),
        grid_dim=(blocks, 1, 1), block_dim=(256, 1, 1),
    )
