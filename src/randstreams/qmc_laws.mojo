# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DISTRIBUTIONS OVER A LOW-DISCREPANCY ENGINE'S POINTS (audit w769, 2026-12-23): scipy.stats.qmc `MultivariateNormalQMC`
and `MultinomialQMC` (scipy/stats/_qmc.py), one run a call of `random`, on the host's cores or in kernels by the same bodies.
randstreams/stream_member.mojo holds the two classes and writes the run (`LawRun`).

THE POINTS are the engine's own next ones: float64 (randstreams/qmc.mojo's fills at 64 bits, as integrate.qmc_quad's), or,
for an engine with an `optimization`, the float32 sample that the engine's random answers, since the improvement is made on it.
A PoissonDisk's are drawn before the run and given to it (randstreams/qmc.mojo QMC_GIVEN), as many as there was room for.
THE NORMAL LAW. Point u gives n normal values z: the quantile of 1/2 + (1 - 1e-10) (u - 1/2) (SciPy's, so that no point gives
an infinity), or by Box and Muller of each two coordinates (r cos t, r sin t), r = sqrt(-2 log u_1), t = 2 pi u_2. The
sample is mean + z F, F a factor of the covariance by rows (F' F = cov).
THE COUNTS. Sample i takes n_trials points of one dimension, i n_trials on from the first; a point falls in the first category
whose cumulative probability is above it, the last one taking what rounding leaves. A Latin hypercube engine draws a
hypercube a sample; given points are dealt n_trials a sample as far as they go, so that a sample past them counts fewer.
(An optimization exchanges or moves points of one dimension: 'random-cd' changes their order only, which no count sees;
'lloyd' takes no one-dimensional sample and is refused by the engine's own words.)

Everything is binary64 words, the same on every column. No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast
from core.d64_math import dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_TWO, D64_ZERO, dadd, dfrom_f32, dfrom_int, dlog, dlt, dmul, dneg, dsqrt, dsub, dw,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.special_d64 import sd_ndtri
from randstreams.qmc import (
    LATIN_WORDS, QMC_GIVEN, QMC_LATIN, QmcTable, QmcWP, RS_TAG_LATIN, given_at, latin_at, qmc_admit, qmc_element,
    qmc_fill_device, qmc_fill_host, qmc_table_check, sobol_wide_at,
)
from randstreams.qmc_improve import QMC_AS_DRAWN, QiF32P, qmc_improve_device, qmc_improve_host
from randstreams.stream import rs_stream, rs_u32_at

comptime LawU64P = MutPointer[UInt64, MutAnyOrigin]
comptime LawI32P = MutPointer[Int32, MutAnyOrigin]
comptime LAW_TPB = 64
#: points of one unit of the counts
comptime LAW_TRIALS = 4096

comptime _ALMOST_ONE = dw(1.0 - 1e-10)


struct LawRun(Copyable, Movable):
    """One call: the engine's words (kind, d, limit, seed, optimization), its first point, n samples, and the law's
    parameters as binary64 words. The engine's table is an argument beside it, read where it is, on a device too: a Sobol
    one holds up to 1.6 MB, which the engine's construction sends and no call does (lane w793)."""
    var kind: Int
    var engine_d: Int
    var limit: UInt64
    var seed: UInt64
    var improve: Int
    var first: UInt64
    #: the engine's place before the call, which its optimization's random choices are made for
    var place: UInt64
    var n: Int
    #: the normal law: the dimension, Box and Muller's map (1) or the quantile (0), the mean, the factor by rows (none: the
    #: identity)
    var d: Int
    var paired: Int
    var mean: List[D64]
    var root: List[D64]
    #: the counts: the points of a sample, the cumulative probabilities
    var trials: Int
    var cumulative: List[D64]

    def __init__(out self):
        self.kind = 0
        self.engine_d = 0
        self.limit = 0
        self.seed = 0
        self.improve = QMC_AS_DRAWN
        self.first = 0
        self.place = 0
        self.n = 0
        self.d = 0
        self.paired = 0
        self.mean = List[D64]()
        self.root = List[D64]()
        self.trials = 0
        self.cumulative = List[D64]()


# ---------------------------------------------------------------- the bodies


@always_inline
def _number[W: DType](points: MutPointer[Scalar[W], MutAnyOrigin], i: Int) -> D64:
    comptime if W == DType.uint64:
        return bitcast[DType.uint64](points.unsafe_load(i))
    else:
        return dfrom_f32(bitcast[DType.float32](points.unsafe_load(i)))


@always_inline
def law_normal_at[W: DType](points: MutPointer[Scalar[W], MutAnyOrigin], engine_d: Int, i: Int, k: Int) -> D64:
    """Normal value k of point i, by the quantile (module note)."""
    var u = _number[W](points, i * engine_d + k)
    return sd_ndtri(dadd(D64_HALF, dmul(_ALMOST_ONE, dsub(u, D64_HALF))))


@always_inline
def law_pair_at[W: DType](points: MutPointer[Scalar[W], MutAnyOrigin], engine_d: Int, d: Int, i: Int, pair: Int, z: LawU64P):
    """Box and Muller's two values of coordinates 2 pair and 2 pair + 1 of point i, written to their places of the n d values at z
    (the second of an odd d's last pair is no value): one logarithm and one root a pair."""
    var one = i * engine_d + 2 * pair
    var r = dsqrt(dneg(dmul(D64_TWO, dlog(_number[W](points, one)))))
    var turn = dmul(D64_TWO, _number[W](points, one + 1))  # times pi
    z.unsafe_store(i * d + 2 * pair, dmul(r, dcospi(turn)))
    if 2 * pair + 1 < d:
        z.unsafe_store(i * d + 2 * pair + 1, dmul(r, dsinpi(turn)))


@always_inline
def law_sample_at(z: LawU64P, mean: LawU64P, root: LawU64P, rooted: Bool, d: Int, i: Int, j: Int) -> D64:
    """Coordinate j of sample i."""
    var s = D64_ZERO
    if rooted:
        for k in range(d):  # the normal values
            s = dadd(s, dmul(z.unsafe_load(i * d + k), root.unsafe_load(k * d + j)))
    else:
        s = z.unsafe_load(i * d + j)
    return dadd(s, mean.unsafe_load(j))


@always_inline
def law_table_at(tables: QmcWP, base: QmcWP, seed: UInt64, first: UInt64, trials: Int, i: Int):
    """The words of sample i's own hypercube (randstreams/qmc.mojo `latin_table`), those that no sample changes from `base`."""
    var own = rs_stream(seed, RS_TAG_LATIN)
    var call = first + UInt64(i) * UInt64(trials)
    tables.unsafe_store(i * LATIN_WORDS, rs_u32_at(own, 2 * call))
    tables.unsafe_store(i * LATIN_WORDS + 1, rs_u32_at(own, 2 * call + 1))
    for c in range(2, LATIN_WORDS):  # small-loop(a table's words)
        tables.unsafe_store(i * LATIN_WORDS + c, base.unsafe_load(c))


@always_inline
def law_count_at[GIVEN: Bool, WIDE: Bool](words: QmcWP, kind: Int, first: UInt64, trials: Int, cumulative: LawU64P, k: Int,
                                          blocks: Int, e: Int, counts: LawI32P):
    """Unit e = i blocks + b: the counts of block b of sample i's points in the k categories. GIVEN: the points are the words
    themselves, `first` of them. WIDE: the engine is a Sobol of more than 32 bits."""
    var i = e // blocks
    var b = e - i * blocks
    for j in range(k):  # the categories
        counts.unsafe_store(e * k + j, Int32(0))
    var stop = min((b + 1) * LAW_TRIALS, trials)
    comptime if GIVEN:
        stop = min(stop, Int(first) - i * trials)
    for t in range(b * LAW_TRIALS, stop):  # one block's points
        var u: D64
        comptime if GIVEN:
            u = given_at(words, i * trials + t)
        elif WIDE:
            u = sobol_wide_at[DType.uint64](words, 1, 0, first + UInt64(i * trials + t))
        else:
            if kind == QMC_LATIN:
                u = latin_at[DType.uint64](words.unsafe_offset(i * LATIN_WORDS), 0, UInt64(t))
            else:
                u = qmc_element[DType.uint64](kind, words, 1, first, i * trials + t)
        var low = 0
        var high = k - 1
        while low < high:  # small-loop(a bisection of the categories)
            var middle = (low + high) // 2
            if dlt(u, cumulative.unsafe_load(middle)):
                high = middle
            else:
                low = middle + 1
        counts.unsafe_store(e * k + low, counts.unsafe_load(e * k + low) + 1)


@always_inline
def law_total_at(counts: LawI32P, k: Int, blocks: Int, e: Int) -> D64:
    """Element e = i k + j of the answer: category j's count of sample i."""
    var i = e // k
    var total = 0
    for b in range(blocks):  # one sample's blocks
        total += Int(counts.unsafe_load((i * blocks + b) * k + e - i * k))
    return dfrom_int(total)


# ---------------------------------------------------------------- the host's cores


def _normal_host[W: DType](r: LawRun, table: QmcTable, dst: LawU64P) raises:
    var points = List[Scalar[W]](unsafe_uninit_length=r.n * r.engine_d)
    var u = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=Int(points.unsafe_ptr()))
    qmc_fill_host[W](table, r.first, r.n, u)
    if r.improve != QMC_AS_DRAWN:
        qmc_improve_host(r.improve, QiF32P(unsafe_from_address=Int(points.unsafe_ptr())), r.n, r.engine_d, r.seed, r.place)
    var up = u.unsafe_origin_cast[MutAnyOrigin]()
    var d = r.d
    var engine_d = r.engine_d
    var paired = r.paired != 0
    var rooted = len(r.root) > 0
    var mean = LawU64P(unsafe_from_address=Int(r.mean.unsafe_ptr()))
    var root = LawU64P(unsafe_from_address=Int(r.root.unsafe_ptr()))
    var z = List[UInt64](unsafe_uninit_length=r.n * d)
    var zp = LawU64P(unsafe_from_address=Int(z.unsafe_ptr()))
    var n = r.n
    var tasks = max(host_predict_task_count_work(n, n * d * (64 + d)), 1)
    var chunk = host_predict_chunk(n, tasks)

    def task(t: Int) {imm up, imm zp, imm mean, imm root, imm dst, imm n, imm d, imm engine_d, imm paired, imm rooted, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # this task's samples
            if paired:
                for pair in range((d + 1) // 2):  # the pairs of normal values
                    law_pair_at[W](up, engine_d, d, i, pair, zp)
            else:
                for k in range(d):  # the normal values
                    zp.unsafe_store(i * d + k, law_normal_at[W](up, engine_d, i, k))
            for j in range(d):  # the coordinates
                dst.unsafe_store(i * d + j, law_sample_at(zp, mean, root, rooted, d, i, j))

    host_parallelize(task, tasks)
    _ = len(points) + len(z) + len(r.mean) + len(r.root)  # read through their pointers


def _counts_host[GIVEN: Bool, WIDE: Bool = False](r: LawRun, table: QmcTable, dst: LawU64P) raises:
    var n = r.n
    var k = len(r.cumulative)
    var trials = r.trials
    var blocks = max((trials + LAW_TRIALS - 1) // LAW_TRIALS, 1)
    var base = table.at()
    var words = base
    var tables = List[UInt32]()
    if r.kind == QMC_LATIN:
        tables = List[UInt32](unsafe_uninit_length=n * LATIN_WORDS)
        words = QmcWP(unsafe_from_address=Int(tables.unsafe_ptr()))
        for i in range(n):  # five words a sample, beside its n_trials points
            law_table_at(words, base, r.seed, r.first, trials, i)
    var counts = List[Int32](unsafe_uninit_length=n * blocks * k)
    var cp = LawI32P(unsafe_from_address=Int(counts.unsafe_ptr()))
    var cumulative = LawU64P(unsafe_from_address=Int(r.cumulative.unsafe_ptr()))
    var units = n * blocks
    var kind = r.kind
    var first = r.limit if GIVEN else r.first
    var tasks = max(host_predict_task_count_work(units, n * max(trials, 1) * 32), 1)
    var chunk = host_predict_chunk(units, tasks)

    def task(t: Int) {imm words, imm kind, imm first, imm trials, imm cumulative, imm k, imm blocks, imm cp, imm units, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, units)):  # this task's blocks
            law_count_at[GIVEN, WIDE](words, kind, first, trials, cumulative, k, blocks, e, cp)

    host_parallelize(task, tasks)
    var cells = n * k
    var sums = max(host_predict_task_count_work(cells, cells * blocks), 1)
    var piece = host_predict_chunk(cells, sums)

    def total(t: Int) {imm cp, imm k, imm blocks, imm dst, imm cells, imm piece}:
        for e in range(t * piece, min((t + 1) * piece, cells)):  # this task's counts
            dst.unsafe_store(e, law_total_at(cp, k, blocks, e))

    host_parallelize(total, sums)
    _ = len(counts) + len(tables) + table.size() + len(r.cumulative)  # read through their pointers


def _admit(r: LawRun, table: QmcTable) raises:
    if r.kind != QMC_LATIN and r.kind != QMC_GIVEN:
        qmc_table_check(r.kind, r.engine_d, table.size())
        qmc_admit(r.limit, r.first, r.n * r.trials if len(r.cumulative) > 0 else r.n)


def law_run_host(r: LawRun, table: QmcTable, dst: LawU64P) raises:
    """The n samples as float64 words at dst (n d of the normal law, n k counts); `table` the engine's words."""
    _admit(r, table)
    if r.n < 1:
        return
    if len(r.cumulative) > 0:
        if r.kind == QMC_GIVEN:
            _counts_host[True](r, table, dst)
        elif table.wide():
            _counts_host[False, True](r, table, dst)
        else:
            _counts_host[False](r, table, dst)
    elif r.improve == QMC_AS_DRAWN:
        _normal_host[DType.uint64](r, table, dst)
    else:
        _normal_host[DType.float32](r, table, dst)


# ---------------------------------------------------------------- the device


def law_normal_kernel[W: DType](points: MutPointer[Scalar[W], MutAnyOrigin], z: LawU64P, engine_d: Int32, d: Int32,
                                count: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    var i = e // Int(d)
    z.unsafe_store(e, law_normal_at[W](points, Int(engine_d), i, e - i * Int(d)))


def law_pair_kernel[W: DType](points: MutPointer[Scalar[W], MutAnyOrigin], z: LawU64P, engine_d: Int32, d: Int32,
                              pairs: Int32, count: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    var i = e // Int(pairs)
    law_pair_at[W](points, Int(engine_d), Int(d), i, e - i * Int(pairs), z)


def law_sample_kernel(z: LawU64P, mean: LawU64P, root: LawU64P, dst: LawU64P, rooted: Int32, d: Int32, count: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    var i = e // Int(d)
    dst.unsafe_store(e, law_sample_at(z, mean, root, rooted != 0, Int(d), i, e - i * Int(d)))


def law_table_kernel(tables: QmcWP, base: QmcWP, seed: UInt64, first: UInt64, trials: Int64, n: Int64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    law_table_at(tables, base, seed, first, Int(trials), i)


def law_count_kernel[GIVEN: Bool, WIDE: Bool](words: QmcWP, cumulative: LawU64P, counts: LawI32P, kind: Int32,
                                              first: UInt64, trials: Int64, k: Int32, blocks: Int64, units: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(units):
        return
    law_count_at[GIVEN, WIDE](words, Int(kind), first, Int(trials), cumulative, Int(k), Int(blocks), e, counts)


def law_total_kernel(counts: LawI32P, dst: LawU64P, k: Int32, blocks: Int64, cells: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(cells):
        return
    dst.unsafe_store(e, law_total_at(counts, Int(k), Int(blocks), e))


@always_inline
def _groups(count: Int) -> Int:
    return max((count + LAW_TPB - 1) // LAW_TPB, 1)


def _words_up(ctx: DeviceContext, words: List[UInt64]) raises -> DeviceBuffer[DType.uint64]:
    """The words on the device (one unread word for none)."""
    var buf = ctx.enqueue_create_buffer[DType.uint64](max(len(words), 1))
    if len(words) > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=words.unsafe_ptr())
    return buf^


def _normal_device[W: DType](ctx: DeviceContext, r: LawRun, table: QmcTable, dst: LawU64P) raises:
    var points = ctx.enqueue_create_buffer[W](r.n * r.engine_d)
    var up = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=Int(points.unsafe_ptr()))
    qmc_fill_device[W](ctx, table, r.first, r.n, up)
    if r.improve != QMC_AS_DRAWN:
        qmc_improve_device(ctx, r.improve, QiF32P(unsafe_from_address=Int(points.unsafe_ptr())), r.n, r.engine_d, r.seed,
                           r.place)
    var count = r.n * r.d
    var z = ctx.enqueue_create_buffer[DType.uint64](count)
    var mean = _words_up(ctx, r.mean)
    var root = _words_up(ctx, r.root)
    if r.paired != 0:
        var pairs = (r.d + 1) // 2  # of a point
        ctx.enqueue_function[law_pair_kernel[W]](
            up, z.unsafe_ptr(), Int32(r.engine_d), Int32(r.d), Int32(pairs), Int64(r.n * pairs),
            grid_dim=(_groups(r.n * pairs), 1, 1), block_dim=(LAW_TPB, 1, 1))
    else:
        ctx.enqueue_function[law_normal_kernel[W]](
            up, z.unsafe_ptr(), Int32(r.engine_d), Int32(r.d), Int64(count),
            grid_dim=(_groups(count), 1, 1), block_dim=(LAW_TPB, 1, 1))
    ctx.enqueue_function[law_sample_kernel](
        z.unsafe_ptr(), mean.unsafe_ptr(), root.unsafe_ptr(), dst, Int32(1 if len(r.root) > 0 else 0),
        Int32(r.d), Int64(count), grid_dim=(_groups(count), 1, 1), block_dim=(LAW_TPB, 1, 1))
    ctx.synchronize()
    _ = points^
    _ = z^
    _ = mean^
    _ = root^


def _counts_device[GIVEN: Bool, WIDE: Bool = False](ctx: DeviceContext, r: LawRun, table: QmcTable,
                                                    dst: LawU64P) raises:
    var n = r.n
    var k = len(r.cumulative)
    var blocks = max((r.trials + LAW_TRIALS - 1) // LAW_TRIALS, 1)
    var sent = table.on(ctx)
    var latin = r.kind == QMC_LATIN
    var tables = ctx.enqueue_create_buffer[DType.uint32](n * LATIN_WORDS if latin else 1)
    var words = tables.copy() if latin else sent.words.copy()  # the buffer the counts read, not its words
    if latin:
        ctx.enqueue_function[law_table_kernel](
            tables.unsafe_ptr(), sent.words.unsafe_ptr(), r.seed, r.first, Int64(r.trials), Int64(n),
            grid_dim=(_groups(n), 1, 1), block_dim=(LAW_TPB, 1, 1))
    var cumulative = _words_up(ctx, r.cumulative)
    var units = n * blocks
    var counts = ctx.enqueue_create_buffer[DType.int32](units * k)
    ctx.enqueue_function[law_count_kernel[GIVEN, WIDE]](
        words.unsafe_ptr(), cumulative.unsafe_ptr(), counts.unsafe_ptr(), Int32(r.kind), r.limit if GIVEN else r.first, Int64(r.trials),
        Int32(k), Int64(blocks), Int64(units), grid_dim=(_groups(units), 1, 1), block_dim=(LAW_TPB, 1, 1))
    ctx.enqueue_function[law_total_kernel](
        counts.unsafe_ptr(), dst, Int32(k), Int64(blocks), Int64(n * k),
        grid_dim=(_groups(n * k), 1, 1), block_dim=(LAW_TPB, 1, 1))
    ctx.synchronize()
    _ = sent^
    _ = tables^
    _ = words^
    _ = cumulative^
    _ = counts^


def law_run_device(ctx: DeviceContext, r: LawRun, table: QmcTable, dst: LawU64P) raises:
    """`law_run_host` in kernels: the law's parameters go up once, the samples come back once; the engine's table is there."""
    _admit(r, table)
    if r.n < 1:
        return
    var counting = len(r.cumulative) > 0
    var total = r.n * (len(r.cumulative) if counting else r.d)
    var out_buf = ctx.enqueue_create_buffer[DType.uint64](total)
    var there = LawU64P(unsafe_from_address=Int(out_buf.unsafe_ptr()))
    if counting and r.kind == QMC_GIVEN:
        _counts_device[True](ctx, r, table, there)
    elif counting and table.wide():
        _counts_device[False, True](ctx, r, table, there)
    elif counting:
        _counts_device[False](ctx, r, table, there)
    elif r.improve == QMC_AS_DRAWN:
        _normal_device[DType.uint64](ctx, r, table, there)
    else:
        _normal_device[DType.float32](ctx, r, table, there)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(dst)), src_buf=out_buf)
    ctx.synchronize()
    _ = out_buf^
