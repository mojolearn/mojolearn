# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of RandomStream's parameterised draws (lane w530-t18, task T18): beta, binomial, poisson, standard_t,
lognormal, dirichlet, multivariate_normal and choice, with NumPy Generator's names (randstreams/stream_member.mojo
admits the call and builds one `RsDraw`; contract: randstreams/INTERFACE.md "Parameterised draws").

ONE BODY, TWO COLUMNS. The samplers are randstreams/stream.mojo's (rs_beta_at, rs_binomial_at, rs_poisson_at,
rs_standard_t_at, rs_lognormal_value, rs_dirichlet_row, rs_mvn_cell, rs_cdf_index, rs_weighted_key, rs_integer_at,
rs_permutation_walk). The unit bodies below call them; the host column runs units on the host cores
(`host_parallelize`) and the device column (randstreams/device.mojo `rsd_run_device`) runs one unit per thread, with
the draw kind a COMPILE-TIME parameter of the kernel (AGENTS.md part 6: no kernel chooses among float formulas by a
run-time code). Draw e of a call is a pure function of (seed, the call's stream id, e) and the parameters at e's
broadcast position: no thread count, launch geometry or chunking moves a bit.

BROADCASTING. A parameter is held as float32 words with (rows, cols): a vector is (1, n), a scalar (1, 1), a matrix
its own. The output's last axis has `oc` cells and its second-last `orows`; output element e reads parameter element
`(i if rows > 1 else 0) * cols + (j if cols > 1 else 0)` with j = e mod oc and i = (e div oc) mod orows (NumPy's
alignment from the last axis; the shapes were checked at admission, randstreams/stream_admit.mojo `rs_broadcast`).
Two integer divisions per element, paid by these draws only. A call with a parameter of three or more dimensions
(lane w560-array-params: its rank reaches the member) runs the WIDE units instead (a compile-time parameter of the
unit and the kernel, so every other call pays nothing for it): `RsDraw.axes` holds the output's extents and each
parameter's element strides per output axis (0 on an axis it broadcasts along), and output element e reads the
parameter element its index names (`rsd_at_wide`: one division per output axis). The parameters stay their own size
(audit w560a: they were laid out to the output's shape on the host, an output-sized host pass on the GPU path).

HOISTED PER PARAMETER ELEMENT (AGENTS.md "Care"): the gamma consts (d, c) of each shape (beta's a and b, standard_t's
df / 2) and the Poisson consts of each lam are computed once per parameter element at admission (`c0`, `c1`) and read
by index, so a scalar parameter costs one computation per call. The binomial's set-up depends on n and p together and
is the sampler's own, per draw.

THE FACTOR AND THE TABLES (multivariate_normal's k x k factor, choice's cumulative table and log weights) are computed
ONCE per call on the host in this family's one body (stream_member.mojo) and handed to the units as float32 words, so
every column reads the same words (as rs_gamma_consts is): they are a call's parameter preparation, not a draw.
No module state.
"""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_sort64 import host_sort_ids64
from randstreams.stream import (
    RandStream,
    rs_stream,
    rs_stream_words,
    rs_block,
    rs_u32_at,
    rs_unit,
    rs_normal_words,
    rs_integer_at,
    rs_permutation_walk,
    rs_beta_at,
    rs_binomial_at,
    rs_poisson_at,
    rs_standard_t_at,
    rs_lognormal_value,
    rs_dirichlet_row,
    rs_mvn_cell,
    rs_cdf_index,
    rs_weighted_key,
)
from randstreams.fill import rs_fill_host, RS_NORMAL, RsF32P, RsI64P

#: element kinds (a compile-time parameter of the unit and the kernel)
comptime RSD_BETA = 1
comptime RSD_BINOMIAL = 2
comptime RSD_POISSON = 3
comptime RSD_STANDARD_T = 4
comptime RSD_LOGNORMAL = 5
comptime RSD_CHOICE_INT = 6     # choice(replace=True, p=None): integers in [0, pop)
comptime RSD_CHOICE_CDF = 7     # choice(replace=True, p): the cumulative table's bisection
comptime RSD_CHOICE_PERM = 8    # choice(replace=False, p=None): the first draws of the permutation of [0, pop)
#: operations of one RsDraw
comptime RSD_OP_ELEMENT = 1     # one output element per unit (lognormal: two, one Philox block)
comptime RSD_OP_DIRICHLET = 2   # one row of k cells per unit
comptime RSD_OP_MVN = 3         # the normal fill of rows x k, then one output cell per unit
comptime RSD_OP_WEIGHTED = 4    # choice(replace=False, p): one key per population entry, a stable sort, the first `take`
#: words per parameter element of the hoisted consts
comptime RSD_GAMMA_WORDS = 2
comptime RSD_POISSON_WORDS = 8

comptime RsU32P = MutPointer[UInt32, MutAnyOrigin]
comptime RsU64P = MutPointer[UInt64, MutAnyOrigin]

comptime RSD_TPB = 256


struct RsDraw(Movable):
    """One parameterised draw (module note): the operation, the stream, the output sizes, the parameters, the
    hoisted consts and tables, and the host output buffers (the caller owns them; named again after the run)."""
    var op: Int
    var kind: Int
    var n: Int          # output elements (OP_ELEMENT), rows (DIRICHLET, MVN), population entries (WEIGHTED)
    var seed: UInt64
    var stream: UInt64
    var oc: Int
    var orows: Int
    var p0: List[Float32]
    var r0: Int
    var k0: Int
    var p1: List[Float32]
    var r1: Int
    var k1: Int
    var c0: List[Float32]
    var c1: List[Float32]
    # (audit w560a) THE WIDE FORM (module note BROADCASTING): empty for a call of scalars, vectors and matrices; for a
    # call with a parameter of three or more dimensions [R, the output's R extents, p0's R element strides, p1's R
    # element strides] (1 + 3R words, parameter-sized), read by the WIDE units
    var axes: List[Int64]
    var pop: UInt64     # choice: the population size
    var h: Int          # choice without replacement: the Feistel half width
    var k: Int          # dirichlet / multivariate_normal: the row width
    var take: Int       # choice(replace=False, p): the indices kept
    var gather: List[UInt64]   # choice of an array: its elements in its own type, packed, gathered by the indices
    var esize: Int      # (audit w560a) the bytes of one element of `gather` and of the answer: 8, 4, 2 or 1
    var outer: Int
    var inner: Int
    var outf: Int       # float32 output (host address)
    var outi: Int       # int64 output: the counts, or choice's indices
    var outw: Int       # choice of an array: the gathered elements (esize bytes each, a's own type)

    def __init__(out self, op: Int, kind: Int, n: Int, seed: UInt64, stream: UInt64):
        self.op = op
        self.kind = kind
        self.n = n
        self.seed = seed
        self.stream = stream
        self.oc = 1
        self.orows = 1
        self.p0 = List[Float32]()
        self.r0 = 1
        self.k0 = 1
        self.p1 = List[Float32]()
        self.r1 = 1
        self.k1 = 1
        self.c0 = List[Float32]()
        self.c1 = List[Float32]()
        self.axes = List[Int64]()
        self.pop = 1
        self.h = 1
        self.k = 0
        self.take = 0
        self.gather = List[UInt64]()
        self.esize = 8
        self.outer = 1
        self.inner = 1
        self.outf = 0
        self.outi = 0
        self.outw = 0

    def rs(self) -> RandStream:
        return rs_stream(self.seed, self.stream)

    def index_count(self) -> Int:
        """The int64 indices a choice computes (the gather's `m`), or the counts of a count draw."""
        if self.op == RSD_OP_WEIGHTED:
            return self.take
        return self.n

    def gathered(self) -> Int:
        """The gathered words of a choice of an array (outer x m x inner), 0 for a choice of an int."""
        if len(self.gather) == 0:
            return 0
        return self.outer * self.index_count() * self.inner


@always_inline
def rsd_ptr(address: Int) -> RsF32P:
    return RsF32P(unsafe_from_address=address)


@always_inline
def rsd_list_ptr(values: List[Float32]) -> RsF32P:
    """The address of a parameter list (a list of no element gives a dangling address that no unit reads)."""
    return RsF32P(unsafe_from_address=Int(values.unsafe_ptr()))


# ---------------------------------------------------------------- the unit bodies (one per operation)


@always_inline
def rsd_at(e: Int, oc: Int, orows: Int, r: Int, k: Int) -> Int:
    """The broadcast position of output element e in a parameter of (r, k) (module note BROADCASTING)."""
    var j = e % oc
    var i = (e // oc) % orows
    return (i if r > 1 else 0) * k + (j if k > 1 else 0)


@always_inline
def rsd_at_wide(e: Int, axes: RsI64P, which: Int) -> Int:
    """The broadcast position of output element e in parameter `which` (0 or 1) of a WIDE call (module note
    BROADCASTING; `RsDraw.axes`: [R, R output extents, p0's R strides, p1's R strides]): e's index on each output axis,
    last axis first, times the parameter's stride on it (0 where it broadcasts). One division per output axis."""
    var r = Int(axes[unsafe_offset=0])
    var rest = e
    var at = 0
    var strides = 1 + r + which * r
    for ax in range(r - 1, -1, -1):  # small-loop(the output's axes)
        var extent = Int(axes[unsafe_offset=1 + ax])
        at += (rest % extent) * Int(axes[unsafe_offset=strides + ax])
        rest //= extent
    return at


@always_inline
def _rsd_pos[WIDE: Bool](e: Int, oc: Int, orows: Int, r: Int, k: Int, axes: RsI64P, which: Int) -> Int:
    """`rsd_at`, or `rsd_at_wide` in the WIDE units (a compile-time choice: nothing per element for either)."""
    comptime if WIDE:
        return rsd_at_wide(e, axes, which)
    else:
        return rsd_at(e, oc, orows, r, k)


@always_inline
def rsd_element_unit[KIND: Int, WIDE: Bool](dst: RsF32P, dsti: RsI64P, n: Int, s: RandStream, oc: Int, orows: Int,
                                            p0: RsF32P, r0: Int, k0: Int, p1: RsF32P, r1: Int, k1: Int, c0: RsF32P,
                                            c1: RsF32P, pop: UInt64, h: Int, axes: RsI64P, unit: Int):
    """THE ONE BODY of an element draw: unit `unit` writes output element `unit` (lognormal: elements 2 unit and
    2 unit + 1, the two normals of Philox block `unit`). WIDE (audit w560a): a call with a parameter of three or more
    dimensions, its positions read through `axes` (module note BROADCASTING)."""
    comptime if KIND == RSD_LOGNORMAL:
        var w = rs_block(s, UInt64(unit))
        var e0 = 2 * unit
        if e0 < n:
            var a0 = _rsd_pos[WIDE](e0, oc, orows, r0, k0, axes, 0)
            var a1 = _rsd_pos[WIDE](e0, oc, orows, r1, k1, axes, 1)
            dst[unsafe_offset=e0] = rs_lognormal_value(rs_normal_words(w[0], w[1]), p0[unsafe_offset=a0], p1[unsafe_offset=a1])
        var e1 = e0 + 1
        if e1 < n:
            var b0 = _rsd_pos[WIDE](e1, oc, orows, r0, k0, axes, 0)
            var b1 = _rsd_pos[WIDE](e1, oc, orows, r1, k1, axes, 1)
            dst[unsafe_offset=e1] = rs_lognormal_value(rs_normal_words(w[2], w[3]), p0[unsafe_offset=b0], p1[unsafe_offset=b1])
        return
    if unit >= n:
        return
    var i = UInt64(unit)
    comptime if KIND == RSD_BETA:
        var a0 = _rsd_pos[WIDE](unit, oc, orows, r0, k0, axes, 0)
        var a1 = _rsd_pos[WIDE](unit, oc, orows, r1, k1, axes, 1)
        dst[unsafe_offset=unit] = rs_beta_at(s, i, p0[unsafe_offset=a0], p1[unsafe_offset=a1], c0[unsafe_offset=2 * a0], c0[unsafe_offset=2 * a0 + 1], c1[unsafe_offset=2 * a1], c1[unsafe_offset=2 * a1 + 1])
    elif KIND == RSD_STANDARD_T:
        var a0 = _rsd_pos[WIDE](unit, oc, orows, r0, k0, axes, 0)
        dst[unsafe_offset=unit] = rs_standard_t_at(s, i, p0[unsafe_offset=a0], c0[unsafe_offset=2 * a0], c0[unsafe_offset=2 * a0 + 1])
    elif KIND == RSD_POISSON:
        var a0 = _rsd_pos[WIDE](unit, oc, orows, r0, k0, axes, 0)
        var b = 8 * a0
        var k8 = SIMD[DType.float32, 8](c0[unsafe_offset=b], c0[unsafe_offset=b + 1], c0[unsafe_offset=b + 2], c0[unsafe_offset=b + 3], c0[unsafe_offset=b + 4], c0[unsafe_offset=b + 5], c0[unsafe_offset=b + 6],
                                        c0[unsafe_offset=b + 7])
        dsti[unsafe_offset=unit] = rs_poisson_at(s, i, p0[unsafe_offset=a0], k8)
    elif KIND == RSD_BINOMIAL:
        var a0 = _rsd_pos[WIDE](unit, oc, orows, r0, k0, axes, 0)
        var a1 = _rsd_pos[WIDE](unit, oc, orows, r1, k1, axes, 1)
        dsti[unsafe_offset=unit] = rs_binomial_at(s, i, Int64(Int(p0[unsafe_offset=a0])), p1[unsafe_offset=a1])  # n: an exact float32 integer below 2^24
    elif KIND == RSD_CHOICE_INT:
        dsti[unsafe_offset=unit] = rs_integer_at(s, i, Int64(0), pop)
    elif KIND == RSD_CHOICE_CDF:
        dsti[unsafe_offset=unit] = Int64(rs_cdf_index(p0, Int(pop), rs_unit(rs_u32_at(s, i))))
    elif KIND == RSD_CHOICE_PERM:
        dsti[unsafe_offset=unit] = rs_permutation_walk(s, pop, h, i).cast[DType.int64]()


@always_inline
def rsd_dirichlet_unit(dst: RsF32P, rows: Int, k: Int, s: RandStream, alpha: RsF32P, consts: RsF32P, unit: Int):
    """THE ONE BODY of a Dirichlet row: row `unit` of the output (rows x k)."""
    if unit >= rows:
        return
    rs_dirichlet_row(s, UInt64(unit), k, alpha, consts, 1, dst.unsafe_offset(unit * k))


@always_inline
def rsd_mvn_unit(dst: RsF32P, cells: Int, k: Int, mean: RsF32P, factor: RsF32P, z: RsF32P, unit: Int):
    """THE ONE BODY of a multivariate normal cell: output cell `unit` of rows x k."""
    if unit >= cells:
        return
    dst[unsafe_offset=unit] = rs_mvn_cell(unit, k, mean, factor, z)


@always_inline
def rsd_key_unit(keys: RsU32P, vals: RsU32P, pop: Int, s: RandStream, logp: RsF32P, unit: Int):
    """THE ONE BODY of a weighted key: population entry `unit`'s sort key (its u32 draw `unit`) and its index."""
    if unit >= pop:
        return
    keys[unsafe_offset=unit] = rs_weighted_key(rs_u32_at(s, UInt64(unit)), logp[unsafe_offset=unit])
    vals[unsafe_offset=unit] = UInt32(unit)


@always_inline
def rsd_gather_unit[SIZE: Int](dst: RsU64P, total: Int, m: Int, inner: Int, popsz: Int, idx: RsI64P, src: RsU64P,
                               unit: Int):
    """THE ONE BODY of choice's take: output element `unit` = (o, q, t) of outer x m x inner is a's element
    (o, idx[q], t) of outer x popsz x inner (NumPy's a.take(idx, axis)); elements of SIZE bytes moved as bits (a's
    own element type, audit w560a: the answer is written in it here, on the column that draws, never narrowed after
    on the host), so float64 needs no device float64."""
    if unit >= total:
        return
    var t = unit % inner
    var oq = unit // inner
    var q = oq % m
    var o = oq // m
    var at = (o * popsz + Int(idx[unsafe_offset=q])) * inner + t
    comptime if SIZE == 8:
        dst[unsafe_offset=unit] = src[unsafe_offset=at]
    elif SIZE == 4:
        dst.unsafe_bitcast[UInt32]()[unsafe_offset=unit] = src.unsafe_bitcast[UInt32]()[unsafe_offset=at]
    elif SIZE == 2:
        dst.unsafe_bitcast[UInt16]()[unsafe_offset=unit] = src.unsafe_bitcast[UInt16]()[unsafe_offset=at]
    else:
        dst.unsafe_bitcast[UInt8]()[unsafe_offset=unit] = src.unsafe_bitcast[UInt8]()[unsafe_offset=at]


# ---------------------------------------------------------------- the device kernels (one unit per thread)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _stream_of(s0: Int32, s1: Int32, s2: Int32, s3: Int32) -> RandStream:
    return rs_stream_words(
        s0.cast[DType.uint32](), s1.cast[DType.uint32](), s2.cast[DType.uint32](), s3.cast[DType.uint32]()
    )


def rsd_element_kernel[KIND: Int, WIDE: Bool](dst: RsF32P, dsti: RsI64P, n: Int64, units: Int64, s0: Int32,
                                              s1: Int32, s2: Int32, s3: Int32, oc: Int64, orows: Int64, p0: RsF32P,
                                              r0: Int64, k0: Int64, p1: RsF32P, r1: Int64, k1: Int64, c0: RsF32P,
                                              c1: RsF32P, pop: Int64, h: Int32, axes: RsI64P):
    var u = _tid()
    if u >= Int(units):
        return
    rsd_element_unit[KIND, WIDE](dst, dsti, Int(n), _stream_of(s0, s1, s2, s3), Int(oc), Int(orows), p0, Int(r0),
                                 Int(k0), p1, Int(r1), Int(k1), c0, c1, pop.cast[DType.uint64](), Int(h), axes, u)


def rsd_dirichlet_kernel(dst: RsF32P, rows: Int64, k: Int64, s0: Int32, s1: Int32, s2: Int32, s3: Int32,
                         alpha: RsF32P, consts: RsF32P):
    rsd_dirichlet_unit(dst, Int(rows), Int(k), _stream_of(s0, s1, s2, s3), alpha, consts, _tid())


def rsd_mvn_kernel(dst: RsF32P, cells: Int64, k: Int64, mean: RsF32P, factor: RsF32P, z: RsF32P):
    rsd_mvn_unit(dst, Int(cells), Int(k), mean, factor, z, _tid())


def rsd_key_kernel(keys: RsU32P, vals: RsU32P, pop: Int64, s0: Int32, s1: Int32, s2: Int32, s3: Int32,
                   logp: RsF32P):
    rsd_key_unit(keys, vals, Int(pop), _stream_of(s0, s1, s2, s3), logp, _tid())


def rsd_widen_kernel(dst: RsI64P, vals: RsU32P, take: Int64):
    """The first `take` sorted indices as int64 (choice's indices)."""
    var u = _tid()
    if u < Int(take):
        dst[unsafe_offset=u] = Int64(Int(vals[unsafe_offset=u]))


def rsd_gather_kernel[SIZE: Int](dst: RsU64P, total: Int64, m: Int64, inner: Int64, popsz: Int64, idx: RsI64P,
                                 src: RsU64P):
    rsd_gather_unit[SIZE](dst, Int(total), Int(m), Int(inner), Int(popsz), idx, src, _tid())


@always_inline
def rsd_grid(units: Int) -> Int:
    return (units + RSD_TPB - 1) // RSD_TPB


@always_inline
def rsd_word(x: UInt32) -> Int32:
    return x.cast[DType.int32]()


@always_inline
def rsd_element_units(q: RsDraw) -> Int:
    """The units of an element draw: one per element, lognormal one per pair."""
    if q.kind == RSD_LOGNORMAL:
        return (q.n + 1) // 2
    return q.n


# ---------------------------------------------------------------- the host column


def _rsd_tasks(units: Int, work_per_unit: Int) -> Int:
    var tasks = host_predict_task_count_work(units, units * work_per_unit)
    return tasks if tasks >= 1 else 1


def _rsd_element_host[KIND: Int](q: RsDraw) raises:
    var units = rsd_element_units(q)
    if units <= 0:
        return
    var tasks = _rsd_tasks(units, 64)
    var chunk = host_predict_chunk(units, tasks)
    var dst = rsd_ptr(q.outf)
    var dsti = RsI64P(unsafe_from_address=q.outi)
    var n = q.n
    var s = q.rs()
    var oc = q.oc
    var orows = q.orows
    var p0 = rsd_list_ptr(q.p0)
    var r0 = q.r0
    var k0 = q.k0
    var p1 = rsd_list_ptr(q.p1)
    var r1 = q.r1
    var k1 = q.k1
    var c0 = rsd_list_ptr(q.c0)
    var c1 = rsd_list_ptr(q.c1)
    var pop = q.pop
    var h = q.h
    var axes = RsI64P(unsafe_from_address=Int(q.axes.unsafe_ptr()))

    def task(t: Int) {imm dst, imm dsti, imm n, imm s, imm oc, imm orows, imm p0, imm r0, imm k0, imm p1, imm r1,
                      imm k1, imm c0, imm c1, imm pop, imm h, imm axes, imm units, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # this task's units
            rsd_element_unit[KIND, False](dst, dsti, n, s, oc, orows, p0, r0, k0, p1, r1, k1, c0, c1, pop, h, axes,
                                          u)

    def task_wide(t: Int) {imm dst, imm dsti, imm n, imm s, imm oc, imm orows, imm p0, imm r0, imm k0, imm p1,
                           imm r1, imm k1, imm c0, imm c1, imm pop, imm h, imm axes, imm units, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # this task's units
            rsd_element_unit[KIND, True](dst, dsti, n, s, oc, orows, p0, r0, k0, p1, r1, k1, c0, c1, pop, h, axes,
                                         u)

    if len(q.axes) > 0:
        host_parallelize(task_wide, tasks)  # (audit w560a) a parameter of three or more dimensions
    else:
        host_parallelize(task, tasks)
    _ = len(q.axes)  # the axes words, read by the tasks: alive past them


def _rsd_dirichlet_host(q: RsDraw) raises:
    var rows = q.n
    if rows <= 0 or q.k <= 0:
        return
    var tasks = _rsd_tasks(rows, 64 * q.k)
    var chunk = host_predict_chunk(rows, tasks)
    var dst = rsd_ptr(q.outf)
    var k = q.k
    var s = q.rs()
    var alpha = rsd_list_ptr(q.p0)
    var consts = rsd_list_ptr(q.c0)

    def task(t: Int) {imm dst, imm rows, imm k, imm s, imm alpha, imm consts, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, rows)):  # this task's rows
            rsd_dirichlet_unit(dst, rows, k, s, alpha, consts, u)

    host_parallelize(task, tasks)


def _rsd_mvn_host(q: RsDraw) raises:
    """The standard normals of the rows (draws 0 .. rows * k - 1 of the call's stream: the normal fill, the family's
    one normal body), then one output cell per unit."""
    var cells = q.n * q.k
    if cells <= 0:
        return
    var z = List[Float32](unsafe_uninit_length=cells)
    rs_fill_host(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(z.unsafe_ptr())), cells, q.rs(),
                 UInt64(0), RS_NORMAL, Float32(0.0), Float32(1.0))
    var tasks = _rsd_tasks(cells, 2 * q.k)
    var chunk = host_predict_chunk(cells, tasks)
    var dst = rsd_ptr(q.outf)
    var k = q.k
    var mean = rsd_list_ptr(q.p0)
    var factor = rsd_list_ptr(q.p1)
    var zp = rsd_list_ptr(z)

    def task(t: Int) {imm dst, imm cells, imm k, imm mean, imm factor, imm zp, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, cells)):  # this task's cells
            rsd_mvn_unit(dst, cells, k, mean, factor, zp, u)

    host_parallelize(task, tasks)
    _ = len(z)  # read through its address above


def _rsd_weighted_host(q: RsDraw) raises:
    """Every population entry's key (parallel), then the stable order by (key, index) (core/host_sort64.mojo, the
    host's parallel stable sort; the device column's stable radix sort gives the same order: (key, index) is a total
    order), the first `take` indices."""
    var pop = q.n
    var keys = List[UInt32](unsafe_uninit_length=pop)
    var vals = List[UInt32](unsafe_uninit_length=pop)
    var kp = RsU32P(unsafe_from_address=Int(keys.unsafe_ptr()))
    var vp = RsU32P(unsafe_from_address=Int(vals.unsafe_ptr()))
    var s = q.rs()
    var logp = rsd_list_ptr(q.p0)
    var wide = List[Float64](unsafe_uninit_length=pop)
    var wp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(wide.unsafe_ptr()))
    var tasks = _rsd_tasks(pop, 16)
    var chunk = host_predict_chunk(pop, tasks)

    def task(t: Int) {imm kp, imm vp, imm wp, imm pop, imm s, imm logp, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, pop)):  # this task's entries
            rsd_key_unit(kp, vp, pop, s, logp, u)
            wp[unsafe_offset=u] = Float64(Int(kp[unsafe_offset=u]))  # exact: the host sort's key form

    host_parallelize(task, tasks)
    var order = host_sort_ids64(wp, pop)
    var dsti = RsI64P(unsafe_from_address=q.outi)
    var op = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(order.unsafe_ptr()))
    var take = q.take
    var tchunk = host_predict_chunk(take, tasks) if take > 0 else 1

    def keep(t: Int) {imm dsti, imm op, imm take, imm tchunk}:
        for u in range(t * tchunk, min((t + 1) * tchunk, take)):  # this task's kept indices
            dsti[unsafe_offset=u] = Int64(op[unsafe_offset=u])

    if take > 0:
        host_parallelize(keep, tasks)
    _ = len(order)
    _ = len(keys)
    _ = len(vals)
    _ = len(wide)


def _rsd_gather_host(q: RsDraw) raises:
    var total = q.gathered()
    if total == 0:
        return
    var m = q.index_count()
    var tasks = _rsd_tasks(total, 1)
    var chunk = host_predict_chunk(total, tasks)
    var dst = RsU64P(unsafe_from_address=q.outw)
    var inner = q.inner
    var popsz = Int(q.pop)
    var idx = RsI64P(unsafe_from_address=q.outi)
    var src = RsU64P(unsafe_from_address=Int(q.gather.unsafe_ptr()))

    def task8(t: Int) {imm dst, imm total, imm m, imm inner, imm popsz, imm idx, imm src, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, total)):  # this task's elements
            rsd_gather_unit[8](dst, total, m, inner, popsz, idx, src, u)

    def task4(t: Int) {imm dst, imm total, imm m, imm inner, imm popsz, imm idx, imm src, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, total)):  # this task's elements
            rsd_gather_unit[4](dst, total, m, inner, popsz, idx, src, u)

    def task2(t: Int) {imm dst, imm total, imm m, imm inner, imm popsz, imm idx, imm src, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, total)):  # this task's elements
            rsd_gather_unit[2](dst, total, m, inner, popsz, idx, src, u)

    def task1(t: Int) {imm dst, imm total, imm m, imm inner, imm popsz, imm idx, imm src, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, total)):  # this task's elements
            rsd_gather_unit[1](dst, total, m, inner, popsz, idx, src, u)

    # (audit w560a) a's element size, chosen once per call (the units' copy is compile-time)
    if q.esize == 4:
        host_parallelize(task4, tasks)
    elif q.esize == 2:
        host_parallelize(task2, tasks)
    elif q.esize == 1:
        host_parallelize(task1, tasks)
    else:
        host_parallelize(task8, tasks)
    _ = len(q.gather)  # a's elements, read by the tasks: alive past them


def rsd_run_host(q: RsDraw) raises:
    """RUN of one parameterised draw on the host column (the host cores)."""
    if q.op == RSD_OP_ELEMENT:
        if q.kind == RSD_BETA:
            _rsd_element_host[RSD_BETA](q)
        elif q.kind == RSD_BINOMIAL:
            _rsd_element_host[RSD_BINOMIAL](q)
        elif q.kind == RSD_POISSON:
            _rsd_element_host[RSD_POISSON](q)
        elif q.kind == RSD_STANDARD_T:
            _rsd_element_host[RSD_STANDARD_T](q)
        elif q.kind == RSD_LOGNORMAL:
            _rsd_element_host[RSD_LOGNORMAL](q)
        elif q.kind == RSD_CHOICE_INT:
            _rsd_element_host[RSD_CHOICE_INT](q)
        elif q.kind == RSD_CHOICE_CDF:
            _rsd_element_host[RSD_CHOICE_CDF](q)
        elif q.kind == RSD_CHOICE_PERM:
            _rsd_element_host[RSD_CHOICE_PERM](q)
        else:
            raise Error("RuntimeError: randstreams: unknown draw kind " + String(q.kind))
    elif q.op == RSD_OP_DIRICHLET:
        _rsd_dirichlet_host(q)
    elif q.op == RSD_OP_MVN:
        _rsd_mvn_host(q)
    elif q.op == RSD_OP_WEIGHTED:
        _rsd_weighted_host(q)
    else:
        raise Error("RuntimeError: randstreams: unknown draw operation " + String(q.op))
    _rsd_gather_host(q)
