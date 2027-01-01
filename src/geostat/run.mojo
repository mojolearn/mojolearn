# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the geostat family as typed requests, and the host column (lane nf-kriging, 2026-12-01).

ONE REQUEST, TWO COLUMNS (survival's construction). The door (bindings/geostat_door.mojo) admits the inputs and
writes one request: Int64 words holding the sizes, the options, float32 options by their bits, and the addresses
of the admitted input words and of the output buffers the door owns for the call. The host column runs it here
(`run_host`, every item of geostat/items.mojo split across the host cores); the device column is the GPU binding's
the GPU image's typed table `x_geostat_native_api_v1` (operation 0, geostat/native_entry.mojo), which reads the same words with the same readers and runs geostat/device.mojo. Both
write the same output words.

Nothing runs on the host between device steps (lane cov-nf-d, 2026-12-01): `drift_finish` (the m x m drift system),
the bounding box of `standard_bins`, the model evaluation, the variogram fit and the kriging object's bins and
fit are requests here, run by a device kernel on the device column and by the host loops below on the host column.

The words of a request: [0] the operation (RUN_*), then the fields in the order its `write` puts them. No Python
object, no module state.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_column import host_items as _items  # lane dedup-core: the one body
from cholesky.host.chol_oracle import chol_host_factor_lower, chol_host_trsm_lower
from checks.numerics import identical_cos, identical_sin
from geostat.items import (
    FP, IP, LP, VG_STATS, gmul, GEO_DEG, centre_finish_item, aniso_item, aniso3_item, drift_row_item, offset_item, range_row_item, range_fin_item, vario_row_item, vario_fin_item, cov_cell_item,
    cross_cell_item, gram_item, drift_finish, resid_item, finish_item, local_item, local_words, GEO_BINS_CHUNK,
    bins_chunk_item, bins_finish_item, eval_item, pykrige_edges_item, compact_lags_item,
    models_of, MODELS_COVARIANCE, MODELS_MATERN, MODELS_PERIODIC, MODELS_UNBOUNDED, system_cell_item, system_rhs_item, system_solve_item, system_finish, local_general_words,
    local_general_item, GEO_SPHERE, any_sill, pinv_scale_item, pinv_cell_item, stat_factor_item,
    stat_merges, stat_border, stat_same_item, stat_cell_item, StatPlan, STAT_BLOCK, STAT_TILE_WORDS, stat_wave_tiles,
    stat_wave_width, stat_tile_item, stat_sweep_item, stat_left_item, stat_parts, stat_part_item, stat_keep_item,
    stat_scale_item, stat_sum_item, stat_finish_item, drift_wells_item, drift_external_item,
)
from geostat.fit import fit_item, fit_words

comptime RUN_RANGE = 1
comptime RUN_VARIO = 2
comptime RUN_FACTOR = 3
comptime RUN_PREDICT = 4
comptime RUN_LOCAL = 5
comptime RUN_BINS = 6
comptime RUN_EVAL = 7
comptime RUN_FIT = 8
comptime RUN_EXPFIT = 9
comptime RUN_PREP = 10
comptime RUN_SYSTEM = 11
comptime RUN_PINV = 12
comptime RUN_STATS = 13
comptime RUN_DRIFT = 14

#: targets per host task of a prediction (each task solves its own block of right-hand sides)
comptime GEO_HOST_BLOCK = 64


struct Words(Movable):
    """A request being written."""
    var w: List[Int64]

    def __init__(out self, op: Int):
        self.w = List[Int64]()
        self.w.append(Int64(op))

    def put(mut self, v: Int):
        self.w.append(Int64(v))

    def putf(mut self, v: Float32):
        self.w.append(Int64(Int(bitcast[DType.uint32](v))))

    def address(self) -> Int:
        return Int(self.w.unsafe_ptr())

    def count(self) -> Int:
        return len(self.w)


struct WordReader(Movable):
    """A request being read (at the address the door passed; it stays alive for the call)."""
    var p: MutPointer[Int64, MutUntrackedOrigin]
    var count: Int
    var at: Int

    def __init__(out self, address: Int, count: Int):
        self.p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        self.count = count
        self.at = 1

    def op(self) -> Int:
        return Int(self.p[unsafe_offset=0])

    def int(mut self) raises -> Int:
        if self.at >= self.count:
            raise Error("RuntimeError: geostat request: " + String(self.count) + " words are too few")
        var v = Int(self.p[unsafe_offset=self.at])
        self.at += 1
        return v

    def f32(mut self) raises -> Float32:
        return bitcast[DType.float32](UInt32(self.int()))


@always_inline
def fp(address: Int) -> FP:
    return FP(unsafe_from_address=address)


@always_inline
def ip(address: Int) -> IP:
    return IP(unsafe_from_address=address)


@always_inline
def lp(address: Int) -> LP:
    return LP(unsafe_from_address=address)


# ================================================================ the requests


@fieldwise_init
struct ModelWords(Copyable, Movable):
    """A variogram model: kind, Matern code, psill, range, nugget; for 'linear' and 'power' the bits of the constant c,
    the slope or scale, the exponent, the nugget (geostat/items.mojo MODEL_LINEAR)."""
    var kind: Int
    var nu: Int
    var psill: Float32
    var rng: Float32
    var nugget: Float32

    def write(self, mut w: Words):
        w.put(self.kind)
        w.put(self.nu)
        w.putf(self.psill)
        w.putf(self.rng)
        w.putf(self.nugget)

    @staticmethod
    def read(mut r: WordReader) raises -> ModelWords:
        var kind = r.int()
        var nu = r.int()
        var psill = r.f32()
        var rng = r.f32()
        var nugget = r.f32()
        return ModelWords(kind, nu, psill, rng, nugget)


@fieldwise_init
struct RangeRequest(Copyable, Movable):
    """The smallest and largest pair distance of n points (out: two floats)."""
    var n: Int
    var d: Int
    var pos: Int
    var dst: Int

    def write(self) -> Words:
        var w = Words(RUN_RANGE)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.dst)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> RangeRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var o = r.int()
        return RangeRequest(n, d, pos, o)


@fieldwise_init
struct VarioRequest(Copyable, Movable):
    """The empirical variogram: n points (n x d), values z, nb bins (nb + 1 edges), `groups` direction groups
    (unit vectors, groups x d; one group and iso = 1 for the isotropic variogram), the angle and bandwidth rules,
    the estimator; outputs gamma, mean distance (groups x nb float32) and pair counts (groups x nb int64)."""
    var n: Int
    var d: Int
    var pos: Int
    var z: Int
    var nb: Int
    var edges: Int
    var groups: Int
    var iso: Int
    var dirs: Int
    var cos_tol: Float32
    var bw2: Float32
    var use_bw: Int
    var cressie: Int
    var gamma: Int
    var mean_h: Int
    var n_pairs: Int

    def write(self) -> Words:
        var w = Words(RUN_VARIO)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.z)
        w.put(self.nb)
        w.put(self.edges)
        w.put(self.groups)
        w.put(self.iso)
        w.put(self.dirs)
        w.putf(self.cos_tol)
        w.putf(self.bw2)
        w.put(self.use_bw)
        w.put(self.cressie)
        w.put(self.gamma)
        w.put(self.mean_h)
        w.put(self.n_pairs)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> VarioRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var z = r.int()
        var nb = r.int()
        var edges = r.int()
        var groups = r.int()
        var iso = r.int()
        var dirs = r.int()
        var cos_tol = r.f32()
        var bw2 = r.f32()
        var use_bw = r.int()
        var cressie = r.int()
        var gamma = r.int()
        var mean_h = r.int()
        var n_pairs = r.int()
        return VarioRequest(n, d, pos, z, nb, edges, groups, iso, dirs, cos_tol, bw2, use_bw, cressie, gamma,
                            mean_h, n_pairs)


@fieldwise_init
struct FactorRequest(Copyable, Movable):
    """The global kriging system: the n x n data covariance factored (out l, n x n), [F | z] (n x (m + 1), in
    place) solved forward and its last column replaced by r = L^-1 z - G beta, the drift coefficients beta (m) and
    the drift system's factor la (m x m). info (one int64): 0, the failing order of the covariance (> 0), or minus
    the failing order of the drift system (< 0)."""
    var n: Int
    var d: Int
    var pos: Int
    var m: Int
    var gr: Int
    var model: ModelWords
    var l: Int
    var beta: Int
    var la: Int
    var info: Int

    def write(self) -> Words:
        var w = Words(RUN_FACTOR)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.m)
        w.put(self.gr)
        self.model.write(w)
        w.put(self.l)
        w.put(self.beta)
        w.put(self.la)
        w.put(self.info)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> FactorRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var m = r.int()
        var gr = r.int()
        var model = ModelWords.read(r)
        var l = r.int()
        var beta = r.int()
        var la = r.int()
        var info = r.int()
        return FactorRequest(n, d, pos, m, gr, model^, l, beta, la, info)


@fieldwise_init
struct SystemRequest(Copyable, Movable):
    """The global kriging system of an indefinite model (geostat/items.mojo MODELS_PERIODIC): the bordered matrix
    of w = n + m rows into `a` and the identity into `ident` (w x w each), the two operands of the inverse the
    member asks the linalg family for. fm is the n x m drift rows (not read when m = 0)."""
    var n: Int
    var d: Int
    var pos: Int
    var m: Int
    var fm: Int
    var model: ModelWords
    var a: Int
    var ident: Int

    def write(self) -> Words:
        var w = Words(RUN_SYSTEM)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.m)
        w.put(self.fm)
        self.model.write(w)
        w.put(self.a)
        w.put(self.ident)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> SystemRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var m = r.int()
        var fm = r.int()
        var model = ModelWords.read(r)
        var a = r.int()
        var ident = r.int()
        return SystemRequest(n, d, pos, m, fm, model^, a, ident)


@fieldwise_init
struct PredictRequest(Copyable, Movable):
    """Global kriging at nt targets (nt x d) with drift rows f0 (nt x m), from a FactorRequest's outputs; out mean
    and var (nt). `offset` is added to every estimate (simple kriging's known mean; 0 otherwise). For an indefinite
    model `l` is the inverse of the SystemRequest's matrix ((n + m) x (n + m)), `gr` the n data values, and beta and
    la are not read."""
    var n: Int
    var d: Int
    var pos: Int
    var m: Int
    var l: Int
    var gr: Int
    var beta: Int
    var la: Int
    var model: ModelWords
    var exact: Int
    var offset: Float32
    var nt: Int
    var tg: Int
    var f0: Int
    var mean: Int
    var var_: Int

    def write(self) -> Words:
        var w = Words(RUN_PREDICT)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.m)
        w.put(self.l)
        w.put(self.gr)
        w.put(self.beta)
        w.put(self.la)
        self.model.write(w)
        w.put(self.exact)
        w.putf(self.offset)
        w.put(self.nt)
        w.put(self.tg)
        w.put(self.f0)
        w.put(self.mean)
        w.put(self.var_)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> PredictRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var m = r.int()
        var l = r.int()
        var gr = r.int()
        var beta = r.int()
        var la = r.int()
        var model = ModelWords.read(r)
        var exact = r.int()
        var offset = r.f32()
        var nt = r.int()
        var tg = r.int()
        var f0 = r.int()
        var mean = r.int()
        var var_ = r.int()
        return PredictRequest(n, d, pos, m, l, gr, beta, la, model^, exact, offset, nt, tg, f0, mean, var_)


@fieldwise_init
struct LocalRequest(Copyable, Movable):
    """Local kriging: each of nt targets kriged from its k nearest data points; drift values fm (n x m) at the data
    and f0 (nt x m) at the targets, values zr (n); out mean, var (nt) and status (nt int32, 0 or the failing
    order of the target's system)."""
    var n: Int
    var d: Int
    var pos: Int
    var m: Int
    var fm: Int
    var zr: Int
    var model: ModelWords
    var exact: Int
    var offset: Float32
    var k: Int
    var nt: Int
    var tg: Int
    var f0: Int
    var mean: Int
    var var_: Int
    var status: Int

    def write(self) -> Words:
        var w = Words(RUN_LOCAL)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.m)
        w.put(self.fm)
        w.put(self.zr)
        self.model.write(w)
        w.put(self.exact)
        w.putf(self.offset)
        w.put(self.k)
        w.put(self.nt)
        w.put(self.tg)
        w.put(self.f0)
        w.put(self.mean)
        w.put(self.var_)
        w.put(self.status)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> LocalRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var m = r.int()
        var fm = r.int()
        var zr = r.int()
        var model = ModelWords.read(r)
        var exact = r.int()
        var offset = r.f32()
        var k = r.int()
        var nt = r.int()
        var tg = r.int()
        var f0 = r.int()
        var mean = r.int()
        var var_ = r.int()
        var status = r.int()
        return LocalRequest(n, d, pos, m, fm, zr, model^, exact, offset, k, nt, tg, f0, mean, var_, status)


@fieldwise_init
struct BinsRequest(Copyable, Movable):
    """`standard_bins`: n points (n x d; n = 0 when max_dist is given), nb bins, max_dist (< 0: from the points);
    out: nb + 1 edges."""
    var n: Int
    var d: Int
    var pos: Int
    var nb: Int
    var max_dist: Float32
    var dst: Int

    def write(self) -> Words:
        var w = Words(RUN_BINS)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.nb)
        w.putf(self.max_dist)
        w.put(self.dst)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> BinsRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var nb = r.int()
        var md = r.f32()
        var o = r.int()
        return BinsRequest(n, d, pos, nb, md, o)


@fieldwise_init
struct EvalRequest(Copyable, Movable):
    """`VariogramModel.variogram` (which 0) / `.covariance` (which 1) at `count` distances h; out: count floats."""
    var model: ModelWords
    var which: Int
    var count: Int
    var h: Int
    var dst: Int

    def write(self) -> Words:
        var w = Words(RUN_EVAL)
        self.model.write(w)
        w.put(self.which)
        w.put(self.count)
        w.put(self.h)
        w.put(self.dst)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> EvalRequest:
        var model = ModelWords.read(r)
        var which = r.int()
        var count = r.int()
        var h = r.int()
        var o = r.int()
        return EvalRequest(model^, which, count, h, o)


@fieldwise_init
struct FitRequest(Copyable, Movable):
    """`VariogramModel.fit`: model kind and Matern code, nl lags and semivariances, the weights (mode GEO_W_*; the
    caller's words when given), the loss; out: theta (3 floats), stat (3 int64: status, iterations, converged)."""
    var kind: Int
    var nu: Int
    var nl: Int
    var lags: Int
    var sv: Int
    var w: Int
    var wmode: Int
    var loss: Int
    var theta: Int
    var stat: Int

    def write(self) -> Words:
        var q = Words(RUN_FIT)
        q.put(self.kind)
        q.put(self.nu)
        q.put(self.nl)
        q.put(self.lags)
        q.put(self.sv)
        q.put(self.w)
        q.put(self.wmode)
        q.put(self.loss)
        q.put(self.theta)
        q.put(self.stat)
        return q^

    @staticmethod
    def read(mut r: WordReader) raises -> FitRequest:
        var kind = r.int()
        var nu = r.int()
        var nl = r.int()
        var lags = r.int()
        var sv = r.int()
        var w = r.int()
        var wmode = r.int()
        var loss = r.int()
        var theta = r.int()
        var stat = r.int()
        return FitRequest(kind, nu, nl, lags, sv, w, wmode, loss, theta, stat)


@fieldwise_init
struct ExpFitRequest(Copyable, Movable):
    """A kriging object's experimental variogram and, with `fit`, its model fit: n points (n x d), values z,
    PyKrige's nlags bins; out: lags and semivariances of the bins with pairs (nlags floats each, the first stat[3]
    used), theta (3 floats), stat (4 int64: fit status, iterations, converged, the number of lags)."""
    var n: Int
    var d: Int
    var pos: Int
    var z: Int
    var nlags: Int
    var kind: Int
    var nu: Int
    var fit: Int
    var wmode: Int
    var loss: Int
    var lags: Int
    var sv: Int
    var theta: Int
    var stat: Int

    def write(self) -> Words:
        var q = Words(RUN_EXPFIT)
        q.put(self.n)
        q.put(self.d)
        q.put(self.pos)
        q.put(self.z)
        q.put(self.nlags)
        q.put(self.kind)
        q.put(self.nu)
        q.put(self.fit)
        q.put(self.wmode)
        q.put(self.loss)
        q.put(self.lags)
        q.put(self.sv)
        q.put(self.theta)
        q.put(self.stat)
        return q^

    @staticmethod
    def read(mut r: WordReader) raises -> ExpFitRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var z = r.int()
        var nlags = r.int()
        var kind = r.int()
        var nu = r.int()
        var fit = r.int()
        var wmode = r.int()
        var loss = r.int()
        var lags = r.int()
        var sv = r.int()
        var theta = r.int()
        var stat = r.int()
        return ExpFitRequest(n, d, pos, z, nlags, kind, nu, fit, wmode, loss, lags, sv, theta, stat)


@fieldwise_init
struct PrepRequest(Copyable, Movable):
    """A kriging object's input preparation (lane nf-leftovers, 2026-12-02; before, the door's UNPACK did it):
    n points (n x d at pos, transformed in place); with `aniso` PyKrige's anisotropy transform about the
    centre at cxy (d floats; computed from the points first when `centre` is 0, read when 1), which in three
    dimensions the matrix's nine words follow (`aniso3_matrix`; scaling and angle unread); with m > 0 the drift
    rows into fm (n x m: 1, the coordinates when `linear`, the n_spec specified drifts stacked at spec, n words
    each); with z != 0 simple kriging's z - offset in place."""
    var n: Int
    var d: Int
    var pos: Int
    var aniso: Int
    var centre: Int
    var cxy: Int
    var scaling: Float32
    var angle: Float32
    var m: Int
    var linear: Int
    var n_spec: Int
    var spec: Int
    var fm: Int
    var z: Int
    var offset: Float32

    def write(self) -> Words:
        var q = Words(RUN_PREP)
        q.put(self.n)
        q.put(self.d)
        q.put(self.pos)
        q.put(self.aniso)
        q.put(self.centre)
        q.put(self.cxy)
        q.putf(self.scaling)
        q.putf(self.angle)
        q.put(self.m)
        q.put(self.linear)
        q.put(self.n_spec)
        q.put(self.spec)
        q.put(self.fm)
        q.put(self.z)
        q.putf(self.offset)
        return q^

    @staticmethod
    def read(mut r: WordReader) raises -> PrepRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var aniso = r.int()
        var centre = r.int()
        var cxy = r.int()
        var scaling = r.f32()
        var angle = r.f32()
        var m = r.int()
        var linear = r.int()
        var n_spec = r.int()
        var spec = r.int()
        var fm = r.int()
        var z = r.int()
        var offset = r.f32()
        return PrepRequest(n, d, pos, aniso, centre, cxy, scaling, angle, m, linear, n_spec, spec, fm, z, offset)


@fieldwise_init
struct PinvRequest(Copyable, Movable):
    """The pseudo-inverse (w x w) of a symmetric system from its eigenvalues (w, ascending) and eigenvectors (w x w,
    the columns)."""
    var w: Int
    var vals: Int
    var vecs: Int
    var dst: Int

    def write(self) -> Words:
        var q = Words(RUN_PINV)
        q.put(self.w)
        q.put(self.vals)
        q.put(self.vecs)
        q.put(self.dst)
        return q^

    @staticmethod
    def read(mut r: WordReader) raises -> PinvRequest:
        var w = r.int()
        var vals = r.int()
        var vecs = r.int()
        var o = r.int()
        return PinvRequest(w, vals, vecs, o)


@fieldwise_init
struct StatsRequest(Copyable, Movable):
    """PyKrige's cross-validation statistics of n points with values z (minus the mean for simple kriging). m 1 is
    ordinary kriging, 0 simple. `route` 0: from a FactorRequest's outputs l, gr and beta of the same m; else
    (geostat/items.mojo GEO_*) one elimination of the bordered matrix, l, gr and beta not read. out: q (4 floats: Q1,
    Q2, cR and N, the kept points), delta, sigma and epsilon (room for n each: the N kept points', in the points' order;
    the words after them are not set), status (n int32)."""
    var n: Int
    var d: Int
    var pos: Int
    var z: Int
    var m: Int
    var model: ModelWords
    var route: Int
    var l: Int
    var gr: Int
    var beta: Int
    var delta: Int
    var sigma: Int
    var epsilon: Int
    var q: Int
    var status: Int

    def write(self) -> Words:
        var w = Words(RUN_STATS)
        w.put(self.n)
        w.put(self.d)
        w.put(self.pos)
        w.put(self.z)
        w.put(self.m)
        self.model.write(w)
        w.put(self.route)
        w.put(self.l)
        w.put(self.gr)
        w.put(self.beta)
        w.put(self.delta)
        w.put(self.sigma)
        w.put(self.epsilon)
        w.put(self.q)
        w.put(self.status)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> StatsRequest:
        var n = r.int()
        var d = r.int()
        var pos = r.int()
        var z = r.int()
        var m = r.int()
        var model = ModelWords.read(r)
        var route = r.int()
        var l = r.int()
        var gr = r.int()
        var beta = r.int()
        var delta = r.int()
        var sigma = r.int()
        var epsilon = r.int()
        var q = r.int()
        var status = r.int()
        return StatsRequest(n, d, pos, z, m, model^, route, l, gr, beta, delta, sigma, epsilon, q, status)


@fieldwise_init
struct DriftRequest(Copyable, Movable):
    """Universal kriging's 'point_log' and 'external_Z' columns, from column `at` of the drift rows fm (n x m, the
    other columns as they are): n_wells rows (x, y, strength) in the adjusted coordinates `pos`, then with nx > 0 the
    grid gz (ny x nx) on the increasing axes gx and gy, read at the points' own coordinates `raw`. outside (n int32):
    1 for a point the grid does not cover."""
    var n: Int
    var pos: Int
    var raw: Int
    var m: Int
    var at: Int
    var n_wells: Int
    var wells: Int
    var nx: Int
    var ny: Int
    var gx: Int
    var gy: Int
    var gz: Int
    var fm: Int
    var outside: Int

    def write(self) -> Words:
        var q = Words(RUN_DRIFT)
        q.put(self.n)
        q.put(self.pos)
        q.put(self.raw)
        q.put(self.m)
        q.put(self.at)
        q.put(self.n_wells)
        q.put(self.wells)
        q.put(self.nx)
        q.put(self.ny)
        q.put(self.gx)
        q.put(self.gy)
        q.put(self.gz)
        q.put(self.fm)
        q.put(self.outside)
        return q^

    @staticmethod
    def read(mut r: WordReader) raises -> DriftRequest:
        var n = r.int()
        var pos = r.int()
        var raw = r.int()
        var m = r.int()
        var at = r.int()
        var n_wells = r.int()
        var wells = r.int()
        var nx = r.int()
        var ny = r.int()
        var gx = r.int()
        var gy = r.int()
        var gz = r.int()
        var fm = r.int()
        var outside = r.int()
        return DriftRequest(n, pos, raw, m, at, n_wells, wells, nx, ny, gx, gy, gz, fm, outside)


def routed(var w: Words, route: Int) -> Words:
    """A request with the general route's flags (geostat/items.mojo GEO_*) after its own words; without any, the request
    as it is (`route_word` reads 0 then)."""
    if route != 0:
        w.put(route)
    return w^


def route_word(mut r: WordReader) raises -> Int:
    """The general route's flags of a request just read, 0 when it carries none."""
    return r.int() if r.at < r.count else 0


def prep_angle(angle: Float32) -> Tuple[Float32, Float32]:
    """The anisotropy rotation's cosine and sine (two words, the same call on every column)."""
    var a = gmul(angle, GEO_DEG)
    return (identical_cos(a), identical_sin(a))


def standard_bin_count(n: Int) -> Int:
    """GSTools 1.5's `_sturges` for `standard_bins` without `bin_no`: ceil(2 log2 n + 1), in exact integers as the
    smallest c with 2^c >= n^2, plus one (lane oracle-G2b, 2026-12-04: was ceil(log2 n) + 1 in the door; a decision
    from the count only, the same word on every column)."""
    var c = 0
    var n2 = n * n
    while (1 << c) < n2:
        c += 1
    return c + 1


# ================================================================ the host column


# _items: deleted by lane dedup-core (2026-12-10); the one body is core/host_column.mojo `host_items`, imported as
# `_items`.


def range_host[sphere: Bool = False](q: RangeRequest) raises:
    var n = q.n
    var d = q.d
    var lo = List[Float32](length=n, fill=Float32(0.0))
    var hi = List[Float32](length=n, fill=Float32(0.0))
    var p_pos = fp(q.pos)
    var p_lo = fp(Int(lo.unsafe_ptr()))
    var p_hi = fp(Int(hi.unsafe_ptr()))

    def _row(i: Int) {imm p_pos, imm n, imm d, imm p_lo, imm p_hi}:
        range_row_item[sphere](i, p_pos, n, d, p_lo, p_hi)

    _items(_row, n, n * n * d // 2)
    range_fin_item(p_lo, p_hi, n, fp(q.dst))
    _ = len(lo)
    _ = len(hi)


def vario_host[sphere: Bool = False](q: VarioRequest) raises:
    var n = q.n
    var s_cells = q.groups * q.nb * VG_STATS
    var c_cells = q.groups * q.nb
    var rows = List[Float32](length=n * s_cells, fill=Float32(0.0))
    var leaf = List[Float32](length=n * s_cells, fill=Float32(0.0))
    var counts = List[Int32](length=n * c_cells, fill=Int32(0))
    var p_pos = fp(q.pos)
    var p_z = fp(q.z)
    var p_edges = fp(q.edges)
    var p_dirs = fp(q.dirs)
    var p_rows = fp(Int(rows.unsafe_ptr()))
    var p_leaf = fp(Int(leaf.unsafe_ptr()))
    var p_counts = ip(Int(counts.unsafe_ptr()))
    var d = q.d
    var nb = q.nb
    var groups = q.groups
    var iso = q.iso
    var cos_tol = q.cos_tol
    var bw2 = q.bw2
    var use_bw = q.use_bw
    var cressie = q.cressie

    def _row(i: Int) {imm p_pos, imm p_z, imm n, imm d, imm p_edges, imm nb, imm p_dirs, imm groups, imm iso,
                      imm cos_tol, imm bw2, imm use_bw, imm cressie, imm p_rows, imm p_leaf, imm p_counts}:
        vario_row_item[sphere](i, p_pos, p_z, n, d, p_edges, nb, p_dirs, groups, iso, cos_tol, bw2, use_bw, cressie,
                       p_rows, p_leaf, p_counts)

    _items(_row, n, n * n * (d + groups) // 2)
    var p_gamma = fp(q.gamma)
    var p_mean = fp(q.mean_h)
    var p_np = lp(q.n_pairs)

    def _cell(c: Int) {imm n, imm nb, imm groups, imm cressie, imm p_rows, imm p_counts, imm p_gamma, imm p_mean,
                       imm p_np}:
        vario_fin_item(c, n, nb, groups, cressie, p_rows, p_counts, p_gamma, p_mean, p_np)

    _items(_cell, c_cells, c_cells * n * 4)
    _ = len(rows)
    _ = len(leaf)
    _ = len(counts)


def factor_host[unbounded: Bool, models: Int = MODELS_COVARIANCE](q: FactorRequest) raises:
    var n = q.n
    var d = q.d
    var m = q.m
    var w = m + 1
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var k = List[Float32](length=n * n, fill=Float32(0.0))
    var p_k = fp(Int(k.unsafe_ptr()))
    var p_pos = fp(q.pos)

    def _cell(t: Int) {imm p_pos, imm n, imm d, imm kind, imm nu, imm psill, imm rng, imm nugget, imm p_k}:
        cov_cell_item[unbounded, models](t, p_pos, n, d, kind, nu, psill, rng, nugget, p_k)

    _items(_cell, n * n, n * n * (d + 8))
    # the Gaussian-process family's host Cholesky (the jitter step at +0, then the pinned panels)
    var fac = chol_host_factor_lower(k, n, Float32(0.0))
    _ = len(k)
    var info_p = lp(q.info)
    if fac.info != 0:
        info_p.unsafe_store(0, Int64(fac.info))
        return
    var b = List[Float32](length=n * w, fill=Float32(0.0))
    var p_gr = fp(q.gr)
    for i in range(n * w):  # one copy of the admitted [F | z] words into the solver's list
        b[i] = p_gr.unsafe_load(i)
    chol_host_trsm_lower(fac.l, b, n, w)
    var p_b = fp(Int(b.unsafe_ptr()))
    var gram = List[Float32](length=w * w, fill=Float32(0.0))
    var p_g = fp(Int(gram.unsafe_ptr()))
    for t in range(w * w):  # (m + 1)^2 drift-sized cells, each a tree dot over the n rows
        gram_item(t, p_b, 0, w, n, w, p_g, 0)
    var p_beta = fp(q.beta)
    var p_la = fp(q.la)
    var dinfo = drift_finish(p_g, 0, m, p_la, 0, p_beta, 0)
    if dinfo != 0:
        info_p.unsafe_store(0, Int64(-dinfo))
        return

    def _resid(i: Int) {imm p_b, imm w, imm m, imm p_beta}:
        resid_item(i, p_b, 0, w, m, p_beta, 0)

    _items(_resid, n, n * w)
    for i in range(n * w):  # the solved [G | r] back into the door's buffer
        p_gr.unsafe_store(i, b[i])
    var p_l = fp(q.l)
    for i in range(n * n):
        p_l.unsafe_store(i, fac.l[i])
    info_p.unsafe_store(0, Int64(0))
    _ = len(gram)


def system_host[ANY: Bool = False](q: SystemRequest, flags: Int = 0) raises:
    var n = q.n
    var d = q.d
    var m = q.m
    var w = n + m
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var p_pos = fp(q.pos)
    var p_fm = fp(q.fm)
    var p_a = fp(q.a)
    var p_e = fp(q.ident)

    def _cell(t: Int) {imm p_pos, imm p_fm, imm n, imm d, imm m, imm kind, imm nu, imm psill, imm rng, imm nugget,
                       imm p_a, imm p_e, imm flags}:
        system_cell_item[ANY](t, p_pos, p_fm, n, d, m, kind, nu, psill, rng, nugget, p_a, p_e, flags)

    _items(_cell, w * w, w * w * (d + 8))


def pinv_host(q: PinvRequest) raises:
    """The pseudo-inverse of a symmetric system: the scaled eigenvectors, then one tree dot a cell."""
    var w = q.w
    var scaled = List[Float32](length=w * w, fill=Float32(0.0))
    var p_s = fp(Int(scaled.unsafe_ptr()))
    var p_w = fp(q.vals)
    var p_v = fp(q.vecs)
    var p_d = fp(q.dst)

    def _scale(t: Int) {imm p_s, imm p_w, imm p_v, imm w}:
        pinv_scale_item(t, p_w, p_v, w, p_s)

    _items(_scale, w * w, w * w * 4)

    def _cell(t: Int) {imm p_s, imm p_v, imm p_d, imm w}:
        pinv_cell_item(t, p_s, p_v, w, p_d)

    _items(_cell, w * w, w * w * w)
    _ = len(scaled)


def stats_host(q: StatsRequest) raises:
    """The cross-validation statistics: one point an item from the factor, or the general route's one elimination
    (geostat/items.mojo): a wave's tiles across the cores, then the columns they turn."""
    var n = q.n
    var d = q.d
    var m = q.m
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var route = q.route
    var p_pos = fp(q.pos)
    var p_z = fp(q.z)
    var p_st = ip(q.status)
    var s = StatPlan(n, m)
    var held = List[Float32](length=s.short if route == 0 else s.words, fill=Float32(0.0))
    var v = fp(Int(held.unsafe_ptr()))
    var p_delta = v.unsafe_offset(s.delta)
    var p_sigma = v.unsafe_offset(s.sigma)
    var p_eps = v.unsafe_offset(s.eps)
    var p_sq = v.unsafe_offset(s.sq)
    var p_logs = v.unsafe_offset(s.logs)
    var p_kept = v.unsafe_offset(s.kept)
    var p_parts = v.unsafe_offset(s.parts)
    var p_sums = v.unsafe_offset(s.sums)
    if route == 0:
        var p_l = fp(q.l)
        var p_gr = fp(q.gr)
        var p_beta = fp(q.beta)

        def _point(i: Int) {imm p_l, imm n, imm p_gr, imm m, imm p_beta, imm p_pos, imm p_z, imm d, imm p_delta,
                            imm p_sigma, imm p_st}:
            stat_factor_item(i, p_l, n, p_gr, m, p_beta, p_pos, p_z, d, p_delta, p_sigma)
            p_st.unsafe_store(i, Int32(0))

        _items(_point, n, n * n * (d + 6))
    else:
        var merge = stat_merges(route, nugget)
        var border = stat_border(kind, nu, psill, nugget)
        var same = List[Int32](length=n, fill=Int32(-1))
        var p_a = v.unsafe_offset(s.a)
        var p_step = v.unsafe_offset(s.step)
        var p_turned = v.unsafe_offset(s.turned)
        var p_diag = v.unsafe_offset(s.diag)
        var p_last = v.unsafe_offset(s.last)
        var p_same = ip(Int(same.unsafe_ptr()))

        def _same(i: Int) {imm m, imm p_pos, imm p_z, imm d, imm route, imm p_same, imm p_step, imm p_turned}:
            stat_same_item(i, m, p_pos, p_z, d, route, p_same, p_step, p_turned)

        _items(_same, n, n * n * (d + 8))

        def _cell(t: Int) {imm p_pos, imm p_z, imm n, imm d, imm m, imm kind, imm nu, imm psill, imm rng, imm nugget,
                           imm border, imm merge, imm p_same, imm p_step, imm p_a, imm route}:
            stat_cell_item(t, p_pos, p_z, n, d, m, kind, nu, psill, rng, nugget, border, merge, p_same, p_step, p_a, route)

        _items(_cell, s.w * s.ld, s.w * s.ld * (d + 8))
        for t in range(2 * s.blocks - 1):  # driver-loop: over the waves of the elimination
            var wave = t
            var tiles = stat_wave_tiles(wave, s.blocks)

            def _tile(at: Int) {imm wave, imm s, imm merge, imm p_same, imm v}:
                stat_tile_item(at, wave, s, merge, p_same, v)

            _items(_tile, tiles, tiles * STAT_BLOCK * STAT_TILE_WORDS * 2)
            var cells = tiles * stat_wave_width(wave, s)

            def _sweep(at: Int) {imm wave, imm s, imm v}:
                stat_sweep_item(at, wave, s, v)

            _items(_sweep, cells, cells * STAT_TILE_WORDS * 2)

        def _left(i: Int) {imm m, imm merge, imm nugget, imm p_same, imm p_turned, imm p_diag, imm p_last, imm p_delta,
                           imm p_sigma, imm p_st, imm route}:
            stat_left_item(i, m, merge, nugget, p_same, p_turned, p_diag, p_last, p_delta, p_sigma, p_st, route)

        _items(_left, n, n * n)
        _ = len(same)

    def _scale(i: Int) {imm p_delta, imm p_sigma, imm p_eps, imm p_sq, imm p_logs, imm p_kept}:
        stat_scale_item(i, p_delta, p_sigma, p_eps, p_sq, p_logs, p_kept)

    _items(_scale, n, n * 16)

    def _part(t: Int) {imm p_eps, imm p_sq, imm p_logs, imm p_kept, imm n, imm p_parts}:
        stat_part_item(t, p_eps, p_sq, p_logs, p_kept, n, p_parts)

    _items(_part, 4 * stat_parts(n), 4 * n)
    for t in range(4):  # the four sums from their parts
        stat_sum_item(t, p_parts, n, p_sums)
    stat_finish_item(p_sums, fp(q.q))
    var k_delta = fp(q.delta)
    var k_sigma = fp(q.sigma)
    var k_eps = fp(q.epsilon)

    def _keep(i: Int) {imm n, imm p_parts, imm p_kept, imm p_delta, imm p_sigma, imm p_eps, imm k_delta, imm k_sigma,
                       imm k_eps}:
        stat_keep_item(i, n, p_parts, p_kept, p_delta, p_sigma, p_eps, k_delta, k_sigma, k_eps)

    _items(_keep, n, n * min(n, 1024) // 2)
    _ = len(held)


def drift_host(q: DriftRequest) raises:
    var p_pos = fp(q.pos)
    var p_raw = fp(q.raw)
    var p_fm = fp(q.fm)
    var p_out = ip(q.outside)
    var m = q.m
    var at = q.at
    var n_wells = q.n_wells
    var p_wells = fp(q.wells)
    var nx = q.nx
    var ny = q.ny
    var p_gx = fp(q.gx)
    var p_gy = fp(q.gy)
    var p_gz = fp(q.gz)

    def _row(i: Int) {imm p_pos, imm p_raw, imm p_fm, imm p_out, imm m, imm at, imm n_wells, imm p_wells, imm nx, imm ny,
                      imm p_gx, imm p_gy, imm p_gz}:
        drift_wells_item(i, p_pos, m, at, p_wells, n_wells, p_fm)
        p_out.unsafe_store(i, Int32(0))
        if nx > 0:
            drift_external_item(i, p_raw, m, at + n_wells, p_gx, nx, p_gy, ny, p_gz, p_fm, p_out)

    _items(_row, q.n, q.n * (n_wells * 16 + 32))


def predict_general_host[ANY: Bool = False](q: PredictRequest, flags: Int = 0) raises:
    """`predict_host` for an indefinite model or on the general route: the right-hand sides, their products with the kept inverse and the
    sums, one block of targets per task."""
    var n = q.n
    var d = q.d
    var m = q.m
    var w = n + m
    var nt = q.nt
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var sill = any_sill[ANY](kind, psill, nugget)
    var exact = q.exact
    var offset = q.offset
    var p_pos = fp(q.pos)
    var p_inv = fp(q.l)
    var p_z = fp(q.gr)
    var tg_addr = q.tg
    var f0_addr = q.f0
    var mean_addr = q.mean
    var var_addr = q.var_
    var blocks = (nt + GEO_HOST_BLOCK - 1) // GEO_HOST_BLOCK

    def _block(bk: Int) {imm n, imm d, imm m, imm w, imm nt, imm kind, imm nu, imm psill, imm rng, imm nugget,
                         imm sill, imm exact, imm offset, imm p_pos, imm p_inv, imm p_z, imm tg_addr, imm f0_addr,
                         imm mean_addr, imm var_addr, imm flags}:
        var t0 = bk * GEO_HOST_BLOCK
        var tc = min(GEO_HOST_BLOCK, nt - t0)
        var p_tg = fp(tg_addr + t0 * d * 4)
        var p_f0 = fp(f0_addr + t0 * m * 4)
        var p_mean = fp(mean_addr + t0 * 4)
        var p_var = fp(var_addr + t0 * 4)
        var rhs = List[Float32](length=w * tc, fill=Float32(0.0))
        var sol = List[Float32](length=w * tc, fill=Float32(0.0))
        var p_b = fp(Int(rhs.unsafe_ptr()))
        var p_x = fp(Int(sol.unsafe_ptr()))
        for t in range(w * tc):
            system_rhs_item[ANY](t, p_pos, p_tg, p_f0, n, tc, d, m, exact, kind, nu, psill, rng, nugget, p_b, flags)
        for t in range(w * tc):
            system_solve_item(t, p_inv, p_b, w, tc, p_x)
        for c in range(tc):
            system_finish(p_x, c, p_b, c, tc, p_z, 0, n, w, sill, offset, p_mean, p_var, c)
        _ = len(rhs)
        _ = len(sol)

    host_parallelize(_block, blocks, nt * w * (w + 64))


def predict_host[unbounded: Bool, models: Int = MODELS_COVARIANCE](q: PredictRequest) raises:
    var n = q.n
    var d = q.d
    var m = q.m
    var nt = q.nt
    var lfac = List[Float32](length=n * n, fill=Float32(0.0))
    var p_l = fp(q.l)
    for i in range(n * n):  # one copy of the stored factor into the solver's list, once per call
        lfac[i] = p_l.unsafe_load(i)
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var exact = q.exact
    var offset = q.offset
    var p_pos = fp(q.pos)
    var p_gr = fp(q.gr)
    var p_beta = fp(q.beta)
    var p_la = fp(q.la)
    var tg_addr = q.tg
    var f0_addr = q.f0
    var mean_addr = q.mean
    var var_addr = q.var_
    var blocks = (nt + GEO_HOST_BLOCK - 1) // GEO_HOST_BLOCK

    def _block(bk: Int) {imm lfac, imm n, imm d, imm m, imm nt, imm kind, imm nu, imm psill, imm rng, imm nugget,
                         imm exact, imm offset, imm p_pos, imm p_gr, imm p_beta, imm p_la, imm tg_addr,
                         imm f0_addr, imm mean_addr, imm var_addr}:
        var t0 = bk * GEO_HOST_BLOCK
        var tc = min(GEO_HOST_BLOCK, nt - t0)
        var p_tg = fp(tg_addr + t0 * d * 4)
        var p_f0 = fp(f0_addr + t0 * m * 4)
        var p_mean = fp(mean_addr + t0 * 4)
        var p_var = fp(var_addr + t0 * 4)
        var cross = List[Float32](length=n * tc, fill=Float32(0.0))
        var p_x = fp(Int(cross.unsafe_ptr()))
        for t in range(n * tc):
            cross_cell_item[unbounded, models](t, p_pos, p_tg, n, tc, d, exact, kind, nu, psill, rng, nugget, p_x)
        chol_host_trsm_lower(lfac, cross, n, tc)
        var scratch = List[Float32](length=max(tc * m, 1), fill=Float32(0.0))
        var p_s = fp(Int(scratch.unsafe_ptr()))
        for c in range(tc):
            finish_item[unbounded](c, p_x, n, tc, p_gr, m, p_beta, p_la, p_f0, p_pos, p_tg, d, kind, nu, psill, rng,
                                   nugget, offset, p_s, p_mean, p_var)
        _ = len(cross)
        _ = len(scratch)

    host_parallelize(_block, blocks, nt * n * (n + 2 * d + 64))
    _ = len(lfac)


def local_general_host[ANY: Bool = False](q: LocalRequest, flags: Int = 0) raises:
    """`local_host` for an indefinite model (`local_general_item`), one block of targets per task."""
    var n = q.n
    var d = q.d
    var m = q.m
    var k = q.k
    var nt = q.nt
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var exact = q.exact
    var offset = q.offset
    var p_pos = fp(q.pos)
    var p_fm = fp(q.fm)
    var p_zr = fp(q.zr)
    var tg_addr = q.tg
    var f0_addr = q.f0
    var mean_addr = q.mean
    var var_addr = q.var_
    var st_addr = q.status
    var words = local_general_words(k, m)
    var blocks = (nt + GEO_HOST_BLOCK - 1) // GEO_HOST_BLOCK

    def _block(bk: Int) {imm n, imm d, imm m, imm k, imm nt, imm kind, imm nu, imm psill, imm rng, imm nugget,
                         imm exact, imm offset, imm p_pos, imm p_fm, imm p_zr, imm tg_addr, imm f0_addr,
                         imm mean_addr, imm var_addr, imm st_addr, imm words, imm flags}:
        var t0 = bk * GEO_HOST_BLOCK
        var tc = min(GEO_HOST_BLOCK, nt - t0)
        var ws = List[Float32](length=tc * words, fill=Float32(0.0))
        var dist = List[Float32](length=tc * k, fill=Float32(0.0))
        var idx = List[Int32](length=tc * (2 * k + m), fill=Int32(0))  # the neighbours, then the pivots
        var p_ws = fp(Int(ws.unsafe_ptr()))
        var p_dist = fp(Int(dist.unsafe_ptr()))
        var p_idx = ip(Int(idx.unsafe_ptr()))
        var p_tg = fp(tg_addr + t0 * d * 4)
        var p_f0 = fp(f0_addr + t0 * m * 4)
        var p_mean = fp(mean_addr + t0 * 4)
        var p_var = fp(var_addr + t0 * 4)
        var p_st = ip(st_addr + t0 * 4)
        for c in range(tc):
            local_general_item[ANY](c, p_tg, p_f0, p_pos, p_zr, p_fm, n, d, m, kind, nu, psill, rng, nugget, exact,
                                    offset, k, tc, p_dist, p_idx, p_ws, p_mean, p_var, p_st, flags)
        _ = len(ws)
        _ = len(dist)
        _ = len(idx)

    host_parallelize(_block, blocks, nt * (n * (2 * d + 16) + words * 16 + 2 * k * k * k))


def local_host[unbounded: Bool, models: Int = MODELS_COVARIANCE](q: LocalRequest) raises:
    var n = q.n
    var d = q.d
    var m = q.m
    var k = q.k
    var nt = q.nt
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var exact = q.exact
    var offset = q.offset
    var p_pos = fp(q.pos)
    var p_fm = fp(q.fm)
    var p_zr = fp(q.zr)
    var tg_addr = q.tg
    var f0_addr = q.f0
    var mean_addr = q.mean
    var var_addr = q.var_
    var st_addr = q.status
    var words = local_words(k, m)
    var blocks = (nt + GEO_HOST_BLOCK - 1) // GEO_HOST_BLOCK

    def _block(bk: Int) {imm n, imm d, imm m, imm k, imm nt, imm kind, imm nu, imm psill, imm rng, imm nugget,
                         imm exact, imm offset, imm p_pos, imm p_fm, imm p_zr, imm tg_addr, imm f0_addr,
                         imm mean_addr, imm var_addr, imm st_addr, imm words}:
        var t0 = bk * GEO_HOST_BLOCK
        var tc = min(GEO_HOST_BLOCK, nt - t0)
        var ws = List[Float32](length=tc * words, fill=Float32(0.0))
        var dist = List[Float32](length=tc * k, fill=Float32(0.0))
        var idx = List[Int32](length=tc * k, fill=Int32(0))
        var p_ws = fp(Int(ws.unsafe_ptr()))
        var p_dist = fp(Int(dist.unsafe_ptr()))
        var p_idx = ip(Int(idx.unsafe_ptr()))
        var p_tg = fp(tg_addr + t0 * d * 4)
        var p_f0 = fp(f0_addr + t0 * m * 4)
        var p_mean = fp(mean_addr + t0 * 4)
        var p_var = fp(var_addr + t0 * 4)
        var p_st = ip(st_addr + t0 * 4)
        for c in range(tc):
            local_item[unbounded, models](c, p_tg, p_f0, p_pos, p_zr, p_fm, n, d, m, kind, nu, psill, rng, nugget, exact,
                                  offset, k, tc, p_dist, p_idx, p_ws, p_mean, p_var, p_st)
        _ = len(ws)
        _ = len(dist)
        _ = len(idx)

    host_parallelize(_block, blocks, nt * (n * (2 * d + 16) + words * 16 + 2 * k * k * k))


def bins_host(q: BinsRequest) raises:
    var chunks = (q.n + GEO_BINS_CHUNK - 1) // GEO_BINS_CHUNK
    var lo = List[Float32](length=max(chunks * q.d, 1), fill=Float32(0.0))
    var hi = List[Float32](length=max(chunks * q.d, 1), fill=Float32(0.0))
    var p_pos = fp(q.pos)
    var p_lo = fp(Int(lo.unsafe_ptr()))
    var p_hi = fp(Int(hi.unsafe_ptr()))
    var n = q.n
    var d = q.d

    def _chunk(c: Int) {imm p_pos, imm n, imm d, imm p_lo, imm p_hi}:
        bins_chunk_item(c, p_pos, n, d, p_lo, p_hi)

    _items(_chunk, chunks, n * d)
    bins_finish_item(p_lo, p_hi, chunks, d, q.nb, q.max_dist, fp(q.dst))
    _ = len(lo)
    _ = len(hi)


def eval_host[models: Int](q: EvalRequest) raises:
    var kind = q.model.kind
    var nu = q.model.nu
    var psill = q.model.psill
    var rng = q.model.rng
    var nugget = q.model.nugget
    var which = q.which
    var p_h = fp(q.h)
    var p_d = fp(q.dst)

    def _one(i: Int) {imm kind, imm nu, imm psill, imm rng, imm nugget, imm which, imm p_h, imm p_d}:
        eval_item[models](i, kind, nu, psill, rng, nugget, which, p_h, p_d)

    _items(_one, q.count, q.count * 16)


def fit_host[models: Int](q: FitRequest) raises:
    var ws = List[Float32](length=fit_words(max(q.nl, 1)), fill=Float32(0.0))
    fit_item[models](q.kind, q.nu, q.nl, fp(q.lags), fp(q.sv), fp(q.w), q.wmode, q.loss, fp(Int(ws.unsafe_ptr())), fp(q.theta),
             lp(q.stat))
    _ = len(ws)


def expfit_host[models: Int](q: ExpFitRequest, sphere: Bool = False) raises:
    """The host column of a kriging object's experimental variogram and fit: the same bodies, in the same order, as
    geostat/device.mojo `expfit_device`."""
    var n = q.n
    var d = q.d
    var nlags = q.nlags
    var range2 = List[Float32](length=2, fill=Float32(0.0))
    var span = RangeRequest(n, d, q.pos, Int(range2.unsafe_ptr()))
    if sphere:
        range_host[True](span)
    else:
        range_host(span)
    var edges = List[Float32](length=nlags + 1, fill=Float32(0.0))
    var dirs = List[Float32](length=d, fill=Float32(0.0))
    var gamma = List[Float32](length=nlags, fill=Float32(0.0))
    var mean_h = List[Float32](length=nlags, fill=Float32(0.0))
    var counts = List[Int64](length=nlags, fill=Int64(0))
    var pairs = VarioRequest(n, d, q.pos, q.z, nlags, Int(edges.unsafe_ptr()), 1, 1, Int(dirs.unsafe_ptr()),
                             Float32(0.0), Float32(0.0), 0, 0, Int(gamma.unsafe_ptr()), Int(mean_h.unsafe_ptr()),
                             Int(counts.unsafe_ptr()))
    pykrige_edges_item(fp(span.dst), nlags, fp(pairs.edges))
    if sphere:
        vario_host[True](pairs)
    else:
        vario_host(pairs)
    var p_stat = lp(q.stat)
    compact_lags_item(nlags, lp(pairs.n_pairs), fp(pairs.mean_h), fp(pairs.gamma), fp(q.lags), fp(q.sv), p_stat)
    if q.fit != 0:
        var ws = List[Float32](length=fit_words(max(nlags, 1)), fill=Float32(0.0))
        fit_item[models](q.kind, q.nu, Int(p_stat.unsafe_load(3)), fp(q.lags), fp(q.sv), fp(q.lags), q.wmode, q.loss,
                 fp(Int(ws.unsafe_ptr())), fp(q.theta), p_stat)
        _ = len(ws)
    _ = len(range2)
    _ = len(edges)
    _ = len(dirs)
    _ = len(gamma)
    _ = len(mean_h)
    _ = len(counts)


def prep_host(q: PrepRequest) raises:
    """The host column of RUN_PREP: the same items, in the same order, as geostat/device.mojo `prep_device`."""
    var n = q.n
    var d = q.d
    var p_pos = fp(q.pos)
    if q.aniso != 0:
        var p_cxy = fp(q.cxy)
        if q.centre == 0:
            var chunks = (n + GEO_BINS_CHUNK - 1) // GEO_BINS_CHUNK
            var lo = List[Float32](length=max(chunks * d, 1), fill=Float32(0.0))
            var hi = List[Float32](length=max(chunks * d, 1), fill=Float32(0.0))
            var p_lo = fp(Int(lo.unsafe_ptr()))
            var p_hi = fp(Int(hi.unsafe_ptr()))

            def _chunk(c: Int) {imm p_pos, imm n, imm d, imm p_lo, imm p_hi}:
                bins_chunk_item(c, p_pos, n, d, p_lo, p_hi)

            _items(_chunk, chunks, n * d)
            centre_finish_item(p_lo, p_hi, chunks, d, p_cxy)
            _ = len(lo)
            _ = len(hi)
        if d == 3:
            def _turn(i: Int) {imm p_pos, imm p_cxy}:
                aniso3_item(i, p_pos, p_cxy)

            _items(_turn, n, n)
        else:
            var cs = prep_angle(q.angle)
            var ca = cs[0]
            var sa = cs[1]
            var scaling = q.scaling

            def _rot(i: Int) {imm p_pos, imm p_cxy, imm ca, imm sa, imm scaling}:
                aniso_item(i, p_pos, p_cxy, ca, sa, scaling)

            _items(_rot, n, n)
    if q.m > 0:
        var m = q.m
        var linear = q.linear
        var n_spec = q.n_spec
        var p_spec = fp(q.spec)
        var p_fm = fp(q.fm)

        def _row(i: Int) {imm p_pos, imm d, imm m, imm linear, imm p_spec, imm n_spec, imm n, imm p_fm}:
            drift_row_item(i, p_pos, d, m, linear, p_spec, n_spec, n, p_fm)

        _items(_row, n, n * m)
    if q.z != 0:
        var p_z = fp(q.z)
        var offset = q.offset

        def _off(i: Int) {imm p_z, imm offset}:
            offset_item(i, p_z, offset)

        _items(_off, n, n)


def run_host(address: Int, count: Int) raises:
    """RUN of a request on the host column (the door)."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op == RUN_RANGE:
        range_host(RangeRequest.read(reader))
    elif op == RUN_VARIO:
        vario_host(VarioRequest.read(reader))
    elif op == RUN_FACTOR:
        var q = FactorRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        if models == MODELS_UNBOUNDED:
            factor_host[True](q)
        elif models == MODELS_MATERN:
            factor_host[False, MODELS_MATERN](q)
        else:
            factor_host[False](q)
    elif op == RUN_PREDICT:
        var q = PredictRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        var route = route_word(reader)
        if route != 0:
            predict_general_host[True](q, route)
        elif models == MODELS_UNBOUNDED:
            predict_host[True](q)
        elif models == MODELS_PERIODIC:
            predict_general_host(q)
        elif models == MODELS_MATERN:
            predict_host[False, MODELS_MATERN](q)
        else:
            predict_host[False](q)
    elif op == RUN_LOCAL:
        var q = LocalRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        var route = route_word(reader)
        if route != 0:
            local_general_host[True](q, route)
        elif models == MODELS_UNBOUNDED:
            local_host[True](q)
        elif models == MODELS_PERIODIC:
            local_general_host(q)
        elif models == MODELS_MATERN:
            local_host[False, MODELS_MATERN](q)
        else:
            local_host[False](q)
    elif op == RUN_BINS:
        bins_host(BinsRequest.read(reader))
    elif op == RUN_EVAL:
        var q = EvalRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        if models == MODELS_UNBOUNDED:
            eval_host[MODELS_UNBOUNDED](q)
        elif models == MODELS_PERIODIC:
            eval_host[MODELS_PERIODIC](q)
        elif models == MODELS_MATERN:
            eval_host[MODELS_MATERN](q)
        else:
            eval_host[MODELS_COVARIANCE](q)
    elif op == RUN_FIT:
        var q = FitRequest.read(reader)
        var models = models_of(q.kind, q.nu)
        if models == MODELS_UNBOUNDED:
            fit_host[MODELS_UNBOUNDED](q)
        elif models == MODELS_PERIODIC:
            fit_host[MODELS_PERIODIC](q)
        elif models == MODELS_MATERN:
            fit_host[MODELS_MATERN](q)
        else:
            fit_host[MODELS_COVARIANCE](q)
    elif op == RUN_EXPFIT:
        var q = ExpFitRequest.read(reader)
        var models = models_of(q.kind, q.nu)
        var sphere = (route_word(reader) & GEO_SPHERE) != 0
        if models == MODELS_UNBOUNDED:
            expfit_host[MODELS_UNBOUNDED](q, sphere)
        elif models == MODELS_PERIODIC:
            expfit_host[MODELS_PERIODIC](q, sphere)
        elif models == MODELS_MATERN:
            expfit_host[MODELS_MATERN](q, sphere)
        else:
            expfit_host[MODELS_COVARIANCE](q, sphere)
    elif op == RUN_PREP:
        prep_host(PrepRequest.read(reader))
    elif op == RUN_SYSTEM:
        var q = SystemRequest.read(reader)
        var route = route_word(reader)
        if route != 0:
            system_host[True](q, route)
        else:
            system_host(q)
    elif op == RUN_PINV:
        pinv_host(PinvRequest.read(reader))
    elif op == RUN_STATS:
        stats_host(StatsRequest.read(reader))
    elif op == RUN_DRIFT:
        drift_host(DriftRequest.read(reader))
    else:
        raise Error("RuntimeError: unknown geostat request " + String(op))
