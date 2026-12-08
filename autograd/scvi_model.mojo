# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scVI (Lopez et al. 2018; scvi-tools `scvi.model.SCVI` / `scvi.module.VAE`) as captured programs trained by
Program.fit (lane scvi-2, 2026-11-29). RUN only: typed values in, typed values out; the Python boundary is
providers/python/scvi_pyapi_door.mojo.

THE MODEL (scvi-tools VAE with its defaults' meaning; every layer an existing tape operation):
  encoder (FCLayers, n_layers): per layer [concat(h, batch one-hot) when the layer takes covariates] -> Linear ->
    BatchNorm1d(momentum 0.01, eps 0.001) when batch norm is on for the encoder -> LayerNorm(no affine) when layer
    norm is on -> ReLU -> Dropout(dropout_rate) in training. Input log1p(counts) (log_variational). The encoder
    takes the batch only with encode_covariates (into layer 0, and every layer with deeply_inject_covariates).
  q_m = Linear(h), q_v = exp(Linear(h)) + 1e-4; z = q_m + sqrt(q_v) * eps (eps: randn_like, the counter stream;
    Program.fit draws new noise every step); latent_distribution "ln": z = softmax(z).
  library: use_observed_lib_size: log(sum counts); otherwise a one-layer encoder's sample, with the KL against
    N(per-batch mean, per-batch variance) of the training data's log library sizes (scvi-tools `_init_library_size`,
    population variance).
  decoder (FCLayers, n_layers, no dropout): input z with the batch one-hot (layer 0, and every layer with
    deeply_inject_covariates) -> px; px_scale = softmax(Linear(px)); px_rate = exp(library) px_scale;
    px_r: 'gene' a (1, G) parameter, 'gene-batch' one-hot(batch) @ (B, G), 'gene-label' one-hot(labels) @ (L, G),
    'gene-cell' Linear(px); theta = exp(px_r); px_dropout = Linear(px) (zinb).
  loss (the training program's output) = mean over the minibatch of
    reconst + kl_weight * KL(q(z) || N(0, I)) + KL_library, reconst = -sum_g log p(x | ...) (zinb_log_prob,
    nb_log_prob or poisson_log_prob of lane scvi-1). kl_weight is a (1, 1) parameter Program.fit's schedule writes
    (FitExtras: scvi-tools' KL warm-up). The validation program is the evaluation capture (batch norm on running
    statistics, no dropout) and outputs the mean of reconst + KL (kl weight 1): scvi-tools' elbo_validation.
  A batch covariate enters only when there are at least two batches (FCLayers' n_cat > 1 rule).

PARAMETERS: one flat float32 vector in the order of `ScviLayout` (each Linear's (in, out) weight then its (1, out)
bias; batch norm's weight, bias, running mean, running variance; the px_r parameter; the library statistics). Its
host copy is the fitted state (`params_`); every call uploads it once and a fit writes it back once.

BITS: every operation is a tape op or one of its kernels (one fixed order on every vendor and the host column);
the initialisation is the Sequential initializer's kernel (OP_AGM_INIT_UNIFORM, U(-1/sqrt(fan_in), 1/sqrt(fan_in)),
torch.nn.Linear's bounds) and randn_like's stream for px_r (torch.randn); the split is Program.fit's permutation.
"""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY, OP_FILL, OP_ONE_HOT, OP_SCALE, OP_SEQ_IOTA, OPT_ADAM, dummy_ptr
from std.memory import bitcast
from core.cast_in import CastIn
from autograd.rankn import ShapeN
from autograd.ops_api import (
    OpsSession, OPS_LINEAR, OPS_RELU, OPS_DROPOUT, OPS_CONCAT, OPS_LAYER_NORM, OPS_EXP, OPS_LOG, OPS_SQRT,
    OPS_ADD, OPS_SUB, OPS_MUL, OPS_DIV, OPS_SUM, OPS_MEAN, OPS_SOFTMAX, OPS_SCALE, OPS_MATMUL, OPS_MAX,
    OPS_TRANSPOSE, OPS_SIGN,
)
from autograd.session_ops_rest import SOR_BATCH_NORM
from autograd.special_session import (
    OPS_SPF_RANDN_LIKE, OPS_SPF_NB_LOG_PROB, OPS_SPF_ZINB_LOG_PROB, OPS_SPF_POISSON_LOG_PROB,
)
from autograd.special_api import spf_gamma_sample, spf_poisson_sample, spf_zi_zero_into
from autograd.special_api import SpfCsr, spf_no_csr, spf_csr_rows_into, spf_take_cols_into, spf_ln_mean_into
from autograd.special_ops import OP_SPF_RANDN, spf_seed_args
from autograd.model import SCHED_CONSTANT
from autograd.model_ops import OP_AGM_INIT_UNIFORM
from autograd.ops import OP_AG_ACCUMULATE, OP_AG_TRANSPOSE
from autograd.data import permutation, gather_rows
from autograd.cast_ops import upload_cast, upload_cast_i32
from autograd.tape import Tape
from autograd.program_runtime import (
    train_program_extras, FitExtras, parameter_buffers, replay_values_prepared,
)
from autograd.program_replay_metadata import PreparedProgramReplay
from autograd.program import OpsProgram
from autograd.session_ops_extra import sox_logsumexp
from checks.numerics import identical_sqrt, identical_log64
from autograd.scvi_sabotage import SCVI_SABOTAGE_KL, SCVI_SABOTAGE_KL_HOST
from autograd.scvi_sabotage_marginal import SCVI_SABOTAGE_MARGINAL, SCVI_SABOTAGE_MARGINAL_HOST
from std.memory import unsafe_memcpy

# ---------------------------------------------------------------- the configuration words (the door's ints)
# cfg ints: [genes, batches, labels, hidden, latent, layers, dispersion, likelihood, latent_kind, observed_lib,
#            encode_covariates, deeply_inject, bn_encoder, bn_decoder, ln_encoder, ln_decoder]; floats [dropout]
# Lane seeds round 2: the stream constants XORed into the key of the two draws that are not training noise. The
# normal initialisation read randn_like's stream j (slot index) under the user's seed and the split read epoch 0's
# permutation key, so a training step whose randn / dropout counter equalled j drew the init's words, and the split
# shared epoch 0's key. Under its own key neither shares a (key, counter) with a training draw. Bits change: px_r
# init and the train/validation split, every column together.
comptime SCVI_INIT_NORMAL_KEY: UInt64 = 0x5343564920494E49  # "SCVI INI"
comptime SCVI_SPLIT_KEY: UInt64 = 0x5343564920535054  # "SCVI SPT"
comptime SCVI_CFG_INTS = 16
comptime SCVI_DISP_GENE = 0
comptime SCVI_DISP_GENE_BATCH = 1
comptime SCVI_DISP_GENE_LABEL = 2
comptime SCVI_DISP_GENE_CELL = 3
comptime SCVI_LIK_ZINB = 0
comptime SCVI_LIK_NB = 1
comptime SCVI_LIK_POISSON = 2
comptime SCVI_LATENT_NORMAL = 0
comptime SCVI_LATENT_LN = 1
#: scvi-tools Encoder var_eps
comptime SCVI_VAR_EPS = Float32(1.0e-4)
#: scvi-tools FCLayers BatchNorm1d(momentum=0.01, eps=0.001), LayerNorm eps (torch default)
comptime SCVI_BN_MOMENTUM = Float32(0.01)
comptime SCVI_BN_EPS = Float32(0.001)
comptime SCVI_LN_EPS = Float32(1.0e-5)
#: the count likelihoods' guard (scvi-tools eps=1e-8)
comptime SCVI_COUNT_EPS = Float32(1.0e-8)

# slot kinds of the flat vector (their initialisation)
comptime _K_UNIFORM = 0  # U(-1/sqrt(fan_in), 1/sqrt(fan_in)), trained
comptime _K_ONES = 1     # batch norm weight, trained
comptime _K_ZEROS = 2    # batch norm bias, trained
comptime _K_NORMAL = 3   # px_r (torch.randn), trained
comptime _K_STATE0 = 4   # running mean (state, zeros)
comptime _K_STATE1 = 5   # running variance (state, ones)
comptime _K_LIB = 6      # library statistics (constants of the fit)

# inference operations (the door's op word)
comptime SCVI_LATENT = 1
comptime SCVI_NORMALIZED = 2
comptime SCVI_PREDICTIVE = 3
comptime SCVI_ELBO = 4
comptime SCVI_RECONSTRUCTION = 5
#: get_marginal_ll (lane ref-gaps-1): the door's op word 7, tested after every older inference word
comptime SCVI_MARGINAL_LL = 7


struct ScviConfig(Copyable, Movable):
    var genes: Int
    var batches: Int
    var labels: Int
    var hidden: Int
    var latent: Int
    var layers: Int
    var dispersion: Int
    var likelihood: Int
    var latent_kind: Int
    var observed_lib: Bool
    var encode_cov: Bool
    var deep_inject: Bool
    var bn_enc: Bool
    var bn_dec: Bool
    var ln_enc: Bool
    var ln_dec: Bool
    var dropout: Float32

    def __init__(out self, ints: List[Int], floats: List[Float64]) raises:
        if len(ints) != SCVI_CFG_INTS or len(floats) != 1:
            raise Error("native SCVI: invalid model descriptor")
        self.genes = ints[0]
        self.batches = ints[1]
        self.labels = ints[2]
        self.hidden = ints[3]
        self.latent = ints[4]
        self.layers = ints[5]
        self.dispersion = ints[6]
        self.likelihood = ints[7]
        self.latent_kind = ints[8]
        self.observed_lib = ints[9] != 0
        self.encode_cov = ints[10] != 0
        self.deep_inject = ints[11] != 0
        self.bn_enc = ints[12] != 0
        self.bn_dec = ints[13] != 0
        self.ln_enc = ints[14] != 0
        self.ln_dec = ints[15] != 0
        self.dropout = Float32(floats[0])
        if self.genes < 1 or self.batches < 1 or self.labels < 1:
            raise Error("ValueError: SCVI needs at least one gene, one batch and one label")
        if self.hidden < 1 or self.latent < 1 or self.layers < 1:
            raise Error("ValueError: SCVI: n_hidden, n_latent and n_layers must be positive integers")
        if self.dispersion < 0 or self.dispersion > 3 or self.likelihood < 0 or self.likelihood > 2:
            raise Error("native SCVI: invalid dispersion or likelihood word")
        if not (self.dropout >= Float32(0)) or not (self.dropout < Float32(1)):
            raise Error("ValueError: SCVI: dropout_rate must be in [0, 1)")

    def cov(self) -> Int:
        """The batch covariate's width: the one-hot of two or more batches, else none (FCLayers' n_cat > 1)."""
        return self.batches if self.batches > 1 else 0


@fieldwise_init
struct ScviSlot(ImplicitlyCopyable, Movable):
    var offset: Int
    var rows: Int
    var cols: Int
    var kind: Int
    var fan_in: Int

    def count(self) -> Int:
        return self.rows * self.cols

    def trained(self) -> Bool:
        return self.kind <= _K_NORMAL


struct ScviLayout(Movable):
    """The flat vector's slots, in the order `_ScviGraph` reads them (module docstring)."""
    var slots: List[ScviSlot]
    var total: Int

    def __init__(out self, cfg: ScviConfig):
        self.slots = List[ScviSlot]()
        self.total = 0
        var c = cfg.cov()
        for i in range(cfg.layers):  # driver-loop: over encoder layers (model structure)
            var fin = (cfg.genes if i == 0 else cfg.hidden) + (c if cfg.encode_cov and (i == 0 or cfg.deep_inject) else 0)
            self._layer(fin, cfg.hidden, cfg.bn_enc)
        self._linear(cfg.hidden, cfg.latent)
        self._linear(cfg.hidden, cfg.latent)
        if not cfg.observed_lib:
            self._layer(cfg.genes + (c if cfg.encode_cov else 0), cfg.hidden, cfg.bn_enc)
            self._linear(cfg.hidden, 1)
            self._linear(cfg.hidden, 1)
        for i in range(cfg.layers):  # driver-loop: over decoder layers (model structure)
            var fin = (cfg.latent if i == 0 else cfg.hidden) + (c if (i == 0 or cfg.deep_inject) else 0)
            self._layer(fin, cfg.hidden, cfg.bn_dec)
        self._linear(cfg.hidden, cfg.genes)  # px_scale
        if cfg.dispersion == SCVI_DISP_GENE_CELL:
            self._linear(cfg.hidden, cfg.genes)
        elif cfg.dispersion == SCVI_DISP_GENE:
            self._slot(1, cfg.genes, _K_NORMAL, 1)
        elif cfg.dispersion == SCVI_DISP_GENE_BATCH:
            self._slot(cfg.batches, cfg.genes, _K_NORMAL, 1)
        else:
            self._slot(cfg.labels, cfg.genes, _K_NORMAL, 1)
        if cfg.likelihood == SCVI_LIK_ZINB:
            self._linear(cfg.hidden, cfg.genes)  # px_dropout
        if not cfg.observed_lib:
            self._slot(cfg.batches, 1, _K_LIB, 1)  # log library mean per batch
            self._slot(cfg.batches, 1, _K_LIB, 1)  # log library variance per batch

    def _slot(mut self, rows: Int, cols: Int, kind: Int, fan_in: Int):
        self.slots.append(ScviSlot(self.total, rows, cols, kind, fan_in))
        self.total += rows * cols

    def _linear(mut self, fin: Int, fout: Int):
        self._slot(fin, fout, _K_UNIFORM, fin)
        self._slot(1, fout, _K_UNIFORM, fin)

    def _layer(mut self, fin: Int, fout: Int, bn: Bool):
        self._linear(fin, fout)
        if bn:
            self._slot(1, fout, _K_ONES, 1)
            self._slot(1, fout, _K_ZEROS, 1)
            self._slot(1, fout, _K_STATE0, 1)
            self._slot(1, fout, _K_STATE1, 1)


def scvi_param_count(cfg: ScviConfig) -> Int:
    """The flat vector's length for `cfg` (the door allocates the fitted state with it)."""
    return ScviLayout(cfg).total


# ---------------------------------------------------------------- session helpers
def _dev_tensor[E: Exec & Movable & Deinitable](mut s: OpsSession[E], src: FP, rows: Int, cols: Int) raises -> Int:
    """A session tensor holding a copy of `rows * cols` executor words at `src` (the session owns the copy)."""
    var n = rows * cols
    var buf = s.ex.alloc(n)
    var a = Args()
    a.p0 = src
    a.p1 = buf
    s.ex.launch[OP_COPY](a, n)
    var t = s.tape.variable_nd(s.ex, buf, ShapeN.matrix(rows, cols), False)
    return s._add(t, Int(buf), False, 0)


def _const[E: Exec & Movable & Deinitable](mut s: OpsSession[E], rows: Int, cols: Int, value: Float32) raises -> Int:
    """A (rows, cols) tensor of `value` (a program parameter, read in place: never recomputed per step)."""
    var buf = s.ex.alloc(rows * cols)
    var a = Args()
    a.p0 = buf
    a.f0 = value
    s.ex.launch[OP_FILL](a, rows * cols)
    var t = s.tape.variable_nd(s.ex, buf, ShapeN.matrix(rows, cols), False)
    return s._add(t, Int(buf), False, 0)


def _upload_params[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], lay: ScviLayout, params_addr: Int,
) raises -> List[Int]:
    """Every slot of the host flat vector at `params_addr` as a session tensor, running statistics as state."""
    var out = List[Int](capacity=len(lay.slots))
    for j in range(len(lay.slots)):  # driver-loop: over parameter slots (model structure)
        var sl = lay.slots[j]
        var h = s.upload_nd(CastIn.f32_c(params_addr + 4 * sl.offset, sl.rows, sl.cols),
                            ShapeN.matrix(sl.rows, sl.cols), False)
        if sl.kind == _K_STATE0 or sl.kind == _K_STATE1:
            s.declare_state(h)
        out.append(h)
    return out^


def _init_params[E: Exec & Movable & Deinitable](mut s: OpsSession[E], lay: ScviLayout, seed: UInt64,
                                                 params_addr: Int) raises:
    """Initialise the flat vector on the executor (module docstring, BITS) and write it to the host copy."""
    var P = s.ex.alloc(max(1, lay.total))
    try:
        for j in range(len(lay.slots)):  # driver-loop: over parameter slots (model structure), one launch each
            var sl = lay.slots[j]
            var n = sl.count()
            if sl.kind == _K_UNIFORM:
                var a = Args()
                a.p0 = P + sl.offset
                a.i2 = sl.offset
                a.i3 = Int(seed & UInt64(0xFFFF))
                a.i4 = Int((seed >> 16) & UInt64(0xFFFF))
                a.i5 = Int((seed >> 32) & UInt64(0xFFFF))
                a.i6 = Int((seed >> 48) & UInt64(0xFFFF))
                a.f0 = Float32(1.0) / identical_sqrt(Float32(sl.fan_in))
                s.ex.launch[OP_AGM_INIT_UNIFORM](a, n)
            elif sl.kind == _K_NORMAL:
                var r = spf_seed_args(seed ^ SCVI_INIT_NORMAL_KEY, j)  # its own key (SCVI_INIT_NORMAL_KEY)
                r.p0 = P + sl.offset
                s.ex.launch[OP_SPF_RANDN](r, n)
            else:
                var f = Args()
                f.p0 = P + sl.offset
                f.f0 = Float32(1) if (sl.kind == _K_ONES or sl.kind == _K_STATE1) else Float32(0)
                s.ex.launch[OP_FILL](f, n)
        s.ex.download(FP(unsafe_from_address=params_addr), P, lay.total)
    finally:
        s.ex.free(P)


def _download_params[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], lay: ScviLayout, hs: List[Int], params_addr: Int,
) raises:
    for j in range(len(lay.slots)):  # driver-loop: over parameter slots (model structure)
        s.download(hs[j], FP(unsafe_from_address=params_addr + 4 * lay.slots[j].offset))


def _op1[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, a: Int) raises -> Int:
    var hs: List[Int] = [a]
    return s.op(code, hs, List[Int](), List[Float32]())


def _op2[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, a: Int, b: Int) raises -> Int:
    var hs: List[Int] = [a, b]
    return s.op(code, hs, List[Int](), List[Float32]())


def _scale[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int, f: Float32) raises -> Int:
    var hs: List[Int] = [a]
    var fs: List[Float32] = [f]
    return s.op(OPS_SCALE, hs, List[Int](), fs)


def _row_sum[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int) raises -> Int:
    var hs: List[Int] = [a]
    var ints: List[Int] = [1]
    return s.op(OPS_SUM, hs, ints, List[Float32]())


def _linear[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, w: Int, b: Int) raises -> Int:
    var hs: List[Int] = [x, w, b]
    var ints: List[Int] = [0]
    return s.op(OPS_LINEAR, hs, ints, List[Float32]())


# ---------------------------------------------------------------- the graph
struct _ScviGraph(Movable):
    """One forward of the model as session operations (logged for capture), reading the parameter handles in
    ScviLayout's order. `training`: batch norm on the minibatch's statistics (updating the running ones) and
    dropout; otherwise the evaluation form."""
    var hs: List[Int]
    var at: Int
    var one: Int
    var var_eps: Int
    var kl_weight: Int
    var ln_ones: Int
    var ln_zeros: Int
    var seed_lo: Int
    var seed_hi: Int
    var counter: Int
    # outputs of the last forward
    var q_m: Int
    var q_v: Int
    var z: Int
    var px_scale: Int
    var px_rate: Int
    var theta: Int
    var pi: Int
    var reconst: Int
    var kl: Int
    var kl_z: Int
    # lane ref-gaps-1 (get_marginal_ll's log weights, `log_weight`): the untransformed z sample, and with a latent
    # library its sample, its posterior (ql_m, ql_v) and its prior (lm, lv). Handles only: the forward records
    # nothing more for them.
    var z_raw: Int
    var lib: Int
    var ql_m: Int
    var ql_v: Int
    var lm: Int
    var lv: Int

    def __init__[E: Exec & Movable & Deinitable](out self, mut s: OpsSession[E], cfg: ScviConfig,
                                                 var hs: List[Int], seed: UInt64) raises:
        self.hs = hs^
        self.at = 0
        self.one = _const(s, 1, 1, Float32(1))
        self.var_eps = _const(s, 1, 1, SCVI_VAR_EPS)
        self.kl_weight = _const(s, 1, 1, Float32(1))
        self.ln_ones = _const(s, 1, cfg.hidden, Float32(1))
        self.ln_zeros = _const(s, 1, cfg.hidden, Float32(0))
        self.seed_lo = Int(seed & UInt64(0xFFFFFFFF))
        self.seed_hi = Int(seed >> 32)
        self.counter = 0
        self.q_m = 0
        self.q_v = 0
        self.z = 0
        self.px_scale = 0
        self.px_rate = 0
        self.theta = 0
        self.pi = 0
        self.reconst = 0
        self.kl = 0
        self.kl_z = 0
        self.z_raw = 0
        self.lib = 0
        self.ql_m = 0
        self.ql_v = 0
        self.lm = 0
        self.lv = 0

    def next(mut self) -> Int:
        var h = self.hs[self.at]
        self.at += 1
        return h

    def _head[E: Exec & Movable & Deinitable](mut self, mut s: OpsSession[E], h: Int) raises -> Int:
        """Linear(h) with the next weight and bias, read in that order."""
        var w = self.next()
        var b = self.next()
        return _linear(s, h, w, b)

    def _fc[E: Exec & Movable & Deinitable](
        mut self, mut s: OpsSession[E], h: Int, cov: Int, bn: Bool, ln: Bool, p_drop: Float32, training: Bool,
    ) raises -> Int:
        var x = h
        if cov != 0:
            var cs: List[Int] = [h, cov]
            var axis: List[Int] = [1]
            x = s.op(OPS_CONCAT, cs, axis, List[Float32]())
        var w = self.next()
        var b = self.next()
        var y = _linear(s, x, w, b)
        if bn:
            var g = self.next()
            var be = self.next()
            var rm = self.next()
            var rv = self.next()
            var bs: List[Int] = [y, rm, rv, g, be]
            var bi: List[Int] = [1 if training else 0, 1, 1]
            var bf: List[Float32] = [SCVI_BN_MOMENTUM, SCVI_BN_EPS]
            y = s.op(SOR_BATCH_NORM, bs, bi, bf)
        if ln:
            var ls: List[Int] = [y, self.ln_ones, self.ln_zeros]
            var lf: List[Float32] = [SCVI_LN_EPS]
            y = s.op(OPS_LAYER_NORM, ls, List[Int](), lf)
        y = _op1(s, OPS_RELU, y)
        if training and p_drop > Float32(0):
            self.counter += 1
            var ds: List[Int] = [y]
            var di: List[Int] = [self.seed_lo, self.seed_hi, self.counter]
            var df: List[Float32] = [p_drop]
            y = s.op(OPS_DROPOUT, ds, di, df)
        return y

    def _sample[E: Exec & Movable & Deinitable](mut self, mut s: OpsSession[E], m: Int, v: Int) raises -> Int:
        """m + sqrt(v) * eps, eps = randn_like(m) on this graph's next counter."""
        self.counter += 1
        var rs: List[Int] = [m]
        var ri: List[Int] = [self.seed_lo, self.seed_hi, self.counter]
        var eps = s.op(OPS_SPF_RANDN_LIKE, rs, ri, List[Float32]())
        return _op2(s, OPS_ADD, m, _op2(s, OPS_MUL, _op1(s, OPS_SQRT, v), eps))

    def forward[E: Exec & Movable & Deinitable](
        mut self, mut s: OpsSession[E], cfg: ScviConfig, x: Int, b_enc: Int, b_dec: Int, lab: Int, training: Bool,
        latent_only: Bool = False,
    ) raises:
        """The whole forward and its loss terms (module docstring); fills the output handles. `latent_only` (lane
        scvi-3: get_latent_representation's capture) stops after the encoder: q_m, q_v and z only."""
        self.at = 0
        var c = cfg.cov()
        var drop = cfg.dropout if training else Float32(0)
        var x_log = _op1(s, OPS_LOG, _op2(s, OPS_ADD, x, self.one))  # log1p of the counts (log_variational)
        var h = x_log
        for i in range(cfg.layers):  # driver-loop: over encoder layers (model structure)
            var cov = b_enc if c > 0 and cfg.encode_cov and (i == 0 or cfg.deep_inject) else 0
            h = self._fc(s, h, cov, cfg.bn_enc, cfg.ln_enc, drop, training)
        self.q_m = self._head(s, h)
        self.q_v = _op2(s, OPS_ADD, _op1(s, OPS_EXP, self._head(s, h)), self.var_eps)
        var untran = self._sample(s, self.q_m, self.q_v)
        self.z = untran
        self.z_raw = untran
        if cfg.latent_kind == SCVI_LATENT_LN:
            self.z = _op1(s, OPS_SOFTMAX, untran)
        if latent_only:
            return
        # KL(q(z) || N(0, I)) per cell: 0.5 sum(q_v + q_m^2 - log q_v) - latent / 2
        var kt = _op2(s, OPS_SUB, _op2(s, OPS_ADD, self.q_v, _op2(s, OPS_MUL, self.q_m, self.q_m)),
                      _op1(s, OPS_LOG, self.q_v))
        var kl_const = Float32(-0.5) * Float32(cfg.latent)
        comptime if (SCVI_SABOTAGE_KL and E.IS_DEVICE) or (SCVI_SABOTAGE_KL_HOST and not E.IS_DEVICE):
            kl_const = Float32(0)  # SABOTAGE: the KL's -n_latent / 2 dropped
        self.kl_z = _op2(s, OPS_ADD, _scale(s, _row_sum(s, kt), Float32(0.5)), _const(s, 1, 1, kl_const))
        var library: Int
        var kl_l = 0
        if cfg.observed_lib:
            library = _op1(s, OPS_LOG, _row_sum(s, x))
        else:
            var cov = b_enc if c > 0 and cfg.encode_cov else 0
            var hl = self._fc(s, x_log, cov, cfg.bn_enc, cfg.ln_enc, drop, training)
            var ql_m = self._head(s, hl)
            var ql_v = _op2(s, OPS_ADD, _op1(s, OPS_EXP, self._head(s, hl)), self.var_eps)
            library = self._sample(s, ql_m, ql_v)
            # the library statistics are the layout's last two slots; read them out of order
            var lib_mean = self.hs[len(self.hs) - 2]
            var lib_var = self.hs[len(self.hs) - 1]
            var lm = _op2(s, OPS_MATMUL, b_enc, lib_mean)
            var lv = _op2(s, OPS_MATMUL, b_enc, lib_var)
            # KL(N(ql_m, ql_v) || N(lm, lv)) = 0.5 (log lv - log ql_v + (ql_v + (ql_m - lm)^2) / lv - 1)
            var d = _op2(s, OPS_SUB, ql_m, lm)
            var r = _op2(s, OPS_DIV, _op2(s, OPS_ADD, ql_v, _op2(s, OPS_MUL, d, d)), lv)
            var t = _op2(s, OPS_SUB, _op2(s, OPS_ADD, _op2(s, OPS_SUB, _op1(s, OPS_LOG, lv), _op1(s, OPS_LOG, ql_v)), r),
                         self.one)
            kl_l = _scale(s, t, Float32(0.5))
            self.lib = library
            self.ql_m = ql_m
            self.ql_v = ql_v
            self.lm = lm
            self.lv = lv
        var px = self.z
        for i in range(cfg.layers):  # driver-loop: over decoder layers (model structure)
            var cov = b_dec if c > 0 and (i == 0 or cfg.deep_inject) else 0
            px = self._fc(s, px, cov, cfg.bn_dec, cfg.ln_dec, Float32(0), training)
        self.px_scale = _op1(s, OPS_SOFTMAX, self._head(s, px))
        self.px_rate = _op2(s, OPS_MUL, _op1(s, OPS_EXP, library), self.px_scale)
        var px_r: Int
        if cfg.dispersion == SCVI_DISP_GENE_CELL:
            px_r = self._head(s, px)
        elif cfg.dispersion == SCVI_DISP_GENE:
            # a (1, G) row broadcast to the minibatch's (n, G) by 0 * counts + px_r (no captured row count)
            px_r = _op2(s, OPS_ADD, _scale(s, x, Float32(0)), self.next())
        elif cfg.dispersion == SCVI_DISP_GENE_BATCH:
            px_r = _op2(s, OPS_MATMUL, b_dec, self.next())
        else:
            px_r = _op2(s, OPS_MATMUL, lab, self.next())
        self.theta = _op1(s, OPS_EXP, px_r)
        var eps: List[Float32] = [SCVI_COUNT_EPS]
        var logp: Int
        if cfg.likelihood == SCVI_LIK_ZINB:
            self.pi = self._head(s, px)
            var zs: List[Int] = [x, self.px_rate, self.theta, self.pi]
            logp = s.op(OPS_SPF_ZINB_LOG_PROB, zs, List[Int](), eps)
        elif cfg.likelihood == SCVI_LIK_NB:
            self.pi = self.px_scale
            var ns: List[Int] = [x, self.px_rate, self.theta]
            logp = s.op(OPS_SPF_NB_LOG_PROB, ns, List[Int](), eps)
        else:
            self.pi = self.px_scale
            var ps: List[Int] = [x, self.px_rate]
            logp = s.op(OPS_SPF_POISSON_LOG_PROB, ps, List[Int](), List[Float32]())
        self.reconst = _scale(s, _row_sum(s, logp), Float32(-1))
        self.kl = self.kl_z if cfg.observed_lib else _op2(s, OPS_ADD, self.kl_z, kl_l)
        if not cfg.observed_lib:
            self.kl_z = _op2(s, OPS_ADD, _op2(s, OPS_MUL, self.kl_weight, self.kl_z), kl_l)
        else:
            self.kl_z = _op2(s, OPS_MUL, self.kl_weight, self.kl_z)

    def log_weight[E: Exec & Movable & Deinitable](mut self, mut s: OpsSession[E], cfg: ScviConfig,
                                                   shift: Float32) raises -> Int:
        """get_marginal_ll's importance log weight of each cell's one posterior sample (lane ref-gaps-1; scvi-tools
        VAE.marginal_ll): log p(x | z, l) + log p(z) - log q(z | x), with a latent library also
        + log p(l) - log q(l | x), plus `shift` (minus the log of the sample count, so the logsumexp over the
        samples is the estimate). The 2 pi terms of the two normal densities cancel:
        log p(z) - log q(z | x) = 0.5 sum_k ((z - q_m)^2 / q_v + log q_v - z^2), z the untransformed sample (the
        normal whose density q is), and likewise for the library with its prior N(lm, lv). Built after
        `forward` (evaluation form) for the marginal capture only; (m, 1)."""
        var dz = _op2(s, OPS_SUB, self.z_raw, self.q_m)
        var tz = _op2(s, OPS_SUB, _op2(s, OPS_ADD, _op2(s, OPS_DIV, _op2(s, OPS_MUL, dz, dz), self.q_v),
                                       _op1(s, OPS_LOG, self.q_v)), _op2(s, OPS_MUL, self.z_raw, self.z_raw))
        var lw = _op2(s, OPS_SUB, _scale(s, _row_sum(s, tz), Float32(0.5)), self.reconst)
        if not cfg.observed_lib:
            var dq = _op2(s, OPS_SUB, self.lib, self.ql_m)
            var dp = _op2(s, OPS_SUB, self.lib, self.lm)
            var tq = _op2(s, OPS_ADD, _op2(s, OPS_DIV, _op2(s, OPS_MUL, dq, dq), self.ql_v), _op1(s, OPS_LOG, self.ql_v))
            var tp = _op2(s, OPS_ADD, _op2(s, OPS_DIV, _op2(s, OPS_MUL, dp, dp), self.lv), _op1(s, OPS_LOG, self.lv))
            lw = _op2(s, OPS_ADD, lw, _scale(s, _op2(s, OPS_SUB, tq, tp), Float32(0.5)))
        var by = shift
        comptime if (SCVI_SABOTAGE_MARGINAL and E.IS_DEVICE) or (SCVI_SABOTAGE_MARGINAL_HOST and not E.IS_DEVICE):
            by = Float32(0)  # SABOTAGE: the -log(n_mc_samples) shift dropped
        return _op2(s, OPS_ADD, lw, _const(s, 1, 1, by))

    def loss[E: Exec & Movable & Deinitable](mut self, mut s: OpsSession[E], weighted: Bool) raises -> Int:
        """The minibatch mean of reconst + kl_weight KL_z + KL_l (weighted) or reconst + KL (the ELBO)."""
        var per_cell = _op2(s, OPS_ADD, self.reconst, self.kl_z if weighted else self.kl)
        var hs: List[Int] = [per_cell]
        var all: List[Int] = [-1]
        return s.op(OPS_MEAN, hs, all, List[Float32]())


# ---------------------------------------------------------------- codes
def _code_count[E: Exec & Movable & Deinitable](mut s: OpsSession[E], codes: CastIn, n: Int, what: String) raises -> Int:
    """max + 1 of n integer category codes (refused unless all >= 0) on the executor: two reductions and two
    one-word reads, once per call. Codes of no rows (not given) count one category."""
    if codes.addr == 0 or codes.count() == 0:
        return 1
    if codes.count() != n:
        raise Error("ValueError: SCVI: " + what + " must hold one code per cell")
    var buf = s.ex.alloc(n)
    upload_cast(s.ex, buf, codes)
    var t = s.tape.variable_nd(s.ex, buf, ShapeN.matrix(n, 1), False)
    var h = s._add(t, Int(buf), False, 0)
    var all: List[Int] = [-1]
    var hs: List[Int] = [h]
    var top = s.scalar(s.op(OPS_MAX, hs, all, List[Float32]()))
    var neg: List[Int] = [_scale(s, h, Float32(-1))]
    var low = -s.scalar(s.op(OPS_MAX, neg, all, List[Float32]()))
    s.reset()
    s.free(h)
    if low < Float32(0):
        raise Error("ValueError: SCVI: " + what + " codes must be nonnegative integers")
    return Int(top) + 1


def _one_hot[E: Exec & Movable & Deinitable](mut s: OpsSession[E], codes: CastIn, n: Int, k: Int, fill_code: Int) raises -> FP:
    """(n, k) one-hot rows on the executor: of `codes` (n integer codes), or, with codes of no rows, of
    `fill_code` for every row (a transform batch); k == 1 is a column of ones."""
    var dst = s.ex.alloc(n * k)
    var words = s.ex.alloc(n)
    try:
        if codes.rows * codes.cols == n and n > 0 and codes.addr != 0:
            upload_cast_i32(s.ex, words, codes, "SCVI category codes")
        else:
            var f = Args()
            f.p0 = words
            f.f0 = bitcast[DType.float32](Int32(max(fill_code, 0)))
            s.ex.launch[OP_FILL](f, n)
        var a = Args()
        a.p0 = words
        a.p1 = dst
        a.i0 = k
        a.i1 = 0
        s.ex.launch[OP_ONE_HOT](a, n * k)
    finally:
        s.ex.free(words)
    return dst


# ---------------------------------------------------------------- the counts: dense or CSR (lane scvi-3)
struct ScviCounts(Copyable, Movable):
    """The counts of one call: a dense (rows, cols) array (`x`), or the caller's CSR buffers (`indptr` rows + 1
    integers, `indices` nnz integers, `data` nnz numbers), whose structure the door checked once
    (core/csr_structure_check.mojo). A CSR matrix is uploaded as it is and densified on the executor a block of
    rows at a time (a minibatch, a held-out minibatch, an inference chunk): never the whole matrix, never on the
    host. The same rows give the same dense words as the dense form of the same counts."""
    var csr: Bool
    var x: CastIn
    var indptr: CastIn
    var indices: CastIn
    var data: CastIn
    var rows: Int
    var cols: Int
    var nnz: Int

    def __init__(out self, x: CastIn):
        self.csr = False
        self.x = x
        self.indptr = CastIn.f32_c(0, 0, 0)
        self.indices = CastIn.f32_c(0, 0, 0)
        self.data = CastIn.f32_c(0, 0, 0)
        self.rows = x.rows
        self.cols = x.cols
        self.nnz = 0

    def __init__(out self, indptr: CastIn, indices: CastIn, data: CastIn, rows: Int, cols: Int, nnz: Int):
        self.csr = True
        self.x = CastIn.f32_c(0, 0, 0)
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.rows = rows
        self.cols = cols
        self.nnz = nnz


def _upload_csr[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], counts: ScviCounts, mut owned: List[FP],
) raises -> SpfCsr:
    """The CSR buffers on the executor as int32 / float32 words (three uploads, once per call), owned by `owned`."""
    var ip = s.ex.alloc(counts.rows + 1)
    owned.append(ip)
    upload_cast_i32(s.ex, ip, counts.indptr, "the CSR indptr")
    var ix = s.ex.alloc(max(1, counts.nnz))
    owned.append(ix)
    var dv = s.ex.alloc(max(1, counts.nnz))
    owned.append(dv)
    if counts.nnz > 0:
        upload_cast_i32(s.ex, ix, counts.indices, "the CSR indices")
        upload_cast(s.ex, dv, counts.data)
    return SpfCsr(ip, ix, dv, counts.rows, counts.cols, counts.nnz)


def _block_tensor[E: Exec & Movable & Deinitable](mut s: OpsSession[E], buf: FP, rows: Int, cols: Int) raises -> Int:
    """A session tensor reading `rows * cols` executor words at `buf` in place (not owned: dropped by the next
    reset, the buffer is the caller's)."""
    var t = s.tape.variable_nd(s.ex, buf, ShapeN.matrix(rows, cols), False)
    return s._add(t, 0, False, 0)


#: the rows a CSR block densified for the library statistics holds: 2^24 words (64 MB) whatever the width (a
#: memory rule over the word count, not a shape)
comptime _SCVI_BLOCK_WORDS = 16777216


def _masked_log[E: Exec & Movable & Deinitable](mut s: OpsSession[E], sums: Int) raises -> Int:
    """scvi-tools `_init_library_size`'s `np.ma.log(sum_counts).filled(0)`: log of each cell's total count, 0 for a
    cell of zeros. log(sums + (1 - sign(sums))): a positive sum adds an exact 0, a zero sum is log(1) = 0.
    lane diverge-state-1 (2026-12-01): the plain log gave -inf for an empty cell, so the batch's library mean was
    -inf, its variance NaN and (through the one-hot product, 0 * -inf) every cell's library prior NaN; the whole
    fit then ran on NaN, whose bit pattern differs per vendor and per host (neural-scvi fit2 / fit3_csr)."""
    var gap = _op2(s, OPS_ADD, _scale(s, _op1(s, OPS_SIGN, sums), Float32(-1)), _const(s, 1, 1, Float32(1)))
    return _op1(s, OPS_LOG, _op2(s, OPS_ADD, sums, gap))


def _csr_log_library[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], csr: SpfCsr, table: FP, n: Int, dst: FP,
) raises:
    """log(total counts) of the CSR rows table[0 .. n) into `dst` (n words): blocks of rows densified on the
    executor, each block's row sums the dense form's own (OPS_SUM over the row, then `_masked_log`), so a CSR fit's
    library statistics are the dense fit's words. A driver loop over row blocks, each block one launch per op."""
    var G = csr.cols
    var block = max(1, min(n, _SCVI_BLOCK_WORDS // max(1, G)))
    var buf = s.ex.alloc(block * G)
    try:
        var start = 0
        while start < n:  # driver-loop: over row blocks (rows in device-sized blocks)
            var m = min(block, n - start)
            spf_csr_rows_into(s.ex, csr, table, 0, True, dummy_ptr(), False, start, m, buf)
            var h = _block_tensor(s, buf, m, G)
            var ll = _masked_log(s, _row_sum(s, h))
            var c = Args()
            c.p0 = s.tape.value_of(s.ex, s.tensor(ll))
            c.p1 = dst + start
            s.ex.launch[OP_COPY](c, m)
            s.reset()
            start += m
    finally:
        s.ex.free(buf)


# ---------------------------------------------------------------- fit
struct ScviFitOptions(Copyable, Movable):
    var epochs: Int
    var batch: Int
    var seed: UInt64
    var n_train: Int
    var n_val: Int
    var n_val_run: Int  # the held-out cells validated (0: no validation pass)
    var shuffle_split: Bool
    var warmup: Int
    var warmup_steps: Bool
    var patience: Int
    var val_every: Int
    var warm_start: Bool
    var lr: Float32
    var weight_decay: Float32
    var eps: Float32
    var min_kl: Float64
    var max_kl: Float64
    var min_delta: Float32

    def __init__(out self, ints: List[Int], floats: List[Float64], n: Int) raises:
        """The train settings of n cells. ints [max_epochs (0: None), batch_size, seed lo, seed hi,
        shuffle_set_split, n_epochs_kl_warmup (-1: None), n_steps_kl_warmup (-1: None), early_stopping,
        early_stopping_patience, check_val_every_n_epoch (0: None), warm_start]; floats [lr, weight_decay, eps,
        min_kl_weight, max_kl_weight, early_stopping_min_delta, train_size (-1: None), validation_size (-1: None)].
        scvi-tools' rules: max_epochs None is min(round(20000 / n * 400), 400) (at least 1); train_size None is
        0.9; n_train = ceil(train_size n), n_val = n - n_train or floor(validation_size n); the KL warm-up counts
        epochs when n_epochs_kl_warmup is given, else steps when n_steps_kl_warmup is, else none (max weight);
        early stopping validates every epoch; without it, validation runs every check_val_every_n_epoch epochs
        when that is given, never otherwise."""
        self.n_train = 0
        self.n_val = 0
        self.n_val_run = 0
        if len(ints) != 11 or len(floats) != 8:
            raise Error("native SCVI: invalid fit descriptor")
        self.epochs = ints[0]
        if self.epochs == 0:
            self.epochs = max(1, min(Int(Float64(20000) / Float64(n) * 400.0 + 0.5), 400))
        self.batch = ints[1]
        self.seed = (UInt64(ints[3]) << 32) | UInt64(ints[2] & 0xFFFFFFFF)
        self.shuffle_split = ints[4] != 0
        self.warmup = 0
        self.warmup_steps = False
        # api-gaps-sc (2026-11-29): scvi-tools tests `if n_epochs_kl_warmup:` then `elif n_steps_kl_warmup:`
        # (scvi train/_trainingplans.py:86-91), so a 0 falls through like None (was: an epoch warm-up of 0)
        if ints[5] > 0:
            self.warmup = ints[5]
        elif ints[6] > 0:
            self.warmup = ints[6]
            self.warmup_steps = True
        var early = ints[7] != 0
        self.patience = ints[8] if early else 0
        # early stopping validates every epoch when check_val_every_n_epoch is None, as scvi-tools
        # (train/_trainer.py:151-154); a larger given value scvi-tools keeps, which this runtime's early stopping
        # (validated every epoch) cannot honour, so it is refused by name, never overridden (api-gaps-sc)
        if early and ints[9] > 1:
            raise Error("ValueError: SCVI.train: check_val_every_n_epoch=" + String(ints[9]) + " with "
                        + "early_stopping is not supported (early stopping here validates every epoch); pass None "
                        + "or 1")
        self.val_every = 1 if early else ints[9]
        self.warm_start = ints[10] != 0
        self.lr = Float32(floats[0])
        self.weight_decay = Float32(floats[1])
        self.eps = Float32(floats[2])
        self.min_kl = floats[3]
        self.max_kl = floats[4]
        self.min_delta = Float32(floats[5])
        var train_size = floats[6] if floats[6] >= 0.0 else 0.9
        if not (train_size > 0.0) or train_size > 1.0:
            raise Error("ValueError: SCVI.train: train_size must be in (0, 1]")
        var nt_f = train_size * Float64(n)
        self.n_train = Int(nt_f)
        if Float64(self.n_train) < nt_f:
            self.n_train += 1  # ceil
        if floats[7] >= 0.0:
            if floats[7] >= 1.0 or train_size + floats[7] > 1.0:
                raise Error("ValueError: SCVI.train: train_size + validation_size must be at most 1")
            self.n_val = Int(floats[7] * Float64(n))
        else:
            self.n_val = n - self.n_train
        if self.n_train > n:
            self.n_train = n
        if self.n_train + self.n_val > n:
            self.n_val = n - self.n_train
        if self.batch < 1 or self.n_train < 1 or ints[0] < 0:
            raise Error("ValueError: SCVI.train needs max_epochs >= 1 (or None), batch_size >= 1 and cells")
        if early and self.patience < 1:
            raise Error("ValueError: SCVI.train: early_stopping_patience must be a positive integer")
        if early and self.n_val < 1:
            raise Error("ValueError: SCVI.train: early_stopping monitors the validation ELBO; leave cells for "
                        + "validation (train_size < 1)")
        if self.val_every < 0:
            raise Error("ValueError: SCVI.train: check_val_every_n_epoch must be a positive integer or None")
        if self.val_every == 0:
            self.n_val_run = 0
        else:
            self.n_val_run = self.n_val


def _library_stats[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], cfg: ScviConfig, lay: ScviLayout, loglib: Int, bb: FP, n: Int, params_addr: Int,
) raises:
    """scvi-tools `_init_library_size`: per batch, the mean and the population variance of log(total counts) of
    the training cells, on the executor (eager tape operations, one (B, 1) read each), into the flat vector's
    last two slots. `loglib` is the session tensor (n, 1) of the training cells' log total counts (lane scvi-3:
    made by the caller from the dense rows or the CSR blocks; the caller frees it)."""
    var B = cfg.batches
    var bt = _dev_tensor(s, bb, n, B)
    var btT = _op1(s, OPS_TRANSPOSE, bt)                                   # (B, n)
    var counts = _op2(s, OPS_MATMUL, btT, _const(s, n, 1, Float32(1)))     # (B, 1)
    var mean = _op2(s, OPS_DIV, _op2(s, OPS_MATMUL, btT, loglib), counts)  # (B, 1)
    var cen = _op2(s, OPS_SUB, loglib, _op2(s, OPS_MATMUL, bt, mean))      # (n, 1)
    var var_ = _op2(s, OPS_DIV, _op2(s, OPS_MATMUL, btT, _op2(s, OPS_MUL, cen, cen)), counts)
    var k = len(lay.slots)
    s.download(mean, FP(unsafe_from_address=params_addr + 4 * lay.slots[k - 2].offset))
    s.download(var_, FP(unsafe_from_address=params_addr + 4 * lay.slots[k - 1].offset))
    s.reset()
    s.free(bt)


struct ScviFitResult(Movable):
    """scvi_fit's answer: the trained flat vector, the category counts it was built for, the epochs run."""
    var params: List[Float32]
    var batches: Int
    var labels: Int
    var epochs: Int

    def __init__(out self):
        self.params = List[Float32]()
        self.batches = 1
        self.labels = 1
        self.epochs = 0


def scvi_fit[E: Exec & Movable & Deinitable](
    var ex: E, cfg_ints: List[Int], cfg_floats: List[Float64], opt: ScviFitOptions, x: ScviCounts, batch: CastIn,
    labels: CastIn, warm_addr: Int, warm_count: Int, curve: Int, val_curve: Int,
) raises -> ScviFitResult:
    """SCVI.train: count the categories (a new model) or check them against the fitted counts (warm_start),
    initialise (unless warm-started from the `warm_count` words at `warm_addr`), split, capture the training and
    validation programs and run Program.fit's EXTRAS instance (the KL warm-up schedule, the validation ELBO and
    its early stopping). Returns the trained flat vector, the counts and the epochs run. Dense counts are uploaded
    and split once, as before; CSR counts (lane scvi-3) stay CSR on the executor: the split is a table of row
    numbers and every minibatch, held-out minibatch and the capture's rows are densified on the device."""
    var n = x.rows
    var s = OpsSession[E](ex^, False)
    var owned = List[FP]()
    var result = ScviFitResult()
    try:
        var ints = cfg_ints.copy()
        var nb = _code_count(s, batch, n, "batch")
        var nl = _code_count(s, labels, n, "labels") if ints[6] == SCVI_DISP_GENE_LABEL else 1
        if opt.warm_start:
            if nb > ints[1] or nl > ints[2]:
                raise Error("ValueError: SCVI: a warm start sees a batch or label code the model was not fitted on")
        else:
            ints[1] = nb
            ints[2] = nl
        var cfg = ScviConfig(ints, cfg_floats)
        var lay = ScviLayout(cfg)
        var G = cfg.genes
        var B = cfg.batches
        var L = cfg.labels
        if x.cols != G or opt.n_train + opt.n_val > n:
            raise Error("ValueError: SCVI: the counts must have one column per gene (n_genes " + String(G) + ")")
        var labelled = cfg.dispersion == SCVI_DISP_GENE_LABEL
        result.params = List[Float32](length=max(1, lay.total), fill=Float32(0))
        result.batches = B
        result.labels = L
        var params_addr = Int(result.params.unsafe_ptr())
        if opt.warm_start:
            if warm_count != lay.total or warm_addr == 0:
                raise Error("ValueError: SCVI: the fitted parameters do not match the model's settings")
            unsafe_memcpy(dest=result.params.unsafe_ptr(),
                          src=UnsafePointer[Float32, MutUntrackedOrigin](unsafe_from_address=warm_addr),
                          count=lay.total)
        var sparse = x.csr
        var csr = spf_no_csr()
        var xb = dummy_ptr()
        if sparse:
            csr = _upload_csr(s, x, owned)
        else:
            xb = s.ex.alloc(n * G)
            owned.append(xb)
            upload_cast(s.ex, xb, x.x)
        var bb = _one_hot(s, batch, n, B, 0)
        owned.append(bb)
        var lb = _one_hot(s, labels, n, L, 0) if labelled else dummy_ptr()
        if labelled:
            owned.append(lb)
        if not opt.warm_start:
            _init_params(s, lay, opt.seed, params_addr)
        # the split: Program.fit's permutation under the seed (shuffle_set_split) or the rows in order
        var idx = s.ex.alloc(n)
        owned.append(idx)
        if opt.shuffle_split:
            permutation(s.ex, opt.seed ^ SCVI_SPLIT_KEY, 0, n, idx)  # its own key (SCVI_SPLIT_KEY)
        else:
            var io = Args()
            io.p0 = idx
            s.ex.launch[OP_SEQ_IOTA](io, n)
        var ntr = opt.n_train
        var nv = opt.n_val_run  # held-out cells validated (none without a validation pass)
        var xtr = dummy_ptr()  # the dense training rows (dense counts only; CSR rows stay CSR)
        if not sparse:
            xtr = s.ex.alloc(ntr * G)
            owned.append(xtr)
            gather_rows(s.ex, xb, idx, 0, ntr, G, xtr)
        var btr = s.ex.alloc(ntr * B)
        owned.append(btr)
        gather_rows(s.ex, bb, idx, 0, ntr, B, btr)
        var ltr = dummy_ptr()
        if labelled:
            ltr = s.ex.alloc(ntr * L)
            owned.append(ltr)
            gather_rows(s.ex, lb, idx, 0, ntr, L, ltr)
        var xva = dummy_ptr()
        var bva = dummy_ptr()
        var lva = dummy_ptr()
        if nv > 0:
            if not sparse:
                xva = s.ex.alloc(nv * G)
                owned.append(xva)
                gather_rows(s.ex, xb, idx, ntr, nv, G, xva)
            bva = s.ex.alloc(nv * B)
            owned.append(bva)
            gather_rows(s.ex, bb, idx, ntr, nv, B, bva)
            if labelled:
                lva = s.ex.alloc(nv * L)
                owned.append(lva)
                gather_rows(s.ex, lb, idx, ntr, nv, L, lva)
        if not opt.warm_start and not cfg.observed_lib:
            if sparse:
                var lbuf = s.ex.alloc(ntr)
                owned.append(lbuf)
                _csr_log_library(s, csr, idx, ntr, lbuf)
                var lh = _dev_tensor(s, lbuf, ntr, 1)
                _library_stats(s, cfg, lay, lh, btr, ntr, params_addr)
                s.free(lh)
            else:
                var xt = _dev_tensor(s, xtr, ntr, G)
                _library_stats(s, cfg, lay, _masked_log(s, _row_sum(s, xt)), btr, ntr, params_addr)
                s.free(xt)
        var hs = _upload_params(s, lay, params_addr)
        var trained = List[Int]()
        for j in range(len(lay.slots)):  # driver-loop: over parameter slots (model structure)
            if lay.slots[j].trained():
                trained.append(hs[j])
        # the capture: one eager forward over the first minibatch's rows, in training and in evaluation form
        var bs = min(opt.batch, ntr)
        var x0: Int
        if sparse:
            var xc = s.ex.alloc(bs * G)
            owned.append(xc)
            spf_csr_rows_into(s.ex, csr, idx, 0, True, dummy_ptr(), False, 0, bs, xc)
            x0 = _dev_tensor(s, xc, bs, G)
        else:
            x0 = _dev_tensor(s, xtr, bs, G)
        var b0 = _dev_tensor(s, btr, bs, B)
        var l0 = _dev_tensor(s, ltr, bs, L) if labelled else b0
        var g = _ScviGraph(s, cfg, hs^, opt.seed)
        g.forward(s, cfg, x0, b0, b0, l0, True)
        var train_loss = g.loss(s, True)
        var ins: List[Int] = [x0, b0]
        if labelled:
            ins.append(l0)
        var train_outs: List[Int] = [train_loss]
        var pid = s.capture(ins, train_outs)
        var vpid = 0
        if nv > 0:
            g.forward(s, cfg, x0, b0, b0, l0, False)
            var val_outs: List[Int] = [g.loss(s, False)]
            vpid = s.capture(ins, val_outs)
        # Adam (torch.optim.Adam: L2 weight decay, eps), constant rate: scvi-tools' TrainingPlan defaults
        var opt_ints: List[Int] = [OPT_ADAM, 0, SCHED_CONSTANT, 1]
        var opt_fs: List[Float32] = [opt.lr, Float32(0), Float32(0.9), Float32(0.999), opt.eps, opt.weight_decay,
                                     Float32(0), Float32(0)]
        var oid = s.optimizer(opt_ints, opt_fs)
        # a CSR input's entry carries its shape only (FitExtras.csr_input: its address is never read)
        var srcs: List[CastIn] = [CastIn.f32_c(0 if sparse else Int(xtr), ntr, G), CastIn.f32_c(Int(btr), ntr, B)]
        var shapes: List[ShapeN] = [ShapeN.matrix(ntr, G), ShapeN.matrix(ntr, B)]
        if labelled:
            srcs.append(CastIn.f32_c(Int(ltr), ntr, L))
            shapes.append(ShapeN.matrix(ntr, L))
        var extras = FitExtras()
        extras.schedule_param = g.kl_weight
        extras.schedule_start = opt.min_kl
        extras.schedule_end = opt.max_kl
        extras.schedule_warmup = opt.warmup
        extras.schedule_steps = opt.warmup_steps
        if sparse:
            extras.csr_input = 0
            extras.csr = csr
            extras.csr_table = idx
            extras.csr_val_offset = ntr
        if nv > 0:
            extras.val_srcs = [CastIn.f32_c(0 if sparse else Int(xva), nv, G), CastIn.f32_c(Int(bva), nv, B)]
            extras.val_shapes = [ShapeN.matrix(nv, G), ShapeN.matrix(nv, B)]
            if labelled:
                extras.val_srcs.append(CastIn.f32_c(Int(lva), nv, L))
                extras.val_shapes.append(ShapeN.matrix(nv, L))
            extras.val_program = vpid
            extras.val_every = opt.val_every
            extras.val_curve = val_curve
            extras.val_device = True
        var ran = train_program_extras(
            s, pid, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1), oid, trained, opt.epochs, opt.batch, True,
            opt.seed, FP(unsafe_from_address=curve), opt.min_delta, opt.patience, extras, device_srcs=True,
        )
        _download_params(s, lay, g.hs, params_addr)
        s.ex.sync()
        result.epochs = ran[2]
        for k in range(len(owned)):  # driver-loop: over this fit's executor buffers
            s.ex.free(owned[k])
        owned.clear()
        s.close()
        return result^
    except err:
        for k in range(len(owned)):  # driver-loop: over this fit's executor buffers
            s.ex.free(owned[k])
        s.close()
        raise err^


# ---------------------------------------------------------------- inference
#: the logistic-normal mean's stream counter (OP_SPF_LN_MEAN): a word the graph's counters (1, 2, ... a forward)
#: never reach
comptime SCVI_LN_MEAN_STREAM = 0x4C4E


struct ScviInferOptions(Copyable, Movable):
    var op: Int
    var chunk: Int
    var n_samples: Int
    var give_mean: Bool
    var return_mean: Bool
    var latent_library: Bool   # library_size="latent": px_rate
    var library_size: Float32
    var seed: UInt64
    var return_dist: Bool      # get_latent_representation(return_dist=True): (q_m, q_v)
    var transform: List[Int]   # the transform batches (empty: each cell's own batch)
    var genes: List[Int]       # the kept gene positions, ascending and distinct (empty: every gene)
    var per_pass: Int          # get_marginal_ll's n_mc_samples_per_pass (lane ref-gaps-1; 1 for every other op)

    def __init__(out self, ints: List[Int], floats: List[Float64], transform: List[Int], genes: List[Int]) raises:
        """ints [op, chunk, n_samples, give_mean, return_mean, latent_library, seed lo, seed hi, return_dist] and,
        for get_marginal_ll only, a tenth word n_mc_samples_per_pass (lane ref-gaps-1); floats [library_size];
        the transform batches and the kept genes (lane scvi-3)."""
        if (len(ints) != 9 and len(ints) != 10) or len(floats) != 1:
            raise Error("native SCVI: invalid inference descriptor")
        self.per_pass = ints[9] if len(ints) == 10 else 1
        self.op = ints[0]
        self.chunk = ints[1]
        self.n_samples = ints[2]
        self.give_mean = ints[3] != 0
        self.return_mean = ints[4] != 0
        self.latent_library = ints[5] != 0
        self.seed = (UInt64(ints[7]) << 32) | UInt64(ints[6] & 0xFFFFFFFF)
        self.return_dist = ints[8] != 0
        self.library_size = Float32(floats[0])
        self.transform = transform.copy()
        self.genes = genes.copy()
        if self.chunk < 1 or self.n_samples < 1:
            raise Error("ValueError: SCVI: batch_size, n_samples and mc_samples must be positive integers")
        if self.per_pass < 1:
            raise Error("ValueError: SCVI: n_mc_samples_per_pass must be a positive integer")


def scvi_infer_width(cfg: ScviConfig, io: ScviInferOptions) -> Int:
    """The genes an expression output holds: the kept genes, or every gene."""
    return len(io.genes) if len(io.genes) > 0 else cfg.genes


def _marginal_chunk[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, mut replay: PreparedProgramReplay, cin: List[FP], cshape: List[ShapeN],
    rep: List[FP], params: List[FP], trainable: List[Bool], mut temps: List[Int], mut phs: List[Int], m: Int,
    P: Int, passes: Int, chunk_index: Int, stage: FP, stage_t: FP, total: FP, return_mean: Bool, dst: Int,
) raises:
    """get_marginal_ll over one chunk of m cells (lane ref-gaps-1; scvi-tools VAE.marginal_ll): `passes` replays
    of the marginal capture, each over the chunk's rows repeated P times (`rep`, filled here once: P copies of each
    input), so one pass draws P samples of every cell in one launch per op (its own noise per row: the replay's
    step is chunk_index * passes + pass). Pass t's m * P log weights (output 8, minus log n_mc_samples) land at
    samples t P .. t P + P - 1 of the sample-major stage; then ONE transpose to (m, samples) and ONE logsumexp per
    cell over its samples (the max-shift fold of session_ops_extra, one fixed order) give each cell's estimate:
    added to `total` (return_mean) or written to `dst` (m words)."""
    var inputs = cin.copy()
    var shapes = cshape.copy()
    if P > 1:
        for j in range(len(cin)):  # small-loop(the program's three or four inputs)
            var width = cshape[j].cols()
            var mw = m * width
            # perf-audit-12: the P copies by doubling (copy 1, then the filled blocks onto the next ones): about
            # log2(P) + 1 copy launches per input instead of P; the same words land in the same places.
            var first = Args()
            first.p0 = cin[j]
            first.p1 = rep[j]
            s.ex.launch[OP_COPY](first, mw)
            var done = 1
            while done < P:  # small-loop(log2 P: the doublings of the filled block)
                var take = min(done, P - done)
                var c = Args()
                c.p0 = rep[j]
                c.p1 = rep[j] + done * mw
                s.ex.launch[OP_COPY](c, take * mw)
                done += take
            inputs[j] = rep[j]
            shapes[j] = ShapeN.matrix(m * P, width)
    for t in range(passes):  # driver-loop: over the passes (each replay is one launch per op over m * P rows)
        s._drop_temps(temps)
        temps.clear()
        phs.clear()
        s.tape.reset()
        var o = replay_values_prepared(s, p, replay, inputs, shapes, params, trainable, temps, phs,
                                       chunk_index * passes + t)
        var c = Args()
        c.p0 = s.tape.value_of(s.ex, s.tensor(o[8]))
        c.p1 = stage + t * P * m
        s.ex.launch[OP_COPY](c, m * P)
    scvi_marginal_reduce(s, stage, stage_t, passes * P, m, total, return_mean, dst)


def scvi_marginal_reduce[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], stage: FP, stage_t: FP, samples: Int, m: Int, total: FP, return_mean: Bool, dst: Int,
) raises:
    """get_marginal_ll's reduction of one chunk (lane ref-gaps-1): the sample-major (samples, m) log weights at
    `stage` transposed into `stage_t`, then each cell's logsumexp over its samples (session_ops_extra's max-shift
    fold); their sum added to the one word `total` (return_mean) or the m estimates written to host `dst`.
    Checked by checks/native_tests/scvi_marginal_reduce.mojo."""
    # (samples, m) -> (m, samples): each cell's log weights contiguous
    var tr = Args()
    tr.p0 = stage
    tr.p1 = stage_t
    tr.i0 = samples
    tr.i1 = m
    tr.i2 = 1
    s.ex.launch[OP_AG_TRANSPOSE](tr, samples * m)
    var lw = s.tape.variable_nd(s.ex, stage_t, ShapeN.matrix(m, samples), False)
    var lse = sox_logsumexp(s.tape, s.ex, lw, 1, False)
    if return_mean:
        var a = Args()
        a.p0 = s.tape.value_of(s.ex, s.tape.sum(s.ex, lse))
        a.p1 = total
        s.ex.launch[OP_AG_ACCUMULATE](a, 1)
    else:
        s.ex.download(FP(unsafe_from_address=dst), s.tape.value_of(s.ex, lse), m)


def scvi_infer[E: Exec & Movable & Deinitable](
    var ex: E, cfg: ScviConfig, io: ScviInferOptions, x: ScviCounts, batch: CastIn, labels: CastIn,
    params_addr: Int, dst: Int,
) raises -> Int:
    """One inference method over the cells of `x` in chunks of `io.chunk` rows: the evaluation program (captured
    once per call over the first chunk) replayed per chunk and, where draws are independent model passes, per
    draw (`step` = the draw: new noise each); results written on the executor and read once per chunk (once per
    draw for a per-sample expression output) into `dst`. Gk = the kept genes (`gene_list`) or every gene.
      SCVI_LATENT        (n, K): q_m (give_mean, normal); the mean of n_samples softmax draws (give_mean, ln: every
                         draw of every cell in ONE OP_SPF_LN_MEAN launch over the chunk's encoder outputs, the
                         encoder run once); or one z draw. return_dist: (2, n, K), q_m then q_v. The capture stops
                         after the encoder (no decoder, no likelihood).
      SCVI_NORMALIZED    (n, Gk) (return_mean or n_samples 1) or (n_samples, n, Gk): px_scale * library_size, or
                         px_rate (library_size "latent"); with transform batches, the mean over them of each
                         sample decoded as that batch (scvi-tools' order: the batches' mean, then the samples')
      SCVI_PREDICTIVE    (n, Gk) or (n, Gk, n_samples) (scvi-tools' samples-last layout: the chunk's draws staged
                         on the executor, one OP_AG_TRANSPOSE, one read): counts drawn from the likelihood
                         (gamma_sample of (theta, theta / px_rate), poisson_sample, ZINB zeros)
      SCVI_ELBO          one word, the mean over cells of -(reconst + KL) (scvi-tools get_elbo: higher is better),
                         or n words, each cell's (return_mean False)
      SCVI_RECONSTRUCTION the same of reconst, the positive reconstruction loss (scvi-tools get_reconstruction_error's
                         code; api-gaps-sc, was -reconst)
    CSR counts are densified on the executor a chunk at a time. Returns the number of float32 words written."""
    var lay = ScviLayout(cfg)
    var n = x.rows
    var G = cfg.genes
    var B = cfg.batches
    var L = cfg.labels
    var K = cfg.latent
    if x.cols != G or n < 1:
        raise Error("ValueError: SCVI: the counts must have one column per gene (n_genes " + String(G) + ")")
    var labelled = cfg.dispersion == SCVI_DISP_GENE_LABEL
    var S = io.n_samples
    # the transform batches averaged (the normalized expression only; another method decodes as the first)
    var T = max(1, len(io.transform)) if io.op == SCVI_NORMALIZED else 1
    var Gk = scvi_infer_width(cfg, io)
    var subset = len(io.genes) > 0
    var sparse = x.csr
    var latent_only = io.op == SCVI_LATENT
    var ln_mean = latent_only and io.give_mean and not io.return_dist and cfg.latent_kind == SCVI_LATENT_LN
    var scored = io.op == SCVI_ELBO or io.op == SCVI_RECONSTRUCTION
    # lane ref-gaps-1: get_marginal_ll. P samples per pass (each pass ONE replay over the chunk's rows repeated P
    # times: every op one launch over m * P rows, each row its own noise), ceil(S / P) passes (scvi-tools' count),
    # the log weights staged sample-major, one transpose and one logsumexp per chunk.
    var marginal = io.op == SCVI_MARGINAL_LL
    var P = min(io.per_pass, S) if marginal else 1
    var passes = (S + P - 1) // P if marginal else 1
    var S_all = passes * P
    var s = OpsSession[E](ex^, False)
    var owned = List[FP]()
    try:
        if _code_count(s, batch, n, "batch") > B:
            raise Error("ValueError: SCVI: a batch code the model was not fitted on")
        if labelled and _code_count(s, labels, n, "labels") > L:
            raise Error("ValueError: SCVI: a label code the model was not fitted on")
        for j in range(len(io.transform)):  # small-loop(transform batches: at most the fitted batch count): admission
            if io.transform[j] < 0 or io.transform[j] >= B:
                raise Error("ValueError: SCVI: transform_batch " + String(io.transform[j])
                            + " is not a batch of the training data")
        if subset and (io.genes[0] < 0 or io.genes[len(io.genes) - 1] >= G):
            raise Error("ValueError: SCVI: gene_list names a gene outside [0, n_genes)")
        var m0 = min(io.chunk, n)
        var csr = spf_no_csr()
        var xb: FP
        if sparse:
            csr = _upload_csr(s, x, owned)
            xb = s.ex.alloc(m0 * G)  # one chunk's rows, densified (chunk 0 here, the others in the loop)
            owned.append(xb)
            spf_csr_rows_into(s.ex, csr, dummy_ptr(), 0, False, dummy_ptr(), False, 0, m0, xb)
        else:
            xb = s.ex.alloc(n * G)
            owned.append(xb)
            upload_cast(s.ex, xb, x.x)
        var bb = _one_hot(s, batch, n, B, 0)
        owned.append(bb)
        # the decoder's batch rows: each cell's own, or one block per transform batch
        var bds = List[FP]()
        if len(io.transform) == 0:
            bds.append(bb)
        else:
            for j in range(len(io.transform)):  # driver-loop: over transform batches (one one-hot block each)
                var bd = _one_hot(s, CastIn.f32_c(0, 0, 0), n, B, io.transform[j])
                owned.append(bd)
                bds.append(bd)
        var lb = _one_hot(s, labels, n, L, 0) if labelled else bb
        if labelled:
            owned.append(lb)
        var hs = _upload_params(s, lay, params_addr)
        var x0 = _dev_tensor(s, xb, m0, G)
        var b0 = _dev_tensor(s, bb, m0, B)
        var d0 = _dev_tensor(s, bds[0], m0, B)
        var l0 = _dev_tensor(s, lb, m0, L) if labelled else b0
        var g = _ScviGraph(s, cfg, hs^, io.seed)
        g.forward(s, cfg, x0, b0, d0, l0, False, latent_only)
        var ins: List[Int] = [x0, b0, d0]
        if labelled:
            ins.append(l0)
        var outs: List[Int]
        if latent_only:
            outs = [g.q_m, g.z, g.q_v]
        else:
            outs = [g.q_m, g.z, g.px_scale, g.px_rate, g.theta, g.pi, g.reconst, g.kl]
            if marginal:
                # output 8: each cell's log weight minus log n_mc_samples (scvi-tools subtracts log n_mc_samples)
                outs.append(g.log_weight(s, cfg, -Float32(identical_log64(Float64(S)))))
        var pid = s.capture(ins, outs)
        var p = s.program(pid)
        var params = parameter_buffers(s, p)
        var trainable = List[Bool](length=len(p.params), fill=False)
        var replay = PreparedProgramReplay(p)
        var temps = List[Int]()
        var phs = List[Int]()
        # the kept genes as float32 column numbers, uploaded once
        var keep = dummy_ptr()
        var sel = dummy_ptr()
        if subset:
            var words = List[Float32](capacity=Gk)
            for j in range(Gk):  # small-loop(kept genes: at most n_genes words, once per call): the column table
                words.append(Float32(io.genes[j]))
            keep = s.ex.alloc(Gk)
            owned.append(keep)
            s.ex.upload(keep, FP(unsafe_from_address=Int(words.unsafe_ptr())), Gk)
            _ = len(words)  # keep-alive past the upload
            sel = s.ex.alloc(m0 * Gk)
            owned.append(sel)
        var per_sample = (io.op == SCVI_NORMALIZED and not io.return_mean and S > 1) or io.op == SCVI_PREDICTIVE
        # replays per chunk: one per sample and transform batch for the normalized expression, one per sample for
        # the predictive sample, one otherwise (the ln latent mean draws inside its one launch)
        var draws = 1
        if io.op == SCVI_NORMALIZED:
            draws = S * T
        elif io.op == SCVI_PREDICTIVE:
            draws = S
        var width = K if latent_only else (1 if scored or marginal else G)
        var acc = s.ex.alloc(max(1, m0 * width))  # one chunk's sum over draws (or its staging)
        owned.append(acc)
        var ln_draw = dummy_ptr()
        var ln_sd = dummy_ptr()
        if ln_mean:
            ln_draw = s.ex.alloc(m0 * K)
            owned.append(ln_draw)
            ln_sd = s.ex.alloc(m0 * K)
            owned.append(ln_sd)
        var stage = dummy_ptr()
        var stage_t = dummy_ptr()
        if io.op == SCVI_PREDICTIVE and S > 1:
            stage = s.ex.alloc(S * m0 * Gk)    # the chunk's draws, sample-major
            owned.append(stage)
            stage_t = s.ex.alloc(S * m0 * Gk)  # the same, samples last
            owned.append(stage_t)
        # get_marginal_ll (lane ref-gaps-1): the chunk's log weights sample-major and transposed, and with P > 1 the
        # chunk's inputs repeated P times (one copy per chunk, read by every pass)
        var rep = List[FP]()
        if marginal:
            stage = s.ex.alloc(S_all * m0)
            owned.append(stage)
            stage_t = s.ex.alloc(S_all * m0)
            owned.append(stage_t)
            if P > 1:
                var widths: List[Int] = [G, B, B]
                if labelled:
                    widths.append(L)
                for j in range(len(widths)):  # small-loop(the program's three or four inputs)
                    var buf = s.ex.alloc(P * m0 * widths[j])
                    owned.append(buf)
                    rep.append(buf)
        var total = s.ex.alloc(1)  # ELBO / reconstruction: the sum over cells
        owned.append(total)
        var zf = Args()
        zf.p0 = total
        zf.f0 = Float32(0)
        s.ex.launch[OP_FILL](zf, 1)
        # the expression scale: library_size (px_scale) or 1 (px_rate), over the draws averaged
        var lib = Float32(1) if io.latent_library else io.library_size
        var held = Tape()
        swap(held, s.prog_tape)
        swap(held, s.tape)
        var written = 0
        try:
            var start = 0
            var chunk_index = 0
            while start < n:  # driver-loop: over row chunks (rows in device-sized batches)
                var m = min(io.chunk, n - start)
                var xin = xb
                if sparse:
                    if start > 0:
                        spf_csr_rows_into(s.ex, csr, dummy_ptr(), 0, False, dummy_ptr(), False, start, m, xb)
                else:
                    xin = xb + start * G
                var cin: List[FP] = [xin, bb + start * B, bds[0] + start * B]
                var cshape: List[ShapeN] = [ShapeN.matrix(m, G), ShapeN.matrix(m, B), ShapeN.matrix(m, B)]
                if labelled:
                    cin.append(lb + start * L)
                    cshape.append(ShapeN.matrix(m, L))
                if marginal:
                    # lane ref-gaps-1: tested once per chunk (outside the draws loop of every older method)
                    _marginal_chunk(s, p, replay, cin, cshape, rep, params, trainable, temps, phs, m, P, passes,
                                    chunk_index, stage, stage_t, total, io.return_mean, dst + 4 * start)
                    start += m
                    chunk_index += 1
                    continue
                if io.op == SCVI_NORMALIZED and not per_sample:
                    var af = Args()
                    af.p0 = acc
                    af.f0 = Float32(0)
                    s.ex.launch[OP_FILL](af, m * G)
                for r in range(draws):  # driver-loop: over Monte Carlo draws (each replay is one launch per op over every row of the chunk)
                    var q = r // T  # the sample
                    var tb = r - q * T  # the transform batch
                    cin[2] = bds[tb] + start * B
                    s._drop_temps(temps)
                    temps.clear()
                    phs.clear()
                    s.tape.reset()
                    var o = replay_values_prepared(s, p, replay, cin, cshape, params, trainable, temps, phs,
                                                   chunk_index * draws + r)
                    if latent_only:
                        if io.return_dist:
                            s.ex.download(FP(unsafe_from_address=dst + 4 * (start * K)),
                                          s.tape.value_of(s.ex, s.tensor(o[0])), m * K)
                            s.ex.download(FP(unsafe_from_address=dst + 4 * ((n + start) * K)),
                                          s.tape.value_of(s.ex, s.tensor(o[2])), m * K)
                        elif ln_mean:
                            spf_ln_mean_into(s.ex, s.tape.value_of(s.ex, s.tensor(o[0])),
                                             s.tape.value_of(s.ex, s.tensor(o[2])), m, K, S, start, io.seed,
                                             SCVI_LN_MEAN_STREAM, acc, ln_draw, ln_sd)
                            s.ex.download(FP(unsafe_from_address=dst + 4 * (start * K)), acc, m * K)
                        else:
                            var src = o[0] if io.give_mean else o[1]
                            s.ex.download(FP(unsafe_from_address=dst + 4 * (start * K)),
                                          s.tape.value_of(s.ex, s.tensor(src)), m * K)
                    elif io.op == SCVI_NORMALIZED:
                        var src = s.tape.value_of(s.ex, s.tensor(o[3] if io.latent_library else o[2]))
                        if per_sample and tb == 0:
                            var af = Args()
                            af.p0 = acc
                            af.f0 = Float32(0)
                            s.ex.launch[OP_FILL](af, m * G)
                        var a = Args()
                        a.p0 = src
                        a.p1 = acc
                        s.ex.launch[OP_AG_ACCUMULATE](a, m * G)
                        if per_sample and tb == T - 1:
                            var factor = lib / Float32(T)
                            if factor != Float32(1):
                                var sc = Args()
                                sc.p0 = acc
                                sc.f0 = factor
                                s.ex.launch[OP_SCALE](sc, m * G)
                            var out_src = acc
                            if subset:
                                spf_take_cols_into(s.ex, acc, G, keep, Gk, m, sel)
                                out_src = sel
                            s.ex.download(FP(unsafe_from_address=dst + 4 * ((q * n + start) * Gk)), out_src, m * Gk)
                    elif io.op == SCVI_PREDICTIVE:
                        var counter = (chunk_index * S + q) * 3
                        var rate = s.tensor(o[3])
                        var drawn: FP
                        if cfg.likelihood == SCVI_LIK_POISSON:
                            drawn = s.tape.value_of(s.ex, spf_poisson_sample(s.tape, s.ex, rate, io.seed, counter))
                        else:
                            var theta = s.tensor(o[4])
                            var ratio = s.tape.divide(s.ex, theta, rate)
                            var gam = spf_gamma_sample(s.tape, s.ex, theta, ratio, io.seed, counter)
                            drawn = s.tape.value_of(s.ex, spf_poisson_sample(s.tape, s.ex, gam, io.seed, counter + 1))
                            if cfg.likelihood == SCVI_LIK_ZINB:
                                spf_zi_zero_into(s.ex, drawn, s.tape.value_of(s.ex, s.tensor(o[5])), m * G,
                                                 io.seed, counter + 2)
                        var out_src = drawn
                        if subset:
                            spf_take_cols_into(s.ex, drawn, G, keep, Gk, m, sel)
                            out_src = sel
                        if S == 1:
                            s.ex.download(FP(unsafe_from_address=dst + 4 * (start * Gk)), out_src, m * Gk)
                        else:
                            var c = Args()
                            c.p0 = out_src
                            c.p1 = stage + q * (m * Gk)
                            s.ex.launch[OP_COPY](c, m * Gk)
                    else:
                        var per_cell = s.tensor(o[6])
                        if io.op == SCVI_ELBO:
                            per_cell = s.tape.add(s.ex, per_cell, s.tensor(o[7]))
                        if io.return_mean:
                            var a = Args()
                            a.p0 = s.tape.value_of(s.ex, s.tape.sum(s.ex, per_cell))
                            a.p1 = total
                            s.ex.launch[OP_AG_ACCUMULATE](a, 1)
                        else:
                            var c = Args()
                            c.p0 = s.tape.value_of(s.ex, per_cell)
                            c.p1 = acc
                            s.ex.launch[OP_COPY](c, m)
                            if io.op == SCVI_ELBO:
                                # get_elbo negates the loss; get_reconstruction_error returns the positive
                                # reconstruction loss as scvi-tools' code does (api-gaps-sc, see below)
                                var sc = Args()
                                sc.p0 = acc
                                sc.f0 = Float32(-1)
                                s.ex.launch[OP_SCALE](sc, m)
                            s.ex.download(FP(unsafe_from_address=dst + 4 * start), acc, m)
                if io.op == SCVI_NORMALIZED and not per_sample:
                    var sc = Args()
                    sc.p0 = acc
                    sc.f0 = lib / Float32(draws)
                    s.ex.launch[OP_SCALE](sc, m * G)
                    var out_src = acc
                    if subset:
                        spf_take_cols_into(s.ex, acc, G, keep, Gk, m, sel)
                        out_src = sel
                    s.ex.download(FP(unsafe_from_address=dst + 4 * (start * Gk)), out_src, m * Gk)
                elif io.op == SCVI_PREDICTIVE and S > 1:
                    # (S, m Gk) -> (m Gk, S): every cell's genes with their samples last, one launch, one read
                    var tr = Args()
                    tr.p0 = stage
                    tr.p1 = stage_t
                    tr.i0 = S
                    tr.i1 = m * Gk
                    tr.i2 = 1
                    s.ex.launch[OP_AG_TRANSPOSE](tr, S * m * Gk)
                    s.ex.download(FP(unsafe_from_address=dst + 4 * (start * Gk * S)), stage_t, m * Gk * S)
                start += m
                chunk_index += 1
            if scored and io.return_mean:
                # api-gaps-sc (2026-11-29): get_elbo is minus the mean loss (scvi model/base/_vaemixin.py:101
                # `return -compute_elbo(...)`); get_reconstruction_error is the mean reconstruction loss itself,
                # -log p(x | z) >= 0, lower is better: scvi-tools returns `loss_output.reconstruction_loss`
                # unnegated (model/base/_log_likelihood.py:121-122, module/_vae.py:574), whatever its
                # docstring says (was the negated value)
                var sc = Args()
                sc.p0 = total
                sc.f0 = (Float32(-1) if io.op == SCVI_ELBO else Float32(1)) / Float32(n)
                s.ex.launch[OP_SCALE](sc, 1)
                s.ex.download(FP(unsafe_from_address=dst), total, 1)
                written = 1
            elif scored:
                written = n
            elif marginal and io.return_mean:
                # lane ref-gaps-1: the mean over cells of the estimates (higher is better, as the ELBO here)
                var sc = Args()
                sc.p0 = total
                sc.f0 = Float32(1) / Float32(n)
                s.ex.launch[OP_SCALE](sc, 1)
                s.ex.download(FP(unsafe_from_address=dst), total, 1)
                written = 1
            elif marginal:
                written = n
            elif latent_only:
                written = (2 if io.return_dist else 1) * n * K
            elif per_sample:
                written = S * n * Gk
            else:
                written = n * Gk
            s.ex.sync()
        finally:
            s._drop_temps(temps)
            s.tape.reset()
            swap(held, s.tape)
            swap(held, s.prog_tape)
        for k in range(len(owned)):  # driver-loop: over this call's executor buffers
            s.ex.free(owned[k])
        owned.clear()
        s.close()
        return written
    except err:
        for k in range(len(owned)):  # driver-loop: over this call's executor buffers
            s.ex.free(owned[k])
        s.close()
        raise err^
