# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scVI's typed values (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): the configuration words, the layout of
the flat parameter vector, the counts of one call, the fit and inference options and the fit's answer, moved
UNCHANGED out of autograd/scvi_model.mojo (which imports them back) so the SCVI member (autograd/scvi_member.mojo, the
nnscvi unit) admits, sizes and holds them without compiling the model's programs; the whole fit and the whole inference
go through the stack unit (autograd/seam_nnrt_scvi.mojo). A LEAF: no tape, no session, no kernel."""
from core.cast_in import CastIn
from checks.numerics import identical_mul64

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
    """The flat vector's slots, in the order `_ScviGraph` reads them (module docstring). SAFE INPUT (w463): a loaded
    model's counts and settings are the file's words; a slot whose size or end does not fit an Int (a product that
    wrapped round could equal the saved vector's length) makes `total` -1, which no vector length equals and every
    caller refuses (one compare per slot, once per layout; nothing per element)."""
    var slots: List[ScviSlot]
    var total: Int
    #: the first dispersion slot and the one past the last (`takes_gradient`)
    var px_r_from: Int
    var px_r_to: Int
    var poisson: Bool

    def __init__(out self, cfg: ScviConfig):
        self.slots = List[ScviSlot]()
        self.total = 0
        self.poisson = cfg.likelihood == SCVI_LIK_POISSON
        self.px_r_from = 0
        self.px_r_to = 0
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
        self.px_r_from = len(self.slots)
        if cfg.dispersion == SCVI_DISP_GENE_CELL:
            self._linear(cfg.hidden, cfg.genes)
        elif cfg.dispersion == SCVI_DISP_GENE:
            self._slot(1, cfg.genes, _K_NORMAL, 1)
        elif cfg.dispersion == SCVI_DISP_GENE_BATCH:
            self._slot(cfg.batches, cfg.genes, _K_NORMAL, 1)
        else:
            self._slot(cfg.labels, cfg.genes, _K_NORMAL, 1)
        self.px_r_to = len(self.slots)
        if cfg.likelihood == SCVI_LIK_ZINB:
            self._linear(cfg.hidden, cfg.genes)  # px_dropout
        if not cfg.observed_lib:
            self._slot(cfg.batches, 1, _K_LIB, 1)  # log library mean per batch
            self._slot(cfg.batches, 1, _K_LIB, 1)  # log library variance per batch

    def takes_gradient(self, j: Int) -> Bool:
        """Whether the fit's loss has a gradient in slot j. A Poisson likelihood reads no dispersion, so its loss has
        none in the dispersion's slots: they keep their start, as PyTorch's Adam leaves a parameter without a gradient
        (lane w790: they were given to the optimizer, whose program does not hold them, and every
        gene_likelihood='poisson' fit was refused)."""
        return self.slots[j].trained() and not (self.poisson and j >= self.px_r_from and j < self.px_r_to)

    def _slot(mut self, rows: Int, cols: Int, kind: Int, fan_in: Int):
        self.slots.append(ScviSlot(self.total, rows, cols, kind, fan_in))
        if self.total < 0:
            return  # already wrapped: stays -1
        if rows < 0 or cols < 0 or (cols > 0 and rows > (Int.MAX - self.total) // cols):
            self.total = -1
            return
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
            # CONTRACTION CENSUS (lane w95-census-b, 2026-12-14, box job cpc1-0018: scvi_member fused 1 on host,
            # sm_89 and gfx942): the product is pinned so the rounding to the epoch count does not rest on a fused
            # `x * 400 + 0.5`. Bits change (where it fused at a rounding boundary) on every column together.
            self.epochs = max(1, min(Int(identical_mul64(Float64(20000) / Float64(n), 400.0) + 0.5), 400))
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
