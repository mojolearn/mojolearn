#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""identity_break: TRY TO BREAK cross-vendor bit-identity, on every estimator.

`tools/repeat_run_stability.py` asks one lane one question on one benign
fixture. This asks every public estimator EIGHT hostile questions, under the
`identical` tier, and writes a per-cell fingerprint so three vendors' runs
can be diffed cell by cell:

    ties      integer-grid data, every distance and split value tied many ways
    hashed    values derived from a hash, no structure, no ties, no symmetry
    wide      column magnitudes spanning 1e-4 .. 1e4 (accumulation order bites)
    denormal  a slice of the data sits below float32 normal (flush-to-zero)
    denormal_ftz  the same with subnormals flushed: the diagnostic twin
    dupes     duplicated rows, a constant column, an all-zero column
    odd       n = 12345, d = 17 -- nothing a block, warp or tile divides evenly
    negative  every value negative, shifted off the origin

    plus `base`, the stability harness's own fixture, as the control.

Every cell is fitted TWICE in one process so a run-to-run mover on this box
is separated from a cross-vendor divergence. A lane that raises reports
REFUSED with the message; nothing is swallowed.

THREE COLUMNS PER CELL, each supporting one public claim (2026-09-13), and a
fourth part, batch (2026-09-14). Every
column is computed on BOTH fits of the cell, so a MOVED column is this box
disagreeing with itself and a DIVERGENT column is two vendors disagreeing.

    train   the cell hash as it has always been (JSON keys `hashes`, `parts`,
            `verdict`), the just-fitted model read back on mostly its own
            training rows and, for the linear and decomposition lanes, its
            fitted state. It supports TRAINING identity, the same fit on
            every vendor. Its bytes and its keys are unchanged, so an old
            JSON diffs against a new one on this column.
    infer   sha256 of the fitted model's outputs on HELD-OUT rows the model
            never saw, the same fixture kind drawn from seed 1 (`odd` keeps
            its odd n and d), through the same public methods the train
            column hashes (predict, predict_proba, transform,
            decision_function, score_samples, kneighbors). It supports
            INFERENCE identity, the same predictions on unseen rows. A lane
            whose estimator has no out-of-sample method records
            `n/a:<reason>` and never a hash of training-row output.
            transductive means the labels belong to the fitted rows only
            (spectral answered transductive until 2026-09-15, when `predict`
            from a `prediction_data=True` fit arrived, DEVIATION 2860, and
            its two lanes' probe became `predict` on the held-out rows; DBSCAN and agglomerative answered transductive until
            2026-09-15, when `predict` from a `prediction_data=True` fit
            arrived, DEVIATION 2740, and their lanes' probe became
            `predict` on the held-out rows); KMeans answered no-predict until 2026-09-15, when
            `predict` arrived and its lanes' probe became `predict` on the
            held-out rows, with `predict` on the training rows held to
            `labels_`; `transform` joined the probe later that day, with
            `transform(X)` at `labels_` held to each row's minimum; function means the lane is not an estimator
            (linalg, metrics). THE FORECASTERS (holtwinters, arima; the
            infer probes of 2026-09-14) take no new rows, so their held-out
            axis is TIME: the infer column hashes the forecast beyond the
            fitted series at FORECAST_HORIZON steps, the fitted length, a
            horizon the train column (24 steps) does not hash, through
            every public out-of-sample entry (`forecast`, and ARIMA's
            `predict(n_obs, n_obs + h)`, which its docstring says is the
            same answer; the probe holds it to that). Until then those
            two lanes recorded `n/a:forecast`; a JSON that predates the
            probe reads ONE-COLUMN against a new one, never DIVERGENT.
    model   sha256 of the bytes `save(path)` wrote, for every estimator that
            has `save` and `load` (the random forests, the extra trees and
            every GradientBoosting lane). It supports ARTIFACT identity, the
            same model file on every vendor. The saved file is then loaded
            back and asked for the held-out rows again; if that hash differs
            from `infer` the column is RELOAD-MOVED, a file that does not
            predict what the model in memory predicts. Estimators without
            save/load record `n/a:no-save`. The trainers and SambaStack
            offer `save_checkpoint`/`from_checkpoint` instead; that pair
            feeds the same column (2026-09-13).
    batch   BATCH INVARIANCE (2026-09-14), JSON keys `batch`,
            `batch_verdict`, `batch_error`. Does a row's answer depend on
            which other rows were in the call? Serving systems answer
            differently at temperature 0 partly because batch size changes
            the arithmetic (Thinking Machines, "Defeating Nondeterminism in
            LLM Inference", September 2025); the transformer and Mamba
            contracts say batch and length are launch shape, not
            arithmetic, and this part holds the public surface to that.
            For every lane with an inference call, the fitted model is
            asked the lane's held-out input three ways through the lane's
            own methods: the WHOLE batch in one call, each of the first 16
            rows ALONE (a batch of 1; `--batch-alone N`), and a fixed uneven
            SPLIT, chunks of 1, 7 and the rest, concatenated. The causal
            sequence models (byte LM, Mamba 1/2/3, transformer, Samba) are
            also asked every prefix LENGTH 1, 7 and L-1 against the whole
            length, and the forecasters the horizons 1, 7 and H-1 against H
            (their batch of series is a different fit, so their part is
            length only). A sequence is compared alone against same-length
            peers here; right-padded ragged batches are the `ragged` part. The
            value is one hash of the whole-batch outputs when every
            comparison is the same bytes, else `BATCH_MOVED:<call>:<where>:
            <first output and element, both values in hex>` at the first
            difference. The verdict over repeats is STABLE, MOVED (the hash
            disagreed with itself run to run), BATCH_MOVED, N/A or REFUSED.
            BATCH_MOVED fails the run under IDENTICAL and is RECORDED, not
            failed, under FAST (it does not promise it:
            checks/batch_invariance_check.mojo's tier table); `--diff` reads
            it the same way per column (BATCH_MOVED-RECORDED when no
            IDENTICAL column moved) and `--require-columns` counts batch
            hashes as it counts infer and model hashes. A JSON that predates
            the part carries no `batch_verdict` and reads NOT-COMPARED.
            The n/a reasons are transductive as for infer, function
            (metrics, resampling, cross-validation), no-batch-axis
            (the tokenizer in records before 2026-09-15, when
            BpeTokenizer.encode_batch gave it documents as rows), optimizer-step and training-step (the batch IS the
            arithmetic of a step), no-model (a trainer lane that returns
            no estimator). batch-dependent-by-contract was UMAP.transform's
            reason until lane/umap-batch-fix made the transform row
            separable and turned the exemption into a part. A method
            that refuses a batch of one BY NAME (the coordinate descent
            predict, mirroring cuML's cdPredict) is held to that refusal and
            its rows are asked in the smallest admitted batch instead
            (`_BatchRows` min_batch). `summary (infer/model):` and
            `summary (batch):` are separate lines of `--diff`. Cost is bounded: at most 1 + 16 + 3 extra calls per
            row call and 4 per length call, per cell per repeat; the
            declarations sit outside the lane bodies (`BATCH`), so no train,
            infer or model hash moves. IT TESTS the host call path's batch
            splitting through the bindings, on ONE box. IT DOES NOT TEST
            serving-scale B, padding or ragged batches, or the backward
            pass; since 2026-09-15 those are the opt-in parts `batchscale`,
            `ragged` and `batchgrad` below. No part here makes a
            cross-vendor statement; that comes from `--diff` over records.
            THE SABOTAGE turns every hashed batch cell BATCH_MOVED,
            and a run where it does not is a broken part

                MOJOLEARN_IDENTITY_BATCH_SABOTAGE=1 MOJOLEARN_NUMERIC_MODE=identical \\
                  python3 tools/identity_break.py --lanes standard-scaler --fixtures base --repeats 1
            It flips the lowest bit of the first float element of every
            whole-batch answer (one ulp) and stamps `batch_sabotage: true`
            in the JSON.
    rlpair  THE RL PAIR (2026-09-15), JSON keys `rlpair`, `rlpair_verdict`,
            `rlpair_error`, `rlpair_sides`, on the lanes that declare it
            (`RLPAIR`: byte-lm, byte-lm-resident, byte-lm-host-infer,
            byte-lm-host-infer-threaded, mamba1, mamba2, mamba3,
            mamba2-dtlimit, transformer, transformer-window, samba,
            samba-untied-dropout-accum); every other lane carries no key.
            Reinforcement learning samples with one program and trains with
            another, and assumes the log-probability the sampler recorded
            for a token is the one the trainer recomputes (the true
            on-policy RL section of Thinking Machines, "Defeating
            Nondeterminism in LLM Inference", September 2025). SAMPLER:
            RLPAIR_SEQS = 5 prompts of RLPAIR_PROMPT = 4 held-out ids are
            prefilled and RLPAIR_DECODE = 8 tokens decoded one step at a
            time through the lane's public state API, greedy (argmax, lowest
            index on a tie, no RNG), recording each chosen id, its logits
            row and its NLL. TRAINER: the realized sequences, teacher
            forced, through the TRAINING forward, one cross-entropy call over
            every position. The NLL is `training.cross_entropy(reduction=
            'none')`, the library's own loss kernel (label smoothing 0.0),
            never numpy; the log-probability is its exact negation. Asserted,
            bytewise on ids, NLL and logits: (1) the sampler at B1 = 5 equals
            the trainer at B2 = 5; (2) the trainer at B2 = 1 per row and at
            the microbatch split 2, 3 equals it, the sampler at B1 = 1 per
            row equals it, and every further sampler (below) equals it;
            (3) CONTINUOUS BATCHING: row 4 is prefilled and decoded alone for
            3 tokens, then its state joins the batch of the other four at row
            2; row 1 leaves after token 5; every row's tokens equal the
            trainer's. The state rows are gathered and joined through the
            layouts the state classes document (`_rl_take`, `_rl_cat`); the
            Mamba-2/3 states and the KV cache hold ONE cursor per batch, so a
            row joins only at the batch's position. THE SIDES per lane: the
            blocks (no vocabulary of their own) are closed into the smallest
            language model SambaStack's forward is made of, a hashed (48, d)
            embedding, the block, a final RMSNorm and a tied head, all
            training primitives; sampler `allocate_state` + `forward(x,
            state)` + `step`, trainer the stateless `forward(x)` (the
            transformer's and Mamba-3's IDENTICAL stateless forward is a
            different native entry from their stateful one). samba: sampler
            `SambaStack.allocate_state` + `forward(ids, state)` + `step`
            (added 2026-09-15 for this part), trainer `forward(ids)`, the
            `_forward` its loss runs. byte-lm: the byte LM has NO decode
            state API, so its sampler recomputes the prefix (no KV cache)
            through `trainer.logits`, and a second sampler is
            LanguageModelInference on the CPU on the trainer's parameters
            when the host binding is present (`rlpair_sides` says whether it
            ran); trainer `trainer.logits`. byte-lm-host-infer: the CPU
            training step exposes no logits, so the trainer side is the
            reference forward `logits(threaded=False)` and the samplers are
            both arms. The value is one hash of the prompts and the trainer's
            ids, NLL and logits when every assertion holds, else
            `RLPAIR_MOVED:<pair>:seq <s> token <k>:<which differ, values in
            hex>` at the earliest token. Verdicts over repeats: STABLE,
            MOVED, RLPAIR_MOVED, N/A, REFUSED; RLPAIR_MOVED fails the run
            under IDENTICAL and is recorded under FAST.
            `summary (rlpair):` is its own `--diff` line, over the declaring
            lanes only; a JSON that predates the part reads NOT-COMPARED.
            Since the hash is the same bytes wherever the assertions hold,
            IDENTICAL xN on a cell says the sampler on any of those columns
            gives the trainer on any other the same log-probabilities (sample
            on the M4 CPU, train on the H100: the same bits). IT DOES NOT
            TEST sampling with an RNG, temperature, top-k or top-p, rows at
            different positions in one batch (not expressible), prompts of
            different lengths, the backward pass or the optimizer step, a
            KV cache for the byte LM, or any shape beyond these. THE
            SABOTAGE flips the lowest bit of the first sampler NLL and must
            turn every hashed rlpair cell RLPAIR_MOVED

                MOJOLEARN_IDENTITY_RLPAIR_SABOTAGE=1 MOJOLEARN_NUMERIC_MODE=identical \\
                  python3 tools/identity_break.py --lanes mamba1 --fixtures base --repeats 1

FOUR PROPERTY PARTS (2026-09-15, the fourth 2026-09-16), each its own JSON keys (`<part>`,
`<part>_verdict`, `<part>_error`, `<part>_notes`, `<part>_protocol`,
`<part>_sabotage`) and its own `summary (<part>):` line of `--diff`,
printed only where a column carries it. The verdicts are the batch part's:
STABLE, MOVED, BATCH_MOVED (a failure under IDENTICAL only), N/A, REFUSED.

THEY ARE COLLECTED BY DEFAULT SINCE 2026-09-20 (lane/full-part-set-by-default).
From 2026-09-15 to 2026-09-20 they were OPT-IN, behind `--batch-grad`,
`--batch-scale`, `--ragged` and `--step-full`, and the census of what that
produced is why the default is now the other way: of 559 admissible
committed columns, 245 carry FOUR parts, 151 five, and only 15 carry all
nine; only 249 of 559 carry `stepfull` AT ALL, though `stepfull` is a
MANDATORY member of `_verify_reference.PARTS`, the tuple `python -m
mojolearn verify --all` compares against. The flagship records
(`2026-09-14_118-lanes`, `166-lanes`, `120-lanes-2711flip`) are themselves
four-part, and 29 (lane, class) pairs of the shipped table have no
`stepfull` reference anywhere -- including `mamba1` and `mamba2` on all
three vendor classes, so decode-state identity for the two core blocks has
never been verified on any box. Nobody chose that. It is what a
default-off flag collects when the caller forgets it.

The four old flags are still ACCEPTED and now mean nothing: they ask for
what already happens, so a leg mid-flight that passes them keeps running.
To run LESS, `--partial-column <part>[,<part>...]` narrows explicitly, and
the JSON it writes stamps `partial_column: true` and `parts_omitted`, which
`_verify_reference.admit()` REFUSES. A narrowed column is a local loop, not
a record, and it now says so about itself instead of looking like one.

    batchgrad   THE BACKWARD PASS. Two questions, and the
            contracts decide which one each gradient is asked.
            A PER-ROW gradient (the sequence blocks' `backward(x, g)["x"]`,
            `cross_entropy` dlogits under reduction='sum' with the divisor
            fixed at the whole batch's N, `linear_backward`'s da and
            `rms_norm_backward`'s dx) reads one row, so it is asked exactly
            as the batch part asks a forward: every row alone and the split
            1, 7, rest (loss contract 7.1; the block contracts' row
            independence). A gradient SUMMED over rows (every weight
            gradient) cannot equal a row alone by definition; its question
            is ACCUMULATION, and optimizer contract clause 9.2 says exactly
            when accumulation is bit exact: A equal row pieces of T tokens
            with `contract_leaf_size(T / A) == contract_leaf_size(T)`, T a
            multiple of the leaf, A dividing P and a power of two, combined
            by the balanced tree. So the part asks A in {2, 4, 8} at T = 512,
            asks `training.accumulation_is_aligned(T, A)`, combines aligned
            pieces with `training.accumulate_grads(pieces, tokens=T)` and
            holds every CLAIMED tensor to the whole batch byte for byte; A = 8
            (refused at T = 512) is the negative control, combined with no
            alignment claim and recorded as how many claimed tensors moved;
            the uneven split 1, 7, rest is recorded n/a with clause 9.2's
            reason (A = 3, not a power of two, pieces not subtrees). CLAIMED
            means the tensor's token contraction is the v1 GEMM at k' = T,
            read from each backward's source (`GRAD_CLAIMED`): all nine
            transformer weights; Mamba-1 all but A_log; Mamba-2 the two
            projections, both norms and D, not conv1d, dt_bias or A_log
            (serial folds in mamba2_ssd_backward.mojo); Mamba-3 all nine;
            `linear_backward` and `rms_norm_backward` dweight; for
            `SambaStack.loss_and_grads(num_items=T)` only the LM head and
            final norm, because clause 9.3 claims those two and reports the
            rest. A tensor that is not claimed is REPORTED: whether it moved
            at an aligned split is in the hash and in `batchgrad_notes`,
            never a failure. The embedding's CARRY (embedding contract 7.4,
            bit exact at EVERY split) is asked at 1, 7, rest and in pieces of
            16. n/a reasons: mean-reduction-
            fixed-batch (the byte LM trainers), optimizer-step, driver-lane
            (par-*), no-backward (every estimator without a gradient call;
            no classical estimator on the public surface has a gradient or a
            partial_fit, and the scalers' partial_fit raises by name).
            SABOTAGE `MOJOLEARN_IDENTITY_BATCHGRAD_SABOTAGE=1` flips one bit of
            every whole-batch gradient (every hashed cell must read
            BATCH_MOVED); `=serial` replaces condition 5's tree with a running
            pair sum, which the contract says is inert at A <= 2, so a cell
            that moves at A = 4 is condition 5 seen biting (recorded).
    batchscale  SERVING-SCALE B. A whole call of 1024 rows
            and sub-batches of B in {1, 17, 64, 256} at its start, middle and
            end, every sub-batch row equal to its row of the whole (the
            causal sequence models since 2026-11-05: a whole call of
            SEQ_SCALE_WHOLE = 128 rows, B = 256 recorded n/a); for the
            causal sequence models also B = 2 at L = 300 against every
            prefix in {1, 7, 63, 64, 65, 127, 128, 129, 255, 256, 257, 299}
            (the Mamba-3 chunk 64, the GEMM leaf 128, the Mamba-2 chunk 256;
            L = 1024 and the prefixes 511-1023 until 2026-11-05). Lanes: the
            sequence blocks, the byte LM lanes (the long length loads the
            lane's parameters into the default shape with `length=300`),
            Samba, and the classical serving set
            knn, rf-clf, rf-reg, gbdt-symmetric, gbdt-rmse, ols, ridge,
            logistic, pca. Inputs past a fixture's size wrap around it. The
            batch part's sabotage switch sabotages this part too.
    ragged  PADDED AND RAGGED BATCHES, through the `lengths=`
            argument the causal sequence models take since 2026-09-15
            (python/mojolearn/_ragged.py: TransformerBlock, Mamba1/2/3Block
            and SambaStack `forward`, the byte LM `logits` and `next_bytes`).
            Rows of lengths (16, 1, 7, 9, 16, 3, 12, 15) at L = 16 and
            (300, 1, 65, 129, 257, 128) at L = 300, the padding filled with
            NaN (floats) or vocab + 7 (ids). Every row's real positions must
            equal the row run alone at its own length, and every padding
            output must be exactly +0.0; next_bytes must equal the row alone.
            The batch part's sabotage switch sabotages this part too.

    stepfull THE DECODE IS THE PREFILL
            (lane/stateful-cpu-decoding, 2026-09-16). One fresh-state
            forward pass over a sequence of 16 positions, against the SAME
            sequence decoded one token at a time through `allocate_state`
            and `step` with the state carried, compared BITWISE POSITION BY
            POSITION; a mismatch reports the first differing position and
            both values, never a count. It asks the PUBLIC class, which on a
            CPU column is the `*Inference` wrapper over the shipped neural
            binding. It applies to the lanes with a decode state: the
            Transformer (both windows), Mamba-1/2/3 and the Samba stack.
            A model whose streaming path answers different bits from its
            prefill is a different model wearing the same name, which no
            cross-vendor statement about the prefill covers. The batch
            part's sabotage switch sabotages this part too;
            tools/step_vs_full_check.py carries the deeper arm, one ULP on
            one carried cache cell.

THE LANES, 178 (2026-09-14; 46 on 2026-09-13, pca-whiten the same night, 71
on 2026-09-14 from the claim-surface census, logistic-multiclass and
tokenizer the same day when those two got their doors, 16 `par-*` lanes that
evening for the ordered multi-GPU drivers run on ONE device, and 15 lanes for
the doors workstream D opened: Cholesky, the kernel methods, the Gaussian
mixture, HDBSCAN, resampling, the training primitives and the KMeans arms,
then 15 more `par-*` lanes that night for the multi-GPU drivers the first 16
missed, then `par-forest-pool`, `par-gmm`, `par-resample` and `par-hdbscan` for the drivers the multigpu lane added, and `ivf` and `embedding` when IVFIndex and Embedding left `_NOT_YET`, then `ivf-euclidean` when its metric stopped being refused, then `embedding-sort` for PLAN_SORT, and `par-cholesky`, `par-kernel-ridge`, `par-nystroem` and `par-rbf-sampler` on 2026-09-15, then `gmm-sample` and `gmm-random-init-sample` for GaussianMixture.sample the same day, then `gp-sample-y` and `gp-sample-y-normalize` for GaussianProcessRegressor.sample_y). One per public estimator
plus linalg and metrics, then one per public constructor VALUE that selects
a different numeric path and no earlier lane pins (a kernel, an objective, a
sampler, a solver, a metric, a reduction).

    trees      rf-clf rf-reg et-clf et-reg gbdt-symmetric gbdt-depthwise
               gbdt-lossguide gbdt-rmse gbdt-ordered-rmse gbdt-feature-freq
               iforest (last on purpose, see its comment)
    classical  kmeans knn knn-clf knn-reg radius dbscan pca tsvd ols ridge
               logistic lasso elasticnet svc svr kde gp agglomerative
               spectral holtwinters arima umap standard-scaler minmax-scaler
    neural     byte-lm byte-lm-host-infer byte-lm-host-train mamba1
               mamba2 mamba3 transformer samba
    functions  gemm-pinned metrics
    2026-09-14 (the claim-surface census)
      trees    rf-clf-entropy-log2-noboot rf-clf-balanced-parallel rf-reg-poisson
               rf-reg-gamma-ig et-clf-entropy-bestfirst et-reg-bootstrap-parallel
               gbdt-multiclass gbdt-onevsall gbdt-parametric-losses
               gbdt-lossguide-newtoncosine gbdt-pointwise-l2-bayesian-eval
               gbdt-exact-mae gbdt-categorical-ctr gbdt-nan-modes gbdt-adapter-clf
               gbdt-adapter-reg gbdt-query-rmse gbdt-pair-logit iforest-tuned (last, with iforest)
      neural   mamba2-dtlimit transformer-window byte-lm-resident
               byte-lm-host-infer-threaded (the SHIPPED default arm; the
               2026-09-13 lane pins the reference arm) samba-untied-dropout-accum
               optim-sgd optim-adam-clip cross-entropy-arms
      classical kmeans-random kmeans-array kmeans-weighted dbscan-brute-l1
               dbscan-weighted kde-<kernel>-<metric> x5 kde-weighted pca-full-whiten
               ols-no-intercept ols-weighted ridge-no-intercept logistic-l1
               logistic-elasticnet logistic-unpenalized-no-intercept
               logistic-multiclass elasticnet-l2end-no-intercept svc-linear svr-linear knn-<metric> x5
               knn-rbc knn-clf-distance knn-reg-distance radius-<metric> x3
               standard-scaler-no-mean standard-scaler-no-std minmax-scaler-clip
               spectral-precomputed holtwinters-multiplicative kpss arima-011
               arima-seasonal-c gp-matern12 gp-matern32 gp-matern52-ard
      functions gemm-transposed metrics-classification tokenizer cross-val
    2026-09-15 (lane/arima-exog) arima-exog arima-exog-seasonal
    2026-09-14 evening, workstream D
      cholesky kernel-ridge nystroem rbf-sampler gmm gmm-random-init hdbscan
               hdbscan-leaf bootstrap permutation-test monte-carlo
               training-primitives kmeans-sqrt kmeans-classic-pp
      2026-09-18 (lane/kmeans-cosine-capability) kmeans-cosine REMOVED with
               the cosine metric itself; cuVS refuses cosine k-means too
    2026-09-14 evening (docs/multi_gpu/README.md, run with devices=(0,))
      par-forest par-forest-et par-boosting par-kmeans par-gram par-logistic
               par-cd par-svm par-gp par-dbscan par-scaler par-arima par-mlp
               par-samba par-byte-lm par-iforest (last, with iforest)
    2026-09-14 night (the drivers no lane reached; devices=_par_devices())
      par-queries-knn par-queries-radius par-queries-kde par-reference-knn
               par-reference-knn-reg par-graph-agglomerative par-graph-spectral
               par-graph-umap par-ordered-rmse par-feature-freq
               par-boosting-pointwise par-holtwinters par-byte-lm-model-pool
               par-byte-lm-offload par-samba-clip
    2026-09-14 night (drivers added by the multigpu lane; devices=_par_devices())
      par-forest-pool par-gmm par-resample par-hdbscan
    2026-09-15 (the Cholesky and kernel-method drivers; devices=_par_devices())
      par-cholesky par-kernel-ridge par-nystroem par-rbf-sampler
    2026-09-15 (GaussianMixture.sample, DEVIATIONS 2791 and 2792)
      gmm-sample gmm-random-init-sample
    2026-09-15 (GaussianProcessRegressor.sample_y, DEVIATION 2793)
      gp-sample-y gp-sample-y-normalize
    2026-09-14 night (lane/expose-ivf-embedding, the last two _NOT_YET doors)
      ivf embedding
    2026-09-14 night (fix/ivf-l2sqrt, metric='euclidean' no longer refused)
      ivf-euclidean
    2026-09-15 (lane/embedding-owed, PLAN_SORT through Embedding(plan="sort"))
      embedding-sort
    2026-09-15 (lane/cpu-training-small-gaps)
      metrics-fowlkes-mallows gbdt-adapter-score-weighted rf-score-weighted svc-poly
      gp-normalize-y
    2026-09-19 (lane/catboost-parity: CatBoost's GPU defaults, Ordered
               boosting, the seven border types, the quantile constant)
      gbdt-catboost-defaults gbdt-ordered gbdt-ordered-bayesian-noise
               gbdt-border-types gbdt-bfa-quantile par-ordered par-border-types
    2026-09-20 (lane/expose-spectral-embedding, SpectralEmbedding's Python door)
      spectral-embedding
    2026-09-20 (lane/gbdt-cpu-default-parity: the bootstraps and the score
               noise on RMSE and on Depthwise and Lossguide)
      gbdt-stochastic-arms
    2026-11-22 (lane pv-verify-gbdt-cat: the categorical symmetric fits the
               CPU column trains since pv-gbdt-cpu-cat, RMSE, the bootstraps,
               the score noise and Ordered over CTR and one-hot columns)
      gbdt-cat-rmse gbdt-cat-bootstrap gbdt-cat-noise gbdt-cat-ordered
    2026-11-22 (lane verify-gbdt-rank: the ranking losses under each
               bootstrap, the score noise, Gradient and multi-step leaves,
               the pointwise searcher's L2 scores and explicit weighted pairs)
      gbdt-rank-bootstrap gbdt-rank-leaves gbdt-rank-pointwise-arms gbdt-rank-pairs
    Post-release grouped ranking objectives and held-out queries
      gbdt-lambdarank gbdt-rank-xendcg gbdt-query-softmax gbdt-rank-categorical-eval gbdt-rank-grouped-ctr
    2026-11-23 (lane gbdt-gaps: sample_weight outside Plain numeric Logloss
               and eval sets outside SymmetricTree Logloss, which the CPU
               column refused until this lane)
      gbdt-weighted-symmetric gbdt-weighted-nonsym gbdt-weighted-rank gbdt-eval-gaps
    2026-11-23 (lane gbdt-cpu-rest: the rest of what the device trained and
               the CPU column refused: weights with QueryRMSE, Exact leaves,
               categorical columns, the multi-output losses and the grouped
               pointwise searcher, weighted OrderedRMSE and FeatureFreq, NaN
               outside symmetric Logloss, Lossguide Cosine, the pointwise
               losses on non-symmetric trees, feature_fraction outside
               Lossguide Logloss, the unweighted pointwise searcher)
      gbdt-weighted-rest gbdt-weighted-special gbdt-shape-gaps gbdt-rest-gaps
      gbdt-pointwise-arms
      gbdt-ordered-weights (sample and class weights under Ordered boosting)
      gbdt-nonsym-rest (Depthwise / Lossguide: every score, growth knob,
               leaf method, bootstrap and boost_from_average the device trains)
    2026-11-23 (lane gbdt-cpu-rest-4-pwl: the rest of the pointwise
               searcher: the one-output losses, boost_from_average resolved,
               border types, IncToDec, categorical columns)
      gbdt-pointwise-rest
      gbdt-symmetric-rest (lane gbdt-cpu-rest-4-sym: the greedy SymmetricTree
               L2 / NewtonL2 / NewtonCosine scores, Gradient leaves, RMSE
               Newton leaves past one iteration, boost_from_average on
               Logloss and CrossEntropy, Plain and Ordered, class weights on
               a pointwise loss)
      gbdt-cat-rest (categorical and one-hot columns on the SymmetricTree
               pointwise losses and the multiclass family)
      gbdt-cat-nonsym (Depthwise and Lossguide over CTR and one-hot columns,
               Plain boosting, every loss the non-symmetric driver trains,
               weights and eval sets)
      gbdt-multi-walk (lane gbdt-cpu-rest-4-tail: MultiClass,
               MultiClassOneVsAll and MultiRMSE leaves under Newton past one
               iteration and under Gradient, weights, an eval set, and
               border_count 255)
      gbdt-simple-leaves (lane gbdt-cpu-rest-4-simple: the Simple leaf
               estimator, the greedy SymmetricTree searcher's own leaves, on
               Logloss, RMSE, the pointwise losses and the greedy ranking
               losses, weights, bootstraps, an eval set, and over CTR and
               one-hot columns)
      gbdt-pointwise-multiclass (lane gbdt-pw-multiclass: MultiClass,
               MultiClassOneVsAll and MultiRMSE on the pointwise searcher, the
               split score summed over every output; scores, bootstraps, score noise,
               feature_fraction, class weights, two and four classes, a CTR
               column and an eval set)

The 18 lanes added on 2026-09-13 (svr through samba above) are fed the SAME
fixture bytes in the shape their estimator wants; the derivation rules are
the helpers under "derived inputs". Where an estimator's own docstring says
its identity card is one vendor or two, the lane's docstring repeats that;
the tool measures, it does not claim.

    MOJOLEARN_NUMERIC_MODE=identical python3 tools/identity_break.py --json apple.json
    python3 tools/identity_break.py --diff apple.json nvidia.json amd.json

A `--diff` prints, per lane, per fixture: IDENTICAL (all columns agree),
DIVERGENT (they do not), MOVED (a column disagreed with itself), or the
refusal, first for the train column and then in a second table for the
infer and model columns, where RELOAD-MOVED is also possible and a JSON
that predates the columns reads NOT-COMPARED, never DIVERGENT. It exits
non-zero on any DIVERGENT, MOVED or RELOAD-MOVED cell. FAST is refused on
purpose: a bitwise question to a FAST arm is a category error
(fast-is-not-identical).

A leg that splits one column across processes (two one-device processes on
a two-GPU box, or two sequential legs on one box type) joins the parts with

    python3 tools/identity_break.py --merge part_a.json part_b.json --json column.json

which refuses parts that differ in vendor, commit, mode, repeats, fixtures,
held-out bytes, batch protocol, par_devices, the host object or binding
digests (the loaded GPU bindings, and on a CPU column the host binding files
since 2026-09-15), and a cell two parts carry differently (2026-09-14 night).
The CPU identity gate splits its covered lanes across processes this way
(tools/cpu_identity_gate_check.py run-column). Parts from two legs
(two builds of the same commit) need `--allow-separate-builds`, and the
merged JSON then says `merged_separate_builds: true` and keeps each part's
binding digests.

THE FOURTH COLUMN, a CPU (the CPU training lane, 2026-09-13). On an install whose
`mojolearn.vendor()` is 'cpu' (no GPU set, a host binding under
mojolearn/host/ built), `--vendor` defaults to `cpu-<cpu model slug>` read
from the machine, the JSON gains a `host` object (cpu model, arch, the host
bindings built, each file's sha256, and what each reads back as its
kernel-matrix column), and a
lane whose family has no host fit records REFUSED with the by-name sentence
"no CPU implementation of <binding>.<function> yet", never a hash of
something else. Two provenance rules apply to EVERY column since the same
day. `--vendor` must be a box label matching ^[a-z0-9][a-z0-9_.-]*$ and not
a placeholder (the 2026-09-13 NVIDIA column recorded "box-arch", an
unexpanded env default in the leg body), and `commit` is REQUIRED, from
MOJOLEARN_COMMIT, else `git rev-parse HEAD` of this checkout, else a COMMIT
or commit.txt witness at the repository root; a JSON with an empty commit
is not written (all three 2026-09-13 GPU columns carry "commit": "").
`--diff ... --require-columns N --lanes a,b` exits non-zero when any named
lane has fewer than N real hashes on a compared cell, because `IDENTICAL x3`
on a lane the CPU column should cover is the CPU binding refusing, not a
pass. THE FLOOR IS ON BY DEFAULT since 2026-09-20: `--require-columns`
defaults to 2 whenever two or more JSONs are given, so a cell only one column
hashed (ONE-COLUMN) or no column hashed (REFUSED) exits non-zero on its own.
It defaulted to 0, and `bad` counts only MOVED, DIVERGENT, RELOAD-MOVED,
BATCH_MOVED and RLPAIR_MOVED, so a diff whose every cell read ONE-COLUMN --
nothing compared with anything -- exited 0; one of the 37 executable
`tools/*.sh` sites that run `--diff` passed the flag. `--require-columns 0`
turns the floor off by name. `--lanes` naming a lane no JSON carries is a
REQUIRE FAIL with or without a floor; that check used to live inside
`if require_columns:`, which made `--lanes` alone inert.

A REFUSED PART NAMES ITS CAUSE (2026-09-19). Every `*_error` field carries
the stage, the exception TYPE, its message and the traceback of the raise,
capped at ERROR_TEXT_LIMIT characters FROM THE OUTER END, so what a cap
drops is the harness calling in and what it keeps is the frame that raised
(and, for a `GPU worker failed` RuntimeError, the worker's own traceback,
which travels at the very end). `<json>.errors.txt` beside the record holds
every refusal untruncated; with no `--json` the full text is printed after
the summary.

CPU WALL CLOCK (2026-09-19). `--jobs N` is an opt-in process supervisor for
independent lane shards. It requires `--json`, caps N to the allocation's cores,
runs every child as `--side cpu` (device="cpu"), preserves each shard JSON as a
resume checkpoint, and merges in deterministic lane order. It never shares a
fitted estimator or native runtime between workers and never runs concurrent
jobs on a GPU.
"""
import argparse
import copy
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from contextlib import contextmanager
from pathlib import Path

#: when this module started executing, and {"module": seconds to the end of its body, "fragments": of which the lane
#: fragments}, printed once per process on the `# STARTUP` line (lane verify-speed-1, 2026-11-30; log only)
_MODULE_T0 = time.perf_counter()
_MODULE_SECONDS = {}
_STARTUP_PRINTED = []


def _process_age_seconds():
    """Seconds since this process started (Linux /proc: interpreter start, imports and everything since), or None."""
    try:
        with open("/proc/self/stat") as fh:
            fields = fh.read().rpartition(")")[2].split()
        with open("/proc/uptime") as fh:
            uptime = float(fh.read().split()[0])
        # field 22 (starttime, clock ticks after boot) is the 20th after the parenthesised command name
        return uptime - int(fields[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, AttributeError):
        return None


#: The harness is mojolearn's own code, under whatever module name it runs:
#: `__main__` from tools/, `mojolearn_verify_all_*` inside `verify --all`.
#: `_mode._caller_outside` reads this marker, so both see the native results
#: the identity records hash, never the widened public ones; without it the
#: direct harness hashed float64 predictions while the verifier hashed the
#: native float32 (test_shipped_verifier_hashes_like_the_harness).
__mojolearn_internal__ = True

#: seconds between the run loop's checkpoint writes of the record (see `checkpoint` in _run_reference)
IDENTITY_DUMP_SECONDS = float(os.environ.get("MOJOLEARN_IDENTITY_DUMP_SECONDS", "30"))


def atomic_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=1)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# --------------------------------------------------------------------------
# what a refused part carries
# --------------------------------------------------------------------------
#
# A CAP THAT KEPT THE WRONG END (2026-09-19, lane/lm-attention-fallback).
# Every probe used to hand a cell `f"{stage}: {type(exc).__name__}: {exc}"`
# cut with `[:300]`, and `[:300]` keeps the OUTERMOST frames of a traceback
# and throws away the innermost -- the frame that actually raised. On
# 2026-09-19 a two-device MI300X run refused `par-queries-nn`'s batch part on
# all nine fixtures and every cell carried the same 300 characters:
#
#     batch: RuntimeError: GPU worker failed:
#     Traceback (most recent call last):
#       File ".../_parallel_worker.py", line 386, in main
#         response = (True, execute(request))
#                           ~~~~~~~^^^^^^^^^
#       File ".../_parallel_worker.py", li
#
# -- the worker's OWN dispatch frame, cut mid-word before the operation, the
# exception type or its message. Nine reproductions and no cause.
#
# Two things fix it. `_exc_text` appends the formatted traceback of the
# raise, and `traceback.format_exception` puts `Type: message` LAST, so a
# worker RuntimeError whose message carries a remote traceback
# (`_parallel_pool._call` raises 'GPU worker failed:\n<worker traceback>')
# ends this text with that remote traceback's innermost frame. `_clip_error`
# then keeps the first line AND THE TAIL, so what survives a cap is the
# innermost frames, and it records the untruncated text in `_FULL_ERRORS`,
# which `write_error_sidecar` writes beside the run's JSON.

#: The cap on the text a CELL carries. The full text is never capped: it is
#: written beside the JSON. Sized to hold a nested traceback (a worker
#: failure carries two) rather than to be small.
ERROR_TEXT_LIMIT = 8000

#: {"<lane>/<fixture> <part>": the untruncated text}. Written beside the
#: run's JSON by `write_error_sidecar`.
_FULL_ERRORS = {}


def _exc_text(stage, exc):
    """The text a refused part carries: `<stage>: <Type>: <first line of the
    message>`, then the FULL traceback of the raise.

    The traceback goes last because `traceback.format_exception` ends with
    `Type: message`, and a worker failure's message IS the worker's own
    traceback. `_clip_error` keeps the tail, so the innermost frame on both
    sides of the RPC survives a cap.
    """
    message = str(exc)
    head = f"{type(exc).__name__}: {message.split(chr(10), 1)[0]}"
    if stage:
        head = f"{stage}: {head}"
    tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip("\n")
    return f"{head}\n{tail}"


def _clip_error(text, key=None, limit=None):
    """`text` capped KEEPING THE INNERMOST FRAMES, and the untruncated text
    remembered under `key` for the sidecar.

    A traceback's outer frames say where the harness called in, which the
    cell key already says; its inner frames say what raised. So the cap keeps
    the first line (the stage and the exception type, which the summary table
    reads) and then the END of the text, and names how much it dropped. The
    old `[:300]` kept exactly the half that carries no cause."""
    if text is None:
        return None
    if key is not None:
        _FULL_ERRORS[key] = text
    limit = ERROR_TEXT_LIMIT if limit is None else limit
    if len(text) <= limit:
        return text
    head = text.split("\n", 1)[0][:limit // 4]
    note = "\n... %d characters of outer frames elided (the full text is in the .errors.txt beside the JSON) ...\n"
    keep = limit - len(head) - len(note) - 8
    return head + (note % (len(text) - len(head) - keep)) + text[-keep:]


def write_error_sidecar(json_path):
    """The untruncated text of every refusal this run recorded, beside the
    run's JSON. Returns the path written, or None when there was nothing to
    write. A cap that drops evidence is only acceptable while the evidence
    is kept somewhere, and this is that somewhere."""
    if not json_path or not _FULL_ERRORS:
        return None
    path = str(json_path) + ".errors.txt"
    with open(path, "w", encoding="utf-8") as stream:
        for key in sorted(_FULL_ERRORS):
            stream.write(f"===== {key} =====\n{_FULL_ERRORS[key]}\n\n")
    return path


#: The timing series marker (timing_env.harness_timing; TIMING RECORD ONLY,
#: nothing hashed reads it). 1: every record before 2026-11-06, whose `batch`
#: and `batchscale` stages also held the harness's own per-row Python (one
#: row array, bytes, compare and two digest updates per result row; 1.1-4.8 us
#: a row by host CPU). 2: that work is whole-array and booked to
#: `<stage>-harness` (HARNESS_STAGE_SUFFIX), not to the stage. A stage time
#: of version 1 is not like for like with one of version 2:
#: tools/identity_timing_compare.py treats a change as a break in the series.
HARNESS_TIMING_VERSION = 2
HARNESS_STAGE_SUFFIX = "-harness"
_HARNESS_SECONDS = [0.0]


@contextmanager
def _harness_work():
    """Harness work inside a timed stage (row form, compares, digests of
    host arrays): CellTimer books it to `<stage>-harness`. Never around a
    library call or the `np.asarray` that copies its result down."""
    started = time.perf_counter()
    try:
        yield
    finally:
        _HARNESS_SECONDS[0] += time.perf_counter() - started


class CellTimer:
    def __init__(self, label):
        self.label = label
        self.started = time.perf_counter()
        self.stages = {}

    @contextmanager
    def stage(self, name):
        started = time.perf_counter()
        harness0 = _HARNESS_SECONDS[0]
        print(f"# START {self.label} {name}", flush=True)
        try:
            yield
        finally:
            seconds = time.perf_counter() - started
            harness = _HARNESS_SECONDS[0] - harness0
            self.stages[name] = self.stages.get(name, 0.0) + (seconds - harness)
            if harness > 0.0:
                hname = name + HARNESS_STAGE_SUFFIX
                self.stages[hname] = self.stages.get(hname, 0.0) + harness
            print(f"# DONE {self.label} {name} {seconds - harness:.3f}s"
                  + (f" (+{harness:.3f}s harness)" if harness > 0.0 else ""), flush=True)

    def result(self):
        return dict(total_seconds=time.perf_counter() - self.started, stages=dict(self.stages))


RESUME_SIGNATURE_SCHEMA = 2
# A fresh mac_slot lease generates a new UUID. The token is scheduler
# bookkeeping (the harness records whether it holds a slot), never a runtime
# option. Exclude this exact name only; all other environment inputs stay bound.
RESUME_LEASE_ENV = "MOJOLEARN_SLOT_TOKEN"


def execution_lease():
    """Retain lease provenance separately, without publishing its raw token."""
    token = os.environ.get(RESUME_LEASE_ENV)
    return dict(kind="mac_slot", token_present=bool(token),
                token_sha256=hashlib.sha256(token.encode()).hexdigest() if token is not None else None)


#: {(absolute path, size, mtime_ns): hex SHA-256} of every file this process hashed (`_file_sha256`)
_FILE_SHA256_MEMO = {}


def _file_sha256(path):
    """The hex SHA-256 of a file's bytes, streamed in 1 MiB blocks, computed once per file state per process. Raises
    OSError as opening the file does. The memo key carries the size and modification time, so a file rewritten in
    place (a sabotage build swapped in) is hashed again."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    known = _FILE_SHA256_MEMO.get(key)
    if known is not None:
        return known
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    _FILE_SHA256_MEMO[key] = known = h.hexdigest()
    return known


def _file_sha256s(paths):
    """[_file_sha256(p) for p in paths], the files not yet memoized hashed on threads, one per core of the
    allocation (hashlib releases the GIL while it digests a block, so the threads run on separate cores; each holds
    one 1 MiB block). The first error is raised, as the serial loop raised it."""
    paths = list(paths)
    if len(paths) < 2:
        return [_file_sha256(p) for p in paths]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, min(len(paths), _allocated_cores()))) as pool:
        return list(pool.map(_file_sha256, paths))


def resume_signature(args, package_dir, harness, provenance):
    """Bind reuse to Python/binary bytes, execution settings and full protocol.

    Native modules load lazily, so hash all installed candidates before any fit,
    not just the subset imported at checkpoint time. Reject a changed installation
    or source harness even when its declared version/commit did not change.
    Schema 2 separates a nonsemantic scheduler lease from runtime settings and
    retains per-key digests so changed inputs can be identified without secrets.
    """
    files = [Path(harness)]
    # Checkout fragments live outside package_dir but define executable probes.
    files += [Path(path) for _, path in lane_fragment_paths(str(Path(harness).parent))]
    root = Path(package_dir)
    files += sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".so", ".dylib"))
    # Some host/sabotage installations live outside the Python package.
    for key, value in os.environ.items():
        if (key != RESUME_LEASE_ENV and key.startswith("MOJOLEARN_")
                and (key.endswith("HOST_DIR") or value.endswith((".so", ".dylib")))):
            path = Path(value)
            if path.is_file() and path.suffix in (".so", ".dylib"):
                files.append(path)
            elif key.endswith("HOST_DIR") and path.is_dir():
                files += sorted(path.rglob("*.so"))
    # ONE DIGEST PER FILE, ONCE PER PROCESS, IN PARALLEL (lane verify-speed-1, 2026-11-30). This hashed every .py,
    # .so and .dylib of the installed package (more than 1 GB on a GPU install) serially, on every side of every
    # run: twice in each `--side both` lane process, 2,214 times in the L40S smoke of 79542eaaa0. The source digest
    # now folds each file's resolved path and its own SHA-256 (`_file_sha256s`: the file states memoized for the
    # process, the uncached ones hashed on the allocation's cores), so a second side or a second lane in the same
    # process reads no byte again. Any changed byte of any file still changes `source_sha256`; only the folding
    # changed (a digest of the per-file digests), so a JSON written before this cannot be resumed by it, which the
    # harness file being part of the digest already meant.
    h = hashlib.sha256()
    for path, digest in zip(files, _file_sha256s(files)):
        h.update(str(path.resolve()).encode())
        h.update(b"\0")
        h.update(digest.encode())
    # HARNESS FIX (lane sab-triage-1, 2026-11-26): `cpu_json` is the CPU column's output path under `--side both`,
    # an output like `json`, never an execution setting. Kept in the options, it differed between a sabotage batch's
    # clean_cpu.json, sab_cpu.json and restored_cpu.json, so coverage_sabotage.py check read "different execution
    # options" and all 9 MISSED arms of the GPU sabotage run of 9bdb1a9e8c were refused before any lane was judged.
    # `record_per_lane` (lane verify-speed-1) is how many lanes share this process, never an execution setting: a
    # lane's record from a batch process carries the options of the same lane run alone (`--lanes <lane>`).
    options = {k: v for k, v in vars(args).items()
               if k not in ("json", "cpu_json", "resume", "verbose", "provenance_lines", "record_per_lane")}
    env = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in os.environ.items()
           if k != RESUME_LEASE_ENV and k.startswith(("MOJO", "MODULAR", "OMP_", "MKL_", "OPENBLAS_",
                                                     "VECLIB_", "NUMEXPR_", "BLIS_"))}
    # Values can contain credentials. Store only per-key digests and their
    # aggregate; never publish values, including the scheduler token.
    env_hash = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    return dict(schema=RESUME_SIGNATURE_SCHEMA, source_sha256=h.hexdigest(), options=options,
                environment_sha256=env_hash, environment_digests=env, provenance=provenance)


def resume_cells(path, signature):
    with open(path) as stream:
        previous = json.load(stream)
    saved = previous.get("resume_signature")
    if not isinstance(saved, dict) or saved.get("schema") != RESUME_SIGNATURE_SCHEMA:
        raise SystemExit("REFUSING TO RESUME: legacy or unsupported signature schema; "
                         "schema 2 requires its own source and runtime-environment witnesses")
    if saved != signature:
        raise SystemExit("REFUSING TO RESUME: sources, bindings, environment or run protocol changed")
    return previous["cells"]


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: A box label: lowercase, digits, `_ . -`, never a placeholder.
VENDOR_LABEL = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
PLACEHOLDER_LABELS = frozenset({
    "box-arch", "box", "arch", "vendor", "unknown", "none", "cpu", "gpu",
    "label", "todo", "tbd", "placeholder", "x", "test",
})
COMMIT_HASH = re.compile(r"^[0-9a-f]{7,40}$")


def cpu_model():
    """This machine's CPU model string, or None. `sysctl -n
    machdep.cpu.brand_string` on macOS; `model name` from /proc/cpuinfo, then
    `lscpu` "Model name" on Linux (an ARM64 /proc/cpuinfo has no model name)."""
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            return out or None
        try:
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    key, _, value = line.partition(":")
                    if key.strip().lower() in ("model name", "cpu model") and value.strip():
                        return value.strip()
        except OSError:
            pass
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            key, _, value = line.partition(":")
            if key.strip().lower() == "model name" and value.strip():
                return value.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


#: Environment variables that set how many threads a timed cell may use. The
#: values are recorded as given (None when unset); they are thread counts, not
#: secrets, and no digest, closure, reuse key or admission reads them.
TIMING_THREAD_ENV = (
    "MOJOLEARN_CPU_THREADS", "MOJOLEARN_VERIFY_CPU_THREADS", "MOJOLEARN_BENCH_THREADS",
    "MOJOLEARN_FOREST_ROW_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
#: `i/N`: this process is shard i of N identity processes running at the same
#: time on this machine. `run_jobs` sets it for its children; a wrapper that
#: runs several records side by side sets it too. Unset means not stated.
TIMING_CONCURRENCY_ENV = "MOJOLEARN_IDENTITY_CONCURRENCY"
TIMING_ENV_SCHEMA = 1


def cgroup_cpu_quota():
    """CPUs this process's cgroup may use (quota / period), or None when no
    quota is set or none can be read. cgroup v2 `cpu.max`, then v1
    `cpu.cfs_quota_us` / `cpu.cfs_period_us`."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            quota, _, period = fh.read().strip().partition(" ")
        if quota != "max" and period:
            return round(int(quota) / int(period), 3)
        return None
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fh:
            quota = int(fh.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fh:
            period = int(fh.read().strip())
        return round(quota / period, 3) if quota > 0 and period > 0 else None
    except (OSError, ValueError):
        return None


def other_identity_processes():
    """How many other identity_break.py processes run on this machine now
    (not this one, not its parent supervisor), or None if `ps` cannot be read."""
    try:
        out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    mine = {os.getpid(), os.getppid()}
    count = 0
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit() and int(pid) not in mine and "identity_break.py" in cmd:
            count += 1
    return count


def _thread_count(value):
    """A thread setting as recorded: the value when it is a count (digits, as every launcher sets it), None when
    unset, and only the fact that it is set otherwise. The resume signature keeps these variables as digests
    because a value can carry anything; a record never publishes a value that is not a count
    (tools/test_identity_runtime.py test_only_exact_scheduler_token_is_excluded_from_environment)."""
    if value is None:
        return None
    return value if value.strip().isdigit() else "set (not a count)"


def timing_environment():
    """What the cells' wall clock ran on, so two records can be judged
    comparable (2026-11-06, lane/tools-timing-pairs): the CPU model, the
    logical CPUs, the CPUs this process may run on and its cgroup quota,
    the thread settings, and how many identity processes shared the machine.
    TIMING RECORD ONLY: nothing hashed, no digest and no merge or resume
    check reads it."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    return dict(
        schema=TIMING_ENV_SCHEMA, harness_timing=HARNESS_TIMING_VERSION, cpu_model=cpu_model(), arch=platform.machine(),
        logical_cpus=os.cpu_count(), affinity_cpus=affinity, cgroup_cpu_quota=cgroup_cpu_quota(),
        threads={k: _thread_count(os.environ.get(k)) for k in TIMING_THREAD_ENV},
        concurrency=os.environ.get(TIMING_CONCURRENCY_ENV),
        other_identity_processes=other_identity_processes(),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


# --------------------------------------------------------------------------
# THE RUN BLOCK: what ran the record, where, when and from which wheel
# --------------------------------------------------------------------------
#
# Lane post-record-device-time (Andrew 2026-11-08: "for the verification runs,
# we record the time of the run and the device we ran it on?"). Every record
# carries a `run` object and its provenance.txt the matching `run_*` lines
# (`run_provenance_lines`, printed by `--provenance-lines JSON`):
#
#   device      {kind gpu|cpu, model, count_used, unit, index}  the exact device:
#               nvidia-smi / rocminfo (rocm-smi) / sysctl brand string / cpu model
#   driver      {nvidia_driver, cuda} | {rocm, amdgpu} | {macos, metal} | {} plus
#               glibc on Linux
#   mojo        the Mojo toolchain version (MOJOLEARN_MOJO_VERSION, an installed
#               mojo/max/modular distribution, then `mojo --version`)
#   python      {version, implementation}
#   started_utc, finished_utc, seconds_total, attempts   the first attempt's start,
#               the last write, the wall seconds of every attempt (a resume adds)
#   seconds_per_lane {lane: s}   the sum of the lane's cells' timing.total_seconds
#   wheels      [{name, sha256, version}] from IDENTITY_RECORD_WHEELS (a file of
#               "<wheel file> <sha256>" lines; record_identity_column.sh exports it
#               under RECORD_FROM_INSTALLED=1); null for a source-tree run
#   box         {provider, id, source}: IDENTITY_RECORD_BOX=<provider>:<id> when the
#               launcher sets it, else derived: github (GITHUB_RUN_ID/GITHUB_JOB),
#               runpod (RUNPOD_POD_ID), mac (hostname hash), digitalocean (DMI vendor)
#   host        {kernel, hostname_sha256}
#   unavailable {field: reason}   every fact that could not be read is null here
#               with its reason; a record is NEVER refused for a missing fact.
#
# PROVENANCE ONLY: nothing hashed, no digest, merge equality, resume signature,
# reuse key or admission reads the run block. The box and wheel variables do not
# start with MOJO, so the resume signature's environment digests never see them.
RUN_FACTS_SCHEMA = 1
RUN_BOX_ENV = "IDENTITY_RECORD_BOX"
RUN_WHEELS_ENV = "IDENTITY_RECORD_WHEELS"
RUN_STAMP = "%Y-%m-%dT%H:%M:%SZ"
#: the Python distributions that carry a Mojo toolchain, in the order asked
MOJO_DISTRIBUTIONS = ("mojo", "max", "modular", "mojo-compiler")


def _run_command(argv, timeout=20):
    """(stdout, None) of argv, or (None, why not). Never raises."""
    import shutil
    if shutil.which(argv[0]) is None:
        return None, f"{argv[0]} not on PATH"
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{argv[0]}: {type(exc).__name__}: {exc}"[:200]
    if p.returncode != 0:
        return None, f"{' '.join(argv[:2])} exited {p.returncode}"
    return p.stdout, None


def _visible_device(var):
    """The first device CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES names (an
    index or a UUID), or None when unset (device 0 runs)."""
    raw = (os.environ.get(var) or "").split(",")[0].strip()
    return raw or None


def _pick_row(rows, visible, uuid_of=None):
    """Resolve the selected index or unique UUID prefix in the device probe."""
    if visible is None:
        return rows[0] if rows else None
    if visible.isdigit():
        return next((r for r in rows if str(r.get("index")) == visible), None)
    matches = [r for r in rows if uuid_of and (uuid_of(r) or "").startswith(visible)]
    return matches[0] if len(matches) == 1 else None


def _nvidia_device(unavailable):
    out, why = _run_command(["nvidia-smi", "--query-gpu=index,name,driver_version,uuid",
                             "--format=csv,noheader"])
    rows = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            rows.append(dict(index=parts[0], name=parts[1], driver=parts[2], uuid=parts[3]))
    visible = _visible_device("CUDA_VISIBLE_DEVICES")
    row = _pick_row(rows, visible, uuid_of=lambda r: r["uuid"])
    if row is None:
        unavailable["device.model"] = why or f"nvidia-smi could not identify the selected GPU ({visible})"
        unavailable["driver.nvidia_driver"] = unavailable["device.model"]
    plain, why2 = _run_command(["nvidia-smi"])
    m = re.search(r"CUDA Version:\s*([0-9.]+)", plain or "")
    if not m:
        unavailable["driver.cuda"] = why2 or "nvidia-smi printed no CUDA Version"
    device = dict(model=row["name"] if row else None, index=row["index"] if row else visible)
    driver = dict(nvidia_driver=row["driver"] if row else None, cuda=m.group(1) if m else None)
    return device, driver


def _amd_device(unavailable):
    out, why = _run_command(["rocminfo"])
    rows, cur = [], {}
    for line in (out or "").splitlines():
        key, _, value = line.strip().partition(":")
        key, value = key.strip(), value.strip()
        if key == "Name":
            cur = dict(arch=value) if value.startswith("gfx") else {}
            if cur:
                rows.append(cur)
        elif key == "Marketing Name" and cur and "name" not in cur:
            cur["name"] = value
        elif key.lower() == "uuid" and cur:
            cur["uuid"] = value
    for i, r in enumerate(rows):
        r["index"] = str(i)
    visible = _visible_device("HIP_VISIBLE_DEVICES") or _visible_device("ROCR_VISIBLE_DEVICES")
    row = _pick_row(rows, visible, uuid_of=lambda r: r.get("uuid"))
    model = (row or {}).get("name")
    if not model and visible is None:
        smi, why2 = _run_command(["rocm-smi", "--showproductname"])
        m = re.search(r"Card (?:Series|series|SKU|Model)\s*:\s*(.+)", smi or "")
        model = m.group(1).strip() if m else None
        if not model:
            unavailable["device.model"] = why or why2 or "rocminfo and rocm-smi named no GPU"
    elif not model:
        unavailable["device.model"] = why or f"rocminfo could not identify the selected GPU ({visible})"
    rocm = None
    for p in (os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), ".info", "version"), "/opt/rocm/.info/version"):
        try:
            with open(p) as fh:
                rocm = fh.read().strip() or None
            break
        except OSError:
            continue
    if not rocm:
        unavailable["driver.rocm"] = "no /opt/rocm/.info/version (ROCM_PATH)"
    try:
        with open("/sys/module/amdgpu/version") as fh:
            amdgpu = fh.read().strip() or None
    except OSError:
        amdgpu = None
    if not amdgpu:
        unavailable["driver.amdgpu"] = "no /sys/module/amdgpu/version (an in-tree amdgpu module states none)"
    return (dict(model=model, index=(row or {}).get("index"), arch=(row or {}).get("arch")),
            dict(rocm=rocm, amdgpu=amdgpu))


def _apple_device(unavailable):
    model = cpu_model()          # `Apple M4`, `Apple M2 Pro`: the chip the GPU is part of
    if not model:
        unavailable["device.model"] = "sysctl machdep.cpu.brand_string unreadable"
    macos = platform.mac_ver()[0] or None
    if not macos:
        unavailable["driver.macos"] = "platform.mac_ver() is empty"
    out, why = _run_command(["system_profiler", "SPDisplaysDataType"], timeout=30)
    m = re.search(r"Metal(?: Support| Family)?:\s*(.+)", out or "")
    cores = re.search(r"Total Number of Cores:\s*(\d+)", out or "")
    if not m:
        unavailable["driver.metal"] = why or "system_profiler named no Metal support"
    return (dict(model=model, gpu_cores=int(cores.group(1)) if cores else None),
            dict(macos=macos, metal=m.group(1).strip() if m else None))


def mojo_toolchain_version():
    """(version, None) of the Mojo toolchain this machine has, or (None, why not)."""
    env = (os.environ.get("MOJOLEARN_MOJO_VERSION") or "").strip()
    if env and env != "unrecorded":
        return env, None
    try:
        from importlib import metadata
        for dist in MOJO_DISTRIBUTIONS:
            try:
                return f"{dist} {metadata.version(dist)}", None
            except metadata.PackageNotFoundError:
                continue
    except Exception:            # never lose a record over a metadata lookup
        pass
    out, why = _run_command(["mojo", "--version"])
    if out and out.strip():
        return out.strip().splitlines()[0][:120], None
    return None, ("no MOJOLEARN_MOJO_VERSION, no installed " + "/".join(MOJO_DISTRIBUTIONS)
                  + " distribution, " + (why or "`mojo --version` printed nothing")
                  + " (a wheel install carries compiled bindings, not the compiler)")


def wheel_version(name):
    """`mojolearn_nvidia-0.8.66-py3-none-manylinux_2_34_x86_64.whl` -> `0.8.66`, or None."""
    parts = str(name).split("-")
    return parts[1] if str(name).endswith(".whl") and len(parts) >= 5 else None


def recorded_wheels(package_dir):
    """([{name, sha256, version}], None) from IDENTITY_RECORD_WHEELS, or (None, why there are none)."""
    path = os.environ.get(RUN_WHEELS_ENV)
    if not path:
        where = Path(package_dir).resolve().parts if package_dir else ()
        if "site-packages" in where:
            return None, f"an installed package, but {RUN_WHEELS_ENV} names no wheel list"
        return None, "recorded from the source tree, not an installed wheel"
    wheels = []
    try:
        with open(path) as fh:
            for line in fh:
                bits = line.split()
                if len(bits) == 2 and re.fullmatch(r"[0-9a-f]{64}", bits[1]):
                    wheels.append(dict(name=bits[0], sha256=bits[1], version=wheel_version(bits[0])))
    except OSError as exc:
        return None, f"{RUN_WHEELS_ENV}={path}: {type(exc).__name__}"
    return (wheels, None) if wheels else (None, f"{RUN_WHEELS_ENV}={path} holds no '<wheel> <sha256>' line")


def box_identity():
    """{provider, id, source} of the machine: IDENTITY_RECORD_BOX=<provider>:<id> as
    the launcher set it, else what the environment states. The id is null, with
    its reason in `source`, when only the provider can be told."""
    raw = (os.environ.get(RUN_BOX_ENV) or "").strip()
    if raw:
        provider, sep, ident = raw.partition(":")
        if sep and provider and ident:
            return dict(provider=provider, id=ident, source=RUN_BOX_ENV)
        return dict(provider=None, id=None, source=f"{RUN_BOX_ENV}={raw[:80]!r} is not <provider>:<id>")
    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_RUN_ID"):
        return dict(provider="github", id="%s/%s" % (os.environ["GITHUB_RUN_ID"], os.environ.get("GITHUB_JOB", "?")),
                    source="GITHUB_RUN_ID/GITHUB_JOB")
    if os.environ.get("RUNPOD_POD_ID"):
        return dict(provider="runpod", id=os.environ["RUNPOD_POD_ID"], source="RUNPOD_POD_ID")
    if platform.system() == "Darwin":
        return dict(provider="mac", id=_hostname_hash(), source="hostname sha256 (first 16)")
    try:
        with open("/sys/class/dmi/id/sys_vendor") as fh:
            vendor = fh.read().strip()
    except OSError:
        vendor = ""
    if vendor.lower().startswith("digitalocean"):
        return dict(provider="digitalocean", id=None,
                    source=f"DMI vendor only; the launcher sets {RUN_BOX_ENV}=digitalocean:<droplet id>")
    return dict(provider=None, id=None, source=f"{RUN_BOX_ENV} unset and no provider variable or DMI vendor matched")


def _hostname_hash():
    return hashlib.sha256(platform.node().encode()).hexdigest()[:16]


#: {key: run_facts_static(...)} read once per process (`_run_reference`, lane verify-speed-1)
_RUN_FACTS_STATIC = {}


def run_facts_static(vendor_backend, package_dir, devices_used=1):
    """The facts of a run that do not change while it runs (read once, at start)."""
    unavailable = {}
    device, driver = dict(model=None), {}
    try:
        if vendor_backend == "cuda":
            device, driver = _nvidia_device(unavailable)
        elif vendor_backend == "hip":
            device, driver = _amd_device(unavailable)
        elif vendor_backend == "metal":
            device, driver = _apple_device(unavailable)
        else:
            device = dict(model=cpu_model())
            if not device["model"]:
                unavailable["device.model"] = "no CPU model string (sysctl, /proc/cpuinfo, lscpu)"
    except Exception as exc:     # never lose a record over a fact
        unavailable["device"] = f"{type(exc).__name__}: {exc}"[:200]
    gpu = vendor_backend in ("cuda", "hip", "metal")
    threads = os.environ.get("MOJOLEARN_CPU_THREADS")
    device = dict(kind="gpu" if gpu else "cpu", backend=vendor_backend, **device,
                  count_used=devices_used if gpu else (int(threads) if (threads or "").isdigit() else os.cpu_count()),
                  unit="devices" if gpu else "cpu threads")
    if platform.system() == "Linux":
        lib, ver = platform.libc_ver()
        driver["glibc"] = ver if lib == "glibc" and ver else None
        if not driver["glibc"]:
            unavailable["driver.glibc"] = f"platform.libc_ver() is {lib or 'empty'}"
    def guarded(read, empty):
        try:
            return read()
        except Exception as exc:  # never lose a record over a fact
            return empty(f"{type(exc).__name__}: {exc}"[:200])
    mojo, why = guarded(mojo_toolchain_version, lambda e: (None, e))
    if why:
        unavailable["mojo"] = why
    wheels, why = guarded(lambda: recorded_wheels(package_dir), lambda e: (None, e))
    if why:
        unavailable["wheels"] = why
    box = guarded(box_identity, lambda e: dict(provider=None, id=None, source=e))
    if box.get("id") is None:
        unavailable["box.id"] = box.get("source")
    u = platform.uname()
    return dict(schema=RUN_FACTS_SCHEMA, device=device, driver=driver, mojo=mojo,
                python=dict(version=platform.python_version(), implementation=platform.python_implementation()),
                wheels=wheels, box=box, host=dict(kernel=f"{u.system} {u.release} {u.machine}",
                                                  hostname_sha256=_hostname_hash()),
                unavailable=unavailable)


def seconds_per_lane(cells):
    """{lane: seconds} summed over the lane's cells' `timing.total_seconds`."""
    out = {}
    for key, cell in (cells or {}).items():
        t = ((cell or {}).get("timing") or {}).get("total_seconds") if isinstance(cell, dict) else None
        if isinstance(t, (int, float)):
            lane = str(key).partition("/")[0]
            out[lane] = round(out.get(lane, 0.0) + float(t), 3)
    return out


def run_block(static, cells, started_wall, previous=None, now=None):
    """The record's `run` object at this write: the static facts, the first
    attempt's start, now as the end, every attempt's wall seconds and the
    per-lane seconds of the cells. `previous` is the `run` of a resumed record."""
    now = time.time() if now is None else now
    prev = previous if isinstance(previous, dict) else {}
    first = prev.get("started_utc") or time.strftime(RUN_STAMP, time.gmtime(started_wall))
    carried = prev.get("seconds_total") if isinstance(prev.get("seconds_total"), (int, float)) else 0.0
    return dict(static, started_utc=first, finished_utc=time.strftime(RUN_STAMP, time.gmtime(now)),
                seconds_total=round(carried + max(0.0, now - started_wall), 3),
                attempts=int(prev.get("attempts") or 0) + 1, seconds_per_lane=seconds_per_lane(cells))


def merged_run_block(runs, cells):
    """One `run` object for a --merge: the first part's facts, the earliest start,
    the latest end, the parts' summed seconds (they may have run side by side)."""
    runs = [r for r in runs if isinstance(r, dict)]
    if not runs:
        return None
    starts = [r["started_utc"] for r in runs if r.get("started_utc")]
    ends = [r["finished_utc"] for r in runs if r.get("finished_utc")]
    return dict(runs[0], started_utc=min(starts) if starts else None, finished_utc=max(ends) if ends else None,
                seconds_total=round(sum(float(r.get("seconds_total") or 0.0) for r in runs), 3),
                attempts=sum(int(r.get("attempts") or 1) for r in runs), parts=len(runs),
                seconds_per_lane=seconds_per_lane(cells))


#: the run_* provenance.txt keys, in the order written
RUN_PROVENANCE_KEYS = ("run_device", "run_device_count", "run_driver", "run_mojo", "run_python",
                       "run_started_utc", "run_finished_utc", "run_seconds_total", "run_seconds_per_lane",
                       "run_wheels", "run_box", "run_host", "run_unavailable")


def _flat(d):
    return ",".join(f"{k}={'null' if v is None else v}" for k, v in sorted((d or {}).items()))


def run_provenance_lines(record):
    """The `run_*` lines of provenance.txt for a record (one `key=value` each;
    null for an unavailable fact, its reason in run_unavailable)."""
    run = record.get("run") if isinstance(record, dict) else None
    if not isinstance(run, dict):
        return ["run_facts=absent (a record from a harness before the run block)"]
    dev, box = run.get("device") or {}, run.get("box") or {}
    null = lambda v: "null" if v is None or v == "" else str(v)
    wheels = run.get("wheels")
    values = dict(
        run_device=null(dev.get("model")), run_device_count=f"{null(dev.get('count_used'))} {dev.get('unit') or ''}".strip(),
        run_driver=_flat(run.get("driver")) or "null", run_mojo=null(run.get("mojo")),
        run_python=null((run.get("python") or {}).get("version")),
        run_started_utc=null(run.get("started_utc")), run_finished_utc=null(run.get("finished_utc")),
        run_seconds_total=null(run.get("seconds_total")),
        run_seconds_per_lane=",".join(f"{k}:{v}" for k, v in sorted((run.get("seconds_per_lane") or {}).items())) or "null",
        run_wheels=",".join(f"{w.get('name')}:{w.get('sha256')}:{null(w.get('version'))}" for w in wheels)
        if isinstance(wheels, list) and wheels else "null",
        run_box=f"{null(box.get('provider'))}:{null(box.get('id'))}",
        run_host="%s %s" % ((run.get("host") or {}).get("kernel") or "null",
                            (run.get("host") or {}).get("hostname_sha256") or "null"),
        run_unavailable="; ".join(f"{k}: {v}" for k, v in sorted((run.get("unavailable") or {}).items())) or "none")
    return [f"{k}={values[k]}".replace("\n", " ") for k in RUN_PROVENANCE_KEYS]


def parse_provenance(text):
    """{key: value} of a provenance.txt (first `=` splits; later lines win)."""
    out = {}
    for line in str(text).splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip():
            out[key.strip()] = value
    return out


def slug(text):
    """`Apple M4` -> `apple-m4`, `Intel(R) Xeon(R) Platinum 8272CL CPU @ 2.60GHz`
    -> `intel-r-xeon-r-platinum-8272cl-cpu-2.60ghz`."""
    s = re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-.")
    return re.sub(r"-{2,}", "-", s)


def check_vendor_label(label):
    """Refuse a label that is not a box: the regex, the placeholders, and any
    unexpanded `$` or `{`."""
    bad = (not label or not VENDOR_LABEL.match(label) or label in PLACEHOLDER_LABELS
           or "$" in label or "{" in label)
    if bad:
        raise SystemExit(
            f"REFUSING: --vendor {label!r} is not a box label. It must match "
            "^[a-z0-9][a-z0-9_.-]*$ and must not be a placeholder "
            f"({', '.join(sorted(PLACEHOLDER_LABELS))}). Name the box: apple-m4, "
            "nvidia-h100-sm_90a, amd-mi325x-gfx942, cpu-<cpu model slug>. The "
            "2026-09-13 NVIDIA column recorded \"box-arch\" from an unexpanded env "
            "default in the leg body; this refusal is what stops the next one."
        )
    return label


def default_vendor_label(ml, side=None, code_format=None, device_model=None):
    """`cpu-<cpu model slug>` for the CPU side (on any install), derived from
    the machine. A CUDA PTX column names its GPU and the selected sm80 set."""
    if (side or ("cpu" if ml.vendor() == "cpu" else "gpu")) == "cpu":
        model = cpu_model()
        if not model:
            raise SystemExit(
                "REFUSING: on the CPU side --vendor defaults to cpu-<cpu "
                "model slug> and this machine's CPU model could not be read; "
                "pass --vendor cpu-<model> explicitly"
            )
        return "cpu-" + slug(model)
    if code_format == "ptx":
        if not device_model:
            raise SystemExit("REFUSING: could not read the PTX GPU model; pass --vendor nvidia-ptx-<gpu>-sm80")
        model = slug(device_model).removeprefix("nvidia-")
        return f"nvidia-ptx-{model}-sm80"
    return platform.machine().lower()


def commit_witness():
    """(commit, source). MOJOLEARN_COMMIT wins; else `git rev-parse HEAD` of
    the checkout this tool lives in; else a COMMIT or commit.txt witness at
    its root (what a leg archive carries). Refuses an empty or malformed
    value: a column with no commit cannot be tied to the source it ran."""
    candidates = [("MOJOLEARN_COMMIT", os.environ.get("MOJOLEARN_COMMIT", "").strip())]
    # The first non-empty candidate wins, so `git` runs only when MOJOLEARN_COMMIT is unset (lane verify-speed-1,
    # 2026-11-30: one subprocess per side of every lane process, its answer never read when the launcher set it).
    git = ""
    if not candidates[0][1]:
        try:
            git = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            git = ""
    candidates.append(("git rev-parse HEAD", git))
    for name in ("COMMIT", "commit.txt"):
        p = os.path.join(ROOT, name)
        if os.path.exists(p):
            with open(p) as fh:
                text = fh.read().strip()
            candidates.append((name, text.split()[0] if text else ""))
    for source, value in candidates:
        if not value:
            continue
        if not COMMIT_HASH.match(value):
            raise SystemExit(f"REFUSING: commit {value!r} from {source} is not a git hash")
        return value, source
    raise SystemExit(
        "REFUSING: no commit witness. Set MOJOLEARN_COMMIT, run from a git "
        "checkout, or place a COMMIT or commit.txt file at the repository root. "
        "A JSON with an empty commit is not written."
    )


def host_record(ml):
    """The `host` object of a CPU column: the machine, the host bindings
    built, the bytes of each, and what each LOADED one reads back (its
    kernel-matrix column, the column the accelerator predicates detected,
    its sabotage flag), all from the public `runtime_report()`. Called after
    the lanes ran: a family a lane used is loaded, and one no lane used is
    recorded `loaded: False` with its file bytes (it computed nothing in the
    record). A family whose load refused is attributed by its cells' own
    refusal."""
    from mojolearn import host_surface
    report = ml.runtime_report()
    rows = report["bindings"]
    families = {}
    # .get: the CPU side of a GPU installation records this object too
    # (2026-11-24, --side cpu); its report may carry no host family list.
    for basename in report.get("host_families_built") or ():
        # The file's bytes (2026-09-15, lane/cpu-training-gate-budget). The
        # host bindings load by path, so `package.bindings` (the loaded
        # `mojolearn._mojolearn*` modules) never lists them, and a CPU column
        # was tied to no binding bytes at all; `--merge` reads these digests
        # to refuse parts that ran different builds.
        # Streamed and memoized (lane verify-speed-1, 2026-11-30): the 123 host families of a GPU install load from
        # 45 merged files (1,166 MB read whole into memory, family by family, against 379 MB of distinct bytes, in
        # every CPU side of the L40S smoke of 79542eaaa0); `_file_sha256` reads each distinct file once per process.
        # Same digest, same size.
        digest = {}
        try:
            path = (report.get("host_paths") or {})[basename]
            digest = dict(sha256=_file_sha256(path), size=os.path.getsize(path))
        except (OSError, TypeError) as exc:
            digest = dict(sha256_error=f"{type(exc).__name__}: {exc}"[:200])
        row = rows.get("mojolearn._host." + basename)
        if row is None or not row.get("loaded"):
            fam = dict(loaded=False, **digest)
        elif row.get("column") is None:
            fam = dict(error="the loaded binding reads back no column", **digest)
        else:
            fam = dict(column=row["column"], **digest)
            if row.get("detected_column") is not None:
                fam["detected_column"] = row["detected_column"]
            if row.get("sabotage") is not None:
                fam["sabotage"] = bool(row["sabotage"])
        families[basename] = fam
    # The column of the families that ran (loaded); "none-loaded" when no
    # host family loaded, which the CPU gate refuses as it refused "none-built".
    columns = sorted(set(f.get("column", "unreadable") for f in families.values() if f.get("loaded", True)))
    return dict(
        cpu_model=cpu_model(), arch=platform.machine(),
        target_cpu=os.environ.get("MOJOLEARN_TARGET_CPU", "unrecorded"),
        mojo_version=os.environ.get("MOJOLEARN_MOJO_VERSION", "unrecorded"),
        python=platform.python_version(),
        column=(columns[0] if len(columns) == 1 else ("none-loaded" if not columns else "MIXED:" + ",".join(columns))),
        routed=dict(host_surface.routed_modules()),
        # The manifest the routing table and the gate lists are read from
        # (the host surface manifest lane, 2026-09-14), and every binding it
        # declares, so a family that is declared but absent from `families`
        # reads as NOT BUILT on this box rather than as a bug.
        surface=host_surface.SOURCE,
        declared=host_surface.bindings(),
        covered_lanes=host_surface.covered_lanes(),
        families=families,
    )


def _h(*arrays):
    """sha256 over dtype, shape and bytes of each array. REFUSES an object
    array: `np.asarray` of a dict, a list of unequal arrays or any Python
    object makes dtype=object, whose bytes are ADDRESSES, and the cell then
    reads MOVED on every box for no arithmetic reason (byte-lm-resident,
    2026-09-14, nine fixtures on two GPUs). A lane must hand this the
    arrays themselves."""
    m = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        if a.dtype == object or a.dtype.kind in "OUSV":
            raise TypeError(f"identity_break._h: refusing dtype={a.dtype} (an object or text array "
                            "hashes addresses or encodings, not numbers); pass the numeric arrays")
        m.update(str(a.dtype).encode())
        m.update(str(a.shape).encode())
        m.update(a.tobytes())
    return m.hexdigest()[:16]


def _train_hash(parts):
    """The train column's cell hash of one fit: `_h` over the lane's parts
    dict spelled `key=value`, sorted by key, joined by `|`. The run loop and
    `python -m mojolearn verify --all` (python/mojolearn/_verify_all.py, which
    imports this module) both call this, so the shipped verifier cannot hash
    a cell differently from the record."""
    return _h(np.frombuffer("|".join(f"{k}={v}" for k, v in sorted(parts.items())).encode(), dtype=np.uint8))


def _hfile(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


# ---------------------------------------------------------------- fixtures
# Small on purpose: the Mac side of this runs under the no-heavy-local-compute
# rule and the point is the ARITHMETIC PATH, which n=20000 already exercises
# multi-block. Sizes are fixed so a hash means the same thing on every box.

N, D = 20000, 16

#: AUDIT ONLY. MOJOLEARN_IDENTITY_N scales the fixture row count (for example to
#: push the par-* lanes' device-to-device buffers above 1 MiB). A column run
#: with it records `package.fixture_n`, hashes a DIFFERENT fixture, and must
#: never be diffed against a record at the default; `--diff` refuses a mix.
FIXTURE_N_ENV = "MOJOLEARN_IDENTITY_N"
if os.environ.get(FIXTURE_N_ENV, "").strip():
    N = int(os.environ[FIXTURE_N_ENV])
    if N < 8192:
        raise SystemExit(f"{FIXTURE_N_ENV}={N}: the lanes slice up to 8192 fixture rows")

#: the seed of the held-out draw; the training draw is seed 0
HELDOUT_SEED = 1

#: the forecasters' held-out axis is time: steps beyond the fitted series
#: in the infer column, equal to the fitted length (the two lanes fit 512
#: observations per series), as the held-out row counts mirror the
#: training row counts elsewhere. The train column keeps its 24 steps.
FORECAST_HORIZON = 512


def _hashed_uniform(n, d, seed):
    """Values from sha256 of the index, so no RNG-family assumption and no
    repeated structure; per-cell distinct with overwhelming probability."""
    out = np.empty(n * d, dtype=np.float32)
    ctr = np.arange(n * d, dtype=np.uint64)
    # vectorised: hash 8-byte blocks in chunks
    raw = ctr.tobytes()
    dig = hashlib.sha256(raw + str(seed).encode()).digest()
    # expand deterministically with a counter-mode stream
    stream = bytearray()
    blk = 0
    while len(stream) < n * d * 4:
        stream += hashlib.sha256(dig + blk.to_bytes(8, "little")).digest()
        blk += 1
    u32 = np.frombuffer(bytes(stream[: n * d * 4]), dtype=np.uint32)
    out[:] = (u32.astype(np.float64) / 2**32).astype(np.float32)
    return out.reshape(n, d)


def fixture(kind, n=N, d=D, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "base":
        X = rng.standard_normal((n, d)).astype(np.float32)
    elif kind == "ties":
        X = rng.integers(0, 6, size=(n, d)).astype(np.float32)
    elif kind == "hashed":
        X = (_hashed_uniform(n, d, seed) * 4.0 - 2.0).astype(np.float32)
    elif kind == "wide":
        X = rng.standard_normal((n, d)).astype(np.float32)
        scale = np.logspace(-4, 4, d).astype(np.float32)
        X = (X * scale).astype(np.float32)
    elif kind == "denormal":
        X = rng.standard_normal((n, d)).astype(np.float32)
        # a quarter of the rows, three columns, pushed into the subnormal range
        X[: n // 4, :3] = (X[: n // 4, :3] * np.float32(1e-40)).astype(np.float32)
        assert np.any((X != 0) & (np.abs(X) < np.finfo(np.float32).tiny))
    elif kind == "denormal_ftz":
        # THE DIAGNOSTIC TWIN of `denormal`: the same bytes with every
        # subnormal replaced by a signed zero, which is what a flush-to-zero
        # backend sees. A vendor whose `denormal` cell equals another vendor's
        # `denormal_ftz` cell is flushing where the other is not.
        X, _, _ = fixture("denormal", n, d, seed)
        sub = (X != 0) & (np.abs(X) < np.finfo(np.float32).tiny)
        X = X.copy()
        X[sub] = np.copysign(np.float32(0.0), X[sub])
    elif kind == "dupes":
        X = rng.standard_normal((n, d)).astype(np.float32)
        X[n // 2:] = X[: n - n // 2]          # second half duplicates the first
        X[:, d - 2] = np.float32(3.5)         # a constant column
        X[:, d - 1] = np.float32(0.0)         # an all-zero column
    elif kind == "odd":
        n, d = 12345, 17
        X = rng.standard_normal((n, d)).astype(np.float32)
    elif kind == "negative":
        X = (-np.abs(rng.standard_normal((n, d))) - 2.0).astype(np.float32)
    else:
        raise ValueError(kind)
    return (X,) + labels_for(X, seed)


#: {kind: ((X, y_clf, y_reg), held-out X)} built once per process (`_fixture_once`); read only, handed out as copies
_FIXTURE_ONCE = {}


def _fixture_once(kind):
    """`(fixture(kind), heldout(kind))`, built on first use and kept for the process (the bytes depend only on the
    kind, N and D, fixed at import; the key holds the two builders too, so a replaced builder builds again). The
    caller copies before handing an array to a lane."""
    key = (kind, fixture, heldout, N, D)
    if key not in _FIXTURE_ONCE:
        _FIXTURE_ONCE[key] = (fixture(kind), heldout(kind))
    return _FIXTURE_ONCE[key]


def heldout(kind):
    """Rows the model never saw: the same fixture kind from HELDOUT_SEED, so
    it has the same shape, scale and pathology as the training draw (`odd`
    keeps its odd n and d) and no row in common with it. Only X is handed to
    the lanes; the held-out labels are not part of any column."""
    X, _, _ = fixture(kind, seed=HELDOUT_SEED)
    return X


def labels_for(X, seed=0):
    """The fixture targets for any X (shared with
    `checks/gbdt_sub_byte_identity_check.py`, so its integer-grid fixtures
    carry labels by the same rule, byte for byte)."""
    # targets: a signed rule on two columns, and a linear regression target
    # Labels come from columns 3 and 4, which NO fixture perturbs (denormal
    # rewrites columns 0-2), so `denormal` and `denormal_ftz` hand every lane
    # the same labels and their twin comparison is about the features alone.
    # Until 2026-08-29 this read columns 0 and 1 and the twins carried 2493
    # different labels, which made the classifier twins uncomparable.
    s01 = X[:, 3] + 0.5 * X[:, 4]
    y_clf = (s01 > np.median(s01)).astype(np.int32)
    w = np.random.default_rng(seed + 1).standard_normal(X.shape[1]).astype(np.float32)
    # FIXED-ORDER, ELEMENTWISE, NO BLAS. `X @ w` in float32 goes through the
    # host BLAS (Accelerate on the Mac, OpenBLAS on a Linux box) and the
    # accumulation order differs between them: measured 2026-08-29, 13876 of
    # 20000 targets differed on ONE Mac between `X @ w` and this loop, and
    # every regression lane read DIVERGENT Apple-vs-AMD for that reason alone.
    # A cross-vendor probe must hand every vendor the same bytes.
    y_reg = np.zeros(X.shape[0], dtype=np.float32)
    for j in range(X.shape[1]):
        y_reg = (y_reg + X[:, j] * w[j]).astype(np.float32)
    return y_clf, y_reg


FIXTURES = ["base", "ties", "hashed", "wide", "denormal", "denormal_ftz", "dupes", "odd", "negative"]

#: NOT HERE: the Torch and MAX adapters (adapters/, python/mojolearn/adapters/, the wheels'
#: _adapters/) are the SAME API in another format: front-ends over the kernels the Python API calls,
#: computing nothing of their own. They get NO identity lanes, NO verifier rows and NO sabotage arms
#: (Andrew, 2026-10-24; AGENTS.md "Framework adapters are the same API in another format"). Their
#: qualification is the installed-wheel smoke on each vendor (tools/adapter_wheel_smoke.py, run by
#: the release gate).
LANES = {}

#: LANES WHOSE INPUT CHANGED AFTER RECORDS WERE TAKEN (2026-09-15). A column
#: records these as `lane_revisions`; `diff` and the verify reference table
#: (python/mojolearn/_verify_reference.py) treat a column whose revision of a
#: lane is not this one as carrying NO cell for that lane, so its cells read
#: OWED to the next record rather than DIVERGENT against hashes of different
#: input. Bump a lane's revision when its fixture or vocabulary changes.
#:   tokenizer  synthetic-vocab-1: the GPT-2 table left the tree; the lane
#:              loads the synthetic vocabulary (python/mojolearn/
#:              _tokenizer_synthetic.py). Host integer code, so one hash per
#:              cell on every device class; the GPU columns are owed at the
#:              next release record.
#:   hdbscan, hdbscan-leaf  rows-4000-1 / rows-2000-1: the fixture row count
#:              came down from 6000 (2026-09-16, lane/identity-fixtures-light).
#:              6000 was inherited from the dbscan lane, not chosen. Measured
#:              across 6000/4000/3000/2000/1500/1000/750, the Boruvka round
#:              count these lanes HASH holds at 5 down to 4000 (excess-of-mass)
#:              and to 2000 (leaf), and falls to 4 below, so each lane sits at
#:              the smallest size that still reaches the fifth merge round.
#:              Every committed column hashed the 6000-row fit, so those cells
#:              read OWED to the next record rather than DIVERGENT.
#: THE 2026-09-16 SHRINK (lane/identity-fixtures-light). Eleven more lanes had
#: their fixture cut so a bitwise check stops costing a workload's time. Every
#: committed column hashed the OLD input, so each entry here makes those cells
#: read OWED to the next record instead of DIVERGENT against different bytes.
#: The cut is per lane and the arithmetic knobs (tree counts, depths, losses,
#: optimizer settings, seasonal period) are untouched; what came down is INPUT
#: SIZE and STEP COUNT.
#: AN ARITHMETIC CHANGE STALES A REFERENCE THE SAME WAY, and this dict is
#: where it has to be said (lane/umap-batch-fix, 2026-09-16). Every entry
#: above is an INPUT that moved. `umap` and `par-graph-umap` are the first
#: entries where the input is unchanged and the TRANSFORM moved: its sigma
#: floor, edge schedule, negative-sample counter and refinement epoch count
#: are per row now rather than per request, so every committed umap and
#: par-graph-umap cell hashes arithmetic this harness no longer performs. The
#: mechanism is the one that is needed either way, a column whose revision is
#: not this one carrying NO cell for the lane, so those cells read OWED to the
#: next record instead of DIVERGENT on a user's machine. `umap` also joins
#: host_surface.PUBLIC_PENDING_LANES as `stale reference` until that record.
LANE_REVISIONS = {
    # lane native-triage (2026-12-03): as_euler in SciPy's sequence order (was wrong for every sequence)
    "fn-astro-attitude": "native-triage-euler-order-1",
    # lane native-triage (2026-12-03): fixed_prefix scans each chunk from +0.0, then adds its offset
    "fn-causal-ipw": "native-triage-prefix-offset-1",
    "fn-causal-uplift": "native-triage-prefix-offset-1",
    # lane native-triage (2026-12-04): the Pade quotient is an LU solve of Q X = P (was inverse then product)
    "fn-pkpd-expm": "native-triage-pade-solve-1",
    "fn-pkpd-expm-multiply": "native-triage-pade-solve-1",
    "fn-pkpd-simulate-expm": "native-triage-pade-solve-1",
    # lane native-triage (2026-12-04): an in-the-money Black-Scholes price is its out-of-the-money twin plus the
    # forward intrinsic, the twin's tails through Cephes' erfc
    "fn-mcrisk-bs": "native-triage-itm-twin-1",
    "fn-mcrisk-iv": "native-triage-itm-twin-1",
    # lane native-triage (2026-12-04): the host column's RSF tree offsets are the builder's boundaries (were shifted)
    "fn-survx-rsf": "native-triage-rsf-offsets-1",
    # lane native-triage (2026-12-04): sc_ndtri is AS 241 (Acklam's form cancelled in float32)
    "fn-logistic-inference": "native-triage-ndtri-as241-1",
    # lane astro-precision (2026-12-03): geodetic -> local from angle differences, ENU -> geodetic corrected
    "fn-astro-frames": "astro-precision-local-differences-1",
    # lane untangle-loads-2 (2026-12-02): the class-weight cells (device and HostLogisticRegression)
    "logistic": "class-weight-cells-1",
    # lane nf-neural-ops (2026-12-01): the graph layers' spmm, degree and norm bodies shared with
    # mojolearn.neuralops (NON_SIZE_REVISIONS)
    "x-cnn-gcn": "nf-neural-ops-shared-graph-body-1",
    "x-cnn-sage": "nf-neural-ops-shared-graph-body-1",
    "x-cnn-gnn-options": "nf-neural-ops-shared-graph-body-1",
    "x-cnn-gnn-disabled-options": "nf-neural-ops-shared-graph-body-1",
    "linalg-eigh": "fixed-order-gram-1",
    "x-metrics-regression": "metrics-undefined-weighted-score-1",
    "trees-dart-options": "tree-shap-zero-cover-path-1",
    "trees-shap-tree": "tree-shap-zero-cover-path-1",

    "x-glm-poisson": "portable-positive-target-exp-1",
    "x-glm-gamma": "portable-positive-target-exp-1",
    "x-glm-tweedie": "portable-positive-target-exp-1",
    "x-glm-poisson-sw": "portable-positive-target-exp-1",

    "tokenizer": "arms-all-api-4-20261201-1",  # lane arms-all-api-4 (NON_SIZE_REVISIONS)
    # rows: these lanes fitted the full 20,000 x 16 fixture
    "gbdt-parametric-losses": "rows-1500-r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance; was rows-1500-verify-light-20261128-2
    # NaN moved onto the columns the fitted trees split on; until 2026-09-16
    # (lane/dead-arms) the two nan_mode arms hashed the SAME bytes at every size
    "gbdt-nan-modes": "rows-1500-nan-in-split-columns-2",
    "gbdt-lossguide-newtoncosine": "rows-1500-r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance; was rows-1500-verify-light-20261128-2
    "gbdt-pair-logit": "rows-1500-1",
    # rows: O(n^2) neighbourhood work
    "hdbscan": "rows-4000-1",
    "hdbscan-leaf": "rows-2000-1",
    "spectral": "rows-512-r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS); was rows-512-1
    # observations: 128 still carries many periods of the seasonal 12.
    # -2 (2026-09-22, feat/holtwinters-estimated-init-sep22): ARITHMETIC, not
    # input. ExponentialSmoothing's default became initialization_method=
    # "estimated" (holtwinters/impl/internal/hw_estimate.mojo), so every
    # committed cell of the four Holt-Winters lanes hashes the heuristic fit
    # this harness no longer runs by default; they read OWED to the next record.
    "holtwinters": "obs-128-estimated-init-2",
    "holtwinters-multiplicative": "estimated-init-1",
    # training steps: 3 AdamW steps -> 1, and two of those cuts REVERSED
    # 2026-09-16 (lane/shrink-floors) because the one-step cell could no longer
    # FAIL: byte-lm back to 2 steps, samba-untied-dropout-accum back to 3. Each
    # reversal moves those lanes' bytes again, so their committed cells read
    # OWED to the next record rather than DIVERGENT. That costs nothing today:
    # release/0.8.7 already requires all four record columns to be retaken, and
    # deferring it would cost a whole re-record later. The reason each number is
    # where it is now lives on the lane, in @floor(...), not in a document.
    # lane diverge-state-1 (2026-12-01): a CPU trainer's step leaves the momentum flags as they were (Adam/AdamW,
    # training/byte_lm_host_session.mojo), as every GPU step does, so the saved checkpoint (the model part) changes on
    # the CPU column. The key keeps its size, `steps-2`, so the @floor(steps=...) on the lane stays required
    # (tools/fixture_floors.py rule 1; a non-size key let the floor be deleted unseen, L40S smoke of round 15).
    "byte-lm": "steps-2-diverge-state-20261201-1",
    # lane diverge-state-1 (2026-12-01): scVI library statistics (NON_SIZE_REVISIONS)
    "nn-tr-byte-lm": "arms-all-api-4-20261201-1",  # lane arms-all-api-4 (NON_SIZE_REVISIONS)
    "neural-scvi": "diverge-state-20261201-1",
    # ARITHMETIC, not input (2026-09-27, lane/bytelm-div). 06073dba5 (0.8.14)
    # moved LanguageModelHostTrainer's default weight_decay 0.0 -> 0.01 to
    # match the GPU trainer; this lane runs the default, so every cell
    # recorded before it hashes a step the library no longer takes by default.
    "byte-lm-host-train": "weight-decay-default-0.01-1",
    "byte-lm-resident": "diverge-state-20261201-1",  # lane diverge-state-1 (NON_SIZE_REVISIONS)
    # sequence length: the (2, 16, 32) slab -> (2, 8, 32)
    # dt_limit (0.01, 0.1) -> (0.5, 0.9): every dt this lane makes was ABOVE
    # the old upper bound, so S9 returned `hi` for every value, the lower
    # bound was inert and a clamp pinned to a constant read IDENTICAL
    # (2026-09-16, lane/dead-arms). The LENGTH did not move; 8 is still 8.
    "mamba2-dtlimit": "seqlen-8-verify-light-20261128-2",
    # THE NORMS THAT WERE BITWISE EQUAL (2026-09-16, lane/dead-arms). Two
    # same-shape RMSNorm weights initialised to ones are the same tensor, so
    # exchanging them was the identity function, and these lanes never train,
    # so no step could separate them. `_block_weights(near_one=...)` gives
    # each its own elementwise vector within an eighth of unity.
    # mamba3 also hashes a two-chunk backward (`backward_two_chunks`, 80 tokens;
    # 2026-11-23, lane sab-host-missed-nrl): its older cells carry no such part.
    "mamba3": "norms-near-one-two-chunk-backward-2",
    "transformer": "norms-near-one-1",
    "transformer-window": "verify-light-20261128-2",
    # arithmetic, not input: UMAP.transform is row separable now
    "tsvd": "explained-variance-train-contract-1",
    "umap": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS); was save-option-extras-contract-2
    # arithmetic, not input (2026-09-26, lane/gmm-degenerate-data): the
    # init_params='kmeans' start is the classic greedy k-means++ now, not
    # k-means|| (mixture/estimator.mojo, DEVIATION 3133), so every committed
    # cell of these three hashes a start this harness no longer runs. They
    # read OWED to the next record. The random-init lanes did not move.
    "gmm": "classic-kmeanspp-init-1",
    "gmm-sample": "classic-kmeanspp-init-1",
    # THE 2026-11-05 SHRINK (lane/slow-verification-lanes, Andrew: "fixtures
    # should be small"): correctness checks, not measurements. Each lane keeps
    # its branches, arms, parts and fixture kinds; rows, observations,
    # iterations, tree counts and eigh widths came down. Every committed
    # column hashed the old input, so these cells read OWED to the next record.
    "x-prep-da-solvers": "rows-4500-1",
    "x-prep-nb-weights": "rows-4500-1",
    "x-prep-rfe": "rows-4500-1",
    "x-prep-score-edges": "rows-4500-1",
    "x-prep-priors": "rows-4500-1",
    "x-cluster-hdbscan-epsilon": "rows-1000-1",
    "sequence-ets": "obs-48-1",
    "x-metrics-permutation-test-score": "perms-4-20261105-1",
    "x-decomp-eigh-wide-linalg": "light-fixture-20261105-1",
    "x-decomp-eigh-wide-fastica": "verify-light-20261128-2",
    "x-decomp-eigh-wide-rotation": "verify-light-20261128-2",
    "x-decomp-eigh-wide-factor-analysis": "verify-light-20261128-2",
    "x-decomp-eigh-wide-mincovdet": "verify-light-20261128-2",
    # lane verify-strength-1, 2026-11-28: one more hashed part from the same fit (NON_SIZE_REVISIONS)
    "m-robust-cov-methods": "verify-strength-20261128-1",
    "x-sgd-clf-w": "verify-strength-20261128-1",
    "x-sgd-reg-sw": "verify-strength-20261128-1",
    # lane umap-optin-1, 2026-11-28: two more hashed parts (`mc`, `dsc`) on `base`, `denormal` and `denormal_ftz`
    "x-decomp-umap-options": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS); was umap-optin-20261128-1
    "x-decomp-manifold": "verify-light-20261128-2",
    "x-decomp-factor-analysis": "verify-light-20261128-2",
    "trees-calibrated": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS); was light-fixture-20261105-1
    "trees-stacking-clf": "lacking-fold-20261124-1",
    "trees-voting-clf": "light-fixture-20261105-1",
    "gbdt-symmetric": "light-fixture-20261105-1",
    "gbdt-symmetric-eval": "noisy-eval-labels-20261108-1",
    "gbdt-class-weights": "light-fixture-20261105-1",
    "gbdt-multiclass-offgrid": "r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance (NON_SIZE_REVISIONS); was light-fixture-20261105-1
    "gbdt-ordered": "light-fixture-20261105-1",
    "gbdt-ordered-bayesian-noise": "light-fixture-20261105-1",
    "gbdt-binary-columns": "fixtures-light-20261129-2",
    "gbdt-catboost-defaults": "light-fixture-20261105-1",
    "gbdt-stochastic-arms": "light-fixture-20261105-1",
    "gbdt-multiclass": "light-fixture-20261105-1",
    "gbdt-onevsall": "r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance (NON_SIZE_REVISIONS); was light-fixture-20261105-1
    "gbdt-multiclass-defaults": "light-fixture-20261105-1",
    "gbdt-pointwise-l2-bayesian-eval": "light-fixture-20261105-1",
    "gbdt-adapter-clf": "light-fixture-20261105-1",
    "gbdt-yeti-rank": "light-fixture-20261105-1",
    "kmeans-random": "rows-8192-1",
    "kmeans-sqrt": "rows-8192-1",
    "dbscan-weighted": "rows-2000-1",
    "arima-seasonal-c": "obs-128-1",
    "arima-exog-seasonal": "obs-128-1",
    "saved-model-host-infer": "rows-4096-1",
    "rf-reg-gamma-ig": "rows-2048-1",
    "bootstrap": "light-fixture-20261105-1",
    # 2026-11-26, lane/slow-lanes-1: the fitting generic trees lanes fit every class at the ensemble bound
    # (generic.py `_generic_ENSEMBLE_BOUND`, checks_generic.py `_checks_generic_ENSEMBLE_BOUND`), not its default size
    # 2026-11-28, lane/verify-speed-2: 3 members (was 8), and the linear, decomp and neighbors groups' fitting lanes
    # bound an int max_iter / n_iter above 8 to 8 and an int n_init above 2 to 2 (generic.py `_generic_BOUNDS`,
    # checks_generic.py `_checks_generic_BOUNDS`)
    "generic-attrs-trees": "vsplit-f-walk-20261201-1",  # lane post090-vsplit-F (NON_SIZE_REVISIONS); before: integrate-20261201-3
    "generic-pickle-trees": "vsplit-f-walk-20261201-1",  # lane post090-vsplit-F (NON_SIZE_REVISIONS); before: pickle-explainers-20261201-1
    "generic-digest-trees": "vsplit-f-walk-20261201-1",  # lane post090-vsplit-F (NON_SIZE_REVISIONS); before: integrate-20261201-3
    "check-generic-trees": "vsplit-f-walk-20261201-1",  # lane post090-vsplit-F (NON_SIZE_REVISIONS); before: integrate-20261201-3
    "generic-attrs-linear": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-2
    "generic-pickle-linear": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "generic-digest-linear": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-2
    "check-generic-linear": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "generic-attrs-decomp": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "generic-pickle-decomp": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "generic-digest-decomp": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "check-generic-decomp": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "generic-attrs-neighbors": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "generic-pickle-neighbors": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "generic-digest-neighbors": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "check-generic-neighbors": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "ivf": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "ivf-euclidean": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "ivf-extend": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "ivf-filter": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "x-ann-ivf-pq": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "x-ann-ivf-sq": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "x-ann-filter": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "x-ann-ivf-rabitq": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    "x-ann-knn-graph-ivf": "r17-ivf-coarse-20261201-1",  # lane r17-ivf-coarse (NON_SIZE_REVISIONS)
    # 2026-11-28, lane/verify-speed-1: the GBDT gap and categorical lanes fit half the trees (`_GBDT_GAPS_TREES`,
    # `_GBDT_CAT_TREES`, `_GBDT_CTR_TABLES_TREES`); rows, depth, rate and options unchanged
    "gbdt-categorical-ctr-tables": "verify-light-20261128-2",
    "gbdt-cat-rmse": "fixtures-light-20261129-2",
    "gbdt-cat-bootstrap": "fixtures-light-20261129-2",
    "gbdt-cat-noise": "fixtures-light-20261129-2",
    "gbdt-cat-ordered": "fixtures-light-20261129-2",
    "gbdt-cat-rest": "fixtures-light-20261129-2",
    "gbdt-cat-nonsym": "r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance (NON_SIZE_REVISIONS); was fixtures-light-20261129-2
    "gbdt-weighted-symmetric": "verify-light-20261128-2",
    "gbdt-weighted-nonsym": "verify-light-20261128-2",
    "gbdt-weighted-rank": "fixtures-light-20261129-2",
    "gbdt-eval-gaps": "verify-light-20261128-2",
    "gbdt-weighted-rest": "verify-light-20261128-2",
    "gbdt-weighted-special": "fixtures-light-20261129-2",
    "gbdt-shape-gaps": "verify-light-20261128-2",
    "gbdt-rest-gaps": "verify-light-20261128-2",
    "gbdt-pointwise-arms": "verify-light-20261128-2",
    "gbdt-pointwise-rest": "verify-light-20261128-2",
    "gbdt-ordered-weights": "fixtures-light-20261129-2",
    "gbdt-nonsym-rest": "verify-light-20261128-2",
    "gbdt-symmetric-rest": "verify-light-20261128-2",
    "gbdt-multi-walk": "verify-light-20261128-2",
    "gbdt-pointwise-multiclass": "verify-light-20261128-2",
    "gbdt-simple-leaves": "verify-light-20261128-2",
    # 2026-11-28, lane/verify-light-1 (AGENTS.md "Verification has light fixtures"): option units dealt (`base` runs all, the other eight share them: lane verify-strength-1) over the
    # nine fixtures (`_spread`), serving parts dealt (`_DEALT_PARTS`), lighter fixtures; NON_SIZE_REVISIONS says what each changed
    "x-decomp-robust-cov": "fixtures-light-20261129-2",
    "x-decomp-pls": "verify-light-20261128-2",
    "x-decomp-fastica": "verify-light-20261128-2",
    "x-decomp-dict-learning": "verify-light-20261128-2",
    "x-decomp-pca-randomized": "verify-light-20261128-2",
    "generic-attrs-prep": "diverge-recipes-20261201-1",  # lane diverge-recipes-1 (NON_SIZE_REVISIONS)
    "generic-pickle-prep": "diverge-recipes-20261201-1",  # lane diverge-recipes-1 (NON_SIZE_REVISIONS)
    "generic-digest-prep": "verify-light-20261128-2",
    "check-generic-prep": "class-recipes-20261130-1",
    "generic-attrs-cluster": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "generic-pickle-cluster": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "generic-digest-cluster": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "check-generic-cluster": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: consolidate-20261202-1
    "generic-attrs-sequence": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: merge-neural-20261201-1
    "generic-pickle-sequence": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: merge-neural-20261201-1
    "generic-digest-sequence": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: merge-neural-20261201-1
    "check-generic-sequence": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: merge-neural-20261201-1
    "generic-attrs-other": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: merge-neural-20261201-1
    "generic-pickle-other": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: merge-neural-20261201-1
    "gbdt-yeti-rank-pointwise": "verify-light-20261128-2",
    "gbdt-rank-bootstrap": "fixtures-light-20261129-2",
    "gbdt-rank-leaves": "fixtures-light-20261129-2",
    "gbdt-rank-pointwise-arms": "fixtures-light-20261129-2",
    "gbdt-rank-pairs": "fixtures-light-20261129-2",
    "gbdt-adapter-score-weighted": "verify-light-20261128-2",
    "mamba1-int8w": "verify-light-20261128-2",
    "mamba2-bf16w": "verify-light-20261128-2",
    "transformer-bf16w": "verify-light-20261128-2",
    "x-ann-tsne-pca": "fixtures-light-20261129-2",
    "cross-val": "verify-light-20261128-2",
    "numeric-profile-parts": "verify-light-20261128-2",
    "x-metrics-search": "verify-light-20261128-2",
    "x-cluster-gmm-options": "verify-light-20261128-2",
    "x-cluster-bgmm-covtypes": "verify-light-20261128-2",
    "x-cluster-agglo-connectivity": "verify-light-20261128-2",
    "fn-msel-permutation-test-score": "verify-light-20261128-2",
    "x-logistic-cv-proba": "verify-light-20261128-2",
    "x-cluster-harmony": "fixtures-light-20261129-1",
    # arms-all-api-2 (2026-11-30) added the `state` part (cross_vendor.state_hash) to cross-vendor-fold, so its train
    # hash moved past the shipped table's cells (lane smoke3-lanes-tests: host_surface PUBLIC_PENDING_LANES "stale
    # reference" until the release record regenerates the table).
    "cross-vendor-fold": "state-hash-20261130-1",
    # arms-all-api-3 (2026-11-30): the class recipes (tools/identity_lanes/generic.py _generic_more_recipes) build the
    # classes of the params lanes that were n/a (optimizers, schedules, blocks, splitters, explainers), and psd-byte-lm
    # hashes cross_vendor.trainer_state_hash as one more part (NON_SIZE_REVISIONS)
    "generic-params-sequence": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: merge-neural-20261201-1
    "generic-params-trees": "vsplit-f-walk-20261201-1",  # lane post090-vsplit-F (NON_SIZE_REVISIONS); before: integrate-20261201-3
    "psd-byte-lm": "arms-all-api-4-20261201-1",  # lane arms-all-api-4 (NON_SIZE_REVISIONS)
    # laplace-scratch-2 (2026-12-01): Laplace is the directional passes (nlme/laplace_hd.mojo): the nlme lane's three
    # Laplace fits are Laplace fits again, with new bits on every column together (NON_SIZE_REVISIONS)
    "nlme": "passes-20261201-2",
    "nlme-saem": "passes-20261201-2",  # lane nlme-passes-1 (NON_SIZE_REVISIONS)
    "nlme-nmtran": "passes-20261201-2",  # lane nlme-passes-1 (NON_SIZE_REVISIONS)
    # diverge-survival-1 (2026-12-01): the NVIDIA / AMD float64 exp and log of the survival words round every product on its own (Cox), a
    # NaN that reaches an output is one word (weighted Kaplan-Meier bands, spatial_autocorr) (NON_SIZE_REVISIONS)
    "fn-survival-km": "diverge-survival-20261201-1",
    "x-neighbors-spatial-autocorr": "diverge-survival-20261201-1",
    # The neural sequence lanes' 2026-11-05 change is to the batchscale and
    # rlpair PROTOCOLS (SEQ_SCALE_WHOLE, SCALE_LONG_L, SCALE_PREFIXES,
    # RLPAIR_DECODE, RLPAIR_LEAVE_AFTER), not to their train input; those parts
    # carry their own protocol stamp (`_part_protocol`), so no revision here.
    # lane diverge-recipes-1 (2026-12-01): lanes that hashed the side or the host platform's maths (sides-diverge-1);
    # the other generic lanes it changed are re-stamped in place above. NON_SIZE_REVISIONS says what moved.
    "generic-params-cluster": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "generic-params-decomp": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "generic-params-linear": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "generic-params-neighbors": "untangle-lanes-20261202-1",  # lane untangle-lanes (NON_SIZE_REVISIONS); before: vsplit-f-walk-20261201-1
    "generic-params-prep": "diverge-recipes-20261201-1",
    "ops-layer-losses": "diverge-recipes-20261201-1",
    "ops-layer-ctc": "diverge-recipes-20261201-1",
    "ops-scatter-segment": "diverge-recipes-20261201-1",
    "fn-survival-metrics": "diverge-recipes-20261201-1",
    "fn-survival-cox": 'diverge-20261201-2',  # merged at integration (two lanes)
    "fn-stats-fdr": "gpu-owed-2-20261202-1",  # lane gpu-owed-2 (NON_SIZE_REVISIONS); before: gpu-owed-20261202-1
    "fn-signal-design": "gpu-owed-2-20261202-1",  # lane gpu-owed-2 (NON_SIZE_REVISIONS)
    # lane arms-all-api-4 (2026-12-01): lanes that now read a public attribute only a generic lane read before (the
    # other lanes it changed are re-stamped in place above). NON_SIZE_REVISIONS says what moved.
    "bpe-trainer": "arms-all-api-4-20261201-1",
    "holtwinters-methods": "arms-all-api-4-20261201-1",
    "m-gridsearch-methods": "arms-all-api-4-20261201-1",
    "public-randomized-search": "arms-all-api-4-20261201-1",
    # lane columns-diverge-1 (2026-12-01): recipes that refused on one fixture on every column of f2929bd12ddd
    # (NON_SIZE_REVISIONS says what moved)
    "gbdt-monotone": "r17-wave3-20261202-1",  # lanes r17-wave3, columns-diverge-1 (NON_SIZE_REVISIONS)
    "gbdt-interaction": "columns-diverge-20261201-1",
    "gbdt-reg-alpha": "columns-diverge-20261201-1",
    "gbdt-max-delta-step": "columns-diverge-20261201-1",
    "gbdt-scale-pos-weight": "r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance (NON_SIZE_REVISIONS); was columns-diverge-20261201-1
    "gbdt-depthwise": "r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance (NON_SIZE_REVISIONS)
    "gbdt-exact-mae": "r17-gbdt-importance-20261201-1",  # lane r17-gbdt-importance (NON_SIZE_REVISIONS)
    "x-neighbors-phenograph": "columns-diverge-20261201-1",
    # lane r17-session-cnn (2026-12-01): the public Session's CNN ops are ordered against the x_cnn queue; the CNN
    # classifier's probabilities and weights leave with the one NaN word (NON_SIZE_REVISIONS)
    "nn-pg-session-blocks": "r17-session-cnn-20261201-1",
    "x-cnn-trainer": "r17-session-cnn-20261201-1",
    "spectral-precomputed": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "spectral-embedding": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "spectral-fit-predict": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "fn-spectral-embedding": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "fn-refine": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "x-cluster-spectral-affinities": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "x-decomp-spectral-rbf": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "umap-fit-transform": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "umap-supplied-graph": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    "psd-graph-umap": "r17-lanczos-20261201-1",  # lane r17-diffmap-lanczos (NON_SIZE_REVISIONS)
    # lane light-fixtures, 2026-12-02: verify lanes on light fixtures (fixture rows down, every route kept)
    "trees-bagging-clf": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-bagging-reg": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-adaboost-clf": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-adaboost-reg": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-oob-cv-link": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "gbdt-border-types": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "gbdt-bfa-quantile": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "gbdt-ordered-rmse": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "psd-ordered-rmse": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-bagging-clf-score": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-bagging-reg-score": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-adaboost-reg-score": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-calibrated-score": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    "trees-adaboost-clf-methods": "light-fixtures-20261202-1",  # lane light-fixtures (NON_SIZE_REVISIONS)
    # lane bugfix-f, 2026-12-02: GaussianHMM fits at two hidden states in the generic recipes
    "generic-params-seqmc": "bugfix-f-20261202-1",  # lane bugfix-f (NON_SIZE_REVISIONS)
    "generic-attrs-seqmc": "bugfix-f-20261202-1",  # lane bugfix-f (NON_SIZE_REVISIONS)
    "generic-pickle-seqmc": "bugfix-f-20261202-1",  # lane bugfix-f (NON_SIZE_REVISIONS)
    "generic-digest-seqmc": "bugfix-f-20261202-1",  # lane bugfix-f (NON_SIZE_REVISIONS)
}


# Lanes whose model part must be numerical: a missing serializer must fail
# their model proof, not become an admitted no-save N/A. The five entries were
# par-* lanes.
# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch
REQUIRED_NUMERIC_PARTS = {}


# ------------------------------------------------------------- fixture floors
# THE SMALLEST A LANE'S FIXTURE MAY GET, declared ON the lane, with the reason
# attached, and enforced by `tools/fixture_floors.py` in the push gate.
#
# WHY THIS IS CODE. On 2026-09-16 an audit found two shrunken cells that can no
# longer FAIL. One of them, samba-untied-dropout-accum, had a floor WRITTEN
# DOWN before it was cut: a design note titled "LEFT BIG" said three steps is
# the floor because step 3 is the first that evaluates the cosine arm of the
# schedule. It was cut to one step anyway, a later scoping note carried forward
# only the ROWS half of that reasoning, and a third note then recorded as FACT
# that the third step was kept. Nobody lied. The reason and
# the number lived in a different file from the fixture, so a change never had
# to walk past them.
#
# HOW IT READS. Under `@lane(...)`, and above the body it constrains:
#
#     @lane("samba-untied-dropout-accum")
#     @floor(steps=(3, "why, ending in the measurement that set the number"))
#     def _(ml, X, yc, yr, Xh=None):
#         steps, rows = 3, 32          # the floored locals
#         ...
#         for k in range(steps): ...   # the site, which must READ them
#
# WHAT THE GATE REFUSES (tools/fixture_floors.py has the four rules and a
# --self-test that watches each one refuse a real mutation of this file):
#   * a floored local below its floor, printing the reason;
#   * a shrunk lane (one with a LANE_REVISIONS entry) that declares no floor
#     for a dimension the checker can find a site for, which is DERIVED from
#     LANE_REVISIONS rather than hand-listed;
#   * a site that stops reading the floored local, so the number cannot be
#     bypassed while the floor still looks satisfied;
#   * a reason too short to be a reason, or one citing no date, `docs/` path
#     or `lane/` name to trace it back to a measurement.
#
# A FLOOR IS NOT A CLAIM THAT THE NUMBER IS RIGHT. Only a measurement is, which
# is why every reason has to cite one. To move a floor, measure, then change it
# here, where the next person reads why it was where it was.

def floor(**dims):
    """Declare a fixture floor on the lane below. Each keyword is a dimension
    (`steps`, `rows`, `observations`, `batch`, `seqlen`) and a
    `(minimum, why)` pair, written out in full so the number and the reason
    cannot be separated.
    This records; `tools/fixture_floors.py` enforces, from the source, so the
    check needs no numpy and no bindings and runs in the cheapest gate."""
    def deco(fn):
        fn.fixture_floors = dict(getattr(fn, "fixture_floors", {}), **dims)
        return fn
    return deco


def lane_floors():
    """Every declared floor, derived from LANES at call time: lane -> dim ->
    (minimum, why). Never hand-listed."""
    return {name: dict(getattr(fn, "fixture_floors", {}))
            for name, fn in LANES.items() if getattr(fn, "fixture_floors", None)}


#: REVISIONS THAT ARE NOT A SIZE, and what they changed instead. LANE_REVISIONS
#: records every lane whose input moved, which is broader than "was shrunk". A
#: key that changed a SIZE says so in its first token (`rows-`, `obs-`,
#: `steps-`, `seqlen-`, `batch-`) and MUST carry a matching @floor; every other
#: key lands here with a sentence saying what moved. An entry whose key does
#: name a size is refused by name, so this cannot become a way of opting out.
NON_SIZE_REVISIONS = {
    "fn-astro-attitude": ("2026-12-03 (lane native-triage): quaternion_to_euler reverses an intrinsic sequence and "
                          "swaps its outer angle slots as SciPy does (the body reversed the extrinsic one and returned "
                          "other angles for all 24 sequences); part to-euler moves; fixture unchanged"),
    "fn-causal-ipw": ("2026-12-03 (lane native-triage): causal fixed_prefix scans each chunk from +0.0 and adds its "
                      "offset, so the prefix ends at the fixed fold's total; the Crump band's prefix sums move"),
    "fn-causal-uplift": ("2026-12-03 (lane native-triage): causal fixed_prefix scans each chunk from +0.0 and adds its "
                         "offset; the uplift and Qini curves' cumulative words move"),
    "fn-pkpd-expm": ("2026-12-04 (lane native-triage): pk_expm solves (V - U) X = V + U by LU (core/lu_inverse.mojo "
                     "lu_solve, SciPy's solve) instead of forming the inverse and multiplying; expm words move"),
    "fn-pkpd-expm-multiply": ("2026-12-04 (lane native-triage): the affine exponential's Pade quotient is an LU solve "
                              "(pk_expm); expm_multiply words move"),
    "fn-pkpd-simulate-expm": ("2026-12-04 (lane native-triage): the engine's interval propagators take pk_expm's LU "
                              "solve; simulated concentrations move"),
    "fn-mcrisk-bs": ("2026-12-04 (lane native-triage): bs_price_of prices an in-the-money option as its "
                     "out-of-the-money twin plus cp (S e^-qt - K e^-rt), the twin's normal tails by erfc "
                     "(mcrisk/arith.mojo mc_ncdf_lower); in-the-money prices move"),
    "fn-mcrisk-iv": ("2026-12-04 (lane native-triage): the implied-volatility iteration reads the in-the-money twin "
                     "price; in-the-money implied volatilities move"),
    "fn-survx-rsf": ("2026-12-04 (lane native-triage): the host column's fit writes RfHostForest.offsets word for word "
                     "(it read each tree's start as the previous tree's end, so offsets[n_trees] was not the node "
                     "count); host-column offsets and predictions move to the device column's"),
    "fn-logistic-inference": ("2026-12-04 (lane native-triage): the normal quantile of the intervals is AS 241 "
                              "(x_prep/scorecard.mojo sc_ndtri -> identical_ndtri; Acklam's central denominator "
                              "cancelled in float32, 9e-5 off at 0.975); conf_int words move"),
    "fn-astro-frames": ("2026-12-03 (lane astro-precision): geodetic2enu / geodetic2ned are formed from the angle and "
                        "height differences instead of subtracting two float32 ECEF words, and enu2geodetic / "
                        "ned2geodetic take one residual correction after Bowring (astro/geodesy.mojo to_local, "
                        "from_local); parts to_local and from_local move; fixture sizes unchanged"),
    "logistic": ("2026-12-02 (lane untangle-loads-2): adds the class-weight cells cw_coef, cw_proba (class_weight="
                 "'balanced') and host_cw_coef, host_cw_proba (HostLogisticRegression with a per-class dict, which "
                 "refused class weights before); the existing cells and fixture sizes unchanged"),
    "x-cnn-gcn": ("2026-12-01 (lane nf-neural-ops): the spmm, degree and norm bodies are shared with mojolearn.neuralops "
               "(neuralops/no_graph_fold.mojo, the GEMM contract's fold past 128 slots); fixture sizes unchanged"),
    "x-cnn-sage": ("2026-12-01 (lane nf-neural-ops): the spmm, degree and norm bodies are shared with mojolearn.neuralops "
               "(neuralops/no_graph_fold.mojo, the GEMM contract's fold past 128 slots); fixture sizes unchanged"),
    "x-cnn-gnn-options": ("2026-12-01 (lane nf-neural-ops): the spmm, degree and norm bodies are shared with mojolearn.neuralops "
               "(neuralops/no_graph_fold.mojo, the GEMM contract's fold past 128 slots); fixture sizes unchanged"),
    "x-cnn-gnn-disabled-options": ("2026-12-01 (lane nf-neural-ops): the spmm, degree and norm bodies are shared with mojolearn.neuralops "
               "(neuralops/no_graph_fold.mojo, the GEMM contract's fold past 128 slots); fixture sizes unchanged"),
    "fn-survival-km": "2026-12-01 (lane diverge-survival-1): a band where the weighted Greenwood sum is negative is "
                      "written as the one NaN word 0x7FF8000000000000 (survival/common.mojo `canon_nan`; x86-64 wrote "
                      "0xFFF8000000000000); fixture sizes unchanged",
    "x-neighbors-spatial-autocorr": "2026-12-01 (lane diverge-survival-1): every published NaN (the constant feature's "
                                    "0 / 0 statistic, variances and mean) is the one word 0x7FC00000 (x86-64 and "
                                    "NVIDIA wrote their own); fixture sizes unchanged",
    "nn-tr-byte-lm": "2026-12-01 (lane arms-all-api-4): new part schedule (step_ and data_schedule as sorted JSON); fixture sizes unchanged; ALSO 2026-12-01 (lane diverge-state-1): a CPU trainer's step leaves the momentum flags as they were "
                     "(training/byte_lm_host_session.mojo), so the state part changes on the CPU column; fixture "
                     "sizes unchanged",
    "neural-scvi": "2026-12-01 (lane diverge-state-1): the library statistics of a latent-library fit take scvi-tools' "
                   "masked log (an all-zero cell's log count is 0, autograd/scvi_model.mojo _masked_log), so fit2, "
                   "fit3_csr, ln_mean, dist and subset change on every column; fixture sizes unchanged",
    "nlme": "2026-12-01 (lane laplace-scratch-2): method='laplace' computes its objective and gradient by directional "
            "passes of eight-word numbers in place of the third-order jets; the fits nlme_laplace_, nlme_three_oral_ "
            "and nlme_combined1_ are Laplace fits (as before 2026-11-30) and their hashed parts change on every "
            "column together; the part nlme_laplace_refused is gone; fixture sizes unchanged. "
            "2026-12-01 (lane nlme-passes-1): FO, FOCE, FOCEI, the diagnostics, the EBV variances and the simulation "
            "compute by directional passes in place of the second-order jets, and the inner search ends with Newton "
            "polish steps: every hashed part of the lane changes on every column together; fixture sizes unchanged",
    "nlme-saem": "2026-12-01 (lane nlme-passes-1, Andrew: replace on size): every NLME method computes by directional passes on "
                 "eight-word numbers in place of the jets (nlme/hd.mojo, nlme/pk.mojo); the words of this lane change on "
                 "every column together; fixture sizes unchanged",
    "nlme-nmtran": "2026-12-01 (lane nlme-passes-1, Andrew: replace on size): every NLME method computes by directional passes on "
                 "eight-word numbers in place of the jets (nlme/hd.mojo, nlme/pk.mojo); the words of this lane change on "
                 "every column together; fixture sizes unchanged",
    "generic-params-sequence": "2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: the byte language model classes and the language_model door's classes in from the other lanes; fixture sizes unchanged; ALSO 2026-12-01 (lane covn-digest): LayerNorm, MoEBlock and the CNN layers have digest_ (fitted from construction) and generic recipes (generic.py `_generic_more_recipes`), so the sequence (lane, class) pairs that were n/a now run; CNNClassifier's digest_ also hashes its layers' architecture words (fitted_digest_door.mojo); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-merge-neural-1): the neural branch removed ParallelNeuralTrainer (door .parallel_training, this group under the door walk), so it leaves this lane's classes and the dealt classes move (`_spread`); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: GCNConv, SAGEConv, SCVI and the models.* classes in; the parts move with them; fixture sizes unchanged; ALSO " "2026-11-30 (lane arms-all-api-3): the class recipes build classes that were n/a:generic-fixture "
                               "(optimizers, schedules, blocks), whose parameter parts are now digested; 2026-12-01 (lane "
                               "smoke4-recipes-1): an Array parameter set to its own value compares equal by content, so "
                               "Embedding's part is digested; fixture sizes unchanged; 2026-12-01 (lane diverge-recipes-1): the side-naming parameter device (and a nested <name>__device) is digested by its name only, never its value; fixture sizes unchanged",
    "generic-params-trees": "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: CalibratedClassifierCV in; the parts move with them; fixture sizes unchanged; ALSO " "2026-12-01 (lane arms-all-api-4): ImportedTreeModel thresholds come from the fixture rows taken three times, so it is built; fixture sizes unchanged. ALSO 2026-12-01 (lane explainers-1): KernelExplainer, PermutationExplainer and TreeExplainer "
                            "built with device=None store device under its own name, so get_params answers (it raised "
                            "TypeError) and their parameter parts are digested; fixture sizes unchanged. Before that: "
                            "2026-11-30 (lane arms-all-api-3): the class recipes build classes that were n/a:generic-fixture "
                            "(the explainers, ImportedTreeModel, ExperimentalTwoLevelFeatureFreq), whose parameter parts "
                            "are now digested; fixture sizes unchanged; 2026-12-01 (lane diverge-recipes-1): the side-naming parameter device (and a nested <name>__device) is digested by its name only, never its value; fixture sizes unchanged",
    "psd-byte-lm": "2026-12-01 (lane arms-all-api-4): new part steps (step_ of the live, replica and restored trainers); fixture sizes unchanged; ALSO 2026-11-30 (lane arms-all-api-3): the lane hashes one more part, trainer_hash "
                   "(cross_vendor.trainer_state_hash of the trained trainer); fixture sizes and steps unchanged",
    "cross-vendor-fold": "2026-11-30 (lane smoke3-lanes-tests): the lane hashes one more state part "
                         "(cross_vendor.state_hash called without a device); fixture sizes unchanged",
    "linalg-eigh": "2026-10-12: Gram fixture uses explicit float32 products and ascending-row sums; BLAS and array-layout dependent input bytes removed, fixture dimensions unchanged",
    "x-metrics-regression": "2026-09-28: undefined variance-weighted scores return explicit NaN before zero-times-infinity; platform NaN sign removed at API arithmetic, fixture sizes unchanged",
    "trees-dart-options": "2026-09-28: arithmetic, not input: TreeSHAP skips unreachable zero-cover paths before zero-over-zero unwinding; old NaN output hashes are not valid references; fixture sizes unchanged",
    "trees-shap-tree": "2026-09-28: arithmetic, not input: TreeSHAP skips unreachable zero-cover paths before zero-over-zero unwinding; old NaN output hashes are not valid references; fixture sizes unchanged",

    "x-glm-poisson": "2026-09-28: derived target exp now uses repository portable arithmetic instead of platform NumPy SIMD exp; fixture sizes unchanged",
    "x-glm-gamma": "2026-09-28: derived target exp now uses repository portable arithmetic instead of platform NumPy SIMD exp; fixture sizes unchanged",
    "x-glm-tweedie": "2026-09-28: derived target exp now uses repository portable arithmetic instead of platform NumPy SIMD exp; fixture sizes unchanged",
    "x-glm-poisson-sw": "2026-09-28: derived target exp now uses repository portable arithmetic instead of platform NumPy SIMD exp; fixture sizes unchanged",

    "byte-lm-host-train": (
        "arithmetic, not input: 06073dba5 (0.8.14) moved LanguageModelHostTrainer's default "
        "weight_decay 0.0 -> 0.01 to match the GPU trainer (revision recorded 2026-09-27, "
        "lane/bytelm-div). The lane trains at the library default, so every cell moved while the "
        "fixture's batch, seqlen and steps did not"),
    "holtwinters-multiplicative": (
        "arithmetic, not input: ExponentialSmoothing's default became initialization_method="
        "'estimated' (2026-09-22, feat/holtwinters-estimated-init-sep22), which estimates the initial "
        "level, trend and seasons jointly with alpha/beta/gamma over all n points "
        "(holtwinters/impl/internal/hw_estimate.mojo). The lane still fits the same 512 observations; "
        "'heuristic' reproduces the old cells bit for bit"),
    "tokenizer": (
        "2026-12-01 (lane arms-all-api-4): new part facts (eot_token and vocabulary_source); fixture sizes unchanged; ALSO "
        "what changed is the VOCABULARY, not a size: the lane swapped the GPT-2 table for a 512-rank "
        "synthetic one (2026-09-16, lane/identity-fixtures-light), and a vocabulary is a constructor "
        "choice with no integer in the body to floor. The thing worth watching here is not a count but "
        "how thin the coverage is: the 2026-09-16 shrink-blindness audit measured "
        "4088 single-byte tokens and 4 two-byte tokens over the 4096 fixture bytes, so the BPE merge "
        "loop runs four times and the endoftext branch never matches"),
    "byte-lm-resident": (
        "2026-12-01, lane diverge-state-1: a CPU trainer's step leaves the momentum flags as they were "
        "(training/byte_lm_host_session.mojo), so the saved checkpoint (the model part) changes on the CPU column; "
        "fixture sizes unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the serving parts batchgrad, batchscale, ragged, stepfull and rlpair run on `base` and on one other fixture each (`_DEALT_PARTS`, FIXTURES[1..5]; lane verify-strength-1 added `base`) and read n/a:dealt on the other seven; the train input and the batch part unchanged; before that: "
        "what changed is the model SHAPE, one block at d_model 16 instead of two at 32 (2026-09-16, "
        "lane/neural-shape-shrink), which is a property of the trainer rather than a count in the "
        "fixture. The lane's claim survives it by construction: it asserts the resident export equals "
        "the stateless gradient BYTE FOR BYTE at whatever shape both are built at. Its step count is "
        "floored on the lane"),
    "tsvd": (
        "train contract, not input (2026-09-28): cb64532b6 added explained_variance_ and "
        "explained_variance_ratio_ to the train-parts digest without recording a revision. "
        "This revision repair changes no fixture or arithmetic; old two-part train records "
        "cannot qualify the new three-part contract"),
    "umap": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged; ALSO "
        "saved-model contract: b27e071d7 added the extras option array to the saved NPZ, "
        "changing its whole-file model digest. This revision repair changes no fixture or "
        "arithmetic and preserves the prior transform-row-separable contract. Previously: "
        "arithmetic, not input: UMAP.transform became row separable (2026-09-16, "
        "lane/umap-batch-determinism), so the cell moved without any fixture size moving. The lane "
        "still fits 1024 rows, exactly as it did before"),
    "mamba3": (
        "what changed is the norm WEIGHTS, not a size (2026-09-16, lane/dead-arms). `B_norm.weight` and "
        "`C_norm.weight` are the same shape and were both a vector of ones, so they were the SAME TENSOR "
        "and exchanging them on the way in was the identity function: the cell read 63de4bf6b9f8262a with "
        "and without the swap. This lane never trains, so no step count could separate them and no floor "
        "can hold this; they now come from `_block_weights(near_one=...)`"),
    "transformer": (
        "the same defect as `mamba3` (2026-09-16, lane/dead-arms): `input_layernorm.weight` and "
        "`post_attention_layernorm.weight` are the same shape and were both ones, so the swap was the "
        "identity function and the cell read 295d4e62d4c78b14 either way. Not a size, and this lane does "
        "not train"),
    "transformer-window": (
        "2026-11-28, lane/verify-light-1: the serving parts batchgrad, batchscale, ragged, stepfull and rlpair run on `base` and on one other fixture each (`_DEALT_PARTS`, FIXTURES[1..5]; lane verify-strength-1 added `base`) and read n/a:dealt on the other seven; the train input and the batch part unchanged; before that: "
        "the same pair as `transformer`, through the same helper (2026-09-16, lane/dead-arms); the cell "
        "read 49ffb2316f238e6d with and without the swap. The shrink audit did not name this lane, which "
        "is why the lane/dead-arms census was run over every sequence "
        "block rather than the two it listed. Not a size"),
    "gmm": (
        "arithmetic, not input: GaussianMixture's init_params='kmeans' start became the classic "
        "greedy k-means++ instead of k-means|| (2026-09-26, lane/gmm-degenerate-data, DEVIATION 3133 "
        "in mixture/estimator.mojo). The lane still fits the same 6000 x 4 rows"),
    # 2026-11-05 (lane/slow-verification-lanes): several dimensions moved at once, so no one size key.
    "x-metrics-permutation-test-score": (
        "x-metrics-permutation-test-score draws 4 permutations per call instead of 12 (2026-11-05, "
        "lane/slow-verification-lanes): every permutation is three Ridge fits; the plain and grouped "
        "counter-generator draws, the score and the p-value parts are unchanged."),
    "x-decomp-eigh-wide-linalg": (
        "2026-11-05 lane/slow-verification-lanes: the second eigh width moves from 128 to 65, which is the "
        "exact-multiple panel arm and the odd-n Jacobi pad arm; 72 is kept."),
    "x-decomp-eigh-wide-fastica": (
        "2026-11-28, lane/verify-light-1: d 72 only (was 72 and 65): one wide matrix reaches the whitening and decorrelation eighs; 65's arms are x-decomp-eigh-wide-linalg's; before that: "
        "2026-11-05 lane/slow-verification-lanes: the widths move from 72/128 to 72/65 and FastICA max_iter "
        "from 8 to 4; every iteration still runs the decorrelation eigh."),
    "x-decomp-eigh-wide-rotation": (
        "2026-11-28, lane/verify-strength-1: the input is `_decomp_rotation_coupled` (the simple-structure input with each column also carried, times 1/256, into the next), so the loadings are a dense rotation away from near-simple structure and the rotation takes real steps on non-diagonal matrices (on the simple input it was the identity up to rounding); varimax 64 on every cell and quartimax 64 dealt to `base` and one other fixture (no lane reached a wide quartimax); width 64, 16d rows and EM 2 unchanged; before that: "
        "2026-11-28, lane/verify-light-1: ONE varimax fit at n_components 64 (was varimax 72 and quartimax 65; 283.7 s a cell on the 0.9.0 Apple record) on simple-structure input (`_decomp_rotation_simple`: disjoint column supports in exact +x/-x pairs, so the unrotated loadings are the axes and the rotation stops after its second eigh), 16d rows, EM 2 (was 3); quartimax is x-decomp-factor-analysis's, 65's exact panel x-decomp-eigh-wide-linalg's; before that: "
        "2026-11-05 lane/slow-verification-lanes: quartimax n_components moves from 128 to 65, rows from 4d "
        "to 2d and EM max_iter from 5 to 3; varimax stays at 72."),
    "x-decomp-eigh-wide-factor-analysis": (
        "2026-11-28, lane/verify-light-1: d 72 only (was 72 and 65): one wide matrix reaches the n < d EM eigh; 65's arms are x-decomp-eigh-wide-linalg's; before that: "
        "2026-11-05 lane/slow-verification-lanes: the widths move from 72/128 to 72/65 with rows still "
        "width - 1, and EM max_iter from 10 to 4; 2026-11-28 lane/verify-speed-2: EM max_iter from 4 to 2 "
        "(each step the same d x d eigh, about 0.7 s on Metal)."),
    "x-decomp-eigh-wide-mincovdet": (
        "2026-11-28, lane/verify-strength-1: the singular fit at d 64 is kept on every cell; a second fit is dealt to `base` and one other fixture, 384 x 64 rows at support_fraction 72/384 on `_decomp_mcd_breaker` (hashed uniform rows, the last column a copy of the first except in one breaker row), on which the ten kept candidates start singular and each takes one wide full-rank C-step with a finite log determinant (no lane reached a wide non-singular C-step); before that: "
        "2026-11-28, lane/verify-light-1: ONE fit at d 64 (was 72 and 65; 267.5 s a cell on the 0.9.0 Apple record) whose last column repeats the first (`_decomp_mcd_singular`), so every candidate's log determinant is -inf, no C-step loop runs and the wide pinvh runs about a dozen times; the held-out probe at 64; before that: "
        "2026-11-05 lane/slow-verification-lanes: the MinCovDet widths move from 72/128 to 72/65; rows stay "
        "at 3d and every hashed part is kept."),
    "x-decomp-umap-options": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/umap-optin-1: two units appended, the spectral start on a disconnected neighbor graph (48 rows of the fixture in three groups of 16, a ninth column holding the group gap; n_neighbors 5, 4 epochs, 2 dimensions): `mc` fits init='multi_component', `dsc` the default start on the same rows; they take option slots 11 and 12 (`base`, and `denormal` / `denormal_ftz`), every earlier unit keeps its option, size, epoch count and dealt fixture; before that: "
        "2026-11-28, lane/verify-light-1: the n_components 5 fit runs on every cell, the eleven other option fits are dealt to `base` and one other fixture each (lane verify-strength-1) (`_spread`); every option, size and epoch count unchanged; before that: "
        "2026-11-05 lane/slow-verification-lanes: the rows move from 384 to 192 and the epochs from 8 to 4 "
        "(the array-init pre-fit from 4 to 2); every option arm is kept."),
    "x-decomp-manifold": (
        "2026-11-28, lane/verify-light-1: the first Isomap runs on every cell, the fourteen other manifold fits are dealt to `base` and one other fixture each (lane verify-strength-1) (`_spread`); every size, option and iteration count unchanged; before that: "
        "2026-11-05 lane/slow-verification-lanes: the MDS max_iter values are halved (40/30/25 to 20/15/12) "
        "and the shift-invert LLE moves from 300 to 240 rows, still above 200; 2026-11-28 lane/verify-speed-2: "
        "MDS max_iter again 20/15/12 to 8/6/6, n_init 2 and every Isomap and LLE fit unchanged."),
    "x-decomp-factor-analysis": (
        "2026-11-28, lane/verify-light-1: the main fit runs on every cell, the varimax, quartimax and fit_transform fits are dealt to `base` and one other fixture each (lane verify-strength-1) (`_Dealer`); sizes and iteration counts unchanged; before that: "
        "2026-11-28 lane/verify-speed-2: EM max_iter 60 to 16 (the main fit), 40 to 12 (varimax, quartimax) "
        "and 20 to 8 (fit_transform); rows, n_components, rotations and every hashed part unchanged."),
    "trees-calibrated": (
        "2026-12-02 (lane light-fixtures): both calibrators fit on the first 2113 rows (was 7001); the 7001 kept "
        "a 4096-row T05 small-node bound that left the tree builder on 2026-11-15; methods, cv=3 and ensemble arms "
        "unchanged; ALSO "
        "2026-11-05 lane/slow-verification-lanes: both calibrators fit on the first 7001 rows (was 20000) "
        "with depth-3 trees (was 4), batch protocol on 2001 held-out rows; methods, cv=3 and ensemble arms "
        "unchanged"),
    "trees-stacking-clf": (
        "2026-11-05 lane/slow-verification-lanes: fit on the first 7001 rows (was 20000), members depth 3 "
        "(was 4) and forest of 2 trees (was 3), batch protocol on 2001 held-out rows; folds, passthrough "
        "and final tree unchanged. 2026-11-24 lane w3f3-i: a `lacking` part added (a tree stacked over three "
        "stratified folds of 60 rows with one row of class 2, so one fold's training rows lack a class: THE "
        "UNIT CLASSES re-code), moved from trees-bagging-clf, whose batched bag never reached it"),
    "trees-voting-clf": (
        "2026-11-05 lane/slow-verification-lanes: fit on the first 5001 rows (was 20000), member depths "
        "4/4/3 (was 5/5/4), forest 2 trees (was 4), bagging 2 members (was 3), batch protocol on 2001 "
        "held-out rows; weights and soft voting unchanged"),
    "gbdt-symmetric": (
        "2026-11-05, lane/slow-verification-lanes: training rows 20000 -> 4000 and both fits' trees 20 -> 8; "
        "borders254 arm, Logloss, depth 6 and both parts kept"),
    "gbdt-symmetric-eval": (
        "2026-11-05, lane/slow-verification-lanes: training and eval rows 20000 -> 4000, m's trees 20 -> 8 "
        "to stay gbdt-symmetric's fit; the overfitting od/sh shape and both asserts unchanged. "
        "2026-11-08, lane/fix-gbdt-symmetric-eval-detector: od and sh score the held-out labels with "
        "every fifth label flipped (ties never fired and denormal never cut at 4000 rows); m, the rows "
        "and the tree counts unchanged"),
    "gbdt-class-weights": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 4000 and trees 20 -> 8 per policy; "
        "SymmetricTree, Depthwise, Lossguide and the off-grid class weight kept"),
    "gbdt-multiclass-offgrid": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 4000 and trees 20 -> 8; MultiClass with "
        "the off-grid class weights and l2 1 kept; ALSO "
        "2026-12-01 (lane r17-gbdt-importance): feature_importances_ bins the fit's rows with the fit's bit-pattern compare (gbdt/gbdt_importance.mojo gbdt_imp_bin_body -> exact_f32_gt), so Metal no longer flushes a subnormal value against a zero border; the saved model's importances on denormal change on the Apple column only (to the host words); fixture sizes unchanged"),
    "gbdt-ordered": (
        "2026-11-05, lane/slow-verification-lanes: training and eval rows 20000 -> 6000 (floored at 5000, "
        "the min_fold_size arm) and trees 20 -> 8 for both Ordered fits"),
    "gbdt-ordered-bayesian-noise": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 6000 (floored at 5000, the min_fold_size "
        "arm) and trees 20 -> 8; Bayesian bootstrap, noise and NewtonCosine twin kept"),
    "gbdt-binary-columns": (
        "2026-11-29, lane/fixtures-light-2: trees 4 -> 2 for the six fits; rows (floored at 5000) unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: trees 8 -> 4 for the six fits; rows (floored at 5000) unchanged; before that: "
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 6000 (floored at 5000) and trees 20 -> 8 "
        "for all six fits; batch part on the first 2048 held-out rows"),
    "gbdt-catboost-defaults": (
        "2026-11-05, lane/slow-verification-lanes: the two capped default fits go 20000 rows x 20 trees -> "
        "4000 x 8; the below-cap 2000-row 50-tree fit is unchanged"),
    "gbdt-stochastic-arms": (
        "2026-11-05, lane/slow-verification-lanes: rows stay 4000; trees 20 -> 6 per bootstrap/noise arm "
        "and 8 -> 4 per pointwise loss; every arm and loss kept"),
    "gbdt-multiclass": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 4000 and trees 20 -> 8; MultiClass with "
        "class weights [1, 2, 0.5] on three classes kept"),
    "gbdt-onevsall": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 4000 and trees 20 -> 8; "
        "MultiClassOneVsAll on the three-class centered target kept; ALSO "
        "2026-12-01 (lane r17-gbdt-importance): feature_importances_ bins the fit's rows with the fit's bit-pattern compare (gbdt/gbdt_importance.mojo gbdt_imp_bin_body -> exact_f32_gt), so Metal no longer flushes a subnormal value against a zero border; the saved model's importances on denormal change on the Apple column only (to the host words); fixture sizes unchanged"),
    "gbdt-multiclass-defaults": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 4000 and trees 20 -> 8 for both "
        "multiclass losses at their Bayesian/noise defaults"),
    "gbdt-pointwise-l2-bayesian-eval": (
        "2026-11-05, lane/slow-verification-lanes: training and eval rows 20000 -> 4000 and trees 20 -> 8; "
        "pointwise searcher, L2, Bayesian bootstrap, weights, od and best model kept"),
    "gbdt-adapter-clf": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 4000 and trees 20 -> 8; batch "
        "predict/predict_proba on the first 2048 held-out rows, decision_function 512 unchanged"),
    "gbdt-yeti-rank": (
        "2026-11-05, lane/slow-verification-lanes: rows 20000 -> 4000 and the main fit's trees 20 -> 8; "
        "the seeded 8-tree depth-4 fit and the RANK_QUERY_SIZES grouping kept"),
    "bootstrap": (
        "bootstrap moved from 4096 values x 2048 replicates (1024 for the sorted arms) to 1024 values x "
        "1024 replicates for every arm, in the lane body and its batch part, on 2026-11-05 "
        "(lane/slow-verification-lanes)."),
    "generic-attrs-trees": ("2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: CalibratedClassifierCV in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane arms-all-api-4): ImportedTreeModel's generated xgb model draws its thresholds from the fixture rows taken three times (192 rows), so it is built (it read n/a:generic-fixture, IndexError); the 64 answer rows unchanged; ALSO "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the trees group whose n_estimators is unset or above 3 fits at 3 (was 8 since 2026-11-26, lane/slow-lanes-1; GradientBoosting's unset 1000 and the forests' 100 -> 3): 3 members still fold a first, a middle and a last member through the same build, predict, vote and sum kernels; the 0.9.0 Apple record had check-generic-trees at 59.6 s and generic-attrs-trees at 19.9 s a cell (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"),
    "generic-pickle-trees": ("2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: CalibratedClassifierCV in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane pickle-explainers-1): a Kernel or PermutationExplainer built with device=\"cpu\" on a "
        "GPU install no longer keeps its run context (the connection dictionary) in `_method`, so its pickle and "
        "deepcopy copies are taken and answer as on the GPU side (they raised on the CPU side and the part read "
        "the raise); the CPU side's KernelExplainer and PermutationExplainer parts change; fixture sizes "
        "unchanged. Before that: "
        "2026-12-01 (lane arms-all-api-4): ImportedTreeModel thresholds come from the fixture rows taken three times, so it is built; fixture sizes unchanged. ALSO 2026-12-01, lane explainers-1: the explainers store device=None under its own name (get_params, so the "
        "clone, now answers), an explainer built with device= runs where it says (the route its door kept before "
        "storing device is dropped), and the device explainer's forest is back to the sequential engine's strict "
        "increasing-tree sum, its predict's (xtrees/agnostic.mojo agn_model_unit; diverge-state-1's grove fold "
        "reverted): KernelExplainer and PermutationExplainer over the small forest change on the GPU columns; "
        "fixture sizes unchanged. Before that: "
        "2026-12-01, lane diverge-state-1: the device explainer's forest folds its trees as the forest's predict "
        "does (xtrees/agnostic.mojo agn_model_unit), so KernelExplainer over the small forest changes on the GPU "
        "columns; fixture sizes unchanged. Before that: "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the trees group whose n_estimators is unset or above 3 fits at 3 (was 8 since 2026-11-26, lane/slow-lanes-1; GradientBoosting's unset 1000 and the forests' 100 -> 3): 3 members still fold a first, a middle and a last member through the same build, predict, vote and sum kernels; the 0.9.0 Apple record had check-generic-trees at 59.6 s and generic-attrs-trees at 19.9 s a cell (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-digest-trees": ("2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: CalibratedClassifierCV in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane arms-all-api-4): ImportedTreeModel thresholds come from the fixture rows taken three times, so it is built; fixture sizes unchanged. ALSO 2026-12-01, lane explainers-1: KernelExplainer, PermutationExplainer and TreeExplainer built with "
        "device=None now hold device (None) under its own name in their state; fixture sizes unchanged. Before that: "
        "2026-11-30, lane arms-all-api-3:classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the trees group whose n_estimators is unset or above 3 fits at 3 (was 8 since 2026-11-26, lane/slow-lanes-1; GradientBoosting's unset 1000 and the forests' 100 -> 3): 3 members still fold a first, a middle and a last member through the same build, predict, vote and sum kernels; the 0.9.0 Apple record had check-generic-trees at 59.6 s and generic-attrs-trees at 19.9 s a cell (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged"),
    "check-generic-trees": ("2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: CalibratedClassifierCV in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane arms-all-api-4): ImportedTreeModel's generated xgb model draws its thresholds from the fixture rows taken three times (192 rows), so it is built (it read n/a:generic-fixture, IndexError); the 64 answer rows unchanged; ALSO "
        # lane diverge-state-1 merged smoke4-recipes-1's note here: the dict carried this key twice, and the
        # later entry (this one) hid the earlier
        "2026-12-01, lane explainers-1: an explainer built with device= runs where it says (the route its door "
        "kept before storing device is dropped; device=None is stored under its own name), and the device "
        "explainer's forest is back to the sequential engine's strict increasing-tree sum (xtrees/agnostic.mojo "
        "agn_model_unit; diverge-state-1's grove fold reverted): KernelExplainer and PermutationExplainer over "
        "the small forest change on the GPU columns, and the CPU side of a GPU install now runs on the CPU; "
        "fixture sizes unchanged. Before that: "
        "2026-12-01, lane diverge-state-1:the device explainer's forest folds its trees as the forest's predict "
        "does (xtrees/agnostic.mojo agn_model_unit), so KernelExplainer and PermutationExplainer over the small "
        "forest change on the GPU columns; fixture sizes unchanged. Before that: "
        "2026-12-01 (lane smoke4-recipes-1): the three explainers cross by their device twin and are "
        "checked (were NOT RUN, no save); PermutationExplainer explains the small forest, not Ridge; "
        "fixture sizes unchanged. Before that: "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the trees group whose n_estimators is unset or above 3 fits at 3 (was 8 since 2026-11-26, lane/slow-lanes-1; GradientBoosting's unset 1000 and the forests' 100 -> 3): 3 members still fold a first, a middle and a last member through the same build, predict, vote and sum kernels; the 0.9.0 Apple record had check-generic-trees at 59.6 s and generic-attrs-trees at 19.9 s a cell (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged"),
    "generic-attrs-linear": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: SVC, SVR, the Gaussian processes and their kernels, KernelRidge, Nystroem and RBFSampler out to the kernel lanes, DBSCAN and KernelDensity out to the cluster lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane r17-wave3): the CPU column's DBSCAN ball-cover rows are sorted ascending before the label passes, DEVIATION 551's canonical order that every IDENTICAL device fill writes (dbscan/host/dbscan_oracle.mojo host_dbscan_fit), so the CPU n_iter_ (training_digest_) is the devices' pass count; the GPU columns, the labels and the fixture sizes unchanged; before that: "
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture, CalibratedClassifierCV and OneClassSVM out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-cpu-side): DBSCAN's label propagation is synchronous on every column (each pass reads its start state; dbscan/impl/sparse/detail/csr.mojo, dbscan/host/dbscan_oracle.mojo host_weak_cc), so n_iter_ (training_digest_) changes where the pass count moved, on every column together; the labels and fixture sizes unchanged; before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"),
    "generic-pickle-linear": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: SVC, SVR, the Gaussian processes and their kernels, KernelRidge, Nystroem and RBFSampler out to the kernel lanes, DBSCAN and KernelDensity out to the cluster lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture, CalibratedClassifierCV and OneClassSVM out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-cpu-side): DBSCAN's label propagation is synchronous on every column (each pass reads its start state; dbscan/impl/sparse/detail/csr.mojo, dbscan/host/dbscan_oracle.mojo host_weak_cc), so n_iter_ (training_digest_) changes where the pass count moved, on every column together; the labels and fixture sizes unchanged; before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-digest-linear": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: SVC, SVR, the Gaussian processes and their kernels, KernelRidge, Nystroem and RBFSampler out to the kernel lanes, DBSCAN and KernelDensity out to the cluster lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane r17-wave3): the CPU column's DBSCAN ball-cover rows are sorted ascending before the label passes, DEVIATION 551's canonical order that every IDENTICAL device fill writes (dbscan/host/dbscan_oracle.mojo host_dbscan_fit), so the CPU n_iter_ (training_digest_) is the devices' pass count; the GPU columns, the labels and the fixture sizes unchanged; before that: "
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture, CalibratedClassifierCV and OneClassSVM out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-cpu-side): DBSCAN's label propagation is synchronous on every column (each pass reads its start state; dbscan/impl/sparse/detail/csr.mojo, dbscan/host/dbscan_oracle.mojo host_weak_cc), so n_iter_ (training_digest_) changes where the pass count moved, on every column together; the labels and fixture sizes unchanged; before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged"),
    "check-generic-linear": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: SVC, SVR, the Gaussian processes and their kernels, KernelRidge, Nystroem and RBFSampler out to the kernel lanes, DBSCAN and KernelDensity out to the cluster lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture, CalibratedClassifierCV and OneClassSVM out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-cpu-side): DBSCAN's label propagation is synchronous on every column (each pass reads its start state; dbscan/impl/sparse/detail/csr.mojo, dbscan/host/dbscan_oracle.mojo host_weak_cc), so n_iter_ (training_digest_) changes where the pass count moved, on every column together; the labels and fixture sizes unchanged; before that: "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py _checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer step in place of fit, a named answer method); their parts change from the n/a words to digests; the 64 x 4 fixture and every other class unchanged. Before that: 2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged"),
    "generic-attrs-decomp": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: UMAP in from the other lanes; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA and TSNE out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"),
    "generic-pickle-decomp": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: UMAP in from the other lanes; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA and TSNE out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-digest-decomp": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: UMAP in from the other lanes; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA and TSNE out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged"),
    "check-generic-decomp": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: UMAP in from the other lanes; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA and TSNE out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: "
        "2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged"),
    "generic-attrs-neighbors": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: IVFIndex and DistributedIVFIndex in from the other lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA, TSNE and OneClassSVM in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged; before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"),
    "generic-pickle-neighbors": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: IVFIndex and DistributedIVFIndex in from the other lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA, TSNE and OneClassSVM in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged; before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-digest-neighbors": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: IVFIndex and DistributedIVFIndex in from the other lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA, TSNE and OneClassSVM in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged; before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram); n_boruvka_rounds_ moved from TRAINING to NOT_STATE, so the AgglomerativeClustering and HDBSCAN training_digest_ change; fixture sizes unchanged"),
    "check-generic-neighbors": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: IVFIndex and DistributedIVFIndex in from the other lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA, TSNE and OneClassSVM in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged; before that: "
        "2026-12-01 (lane smoke4-recipes-1): check hashes a ragged answer as row lengths then values, so RadiusNeighbors.radius_neighbors is checked (raised before); fixture sizes unchanged; 2026-12-01 (lane diverge-recipes-1): the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged; ALSO 2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py _checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer step in place of fit, a named answer method); their parts change from the n/a words to digests; the 64 x 4 fixture and every other class unchanged. Before that: 2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; before that: 2026-11-28, lane/verify-speed-2: every class of the group whose int max_iter or n_iter is above 8 fits at 8, and an int n_init above 2 at 2 (generic.py `_generic_BOUNDS`); unset and non-positive values are the class's own and left alone; 8 iterations run the same iteration body and stopping test the mechanism reads; the 0.9.0 Apple record had the linear, decomp and neighbors mechanism lanes at 17-51 s a cell against 0.2-0.5 s on the CPU column (tools/identity_record_seconds/apple.json); the class list, the parts, the nine fixtures and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "gbdt-categorical-ctr-tables": (
        "2026-11-28, lane/verify-light-1: 3 trees (was 10): every CTR table is built at tree one; rows, depth and columns unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-cat-rmse": (
        "2026-11-29, lane/fixtures-light-2: `_GBDT_CAT_TREES` 6 -> 3; rows, depth, rate and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-cat-bootstrap": (
        "2026-11-29, lane/fixtures-light-2: `_GBDT_CAT_TREES` 6 -> 3; rows, depth, rate and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-cat-noise": (
        "2026-11-29, lane/fixtures-light-2: `_GBDT_CAT_TREES` 6 -> 3; rows, depth, rate and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-cat-ordered": (
        "2026-11-29, lane/fixtures-light-2: `_GBDT_CAT_TREES` 6 -> 3; rows, depth, rate and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-cat-rest": (
        "2026-11-29, lane/fixtures-light-2: `_GBDT_CAT_TREES` 6 -> 3; the held-out fit's explicit 30, rows, depth, rate and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-cat-nonsym": (
        "2026-11-29, lane/fixtures-light-2: `_GBDT_CAT_TREES` 6 -> 3 (the two held-out fits too); rows, depth, rate and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged; ALSO "
        "2026-12-01 (lane r17-gbdt-importance): feature_importances_ bins the fit's rows with the fit's bit-pattern compare (gbdt/gbdt_importance.mojo gbdt_imp_bin_body -> exact_f32_gt), so Metal no longer flushes a subnormal value against a zero border; the saved model's importances on denormal change on the Apple column only (to the host words); fixture sizes unchanged"),
    "gbdt-weighted-symmetric": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-weighted-nonsym": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-weighted-rank": (
        "2026-11-29, lane/fixtures-light-2: 4 trees a fit (`_GBDT_GAPS_TREES`; an explicit 10 had kept it out of the "
        "trees-half cut) and the option fits dealt (`_spread`: YetiRank on every cell, `base` all six); rows unchanged. Before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-eval-gaps": (
        "2026-11-28, lane/verify-light-1: each shape's plain fit and its detector-and-shrink pair are dealt to `base` and one other fixture each (lane verify-strength-1) (`_Dealer`, the first plain fit on every cell), and the stop fits take 12 trees (was 30); the detector and shrink checks are unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-weighted-rest": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-weighted-special": (
        "2026-11-29, lane/fixtures-light-2: the five rank fits at `_GBDT_GAPS_TREES` (4) trees, were an explicit 10; the OrderedRMSE and FeatureFreq fits unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-shape-gaps": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-rest-gaps": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-pointwise-arms": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-pointwise-rest": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-ordered-weights": (
        "2026-11-29, lane/fixtures-light-2: the Ordered option fits and the CTR fit at 2 trees (were 4); the held-out fit's explicit 30, rows and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-nonsym-rest": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-symmetric-rest": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-multi-walk": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-pointwise-multiclass": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "gbdt-simple-leaves": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged; before that: "
        "2026-11-28, lane/verify-speed-1: the fits at the lanes' shared tree counts take half the trees (gap "
        "lanes 8 -> 4, categorical lanes 12 -> 6, gbdt-categorical-ctr-tables 20 -> 10; the eval-set fits keep "
        "their explicit 30), so the 0.9.0 Apple record's 20-144 s cells come down; rows, depth, rate, options, "
        "parts and the nine fixtures unchanged"),
    "x-sgd-clf-w": (
        "2026-11-28, lane/verify-strength-1: a new part `stop`, a second fit on 256 rows (log_loss, max_iter 40, tol 1e6, n_iter_no_change 3) that reaches the objective stop no x-sgd lane reached (they all fit at tol=None); the first fit and its 2000 rows unchanged"),
    "x-sgd-reg-sw": (
        "2026-11-28, lane/verify-strength-1: a new part `adaptive`, a second fit on 256 rows (learning_rate adaptive, eta0 0.001, max_iter 40, tol 1e6, n_iter_no_change 1) that reaches the adaptive rate divide and its stop, which no lane reached; the first fit and its 2000 rows unchanged"),
    "m-robust-cov-methods": (
        "2026-11-28, lane/verify-strength-1: a new part mcd_state hashes the whole fitted state of the default-support MinCovDet (location, covariance, the raw pair, support, distances, mahalanobis), which had been read through get_precision alone since x-decomp-robust-cov dropped its default-support search; no fit added, the 400 x 6 rows unchanged"),
    "x-decomp-robust-cov": (
        "2026-11-29, lane/fixtures-light-2: the 400 x 6 rows are `_decomp_mcd_core` (280 core rows, the support "
        "size at 0.7, and 120 pushed out by 16), on which each kept C-step candidate stops after one step; sizes, "
        "the d = 1 MinCovDet and every option unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: one multivariate search (was two): the MinCovDet parts are read from the EllipticEnvelope fit, a MinCovDet subclass, on the same 400 x 6 rows (49.3 s a cell on the 0.9.0 Apple record); the d = 1 MinCovDet and every option unchanged"),
    "x-decomp-pls": (
        "2026-11-28, lane/verify-light-1: PLSRegression runs on every cell, the canonical, CCA, svd-canonical and two-target fits are dealt to `base` and one other fixture each (lane verify-strength-1) (`_Dealer`), each with its own score part; sizes unchanged"),
    "x-decomp-fastica": (
        "2026-11-28, lane/verify-light-1: the parallel logcosh fit runs on every cell, the deflation exp and cube fits are dealt to `base` and one other fixture each (lane verify-strength-1) (`_Dealer`); sizes and iteration counts unchanged"),
    "x-decomp-dict-learning": (
        "2026-11-28, lane/verify-light-1: the first DictionaryLearning and its three SparseCoders run on every cell, the cd, threshold and mini-batch fits are dealt to `base` and one other fixture each (lane verify-strength-1) (`_Dealer`); sizes unchanged"),
    "x-decomp-pca-randomized": (
        "2026-11-28, lane/verify-light-1: the randomized PCA runs on every cell, the six other fits are dealt to `base` and one other fixture each (lane verify-strength-1) (`_Dealer`); sizes unchanged"),
    "generic-attrs-prep": (
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"),
    "generic-pickle-prep": (
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-digest-prep": (
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged"),
    "check-generic-prep": (
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged"),
    "generic-attrs-cluster": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: AgglomerativeClustering in from the other lanes, DBSCAN and KernelDensity in from the linear lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture in; GCNConv and SAGEConv out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"),
    "generic-pickle-cluster": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: AgglomerativeClustering in from the other lanes, DBSCAN and KernelDensity in from the linear lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture in; GCNConv and SAGEConv out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-digest-cluster": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: AgglomerativeClustering in from the other lanes, DBSCAN and KernelDensity in from the linear lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture in; GCNConv and SAGEConv out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram); n_boruvka_rounds_ moved from TRAINING to NOT_STATE, so the AgglomerativeClustering and HDBSCAN training_digest_ change; fixture sizes unchanged"),
    "check-generic-cluster": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: AgglomerativeClustering in from the other lanes, DBSCAN and KernelDensity in from the linear lanes; fixture sizes unchanged; ALSO "
        
        "2026-12-02 (lane post090-consolidate): post090's and main's changes both apply; ALSO "
        "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture in; GCNConv and SAGEConv out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged; ALSO "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-attrs-sequence": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: the byte language model classes and the language_model door's classes in from the other lanes; fixture sizes unchanged; ALSO 2026-12-01 (lane covn-digest): LayerNorm, MoEBlock and the CNN layers have digest_ (fitted from construction) and generic recipes (generic.py `_generic_more_recipes`), so the sequence (lane, class) pairs that were n/a now run; CNNClassifier's digest_ also hashes its layers' architecture words (fitted_digest_door.mojo); fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-merge-neural-1): the neural branch removed ParallelNeuralTrainer (door .parallel_training, this group under the door walk), so it leaves this lane's classes and the dealt classes move (`_spread`); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: GCNConv, SAGEConv, SCVI and the models.* classes in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane arms-all-api-4): the side record resident_ of the ten optimizers is read on every side, its type and CPU value (False) asserted, and digested as its name and type only (generic.py _generic_SIDE_RECORDS); fixture sizes unchanged; ALSO "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"),
    "generic-pickle-sequence": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: the byte language model classes and the language_model door's classes in from the other lanes; fixture sizes unchanged; ALSO 2026-12-01 (lane covn-digest): LayerNorm, MoEBlock and the CNN layers have digest_ (fitted from construction) and generic recipes (generic.py `_generic_more_recipes`), so the sequence (lane, class) pairs that were n/a now run; CNNClassifier's digest_ also hashes its layers' architecture words (fitted_digest_door.mojo); fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-merge-neural-1): the neural branch removed ParallelNeuralTrainer (door .parallel_training, this group under the door walk), so it leaves this lane's classes and the dealt classes move (`_spread`); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: GCNConv, SAGEConv, SCVI and the models.* classes in; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01, lane smoke4-recipes-2: the neural blocks' digest_ (part of every copy's answers) exists from construction and hashes their weights; fixture sizes unchanged. Before that: "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"),
    "generic-digest-sequence": "2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: the byte language model classes and the language_model door's classes in from the other lanes; fixture sizes unchanged; ALSO 2026-12-01 (lane covn-digest): LayerNorm, MoEBlock and the CNN layers have digest_ (fitted from construction) and generic recipes (generic.py `_generic_more_recipes`), so the sequence (lane, class) pairs that were n/a now run; CNNClassifier's digest_ also hashes its layers' architecture words (fitted_digest_door.mojo); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-merge-neural-1): the neural branch removed ParallelNeuralTrainer (door .parallel_training, this group under the door walk), so it leaves this lane's classes and the dealt classes move (`_spread`); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: GCNConv, SAGEConv, SCVI and the models.* classes in; the parts move with them; fixture sizes unchanged; ALSO " "2026-12-01 (lane smoke4-recipes-2): the neural blocks are fitted from construction and their digest_ hashes the weights and architecture words, so it no longer refuses before the first forward and answers after it; ALSO 2026-12-01 (lane smoke4-recipes-1): digest_ leaves out the Mamba blocks' last-call reports (h_last_, k_last_, v_last_, theta_last_) and ProphetForecaster's trend_ of its last predict, so Mamba2Block, Mamba3Block and ProphetForecaster digests change and hold across a call; fixture sizes unchanged; ALSO 2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py _checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer step in place of fit, a named answer method); their parts change from the n/a words to digests; the 64 x 4 fixture and every other class unchanged. Before that: 2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged",  # merged at integration (two lanes)
    "check-generic-sequence": "2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: the byte language model classes and the language_model door's classes in from the other lanes; fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-merge-neural-1): the neural branch removed ParallelNeuralTrainer (door .parallel_training, this group under the door walk), so it leaves this lane's classes and the dealt classes move (`_spread`); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: GCNConv, SAGEConv, SCVI and the models.* classes in; the parts move with them; fixture sizes unchanged; ALSO " "2026-12-01 (lane smoke4-recipes-1): Mamba3Block.vendor_used answers from its route's image, so its check crosses and is digested (NOT RUN before); fixture sizes unchanged; ALSO 2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py _checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer step in place of fit, a named answer method); their parts change from the n/a words to digests; the 64 x 4 fixture and every other class unchanged. Before that: 2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged",  # merged at integration (two lanes)
    "generic-attrs-other": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: every class moved to its family's lanes (series, survival, survx, stats, causal, seqmc, randstreams, geostat, nlme, tokenizer, msel, kernel, decomp, neighbors, cluster, sequence); the lanes keep what no door of the table names; fixture sizes unchanged; ALSO 2026-12-01 (lane covn-digest): LanguageModelTrainer has digest_ / training_digest_ and LanguageModelInference has digest_ and a recipe (n/a before); fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-merge-neural-1): the neural branch removed SmallMLPTrainer, MLPInference (lane p090n-mlprm), SambaInference, SambaConfig and SambaStack (lane p090n-sambarm), all in this group under the door walk, so they leave this lane's classes and the dealt classes move (`_spread`); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: SCVI and the models.* classes out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane arms-all-api-4): LanguageModelTrainer's recipe is found under its class name SmallByteLanguageModelTrainer, so it is built and stepped (it read n/a:generic-fixture); fixture sizes unchanged; ALSO "
        "2026-12-01, lane diverge-survival-1: CoxPHFitter's NVIDIA and AMD columns round every product of the "
        "float64 exp and log on its own (survival/w64.mojo `_dev_exp64` / `_dev_log64`), as the host and Apple columns "
        "did; the host and Apple words unchanged, fixture unchanged. Before that: "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): attributes that name the side (device, resident) and the NOT_STATE records (n_boruvka_rounds_) are not digested; IVFIndex list_data_ and IVFPQIndex codes_ are read by name on every side; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations; fixture sizes unchanged"
        "; ALSO 2026-12-02 (lane gpu-owed): KaplanMeierFitter runs on the GPU set (survival/km_device.mojo), so its part is fitted on both sides instead of the one-sided words; fixture sizes unchanged"),
    "generic-pickle-other": ("2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: every class moved to its family's lanes (series, survival, survx, stats, causal, seqmc, randstreams, geostat, nlme, tokenizer, msel, kernel, decomp, neighbors, cluster, sequence); the lanes keep what no door of the table names; fixture sizes unchanged; ALSO 2026-12-01 (lane covn-digest): LanguageModelTrainer has digest_ / training_digest_ and LanguageModelInference has digest_ and a recipe (n/a before); fixture sizes unchanged; ALSO "
        "2026-12-01 (lane post090-merge-neural-1): the neural branch removed SmallMLPTrainer, MLPInference (lane p090n-mlprm), SambaInference, SambaConfig and SambaStack (lane p090n-sambarm), all in this group under the door walk, so they leave this lane's classes and the dealt classes move (`_spread`); fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: SCVI and the models.* classes out; the parts move with them; fixture sizes unchanged; ALSO "
        "2026-12-01 (lane arms-all-api-4): LanguageModelTrainer's recipe is found under its class name SmallByteLanguageModelTrainer, so it is built and stepped (it read n/a:generic-fixture); fixture sizes unchanged; ALSO "
        "2026-11-30, lane arms-all-api-3: classes that were n/a:generic-fixture now run through the class "
        "recipes (tools/identity_lanes/generic.py _generic_more_recipes, checks_generic.py "
        "_checks_generic_more_recipes: constructor data, a classmethod or chain build, an optimizer or trainer "
        "step in place of fit, a named answer method); their parts change from the n/a words to digests; the "
        "64 x 4 fixture and every other class unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the fitting mechanism lanes deal their classes (`_spread`, anchor 0): each class is built, fitted and read on `base` and on one of the other eight cells per side, not nine (lane verify-strength-1: `base` runs every class); the class list, the bounds and the 64 x 4 rows unchanged; 2026-12-01 (lane diverge-recipes-1): a class with no row answer digests its parameters with device by name only; the affinity() and Cholesky recipe inputs are fixed-order IEEE operations (1 / (1 + d), a row-order Gram) in place of np.exp and a host BLAS; fixture sizes unchanged"
        "; ALSO 2026-12-02 (lane gpu-owed): KaplanMeierFitter runs on the GPU set (survival/km_device.mojo), so its part is fitted on both sides instead of the one-sided words; fixture sizes unchanged"),
    "gbdt-yeti-rank-pointwise": (
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged"),
    "gbdt-rank-bootstrap": (
        "2026-11-29, lane/fixtures-light-2: `_gbdt_rank_fits` at 4 trees (was 10); rows and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged"),
    "gbdt-rank-leaves": (
        "2026-11-29, lane/fixtures-light-2: `_gbdt_rank_fits` at 4 trees (was 10); rows and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged"),
    "gbdt-rank-pointwise-arms": (
        "2026-11-29, lane/fixtures-light-2: `_gbdt_rank_fits` at 4 trees (was 10); rows and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged"),
    "gbdt-rank-pairs": (
        "2026-11-29, lane/fixtures-light-2: `_gbdt_rank_fits` at 4 trees (was 10); rows and options unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: the option fits are dealt (`_spread`, `_Dealer`): the first fit, which answers the infer, model and batch columns, runs on every cell and every other fit on `base` and on one of the other eight fixtures per side (lane verify-strength-1: `base` runs every fit); rows, trees, depth, rate and options unchanged"),
    "gbdt-adapter-score-weighted": (
        "2026-11-28, lane/verify-light-1: 3 trees a model (was 20; 22 s a cell on the 0.9.0 Apple record): the lane is the weighted score on the pinned-sum path; rows and depth unchanged"),
    "mamba1-int8w": (
        "2026-11-28, lane/verify-light-1: the serving parts batchgrad, batchscale, ragged, stepfull and rlpair run on `base` and on one other fixture each (`_DEALT_PARTS`, FIXTURES[1..5]; lane verify-strength-1 added `base`) and read n/a:dealt on the other seven; the train input and the batch part unchanged"),
    "mamba2-bf16w": (
        "2026-11-28, lane/verify-light-1: the serving parts batchgrad, batchscale, ragged, stepfull and rlpair run on `base` and on one other fixture each (`_DEALT_PARTS`, FIXTURES[1..5]; lane verify-strength-1 added `base`) and read n/a:dealt on the other seven; the train input and the batch part unchanged"),
    "transformer-bf16w": (
        "2026-11-28, lane/verify-light-1: the serving parts batchgrad, batchscale, ragged, stepfull and rlpair run on `base` and on one other fixture each (`_DEALT_PARTS`, FIXTURES[1..5]; lane verify-strength-1 added `base`) and read n/a:dealt on the other seven; the train input and the batch part unchanged"),
    "x-ann-tsne-pca": (
        "2026-11-29, lane/fixtures-light-2: 200 rows (was 400) in the fit and the held-out refit (the product fixes "
        "the step count, so the rows the O(n^2) repulsion runs over are the lever); steps and perplexity unchanged. Before that: "
        "2026-11-28, lane/verify-light-1: 252 steps (was 300) in the fit and the held-out refit: the 250 exaggerated steps the binding requires and two after; rows and perplexity unchanged"),
    "cross-val": (
        "2026-11-28, lane/verify-light-1: 2 trees a fold (was 8) in the lane and its batch part; folds, rows and depth unchanged"),
    "numeric-profile-parts": (
        "2026-11-28, lane/verify-light-1: the per-part cases are dealt to `base` and one other fixture each (lane verify-strength-1) (`_spread`, anchor 0); presets, generate, save-reload and the block on every cell"),
    "x-metrics-search": (
        "2026-11-28, lane/verify-light-1: 2 trees for the searched estimator (was 6), a grid over 2 and 3 trees (was 4 and 8); the grid search on every cell, cross_validate, the named cross_val_score and cross_val_predict dealt to `base` and one other fixture each (`_Dealer`; lane verify-strength-1)"),
    "x-cluster-gmm-options": (
        "2026-11-28, lane/verify-light-1: the spherical fit runs on every cell, tied, diag, k-means++, the three inits and warm_start are dealt to `base` and one other fixture each (lane verify-strength-1) (`_Dealer`); options and iteration counts unchanged"),
    "x-cluster-bgmm-covtypes": (
        "2026-11-28, lane/verify-light-1: the spherical fit runs on every cell, tied and diag are dealt to `base` and one other fixture each (lane verify-strength-1) (`_spread`); options and iteration counts unchanged"),
    "x-cluster-agglo-connectivity": (
        "2026-11-28, lane/verify-light-1: single linkage and the threshold fit run on every cell, ward, complete and average are dealt to `base` and one other fixture each (lane verify-strength-1) (`_spread`); the graph and rows unchanged"),
    "fn-msel-permutation-test-score": (
        "2026-11-28, lane/verify-light-1: 2 permutations (was 4) and the groups call on `base` and one other fixture (`_Dealer`; lane verify-strength-1); folds and rows unchanged"),
    "x-logistic-cv-proba": (
        "2026-11-28, lane/verify-light-1: Cs 2 (was 4) for both fits; folds, iterations and rows unchanged"),
    "x-cluster-harmony": (
        "2026-11-29, lane/fixtures-light-1: 600 cells (was 1200; the n / 30 default gives 20 soft clusters, and "
        "every cell sum still folds three chunks of at least HM_CHUNK_MIN cells) and the reference fit in two rounds "
        "(was the default ten); every other option unchanged. Before that: "
        "2026-11-28, lane/sc-leftovers-2: arithmetic, not input: the sums over cells (level counts, E and O, "
        "centroids, the ridge systems) fold fixed chunks of cells and then the chunks (x_cluster/harmony_bodies.mojo "
        "`hm_parts`), host and device together; fixture sizes unchanged"),
    # lane diverge-recipes-1 (2026-12-01): see LANE_REVISIONS
    "generic-params-cluster": "2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: AgglomerativeClustering in from the other lanes, DBSCAN and KernelDensity in from the linear lanes; fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture in; GCNConv and SAGEConv out; the parts move with them; fixture sizes unchanged; ALSO " "2026-12-01 (lane diverge-recipes-1): the side-naming parameter device (and a nested <name>__device) is digested by its name only, never its value; fixture sizes unchanged",
    "generic-params-decomp": "2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: UMAP in from the other lanes; fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA and TSNE out; the parts move with them; fixture sizes unchanged; ALSO " "2026-12-01 (lane diverge-recipes-1): the side-naming parameter device (and a nested <name>__device) is digested by its name only, never its value; fixture sizes unchanged",
    "generic-params-linear": "2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: SVC, SVR, the Gaussian processes and their kernels, KernelRidge, Nystroem and RBFSampler out to the kernel lanes, DBSCAN and KernelDensity out to the cluster lanes; fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: BayesianGaussianMixture, CalibratedClassifierCV and OneClassSVM out; the parts move with them; fixture sizes unchanged; ALSO " "2026-12-01 (lane diverge-recipes-1): the side-naming parameter device (and a nested <name>__device) is digested by its name only, never its value; fixture sizes unchanged",
    "generic-params-neighbors": "2026-12-02 (lane untangle-lanes): the generic groups are the release families (generic.py `_generic_DOOR_GROUP`, exact doors; checks_generic.py reads the same table), so the class set moved: IVFIndex and DistributedIVFIndex in from the other lanes; fixture sizes unchanged; ALSO " "2026-12-01 (lane post090-vsplit-F): the walk groups a top-level lazy name by its door and a namespace by its own name and reads only its group's names (generic.py `_generic_walk`), so the class set moved: KernelPCA, TSNE and OneClassSVM in; the parts move with them; fixture sizes unchanged; ALSO " "2026-12-01 (lane diverge-recipes-1): the side-naming parameter device (and a nested <name>__device) is digested by its name only, never its value; fixture sizes unchanged",
    "generic-params-prep": "2026-12-01 (lane diverge-recipes-1): the side-naming parameter device (and a nested <name>__device) is digested by its name only, never its value; fixture sizes unchanged",
    "ops-layer-losses": "2026-12-01 (lane diverge-recipes-1): the log-probabilities are the product Session.log_softmax of the hashed-stream logits, not NumPy exp and log; sizes unchanged",
    "ops-layer-ctc": "2026-12-01 (lane diverge-recipes-1): the log-probabilities are the product Session.log_softmax of the hashed-stream logits, not NumPy exp and log; sizes unchanged",
    "ops-scatter-segment": "2026-12-01 (lane diverge-recipes-1): the Program messages are the product take + matmul, not a host BLAS h0[src] @ w0; sizes unchanged",
    "fn-survival-cox": '2026-12-01 (lane diverge-survival-1): the NVIDIA and AMD device columns round every product of the float64 exp and log on its own (survival/w64.mojo `_dev_exp64` / `_dev_log64`; the devices had fused a product read twice into the subtraction it feeds), as the host and Apple columns did: the GPU column moves to the host words; fixture sizes unchanged; ALSO 2026-12-01 (lane diverge-recipes-1): the fixture durations take 1 / (1 + x/2 + x*x/8) in place of np.exp(-x/2); sizes unchanged',  # merged at integration (two lanes)
    "fn-survival-metrics": "2026-12-01 (lane diverge-recipes-1): fixture durations as fn-survival-cox; the risk score is elementwise (not a BLAS dot) and the survival curves are 1 / (1 + h t / 10) (not np.exp); sizes unchanged",
    "fn-stats-fdr": "2026-12-01 (lane diverge-recipes-1): the p-values are cubed by two multiplies, not pow(); sizes unchanged; ALSO 2026-12-02 (lane gpu-owed): the corrections run on the GPU too (two-sided) and the parts mt_sh, mt_hommel, mt_fdr_tsbh, mt_fdr_tsbky and mt_fdr_gbs joined; fixture sizes unchanged; ALSO 2026-12-02 (lane gpu-owed-2): multipletests runs in stages (blocked running extrema and step decisions, one unit per position or block, was one device thread), and the parts mt_wide_holm, mt_wide_fdr_bh, mt_wide_sh, mt_wide_fdr_tsbky and mt_wide_fdr_gbs joined on one set of more than two blocks",
    "fn-signal-design": "2026-12-02 (lane gpu-owed-2): the designs run on the call's column (SIG_OP_DESIGN: signal/design_words.mojo's float64 word units on the host cores or the GPU; before, the door made them on the host for every device); the host words are the float64 code's by construction; fixture sizes unchanged",
    # lane arms-all-api-4 (2026-12-01): see LANE_REVISIONS
    "bpe-trainer": "2026-12-01 (lane arms-all-api-4): new part tie_break (the vocabulary's tie-break rule word); fixture sizes unchanged",
    "holtwinters-methods": "2026-12-01 (lane arms-all-api-4): new part lazy (level_, trend_ and season_ read as attributes through __getattr__ before the component calls); fixture sizes unchanged",
    "m-gridsearch-methods": "2026-12-01 (lane arms-all-api-4): new part classes (the search's classes_); fixture sizes unchanged",
    "public-randomized-search": "2026-12-01 (lane arms-all-api-4): new part classes (the classifier search's classes_); fixture sizes unchanged",
    "gbdt-monotone": "2026-12-02 (lane r17-wave3): the monotone_penalty fit's oracle reads the constraint (never decreasing in feature 0), not a ban (stay constant): the penalty scales a constrained split's positive gain by 1e-15 as LightGBM does and does not ban it, so the verdict on `negative` (one feature-0 step) changes from DIVERGENT to agreed; the hashes, the fits and the fixture sizes unchanged; before that: "
    "2026-12-01 (lane columns-diverge-1): the five constraint lanes fit 400 rows spread evenly over the fixture "
                 "(every (n // 400)-th row) in place of the first 400, which on denormal_ftz held all-zero features 0-2, a "
                 "constant target and a refused CTR fit; every part changes on every column; fixture sizes unchanged",
    "gbdt-interaction": "2026-12-01 (lane columns-diverge-1): the five constraint lanes fit 400 rows spread evenly over the fixture "
                 "(every (n // 400)-th row) in place of the first 400, which on denormal_ftz held all-zero features 0-2, a "
                 "constant target and a refused CTR fit; every part changes on every column; fixture sizes unchanged",
    "gbdt-reg-alpha": "2026-12-01 (lane columns-diverge-1): the five constraint lanes fit 400 rows spread evenly over the fixture "
                 "(every (n // 400)-th row) in place of the first 400, which on denormal_ftz held all-zero features 0-2, a "
                 "constant target and a refused CTR fit; every part changes on every column; fixture sizes unchanged",
    "gbdt-max-delta-step": "2026-12-01 (lane columns-diverge-1): the five constraint lanes fit 400 rows spread evenly over the fixture "
                 "(every (n // 400)-th row) in place of the first 400, which on denormal_ftz held all-zero features 0-2, a "
                 "constant target and a refused CTR fit; every part changes on every column; fixture sizes unchanged",
    "gbdt-scale-pos-weight": "2026-12-01 (lane columns-diverge-1): the five constraint lanes fit 400 rows spread evenly over the fixture "
                 "(every (n // 400)-th row) in place of the first 400, which on denormal_ftz held all-zero features 0-2, a "
                 "constant target and a refused CTR fit; every part changes on every column; fixture sizes unchanged; "
                 "ALSO 2026-12-01 (lane r17-gbdt-importance): feature_importances_ bins the fit's rows with the fit's bit-pattern compare (gbdt/gbdt_importance.mojo gbdt_imp_bin_body -> exact_f32_gt), so Metal no longer flushes a subnormal value against a zero border; the saved model's importances on denormal change on the Apple column only (to the host words); fixture sizes unchanged",
    "gbdt-depthwise": "2026-12-01 (lane r17-gbdt-importance): feature_importances_ bins the fit's rows with the fit's bit-pattern compare (gbdt/gbdt_importance.mojo gbdt_imp_bin_body -> exact_f32_gt), so Metal no longer flushes a subnormal value against a zero border; the saved model's importances on denormal change on the Apple column only (to the host words); fixture sizes unchanged",
    "gbdt-exact-mae": "2026-12-01 (lane r17-gbdt-importance): feature_importances_ bins the fit's rows with the fit's bit-pattern compare (gbdt/gbdt_importance.mojo gbdt_imp_bin_body -> exact_f32_gt), so Metal no longer flushes a subnormal value against a zero border; the saved model's importances on denormal change on the Apple column only (to the host words); fixture sizes unchanged",
    "x-neighbors-phenograph": "2026-12-01 (lane columns-diverge-1): the pruned and unweighted Leiden fits read kNN "
                              "lists over rank bins of column 3 (eight rows a bin) in place of half-unit bins, "
                              "which on wide collapsed to two bins and left the pruned graph without an edge; "
                              "lab_p, q_p, w_p, lab_u and q_u change on every column; fixture sizes unchanged",
    # lane r17-session-cnn (2026-12-01): see LANE_REVISIONS
    "nn-pg-session-blocks": "2026-12-01 (lane r17-session-cnn): the public Session's conv_block / conv_linear now drain the "
                            "session queue before the x_cnn entry and wait for it (sequence/model_device_dispatch.mojo "
                            "SESSION_OPEN sets cnn_other_queue), so part conv changes on the GPU columns (it was a race); "
                            "fixture sizes unchanged",
    "x-cnn-trainer": "2026-12-01 (lane r17-session-cnn): a NaN in the predicted probabilities or the trained weights is the "
                     "one word 0x7FC00000 (sequence/cnn_classifier_program.mojo _proba_canon); proba, infer and batch "
                     "change on the wide fixture on the NVIDIA, AMD and CPU columns; fixture sizes unchanged",
    "ivf": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "ivf-euclidean": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "ivf-extend": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "ivf-filter": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "x-ann-ivf-pq": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "x-ann-ivf-sq": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "x-ann-filter": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "x-ann-ivf-rabitq": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "x-ann-knn-graph-ivf": "2026-12-01 (lane r17-ivf-coarse): the lazy convergence read of the IVF coarse quantizer, its k-means|| recluster and the IVF-PQ codebooks (KMeansParams.lazy_shift) now holds on the NVIDIA and AMD device-loop form too (cluster/impl/detail/kmeans.mojo LloydStep: shift tested only at multiples of KMEANS_LAZY_EVERY and at max_iter, as the per-iteration loop and the host restatement already did), so those columns' coarse centres, lists and everything after them move where a fit converged early; CPU and Apple unchanged; fixture sizes unchanged",
    "spectral-precomputed": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "spectral-embedding": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "spectral-fit-predict": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "fn-spectral-embedding": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "fn-refine": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "x-cluster-spectral-affinities": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "x-decomp-spectral-rbf": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "umap-fit-transform": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "umap-supplied-graph": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "psd-graph-umap": (
        "2026-12-01 (lane r17-diffmap-lanczos): the spectral Lanczos (device steps, restarts and the host oracle) clamps u before a second Gram-Schmidt pass, takes beta after it, and replaces a zero beta with a fixed orthogonalized breakdown vector (DEVIATION 774), so every Lanczos alpha, beta, Ritz value and vector moves on every column; fixture sizes unchanged"
    ),
    "trees-bagging-clf": ("2026-12-02 (lane light-fixtures): the bags fit on the first 2113 rows (was 20000), batch protocol on 2001 held-out rows; trees, depth, bag fractions and seeds unchanged"),
    "trees-bagging-reg": ("2026-12-02 (lane light-fixtures): the bags fit on the first 2113 rows (was 20000), batch protocol on 2001 held-out rows; trees, depth, bag fractions and seeds unchanged"),
    "trees-adaboost-clf": ("2026-12-02 (lane light-fixtures): SAMME fits on the first 2113 rows (was 20000), batch protocol on 2001 held-out rows; rounds, depth and learning rate unchanged"),
    "trees-adaboost-reg": ("2026-12-02 (lane light-fixtures): AdaBoost.R2 fits on the first 2113 rows (was 20000), batch protocol on 2001 held-out rows; rounds, depth and loss unchanged"),
    "trees-oob-cv-link": ("2026-12-02 (lane light-fixtures): the bags, the stacking halves, the calibration folds and the DART/SHAP fit run on the first 2113 rows (was 20000); the forests' 2000-row fits unchanged"),
    "gbdt-border-types": ("2026-12-02 (lane light-fixtures): the six border-type fits run on the first 2113 rows (was 20000), above the 2048-value radix arm of the border sort; types, trees, depth and border count unchanged"),
    "gbdt-bfa-quantile": ("2026-12-02 (lane light-fixtures): the four fits run on the first 6001 rows (was 20000), above the Ordered 5000-row min_fold_size arm; losses, trees and depth unchanged"),
    "gbdt-ordered-rmse": ("2026-12-02 (lane light-fixtures): OrderedRMSE fits on the first 6001 rows (was 20000) with the hashed permutation of 6001; trees and depth unchanged"),
    "psd-ordered-rmse": ("2026-12-02 (lane light-fixtures): fit_ordered_rmse and its plain twin fit on the first 6001 rows (was 20000) with the hashed permutation of 6001; trees and depth unchanged"),
    "trees-bagging-clf-score": ("2026-12-02 (lane light-fixtures): its base lane trees-bagging-clf fits on 2113 rows (was 20000), so the scored estimator moved; the 256 scored rows unchanged"),
    "trees-bagging-reg-score": ("2026-12-02 (lane light-fixtures): its base lane trees-bagging-reg fits on 2113 rows (was 20000), so the scored estimator moved; the 256 scored rows unchanged"),
    "trees-adaboost-reg-score": ("2026-12-02 (lane light-fixtures): its base lane trees-adaboost-reg fits on 2113 rows (was 20000), so the scored estimator moved; the 256 scored rows unchanged"),
    "trees-calibrated-score": ("2026-12-02 (lane light-fixtures): its base lane trees-calibrated fits on 2113 rows (was 7001), so the scored estimator moved; the 256 scored rows unchanged"),
    "trees-adaboost-clf-methods": ("2026-12-02 (lane light-fixtures): its base lane trees-adaboost-clf fits on 2113 rows (was 20000), so the probed estimator moved; the probed rows unchanged"),
    "generic-params-seqmc": ("2026-12-02 (lane bugfix-f): GaussianHMM runs at n_components=2, n_iter=5 (was the default one state, whose transition math is the constant 1.0); fixture sizes unchanged"),
    "generic-attrs-seqmc": ("2026-12-02 (lane bugfix-f): GaussianHMM runs at n_components=2, n_iter=5 (was the default one state, whose transition math is the constant 1.0); fixture sizes unchanged"),
    "generic-pickle-seqmc": ("2026-12-02 (lane bugfix-f): GaussianHMM runs at n_components=2, n_iter=5 (was the default one state, whose transition math is the constant 1.0); fixture sizes unchanged"),
    "generic-digest-seqmc": ("2026-12-02 (lane bugfix-f): GaussianHMM runs at n_components=2, n_iter=5 (was the default one state, whose transition math is the constant 1.0); fixture sizes unchanged"),
}


# ---------------------------------------------------------------- record scope
# WHAT A RELEASE RECORD COVERS, and how often the Apple column may be taken.
# Both were implicit before 2026-09-16 (lane/identity-fixtures-light): the
# record's scope was "every lane this file defines", and how often to run the
# Apple column was prose in a handoff. Both are stated here, in code, because
# a rule that is not code is not a check.

#: LANES A RELEASE RECORD DOES NOT COVER. Every `par-*` lane, for three
#: measured reasons:
#:   1. COST OUT OF PROPORTION. The `par-*` lanes were the whole remaining AMD
#:      gap for 0.8.6: 28 of the 30 lanes that column never reached. The owed
#:      lanes are a contiguous tail starting exactly at `par-arima`, and two
#:      further 60-minute Hot Aisle leases got past none of them.
#:   2. SEVERAL CANNOT BE COVERED HONESTLY AT ALL. par-byte-lm-model-pool
#:      and par-byte-lm-offload compare host arithmetic with itself
#:      under a pooled label, and 21 more are cooperative families whose split
#:      lives inside the GPU binding with no host restatement.
#:   3. IN A RECORD THEY ARE NOT EVEN THE TWO-DEVICE CLAIM. `_par_devices()`
#:      defaults to device 0, so every `par-*` cell in a release record is a
#:      ONE-device run. The drivers' actual claim, that two devices hash equal
#:      to one, is made by the dedicated two-device legs, not by the record.
#: This excludes them from a FULL-COLUMN run only. `--lanes` names lanes
#: explicitly and is never filtered, so the two-device par legs and the CPU
#: identity gate are unaffected.
RECORD_EXCLUDED_PREFIXES = ("par-",)
#: The declared sentence of a cooperative multi-GPU driver's CPU refusal
#: (python/mojolearn/_parallel_pool.py `_cpu_refusal`; tools/algos_lane_check.py
#: reads the same words).
CPU_BY_DESIGN_REFUSAL = "no CPU implementation of the cooperative multi-GPU driver"
#: The train value of a `par-*` cell on the CPU column whose driver refused
#: by design (2026-10-03, lane fix-cpu-column): an N/A, not a REFUSED, so a
#: host column's refusal list holds only what should have run. The cell keeps
#: the refusal in `error`; the verifier never admits a train n/a as a
#: reference (`_verify_reference._reference_value`), and `verify` on a CPU
#: install does not select `par-*` lanes (host_surface.comparable_lanes).
CPU_BY_DESIGN_NA = "n/a:cpu-by-design (a cooperative multi-GPU driver has no CPU implementation)"
# The two constants above stay: committed records carry the value and the CPU
# gate tools read it. `cpu_by_design()`, which turned a `par-*` CPU-column
# refusal into that N/A, was deleted 2026-11-24 (lane vdv-harness): no `par-*`
# lane is defined, and a lane with no CPU side is now declared with
# `_one_sided(...)`, whose missing side reads `one_sided_na()`.


def record_excluded_lanes():
    """The lanes a full-column release record does not run, sorted. Derived
    from LANES at call time, never hand-listed."""
    return sorted(n for n in LANES if n.startswith(RECORD_EXCLUDED_PREFIXES))


def record_lanes():
    """The lanes a full-column release record DOES run."""
    return [n for n in LANES if not n.startswith(RECORD_EXCLUDED_PREFIXES)]


# Apple qualification is the installed-wheel release gate. The full identity
# matrix is a diagnostic, not an additional per-release obligation.
APPLE_RELEASE_RECORD_ENV = "MOJOLEARN_APPLE_RELEASE_RECORD"
APPLE_FULL_DIAGNOSTIC_ENV = "MOJOLEARN_APPLE_FULL_DIAGNOSTIC"
APPLE_COLUMN_LANE_LIMIT = 1


def _is_apple_gpu(host):
    """True on a Mac running the GPU (Metal) build. `host` is truthy only on
    a CPU-only install, where this rule does not apply at all."""
    return sys.platform == "darwin" and not host


def refuse_routine_apple_column(lanes, host, env=None):
    """Refuse broad Metal matrices unless explicitly requested as diagnostics."""
    env = os.environ if env is None else env
    if not _is_apple_gpu(host) or len(lanes) <= APPLE_COLUMN_LANE_LIMIT:
        return ""
    if env.get(APPLE_FULL_DIAGNOSTIC_ENV) == "1":
        return ""
    return (
        f"REFUSING: {len(lanes)} Apple lanes request a broad identity matrix. "
        "This is not required for a PyPI update: use the installed-wheel Metal "
        "checks in release-provenance.yml. Routine checks use CPU. "
        "For an Apple-specific failure, run one bounded diagnostic lane. "
        f"Only an intentional full investigation should set {APPLE_FULL_DIAGNOSTIC_ENV}=1; "
        f"{APPLE_RELEASE_RECORD_ENV} alone does not enable the full matrix."
    )


def stale_revision_lanes(record):
    """The LANE_REVISIONS lanes whose revision in `record` (a column JSON) is
    not this harness's, sorted."""
    have = record.get("lane_revisions") or {}
    return sorted(name for name, rev in LANE_REVISIONS.items() if have.get(name) != rev)


def lane(name):
    def deco(fn):
        LANES[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------- the two sides (2026-11-24)
# VERIFY THROUGH `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md, item 2). Every
# lane runs once per side IN ONE PROCESS: the CPU side with device="cpu", the
# GPU side with device="gpu", through the public parameter. A lane stays
# device-agnostic: it receives a device-bound view of the package
# (`mojolearn._verify_device.view`) and calls the public API with no `device=`;
# the view adds it. The CPU child process with MOJOLEARN_VENDOR=cpu is gone
# from verify; the variable stays in the product.

SIDES = ("cpu", "gpu")

#: {lane: (missing side, reason)}: a lane whose endpoint has one side only.
#: The missing side reads `n/a:one-sided: no <SIDE> implementation: <reason>`
#: and is an owed implementation listed in
#: docs/plans/verify_through_device/UNMAPPED.md. A lane NOT declared here
#: that refuses on a side, or reaches a callable with no `device`, fails
#: that side's cell.
ONE_SIDED = {}


def _one_sided(name, missing, reason):
    """Declare `name` one-sided: it has no `missing` ("cpu" or "gpu") side."""
    if missing not in SIDES:
        raise ValueError(f"_one_sided({name!r}): missing must be one of {SIDES}, not {missing!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"_one_sided({name!r}): a one-sided lane names its reason")
    ONE_SIDED[name] = (missing, reason.strip())


def one_sided(name):
    """(missing side, reason) for a one-sided lane, else None. The one
    registry of lanes with one side (2026-11-24: the older GPU_ONLY_LANES,
    no CPU route, is gone; its entries are `_one_sided(missing="cpu")`)."""
    return ONE_SIDED.get(name)


def one_sided_na(name, side):
    """The value every part of `name` reads on `side` when the lane has no
    such side, else None."""
    missing = one_sided(name)
    if missing is None or missing[0] != side:
        return None
    return f"n/a:one-sided: no {side.upper()} implementation: {missing[1]}"


def _verify_device():
    from mojolearn import _verify_device
    return _verify_device


def _lane_side():
    """"cpu" or "gpu": the side the running lane is on. A lane reads it only
    where it must (device-resident inputs, a saved file the side loads),
    never to choose what it computes. Outside a sided call (a lane called
    directly with the package) it is the installation's own side."""
    current = _verify_device().current_side()
    if current is not None:
        return current
    ml = sys.modules.get("mojolearn")
    return "cpu" if ml is None or str(ml.vendor()) == "cpu" else "gpu"


def _side_vendor(ml):
    """The backend name the running side's compiled read-backs report:
    "cpu" on the CPU side, the installation's GPU vendor on the GPU side."""
    return "cpu" if _lane_side() == "cpu" else str(ml.vendor())


def gpu_side_available(ml):
    """True when this installation has a GPU side (an installation fact)."""
    return _verify_device().gpu_available(ml)


def device_view(ml, side, name=None):
    """The package as lane `name` sees it on `side`: every public class and
    computing function bound to device=`side`, resolved once and cached. A
    one-sided lane's view does not refuse callables without `device` (its
    single side keeps the driver's own arguments, such as `devices=`)."""
    vd = _verify_device()
    if isinstance(ml, vd.DeviceView):
        ml = ml._module
    return vd.view(ml, side, strict=name is None or one_sided(name) is None)


# REMOVED (lane p090n-sambafix, 2026-12-01): the table of lanes whose CPU side was not part of a GPU installation
# (their CPU cells read an "n/a:" value naming the GPU install, verified on the CPU-only install instead) and its
# reader. Its only members were the seven SambaStack lanes, removed with SambaStack (docs/TOMBSTONES.md SAMBA); every
# lane now runs both sides in one installation. Recoverable at lane/p090n-sambafix's parent.


def call_lane(name, ml, side, X, yc, yr, Xh=None):
    """`LANES[name]` on `side`, in this process, through the device view.
    Returns (fit, view). Raises OneSidedAbsent when the lane has no such side
    (declared one-sided, or a side this installation does not carry)."""
    na = one_sided_na(name, side)
    if na is not None:
        raise OneSidedAbsent(na)
    bound = device_view(ml, side, name)
    with _verify_device().side(side):
        return LANES[name](bound, X, yc, yr, Xh), bound


#: BASE FITS REUSED IN THIS PROCESS (lane light-fixtures, 2026-12-02). A `<base>-score` or `-methods` lane asks
#: its base lane's fitted estimator through `_base_fit("<base>", ...)` and digests one more method of it; until
#: now it re-ran the base lane in full, so every such cell paid the base fit twice in one process (about 14 s a
#: column-cell on the MI325X gate across the 65 reuse sites). The base lane's own cell now leaves its Fit here,
#: keyed by the base, the side and the digest of the exact inputs (X, both targets, the held-out rows) taken
#: BEFORE the call, and the reusing lane takes it when the key matches; otherwise it runs the base lane itself.
#: The fit is a deterministic function of that key (the identity contract), so the bytes are the same either
#: way; nothing is reused across processes, sides or inputs. Bases are found from the lanes' code (a function
#: that calls `_base_fit` names its base as a string constant), so a fragment registers nothing.
_BASE_FITS = {}
_BASE_FIT_CAP = 512
_REUSED_BASES = [None, None]


def _reused_bases():
    """The lane names some lane passes to `_base_fit`, derived once per LANES table."""
    if _REUSED_BASES[0] is not LANES or _REUSED_BASES[1] is None:
        out = set()
        for fn in LANES.values():
            code = getattr(fn, "__code__", None)
            if code is not None and "_base_fit" in code.co_names:
                out.update(c for c in code.co_consts if isinstance(c, str) and c in LANES)
        _REUSED_BASES[:] = [LANES, frozenset(out)]
    return _REUSED_BASES[1]


def _bases_first(names):
    """NAMES in their order, except that a lane calling `_base_fit` on a base also in NAMES runs right after that
    base (and its earlier reusers): the base's own cell leaves the Fit the reuser takes. A base absent from NAMES
    changes nothing. Stable otherwise; tools/identity_wheel_record.py keeps a base and its reusers in one chunk."""
    names = list(names)
    present = set(names)
    bases = {}
    for n in names:
        code = getattr(LANES.get(n), "__code__", None)
        if code is not None and "_base_fit" in code.co_names:
            bases[n] = {c for c in code.co_consts if isinstance(c, str) and c in present and c != n}
    out, done, waiting = [], set(), []
    for n in names:
        waiting.append(n)
        moved = True
        while moved:
            moved = False
            for w in list(waiting):
                if bases.get(w, set()) <= done:
                    out.append(w)
                    done.add(w)
                    waiting.remove(w)
                    moved = True
    return out + waiting


def _base_key(name, X, yc, yr, Xh):
    return (name, _lane_side(), _h(X, yc, yr) + ("" if Xh is None else _h(Xh)))


def _remember_base(key, fit):
    if len(_BASE_FITS) >= _BASE_FIT_CAP:
        _BASE_FITS.pop(next(iter(_BASE_FITS)))      # oldest first; a later reuser refits
    _BASE_FITS[key] = fit


def _base_fit(name, ml, X, yc, yr, Xh=None):
    """`LANES[name](ml, X, yc, yr, Xh)`, or the same Fit this process already computed for exactly these inputs on
    this side (see _BASE_FITS)."""
    key = _base_key(name, X, yc, yr, Xh)
    fit = _BASE_FITS.get(key)
    if fit is None:
        fit = LANES[name](ml, X, yc, yr, Xh)
        _remember_base(key, fit)
    return fit


class OneSidedAbsent(Exception):
    """The lane is declared one-sided and this is its missing side; `args[0]`
    is the `n/a:` value every part of the cell reads."""


@contextmanager
def on_side(side):
    """Probes of a fit run on the fit's side (a reload, an inference class)."""
    with _verify_device().side(side):
        yield side


class Fit(dict):
    """A lane's answer. It IS the training-row parts dict, hashed exactly as
    it has always been (the train column), and it carries the fitted
    estimator and the held-out probe as attributes so the SAME fit answers
    the infer and model columns. `probe` is either a callable taking an
    estimator and returning the arrays to hash on the held-out rows, or an
    `n/a:<reason>` string for an estimator with no out-of-sample method.
    `checks/gbdt_sub_byte_identity_check.py` calls a lane with four
    arguments and reads only the dict; that contract is unchanged."""
    est = None
    probe = "n/a:function"
    #: An `n/a:<reason>` for the model column of a lane whose saved file
    #: holds only what the lane passed in (lane/inference-embedding-ivf-
    #: cholesky, 2026-09-15): the Embedding table is the caller's weight, so
    #: its file hash is not arithmetic and no host sabotage can move it. The
    #: saved-table lookup is tools/classical_host_gate.py's embedding lane.
    model_na = None


class NumericalMismatch(AssertionError):
    """A completed numerical result disagrees with an independent oracle.

    Keep the measured parts for negative-control evidence while still failing
    ordinary callers and reference admission. This is not an exception waiver.
    """
    def __init__(self, message, parts):
        super().__init__(message)
        self.parts = dict(parts)


#: lane/catboost-parity (2026-09-19): GradientBoosting's SymmetricTree
#: defaults became CatBoost's GPU learner's (1000 iterations, the auto
#: learning rate, random_strength 1.0, the Bayesian bootstrap and the
#: small-iteration leaf count), and the adapters inherit them. Every GBDT lane
#: below was recorded under the EARLIER defaults, so each one now passes that
#: configuration explicitly through `_gbdt`: a default flip must never move a
#: recorded cell. What a lane already passes is kept. The leaf count is
#: pinned only for the losses whose own default is not 1 (the only ones the
#: small-iteration rule changes, catboost_options.cpp:120-240).
_GBDT_LEGACY_LEAF_ITERATIONS = {"Logloss": 10, "CrossEntropy": 10, "Poisson": 10,
                                "Tweedie": 20, "Expectile": 5, "PairLogit": 10}


def _gbdt_legacy_kw(cls, kw):
    """`kw` with the pre-2026-09-19 GBDT defaults filled in where absent."""
    out = dict(kw)
    name = getattr(cls, "__name__", "")
    loss = out.get("loss", {"GradientBoostingClassifier": "Logloss",
                            "GradientBoostingRegressor": "RMSE"}.get(name, "RMSE"))
    out.setdefault("learning_rate", 0.03)
    out.setdefault("random_strength", 0.0)
    out.setdefault("bootstrap_type", "No")
    if name in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
        out.setdefault("l2_leaf_reg", 3.0)
    if (out.get("grow_policy", "SymmetricTree") == "SymmetricTree"
            and "leaf_estimation_iterations" not in out
            and "leaf_estimation_method" not in out
            and loss in _GBDT_LEGACY_LEAF_ITERATIONS):
        out["leaf_estimation_iterations"] = _GBDT_LEGACY_LEAF_ITERATIONS[loss]
    if loss in ("MAE", "Quantile", "MAPE"):
        # unset resolved False for these three until 2026-09-19, when their
        # CalcSampleQuantile constant landed and unset became their True
        out.setdefault("boost_from_average", False)
    return out


def _gbdt(cls, **kw):
    """`cls(**kw)` under the configuration the GBDT lanes were recorded at."""
    return cls(**_gbdt_legacy_kw(cls, kw))


def _fit(parts, est=None, probe="n/a:function", model_na=None):
    f = Fit(parts)
    f.est = est
    f.probe = probe
    f.model_na = model_na
    return f


def _saved_fields(est, *keys):
    """Arrays `keys` of the file the estimator's public `save` writes (an
    `.npz`), copied out. Where a lane hashed a fitted value the estimator
    keeps only as private state (a resolved gamma, normalize_y's mean and
    scale), it reads the same float from the saved model, whose bytes are
    the public record of that state."""
    with tempfile.TemporaryDirectory(prefix="ib-saved-") as d:
        path = os.path.join(d, "model.npz")
        est.save(path)
        with np.load(path, allow_pickle=False) as z:
            return tuple(np.array(z[k]) for k in keys)


def _synthetic_bpe(ml):
    """The synthetic 512-rank vocabulary through the public constructor
    `BpeTokenizer.from_token_bytes`, where the lanes called the private
    `BpeTokenizer._synthetic()` (which is that call plus a source label; the
    identity, ids and bytes do not depend on the label). The token list is the
    verify fixture `_tokenizer_synthetic.vocabulary()`."""
    from mojolearn._tokenizer_synthetic import vocabulary
    return ml.tokenizer.BpeTokenizer.from_token_bytes(vocabulary())


#: What each neural model was BUILT FROM, by object: id -> (object, arguments).
#: A block or a LanguageModelInference copies its weights once at construction
#: and exposes no public read of them, so the harness keeps the public
#: arguments it gave the constructor. `_neural_inference` and `_long_byte_lm`
#: rebuild a model from these (the inference classes take the same
#: constructor arguments), where they read the private `_W_NAMES`/`_w`,
#: `_parameters`, `_threaded` and `_threads`. The object is held so its id
#: is never reused while the entry exists.
#: ONE CELL'S MODELS ONLY (lane verify-speed-2, 2026-11-28): every lookup is
#: made by the cell that built the object (its lane body and that cell's
#: probe, batch and protocol parts), so the cell loop empties this at the end
#: of every cell (`_end_cell`). It was never emptied: each block, session and
#: LanguageModelInference a neural cell built, with its device weights,
#: caches and session buffers, stayed alive to the end of the process, so a
#: record worker grew with every neural cell it ran (one Apple record worker
#: of 2026-11-27 reached 10.06 GB on the 16 GB laptop while the other two held
#: 1.9 and 2.2 GB, and the window server hung).
_BUILT = {}


def _built(obj, **args):
    """Record the public constructor arguments of `obj`; return `obj`."""
    _BUILT[id(obj)] = (obj, args)
    return obj


def _built_args(obj):
    entry = _BUILT.get(id(obj))
    if entry is None or entry[0] is not obj:
        raise RuntimeError(f"identity_break: {type(obj).__name__} was not built through _built, so its "
                           "constructor arguments are unknown (no private weight read)")
    return entry[1]


def _end_cell():
    """Release what one cell kept alive past its own frame: the models `_built` recorded for it. Called by the cell
    loop after every computed cell, so a worker's memory does not grow with the number of cells it has run."""
    _BUILT.clear()


def _end_lane():
    """After a lane's last fixture: collect the reference cycles its fits left (an estimator and its native owner
    can hold each other), so their device buffers are freed now and not at a collection the Python heap's own
    allocation counts would trigger much later. Once a lane, not once a cell: a full collection costs tens of
    milliseconds, and the cycles of nine cells of one lane are bounded."""
    import gc
    gc.collect()


def _labels_and_proba(m, X):
    """The two public classifier views, `predict` and `predict_proba`, in
    that order. Two public calls (two forest traversals) where the harness
    used the estimators' private one-traversal `_predict_with_proba`: verify
    asks what a user can ask, and the labels are the same bytes (`predict`
    is the first-max decode of `predict_proba`)."""
    return m.predict(X), m.predict_proba(X)


# ---------------------------------------------------------------- lanes
# One per PUBLIC estimator, plus linalg and metrics. Each returns a hash of
# the things a user would read back, plus the fitted estimator and what to
# ask it on the held-out rows `Xh`. The held-out slice sizes mirror the
# training-row slice sizes the train column already uses, so the infer
# column costs what the train column costs.

@lane("rf-clf")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RandomForestClassifier(n_estimators=16, max_depth=8, random_state=7).fit(X, yc)
    predict, proba = _labels_and_proba(m, X)
    return _fit(dict(predict=_h(predict), proba=_h(proba)),
                m, lambda e: _labels_and_proba(e, Xh))


@lane("rf-reg")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RandomForestRegressor(n_estimators=16, max_depth=8, random_state=7).fit(X, yr)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("et-clf")
def _(ml, X, yc, yr, Xh=None):
    m = ml.ExtraTreesClassifier(n_estimators=16, max_depth=8, random_state=7).fit(X, yc)
    # a float64 Fortran-order copy takes the column-major fit entry (et_classifier_fit_export)
    mf = ml.ExtraTreesClassifier(n_estimators=4, max_depth=8, random_state=7).fit(
        np.asfortranarray(X[:2000], dtype=np.float64), yc[:2000])
    predict, proba = _labels_and_proba(m, X)
    return _fit(dict(predict=_h(predict), proba=_h(proba), colmajor=_h(mf.predict_proba(X))),
                m, lambda e: _labels_and_proba(e, Xh))


@lane("et-reg")
def _(ml, X, yc, yr, Xh=None):
    m = ml.ExtraTreesRegressor(n_estimators=16, max_depth=8, random_state=7).fit(X, yr)
    # a float64 Fortran-order copy takes the column-major fit entry (et_regressor_fit_export)
    mf = ml.ExtraTreesRegressor(n_estimators=4, max_depth=8, random_state=7).fit(
        np.asfortranarray(X[:2000], dtype=np.float64), yr[:2000])
    return _fit(dict(predict=_h(m.predict(X)), colmajor=_h(mf.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("et-clf-weighted")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight through the weighted ExtraTrees classifier (lane
    sk-kernels): fixed-point row weights in the class tallies."""
    w = _hw((X.shape[0],), "et-clf-weighted:sample_weight", 0.5, 1.5)
    m = ml.ExtraTreesClassifier(n_estimators=16, max_depth=8, random_state=7).fit(X, yc, sample_weight=w)
    predict, proba = _labels_and_proba(m, X)
    return _fit(dict(predict=_h(predict), proba=_h(proba)),
                m, lambda e: _labels_and_proba(e, Xh))


@lane("et-reg-weighted")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight through the weighted ExtraTrees regressor (lane
    sk-final): the quantized w*y and weight sums, leaves Z / W."""
    w = _hw((X.shape[0],), "et-reg-weighted:sample_weight", 0.5, 1.5)
    m = ml.ExtraTreesRegressor(n_estimators=16, max_depth=8, random_state=7).fit(X, yr, sample_weight=w)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("gbdt-symmetric")
def _(ml, X, yc, yr, Xh=None):
    """Plus `borders254` (lane/ordered-speed, 2026-09-29): the same fit at
    254 borders, the board's and CatBoost CPU's count. Above 128 borders a
    two-stat one-byte block takes the FUSED 8-bit histogram arm, which no
    lane reached at the default 128: on the M2 Pro that arm wrote nothing at
    512 threads, every one-byte column read 0.0 and the Metal fit parted
    from its CPU column at depth 1 (taxi, AUC 0.556 vs 0.610), with every
    identity lane green. A fixture column with fewer than 129 distinct
    values quantizes to fewer borders and does not reach the arm."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. 4000 rows keep every float column far
    # above the 255 distinct values borders254 needs, the root leaf above
    # GATHER_INPLACE_SIZE 1024 (split_points.mojo:829, both reorder arms) and
    # two BK_CHUNK 2048 partials, the second ragged (bin_keyed_stats.mojo:62).
    # gbdt-symmetric-eval's `m` is this fit and must stay the same shape.
    rows, trees = 4000, 8
    X, yc = X[:rows], yc[:rows]
    m = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="Logloss").fit(X, yc)
    w = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="Logloss",
              border_count=254).fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X)),
                     borders254=_h(w.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


#: every GBDT_EVAL_FLIP_EVERY-th held-out label is flipped for the
#: gbdt-symmetric-eval detector and shrink fits (see that lane)
GBDT_EVAL_FLIP_EVERY = 5


def gbdt_eval_noisy_labels(y):
    """`y` (0/1 int labels) with rows 0, 5, 10, ... flipped: the same bytes on
    every column, no RNG. Label noise the trees cannot learn from the
    features, so the held-out loss turns once the margins overshoot."""
    out = np.asarray(y).copy()
    out[::GBDT_EVAL_FLIP_EVERY] = 1 - out[::GBDT_EVAL_FLIP_EVERY]
    return out


@lane("gbdt-symmetric-eval")
def _(ml, X, yc, yr, Xh=None):
    """The symmetric Logloss fit WITH A HELD-OUT SET: their test cursor, the
    held-out curve, the Iter detector and `use_best_model`
    (lane/close-no-cpu-path-gbdt, 2026-09-20; the CPU route is
    gbdt/host/gbdt_oracle_eval.mojo, which closed the last Plain arm that
    refused an eval set by name). The eval set is the lane's own held-out
    slice with its labels.

    THREE FITS, AND THE SECOND TWO HAVE A SHAPE OF THEIR OWN FOR A REASON.

    `m` is gbdt-symmetric's fit exactly (its rows, its 8 depth-6 trees at
    `_gbdt`'s recorded options) plus an eval set, with the detector off and
    `use_best_model` off. Its `predict` and `proba` must therefore be
    gbdt-symmetric's, bit for bit, on every column: an eval set does not
    reach the learn cursor, the borders, the splits or the leaves on the
    Plain doc-parallel path, and if it ever does, the two lanes disagree.
    What is new in it is `test_loss_curve` alone.

    `od` and `sh` run 30 depth-7 trees at learning_rate 1.8 because AT THE
    RECORDED SHAPE THE DETECTOR NEVER FIRES AND THE SHRINK NEVER CUTS. That
    was measured, not assumed: at 20 depth-6 trees and rate 0.03 the
    held-out curve is still falling at the last tree on all nine fixtures,
    so `od` and `sh` came out byte-identical to `m` and the whole
    detector-and-shrink half of this lane was REACHED BUT INERT -- it hashed
    something, and it would have hashed the same something with the
    detector deleted. The sabotage arm proved it: under
    -D MOJOLEARN_GBDT_EVAL_SABOTAGE=1 the two curve parts moved on all nine
    fixtures and `od_stopped`, `od_best_iteration`, `shrunk_predict` and
    `shrunk_proba` did not move at all. The shape below overfits on purpose,
    and the two asserts are what keep it overfitting: a change that makes
    the curve monotone again reads REFUSED on this lane rather than passing
    with nothing measured.

    `od` and `sh` score a NOISY copy of the held-out labels: every fifth
    label flipped (`gbdt_eval_noisy_labels`). The fixture labels are a
    deterministic rule of columns 3 and 4, so a fit that learns the rule
    generalizes and the held-out curve has no reason to turn; on `ties`
    (a 6 x 6 grid of cells shared by both draws) it never does. With a
    fifth of the held-out labels wrong, every tree that grows the margins
    past the best calibrated value raises the held-out loss, so the curve
    has a minimum before the last tree on every fixture by construction,
    not by the learning rate's luck. `m` keeps the clean labels."""
    # 2026-11-05 (lane/slow-verification-lanes): 20000 training and 20000 eval
    # rows -> 4000 and 4000, `m` at gbdt-symmetric's 8 trees (the two lanes must
    # stay one fit). The overfitting shape below is kept as measured; fewer rows
    # overfit sooner, and the two asserts still refuse a fixture on which the
    # detector or the shrink goes inert.
    rows = 4000
    X, yc = X[:rows], yc[:rows]
    ych = labels_for(Xh, HELDOUT_SEED)[0][:rows]
    Xe = Xh[:rows]
    base = dict(n_estimators=8, max_depth=6, loss="Logloss")
    m = _gbdt(ml.GradientBoosting, use_best_model=False, **base).fit(
        X, yc, eval_set=(Xe, ych))
    # The overfitting shape. Measured at 20000 rows to fire and cut on all
    # nine fixtures with the clean held-out labels; at 4000 rows (the
    # 2026-11-05 shrink, never measured at that size before the 0.8.66
    # freeze bc4ecd4518) `ties` never fired and `denormal` never cut, on
    # NVIDIA, AMD, Apple and the CPU alike. The noisy held-out labels make
    # the turn structural (docstring above). 2026-11-08,
    # lane/fix-gbdt-symmetric-eval-detector.
    stop = dict(n_estimators=30, max_depth=7, loss="Logloss",
                learning_rate=1.8, l2_leaf_reg=3.0)
    ycn = gbdt_eval_noisy_labels(ych)
    od = _gbdt(ml.GradientBoosting, od_type="Iter", od_wait=2,
               use_best_model=False, **stop).fit(X, yc, eval_set=(Xe, ycn))
    sh = _gbdt(ml.GradientBoosting, use_best_model=True,
               best_model_min_trees=3, **stop).fit(X, yc, eval_set=(Xe, ycn))
    if not od.stopped_early_ or len(od.test_loss_curve_) >= stop["n_estimators"]:
        raise RuntimeError(
            "gbdt-symmetric-eval: the Iter detector did not fire (trees="
            + str(len(od.test_loss_curve_)) + " of " + str(stop["n_estimators"])
            + ", stopped_early_=" + str(od.stopped_early_) + "). The detector"
            " half of this lane would hash the same bytes as the fit without"
            " one, which is not a measurement; retune the overfitting shape"
            " rather than record this.")
    sh_curve = np.asarray(sh.test_loss_curve_, dtype=np.float64)
    sh_cut = int(np.argmin(sh_curve)) + 1
    if not 0 < sh_cut < len(sh_curve):
        raise RuntimeError(
            "gbdt-symmetric-eval: ShrinkToBestIteration did not cut (argmin+1="
            + str(sh_cut) + " of " + str(len(sh_curve)) + " trees). Same"
            " problem as above, on the shrink instead of the detector.")
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X)),
                     test_loss_curve=_h(np.asarray(m.test_loss_curve_, dtype=np.float64)),
                     learn_loss_curve=_h(np.asarray(m.loss_curve_, dtype=np.float64)),
                     best_iteration=_h(np.asarray([m.best_iteration_], dtype=np.int64)),
                     od_predict=_h(od.predict(X)),
                     od_test_loss_curve=_h(np.asarray(od.test_loss_curve_, dtype=np.float64)),
                     od_learn_loss_curve=_h(np.asarray(od.loss_curve_, dtype=np.float64)),
                     od_stopped=_h(np.asarray([od.stopped_early_, len(od.test_loss_curve_)], dtype=np.int64)),
                     od_best_iteration=_h(np.asarray([od.best_iteration_, sh.best_iteration_], dtype=np.int64)),
                     shrunk_predict=_h(sh.predict(X)),
                     shrunk_proba=_h(sh.predict_proba(X)),
                     shrunk_test_loss_curve=_h(sh_curve)),
                sh, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-depthwise")
def _(ml, X, yc, yr, Xh=None):
    m = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, grow_policy="Depthwise",
                            loss="Logloss").fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("gbdt-lossguide")
def _(ml, X, yc, yr, Xh=None):
    m = _gbdt(ml.GradientBoosting, n_estimators=20, max_leaves=32, grow_policy="Lossguide",
                            loss="Logloss").fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("gbdt-class-weights")
def _(ml, X, yc, yr, Xh=None):
    """Logloss with a class weight OFF the fixed-point grid (1.3101..., the
    bench board's gbm-bench scale_pos_weight on taxi), l2 1: one
    SymmetricTree fit (random strength 1, no bootstrap, the board's
    settings), one Depthwise and one Lossguide. The weighted fits are the
    ones whose weight plane `snap_weights_to_grid_kernel` puts on an exact
    dyadic grid (lane/sym-quality, 2026-09-29); every unit-weight lane above
    is untouched by it. The CPU column trains binary class_weights since
    2026-10-03 (lane/fix-cpu-column2: the weight column through the host
    search planes, WeightsCpu and the leaf oracle)."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. Lossguide still fills max_leaves=32 on
    # 1500 rows (gbdt-lossguide-newtoncosine's floor). 4000 rows keep the root
    # leaf above GATHER_INPLACE_SIZE 1024 (split_points.mojo:829, both reorder
    # arms) and two BK_CHUNK 2048 partials, the second ragged
    # (bin_keyed_stats.mojo:62); the tree count is not what this lane checks.
    rows, trees = 4000, 8
    X, yc = X[:rows], yc[:rows]
    cw = [1.0, 1.3101271632087197]
    parts, first = {}, None
    for policy, kw in (("SymmetricTree", dict(max_depth=6, random_strength=1.0, bootstrap_type="No")),
                       ("Depthwise", dict(max_depth=6)),
                       ("Lossguide", dict(max_leaves=32))):
        m = _gbdt(ml.GradientBoosting, n_estimators=trees, grow_policy=policy, loss="Logloss",
                  l2_leaf_reg=1.0, class_weights=cw, **kw).fit(X, yc)
        parts[policy] = _h(m.predict(X))
        first = first or m
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-multiclass-offgrid")
def _(ml, X, yc, yr, Xh=None):
    """MultiClass with class weights OFF every dyadic grid, the weighted fit
    the CPU column carries (gbdt/host/gbdt_oracle_multiclass.mojo restates
    `snap_weights_to_grid_kernel`); gbdt-multiclass's [1, 2, 0.5] is on the
    grid and does not reach the snap's rounding (lane/sym-quality)."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. All three median-split classes stay
    # present on every prefix. 4000 rows keep the root leaf above
    # GATHER_INPLACE_SIZE 1024 (split_points.mojo:829, both reorder arms) and
    # two BK_CHUNK 2048 partials, the second ragged (bin_keyed_stats.mojo:62);
    # the tree count is not what this lane checks.
    rows, trees = 4000, 8
    X = X[:rows]
    m = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="MultiClass", l2_leaf_reg=1.0,
              class_weights=[1.0, 1.3101271632087197, 0.7]).fit(X, _three_class_centered(X))
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-rmse")
def _(ml, X, yc, yr, Xh=None):
    m = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, loss="RMSE").fit(X, yr)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


#: The six non-default `feature_border_type`s (lane/catboost-parity); the
#: default, GreedyLogSum, is every other GBDT lane's border search.
_GBDT_BORDER_TYPES = ("Median", "Uniform", "UniformAndQuantiles", "MaxLogSum",
                      "MinEntropy", "GreedyMinEntropy")


@lane("gbdt-ordered")
@floor(rows=(5000, "5000 rows is where CatBoost's fold size reaches its min_fold_size arm "
                   "(gbdt/methods/dynamic_boosting_folds.mojo:459-464: below 5000 it is docCount/50, "
                   "below 500 it is the 1-document cliff), so the Ordered fold structure this lane "
                   "hashes is the one a real fit trains; set 2026-11-05, lane/slow-verification-lanes."))
def _(ml, X, yc, yr, Xh=None):
    """GradientBoosting(boosting_type='Ordered') at the recorded GBDT
    configuration of `_gbdt` (no bootstrap, no score noise): a Logloss fit
    (their four permutations, ten Newton steps per leaf) with an eval set,
    the Iter detector at wait 5 and use_best_model (their test cursor), and
    an RMSE fit (boost_from_average on, as their unset default), 8 trees of
    depth 6 each. The fold structure search, every (permutation, fold)
    cursor and the estimation permutation reach the train column through both
    fits' predictions and learn curves and the Logloss fit's held-out curve."""
    # 2026-11-05 (lane/slow-verification-lanes): 20000 training and eval rows x
    # 20 trees -> 6000 x 8. 6000 rows sit above the floor's 5000, so the fold
    # size is min_fold_size and the permutation block stays 1
    # (ordered_plan.mojo:40, below 50000); the tree count is not the point.
    rows = 6000                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]
    ych = labels_for(Xh, HELDOUT_SEED)[0][:rows]
    Xe = Xh[:rows]
    trees = 8
    m = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="Logloss",
              boosting_type="Ordered", od_type="Iter", od_wait=5
              ).fit(X, yc, eval_set=(Xe, ych))
    r = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="RMSE",
              boosting_type="Ordered").fit(X, yr)
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X)),
                     test_loss_curve=_h(np.asarray(m.test_loss_curve_, dtype=np.float64)),
                     best_iteration=_h(np.asarray([m.best_iteration_], dtype=np.int64)),
                     rmse=_h(r.predict(X)),
                     rmse_loss_curve=_h(np.asarray(r.loss_curve_, dtype=np.float64))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-ordered-bayesian-noise")
@floor(rows=(5000, "the Ordered fold size is min_fold_size only from 5000 rows up "
                   "(gbdt/methods/dynamic_boosting_folds.mojo:459-464, docCount/50 below it), and the "
                   "Bayesian bootstrap and score noise here ride those folds; set 2026-11-05, "
                   "lane/slow-verification-lanes."))
def _(ml, X, yc, yr, Xh=None):
    """Ordered boosting at CatBoost's GPU defaults for the parts `_gbdt`
    pins elsewhere: the Bayesian bootstrap at temperature 1 on the quality
    slices and random_strength 1.0 with its model-length decay, one Logloss
    fit of 8 depth-6 trees with a NewtonCosine twin (Newton weights in the
    search planes). The learning rate is pinned to 0.03 and the leaf count to
    Logloss's ten, so the lane moves only with the bootstrap and the noise."""
    # 2026-11-05 (lane/slow-verification-lanes): 20000 rows x 20 trees -> 6000 x
    # 8, above the floor's 5000; eight trees still carry the noise's
    # model-length decay across trees.
    rows = 6000                                  # FLOORED, see @floor above
    X, yc = X[:rows], yc[:rows]
    kw = dict(n_estimators=8, max_depth=6, loss="Logloss", boosting_type="Ordered",
              learning_rate=0.03, leaf_estimation_iterations=10)
    m = ml.GradientBoosting(**kw).fit(X, yc)
    nc = ml.GradientBoosting(score_function="NewtonCosine", **kw).fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X)), newton_cosine=_h(nc.predict(X))),
                m, lambda e: (e.predict(Xh),))


#: The columns `gbdt-binary-columns` turns into 0/1 flags: five, so the
#: BinaryFeatures block spans two nibbles of its word (feature 4 of the block
#: is the first of the second nibble), none of them the three columns the
#: `denormal` fixture perturbs.
_GBDT_BINARY_COLUMNS = (3, 5, 6, 8, 9)


def _gbdt_binary_columns(X):
    """`X` with `_GBDT_BINARY_COLUMNS` replaced by the top mantissa bit of
    each value (float32 0.0 / 1.0: 1.0 when |x| lies in [1.5, 2) times a
    power of two). A function of the VALUE alone, so the held-out rows and
    the batch slices are cut by the same rule with no training statistic to
    carry, and it keeps both values on every fixture: a median or a sign
    threshold would not (`negative` has no positive value, `wide` scales
    column 3 below 1, `ties` holds the integers 0 to 5, of which 3 alone has
    the bit). Each such column quantizes to exactly one border, the
    BinaryFeatures histogram policy; the lane refuses a fixture on which one
    does not."""
    X = np.array(X, dtype=np.float32, copy=True)
    for c in _GBDT_BINARY_COLUMNS:
        bits = np.ascontiguousarray(X[:, c]).view(np.uint32)
        X[:, c] = ((bits >> np.uint32(22)) & np.uint32(1)).astype(np.float32)
    return X


@lane("gbdt-binary-columns")
@floor(rows=(5000, "four of this lane's six fits are Ordered, whose fold size is min_fold_size only "
                   "from 5000 rows up (gbdt/methods/dynamic_boosting_folds.mojo:459-464, docCount/50 "
                   "below it), so the Ordered fold arm's binary histograms run on real folds; set "
                   "2026-11-05, lane/slow-verification-lanes."))
def _(ml, X, yc, yr, Xh=None):
    """Five columns with exactly ONE border each (0/1 flags,
    `_gbdt_binary_columns`), the BinaryFeatures histogram policy
    (perf/gbdt-host-one-border, 2026-09-22). No other lane's fixture
    quantizes a column to one border, so until this lane the binary
    histograms (`hist_binary.mojo` on the Plain searcher,
    `pointwise_hist2_binary.mojo` on the Ordered fold arm) reached no cell
    and the CPU host binding refused such a column by name. The labels are
    the fixture's with the flags folded in (below), so the flags decide
    splits.

    The fits are the configurations the small-pool host route took before
    lane hr-gbdt-small deleted it: Plain and Ordered, Logloss and
    RMSE, at `_gbdt`'s recorded options, `trees` depth-6 trees each; the Ordered
    RMSE fit again at CatBoost's GPU defaults for the bootstrap and the
    noise (Bayesian, random_strength 1), which is what an unset
    `GradientBoosting()` of 500 trees or more trains below 50,000 rows; and
    OrderedRMSE, whose host restatement shares the Ordered fold arm. The
    model and held-out columns read the Ordered Logloss fit."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 6000 x 8 per fit. 6000 rows sit above the floor's
    # 5000 (the Ordered fold arm), keep the root leaf above GATHER_INPLACE_SIZE
    # 1024 (split_points.mojo:829) and both flag values on every fixture (the
    # refusal below still checks); the tree count is not what this lane checks.
    rows = 6000                                  # FLOORED, see @floor above
    trees = 2                                    # lane verify-light-1, 2026-11-28: was 8 (11 s a cell on Apple);
    # lane fixtures-light-2, 2026-11-29: 2 (was 4): leaf_ulp and ordered_prefix (every fold's estimation prefix)
    # fault bodies tree one runs; tree two keeps a later tree; rows (the floor) unchanged
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]
    X = _gbdt_binary_columns(X)
    Xh = None if Xh is None else _gbdt_binary_columns(Xh)
    for c in _GBDT_BINARY_COLUMNS:
        if np.unique(X[:, c]).size != 2:
            raise RuntimeError(
                "gbdt-binary-columns: column " + str(c) + " is not two-valued"
                " on this fixture, so it would not quantize to one border and"
                " the lane would not reach the binary histograms")
    # the flags DECIDE the fits, so a wrong binary histogram moves a split
    # rather than a score nobody takes: the class label is flipped where
    # flag 5 is set, and the regression target gains two flags' steps
    # (elementwise float32, no BLAS, the same bytes on every box)
    yc = (np.asarray(yc, dtype=np.int32) ^ X[:, 5].astype(np.int32)).astype(np.int32)
    yr = (np.asarray(yr, dtype=np.float32) + np.float32(1.5) * X[:, 3]
          - np.float32(1.0) * X[:, 8]).astype(np.float32)
    pc = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="Logloss",
               boosting_type="Plain").fit(X, yc)
    pr = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="RMSE",
               boosting_type="Plain").fit(X, yr)
    oc = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="Logloss",
               boosting_type="Ordered").fit(X, yc)
    orr = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="RMSE",
                boosting_type="Ordered").fit(X, yr)
    od = ml.GradientBoosting(n_estimators=trees, max_depth=6, loss="RMSE",
                             boosting_type="Ordered", learning_rate=0.03).fit(X, yr)
    perm = np.argsort(_hashed_uniform(X.shape[0], 1, "ordered-permutation").reshape(-1), kind="stable")
    ormse = ml.OrderedRMSE(n_estimators=trees, max_depth=6).fit(X, yr, permutation=perm)
    return _fit(dict(plain_logloss=_h(pc.predict(X), pc.predict_proba(X)),
                     plain_rmse=_h(pr.predict(X)),
                     plain_curves=_h(np.asarray(pc.loss_curve_, dtype=np.float64),
                                     np.asarray(pr.loss_curve_, dtype=np.float64)),
                     ordered_logloss=_h(oc.predict(X), oc.predict_proba(X)),
                     ordered_rmse=_h(orr.predict(X)),
                     ordered_curves=_h(np.asarray(oc.loss_curve_, dtype=np.float64),
                                       np.asarray(orr.loss_curve_, dtype=np.float64)),
                     ordered_defaults=_h(od.predict(X)),
                     ordered_rmse_estimator=_h(ormse.predict(X))),
                oc, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-catboost-defaults")
def _(ml, X, yc, yr, Xh=None):
    """The SymmetricTree defaults this implementation takes from CatBoost's
    GPU learner (catboost 1.2.10), everything unset but the tree count and
    the loss: the auto learning rate off the GPU coefficient rows (read back
    as `learning_rate_`), the Bayesian bootstrap at temperature 1,
    random_strength 1 with its model-length decay, and the small-iteration
    leaf rule (one Newton step below 200 trees and 20 features). 8 trees,
    Plain (below 500 trees), Logloss, and the same fit through
    GradientBoostingClassifier, which defers every default. At 8 trees the
    auto rate is capped at 0.5 on every fixture, so a third fit, 50 depth-2
    trees on the first 2000 rows, reads the formula below its cap (0.475 on
    the GPU rows; 0.216 on the CPU rows the sabotage arm swaps in)."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"): the
    # two capped fits go 20000 rows x 20 trees -> 4000 x 8. The GPU Logloss row
    # (python/mojolearn/ensemble.py:275) gives 0.031 * (1000/8) ^0.896 = 2.4 at
    # 4000 rows and 8 trees, still far above the 0.5 cap, and 8 trees are still
    # below the 200-tree one-Newton-step rule. The below-cap fit keeps its
    # measured 2000 rows and 50 depth-2 trees (the prefix of a prefix: its bytes
    # do not move).
    rows, trees = 4000, 8
    X, yc = X[:rows], yc[:rows]
    m = ml.GradientBoosting(n_estimators=trees, loss="Logloss").fit(X, yc)
    c = ml.GradientBoostingClassifier(n_estimators=trees).fit(X, yc)
    a = ml.GradientBoosting(n_estimators=50, max_depth=2, loss="Logloss").fit(X[:2000], yc[:2000])
    lr = np.asarray([m.learning_rate_, a.learning_rate_], dtype=np.float64)
    return _fit(dict(predict=_h(m.predict(X)), learning_rate=_h(lr),
                     classifier_proba=_h(c.predict_proba(X)),
                     auto_rate_fit=_h(a.predict(X[:2000]))),
                m, lambda e: (e.predict(Xh),))


@lane("gbdt-stochastic-arms")
def _(ml, X, yc, yr, Xh=None):
    """The bootstrap and the score noise on every arm a default fit or a
    `bootstrap_type` reaches, Logloss and RMSE (lane/gbdt-cpu-default-parity,
    2026-09-20). 6 trees each, everything else unset. SymmetricTree: the
    default RMSE fit (Bayesian bootstrap, random_strength 1, its leaves read
    off the bootstrapped planes), the same through GradientBoostingRegressor,
    and Bernoulli and No for both losses (No keeps the noise). Depthwise and
    Lossguide: RMSE at the policy defaults, the Bayesian and Bernoulli
    bootstraps for both losses, and Depthwise with random_strength 1 under
    the Bayesian bootstrap. Then the ten pointwise losses at their defaults
    (Bayesian bootstrap, random_strength 1), four trees each. Poisson keeps
    ten leaf iterations so its backtracking can handle the wide fixture's
    large counts; the small-fit one-step shortcut overflows on both devices.
    The first 4000 rows of the fixture."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # rows stay 4000; 20 trees -> 6 per arm and 8 -> 4 per pointwise loss. On
    # the Apple column a fit costs per tree, not per row, and this lane runs 28
    # fits. Six trees still sample six bootstraps and six points of the score
    # noise's model-length decay; every arm and loss is kept.
    rows = 4000
    trees, loss_trees = 6, 4
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]
    m = ml.GradientBoosting(n_estimators=trees, loss="RMSE").fit(X, yr)
    reg = ml.GradientBoostingRegressor(n_estimators=trees).fit(X, yr)
    parts = dict(predict=_h(m.predict(X)), regressor=_h(reg.predict(X)))
    curves = [np.asarray(m.loss_curve_, dtype=np.float64)]

    def add(name, y, **kw):
        g = ml.GradientBoosting(n_estimators=trees, **kw).fit(X, y)
        parts[name] = _h(g.predict(X))
        curves.append(np.asarray(g.loss_curve_, dtype=np.float64))

    for loss, y in (("RMSE", yr), ("Logloss", yc)):
        for boot in ("Bernoulli", "No"):
            add("sym-%s-%s" % (loss, boot), y, loss=loss, bootstrap_type=boot)
    for policy in ("Depthwise", "Lossguide"):
        add("%s-RMSE" % policy, yr, loss="RMSE", grow_policy=policy)
        for loss, y in (("RMSE", yr), ("Logloss", yc)):
            for boot in ("Bayesian", "Bernoulli"):
                add("%s-%s-%s" % (policy, loss, boot), y, loss=loss,
                    grow_policy=policy, bootstrap_type=boot)
    for loss, y in (("RMSE", yr), ("Logloss", yc)):
        add("Depthwise-%s-noise" % loss, y, loss=loss, grow_policy="Depthwise",
            bootstrap_type="Bayesian", random_strength=1.0)
    ypos = _pos(yr)
    for loss, kw in (("Quantile", {}), ("MAE", {}), ("LogLinQuantile", {}), ("MAPE", {}),
                     ("Poisson", dict(leaf_estimation_iterations=10)), ("Lq", dict(loss_q=3.0)), ("Expectile", dict(loss_alpha=0.3)),
                     ("Tweedie", dict(loss_variance_power=1.5)), ("Huber", dict(loss_delta=1.0))):
        g = ml.GradientBoosting(n_estimators=loss_trees, loss=loss, **kw).fit(X, ypos)
        parts["sym-%s" % loss] = _h(g.predict(X))
    ce = ml.GradientBoosting(n_estimators=loss_trees, loss="CrossEntropy").fit(X, yc.astype(np.float32))
    parts["sym-CrossEntropy"] = _h(ce.predict(X))
    parts["loss_curves"] = _h(np.concatenate(curves))
    return _fit(parts, m, lambda e: (e.predict(Xh),))


@lane("gbdt-bfa-quantile")
@floor(rows=(5000, "the Ordered fold size is min_fold_size only from 5000 rows up "
                   "(gbdt/methods/dynamic_boosting_folds.mojo:459-464, docCount/50 below it); the lane's Ordered-MAE fit keeps that arm; lane/light-fixtures 2026-12-02"))
def _(ml, X, yc, yr, Xh=None):
    """boost_from_average at CatBoost's default for MAE, Quantile and MAPE
    (unset is True for them since 2026-09-19): the starting point is their
    CalcSampleQuantile constant with the delta adjust
    (`gbdt/metrics/sample_quantile.mojo`, host code the device fit and the
    CPU host path share). Plain MAE, Quantile at alpha 0.25, MAPE, and one
    Ordered MAE fit, 8 trees of depth 4 each."""
    # 6001 rows, not 20000 (2026-12-02, lane/light-fixtures): above the Ordered 5000-row min_fold_size
    # arm and the 4096-row resident staging task (gbdt/resident_model.mojo:187); the knobs are unchanged.
    rows = 6001                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]
    y = _pos(yr)
    parts, first = {}, None
    for name, kw in (("MAE", dict(loss="MAE")),
                     ("Quantile", dict(loss="Quantile", loss_alpha=0.25)),
                     ("MAPE", dict(loss="MAPE")),
                     ("Ordered-MAE", dict(loss="MAE", boosting_type="Ordered"))):
        m = ml.GradientBoosting(n_estimators=8, max_depth=4, learning_rate=0.03,
                                random_strength=0.0, bootstrap_type="No", **kw).fit(X, y)
        parts[name] = _h(m.predict(X))
        first = first or m
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-border-types")
@floor(rows=(2048, "border selection sorts each feature's values with the LSD radix sort only from 2048 "
                   "values up (gbdt/grid_creator/binarization.mojo:366 `_sort_ascending`, the prelude sort "
                   "below), so every border type keeps the radix arm; lane/light-fixtures 2026-12-02"))
def _(ml, X, yc, yr, Xh=None):
    """One symmetric Logloss fit per non-default feature_border_type (8
    trees of depth 4 at 32 borders, the recorded GBDT configuration of
    `_gbdt`), each hashed on the training AND held-out rows, so every
    type's borders reach the train column; the infer, model and batch
    columns probe the Median fit. Border selection is host code shared by
    the device fit and the CPU host path (`select_borders`)."""
    # 2113 rows, not 20000 (2026-12-02, lane/light-fixtures): above the 2048-value radix arm of the border
    # sort, odd so every block size ends partial; types, trees, depth and border count are unchanged.
    rows = 2113                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]
    parts, first = {}, None
    for bt in _GBDT_BORDER_TYPES:
        m = _gbdt(ml.GradientBoosting, n_estimators=8, max_depth=4, border_count=32,
                  loss="Logloss", feature_border_type=bt).fit(X, yc)
        parts[bt] = _h(m.predict(X))
        parts[bt + "-heldout"] = _h(m.predict(Xh))
        first = first or m
    return _fit(parts, first, lambda e: (e.predict(Xh),))


def _km_probe(X, Xh):
    """The k-means lanes' infer probe (2026-09-15). `predict` on the TRAINING
    rows must be `labels_` bit for bit, because it is the fit's own final
    assignment (cluster/estimator.mojo::kmeans_predict and
    cluster/host/kmeans_oracle.mojo::host_kmeans_predict); where it is not,
    the probe raises naming the pair and only the infer cell reads REFUSED.
    `transform` (2026-09-15, cluster/estimator.mojo::kmeans_transform) is
    asked too: each cell is the fused kernel's cell, so `transform(X)` at
    `labels_` must be every training row's minimum bit for bit, and the
    held-out distances are hashed beside the held-out labels.
    Only the held-out rows are hashed, never the training-row output, and
    the train column hashes the fit's own attributes, so no train cell
    moves."""
    def probe(e):
        _same_bytes("predict(X)", e.predict(X), "labels_", e.labels_)
        t = np.asarray(e.transform(X))
        at_label = t[np.arange(t.shape[0]), np.asarray(e.labels_, dtype=np.int64)]
        _same_bytes("transform(X)[i, labels_[i]]", at_label, "transform(X).min(axis=1)", t.min(axis=1))
        return (e.predict(Xh), e.transform(Xh))
    return probe


@lane("kmeans")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KMeans(n_clusters=8, random_state=3).fit(X)
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_)), m, _km_probe(X, Xh))


@lane("knn")
def _(ml, X, yc, yr, Xh=None):
    m = ml.NearestNeighbors(n_neighbors=8).fit(X[:4096])
    d, i = m.kneighbors(X[4096:4160])
    return _fit(dict(dist=_h(d), idx=_h(i)), m, lambda e: e.kneighbors(Xh[:64]))


@lane("knn-clf")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KNeighborsClassifier(n_neighbors=8).fit(X[:4096], yc[:4096])
    # a two-output (C-order 2-D) y: the fit transposes the labels on the device
    # (bindings/neighbors_knn_native_door.mojo -> xn_p2m_transpose_i)
    y2 = np.ascontiguousarray(np.stack([yc[:1024], (X[:1024, 1] > 0).astype(yc.dtype)], axis=1)).astype(np.int64)
    m2 = ml.KNeighborsClassifier(n_neighbors=8).fit(X[:1024], y2)
    parts = dict(predict=_h(m.predict(X[4096:4160])), proba=_h(m.predict_proba(X[4096:4160])),
                 multi=_h(m2.predict(X[4096:4160])))
    # A majority vote can hide a corrupted training label. Check the public
    # fit's stored label columns (the `y_cols` member of the public `save`
    # file, which writes the fitted columns as they are) against an
    # independent transpose as well.
    mismatch = _mismatch_bytes("fitted label columns", _saved_fields(m2, "y_cols")[0],
                               "input labels transposed", np.ascontiguousarray(y2.T, dtype=np.int32))
    if mismatch is not None:
        raise NumericalMismatch(mismatch, parts)
    return _fit(parts,
                m, lambda e: (e.predict(Xh[:64]), e.predict_proba(Xh[:64])))


@lane("knn-reg")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KNeighborsRegressor(n_neighbors=8).fit(X[:4096], yr[:4096])
    return _fit(dict(predict=_h(m.predict(X[4096:4160]))), m, lambda e: (e.predict(Xh[:64]),))


def _fold_order_rows():
    """Seven float32 rows i * v, v = (1, 2**-12 x 8): adjacent rows' squared
    distance is exactly 1 when the nine features are folded ascending (each
    2**-24 term is half an ulp of 1 and rounds away) and 1 + 2**-21 when they
    are folded in any order that sums the small terms first. A lane that
    hashes a decision taken on these rows fails when a host or device fold
    leaves the ascending order."""
    v = np.array([1.0] + [2.0 ** -12] * 8, dtype=np.float32)
    return np.ascontiguousarray(np.arange(7, dtype=np.float32)[:, None] * v[None, :])


@lane("dbscan")
def _(ml, X, yc, yr, Xh=None):
    # prediction_data=True (2026-09-15) copies the fit's core mask out and
    # moves no train byte; infer is DBSCAN.predict on 256 held-out rows, the
    # nearest core sample within eps (DEVIATION 2740).
    m = ml.DBSCAN(eps=0.9, min_samples=5, prediction_data=True).fit(X[:6000, :4])
    # The eps test on a pair whose squared distance is exactly eps**2 only in
    # the features-ascending fold (_fold_order_rows): one cluster in that
    # order, all noise in any other, under both eps searches.
    line = _fold_order_rows()
    fold = [ml.DBSCAN(eps=1.0, min_samples=2, algorithm=a).fit(line).labels_ for a in ("rbc", "brute")]
    return _fit(dict(labels=_h(m.labels_), fold_order=_h(*fold)), m, lambda e: (e.predict(Xh[:256, :4]),))


@lane("pca")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PCA(n_components=4).fit(X)
    return _fit(dict(components=_h(m.components_), variance=_h(m.explained_variance_), transform=_h(m.transform(X[:256]))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("pca-whiten")
def _(ml, X, yc, yr, Xh=None):
    # The whitened transform (the kde svc host lane, 2026-09-14): the same
    # fit as `pca` with `whiten=True`, so the whiten scale kernel and its
    # host restatement have a cell of their own on every column.
    m = ml.PCA(n_components=4, whiten=True).fit(X)
    return _fit(dict(components=_h(m.components_), variance=_h(m.explained_variance_), transform=_h(m.transform(X[:256]))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("tsvd")
def _(ml, X, yc, yr, Xh=None):
    m = ml.TruncatedSVD(n_components=4).fit(X)
    # explained_variance_ / _ratio_ in the class's own binding
    # (`tsvd_explained`, lane/algos-decomp 2026-09-27): a new part
    return _fit(dict(components=_h(m.components_), transform=_h(m.transform(X[:256])),
                     explained=_h(m.explained_variance_, m.explained_variance_ratio_)),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("pca-inverse")
def _(ml, X, yc, yr, Xh=None):
    """PCA.inverse_transform, whiten=False (lane cpu, 2026-09-27): the
    unwhitened reconstruction `scores . components + mean_`. Until this lane
    the estimators host binding exported no `inverse_transform`, so the call
    refused on every CPU-only install while the GPU answered, and no lane
    hashed it on any column. A lane of its own, not a part of `pca`, so the
    recorded `pca` cells keep their bytes."""
    m = ml.PCA(n_components=4).fit(X)
    return _fit(dict(inverse=_h(m.inverse_transform(m.transform(X[:256])))),
                m, lambda e: (e.inverse_transform(e.transform(Xh[:256])),))


@lane("pca-whiten-inverse")
def _(ml, X, yc, yr, Xh=None):
    """PCA.inverse_transform, whiten=True (lane cpu, 2026-09-27): the host
    binding exported `pca_whiten_inverse_transform` since the whiten lane,
    and no lane on any column ever called it."""
    m = ml.PCA(n_components=4, whiten=True).fit(X)
    return _fit(dict(inverse=_h(m.inverse_transform(m.transform(X[:256])))),
                m, lambda e: (e.inverse_transform(e.transform(Xh[:256])),))


@lane("tsvd-inverse")
def _(ml, X, yc, yr, Xh=None):
    """TruncatedSVD.inverse_transform (lane cpu, 2026-09-27): the same
    reconstruction as `pca-inverse` without the mean, the `add_mean=0` arm
    of the one `inverse_transform` entry; it refused on a CPU-only install
    for the same reason."""
    m = ml.TruncatedSVD(n_components=4).fit(X)
    return _fit(dict(inverse=_h(m.inverse_transform(m.transform(X[:256])))),
                m, lambda e: (e.inverse_transform(e.transform(Xh[:256])),))


@lane("ols")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LinearRegression().fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("ridge")
def _(ml, X, yc, yr, Xh=None):
    m = ml.Ridge(alpha=1.0).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("logistic")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LogisticRegression(max_iter=50).fit(X, yc)
    # THE CLASS-WEIGHT PROGRAMS (lane untangle-loads-2, 2026-12-02): `label_weights_native_api_v1` of the
    # estimators binding (core/label_weights_native.mojo), one rule for the device image and the explicit CPU
    # HostLogisticRegression, which refused class weights before. `cw` is the device (or this column's) fit with
    # class_weight='balanced'; `host_cw` the host class with an explicit per-class dict; both columns must agree.
    import importlib
    cw = ml.LogisticRegression(max_iter=50, class_weight="balanced").fit(X, yc)
    weights = {c: 1.0 + 0.5 * i for i, c in enumerate(np.unique(np.asarray(yc)).tolist())}
    host = importlib.import_module("mojolearn._host_linear").HostLogisticRegression(max_iter=50, class_weight=weights)
    host.fit(X, yc)
    return _fit(dict(coef=_h(m.coef_), proba=_h(m.predict_proba(X[:256])),
                     cw_coef=_h(cw.coef_), cw_proba=_h(cw.predict_proba(X[:256])),
                     host_cw_coef=_h(host.coef_), host_cw_proba=_h(host.predict_proba(X[:256]))),
                m, lambda e: (e.predict_proba(Xh[:256]),))


@lane("lasso")
def _(ml, X, yc, yr, Xh=None):
    m = ml.Lasso(alpha=0.01, max_iter=200).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("elasticnet")
def _(ml, X, yc, yr, Xh=None):
    m = ml.ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=200).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("svc")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SVC(C=1.0, kernel="rbf", max_iter=200).fit(X[:2000], yc[:2000])
    return _fit(dict(decision=_h(m.decision_function(X[2000:2256])), predict=_h(m.predict(X[2000:2256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("kde")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KernelDensity(bandwidth=0.7).fit(X[:4096, :4])
    return _fit(dict(scores=_h(m.score_samples(X[4096:4352, :4]))), m, lambda e: (e.score_samples(Xh[:256, :4]),))


@lane("agglomerative")
def _(ml, X, yc, yr, Xh=None):
    # prediction_data=True (2026-09-15) keeps the training rows and moves no
    # train byte; infer is predict on 256 held-out rows, the single-linkage
    # rule (DEVIATION 2740).
    m = ml.AgglomerativeClustering(n_clusters=4, prediction_data=True).fit(X[:2000, :4])
    # Rows 0, v, 2v of _fold_order_rows: the two MST edge weights order the
    # merges, and their order is the dot products' features-ascending fold.
    f = ml.AgglomerativeClustering(n_clusters=2).fit(np.ascontiguousarray(_fold_order_rows()[:3]))
    return _fit(dict(labels=_h(m.labels_), fold_order=_h(f.children_, f.labels_)), m,
                lambda e: (e.predict(Xh[:256, :4]),))


@lane("spectral")
@floor(rows=(512, "512 rows is the SHARPER fixture, not merely the cheaper one: it resolves a smaller "
                  "relative move of column 0 than the 2000 it replaced, 1e-4 against 1e-3, measured "
                  "2026-09-16 by the shrink-blindness audit. Below 512 "
                  "nothing has been measured, and the eigenpair problem this lane hashes gets easier "
                  "as it gets smaller."))
def _(ml, X, yc, yr, Xh=None):
    # prediction_data=True (lane/spectral-predict, 2026-09-15) copies the
    # eigenpairs, degree scaling and centroids out of the fit and moves no
    # train byte; infer is predict on 256 held-out rows, the Nystrom
    # extension and the fit's k-means assignment (DEVIATION 2860).
    rows = 512                                   # FLOORED, see @floor above
    m = ml.SpectralClustering(n_clusters=4, random_state=3, prediction_data=True).fit(X[:rows, :4])
    return _fit(dict(labels=_h(m.labels_)), m, lambda e: (e.predict(Xh[:256, :4]),))


@lane("holtwinters")
@floor(observations=(128, "128 observations still carries ten periods of the seasonal 12, and resolves a "
                          "SMALLER move than the 512 it replaced, 1e-7 against 1e-5 (2026-09-16, "
                          "the shrink-blindness audit, where all 128 "
                          "observations were also shown live one at a time). Below two seasonal periods "
                          "the initial seasonal estimate has nothing to average over."))
def _(ml, X, yc, yr, Xh=None):
    observations = 128                           # FLOORED, see @floor above
    series = (np.cumsum(X[:observations, 0]) + 50.0).astype(np.float32)
    series = series - series.min() + 1.0     # positive, for the multiplicative path
    m = ml.ExponentialSmoothing(series, seasonal="additive", seasonal_periods=12).fit()
    # ExponentialSmoothing takes endog in the constructor and has no
    # predict(X): the only out-of-sample output is the forecast, and its
    # held-out axis is the horizon. The train column keeps forecast(24) as
    # it has always been; the infer column (2026-09-14) asks for
    # FORECAST_HORIZON steps through both return paths, the flat
    # single-series buffer and the `index=0` strided read.
    return _fit(dict(forecast=_h(m.forecast(24))), m,
                lambda e: _same_bytes("forecast(h)", e.forecast(FORECAST_HORIZON),
                                      "forecast(h, index=0)", e.forecast(FORECAST_HORIZON, index=0)))


def _mismatch_bytes(name_a, a, name_b, b):
    """`_same_bytes`'s comparison WITHOUT the raise: the message when the two
    disagree, None when they agree.

    A lane that has parts to hand should raise `NumericalMismatch` with them
    rather than a bare exception, or a negative control that WORKS is recorded
    as a refusal and a refusal is not a catch (lane/sabotage-sweep, 2026-09-17:
    `par-scaler`'s sabotage arm fired and the cell read REFUSED on both
    fixtures, so the lane stayed `declared` in the matrix while its arm was
    doing its job)."""
    ba, bb = np.asarray(a).ravel().tobytes(), np.asarray(b).ravel().tobytes()
    if ba == bb:
        return None
    n = sum(x != y for x, y in zip(ba, bb)) + abs(len(ba) - len(bb))
    return f"{name_a} and {name_b} differ: {n} bytes of {max(len(ba), len(bb))}"


def _oracle_mismatch(*pairs):
    """`_mismatch_bytes` over SEVERAL (name_a, a, name_b, b) tuples at once:
    every disagreeing pair's message joined with '; ', or None when all agree.

    A lane whose in-cell oracle is more than one comparison (the multi-GPU
    drivers, which hold a sharded call to the plain one on each of their
    outputs) needs all of them evaluated before it can build its parts and
    raise `NumericalMismatch` once. EVERY pair is compared, so the message
    names every side that moved rather than only the first: a sabotage build
    that separated the routes on the distances and left the ids alone reads
    differently from one that moved both, and a reader of the refusal text
    should not have to run it again to learn which."""
    said = [m for m in (_mismatch_bytes(*p) for p in pairs) if m is not None]
    return "; ".join(said) if said else None


def _same_bytes(name_a, a, name_b, b):
    """The forecasters' infer probe: two public entries the estimator
    documents as the same answer. Returns both for hashing when their bytes
    agree; raises, naming the pair and the byte count, when they do not, so
    the infer column reads REFUSED with the message instead of a hash that
    hides which of the two moved.

    A lane that ALREADY HAS PARTS to hand when the oracle fires should use
    `_oracle_mismatch` and `NumericalMismatch` instead; see
    `_mismatch_bytes`."""
    message = _mismatch_bytes(name_a, a, name_b, b)
    if message is not None:
        raise ValueError(message)
    return a, b


@lane("gemm-pinned")
def _(ml, X, yc, yr, Xh=None):
    a = X[:256].T.copy()                     # 16 x 256 or 17 x 256
    b = X[256:256 + 128].copy()              # 128 x d
    wide = np.ascontiguousarray(X[:4096, :].reshape(-1)[: 256 * 4096].reshape(256, 4096)) \
        if X.size >= 256 * 4096 else X[:256, :]
    c1 = ml.linalg.matmul(a.astype(np.float32), X[:256].astype(np.float32), identical=True)
    c2 = ml.linalg.matmul(wide.astype(np.float32),
                          np.ascontiguousarray(wide[:128].T).astype(np.float32),
                          identical=True) if wide.shape[1] == 4096 else c1
    return _fit(dict(small=_h(c1), wide=_h(c2)))


@lane("metrics")
def _(ml, X, yc, yr, Xh=None):
    # labels_ is a mojolearn Array since the NumPy-free change; the modulo
    # below and the metrics take ndarrays, so view it once.
    labels = np.asarray(ml.KMeans(n_clusters=4, random_state=3).fit(X[:3000, :4]).labels_)
    mt = ml.metrics
    return _fit(dict(
        accuracy=_h(np.float64(mt.accuracy_score(yc[:3000], (labels % 2).astype(np.int32)))),
        ari=_h(np.float64(mt.adjusted_rand_score(yc[:3000], labels))),
        vmeasure=_h(np.float64(mt.v_measure_score(yc[:3000], labels))),
        r2=_h(np.float64(mt.r2_score(yr[:3000], yr[:3000] * np.float32(0.9)))),
        silhouette=_h(np.float64(mt.silhouette_score(X[:3000, :4], labels))),
    ))


# ---------------------------------------------------------------- derived inputs
# The lanes below (2026-09-13) cover the estimators that were not in the
# probe, the ones whose natural input is not a feature matrix (a batch of
# series, a token stream, a (batch, length, d_model) activation slab) get it
# DERIVED FROM THE FIXTURE BYTES by the rules here, so every vendor is handed
# the same hostile values in a different shape. Anything that has to be the
# same on every box and is NOT part of the answer (weights, permutations, a
# radius) comes from the hashed stream or from fixed-order host arithmetic,
# never from a host BLAS or a host transcendental (labels_for's lesson).

def _hw(shape, seed, lo, hi):
    """A float32 tensor of `shape` from the hashed stream, uniform on
    [lo, hi); the seed is a string naming the lane and the tensor."""
    n = int(np.prod(shape))
    u = _hashed_uniform(n, 1, seed).reshape(-1)
    return np.ascontiguousarray((u * np.float32(hi - lo) + np.float32(lo)).astype(np.float32).reshape(shape))


def _seq(X, b, l, dm, skip=0):
    """A (b, l, dm) float32 activation slab, the fixture's values in
    row-major order, `skip` values in, the next b*l*dm of them. The
    `odd` fixture has 12345*17 values, enough for every slab asked for."""
    flat = np.ascontiguousarray(X).reshape(-1)
    return np.ascontiguousarray(flat[skip: skip + b * l * dm].reshape(b, l, dm)).astype(np.float32)


def _ids(X, b, l, vocab=256):
    """A (b, l) int32 token stream, the first b*l BYTES of the fixture
    (its float32 values viewed as bytes), so the `ties` fixture hands the
    language models a stream heavy in repeated bytes and `hashed` a flat
    one."""
    raw = np.frombuffer(np.ascontiguousarray(X).tobytes()[: b * l], dtype=np.uint8)
    return np.ascontiguousarray((raw.astype(np.int32) % vocab).reshape(b, l))


def _coded(X):
    """The FeatureFreq estimator wants dense categorical codes in its
    source columns, two code columns (a 2-way and a 4-way split on
    columns 4, 5 and 6 at their medians) in front of the first eight
    numeric columns, which vary in every fixture (`dupes` holds its
    constant and its zero column at the end)."""
    c0 = (X[:, 4] > np.median(X[:, 4])).astype(np.float32)
    c1 = (2 * (X[:, 5] > np.median(X[:, 5])).astype(np.int32)
          + (X[:, 6] > np.median(X[:, 6])).astype(np.int32)).astype(np.float32)
    return np.ascontiguousarray(np.column_stack([c0, c1, X[:, :8]]).astype(np.float32))


def _radius_for(index, queries, metric="euclidean"):
    """A radius scaled to the fixture, six tenths of the median distance
    from the query rows to the first index row, in fixed-order float64
    host arithmetic (elementwise, no BLAS), then rounded to float32. A
    fixed radius would return nothing on `ties` and everything on
    `denormal`. The distance is the lane's own metric (euclidean, manhattan
    or chebyshev; the Lp lane uses the euclidean radius, which admits at
    least as many neighbors at p = 3), because an L1 ball of the euclidean
    radius held no neighbor at all on `base` (2026-09-14)."""
    ref = index[0].astype(np.float64)
    acc = np.zeros(queries.shape[0], dtype=np.float64)
    for j in range(index.shape[1]):
        diff = np.abs(queries[:, j].astype(np.float64) - ref[j])
        if metric == "euclidean":
            acc = acc + diff ** 2
        elif metric == "manhattan":
            acc = acc + diff
        elif metric == "chebyshev":
            acc = np.maximum(acc, diff)
        else:
            raise ValueError(metric)
    d = np.sqrt(acc) if metric == "euclidean" else acc
    return float(np.float32(0.6 * np.median(d)))


def _ragged(result):
    """The arrays to hash for a ragged radius query. Per-row counts, then
    every distance and every index in row order (sorted within a row by
    the estimator, `sort_results=True`)."""
    dists, idx = result
    # Rows are read by index and length, the ragged container's documented
    # contract (`radius_neighbors`: "[i] and len() read the same;
    # np.asarray(container) does not"), never by iterating or converting
    # the container: an outsider's numpy 2.4.4 with the 0.8.5 wheel raised
    # "setting an array element with a sequence" on six fixtures under the
    # iterating spelling (2026-09-14, verification/records/cells/verify_external/).
    n = len(idx)
    rows_i = [np.asarray(idx[i]).reshape(-1).astype(np.int64) for i in range(n)]
    rows_d = [np.asarray(dists[i], dtype=np.float32).reshape(-1) for i in range(n)]
    lens = np.asarray([r.size for r in rows_i], dtype=np.int64)
    dd = np.concatenate(rows_d) if rows_d else np.zeros(0, dtype=np.float32)
    ii = np.concatenate(rows_i) if rows_i else np.zeros(0, dtype=np.int64)
    return lens, dd, ii


def _byte_lm_params(shape):
    """Named tensors for the byte LM from the hashed stream, norms at one
    and everything else uniform on [-1/8, 1/8) (the fan-in scale of a
    32-wide model as a dyadic rational, so no host sqrt). The same on
    every fixture, because the fixture is the TOKEN stream, not the weights.
    Returns (named dict, flat registry-order vector)."""
    named = {}
    for name, shp in zip(shape.parameter_names, shape.parameter_shapes):
        if name.endswith("norm1_w") or name.endswith("norm2_w"):
            named[name] = np.ones(shp, dtype=np.float32)
        else:
            named[name] = _hw(shp, "byte-lm:" + name, -0.125, 0.125)
    flat = np.ascontiguousarray(np.concatenate([named[n].reshape(-1) for n in shape.parameter_names]))
    return named, flat


def _byte_lm_shape(ml, e):
    """The byte LM shape a fit ACTUALLY runs, never the default.

    Until 2026-09-16 every byte LM lane ran the shipped profile, so the
    parts below could construct `ByteLanguageModelConfig()` and be right.
    `byte-lm-resident` is now one block at d_model 16
    (lane/neural-shape-shrink), and a part that assumes the default reads
    REFUSED with `parameters must be float32 [34944]` instead of checking
    anything. `LanguageModelInference` and the host trainer expose `shape`;
    the GPU trainer carries it in `state_dict()['model_shape']`, which it
    writes only when the shape is not the shipped profile."""
    shape = getattr(e, "shape", None)
    if isinstance(shape, ml.ByteLanguageModelConfig):
        return shape
    try:
        moved = e.state_dict().get("model_shape")
    except Exception:
        moved = None
    return ml.ByteLanguageModelConfig(**moved) if moved else ml.ByteLanguageModelConfig()


def _block_weights(lane, shapes, ones=(), near_one=()):
    """A weight dict for a sequence block. `ones` names get a vector of ones,
    `near_one` names get 1 + hashed uniform on [-1/8, 1/8), and the rest are
    hashed uniform on [-1/8, 1/8).

    WHY `near_one` EXISTS (2026-09-16, lane/dead-arms). A norm weight of ones
    is the natural initialisation and it was what every norm here got. Where a
    block carries TWO norms OF THE SAME SHAPE, that made the two tensors
    BITWISE EQUAL, so exchanging them on the way in was the identity function
    and no lane could see it. Unlike the byte LM, these lanes never train, so
    nothing separates the two afterwards either and no number of steps is a
    remedy. Measured on the base fixture, one core:

        mamba3             B_norm.weight <-> C_norm.weight
                           63de4bf6b9f8262a -> 63de4bf6b9f8262a   BLIND
        transformer        input_layernorm <-> post_attention_layernorm
                           295d4e62d4c78b14 -> 295d4e62d4c78b14   BLIND
        transformer-window the same pair
                           49ffb2316f238e6d -> 49ffb2316f238e6d   BLIND

    with each tensor READ (a +0.25 on either member moves the cell), so this
    is a permutation the lane cannot see, not a tensor it never touches. Under
    `near_one` the same exchange is DETECTED in all three.

    The vector is elementwise, not a second constant, so it also separates a
    norm that scales per channel from one that scales by a single value, and
    it stays within an eighth of unity so no activation is crushed and no
    denormal is manufactured."""
    return {name: (np.ones(shp, dtype=np.float32) if name in ones
                   else (np.float32(1.0) + _hw(shp, f"{lane}:near_one:{name}", -0.125, 0.125)
                         ).astype(np.float32) if name in near_one
                   else _hw(shp, f"{lane}:{name}", -0.125, 0.125))
            for name, shp in shapes.items()}


#: DEVIATION 2712 instrumentation: `run()` sets this to "<lane>/<fixture>/<repeat>"
#: before every fit; with MOJOLEARN_IDENTITY_DUMP_DIR set, `_block_fit` saves
#: every array it hashes (and its inputs, and the carried state) as
#: <dir>/<lane>-<fixture>-<repeat>.npz under the keys tools/mamba2_step_probe.py
#: writes for its `lane` order, so `mamba2_step_probe.py diff` compares a
#: harness fit against a probe run or against the same fit on another box
#: element by element. Off (unset), nothing here runs.
_DUMP_TAG = ""


# `base` RUNS EVERY UNIT OF A LANE; THE OTHER EIGHT VARIANTS SHARE THE OPTION UNITS (lane verify-light-1, 2026-11-28;
# changed by lane verify-strength-1 the same day; AGENTS.md "Verification has light fixtures": a lane reaches each code
# path at the smallest cost, and "The verify command is protected": verify must be able to fail). A lane whose body is
# a list of independent units (a cross-product of options over one estimator, or the public classes of a mechanism
# lane) fitted every unit on every one of the nine fixtures, so the protocol paid each option nine times though the
# option is a code path and the fixture is a data pathology. A lane that opts in with `_spread(units)` or a `_Dealer`
# keeps its ANCHOR units (the first `anchor`: the fit that answers the infer, model and batch columns) on all nine
# cells. The `base` cell also runs EVERY option unit; the other eight cells share them round robin in FIXTURES order:
# option unit i runs on `base` and on FIXTURES[1 + i % 8]. So every unit runs twice per side (was nine times), once on
# clean data and once on a data pathology, and each of the eight pathology cells pays its anchor plus about an eighth
# of the options.
# WHY `base` TAKES ALL (lane verify-strength-1): verify-light-1 dealt over all nine (unit i on FIXTURES[i % 9] only),
# and `python -m mojolearn verify` with no profile flag, `--quick`, the base depth and the default cross-check run the
# `base` fixture alone (python/mojolearn/_verify_all.py QUICK_FIXTURES), so those runs reached the anchor and about
# one ninth of the option units, and a wrong option path on a user machine could not fail them. A base-only run now
# reaches every unit it reached before the deal. A fault arm that reaches one option still moves the lane
# (tools/coverage_sabotage.py counts a lane caught when ANY of its fixtures moved), now on two cells. The fixture is
# read from `_DUMP_TAG` ("<lane>/<fixture>/<repeat>"), which the record loop below and `python -m mojolearn verify`
# (python/mojolearn/_verify_all.py: the record, the smoke, the cross-check and the model emit) set before every lane
# call; with no tag (a caller outside the protocol) every unit runs.
def _cell_fixture():
    """The fixture of the cell being run, from `_DUMP_TAG`; "" when no caller set one."""
    fields = _DUMP_TAG.split("/")
    return fields[1] if len(fields) >= 3 and fields[1] in FIXTURES else ""


#: the fixture that runs every unit, and the ones that share the option units
_DEAL_ALL = FIXTURES[0]
_DEAL_SHARED = tuple(FIXTURES[1:])


def _dealt_fixture(slot):
    """The shared fixture option unit `slot` (0-based, after the anchors) runs on besides `base`."""
    return _DEAL_SHARED[slot % len(_DEAL_SHARED)]


def _cell_takes(slot):
    """True when option unit `slot` (0-based, after the anchors) belongs to this cell: always on `base` (and with no
    cell tag), else on the one shared fixture the unit is dealt to (`_dealt_fixture`). Lanes do not pass slot numbers:
    they count through a `_Dealer` (`_spread` for one list)."""
    fx = _cell_fixture()
    return not fx or fx == _DEAL_ALL or fx == _dealt_fixture(slot)


class _Dealer:
    """Deals one lane's units in the order the lane meets them: the first `anchor` units run on every cell, each
    later unit takes the next option slot (`_cell_takes`: `base` and one of the other eight fixtures). A lane with several loops and single
    fits uses one dealer: `deal.units([...])` for a loop's list, `if deal.take():` for one fit."""

    def __init__(self, anchor=1):
        self.anchor, self.seen = anchor, 0

    def take(self):
        i, self.seen = self.seen, self.seen + 1
        return i < self.anchor or _cell_takes(i - self.anchor)

    def units(self, units):
        return [u for u in units if self.take()]


def _spread(units, anchor=1):
    """`units` as this cell runs them: the first `anchor` always, then the option units `_cell_takes` deals here."""
    return _Dealer(anchor).units(units)


def _dump(arrays):
    d = os.environ.get("MOJOLEARN_IDENTITY_DUMP_DIR", "")
    if not d or not _DUMP_TAG:
        return
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, _DUMP_TAG.replace("/", "-") + ".npz")
    np.savez_compressed(path, **{"lane__" + k: np.ascontiguousarray(np.asarray(v)) for k, v in arrays.items()},
                        __info=np.asarray([f"tag={_DUMP_TAG}", "source=identity_break._block_fit"]))


def _block_fit(blk, x, g, state_kw):
    """The train column shared by the four sequence blocks. A stateless
    prefill, the same prefill into a fresh state followed by one decode
    step, and the backward pass (IDENTICAL only, by the blocks' own
    contract) with a fixture-derived cotangent."""
    y = np.asarray(blk.forward(x))
    st = blk.allocate_state(x.shape[0], **state_kw)
    y_state = np.asarray(blk.forward(x, st))
    state_after_prefill = {k: np.asarray(getattr(st, k)).copy() for k in ("h", "conv_window", "buffer_xbc", "buffer_dtraw")
                           if hasattr(st, k)}
    y_step = np.asarray(blk.step(np.ascontiguousarray(x[:, :1, :]), st))
    state_after_step = {k: np.asarray(getattr(st, k)).copy() for k in ("h", "conv_window", "buffer_xbc", "buffer_dtraw")
                        if hasattr(st, k)}
    grads = blk.backward(x, g)
    parts = dict(forward=_h(y), prefill=_h(y_state), step=_h(y_step),
                 backward=_h(*[np.asarray(grads[k]) for k in sorted(grads)]))
    _dump(dict(x=x, g=g, forward=y, prefill=y_state, step=y_step,
               **{f"state_after_prefill.{k}": v for k, v in state_after_prefill.items()},
               **{f"state_after_step.{k}": v for k, v in state_after_step.items()},
               **{f"backward.{k}": np.asarray(grads[k]) for k in sorted(grads)}))
    return parts


# ---------------------------------------------------------------- lanes (2026-09-13)
# The estimators that were not in the probe. Cross-vendor standing is per
# estimator and is NOT this tool's claim; where the estimator's own
# docstring says its identity card is one vendor or two, the lane says so
# and measures anyway.

@lane("svr")
def _(ml, X, yc, yr, Xh=None):
    """SVR's docstring says it makes no cross-vendor claim and a three-vendor
    card is owed. Sized like the svc lane."""
    m = ml.SVR(C=1.0, kernel="rbf", epsilon=0.1, max_iter=200).fit(X[:2000], yr[:2000])
    return _fit(dict(predict=_h(m.predict(X[2000:2256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("arima")
def _(ml, X, yc, yr, Xh=None):
    """Four series of 512 observations, the first four columns of the
    fixture, transposed. The fit through this lane is IDENTICAL x3 since the
    136-lane record. Like holtwinters there
    are no new rows to feed: the held-out axis is the horizon. The train
    column keeps forecast(24); the infer column (2026-09-14) asks for
    FORECAST_HORIZON steps through both public out-of-sample entries,
    `forecast(h)` and `predict(n_obs, n_obs + h)`, which `_arima_impl.py`
    says are the same answer; `_same_bytes` holds it to that, so a byte
    between them reads REFUSED with its name, never a quiet hash."""
    series = np.ascontiguousarray(X[:512, :4].T)
    m = ml.ARIMA(order=(1, 0, 0)).fit(series)
    return _fit(dict(ar=_h(m.ar_), mu=_h(m.mu_), sigma2=_h(m.sigma2_), forecast=_h(m.forecast(24))),
                m, lambda e: _same_bytes("forecast(h)", e.forecast(FORECAST_HORIZON),
                                         "predict(n_obs, n_obs + h)",
                                         e.predict(e.n_obs_, e.n_obs_ + FORECAST_HORIZON)))


@lane("gp")
def _(ml, X, yc, yr, Xh=None):
    """The dense Cholesky is n^2 memory, so 256 rows of four columns, with
    a white-noise term so duplicate rows (`ties`) still factor. Three
    columns since the 136-lane record (IDENTICAL x3 on every cell)."""
    k = ml.ConstantKernel(1.0) * ml.RBF(1.0) + ml.WhiteKernel(0.1)
    m = ml.GaussianProcessRegressor(kernel=k).fit(X[:256, :4], yr[:256])
    mean, std = m.predict(X[256:320, :4], return_std=True)
    return _fit(dict(alpha=_h(m.alpha_), L=_h(m.L_), lml=_h(np.float64(m.log_marginal_likelihood_value_)),
                     mean=_h(mean), std=_h(std)),
                m, lambda e: e.predict(Xh[:64, :4], return_std=True))


def _gpc_three_classes(X):
    """Three balanced classes for the first 256 rows: the stable rank of the
    labels' own score (columns 3 and 4, `labels_for`'s rule) cut in thirds,
    so every fixture, `negative` and `ties` included, hands the one-vs-rest
    lane three classes."""
    s = (X[:256, 3] + np.float32(0.5) * X[:256, 4]).astype(np.float32)
    y3 = np.empty(256, dtype=np.int64)
    y3[np.argsort(s, kind="stable")] = (np.arange(256) * 3) // 256
    return y3


def _gpc_parts(m, q):
    fits = m.estimators_
    return dict(L=_h(*[e.L_ for e in fits]), pi=_h(*[e.pi_ for e in fits]), W_sr=_h(*[e.W_sr_ for e in fits]),
                lml=_h(np.array([e.log_marginal_likelihood_value_ for e in fits] +
                                [m.log_marginal_likelihood_value_], dtype=np.float64)),
                n_iter=_h(np.array([e.n_iter_ for e in fits], dtype=np.int64)),
                predict=_h(m.predict(q)), proba=_h(m.predict_proba(q)))


@lane("gpc")
def _(ml, X, yc, yr, Xh=None):
    """GaussianProcessClassifier, binary, optimizer=None (DEVIATION 1761):
    the Laplace fit's Newton loop, whose iteration count is on the card
    (DEVIATION 2830), sized like the gp lane. The model column is the saved
    classifier and its reload."""
    m = ml.GaussianProcessClassifier(kernel=ml.ConstantKernel(1.0) * ml.RBF(1.0)).fit(X[:256, :4], yc[:256])
    return _fit(_gpc_parts(m, X[256:320, :4]), m, lambda e: (e.predict(Xh[:64, :4]), e.predict_proba(Xh[:64, :4])))


@lane("gpc-multiclass")
def _(ml, X, yc, yr, Xh=None):
    """GaussianProcessClassifier one-vs-rest over three classes
    (DEVIATION 2833) with a Matern nu=1.5 kernel scaled by a constant."""
    k = ml.ConstantKernel(2.0) * ml.Matern(1.0, nu=1.5)
    m = ml.GaussianProcessClassifier(kernel=k).fit(X[:256, :4], _gpc_three_classes(X))
    return _fit(_gpc_parts(m, X[256:320, :4]), m, lambda e: (e.predict(Xh[:64, :4]), e.predict_proba(Xh[:64, :4])))


@lane("umap")
def _(ml, X, yc, yr, Xh=None):
    """Exact neighbor search is quadratic, so 1024 rows of eight columns
    and eight epochs. UMAP's docstring says fit certificates do not certify
    transform, which is what the infer column asks."""
    m = ml.UMAP(n_neighbors=8, n_components=2, n_epochs=8, random_state=3).fit(X[:1024, :8])
    return _fit(dict(embedding=_h(m.embedding_)), m, lambda e: (e.transform(Xh[:64, :8]),))


@lane("radius")
def _(ml, X, yc, yr, Xh=None):
    """Sized like the knn lane; the radius is scaled to the fixture by
    _radius_for and is part of the train column. Results sorted within a
    row so the hash asks about membership and order, not device order."""
    index, q = X[:4096], X[4096:4160]
    r = _radius_for(index, q)
    m = ml.RadiusNeighbors(radius=r).fit(index)
    lens, dd, ii = _ragged(m.radius_neighbors(q, sort_results=True))
    return _fit(dict(radius=_h(np.float32(r)), counts=_h(lens), dist=_h(dd), idx=_h(ii)),
                m, lambda e: _ragged(e.radius_neighbors(Xh[:64], sort_results=True)))


@lane("standard-scaler")
def _(ml, X, yc, yr, Xh=None):
    m = ml.StandardScaler().fit(X)
    t = m.transform(X[:256])
    return _fit(dict(mean=_h(m.mean_), var=_h(m.var_), scale=_h(m.scale_), transform=_h(t),
                     inverse=_h(m.inverse_transform(t))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("minmax-scaler")
def _(ml, X, yc, yr, Xh=None):
    m = ml.MinMaxScaler().fit(X)
    t = m.transform(X[:256])
    return _fit(dict(data_min=_h(m.data_min_), data_max=_h(m.data_max_), scale=_h(m.scale_), min=_h(m.min_),
                     transform=_h(t), inverse=_h(m.inverse_transform(t))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("gbdt-ordered-rmse")
@floor(rows=(5000, "the Ordered fold size is min_fold_size only from 5000 rows up "
                   "(gbdt/methods/dynamic_boosting_folds.mojo:459-464, docCount/50 below it); OrderedRMSE's explicit permutation rides those folds; lane/light-fixtures 2026-12-02"))
def _(ml, X, yc, yr, Xh=None):
    """OrderedRMSE takes one explicit row permutation; it is the stable
    argsort of a hashed stream, the same on every box."""
    # 6001 rows, not 20000 (2026-12-02, lane/light-fixtures): above the Ordered 5000-row min_fold_size
    # arm and the 4096-row resident staging task (gbdt/resident_model.mojo:187); the knobs are unchanged.
    rows = 6001                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]
    perm = np.argsort(_hashed_uniform(X.shape[0], 1, "ordered-permutation").reshape(-1), kind="stable")
    m = ml.OrderedRMSE(n_estimators=20, max_depth=6).fit(X, yr, permutation=perm)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("gbdt-feature-freq")
def _(ml, X, yc, yr, Xh=None):
    """ExperimentalTwoLevelFeatureFreq, one depth-two tree over two coded
    source columns (_coded) and eight numeric columns."""
    m = ml.ExperimentalTwoLevelFeatureFreq(sources=[0, 1], random_state=7).fit(_coded(X), yr)
    return _fit(dict(predict=_h(m.predict(_coded(X)))), m, lambda e: (e.predict(_coded(Xh)),))


# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (lane `mlp`: SmallMLPTrainer, three AdamW steps; its held-out cells through MLPInference on the CPU column.)


@lane("byte-lm")
@floor(steps=(2, "TWO steps, not one, and the second one is the whole point. _byte_lm_params sets every "
                 "norm1_w and norm2_w to a vector of ONES, so at the input of the FIRST step they are "
                 "bitwise equal and a read-side exchange of them is the identity function: at one step "
                 "this cell CANNOT FAIL under that defect. They separate by 2.000e-03 after one step, so "
                 "step 2 is the first that can see it, measured blind at one step and detected at two "
                 "(2026-09-16, the shrink-blindness audit, reversed by "
                 "lane/shrink-floors)."))
def _(ml, X, yc, yr, Xh=None):
    """SmallByteLanguageModelTrainer (LanguageModelTrainer is the same
    class) at the default b2-l32-d32 profile, 34944 parameters. Two
    AdamW steps on two (2, 33) windows of the fixture bytes (_ids),
    weights from _byte_lm_params. The identity claim is per shape by the
    trainer's own contract; this is one shape."""
    shape = ml.ByteLanguageModelConfig()
    named, _ = _byte_lm_params(shape)
    m = ml.SmallByteLanguageModelTrainer(named, data_schedule={"dataset": "identity_break", "order": "sequential"},
                                         shape=shape)
    steps = 2                                    # FLOORED, see @floor above
    ids = _ids(X, steps * shape.batch, shape.length + 1)
    losses = [np.float64(m.train_step(ids[2 * k:2 * k + 2])["loss"]) for k in range(steps)]
    return _fit(dict(loss=_h(np.asarray(losses)), params=_h(np.asarray(m.parameters_)),
                     logits=_h(np.asarray(m.logits(ids[:2, :-1])))),
                m, lambda e: (np.asarray(e.logits(_ids(Xh, shape.batch, shape.length))),))


@lane("byte-lm-host-infer")
def _(ml, X, yc, yr, Xh=None):
    """LanguageModelInference, the CPU forward path, on the reference
    (unthreaded) arm, from the same starting weights as byte-lm. Its
    certificate is per CPU (docs/BYTE_LM_CPU_INFERENCE.md); this lane
    measures whatever CPU the box has."""
    shape = ml.ByteLanguageModelConfig()
    _, flat = _byte_lm_params(shape)
    m = _built(ml.LanguageModelInference(flat, shape=shape, threaded=False),
               parameters=flat, threaded=False, threads=None)
    ids = _ids(X, shape.batch, shape.length + 1)
    return _fit(dict(loss_bits=_h(np.uint32(m.loss_bits(ids))), logits=_h(np.asarray(m.logits(ids[:, :-1]))),
                     next=_h(np.asarray(m.next_bytes(ids[:, :-1])))),
                m, lambda e: (np.asarray(e.logits(_ids(Xh, shape.batch, shape.length))),))


@lane("byte-lm-host-train")
def _(ml, X, yc, yr, Xh=None):
    """One CPU training step of the byte LM: LanguageModelTrainer(device="cpu"),
    stateless (the former LanguageModelHostTrainer, folded into it by lane
    neural-consolidate, 2026-11-22: the same composed host step, same bits,
    so this lane's cells keep their hashes). The held-out probe is the loss
    bits of a second step on the held-out window, as before."""
    shape = ml.ByteLanguageModelConfig()
    _, flat = _byte_lm_params(shape)
    m = ml.LanguageModelTrainer(flat, shape=shape, data_schedule={"lane": "byte-lm-host-train"},
                                device="cpu", resident=False, step_result="full")

    def step_bits(trainer, ids):
        return np.float32(trainer.train_step(ids)["loss"]).view(np.uint32)

    bits = step_bits(m, _ids(X, shape.batch, shape.length + 1))
    state = m.export_state()
    return _fit(dict(loss_bits=_h(np.uint32(bits)), params=_h(np.asarray(state["parameters"])),
                     m=_h(np.asarray(state["m"]))),
                m, lambda e: (step_bits(e, _ids(Xh, shape.batch, shape.length + 1)),),
                # the probe IS a step: it moves the trainer, so a saved file and the trainer in
                # memory are compared at different steps; the model column stays n/a, as it was
                model_na="n/a:probe-is-a-step")


# The sequence blocks: (2, 16, 32) slabs from the fixture (_seq), hashed
# weights at the smallest legal d_model (32, the Mamba-2/3 rule). Their
# docstrings say the IDENTICAL card is one vendor (transformer) or that
# broader backward qualification is open (Mamba); measured here on all.

#: THE SHAPES THE `language-model-config` LANE ASKS FOR, none of them the
#: shipped profile: an ODD length with one block and a small vocabulary, and
#: a three-block model with n_heads == n_kv (no grouped-query sharing) over a
#: vocabulary that is not a power of two. Chosen against what the other byte
#: LM lanes already run -- `byte-lm`, `byte-lm-host-infer` and
#: `byte-lm-host-train` all run the DEFAULT b2-l32-d32-h4-kv2-ff64-v256 and
#: `byte-lm-resident` one block at d_model 16 -- so every number the config
#: derives (the offsets, n_total, n_tensors and the profile's `.v3` suffix)
#: takes a value no other cell in any record has taken.
LM_CONFIG_SHAPES = (
    dict(batch=1, length=5, d_model=16, n_heads=2, n_kv=1, head_dim=8,
         intermediate=24, n_layers=1, vocab_size=61),
    dict(batch=3, length=7, d_model=24, n_heads=3, n_kv=3, head_dim=8,
         intermediate=40, n_layers=3, vocab_size=37),
)

#: Shapes the config must REFUSE and the words it must refuse them with, one
#: per clause of `ByteLanguageModelConfig.__post_init__`. Each is the DEFAULT
#: shape with the named fields replaced, so the only reason any of them is
#: refused is the clause it names.
LM_CONFIG_REFUSALS = (
    (dict(batch=0), "Byte-LM dimensions must be in [1, 2**20]"),
    (dict(batch=True), "requires integer dimensions"),
    (dict(length=1.5), "requires integer dimensions"),
    (dict(length=8193), "L <= 8192"),
    (dict(d_model=33), "DM = H*HD"),
    (dict(n_kv=3), "divisible by KV"),
    (dict(head_dim=9, d_model=36), "even HD"),
    (dict(length=8192, d_model=64, n_heads=32, n_kv=1, head_dim=2, intermediate=2),
     "signed 32-bit indexing"),
)


@lane("language-model-config")
def _(ml, X, yc, yr, Xh=None):
    """LanguageModelConfig (`python/mojolearn/language_model.py`, the public
    name of `ByteLanguageModelConfig`), the object that SELECTS a byte LM
    shape, at two shapes no other lane runs (LM_CONFIG_SHAPES).

    WHY THIS IS A LANE AND NOT ONLY A TEST. The class is a frozen dataclass
    and its own work is integer bookkeeping, so on its own it would belong in
    python/mojolearn/tests/. What makes it a cell is that its numbers are the
    only thing between a caller and the native code: `parameter_shapes` and
    `offsets` cut one flat float32 vector into the tensors a forward pass
    reads, `n_total` is the length that vector must have, and `profile` is
    the string `LanguageModelInference.__init__` holds the compiled binding's
    own answer to before it will run at all. An off-by-one in any of them is
    not a Python bug, it is a different model, and on a shape no lane asks
    for nothing would catch it. Until 2026-09-19 every byte LM cell in every
    record ran the shipped profile or `byte-lm-resident`'s one block.

    THE PARTS. `profiles` is what the COMPILED side calls each shape, read
    back through the public `LanguageModelInference.profile` (the profile
    the host binding that runs the forward computes; the lane is host-only),
    so the cell records the native name and not the config's. `derived` is the config's own integer
    table -- the native shape, every offset, n_total, n_tensors and every
    parameter shape -- which is what a checkpoint reader and a weight packer
    both index with. `logits`, `loss` and `next` are a real forward at each
    shape through `LanguageModelInference` on the reference (unthreaded) arm,
    from `_byte_lm_params` weights at that shape and ids cut from the fixture
    bytes; they are what moves under a sabotage build. `flags` carries the
    LM_CONFIG_REFUSALS, the `to_dict` round trip,
    the shape refusals of `LanguageModelInference`, and the ALIAS itself:
    `LanguageModelConfig` must BE `ByteLanguageModelConfig` or the public
    name documents a class that is not the one that runs.

    SABOTAGE, AND WHAT IT CANNOT REACH. -D MOJOLEARN_HOST_SABOTAGE=1 on the
    byte LM host family (gemm_oracle's descending leaf, the arm the other
    byte LM host lanes read DIVERGENT under) moves the cell on both
    fixtures: MEASURED on the M4, one core, --repeats 2, 2026-09-19,
    `base` edb3d7f33a909fb1 -> 2b0060261bcb25ff and `ties`
    48d4577b6abf0a41 -> 6dadf23bf0853110, through `logits`
    (089290b669328bf1 -> 11fedffc40c2d6eb) and `loss` (342dcda55c6727c4 ->
    0b83c7ae1ebdf243).

    THREE PARTS DO NOT MOVE UNDER IT AND ONE MORE DID NOT. `profiles`,
    `derived` and `flags` are integers and a string with no float fold
    anywhere near them, so no build define can reach them; what guards those
    is the recorded hash itself, which reads DIVERGENT on every column at
    once if an offset or the profile's spelling changes. `next` did not move
    either, and that is a measurement and not a design: the arm perturbs the
    fold ORDER, the resulting logit changes are far below the gap between
    the top two candidates on these fixtures, and an argmax survives it. It
    is kept because it is the part a user reads, and because a real defect in
    the shape arithmetic would move it; it is not evidence of anything on its
    own."""
    profiles, derived, logits, losses, nexts, flags = [], [], [], [], [], []
    for kw in LM_CONFIG_SHAPES:
        cfg = ml.LanguageModelConfig(**kw)
        derived.extend(cfg.native_shape)
        derived.extend(cfg.offsets)
        derived.extend((cfg.n_total, cfg.n_tensors, len(cfg.parameter_names)))
        for shp in cfg.parameter_shapes:
            derived.extend((len(shp),) + tuple(shp))
        _, flat = _byte_lm_params(cfg)
        m = ml.LanguageModelInference(flat, shape=cfg, threaded=False)
        profiles.append(str(m.profile))
        ids = _ids(X, cfg.batch, cfg.length + 1, vocab=cfg.vocab_size)
        logits.append(np.asarray(m.logits(ids[:, :-1])).reshape(-1))
        losses.append(np.uint32(m.loss_bits(ids)))
        nexts.append(np.asarray(m.next_bytes(ids[:, :-1])).reshape(-1))
        # The constructor refuses unless the compiled profile IS the config's,
        # so reaching here is itself the agreement; the flags record it as a
        # number because a raise would read REFUSED and not DIVERGENT.
        flags.extend((m.profile == cfg.profile, str(m.shape.profile) == profiles[-1],
                      ml.LanguageModelConfig(**cfg.to_dict()) == cfg,
                      len(flat) == cfg.n_total, cfg.offsets[-1] == cfg.n_total,
                      len(cfg.parameter_shapes) == cfg.n_tensors))
        # The frozen value's own dunders (lane w3i11-endpoints, 2026-11-25): equal configs hash equal, a config
        # of another shape is not equal (nor equal to its own field tuple), and deleting a field is refused with
        # the dataclass's words. Numbers, so a broken equality or a lifted refusal reads DIVERGENT.
        twin = ml.LanguageModelConfig(**cfg.to_dict())
        flags.extend((hash(twin) == hash(cfg), cfg == ml.LanguageModelConfig(), cfg == cfg.native_shape,
                      _refused(lambda cfg=cfg: delattr(cfg, "batch"), "cannot delete field 'batch'")))
    for kw, needle in LM_CONFIG_REFUSALS:
        flags.append(_refused(lambda kw=kw: ml.LanguageModelConfig(**kw), needle))
    default = ml.LanguageModelConfig()
    flags.extend((
        # THE ALIAS. `language_model.py` spells it
        # `LanguageModelConfig = ByteLanguageModelConfig`; if that ever
        # became a subclass or a wrapper, every checkpoint written under the
        # public name would carry a different class and nothing else here
        # would notice. python/mojolearn/tests/test_public_aliases.py holds
        # the same identity at import time, and the private helpers
        # `require_shape` and `state_shape` are held there too: they are not
        # on the public surface, so they are a test and not a cell.
        ml.LanguageModelConfig is ml.ByteLanguageModelConfig,
        default.profile == str(ml.LanguageModelInference(_byte_lm_params(default)[1], shape=default,
                                                          threaded=False).profile),
        _refused(lambda: ml.LanguageModelInference(np.zeros(3, dtype=np.float32),
                                                   shape=ml.LanguageModelConfig(**LM_CONFIG_SHAPES[0])),
                 "parameters must be float32"),
        _refused(lambda: ml.LanguageModelInference(np.zeros(8, dtype=np.float32),
                                                   shape=default.native_shape),
                 "shape must be a ByteLanguageModelConfig"),
    ))
    cfg0 = ml.LanguageModelConfig(**LM_CONFIG_SHAPES[0])
    return _fit(dict(profiles=_h(np.frombuffer("|".join(profiles).encode("ascii"), dtype=np.uint8)),
                     derived=_h(np.asarray(derived, dtype=np.int64)),
                     logits=_h(*logits), loss=_h(np.asarray(losses, dtype=np.uint32)),
                     next=_h(*nexts), flags=_h(np.asarray(flags, dtype=np.int64))),
                ml.LanguageModelInference(_byte_lm_params(cfg0)[1], shape=cfg0, threaded=False),
                lambda e: (np.asarray(e.logits(_ids(Xh, cfg0.batch, cfg0.length, vocab=cfg0.vocab_size))),))


@lane("mamba1")
def _(ml, X, yc, yr, Xh=None):
    dm, di, r = 32, 64, 2
    w = _block_weights("mamba1", {
        "norm.weight": (dm,), "in_proj.weight": (2 * di, dm), "conv1d.weight": (di, 1, 4),
        "conv1d.bias": (di,), "x_proj.weight": (r + 32, di), "dt_proj.weight": (di, r),
        "dt_proj.bias": (di,), "A_log": (di, 16), "D": (di,), "out_proj.weight": (dm, di)},
        ones=("norm.weight",))
    blk = _built(ml.Mamba1Block(w), weights=w)
    parts = _block_fit(blk, _seq(X, 2, 16, dm), _seq(X, 2, 16, dm, skip=1024), {})
    return _fit(parts, blk, lambda e: (np.asarray(e.forward(_seq(Xh, 2, 16, dm))),))


@lane("mamba2")
def _(ml, X, yc, yr, Xh=None):
    dm, di, nh = 32, 64, 1
    cd, dip = di + 256, 2 * di + 256 + nh
    w = _block_weights("mamba2", {
        "block_norm.weight": (dm,), "in_proj.weight": (dip, dm), "conv1d.weight": (cd, 1, 4),
        "conv1d.bias": (cd,), "dt_bias": (nh,), "A_log": (nh,), "D": (nh,), "norm.weight": (di,),
        "out_proj.weight": (dm, di)},
        ones=("block_norm.weight", "norm.weight"))
    blk = _built(ml.Mamba2Block(w), weights=w)
    parts = _block_fit(blk, _seq(X, 2, 16, dm), _seq(X, 2, 16, dm, skip=1024), {})
    return _fit(parts, blk, lambda e: (np.asarray(e.forward(_seq(Xh, 2, 16, dm))),))


@lane("mamba3")
def _(ml, X, yc, yr, Xh=None):
    dm, di, nh = 32, 64, 1
    dip = 2 * di + 256 + 3 * nh + 32
    w = _block_weights("mamba3", {
        "block_norm.weight": (dm,), "in_proj.weight": (dip, dm), "dt_bias": (nh,),
        "B_norm.weight": (128,), "C_norm.weight": (128,), "B_bias": (nh, 128), "C_bias": (nh, 128),
        "D": (nh,), "out_proj.weight": (dm, di)},
        ones=("block_norm.weight",),
        # B_norm and C_norm are the same shape; at ones they were bitwise
        # equal and a swap of them was invisible (2026-09-16, lane/dead-arms)
        near_one=("B_norm.weight", "C_norm.weight"))
    blk = _built(ml.Mamba3Block(w), weights=w)
    parts = _block_fit(blk, _seq(X, 2, 16, dm), _seq(X, 2, 16, dm, skip=1024), {})
    # A backward over two chunks (80 tokens, chunk size 64). At l = 16 the
    # sequence is one chunk, and the S17 chunk-state adjoint
    # (mamba3_s16_host.mojo _s17_unit) is read only for chunk c + 1 < nc
    # (gen/mamba3_backward.mojo mamba3_s17_operands_kernel), so no hashed
    # gradient depended on it (2026-11-23, lane sab-host-missed-nrl).
    grads_two = blk.backward(_seq(X, 1, 80, dm, skip=4096), _seq(X, 1, 80, dm, skip=8192))
    parts["backward_two_chunks"] = _h(*[np.asarray(grads_two[k]) for k in sorted(grads_two)])
    # Mamba3Block.session_info -> mamba_public_native.mojo:mamba3_session_info ->
    # the session's info operation (op 45 on its registry handle): the counters of the device prefill session the
    # stateless forward above opened. The host column opens none (None there), so
    # the dict is checked, not hashed, and the lane's bits stay the same.
    info = blk.session_info()
    keys = ["backward_recomputes", "backward_reuses", "stages_held", "weight_recopies", "weight_reuses",
            "weight_uploads"]
    if info is not None and (sorted(info) != keys or min(int(info[k]) for k in keys) < 0):  # glue: six counters
        raise AssertionError(f"Mamba3Block.session_info returned {info!r}")
    return _fit(parts, blk, lambda e: (np.asarray(e.forward(_seq(Xh, 2, 16, dm))),))


@lane("transformer")
def _(ml, X, yc, yr, Xh=None):
    dm, nh, nkv, hd, it = 32, 2, 1, 16, 64
    w = _block_weights("transformer", {
        "input_layernorm.weight": (dm,), "post_attention_layernorm.weight": (dm,),
        "q_proj.weight": (nh * hd, dm), "k_proj.weight": (nkv * hd, dm), "v_proj.weight": (nkv * hd, dm),
        "o_proj.weight": (dm, nh * hd), "gate_proj.weight": (it, dm), "up_proj.weight": (it, dm),
        "down_proj.weight": (dm, it)},
        # the two layernorms are the same shape; at ones they were bitwise
        # equal and a swap of them was invisible (2026-09-16, lane/dead-arms)
        near_one=("input_layernorm.weight", "post_attention_layernorm.weight"))
    blk = _built(ml.TransformerBlock(w, n_heads=nh, n_kv_heads=nkv), weights=w)
    parts = _block_fit(blk, _seq(X, 2, 16, dm), _seq(X, 2, 16, dm, skip=1024), dict(max_tokens=32))
    return _fit(parts, blk, lambda e: (np.asarray(_neural_inference(ml, "transformer", e).forward(_seq(Xh, 2, 16, dm))),))


# ---------------------------------------------------------------- low-bit weight lanes (2026-09-17)
# lane/identical-lowbit-inference. Each lane is its base lane with the 2-D
# projection weights PACKED (mojolearn.lowbit: bf16 bits, or int8 codes with
# a power-of-two exponent per row), materialized exactly on this column and
# run through the block's fp32 path; gemm/IDENTICAL_LOWBIT_CONTRACT.md. The
# cells therefore hash the packed model's answer, and the equality of that
# answer with the fp32 block on the materialized weights is asserted by
# python/mojolearn/tests/test_lowbit_weights.py on one box; across columns
# it is this harness's diff. The gemm lanes hash the two profiles directly.


def _lowbit_block_lane(ml, X, Xh, base, fmt):
    if base == "transformer":
        dm, nh, nkv, hd, it = 32, 2, 1, 16, 64
        w = _block_weights(base, {
            "input_layernorm.weight": (dm,), "post_attention_layernorm.weight": (dm,),
            "q_proj.weight": (nh * hd, dm), "k_proj.weight": (nkv * hd, dm), "v_proj.weight": (nkv * hd, dm),
            "o_proj.weight": (dm, nh * hd), "gate_proj.weight": (it, dm), "up_proj.weight": (it, dm),
            "down_proj.weight": (dm, it)},
            near_one=("input_layernorm.weight", "post_attention_layernorm.weight"))
        wp = ml.lowbit.pack(w, fmt)
        blk = _built(ml.TransformerBlock(wp, n_heads=nh, n_kv_heads=nkv), weights=wp)
        state_kw = dict(max_tokens=32)
    elif base == "mamba1":
        dm, di, r = 32, 64, 2
        w = _block_weights(base, {
            "norm.weight": (dm,), "in_proj.weight": (2 * di, dm), "conv1d.weight": (di, 1, 4),
            "conv1d.bias": (di,), "x_proj.weight": (r + 32, di), "dt_proj.weight": (di, r),
            "dt_proj.bias": (di,), "A_log": (di, 16), "D": (di,), "out_proj.weight": (dm, di)},
            ones=("norm.weight",))
        wp = ml.lowbit.pack(w, fmt)
        blk = _built(ml.Mamba1Block(wp), weights=wp)
        state_kw = {}
    elif base == "mamba2":
        dm, di, nh = 32, 64, 1                      # the mamba2 lane's dims
        cd, dip = di + 256, 2 * di + 256 + nh
        w = _block_weights(base, {
            "block_norm.weight": (dm,), "in_proj.weight": (dip, dm), "conv1d.weight": (cd, 1, 4),
            "conv1d.bias": (cd,), "dt_bias": (nh,), "A_log": (nh,), "D": (nh,), "norm.weight": (di,),
            "out_proj.weight": (dm, di)},
            ones=("block_norm.weight", "norm.weight"))
        wp = ml.lowbit.pack(w, fmt)
        blk = _built(ml.Mamba2Block(wp), weights=wp)
        state_kw = {}
    else:
        dm = 32
        di = 2 * dm
        w = _block_weights(base, _mamba3_shapes(dm, di), ones=("block_norm.weight",),
                           near_one=("B_norm.weight", "C_norm.weight"))
        wp = ml.lowbit.pack(w, fmt)
        blk = _built(ml.Mamba3Block(wp), weights=wp)
        state_kw = {}
    assert blk.weight_format == fmt, (base, fmt, blk.weight_format)
    parts = _block_fit(blk, _seq(X, 2, 16, dm), _seq(X, 2, 16, dm, skip=1024), state_kw)
    if base != "transformer":
        # The mamba low-bit lanes are NEURAL_PUBLIC_LANES: the probe is handed
        # `_public_est(name, blk)`, already the public inference class on a CPU
        # column (built from the `_built` weights), so it is asked directly,
        # as the base mamba lanes do. Wrapping it a second time asked
        # `_built_args` of an inference object `_built` never saw.
        return _fit(parts, blk, lambda e: (np.asarray(e.forward(_seq(Xh, 2, 16, dm))),))
    return _fit(parts, blk, lambda e: (np.asarray(_neural_inference(ml, base, e).forward(_seq(Xh, 2, 16, dm))),))


def _mamba3_shapes(dm, di):
    """The Mamba-3 block's weight shapes, the mamba3 lane's dict at nh = 1."""
    nh = 1
    dip = 2 * di + 256 + 3 * nh + 32
    return {
        "block_norm.weight": (dm,), "in_proj.weight": (dip, dm), "dt_bias": (nh,),
        "B_norm.weight": (128,), "C_norm.weight": (128,), "B_bias": (nh, 128), "C_bias": (nh, 128),
        "D": (nh,), "out_proj.weight": (dm, di)}


@lane("transformer-bf16w")
def _(ml, X, yc, yr, Xh=None):
    """The transformer lane with bf16-stored projection weights."""
    return _lowbit_block_lane(ml, X, Xh, "transformer", "bfloat16")


@lane("transformer-int8w")
def _(ml, X, yc, yr, Xh=None):
    """The transformer lane with int8-stored projection weights."""
    return _lowbit_block_lane(ml, X, Xh, "transformer", "int8")


@lane("mamba1-bf16w")
def _(ml, X, yc, yr, Xh=None):
    return _lowbit_block_lane(ml, X, Xh, "mamba1", "bfloat16")


@lane("mamba1-int8w")
def _(ml, X, yc, yr, Xh=None):
    return _lowbit_block_lane(ml, X, Xh, "mamba1", "int8")


@lane("mamba2-bf16w")
def _(ml, X, yc, yr, Xh=None):
    return _lowbit_block_lane(ml, X, Xh, "mamba2", "bfloat16")


@lane("mamba2-int8w")
def _(ml, X, yc, yr, Xh=None):
    return _lowbit_block_lane(ml, X, Xh, "mamba2", "int8")


@lane("mamba3-bf16w")
def _(ml, X, yc, yr, Xh=None):
    return _lowbit_block_lane(ml, X, Xh, "mamba3", "bfloat16")


@lane("mamba3-int8w")
def _(ml, X, yc, yr, Xh=None):
    return _lowbit_block_lane(ml, X, Xh, "mamba3", "int8")


# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (lanes `mlp-bf16w` and `mlp-int8w`: SmallMLPTrainer on lowbit-packed weights, `_lowbit_mlp_lane`.)


@lane("gemm-bf16")
def _(ml, X, yc, yr, Xh=None):
    """`mojolearn.identical.gemm.bf16f32.v1` on the gemm-pinned lane's
    slices: a float32 left operand times a bf16 right operand, and both
    operands bf16, NN and NT."""
    a = np.ascontiguousarray(X[:256]).astype(np.float32)          # 256 x d
    b = np.ascontiguousarray(X[256:256 + 128]).astype(np.float32)  # 128 x d
    bb = np.asarray(ml.linalg.to_bf16(b))
    c1 = ml.linalg.matmul_bf16(a, bb, transpose_b=True)            # 256 x 128
    c2 = ml.linalg.matmul_bf16(np.asarray(ml.linalg.to_bf16(a)), bb, transpose_b=True)
    c3 = ml.linalg.matmul_bf16(np.ascontiguousarray(a[:64].T), np.asarray(ml.linalg.to_bf16(a[64:128])))  # d x d, NN
    return _fit(dict(nt=_h(c1), both=_h(c2), nn=_h(c3), bits=_h(bb)))


@lane("gemm-int8")
def _(ml, X, yc, yr, Xh=None):
    """`mojolearn.identical.gemm.int8i32.v1` on the same slices: the codes
    and exponents the quantizer produces and the dequantized product."""
    a = np.ascontiguousarray(X[:256]).astype(np.float32)
    b = np.ascontiguousarray(X[256:256 + 128]).astype(np.float32)
    qa, ea = ml.linalg.quantize_int8(a)
    qb, eb = ml.linalg.quantize_int8(b)
    c = ml.linalg.matmul_int8((qa, ea), (qb, eb))
    return _fit(dict(codes=_h(np.asarray(qa), np.asarray(qb)), exps=_h(np.asarray(ea), np.asarray(eb)),
                     product=_h(c), dequant=_h(ml.linalg.dequantize_int8(qb, eb))))


@lane("gemm-int15")
def _(ml, X, yc, yr, Xh=None):
    """`mojolearn.identical.gemm.int15i64.v1` on the same slices (lane
    lane/lowbit-int15, 2026-09-29; contract section 6): the planes and
    exponents the quantizer produces, the dequantized product from float32
    operands and from the planes, and the image the planes stand for.

    `planes` hashes both int8 planes of both operands; a code is `hi * 128 +
    lo`, so the planes ARE the codes. `product` is the product from the
    planes and `onecall` the product from the float32 operands, which must
    be the same bytes: the lane holds them to that and records the answer
    as the number `same`, never as an assertion (a raise would read
    REFUSED). `refuses` is 1 when a contracted extent above `INT15_MAX_K`
    is refused by name."""
    a = np.ascontiguousarray(X[:256]).astype(np.float32)
    b = np.ascontiguousarray(X[256:256 + 128]).astype(np.float32)
    ah, al, ea = ml.linalg.quantize_int15(a)
    bh, bl, eb = ml.linalg.quantize_int15(b)
    c = ml.linalg.matmul_int15((ah, al, ea), (bh, bl, eb))
    c1 = ml.linalg.matmul_int15(a, b)
    same = np.array([int(np.asarray(c).tobytes() == np.asarray(c1).tobytes())], dtype=np.int32)
    wide = np.zeros((1, ml.linalg.INT15_MAX_K + 1), dtype=np.float32)
    refuses = np.array([int(_lane_refuses(lambda: ml.linalg.matmul_int15(wide, wide), "65536"))],
                       dtype=np.int32)
    return _fit(dict(planes=_h(np.asarray(ah), np.asarray(al), np.asarray(bh), np.asarray(bl)),
                     exps=_h(np.asarray(ea), np.asarray(eb)),
                     product=_h(c), onecall=_h(c1), flags=_h(same, refuses),
                     dequant=_h(ml.linalg.dequantize_int15(bh, bl, eb))))


def _lane_refuses(fn, text):
    """True when `fn()` raises with `text` in the message. A lane records a
    refusal as a NUMBER and never as an assertion: a raise reads REFUSED,
    which no column total can tell from a pass (the tokenizer lane's note,
    2026-09-15)."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return text in str(exc)
    return False


# The saved-model readers it checks (HostForest, HostGBDT, host_predict,
# host_predict_proba) are the CPU inference surface: no GPU side (vd-verify,
# 2026-11-24).
# literal lanes: tools/identity_admission_guard.py and tools/release_identity_evidence.py read these calls by AST
_one_sided("byte-lm-host-infer", missing="gpu",
           reason="LanguageModelInference is a CPU inference class on every installation")
_one_sided("byte-lm-host-infer-threaded", missing="gpu",
           reason="LanguageModelInference is a CPU inference class on every installation")
_one_sided("byte-lm-host-train", missing="gpu",
           reason="this fixture explicitly requests LanguageModelTrainer(device='cpu'); byte-lm exercises the GPU")


_one_sided("saved-model-host-infer", missing="gpu",
           reason="the saved-model readers HostForest, HostGBDT, host_predict and host_predict_proba "
                  "are the CPU inference surface and take no device")


@lane("saved-model-host-infer")
@floor(rows=(4096, "4096 rows are the rows the host readers were already asked to predict, and they "
                   "still let a depth-8 forest and a depth-6 GBDT grow full depth; the lane checks the "
                   "saved-model readers, not the builders. Chosen 2026-11-05 on "
                   "lane/slow-verification-lanes; no smaller fit measured."))
def _(ml, X, yc, yr, Xh=None):
    """THE PUBLIC SAVED-MODEL CPU INFERENCE SURFACE by its own names:
    `mojolearn.HostForest`, `mojolearn.HostGBDT`, `mojolearn.host_predict`
    and `mojolearn.host_predict_proba`. Lane lane/laneless-public-classes,
    2026-09-19.

    WHAT WAS ALREADY TRUE, AND WHAT WAS NOT. `tools/forest_host_gate.py`
    compares `host_model(<file>).predict` and `.predict_proba` against a
    SHA-256 a GPU box recorded, over 24 committed fixtures (three vendors x
    eight kinds under `verification/records/forest_host/`); that gate is real and it
    passes -- re-run on the M4 at this commit, 8 Apple fixtures IDENTICAL.
    The 2026-09-18 coverage audit is right that HostForest and HostGBDT
    are not two unimplemented algorithms. TWO THINGS IT DOES NOT COVER.
    First, `host_predict` and `host_predict_proba`, the one-call entries the
    package exports, are reached by no gate and no lane; the gate calls
    `host_model`. Second, and this is the one that costs coverage: the gate
    REFUSES a `parallel_groves` archive by name (`tools/forest_host_gate.py`,
    "the host engine is sequential"), a sentence that stopped being true on
    lane/forest-groves-cpu-and-speed (2026-09-17) when
    `ensemble/forest_host_groves.mojo` and `forest_host_groves_prepare/predict/
    release` landed. So the groves HOST engine -- the 32 fixed tree groups
    and the 16/8/4/2/1 fold that a groves-saved model infers with on a CPU --
    had no recorded evidence of any kind. This lane runs all three.

    THE MODELS. The `rf-clf` lane's RandomForestClassifier, the
    `gbdt-symmetric` lane's GradientBoosting and a RandomForestRegressor
    saved with `inference_engine="parallel_groves"`, each written with
    `save` and read back with `HostForest.from_file` / `HostGBDT.from_file`.
    The same estimator parameters as those lanes, fitted on the fixture's
    first 4096 rows (2026-11-05; until then the full fixture).

    THE PARTS. `rf`, `gbdt` and `groves` are the host predictions (and the
    two probability columns) on training rows. `sha` is each host model's
    `model_sha256`, the bytes it will predict with, which moves if the
    ARCHIVE moved even where the predictions round to the same answer.
    `flags` holds what the classes must agree about: that each host model
    answers exactly what the estimator that saved it answers, that
    `host_predict`/`host_predict_proba` on the same FILE answer exactly what
    the loaded object answers, that the engine each archive names is the
    engine the model reports, and the tree counts and class lists.

    THE INFER COLUMN is the held-out probe of the same three host models, so
    the CPU-inference claim is made on rows no forest saw. The MODEL column
    is `n/a:no-save`: a host model is a reader, it writes no file.

    SABOTAGE. The forest family's define is `MOJOLEARN_FOREST_HOST_SABOTAGE`,
    NOT the generic `MOJOLEARN_HOST_SABOTAGE`, which reaches nothing in
    `ensemble/forest_host_predict.mojo`, `gbdt/gbdt_host_predict.mojo` or
    `ensemble/forest_host_groves.mojo`; a column built with the generic one alone
    reads this cell UNMOVED, which a column total cannot tell from a pass.
    Under the family's define all three engines move (the groves engine
    carries a second arm of its own, `MOJOLEARN_FOREST_GROVES_SABOTAGE`).
    MEASURED on the M4, one core, `--repeats 2`, ALL NINE FIXTURES
    (`verification/records/identity/2026-09-19_laneless-public-classes/`):
    the clean prebuilt host set against `-D MOJOLEARN_FOREST_HOST_SABOTAGE=1`
    moves 9 of 9 cells (`base` 3918f891959b852a -> 4f407d8f1968fd09) through
    `rf`, `gbdt`, `groves` and `flags`; the same set against
    `-D MOJOLEARN_HOST_SABOTAGE=1` ALONE moves 0 of 9 and every part reads
    the clean value. `sha` does not move under either, and that is correct:
    it hashes the ARCHIVE the estimator wrote, which the host binding only
    reads."""
    # The three fits on 4096 rows, not 20000 (2026-11-05,
    # lane/slow-verification-lanes): the host predictions were already asked
    # on X[:4096], and this lane checks the saved-model READERS, not the
    # builders (the rf-clf and gbdt-symmetric lanes fit the full fixture).
    # Depth 8 needs at most 256 leaves, so 4096 rows still fill both forests'
    # depth; the groves engine's 32 fixed groups do not depend on rows.
    rows = 4096                                  # FLOORED, see @floor above
    Xr = np.ascontiguousarray(X[:rows])
    held = np.ascontiguousarray(Xh[:512])
    rf = ml.RandomForestClassifier(n_estimators=16, max_depth=8, random_state=7).fit(Xr, yc[:rows])
    gb = ml.GradientBoosting(n_estimators=20, max_depth=6, loss="Logloss").fit(Xr, yc[:rows])
    gr = ml.RandomForestRegressor(n_estimators=16, max_depth=8, random_state=7,
                                  inference_engine="parallel_groves").fit(Xr, yr[:rows])
    with tempfile.TemporaryDirectory(prefix="ib-saved-model-host-") as d:
        paths = {}
        for tag, est in (("rf", rf), ("gbdt", gb), ("groves", gr)):
            paths[tag] = os.path.join(d, f"{tag}.npz")
            est.save(paths[tag])
        hrf = ml.HostForest.from_file(paths["rf"])
        hgb = ml.HostGBDT.from_file(paths["gbdt"])
        hgr = ml.HostForest.from_file(paths["groves"])
        # THE ONE-CALL ENTRIES, on the same files: `host_predict(path, X)` is
        # `host_model(path).predict(X)` and must be its bytes, not a second
        # arithmetic. A fresh load per call is the point -- a user calls these
        # without holding a model.
        one = dict(rf=np.asarray(ml.host_predict(paths["rf"], held)),
                   rf_proba=np.asarray(ml.host_predict_proba(paths["rf"], held)),
                   gbdt=np.asarray(ml.host_predict(paths["gbdt"], held)),
                   gbdt_proba=np.asarray(ml.host_predict_proba(paths["gbdt"], held)),
                   groves=np.asarray(ml.host_predict(paths["groves"], held)))
    flags = np.array([
        # the host model answers what the estimator that saved it answers
        np.asarray(hrf.predict(held)).tobytes() == np.asarray(rf.predict(held)).tobytes(),
        np.asarray(hrf.predict_proba(held)).tobytes() == np.asarray(rf.predict_proba(held)).tobytes(),
        np.asarray(hgb.predict(held)).tobytes() == np.asarray(gb.predict(held)).tobytes(),
        np.asarray(hgb.predict_proba(held)).tobytes() == np.asarray(gb.predict_proba(held)).tobytes(),
        np.asarray(hgr.predict(held)).tobytes() == np.asarray(gr.predict(held)).tobytes(),
        # the one-call entries answer what the loaded object answers
        one["rf"].tobytes() == np.asarray(hrf.predict(held)).tobytes(),
        one["rf_proba"].tobytes() == np.asarray(hrf.predict_proba(held)).tobytes(),
        one["gbdt"].tobytes() == np.asarray(hgb.predict(held)).tobytes(),
        one["gbdt_proba"].tobytes() == np.asarray(hgb.predict_proba(held)).tobytes(),
        one["groves"].tobytes() == np.asarray(hgr.predict(held)).tobytes(),
        # the engine the archive names is the engine the model reports
        hrf.inference_engine == "sequential", hgb.inference_engine == "sequential",
        hgr.inference_engine == "parallel_groves",
        hrf.estimator == "RandomForestClassifier", hgb.estimator == "GradientBoosting",
        hgr.estimator == "RandomForestRegressor",
        hrf.n_trees == 16, hgr.n_trees == 16, hgb.n_trees == gb.n_estimators,
        list(hrf.classes_) == list(rf.classes_),
        hrf.n_features_in_ == rf.n_features_in_,
        # a regressor archive has no predict_proba, and it refuses BY NAME
        _lane_refuses(lambda: hgr.predict_proba(held), "has no predict_proba"),
    ], dtype=np.int64)
    shas = np.frombuffer(b"".join(bytes.fromhex(m.model_sha256())
                                  for m in (hrf, hgb, hgr)), dtype=np.uint8)
    return _fit(dict(rf=_h(np.asarray(hrf.predict(Xr)), np.asarray(hrf.predict_proba(Xr))),
                     gbdt=_h(np.asarray(hgb.predict(Xr)), np.asarray(hgb.predict_proba(Xr))),
                     groves=_h(np.asarray(hgr.predict(Xr))),
                     sha=_h(shas), flags=_h(flags)),
                hrf, lambda e: (np.asarray(e.predict(held)), np.asarray(e.predict_proba(held)),
                                np.asarray(hgb.predict(held)), np.asarray(hgb.predict_proba(held)),
                                np.asarray(hgr.predict(held))))


#: THE OPERAND `lowbit-conversions` CONVERTS: a 2-D block of the fixture,
#: the only rank `pack_one` takes. 64 x 16 is 1,024 elements, which reshape
#: into the 1-D and 3-D bit buffers `widen_bf16` is asked for -- the ranks
#: the model loader hands it for a norm weight and an embedding table and
#: that `pack_one` refuses by name.
LOWBIT_ROWS, LOWBIT_COLS = 64, 16


def _lowbit_operands(A):
    """(2-D float32 block, the bf16 bit buffer reshaped 1-D, and 3-D) from a
    fixture slab. The reshapes are of the SAME bits, so a shape that moved
    is visible in `widened` without a second conversion."""
    return np.ascontiguousarray(A[:LOWBIT_ROWS, :LOWBIT_COLS]).astype(np.float32)


# The pure-Python spelling of the four low-bit seams, `checks/numerics.mojo`
# written over Python ints, per element. It lived in `mojolearn.lowbit` as a
# host fallback until pyglue-sweep (2026-10-03) made the conversion Mojo only;
# the oracle stays here, in the harness, so `lowbit-conversions` still checks
# the compiled seam against an independent construction and never NumPy.
# Infinity and its test without a math module (the wheel's audit refuses
# platform math, and the product's `_portable_math` is not the harness's to
# import): `x == x and x - x != 0.0` is true exactly for an infinity.
_LB_INF = float("inf")


def _lb_isinf(v):
    return v == v and v - v != 0.0


def _lbpy_f32(v):
    import struct
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return _LB_INF if v > 0 else -_LB_INF


def _lbpy_ftz_bits(x):
    if (x & 0x7F800000) == 0 and (x & 0x007FFFFF) != 0:
        return x & 0x80000000
    return x


def _lbpy_ftz(v):
    # v is a nonzero subnormal here, so its sign is `v < 0`
    if v != 0.0 and abs(v) < 1.1754943508222875e-38 and not _lb_isinf(v) and v == v:
        return -0.0 if v < 0.0 else 0.0
    return v


def _lbpy_pow2_f32(e):
    if e > 127:
        return _LB_INF
    if e < -126:
        return 0.0
    # Exact powers of two from Python ints (2**-126 is a normal double, so the
    # division is exact); `_portable_math.ldexp` was deleted by 3db84bb031 and
    # the lowbit-conversions lane raised AttributeError (smoke-triage 2026-11-15).
    return float(1 << e) if e >= 0 else 1.0 / float(1 << -e)


def _lbpy_to_bf16(a):
    """`f32_to_bf16_bits_rne` per element (DEVIATION 2901)."""
    u = [int(v) for v in np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).ravel()]
    out = []
    for b in u:
        b = _lbpy_ftz_bits(b)
        if (b & 0x7F800000) == 0x7F800000 and (b & 0x007FFFFF) != 0:
            out.append(((b >> 16) | 0x0040) & 0xFFFF)
        else:
            out.append(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF)
    return np.array(out, dtype="<u2").reshape(np.shape(a))


def _lbpy_from_bf16(bits):
    """`bf16_bits_to_f32` per element (DEVIATION 2900): the shift, exact."""
    h = [int(v) for v in np.ascontiguousarray(bits, dtype="<u2").ravel()]
    return np.array([v << 16 for v in h], dtype="<u4").view("<f4").reshape(np.shape(bits))


def _lbpy_quantize_int8(a):
    """`quantize_rows_int8` (DEVIATIONS 2902, 2903, 2905)."""
    import struct
    a = np.ascontiguousarray(a, dtype=np.float32)
    rows, cols = a.shape
    u = np.array([_lbpy_ftz_bits(int(v)) for v in a.view(np.uint32).ravel()], dtype="<u4")
    xf = [float(v) for v in u.view("<f4")]
    codes = [0] * (rows * cols)
    exps = [0] * rows
    for r in range(rows):
        base = r * cols
        best = 0.0
        for c in range(cols):
            v = abs(xf[base + c])
            if v > best:
                best = v
        if best == 0.0 or best != best:
            e = 0
        else:
            bits = struct.unpack("<I", struct.pack("<f", best))[0] if not _lb_isinf(best) else 0x7F800000
            e = (((bits >> 23) & 0xFF) - 127) - 6
        exps[r] = e
        scale = _lbpy_pow2_f32(-e)
        for c in range(cols):
            x = xf[base + c]
            if x != x:
                continue
            s = _lbpy_ftz(_lbpy_f32(x * scale))
            if s != s:
                continue
            if _lb_isinf(s):
                rr = 127.0 if s > 0 else -127.0
            else:
                rr = float(round(s))
            rr = min(127.0, max(-127.0, rr))
            codes[base + c] = int(rr)
    return (np.array(codes, dtype="<i1").reshape(rows, cols), np.array(exps, dtype="<i4"))


def _lbpy_dequantize_int8(codes, exponents):
    """`dequant_int8_pinned` per element (DEVIATION 2904): `ftz(q * 2^e)`."""
    q = np.ascontiguousarray(codes, dtype="<i1")
    rows, cols = q.shape
    e = [int(v) for v in np.ascontiguousarray(exponents, dtype="<i4")]
    qf = [int(v) for v in q.ravel()]
    out = []
    for r in range(rows):
        scale = _lbpy_pow2_f32(e[r])
        for c in range(cols):
            out.append(_lbpy_ftz(_lbpy_f32(float(qf[r * cols + c]) * scale)))
    return np.array(out, dtype="<f4").reshape(rows, cols)


@lane("lowbit-conversions")
def _(ml, X, yc, yr, Xh=None):
    """THE LOW-BIT CONVERSION SEAMS THEMSELVES (`python/mojolearn/lowbit.py`,
    contract `gemm/IDENTICAL_LOWBIT_CONTRACT.md` clauses L-1 through L-6), as
    a user reaches them: `lowbit.pack_one`, `lowbit.materialize_one`,
    `lowbit.widen_bf16`, `lowbit.format_of`, `lowbit.is_packed` and
    `linalg.from_bf16`. Lane lane/laneless-public-classes, 2026-09-19.

    WHY A LANE AND NOT ONLY THE `*-bf16w` LANES. Ten lanes already run blocks
    whose weights were packed, but every one of them hashes a BLOCK OUTPUT:
    a logit, a hidden state, a GEMM product. A conversion defect that the
    following fp32 GEMM happens to absorb -- a bf16 rounded down instead of
    to nearest even, an int8 row exponent off by one -- is a DIFFERENT MODEL
    on disk and those cells can still agree. What is hashed here is the
    STORED BYTES: the bf16 bit buffer, the int8 codes and their per-row
    exponents, and the float32 each materializes back to.

    THE PARTS. `bf16_bits` and `int8` are what `pack_one` writes, which is
    what a low-bit checkpoint holds. `materialized` is `materialize_one` of
    each, the exact float32 an inference class actually computes with.
    `widened` is `widen_bf16` on the SAME bits reshaped 1-D and 3-D, the
    ranks `pack_one` refuses and the model loader needs. `f32_copy` is
    `pack_one(x, "float32")`, the identity arm, which must be x's bytes.
    `linalg` is `linalg.from_bf16`, the public linalg spelling of the same
    widening. `flags` carries the two predicates (`is_packed`, `format_of`,
    including the refusal of a dict that mixes formats), the shape and
    format each packed object reports, the refusals `pack_one` owes, and
    the four AGREEMENTS BETWEEN SPELLINGS below.

    THE TWO SPELLINGS, AND NO FALLBACK. `lowbit.py` converts through the
    linalg extension's kernels on a GPU column and through
    `_mojolearn_linalg_host` on a CPU column; with neither loaded it
    refuses by name (pyglue-sweep 2026-10-03 removed the pure-Python host
    fallback). The pure-Python integer construction now lives in this
    harness as `_lbpy_*`, and the four agreement flags hold the spelling
    that RAN to it. The old silent-fallback slot in `flags` is a constant 0
    so the vector, and this cell's bits, did not move.

    SABOTAGE, AND THE ARM THAT DID NOT EXIST UNTIL THIS LANE.
    `-D MOJOLEARN_HOST_SABOTAGE=1` on the linalg family reaches
    `gemm_oracle`'s leaf and `gemm_int8_oracle`'s dequantized cell and
    NOTHING ELSE: `widen_bf16`, `narrow_bf16`, `quantize_rows_int8` and
    `dequantize_rows_int8` in `gemm/host/gemm_lowbit_oracle.mojo` -- the
    whole of L-1 through L-6, and every byte this lane hashes -- carried no
    arm at all. Measured: with the family define alone this cell is
    UNMOVED. So the four seams were given one, `MOJOLEARN_LOWBIT_CONVERT_SABOTAGE`
    (a low-bit flip on a bf16 pattern and an int8 code, the fp32 value flip
    on a widened or dequantized float32, so no input can make any of them a
    no-op), named for the linalg family in
    `host_surface.GATE_SABOTAGE_OWN_DEFINES` so the gate's sabotage set
    carries it beside the family one. MEASURED on the M4, one core,
    `--repeats 2`, ALL NINE FIXTURES
    (`verification/records/identity/2026-09-19_laneless-public-classes/`):
    the clean prebuilt host set against a linalg binding built with BOTH
    defines moves 9 of 9 cells (`base` 0ff2da2cf430c48a -> d58be6e94de78728)
    through `bf16_bits`, `int8`, `materialized`, `widened`, `linalg` and
    `flags`; against `-D MOJOLEARN_HOST_SABOTAGE=1` ALONE it moves 0 of 9
    and every part reads the clean value, which is the measurement the
    paragraph above reports. `f32_copy` does not move under either and
    cannot: `pack_one(x, "float32")` is a copy that touches no binding.

    A clean build of the edited oracle changes no shipping bit. The 15 other
    linalg and low-bit cells (`gemm-bf16`, `gemm-int8`, `gemm-pinned`,
    `gemm-transposed`, `cholesky` and the ten `*-bf16w`/`*-int8w` lanes) hash
    exactly what the pre-edit prebuilt binding hashed, base fixture, measured
    in the same directory."""
    a2 = _lowbit_operands(X)
    bf = ml.lowbit.pack_one(a2, "bfloat16")
    q8 = ml.lowbit.pack_one(a2, "int8")
    f32 = ml.lowbit.pack_one(a2, "float32")
    bits = np.asarray(bf.bits)
    codes, exps = np.asarray(q8.codes), np.asarray(q8.exponents)
    mbf = np.asarray(ml.lowbit.materialize_one(bf))
    mq8 = np.asarray(ml.lowbit.materialize_one(q8))
    w1 = np.asarray(ml.lowbit.widen_bf16(bf.bits.reshape((LOWBIT_ROWS * LOWBIT_COLS,))))
    w3 = np.asarray(ml.lowbit.widen_bf16(bf.bits.reshape((4, LOWBIT_ROWS // 4, LOWBIT_COLS))))
    lin = np.asarray(ml.linalg.from_bf16(bf.bits))
    # The pure-Python spelling of the same four seams, the harness's own
    # `_lbpy_*` oracle above; it is `checks/numerics.mojo` written over Python
    # ints and never a NumPy vectorization, so agreeing with it is a claim
    # about the compiled seam and not about NumPy.
    py_bits = _lbpy_to_bf16(a2)
    py_wide = _lbpy_from_bf16(bits)
    py_codes, py_exps = _lbpy_quantize_int8(a2)
    py_deq = _lbpy_dequantize_int8(np.asarray(q8.codes), np.asarray(q8.exponents))

    def _refuses(fn, text):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            return text in str(exc)
        return False

    flags = np.array([
        ml.lowbit.is_packed(bf), ml.lowbit.is_packed(q8),
        ml.lowbit.is_packed(a2), ml.lowbit.is_packed(f32),
        ml.lowbit.format_of({"w": bf}) == "bfloat16",
        ml.lowbit.format_of({"w": q8}) == "int8",
        ml.lowbit.format_of({"w": a2}) == "float32",
        ml.lowbit.format_of([bf, a2]) == "bfloat16",
        _refuses(lambda: ml.lowbit.format_of({"a": bf, "b": q8}), "store a model one way"),
        bf.format == "bfloat16" and tuple(bf.shape) == (LOWBIT_ROWS, LOWBIT_COLS),
        q8.format == "int8" and tuple(q8.shape) == (LOWBIT_ROWS, LOWBIT_COLS),
        _refuses(lambda: ml.lowbit.pack_one(a2[:, 0], "bfloat16"), "must be 2-D to pack"),
        _refuses(lambda: ml.lowbit.pack_one(a2, "float16"), "unknown format"),
        # the same bits three ways: materialize_one, widen_bf16 at two other
        # ranks, and the public linalg entry
        lin.tobytes() == mbf.tobytes(),
        w1.tobytes() == mbf.tobytes(),
        w3.tobytes() == mbf.tobytes(),
        np.asarray(f32).tobytes() == a2.tobytes(),
        # the spelling that RAN against the pure-Python construction
        py_bits.tobytes() == bits.tobytes(),
        py_wide.tobytes() == mbf.tobytes(),
        np.asarray(py_codes).tobytes() == codes.tobytes(),
        np.asarray(py_exps).tobytes() == exps.tobytes(),
        py_deq.tobytes() == mq8.tobytes(),
        # THE SILENT-FALLBACK TRIPWIRE: 0 on every column. The host fallback
        # it watched for no longer exists (pyglue-sweep 2026-10-03: the
        # conversion is Mojo only), so the slot is a constant 0 that keeps
        # the flags vector, and the cell's bits, unchanged.
        False,
    ], dtype=np.int64)
    return _fit(dict(bf16_bits=_h(bits), int8=_h(codes, exps),
                     materialized=_h(mbf, mq8), widened=_h(w1, w3),
                     f32_copy=_h(np.asarray(f32)), linalg=_h(lin), flags=_h(flags)))


# ---------------------------------------------------------------- lanes (2026-09-14, the claim-surface census)
# Every public constructor value that selects a DIFFERENT NUMERIC PATH (a
# kernel, an objective, a sampler, a solver, a metric, a reduction) and that
# no lane above pins.
# Each lane below bundles the values that share a fit so the cell count stays
# near one per uncovered kernel. Sizes match the lanes above. Where a value
# needs a target the fixture does not have (positive, three classes, a NaN),
# the lane derives it from the fixture bytes by a rule here, never from a
# host BLAS or a host transcendental.

def _three_class_centered(X):
    """Targets in 0..2 from the two unperturbed columns split at their
    MEDIANS, so every fixture carries all three classes (a split at zero
    leaves the `negative` fixture one class, which the multiclass losses
    refuse by name)."""
    return ((X[:, 3] > np.median(X[:, 3])).astype(np.int32)
            + (X[:, 4] > np.median(X[:, 4])).astype(np.int32)).astype(np.int32)


def _pos(y):
    """A strictly positive regression target: |y| + 1, elementwise."""
    return (np.abs(y) + np.float32(1.0)).astype(np.float32)


def _with_nan(X):
    """The fixture with NaN in every eighth row, so a quantizer's nan_mode has
    something to place. No fixture carries a NaN (the other lanes would refuse
    it), so the GBDT nan lanes make their own.

    THE NaN MUST REACH A SPLIT (2026-09-16, lane/dead-arms). Until today this
    wrote NaN into columns 5, 6 and 7 only. `labels_for` builds `y_clf` from
    columns 3 and 4 alone, so the fitted ensemble split on columns 3 and 4
    alone and no NaN ever reached a split decision. `nan_mode="Min"` and
    `nan_mode="Max"` therefore hashed the SAME bytes at 1500, 6000 and 20000
    rows and the `gbdt-nan-modes` lane could not fail. Measured:

        shipped 5:8 nan cols [5, 6, 7]       min=a21e31ec9cc7597d max=a21e31ec9cc7597d
        this fixture, nan cols [3, 4, 5, 6, 7] min=5d7ce7cc59e261b0 max=e57525a0fb5169d2

    So column 3 and column 4 carry a NaN too, STAGGERED (3 on every eighth
    row, 4 four rows later) so that no row loses both label columns at once
    and both split columns are placed independently. Columns 5, 6 and 7 keep
    their NaN, which is what makes the fixture place a NaN on a column the
    trees do NOT split on as well as on the two they do. `labels_for` is
    applied to the CLEAN fixture, so no label moves."""
    Xn = X.copy()
    Xn[::8, 5:8] = np.float32(np.nan)
    Xn[::8, 3] = np.float32(np.nan)
    Xn[4::8, 4] = np.float32(np.nan)
    return Xn


def _affinity(P):
    """A dense affinity for the precomputed spectral lane, from fixed-order
    float64 host arithmetic (elementwise, no BLAS, no transcendental):
    1 / (1 + d2) where d2 is under the matrix median, else exactly zero
    (COO conversion drops the zeros, as cuML's does)."""
    Q = P.astype(np.float64)
    d2 = np.zeros((Q.shape[0], Q.shape[0]), dtype=np.float64)
    for j in range(Q.shape[1]):
        col = Q[:, j]
        d2 = d2 + (col[:, None] - col[None, :]) ** 2
    t = float(np.median(d2))
    A = np.where(d2 < t, 1.0 / (1.0 + d2), 0.0)
    return np.ascontiguousarray(A.astype(np.float32))


def _cross_affinity(Q, P):
    """The affinity of rows Q to the training rows P under `_affinity`'s
    rule: 1 / (1 + d2) where d2 is under the TRAINING matrix's median (the
    threshold `_affinity(P)` used), else exactly zero. Fixed-order float64
    host arithmetic, elementwise."""
    Pd = P.astype(np.float64)
    Qd = Q.astype(np.float64)
    d2 = np.zeros((Pd.shape[0], Pd.shape[0]), dtype=np.float64)
    c2 = np.zeros((Qd.shape[0], Pd.shape[0]), dtype=np.float64)
    for j in range(Pd.shape[1]):
        col = Pd[:, j]
        d2 = d2 + (col[:, None] - col[None, :]) ** 2
        c2 = c2 + (Qd[:, j][:, None] - col[None, :]) ** 2
    t = float(np.median(d2))
    return np.ascontiguousarray(np.where(c2 < t, 1.0 / (1.0 + c2), 0.0).astype(np.float32))


def _exact_prob(n, seed):
    """A probability vector with no host fold: ranks (k+1)/S with S the
    integer n(n+1)/2, permuted by the hashed stream."""
    order = np.argsort(_hashed_uniform(n, 1, seed).reshape(-1), kind="stable")
    ranks = (order.astype(np.float64) + 1.0) / float(n * (n + 1) // 2)
    return ranks.astype(np.float32)


# -- trees

@lane("rf-clf-entropy-log2-noboot")
def _(ml, X, yc, yr, Xh=None):
    """Entropy splits, log2 features, no bootstrap, a level-order leaf cap."""
    m = ml.RandomForestClassifier(n_estimators=16, max_depth=8, random_state=7, criterion="entropy",
                                  max_features="log2", bootstrap=False, max_leaves=64).fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("rf-clf-balanced-parallel")
def _(ml, X, yc, yr, Xh=None):
    """class_weight selects the weighted fit entry; parallel_groves the
    other predict kernel and a resident device model."""
    m = ml.RandomForestClassifier(n_estimators=16, max_depth=8, random_state=7, class_weight="balanced",
                                  inference_engine="parallel_groves").fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("rf-reg-poisson")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RandomForestRegressor(n_estimators=16, max_depth=8, random_state=7, criterion="poisson",
                                 max_features="sqrt", max_samples=0.6).fit(X, _pos(yr))
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("rf-reg-gamma-ig")
@floor(rows=(2048, "2048 rows still let both depth-8 forests reach 256 leaves and keep every node's "
                   "histogram multi-block (1 + batch + rows / TPB_DEFAULT blocks, ensemble/decisiontree/"
                   "batched_levelalgo/builder.mojo:757); the identical route has no row gate. Set "
                   "2026-11-05 on lane/slow-verification-lanes, near the measured 1500 rf floors."))
def _(ml, X, yc, yr, Xh=None):
    """Two fits, gamma and inverse gaussian, on a strictly positive target."""
    # 2048 rows, not 20000 (2026-11-05, lane/slow-verification-lanes): the
    # two criteria are the point, and the host column's fit is linear in rows.
    rows = 2048                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]   # rows are a fixture size, not a claim
    y = _pos(yr)
    g = ml.RandomForestRegressor(n_estimators=16, max_depth=8, random_state=7, criterion="gamma").fit(X, y)
    i = ml.RandomForestRegressor(n_estimators=16, max_depth=8, random_state=7,
                                 criterion="inverse_gaussian", max_features=None).fit(X, y)
    return _fit(dict(gamma=_h(g.predict(X)), inverse_gaussian=_h(i.predict(X))),
                g, lambda e: (e.predict(Xh),))


@lane("et-clf-entropy-bestfirst")
def _(ml, X, yc, yr, Xh=None):
    """max_leaf_nodes selects the best-first frontier grower, a different
    builder from the level-wise one every other forest lane runs."""
    m = ml.ExtraTreesClassifier(n_estimators=16, random_state=7, criterion="entropy", max_leaf_nodes=32,
                                max_features=4).fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("et-reg-bootstrap-parallel")
def _(ml, X, yc, yr, Xh=None):
    m = ml.ExtraTreesRegressor(n_estimators=16, max_depth=8, random_state=7, max_features="log2",
                               bootstrap=True, max_samples=0.5, inference_engine="parallel_groves").fit(X, yr)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("gbdt-multiclass")
def _(ml, X, yc, yr, Xh=None):
    """MultiClass with class weights on the three-class target."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. All three median-split classes stay
    # present on every prefix. 4000 rows keep the root leaf above
    # GATHER_INPLACE_SIZE 1024 (split_points.mojo:829, both reorder arms) and
    # two BK_CHUNK 2048 partials, the second ragged (bin_keyed_stats.mojo:62);
    # the tree count is not what this lane checks.
    rows, trees = 4000, 8
    X = X[:rows]
    t = _three_class_centered(X)
    m = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="MultiClass",
                            class_weights=[1.0, 2.0, 0.5]).fit(X, t)
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-onevsall")
def _(ml, X, yc, yr, Xh=None):
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. All three median-split classes stay
    # present on every prefix. 4000 rows keep the root leaf above
    # GATHER_INPLACE_SIZE 1024 (split_points.mojo:829, both reorder arms) and
    # two BK_CHUNK 2048 partials, the second ragged (bin_keyed_stats.mojo:62);
    # the tree count is not what this lane checks.
    rows, trees = 4000, 8
    X = X[:rows]
    m = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="MultiClassOneVsAll").fit(X, _three_class_centered(X))
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-multiclass-defaults")
def _(ml, X, yc, yr, Xh=None):
    """Public multiclass defaults: Bayesian bootstrap and random strength one."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. Eight trees still carry eight
    # bootstraps and the noise's model-length decay. 4000 rows keep the root
    # leaf above GATHER_INPLACE_SIZE 1024 (split_points.mojo:829, both reorder
    # arms) and two BK_CHUNK 2048 partials, the second ragged
    # (bin_keyed_stats.mojo:62); the tree count is not what this lane checks.
    rows, trees = 4000, 8
    X = X[:rows]
    target = _three_class_centered(X)
    parts = {}
    m = None
    for loss in ("MultiClass", "MultiClassOneVsAll"):
        m = ml.GradientBoosting(n_estimators=trees, max_depth=6, loss=loss,
                                class_weights=[1.0, 2.0, 0.5]).fit(X, target)
        parts[loss] = _h(m.predict(X), m.predict_proba(X))
    return _fit(parts, m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-parametric-losses")
@floor(rows=(1500, "1500 rows was measured to cost no detection against the 20000 this lane used to fit "
                   "(2026-09-16, the shrink-blindness audit): the eleven loss parts "
                   "still separate into ten distinct hashes, and the union of columns the fitted "
                   "ensembles actually split on is at least 13 of 16. Nothing below 1500 is measured."))
def _(ml, X, yc, yr, Xh=None):
    """The ten losses no lane above fits, eight trees of depth four each:
    four take a mandatory parameter; CrossEntropy takes a probability
    target; the rest a positive target."""
    rows = 1500                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]   # rows are a fixture size, not a claim (2026-09-16)
    y = _pos(yr)
    fits = {
        "Quantile": dict(), "MAE": dict(), "LogLinQuantile": dict(), "MAPE": dict(), "Poisson": dict(),
        "Lq": dict(loss_q=3.0), "Expectile": dict(loss_alpha=0.3),
        "Tweedie": dict(loss_variance_power=1.5), "Huber": dict(loss_delta=1.0),
    }
    # lane verify-light-1, 2026-11-28 (`_Dealer`): Quantile is the anchor on every cell, the other nine losses are
    # dealt to `base` and one other fixture each (lane verify-strength-1)
    parts, first, deal = {}, None, _Dealer()
    for loss, kw in deal.units(list(fits.items())):
        m = _gbdt(ml.GradientBoosting, n_estimators=8, max_depth=4, loss=loss, **kw).fit(X, y)
        parts[loss] = _h(m.predict(X))
        first = first or m
    if deal.take():
        ce = _gbdt(ml.GradientBoosting, n_estimators=8, max_depth=4, loss="CrossEntropy").fit(X, yc.astype(np.float32))
        parts["CrossEntropy"] = _h(ce.predict(X))
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-lossguide-newtoncosine")
@floor(rows=(1500, "at 1500 rows the fitted ensemble still splits on ALL 16 columns despite "
                   "feature_fraction=0.5, and 13 of its 20 trees still reach max_leaves=32 "
                   "(2026-09-16, the shrink-blindness audit). Fewer rows starve "
                   "the lossguide split budget this lane exists to exercise."))
def _(ml, X, yc, yr, Xh=None):
    """NewtonCosine, the child-hessian and split-gain and leaf-count
    thresholds, column subsampling, random strength, Bernoulli bootstrap,
    gradient leaves with three iterations: one Lossguide fit."""
    rows = 1500                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]   # rows are a fixture size, not a claim (2026-09-16)
    # lane verify-light-1, 2026-11-28: 6 trees (was 20; 16 s a cell on the 0.9.0 Apple record): every tree runs the
    # Lossguide budget, the thresholds, the column sample, the noise, the bootstrap and three gradient steps
    m = _gbdt(ml.GradientBoosting, n_estimators=6, max_leaves=32, grow_policy="Lossguide", loss="Logloss",
                            score_function="NewtonCosine", min_child_hessian=1.0, min_split_gain=0.01,
                            min_data_in_leaf=8, feature_fraction=0.5, random_strength=1.0,
                            bootstrap_type="Bernoulli", subsample=0.7,
                            leaf_estimation_method="Gradient", leaf_estimation_iterations=3).fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("gbdt-pointwise-l2-bayesian-eval")
def _(ml, X, yc, yr, Xh=None):
    """The pointwise searcher, L2 scores, Bayesian bootstrap with a
    temperature, boost from average on Logloss, an eval set with
    iteration-based early stopping and best-model truncation, and row
    weights: one symmetric fit."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. The eval set is cut to the same 4000
    # held-out rows. 4000 rows keep the root leaf above GATHER_INPLACE_SIZE 1024
    # (split_points.mojo:829, both reorder arms) and two BK_CHUNK 2048 partials,
    # the second ragged (bin_keyed_stats.mojo:62); the tree count is not what
    # this lane checks.
    rows, trees = 4000, 8
    X, yc = X[:rows], yc[:rows]
    w = _hw((X.shape[0],), "gbdt-eval:sample_weight", 0.5, 1.5)
    ych = labels_for(Xh, HELDOUT_SEED)[0][:rows]
    Xe = Xh[:rows]
    m = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="Logloss", score_function="L2",
                            use_pointwise_searcher=True, bootstrap_type="Bayesian", bagging_temperature=0.5,
                            boost_from_average=True, od_type="Iter", od_wait=5, use_best_model=True
                            ).fit(X, yc, sample_weight=w, eval_set=(Xe, ych))
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh)))


@lane("gbdt-exact-mae")
def _(ml, X, yc, yr, Xh=None):
    """The Exact (weighted quantile) leaf estimator and the Poisson bootstrap."""
    m = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, loss="MAE", leaf_estimation_method="Exact",
                            bootstrap_type="Poisson", subsample=0.6).fit(X, yr)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


@lane("gbdt-categorical-ctr")
def _(ml, X, yc, yr, Xh=None):
    """A categorical feature and a one-hot feature (disjoint: cat_features
    makes its own one-hot decision) with permutation_count=2, on the coded
    columns of _coded. NO CTR IS BUILT HERE: _coded's column 0 holds two
    categories, at or below the GPU one_hot_max_size of 2, so train makes it
    a one-hot column, no permutation-dependent feature exists and the fit
    runs one permutation (the Apple column's model texts on all nine
    fixtures carry no ctr record, dumped on the M4 2026-09-15). This lane
    measures the one-hot categorical arm; a CTR column needs a source with
    more than two categories."""
    m = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, loss="Logloss", cat_features=[0],
                            one_hot_features=[1], permutation_count=2,
                            ctr_estimation_permutation_id=0).fit(_coded(X), yc)
    return _fit(dict(predict=_h(m.predict(_coded(X)))), m, lambda e: (e.predict(_coded(Xh)),))


#: lane/inference-gbdt-ctr-tables (2026-09-15). The saved-model directory
#: of the two CTR table lanes: a GPU column FITS and writes
#: `<dir>/<lane>.<fixture>.npz` (repeat 0); a CPU column, whose training
#: path refuses CTR tables by name, LOADS that file through
#: `mojolearn.host_model` instead of fitting, so its train, infer and batch
#: cells are HostGBDT's predictions from the GPU's own saved model and its
#: model cell is that file's hash.
GBDT_CTR_MODELS_ENV = "MOJOLEARN_IDENTITY_GBDT_CTR_MODELS"


def _rank_codes(col, cuts):
    """Dense codes from the RANK of a column (a stable argsort, ties by row
    order), cut at the fractions `cuts`: host arithmetic only, the same
    bytes on every box, every code present, uneven group sizes."""
    n = col.shape[0]
    ranks = np.empty(n, dtype=np.int64)
    ranks[np.argsort(col, kind="stable")] = np.arange(n, dtype=np.int64)
    return np.searchsorted(np.asarray(cuts, dtype=np.float64), ranks.astype(np.float64) / n,
                           side="right").astype(np.int64)


def _ctr_tables_x(X, heldout=False):
    """gbdt-categorical-ctr-tables' input: column 0 has eight categories
    (seven rank groups of column 3 and an eighth held by ONE training row),
    column 1 five (rank groups of column 4), both above the GPU
    one_hot_max_size of 2, so each becomes four CTR columns (Borders at three
    priors and FeatureFreq); column 2 is a two-category one-hot column; then
    the first eight numeric columns. On the held-out rows every 97th row
    carries category 8 and every 101st category 12 in column 0 (never seen
    in training), every 89th category 7 (seen once), every 103rd category 9
    in column 1 (never seen)."""
    c0 = _rank_codes(X[:, 3], (0.30, 0.50, 0.65, 0.77, 0.86, 0.93))
    c1 = _rank_codes(X[:, 4], (0.20, 0.45, 0.70, 0.90))
    c2 = (X[:, 5] > np.median(X[:, 5])).astype(np.int64)
    rows = np.arange(X.shape[0])
    if heldout:
        c0[rows % 89 == 0] = 7
        c0[rows % 97 == 0] = 8
        c0[rows % 101 == 0] = 12
        c1[rows % 103 == 0] = 9
    else:
        c0[int(np.argsort(X[:, 6], kind="stable")[-1])] = 7
    return np.ascontiguousarray(np.column_stack(
        [c0.astype(np.float32), c1.astype(np.float32), c2.astype(np.float32), X[:, :8]]).astype(np.float32))


def _ctr_tables_xh(Xh):
    return _ctr_tables_x(Xh, heldout=True)


def _tensor_ctr_x(X, heldout=False):
    """gbdt-tensor-ctr-tables' input: two categorical source columns (four
    rank groups of column 3 plus a fifth category held by ONE training row,
    four rank groups of column 4), then the first four numeric columns. On
    the held-out rows every 89th row carries source 0 category 4 (the
    combinations seen once, or never), every 97th category 6 (past its
    cardinality, the empty-value key)."""
    c0 = _rank_codes(X[:, 3], (0.40, 0.70, 0.90))
    c1 = _rank_codes(X[:, 4], (0.25, 0.55, 0.80))
    rows = np.arange(X.shape[0])
    if heldout:
        c0[rows % 89 == 0] = 4
        c0[rows % 97 == 0] = 6
    else:
        c0[int(np.argsort(X[:, 6], kind="stable")[-1])] = 4
    return np.ascontiguousarray(np.column_stack(
        [c0.astype(np.float32), c1.astype(np.float32), X[:, :4]]).astype(np.float32))


def _tensor_ctr_xh(Xh):
    return _tensor_ctr_x(Xh, heldout=True)


def _tensor_ctr_y(Xt):
    """The combination's learn frequency, float32, plus a small numeric
    term: a target the tensor FeatureFreq column predicts and neither source
    alone does."""
    key = Xt[:, 0].astype(np.int64) * 16 + Xt[:, 1].astype(np.int64)
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    freq = counts[inverse].astype(np.float64) / Xt.shape[0]
    return (freq * 10.0 + 0.01 * Xt[:, 2].astype(np.float64)).astype(np.float32)


def _ctr_saved_or_fit(ml, fit):
    """The estimator a CTR table lane answers with: fitted (and saved,
    under GBDT_CTR_MODELS_ENV, on repeat 0) on a GPU column; on a CPU
    column the HostGBDT of the saved file, tagged with its path. The column
    is the lane's side (`_lane_side()`), never the process's backend."""
    lane_name, fx, repeat = (_DUMP_TAG.split("/") + ["", "", ""])[:3]
    d = os.environ.get(GBDT_CTR_MODELS_ENV, "").strip()
    path = os.path.join(d, f"{lane_name}.{fx}.npz") if d and lane_name else None
    if _lane_side() == "cpu":
        if not d:
            from mojolearn._verification_ctr_models import resolve_model
            path = resolve_model(lane_name, fx)
        if not path or not os.path.isfile(path):
            raise RuntimeError(f"CPU training refuses CTR tables by name; set {GBDT_CTR_MODELS_ENV} to the "
                               f"directory of this lane's GPU-saved models (no {path})")
        est = ml.host_model(path)
        # the train and batch cells predict through this object, so it takes
        # _probe_fit_host's guard: a forest binding loaded earlier under the
        # shared module name (host_record reads MOJOLEARN_HOST_DIR) is not the
        # MOJOLEARN_FOREST_HOST_BINARY asked for
        _require_named_forest_binding(ml)
        est.identity_saved_path = path
        return est
    est = fit()
    if path and repeat == "0":
        os.makedirs(d, exist_ok=True)
        est.save(path)
    return est


# THE TREE COUNTS OF THE GBDT GAP AND CATEGORICAL LANES (lane/verify-speed-1, 2026-11-28; Andrew: the cells over a
# minute get smaller fixtures). The 0.9.0 Apple record (0f0842675b, apple-m4, 3 workers) spent about 5,800 of its
# 17,234 cell-seconds in these 23 lanes, 20-144 s a cell, while the CPU column took 2-19 s for all nine cells of each
# and the L40S 1.2-5 s a cell: on Metal every tree pays its per-level dispatches and waits, so the cost follows the
# tree count, not the rows. Every arm that names these lanes (tools/identity_lanes/coverage_sabotage.tsv: the leaf
# rescale, the fused cursor, the CTR prior, the Ordered permutation, prefix, fold weight and fold cursor, the
# non-symmetric L2 lambda and TakeBin, the multi walk, the searcher leaf, FeatureFreq, the query and Exact weights,
# the feature sample, the eval planes, the second-order planes, the permutation partition and export, the ordered
# CTR scan) faults a body every tree runs, from the first tree on (the cursor arms from the second), and every fit
# hashes its `digest_` (each split and leaf value) or its predictions, so half the trees reach the same code and
# still move the cells. The eval-set fits keep their own explicit 30 trees (their early stop and best-model shrink
# need the room); depth, rows, rate and every option are unchanged. LANE_REVISIONS: trees-half-20261128-1.
_GBDT_GAPS_TREES = 4         # was 8: `_gbdt_gaps_kw`, gbdt-weighted-rest's categorical fits and its OrderedRMSE
_GBDT_CAT_TREES = 3          # was 12, then 6: `_gbdt_cat_fits`, gbdt-cat-rest, gbdt-cat-nonsym
# lane fixtures-light-2, 2026-11-29: 3 (was 6), the same argument one step on: every categorical arm faults a body
# tree one runs (ctr_prior, cat_perm_export, ctr_ordered, ordered_permutation, ns_take_bin, exact_weight, leaf_ulp)
# and the fused-cursor arms read the cursor from tree two on, which trees two and three carry; the explicit-30
# eval fits are unchanged
_GBDT_CTR_TABLES_TREES = 3   # was 20, then 10: gbdt-categorical-ctr-tables' one fit (every CTR table is built at
                             # tree one; lane verify-light-1, 2026-11-28: 3 keeps a first, middle and last tree)


@lane("gbdt-categorical-ctr-tables")
def _(ml, X, yc, yr, Xh=None):
    """Gradient boosting whose categorical columns are above
    one_hot_max_size, so the saved model carries real CTR tables (Borders at
    three priors and FeatureFreq per column, ctr_table and ctr_entry records)
    beside a one-hot column: `_GBDT_CTR_TABLES_TREES` depth-6 Logloss trees. The held-out rows
    carry unseen and seen-once categories. Fitted on BOTH columns: the CPU
    column trains through gbdt/host/gbdt_oracle_ctr.mojo (every permutation's
    ordered Borders columns, its cursor and its leaves) and predicts through
    HostGBDT."""
    Xc = _ctr_tables_x(X)
    m = _gbdt(ml.GradientBoosting, n_estimators=_GBDT_CTR_TABLES_TREES, max_depth=6, loss="Logloss",
              cat_features=[0, 1, 2]).fit(Xc, yc)
    # THE PUBLIC LOADER on this model, on both columns: `host_model(<saved
    # file>)` must answer exactly what the fitted estimator answers. A raise,
    # not a part, so the recorded cells do not move.
    with tempfile.TemporaryDirectory(prefix="ib-ctr-tables-") as d:
        saved = os.path.join(d, "m.npz")
        m.save(saved)
        hm = ml.host_model(saved)
        for got, want in ((hm.predict(Xc), m.predict(Xc)), (hm.predict_proba(Xc), m.predict_proba(Xc))):
            if not np.array_equal(np.asarray(got), np.asarray(want)):
                raise RuntimeError("host_model(saved CTR model) does not answer what the estimator answers")
    return _fit(dict(predict=_h(m.predict(Xc)), proba=_h(m.predict_proba(Xc))),
                m, lambda e: (e.predict(_ctr_tables_xh(Xh)), e.predict_proba(_ctr_tables_xh(Xh))))


@lane("gbdt-tensor-ctr-tables")
def _(ml, X, yc, yr, Xh=None):
    """ExperimentalTwoLevelFeatureFreq on two categorical sources with a
    target the combination's frequency predicts, so the tree splits on the
    tensor FeatureFreq column and the saved model carries a
    tensor_ctr_registry with feature_freq_tensor records. The held-out rows
    carry combinations seen once, never seen, and a code past the source's
    cardinality. Fitted on BOTH columns: the CPU column trains through
    gbdt/host/gbdt_oracle_feature_freq.mojo (the tensor-column winner, its
    registry record and canonical hash) and predicts through HostGBDT."""
    Xt = _tensor_ctr_x(X)
    m = ml.ExperimentalTwoLevelFeatureFreq(sources=[0, 1], random_state=7).fit(Xt, _tensor_ctr_y(Xt))
    return _fit(dict(predict=_h(m.predict(Xt))), m, lambda e: (e.predict(_tensor_ctr_xh(Xh)),))


# THE CATEGORICAL SYMMETRIC CONFIGURATIONS (lane pv-verify-gbdt-cat,
# 2026-11-22). Lane pv-gbdt-cpu-cat (2db07105a5) made the CPU column train
# RMSE, the three bootstraps and random_strength > 0 with one-hot and CTR
# columns, which it refused until then, so no record carried a CPU cell for
# any of them. On the way it found the CPU column's cursor update fused
# (`fma(leaf, rate, cursor)`) where the device takes `cursor + round(leaf *
# rate)` since fb11, and nothing caught it: the shipped references predate
# fb11, the numeric Logloss lanes' references are stale (LANE_REVISIONS), the
# wheel smoke compares nothing, and the one native host-against-device check
# of that loop fitted at learning rate 0.5, where the two forms are the same
# bits. These four lanes put every newly trained class on the CPU column and
# the GPU columns: RMSE with categorical columns, each bootstrap, the score
# noise, Ordered boosting, each over CTR and one-hot columns, at a learning
# rate that is not a power of two (`_GBDT_CAT_RATE`), so a fused against a
# rounded leaf update moves every cell. Each fit hashes its predictions (the
# probabilities for Logloss) and its `digest_`; the model column hashes the
# first fit's saved file. Numeric Logloss and RMSE are gbdt-symmetric's and
# gbdt-rmse's (same loop, `gbdt_host_boost`), named with these in the
# sabotage arm coverage-gbdt-host_boost_fused_cursor
# (tools/identity_lanes/coverage_sabotage.tsv). Every option the fit reads is
# passed, so no default flip moves a cell. Four lanes, not one, so the
# verifier's per-lane workers spread the 29 fits across cores. They replace
# tools/gbdt_cpu_cat_digests.py (pv-gbdt-cpu-cat's one-off CPU-against-GPU
# script over the same 19 configurations), deleted with this change.
_GBDT_CAT_ROWS = 3000
#: NOT a power of two: `leaf * 0.5` is exact, so at 0.5 the fused and the
#: rounded cursor updates are the same bits and no cell could tell them apart
#: (gbdt/checks/tree_ctr_host_check.mojo fitted at 0.5 and passed with the
#: fused CPU loop live)
_GBDT_CAT_RATE = 0.1
#: column subsets of `_gbdt_cat_x` and their cat_features within the subset
_GBDT_CAT_ALL = ([0, 1, 2, 3, 4], [0, 1, 2])    # two CTR columns and the one-hot column
_GBDT_CAT_CTR = ([0, 3, 4], [0])                # one CTR column (40 categories)
_GBDT_CAT_ONEHOT = ([2, 3, 4], [0])             # one one-hot column (2 categories)
_GBDT_CAT_MCC2 = ([0, 1, 3, 4], [0, 1])         # two CTR columns: combinations at complexity 2


def _gbdt_cat_x(X, heldout=False):
    """The categorical lanes' input: column 0 holds 40 categories (rank
    groups of column 3) and column 1 holds 12 (rank groups of column 4), both
    above the one_hot_max_size of 2, so both are CTR columns; column 2 holds
    two (column 5 against its median), a one-hot column; then numeric
    columns 0 and 1. Rank codes are host arithmetic on every fixture, ties
    by row order. On the held-out rows every 97th row carries column 0's
    category 40 and every 89th column 1's category 12, never seen in
    training (the CTR prior)."""
    c0 = _rank_codes(X[:, 3], np.arange(1, 40, dtype=np.float64) / 40.0)
    c1 = _rank_codes(X[:, 4], np.arange(1, 12, dtype=np.float64) / 12.0)
    c2 = (X[:, 5] > np.median(X[:, 5])).astype(np.int64)
    if heldout:
        rows = np.arange(X.shape[0])
        c0[rows % 97 == 0] = 40
        c1[rows % 89 == 0] = 12
    return np.ascontiguousarray(np.column_stack(
        [c0.astype(np.float32), c1.astype(np.float32), c2.astype(np.float32), X[:, 0], X[:, 1]]
    ).astype(np.float32))


def _gbdt_cat_xh(Xh):
    return _gbdt_cat_x(Xh, heldout=True)


def _gbdt_cat_fits(ml, X, yc, yr, Xh, configs):
    """Fit every `(name, loss, (columns, cat_features), options)` of one
    categorical lane on the first `_GBDT_CAT_ROWS` rows. The first
    configuration must use every column: its estimator answers the infer,
    model and batch columns on `_gbdt_cat_xh(Xh)`."""
    rows = min(_GBDT_CAT_ROWS, X.shape[0])
    Xc = _gbdt_cat_x(X[:rows])
    ys = {"Logloss": yc[:rows], "RMSE": yr[:rows]}
    if configs[0][2][0] != _GBDT_CAT_ALL[0]:
        raise RuntimeError("a categorical lane's first fit must use every column (it answers infer and batch)")
    parts, first = {}, None
    for name, loss, (cols, cats), options in _spread(configs):
        kw = dict(n_estimators=_GBDT_CAT_TREES, max_depth=6, learning_rate=_GBDT_CAT_RATE, l2_leaf_reg=3.0,
                  border_count=128, leaf_estimation_iterations=1, boosting_type="Plain",
                  random_state=7, loss=loss, cat_features=list(cats))
        kw.update(options)
        Xs = np.ascontiguousarray(Xc[:, cols])
        m = ml.GradientBoosting(**kw).fit(Xs, ys[loss])
        parts[name] = _h(m.predict_proba(Xs) if loss == "Logloss" else m.predict(Xs))
        parts[name + ":digest"] = _h(np.frombuffer(str(m.digest_).encode(), dtype=np.uint8))
        first = first if first is not None else m
    return _fit(parts, first, lambda e: (e.predict(_gbdt_cat_xh(Xh)),))


#: the bootstrap and noise options, every one explicit
_GBDT_CAT_PLAIN = dict(bootstrap_type="No", random_strength=0.0)
_GBDT_CAT_DEFAULTS = dict(bootstrap_type="Bayesian", bagging_temperature=1.0, random_strength=1.0)


@lane("gbdt-cat-rmse")
def _(ml, X, yc, yr, Xh=None):
    """RMSE with categorical columns, which the CPU column refused by name
    until 2db07105a5: CTR, one-hot and both, feature combinations
    (max_ctr_complexity 2), boost_from_average off, one permutation, at
    CatBoost's stochastic defaults (Bayesian bootstrap at temperature 1,
    random_strength 1) and once with neither."""
    return _gbdt_cat_fits(ml, X, yc, yr, Xh, [
        ("rmse_all", "RMSE", _GBDT_CAT_ALL, _GBDT_CAT_DEFAULTS),
        ("rmse_ctr", "RMSE", _GBDT_CAT_CTR, _GBDT_CAT_DEFAULTS),
        ("rmse_onehot", "RMSE", _GBDT_CAT_ONEHOT, _GBDT_CAT_DEFAULTS),
        ("rmse_ctr_mcc2", "RMSE", _GBDT_CAT_MCC2, dict(_GBDT_CAT_DEFAULTS, max_ctr_complexity=2)),
        ("rmse_ctr_bfa_off", "RMSE", _GBDT_CAT_CTR, dict(_GBDT_CAT_DEFAULTS, boost_from_average=False)),
        ("rmse_ctr_one_permutation", "RMSE", _GBDT_CAT_CTR, dict(_GBDT_CAT_DEFAULTS, permutation_count=1)),
        ("rmse_ctr_plain", "RMSE", _GBDT_CAT_CTR, _GBDT_CAT_PLAIN),
    ])


@lane("gbdt-cat-bootstrap")
def _(ml, X, yc, yr, Xh=None):
    """Each bootstrap type with categorical columns, both losses, the score
    noise off so the bootstrap alone moves the fit: Bernoulli (subsample
    0.7), Poisson (subsample 0.66) and Bayesian at temperature 2, over CTR
    and one-hot columns."""
    return _gbdt_cat_fits(ml, X, yc, yr, Xh, [
        ("rmse_all_bernoulli", "RMSE", _GBDT_CAT_ALL,
         dict(bootstrap_type="Bernoulli", subsample=0.7, random_strength=0.0)),
        ("rmse_ctr_poisson", "RMSE", _GBDT_CAT_CTR,
         dict(bootstrap_type="Poisson", subsample=0.66, random_strength=0.0)),
        ("rmse_ctr_bayesian_t2", "RMSE", _GBDT_CAT_CTR,
         dict(bootstrap_type="Bayesian", bagging_temperature=2.0, random_strength=0.0)),
        ("logloss_ctr_bernoulli", "Logloss", _GBDT_CAT_CTR,
         dict(bootstrap_type="Bernoulli", subsample=0.7, random_strength=0.0)),
        ("logloss_ctr_poisson", "Logloss", _GBDT_CAT_CTR,
         dict(bootstrap_type="Poisson", subsample=0.66, random_strength=0.0)),
        ("logloss_ctr_bayesian_t2", "Logloss", _GBDT_CAT_CTR,
         dict(bootstrap_type="Bayesian", bagging_temperature=2.0, random_strength=0.0)),
        ("logloss_onehot_bernoulli", "Logloss", _GBDT_CAT_ONEHOT,
         dict(bootstrap_type="Bernoulli", subsample=0.7, random_strength=0.0)),
        ("rmse_onehot_poisson", "RMSE", _GBDT_CAT_ONEHOT,
         dict(bootstrap_type="Poisson", subsample=0.66, random_strength=0.0)),
        ("rmse_onehot_bernoulli", "RMSE", _GBDT_CAT_ONEHOT,
         dict(bootstrap_type="Bernoulli", subsample=0.7, random_strength=0.0)),
        ("logloss_onehot_bayesian_t2", "Logloss", _GBDT_CAT_ONEHOT,
         dict(bootstrap_type="Bayesian", bagging_temperature=2.0, random_strength=0.0)),
    ])


@lane("gbdt-cat-noise")
def _(ml, X, yc, yr, Xh=None):
    """random_strength above zero with categorical columns: the score noise
    alone (bootstrap No) at strengths 1 and 2, and with the Bayesian
    bootstrap (CatBoost's defaults) over CTR, one-hot and combined columns."""
    return _gbdt_cat_fits(ml, X, yc, yr, Xh, [
        ("logloss_all_noise", "Logloss", _GBDT_CAT_ALL, dict(bootstrap_type="No", random_strength=1.0)),
        ("rmse_ctr_noise", "RMSE", _GBDT_CAT_CTR, dict(bootstrap_type="No", random_strength=2.0)),
        ("logloss_onehot_noise", "Logloss", _GBDT_CAT_ONEHOT, dict(bootstrap_type="No", random_strength=1.0)),
        ("logloss_ctr_defaults", "Logloss", _GBDT_CAT_CTR, _GBDT_CAT_DEFAULTS),
        ("rmse_onehot_defaults", "RMSE", _GBDT_CAT_ONEHOT, _GBDT_CAT_DEFAULTS),
        ("logloss_onehot_defaults", "Logloss", _GBDT_CAT_ONEHOT, _GBDT_CAT_DEFAULTS),
        ("logloss_ctr_mcc2_defaults", "Logloss", _GBDT_CAT_MCC2, dict(_GBDT_CAT_DEFAULTS, max_ctr_complexity=2)),
    ])


@lane("gbdt-cat-ordered")
def _(ml, X, yc, yr, Xh=None):
    """Ordered boosting with categorical columns (the CPU column's
    gbdt/host/gbdt_oracle_ordered.mojo, single-column CTRs over its fold
    permutations), both losses, deterministic and under the Bayesian
    bootstrap with score noise and the Bernoulli bootstrap."""
    ordered = dict(boosting_type="Ordered")
    return _gbdt_cat_fits(ml, X, yc, yr, Xh, [
        ("logloss_all_ordered", "Logloss", _GBDT_CAT_ALL, dict(ordered, **_GBDT_CAT_PLAIN)),
        ("rmse_ctr_ordered", "RMSE", _GBDT_CAT_CTR, dict(ordered, **_GBDT_CAT_PLAIN)),
        ("logloss_onehot_ordered", "Logloss", _GBDT_CAT_ONEHOT, dict(ordered, **_GBDT_CAT_PLAIN)),
        ("logloss_ctr_ordered_defaults", "Logloss", _GBDT_CAT_CTR, dict(ordered, **_GBDT_CAT_DEFAULTS)),
        ("rmse_ctr_ordered_bernoulli", "RMSE", _GBDT_CAT_CTR,
         dict(ordered, bootstrap_type="Bernoulli", subsample=0.7, random_strength=0.0)),
    ])


@lane("gbdt-cat-rest")
def _(ml, X, yc, yr, Xh=None):
    """Categorical and one-hot columns on the SymmetricTree fits the CPU
    column refused by name until lane gbdt-cpu-rest-4-cat (2026-11-23), now
    trained by the host owners (gbdt_oracle_losses.mojo and
    gbdt_oracle_multiclass.mojo through gbdt_oracle_ctr.mojo's prelude):
    Quantile over CTR and one-hot columns at CatBoost's stochastic defaults
    and with feature combinations (max_ctr_complexity 2), weighted MAE
    (Exact leaves), CrossEntropy with combinations, Poisson over a one-hot
    column, MultiClass over CTR and one-hot columns and with combinations,
    MultiClassOneVsAll with an eval set (Iter) and weighted under
    Bernoulli, and MultiRMSE over the coded columns read as numbers. Every fit at
    rate 0.1 with every work-changing option set; each hashes its
    predictions (the probabilities for the classifiers) and its digest,
    the held-out fit also its test-loss curve and stop."""
    rows = min(_GBDT_CAT_ROWS, X.shape[0])
    Xc = _gbdt_cat_x(X[:rows])
    yq, ycl = yr[:rows], yc[:rows]
    y3 = _rank_codes(yq, [1.0 / 3.0, 2.0 / 3.0]).astype(np.float32)
    yce = (np.float32(0.25) + np.float32(0.5) * ycl).astype(np.float32)
    # lane gbdt-units-8: Poisson counts by RANK of |y| (0..4), the same on
    # every fixture. `floor(3 * |y|)` reached ~3e4 on `wide` (columns scaled
    # 1e-4..1e4), the first Newton leaf took the cursor to thousands and
    # exp(cursor) overflowed float32, so every split scored non-finite
    # ("All splits have infinite score") on both columns: the fixture, not a
    # scorer defect.
    ypo = _rank_codes(np.abs(yq), [0.2, 0.4, 0.6, 0.8]).astype(np.float32)
    ymr = np.ascontiguousarray(np.stack([yq, ycl], axis=1).astype(np.float32))
    w = _hw((rows,), "gbdt-cat-rest:sample_weight", 0.25, 4.0)
    base = dict(n_estimators=_GBDT_CAT_TREES, max_depth=6, learning_rate=_GBDT_CAT_RATE, l2_leaf_reg=3.0,
                border_count=128, boosting_type="Plain", random_state=7, score_function="Cosine",
                max_ctr_complexity=1)
    quantile = dict(loss="Quantile", leaf_estimation_method="Gradient", leaf_estimation_iterations=1)
    parts, first, deal = {}, None, _Dealer()
    for name, (cols, cats), yf, wf, proba, options in deal.units([
        ("quantile_all_defaults", _GBDT_CAT_ALL, yq, None, False, dict(quantile, **_GBDT_CAT_DEFAULTS)),
        ("quantile_mcc2", _GBDT_CAT_MCC2, yq, None, False,
         dict(quantile, max_ctr_complexity=2, **_GBDT_CAT_PLAIN)),
        ("mae_ctr_weighted", _GBDT_CAT_CTR, yq, w, False, dict(loss="MAE", **_GBDT_CAT_PLAIN)),
        ("crossentropy_mcc2_defaults", _GBDT_CAT_MCC2, yce, None, False,
         dict(loss="CrossEntropy", max_ctr_complexity=2, **_GBDT_CAT_DEFAULTS)),
        ("poisson_onehot", _GBDT_CAT_ONEHOT, ypo, None, False, dict(loss="Poisson", **_GBDT_CAT_PLAIN)),
        ("multiclass_all", _GBDT_CAT_ALL, y3, None, True,
         dict(loss="MultiClass", leaf_estimation_iterations=1, **_GBDT_CAT_PLAIN)),
        ("multiclass_mcc2_defaults", _GBDT_CAT_MCC2, y3, None, True,
         dict(loss="MultiClass", leaf_estimation_iterations=1, max_ctr_complexity=2, **_GBDT_CAT_DEFAULTS)),
        ("ova_all_weighted_bernoulli", _GBDT_CAT_ALL, y3, w, True,
         dict(loss="MultiClassOneVsAll", leaf_estimation_iterations=1, bootstrap_type="Bernoulli",
              subsample=0.7, random_strength=0.0)),
    ]):
        kw = dict(base, cat_features=list(cats))
        kw.update(options)
        Xs = np.ascontiguousarray(Xc[:, cols])
        m = ml.GradientBoosting(**kw).fit(Xs, yf, sample_weight=wf)
        parts[name] = _h(m.predict_proba(Xs) if proba else m.predict(Xs))
        parts[name + ":digest"] = _h(np.frombuffer(str(m.digest_).encode(), dtype=np.uint8))
        first = first if first is not None else m
    # MultiRMSE over the coded columns read as NUMBERS (lane gbdt-units-8):
    # the public fit refuses MultiRMSE with cat_features OR one_hot_features
    # on both columns since 2026-09-27 (trees_public_gbdt_fit_door.mojo: the
    # CTR target binarization reads one target per row), so the
    # one_hot_features fit this lane carried was refused on every fixture;
    # the native one-hot arm stays covered by gbdt_host_device_cat rest4cat
    # lane verify-light-1, 2026-11-28; lane verify-strength-1: one dealer for the lane, so these two fits take the
    # two slots after the loop's seven option fits by the dealer's own counting
    if deal.take():
        cols, _ = _GBDT_CAT_ONEHOT
        Xs = np.ascontiguousarray(Xc[:, cols])
        mr = ml.GradientBoosting(**dict(base, loss="MultiRMSE", boost_from_average=False,
                                        leaf_estimation_iterations=1, **_GBDT_CAT_PLAIN)).fit(Xs, ymr)
        parts["multirmse_coded_columns"] = _h(mr.predict(Xs))
        parts["multirmse_coded_columns:digest"] = _h(np.frombuffer(str(mr.digest_).encode(), dtype=np.uint8))
    # the held-out fit: the curve, the detector's stop and the shrink
    if deal.take():
        Xe = np.ascontiguousarray(_gbdt_cat_xh(Xh[:rows])[:, _GBDT_CAT_CTR[0]])
        ye3 = _rank_codes(labels_for(Xh, HELDOUT_SEED)[1][:rows], [1.0 / 3.0, 2.0 / 3.0]).astype(np.float32)
        cols, cats = _GBDT_CAT_CTR
        Xs = np.ascontiguousarray(Xc[:, cols])
        ev = ml.GradientBoosting(**dict(base, loss="MultiClassOneVsAll", cat_features=list(cats),
                                        leaf_estimation_iterations=1, n_estimators=30, learning_rate=1.0,
                                        od_type="Iter", od_wait=2, use_best_model=True, best_model_min_trees=3,
                                        **_GBDT_CAT_PLAIN)).fit(Xs, y3, eval_set=(Xe, ye3))
        parts["ova_ctr_eval"] = _h(ev.predict_proba(Xs))
        parts["ova_ctr_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["ova_ctr_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                    ev.best_iteration_], dtype=np.int64))
    return _fit(parts, first, lambda e: (e.predict(_gbdt_cat_xh(Xh)),))



@lane("gbdt-cat-nonsym")
def _(ml, X, yc, yr, Xh=None):
    """Depthwise and Lossguide with categorical columns, Plain boosting, which
    the CPU column refused by name until lane gbdt-cpu-rest-4-cat-ns
    (2026-11-23): Logloss, RMSE and the pointwise losses (Quantile,
    CrossEntropy, MAE) over CTR, one-hot and both columns, a one_hot_features
    column, sample and class weights, eval sets (the held-out curve hashed),
    each bootstrap, the score noise and one permutation. Every work-changing
    option is explicit, at rate 0.1. The first fit uses every column: it
    answers the infer, model and batch columns on `_gbdt_cat_xh(Xh)`."""
    rows = min(_GBDT_CAT_ROWS, X.shape[0])
    Xc = _gbdt_cat_x(X[:rows])
    Xe = np.ascontiguousarray(_gbdt_cat_xh(Xh)[:rows])
    ych, yrh = labels_for(Xh, HELDOUT_SEED)
    ys = {
        "Logloss": (yc[:rows], ych[:rows]),
        "RMSE": (yr[:rows], yrh[:rows]),
        "Quantile": (yr[:rows], yrh[:rows]),
        "MAE": (yr[:rows], yrh[:rows]),
        "CrossEntropy": (yc[:rows].astype(np.float32), ych[:rows].astype(np.float32)),
    }
    w = _hw((rows,), "gbdt-cat-nonsym:sample_weight", 0.25, 4.0)
    dw = dict(grow_policy="Depthwise", score_function="Cosine")
    lg = dict(grow_policy="Lossguide", max_leaves=16, min_data_in_leaf=1, score_function="NewtonL2")
    newton = dict(leaf_estimation_method="Newton", boost_from_average=False)
    exact = dict(leaf_estimation_method="Exact", boost_from_average=True)
    onehot_features = ([2, 3, 4], [])
    # (name, loss, (columns, cat_features), options, weighted, eval set)
    configs = [
        ("logloss_all_depthwise", "Logloss", _GBDT_CAT_ALL, dict(dw, **newton, **_GBDT_CAT_PLAIN), False, False),
        ("rmse_all_lossguide_weighted", "RMSE", _GBDT_CAT_ALL,
         dict(lg, leaf_estimation_method="Newton", boost_from_average=True, **_GBDT_CAT_PLAIN), True, False),
        ("logloss_ctr_depthwise_defaults", "Logloss", _GBDT_CAT_CTR, dict(dw, **newton, **_GBDT_CAT_DEFAULTS),
         False, False),
        ("rmse_onehot_lossguide_bernoulli", "RMSE", _GBDT_CAT_ONEHOT,
         dict(lg, **newton, bootstrap_type="Bernoulli", subsample=0.7, random_strength=0.0), False, False),
        ("quantile_ctr_depthwise_eval", "Quantile", _GBDT_CAT_CTR,
         dict(dw, **exact, loss_alpha=0.3, **_GBDT_CAT_PLAIN), False, True),
        ("crossentropy_ctr_lossguide", "CrossEntropy", _GBDT_CAT_CTR, dict(lg, **newton, **_GBDT_CAT_PLAIN),
         False, False),
        ("mae_all_depthwise_weighted", "MAE", _GBDT_CAT_ALL, dict(dw, **exact, **_GBDT_CAT_PLAIN), True, False),
        ("logloss_ctr_lossguide_class_weights_eval", "Logloss", _GBDT_CAT_CTR,
         dict(lg, **newton, class_weights=[1.0, 2.0], **_GBDT_CAT_PLAIN), False, True),
        ("logloss_onehot_features_depthwise", "Logloss", onehot_features,
         dict(dw, **newton, one_hot_features=[0], **_GBDT_CAT_PLAIN), False, False),
        # lane gbdt-units-8: CatBoost's defaults carry random_strength 1, which
        # the public API refuses under L2 / NewtonL2 on both columns (the L2
        # calcer has no noise term), so this Lossguide fit scores NewtonCosine
        ("rmse_ctr_lossguide_one_permutation", "RMSE", _GBDT_CAT_CTR,
         dict(lg, **newton, permutation_count=1, **_GBDT_CAT_DEFAULTS, score_function="NewtonCosine"),
         False, False),
    ]
    if configs[0][2][0] != _GBDT_CAT_ALL[0]:
        raise RuntimeError("gbdt-cat-nonsym's first fit must use every column (it answers infer and batch)")
    parts, first = {}, None
    for name, loss, (cols, cats), options, weighted, held in _spread(configs):
        kw = dict(n_estimators=_GBDT_CAT_TREES, max_depth=6, learning_rate=_GBDT_CAT_RATE, l2_leaf_reg=3.0,
                  border_count=128, leaf_estimation_iterations=1, boosting_type="Plain",
                  random_state=7, loss=loss, cat_features=list(cats))
        kw.update(options)
        Xs = np.ascontiguousarray(Xc[:, cols])
        y, ye = ys[loss]
        fit_kw = {}
        if weighted:
            fit_kw["sample_weight"] = w
        if held:
            fit_kw["eval_set"] = (np.ascontiguousarray(Xe[:, cols]), ye)
        m = ml.GradientBoosting(**kw).fit(Xs, y, **fit_kw)
        parts[name] = _h(m.predict_proba(Xs) if loss == "Logloss" else m.predict(Xs))
        parts[name + ":digest"] = _h(np.frombuffer(str(m.digest_).encode(), dtype=np.uint8))
        if held:
            parts[name + ":test_loss_curve"] = _h(np.asarray(m.test_loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    return _fit(parts, first, lambda e: (e.predict(_gbdt_cat_xh(Xh)),))

@lane("gbdt-nan-modes")
@floor(rows=(1500, "the nan_mode arm is LIVE at 1500 as of 2026-09-16 (lane/dead-arms): Min and Max hash "
                   "da54f1f980861f61 against d8e2a3e5305a859b here, and they are DISTINCT on all nine "
                   "fixtures including `ties`. Until that day they hashed the SAME bytes at 1500, 6000 "
                   "and 20000, because _with_nan wrote NaN into columns 5, 6 and 7 while the fit splits "
                   "only on 3 and 4, so no row count meant anything. The floor stays at 1500 because that "
                   "is the size the live arm was measured at."))
def _(ml, X, yc, yr, Xh=None):
    """nan_mode Min and Max on a fixture that actually carries NaN
    (_with_nan); on a NaN-free column the quantizer collapses both to
    Forbidden, which is why no lane above could reach them."""
    rows = 1500                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]   # rows are a fixture size, not a claim (2026-09-16)
    Xn = _with_nan(X)
    lo = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, loss="Logloss", nan_mode="Min").fit(Xn, yc)
    hi = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, loss="Logloss", nan_mode="Max").fit(Xn, yc)
    return _fit(dict(min=_h(lo.predict(Xn)), max=_h(hi.predict(Xn))),
                lo, lambda e: (e.predict(_with_nan(Xh)),))


@lane("gbdt-adapter-clf")
def _(ml, X, yc, yr, Xh=None):
    """The sklearn-style classifier adapter, the only caller of the binary
    probability and class entries. It refuses save, so no model column."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows x 20 trees -> 4000 x 8. 4000 rows keep the root leaf above
    # GATHER_INPLACE_SIZE 1024 (split_points.mojo:829, both reorder arms) and
    # two BK_CHUNK 2048 partials, the second ragged (bin_keyed_stats.mojo:62);
    # the tree count is not what this lane checks.
    rows, trees = 4000, 8
    X, yc = X[:rows], yc[:rows]
    m = _gbdt(ml.GradientBoostingClassifier, n_estimators=trees, max_depth=6).fit(X, yc)
    return _fit(dict(predict=_h(m.predict(X)), proba=_h(m.predict_proba(X)),
                     decision=_h(m.decision_function(X[:512]))),
                m, lambda e: (e.predict(Xh), e.predict_proba(Xh), e.decision_function(Xh[:512])))


@lane("gbdt-adapter-reg")
def _(ml, X, yc, yr, Xh=None):
    m = _gbdt(ml.GradientBoostingRegressor, n_estimators=20, max_depth=6).fit(X, yr)
    return _fit(dict(predict=_h(m.predict(X))), m, lambda e: (e.predict(Xh),))


#: the gbdt-query-rmse lane's query sizes, cycled in row order: sizes of one
#: and two rows (a query of one has zero QueryRMSE derivative on every row)
#: beside larger ones, uneven on purpose so the 32-lane query reduce sees
#: queries shorter than, near and longer than one lane stride.
RANK_QUERY_SIZES = (1, 2, 7, 3, 16, 1, 5, 40, 2, 9)

#: the relevance cut points: comparisons only, no float arithmetic, so every
#: box hands the lane the same grades
RANK_CUTS = (-1.0, 0.0, 1.0, 2.0)


def _rank_groups(n):
    """The gbdt-query-rmse group ids, one per row, consecutive by
    construction (`RANK_QUERY_SIZES` cycled; the last query truncated at
    `n`). Shared with the CatBoost CPU reference script, so both sides read
    the same grouping."""
    ids = []
    q = 0
    while len(ids) < n:
        ids.extend([q] * RANK_QUERY_SIZES[q % len(RANK_QUERY_SIZES)])
        q += 1
    return np.asarray(ids[:n], dtype=np.int64)


def _relevance(yr):
    """Tie-heavy graded relevance 0..4 from the fixture's regression target,
    cut at `RANK_CUTS` (`np.digitize`, comparisons only), as float32."""
    return np.digitize(yr, np.asarray(RANK_CUTS, dtype=np.float32)).astype(np.float32)


@lane("gbdt-ranking-defaults")
def _(ml, X, yc, yr, Xh=None):
    """All three ranking objectives with default Bayesian bootstrap and
    score noise on every fixture row. Grouped derivatives precede row
    sampling. Five depth-three trees bound runtime without slicing rows."""
    groups, relevance = _rank_groups(X.shape[0]), _relevance(yr)
    parts = {}
    models = []
    for loss in ("QueryRMSE", "PairLogit", "YetiRank"):
        model = ml.GradientBoosting(
            n_estimators=5, max_depth=3, loss=loss, random_state=19,
        ).fit(X, relevance, group_id=groups)
        parts[loss + "_predict"] = _h(model.predict(X))
        parts[loss + "_loss_curve"] = _h(np.asarray(model.loss_curve_, dtype=np.float64))
        models.append(model)
    return _fit(parts, models[0], lambda e: (e.predict(Xh),))


@lane("gbdt-query-rmse")
def _(ml, X, yc, yr, Xh=None):
    """QueryRMSE (learning to rank, the querywise target) on uneven queries
    with tie-heavy grades: 20 depth-6 symmetric trees, the predictions and
    the learn loss curve hashed. Predict is row-wise, so the held-out probe
    and the batch part apply."""
    g = _rank_groups(X.shape[0])
    rel = _relevance(yr)
    m = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, loss="QueryRMSE").fit(X, rel, group_id=g)
    return _fit(dict(predict=_h(m.predict(X)), loss_curve=_h(np.asarray(m.loss_curve_, dtype=np.float64))),
                m, lambda e: (e.predict(Xh),))


@lane("gbdt-pair-logit")
@floor(rows=(1500, "1500 rows still carries 178 query groups, 994 explicit pairs and every grade 0..4 "
                   "(2026-09-16, the shrink-blindness audit). A ranking loss needs "
                   "groups holding MIXED grades, and that is what fewer rows take away first."))
def _(ml, X, yc, yr, Xh=None):
    """PairLogit (learning to rank, pairwise derivatives on query groups):
    20 depth-6 symmetric trees on the gbdt-query-rmse queries and grades with
    the pairs generated from them, and a second fit of 8 trees given explicit
    `pairs` and `pairs_weight` (every third generated-style pair of the first
    40 queries, hashed weights), so both input paths are hashed. Predict is
    row-wise, so the held-out probe and the batch part apply."""
    rows = 1500                                  # FLOORED, see @floor above
    X, yc, yr = X[:rows], yc[:rows], yr[:rows]   # a fixture size, not a claim; 178 query groups remain (2026-09-16)
    g = _rank_groups(X.shape[0])
    rel = _relevance(yr)
    m = _gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, loss="PairLogit").fit(X, rel, group_id=g)
    pairs = []
    begin = 0
    for q in range(40):
        size = int(np.count_nonzero(g == q))
        for a in range(begin, begin + size):
            for b in range(a + 1, begin + size):
                if rel[a] != rel[b] and (a + b) % 3 == 0:
                    pairs.append((a, b) if rel[a] > rel[b] else (b, a))
        begin += size
    pw = _hw((len(pairs),), "gbdt-pair-logit:pairs_weight", 0.5, 2.0)
    e = _gbdt(ml.GradientBoosting, n_estimators=8, max_depth=4, loss="PairLogit").fit(
        X, rel, group_id=g, pairs=pairs, pairs_weight=pw)
    return _fit(dict(predict=_h(m.predict(X)), loss_curve=_h(np.asarray(m.loss_curve_, dtype=np.float64)),
                     explicit_predict=_h(e.predict(X)),
                     explicit_loss_curve=_h(np.asarray(e.loss_curve_, dtype=np.float64))),
                m, lambda est: (est.predict(Xh),))


@lane("gbdt-yeti-rank")
def _(ml, X, yc, yr, Xh=None):
    """YetiRank (learning to rank, sampled permutations on query groups): 20
    depth-6 symmetric trees on the gbdt-query-rmse queries and grades, and a
    second fit of 8 depth-4 trees at random_state=7, so the hash covers the
    derivative draws' stream as well as the task tables. Unweighted: the host
    column refuses sample_weight on every loss. YetiRank has no loss value
    (the target writes 0), so `loss_curve_` is hashed only to pin that.
    Predict is row-wise, so the held-out probe and the batch part apply."""
    # 2026-11-05 (lane/slow-verification-lanes, "fixtures should be small"):
    # 20000 rows -> 4000 and the main fit's 20 trees -> 8. 4000 rows carry about
    # 465 of the uneven RANK_QUERY_SIZES queries (gbdt-pair-logit's floor
    # measured 178 at 1500 still mixing every grade) and keep the root leaf
    # above GATHER_INPLACE_SIZE 1024 (split_points.mojo:829). The seeded fit
    # keeps its 8 depth-4 trees.
    rows, trees = 4000, 8
    X, yr = X[:rows], yr[:rows]
    g = _rank_groups(X.shape[0])
    rel = _relevance(yr)
    m = _gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6, loss="YetiRank").fit(X, rel, group_id=g)
    e = _gbdt(ml.GradientBoosting, n_estimators=8, max_depth=4, loss="YetiRank", random_state=7).fit(
        X, rel, group_id=g)
    return _fit(dict(predict=_h(m.predict(X)), loss_curve=_h(np.asarray(m.loss_curve_, dtype=np.float64)),
                     seeded_predict=_h(e.predict(X))),
                m, lambda est: (est.predict(Xh),))



def _querywise_pointwise_identity(ml, X, yr, Xh, loss):
    # FAIRNESS FIX (2026-10-13 audit): separate lanes preserve the accepted
    # greedy-searcher records. These exercise CatBoost GPU's DocParallel
    # searcher with grouped derivatives, Bayesian bootstrap and score noise.
    # Two score modes cover PairLogit's row-weight/Hessian plane selection.
    groups, relevance = _rank_groups(X.shape[0]), _relevance(yr)
    parts = {}
    first = None
    for score in ("Cosine", "NewtonCosine"):
        model = ml.GradientBoosting(
            n_estimators=5, max_depth=4, loss=loss, random_state=19,
            boosting_type="Plain", use_pointwise_searcher=True,
            score_function=score, bootstrap_type="Bayesian",
            bagging_temperature=.5, random_strength=1.,
            learning_rate=.1, leaf_estimation_method="Newton",
            leaf_estimation_iterations=1,
        ).fit(X, relevance, group_id=groups)
        parts[score + "_predict"] = _h(model.predict(X))
        parts[score + "_loss_curve"] = _h(np.asarray(model.loss_curve_, dtype=np.float64))
        if first is None:
            first = model
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-query-rmse-pointwise")
def _(ml, X, yc, yr, Xh=None):
    """QueryRMSE grouped targets on the doc-parallel pointwise searcher."""
    return _querywise_pointwise_identity(ml, X, yr, Xh, "QueryRMSE")


@lane("gbdt-pair-logit-pointwise")
def _(ml, X, yc, yr, Xh=None):
    """PairLogit grouped targets on the doc-parallel pointwise searcher."""
    return _querywise_pointwise_identity(ml, X, yr, Xh, "PairLogit")


@lane("gbdt-yeti-rank-pointwise")
def _(ml, X, yc, yr, Xh=None):
    """YetiRank grouped targets on the doc-parallel pointwise searcher."""
    return _querywise_pointwise_identity(ml, X, yr, Xh, "YetiRank")


# THE RANKING CONFIGURATIONS (lane verify-gbdt-rank, 2026-11-22). The ranking
# lanes above fit each loss at its defaults (gbdt-ranking-defaults), on the
# greedy searcher without bootstrap or noise (gbdt-query-rmse, gbdt-pair-logit,
# gbdt-yeti-rank) and on the pointwise searcher at Cosine and NewtonCosine
# with the Bayesian bootstrap (the *-pointwise lanes). What the CPU column
# trains for the three ranking losses and no lane fitted: the Bernoulli and
# Poisson bootstraps and the Bayesian bootstrap at another temperature, the
# score noise alone, Gradient leaves and more than one Newton step, the L2
# and NewtonL2 scores of the pointwise searcher, its discrete bootstraps, and
# explicit weighted pairs under bootstrap and on the pointwise searcher. Four
# lanes, so the verifier's per-lane workers spread the 33 fits across cores.
# Every fit runs at `_GBDT_RANK_RATE` (not a power of two: a fused and a
# rounded cursor update differ there, see `_GBDT_CAT_RATE`) with every option
# it reads passed, and hashes its predictions, its `digest_` and the
# per-query NDCG of `ml.metrics.ndcg_score` over the fixture's 16-row queries
# (the ranking metric a user reads). The model, infer and batch columns come
# from the first fit. The sabotage arms coverage-gbdt-host_rank_group_boundary,
# coverage-gbdt-host_pair_weight and coverage-gbdt-host_leaf_ulp
# (tools/identity_lanes/coverage_sabotage.tsv) prove these lanes can fail.
# Not here because the CPU column refuses them by name (a product gap, not a
# coverage choice): sample_weight with a ranking loss, which the device fit
# reads; see gbdt/mojolearn_gbdt_host_run.mojo `binary_sample_weights`.
_GBDT_RANK_ROWS = 1500
_GBDT_RANK_RATE = 0.1
#: the queries whose rows the NDCG part reads (`RANK_QUERY_SIZES` holds 16 once per cycle)
_GBDT_RANK_NDCG_SIZE = 16


def _rank_ndcg(ml, groups, relevance, pred):
    """`ml.metrics.ndcg_score` over the queries of `_GBDT_RANK_NDCG_SIZE`
    rows, one row of the metric's input per query, as float64 bytes."""
    _, starts, sizes = np.unique(groups, return_index=True, return_counts=True)
    rows = np.concatenate([np.arange(s, s + _GBDT_RANK_NDCG_SIZE)
                           for s, c in zip(starts, sizes) if c == _GBDT_RANK_NDCG_SIZE])
    shape = (-1, _GBDT_RANK_NDCG_SIZE)
    return np.float64(ml.metrics.ndcg_score(relevance[rows].reshape(shape).astype(np.float32),
                                            np.asarray(pred, dtype=np.float32)[rows].reshape(shape)))


def _rank_pairs(groups, relevance, skip_last=2):
    """Explicit PairLogit pairs: in every query but the last `skip_last`,
    every two rows of different grades whose index sum is even, the higher
    grade winning. Integer arithmetic on the fixture's grades only."""
    pairs = []
    qs = np.unique(groups)
    for q in qs[:len(qs) - skip_last]:
        rows = np.flatnonzero(groups == q)
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if relevance[a] != relevance[b] and (a + b) % 2 == 0:
                    pairs.append((int(a), int(b)) if relevance[a] > relevance[b] else (int(b), int(a)))
    return pairs


def _gbdt_rank_fits(ml, X, yr, Xh, configs, max_rows=_GBDT_RANK_ROWS):
    """Fit every `(name, loss, options, with_pairs)` of one ranking lane on
    the first `_GBDT_RANK_ROWS` rows of the `_rank_groups` queries and
    `_relevance` grades; `with_pairs` passes `_rank_pairs` with hashed
    weights. The first fit answers the infer, model and batch columns."""
    rows = min(max_rows, X.shape[0])
    Xr = np.ascontiguousarray(X[:rows])
    groups, rel = _rank_groups(rows), _relevance(yr[:rows])
    if any(with_pairs for _, _, _, with_pairs in configs):
        pairs = _rank_pairs(groups, rel)
        pair_w = _hw((len(pairs),), "gbdt-rank:pairs_weight", 0.5, 2.0)
    parts, first = {}, None
    for name, loss, options, with_pairs in _spread(configs):
        # lane fixtures-light-2, 2026-11-29: 4 trees (was 10): the rank lanes' arms (rank_group_boundary,
        # pair_weight, leaf_ulp) fault bodies tree one runs; lambdarank and rank_xendcg set their own 3
        kw = dict(n_estimators=4, max_depth=4, learning_rate=_GBDT_RANK_RATE, l2_leaf_reg=3.0,
                  border_count=128, boosting_type="Plain", random_state=7, loss=loss,
                  bootstrap_type="No", random_strength=0.0, leaf_estimation_method="Newton",
                  leaf_estimation_iterations=1)
        kw.update(options)
        fit_kw = dict(group_id=groups)
        if with_pairs:
            fit_kw.update(pairs=pairs, pairs_weight=pair_w)
        m = ml.GradientBoosting(**kw).fit(Xr, rel, **fit_kw)
        pred = m.predict(Xr)
        parts[name] = _h(pred)
        parts[name + ":digest"] = _h(np.frombuffer(str(m.digest_).encode(), dtype=np.uint8))
        if loss in ("lambdarank", "rank_xendcg"):
            curve = np.asarray(m.loss_curve_, dtype=np.float64)
            if curve.shape != (kw["n_estimators"],) or not np.all(np.isfinite(curve)):
                raise RuntimeError(f"{loss} must report a finite NDCG loss for every fitted tree")
            parts[name + ":learn_ndcg_loss"] = _h(curve)
        parts[name + ":ndcg"] = _h(_rank_ndcg(ml, groups, rel, pred))
        first = first if first is not None else m
    return _fit(parts, first, lambda e: (e.predict(Xh),))


def _lightgbm_rank_fits(ml, X, yr, Xh, loss):
    # First five fixture queries, including one singleton and the 16-document NDCG query.
    options = dict(n_estimators=3, max_depth=2, border_count=8)
    configs = [(name, loss, dict(options, use_pointwise_searcher=pointwise), False)
               for name, pointwise in (("greedy", False), ("pointwise", True))]
    configs.append(("depthwise", loss, dict(options, grow_policy="Depthwise"), False))
    answer = _gbdt_rank_fits(ml, X, yr, Xh, configs, max_rows=sum(RANK_QUERY_SIZES[:5]))
    # Isolate held-out scoring: identical features tie, so the first query
    # misses at rank one, while the second query finds its relevant document.
    groups = _rank_groups(18)
    category, relevance = _rank_cat_examples(yr[:18], groups, ctr=True)
    train = np.column_stack((category[:, 0], relevance))
    valid = np.full((4, 2), 9, dtype=np.float32)
    grades = np.array([0, 2, 2, 0], dtype=np.float32)
    ids = np.array([7, 7, 11, 11], dtype=np.int64)
    ranker = ml.GradientBoosting(**_gbdt_gaps_kw(
        loss=loss, grow_policy="Lossguide", max_leaves=3, max_depth=2,
        n_estimators=5, border_count=8, cat_features=[0], min_child_hessian=0.0,
        od_type="Iter", od_wait=1, use_best_model=True,
    )).fit(train, relevance, group_id=groups, eval_set=(valid, grades, ids), eval_at=1)
    curve = np.asarray(ranker.test_loss_curve_, dtype=np.float64)
    if not (0 < curve.size < 5 and ranker.stopped_early_):
        raise RuntimeError(f"{loss} did not stop after the held-out curve plateaued")
    _gbdt_gaps_parts(answer, "leafwise_ctr", ranker, train)
    answer["leafwise_ctr:heldout_ndcg1"] = _h(curve)
    answer["leafwise_ctr:best_iteration"] = _h(np.asarray([ranker.best_iteration_], dtype=np.int64))
    return answer


@lane("gbdt-lambdarank")
def _(ml, X, yc, yr, Xh=None):
    return _lightgbm_rank_fits(ml, X, yr, Xh, "lambdarank")


@lane("gbdt-rank-xendcg")
def _(ml, X, yc, yr, Xh=None):
    return _lightgbm_rank_fits(ml, X, yr, Xh, "rank_xendcg")


@lane("gbdt-query-softmax")
def _(ml, X, yc, yr, Xh=None):
    labels = np.asarray([1.5, 0, 2, 0, 1, 0, 0, 2], dtype=np.float32)
    weight = np.asarray([1, 3, 0, 1, 1, 1, 0, 2], dtype=np.float32)
    groups = np.asarray([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int32)
    parts = {}
    for pointwise in (False, True):
        model = ml.GradientBoosting(loss="QuerySoftMax", n_estimators=3, max_depth=2,
                                    border_count=4, learning_rate=0.2, bootstrap_type="No",
                                    random_strength=0.0, random_state=7, use_pointwise_searcher=pointwise)
        model.fit(X[:8], labels, group_id=groups, sample_weight=weight)
        curve = np.asarray(model.loss_curve_, dtype=np.float64)
        if curve.shape != (3,) or not np.isfinite(curve).all():
            raise RuntimeError("QuerySoftMax must report a finite loss per tree")
        key = "pointwise" if pointwise else "greedy"
        parts[key + ":loss"] = _h(curve)
        parts[key + ":predict"] = _h(model.predict(X[:8]))
    return _fit(parts, model, lambda e: (e.predict(Xh),))


def _rank_cat_input(X):
    # One categorical column; a held-out row's code is independent of its batch.
    return np.ascontiguousarray((X[:, 3:4] > 0).astype(np.float32))


def _rank_cat_examples(values, groups, ctr):
    # Give every non-singleton query both grades, including on the all-negative
    # verifier fixture. The only feature is categorical, so a successful split
    # must have used it. Stable order breaks any ties in the source fixture.
    grades = np.zeros(len(groups), dtype=np.float32)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        ordered = rows[np.argsort(values[rows], kind="stable")]
        grades[ordered[len(rows) // 2:]] = 2
    codes = grades.copy() if ctr else (grades > 0).astype(np.float32)
    if ctr:
        codes += (np.arange(len(groups)) // 2 % 2).astype(np.float32)
    return codes[:, None], grades


def _categorical_rank_fits(ml, yr, Xh, configs, ctr=False):
    # Train on five queries and validate on two *other* queries. The first
    # validation query also sees a categorical code that was absent in training.
    groups = _rank_groups(18)
    valid_groups = np.repeat(np.array([11, 18], dtype=np.int64), [4, 6])
    train, targets = _rank_cat_examples(yr[:18], groups, ctr)
    valid, valid_labels = _rank_cat_examples(yr[18:28], valid_groups, ctr)
    valid[1, 0] = 4 if ctr else 2
    parts, first = {}, None
    for loss, pointwise in configs:
        options = _gbdt_gaps_kw(n_estimators=3, max_depth=2, border_count=8,
                                loss=loss, use_pointwise_searcher=pointwise, cat_features=[0])
        model = ml.GradientBoosting(**options).fit(
            train, targets, group_id=groups,
            eval_set=(valid, valid_labels, valid_groups))
        if np.unique(model.predict(train)).size < 2:
            raise RuntimeError(f"{loss} did not split the categorical feature")
        _gbdt_gaps_parts(parts, loss, model, valid)
        parts[loss + ":validation"] = _h(np.asarray(model.test_loss_curve_, dtype=np.float64))
        parts[loss + ":best_iteration"] = _h(np.asarray([model.best_iteration_], dtype=np.int64))
        if first is None:
            first = model
    return _fit(parts, first, lambda e: (e.predict(_rank_cat_input(Xh)),))


@lane("gbdt-rank-categorical-eval")
def _(ml, X, yc, yr, Xh=None):
    return _categorical_rank_fits(ml, yr, Xh, [("QueryRMSE", False), ("PairLogit", True), ("YetiRank", False)])


@lane("gbdt-rank-grouped-ctr")
def _(ml, X, yc, yr, Xh=None):
    return _categorical_rank_fits(ml, yr, Xh, [("QueryRMSE", True)], ctr=True)


@lane("gbdt-rank-bootstrap")
def _(ml, X, yc, yr, Xh=None):
    """The three ranking losses on the greedy searcher under each bootstrap,
    the score noise off so the bootstrap alone moves the fit: Bernoulli
    (subsample 0.7), Poisson (subsample 0.66) and Bayesian at temperature 2."""
    configs = []
    for loss in ("QueryRMSE", "PairLogit", "YetiRank"):
        configs += [
            (loss + "_bernoulli", loss, dict(bootstrap_type="Bernoulli", subsample=0.7), False),
            (loss + "_poisson", loss, dict(bootstrap_type="Poisson", subsample=0.66), False),
            (loss + "_bayesian_t2", loss, dict(bootstrap_type="Bayesian", bagging_temperature=2.0), False),
        ]
    return _gbdt_rank_fits(ml, X, yr, Xh, configs)


@lane("gbdt-rank-leaves")
def _(ml, X, yc, yr, Xh=None):
    """The three ranking losses on the greedy searcher with the score noise
    alone (bootstrap No, random_strength 1), Gradient leaves (QueryRMSE and
    PairLogit; YetiRank refuses another method by name), Newton at more than
    one step, and YetiRank at another L2."""
    noise = dict(random_strength=1.0)
    return _gbdt_rank_fits(ml, X, yr, Xh, [
        ("QueryRMSE_noise", "QueryRMSE", noise, False),
        ("PairLogit_noise", "PairLogit", noise, False),
        ("YetiRank_noise", "YetiRank", noise, False),
        ("QueryRMSE_gradient3", "QueryRMSE",
         dict(leaf_estimation_method="Gradient", leaf_estimation_iterations=3), False),
        ("PairLogit_gradient5", "PairLogit",
         dict(leaf_estimation_method="Gradient", leaf_estimation_iterations=5), False),
        ("QueryRMSE_newton3", "QueryRMSE", dict(leaf_estimation_iterations=3), False),
        ("PairLogit_newton10", "PairLogit", dict(leaf_estimation_iterations=10), False),
        ("YetiRank_l2_1", "YetiRank", dict(l2_leaf_reg=1.0), False),
    ])


@lane("gbdt-rank-pointwise-arms")
def _(ml, X, yc, yr, Xh=None):
    """The three ranking losses on the doc-parallel pointwise searcher with
    the L2 and NewtonL2 scores (the *-pointwise lanes take Cosine and
    NewtonCosine), its Bernoulli and Poisson bootstraps, and Gradient
    leaves."""
    pw = dict(use_pointwise_searcher=True)
    configs = []
    for loss in ("QueryRMSE", "PairLogit", "YetiRank"):
        configs += [
            (loss + "_pw_l2", loss, dict(pw, score_function="L2"), False),
            (loss + "_pw_newtonl2", loss, dict(pw, score_function="NewtonL2"), False),
        ]
    configs += [
        ("QueryRMSE_pw_bernoulli", "QueryRMSE",
         dict(pw, score_function="Cosine", bootstrap_type="Bernoulli", subsample=0.7), False),
        ("PairLogit_pw_poisson", "PairLogit",
         dict(pw, score_function="Cosine", bootstrap_type="Poisson", subsample=0.66), False),
        ("YetiRank_pw_bernoulli_noise", "YetiRank",
         dict(pw, score_function="NewtonCosine", bootstrap_type="Bernoulli", subsample=0.7,
              random_strength=1.0), False),
        ("PairLogit_pw_gradient", "PairLogit",
         dict(pw, score_function="Cosine", leaf_estimation_method="Gradient",
              leaf_estimation_iterations=3), False),
    ]
    return _gbdt_rank_fits(ml, X, yr, Xh, configs)


@lane("gbdt-rank-pairs")
def _(ml, X, yc, yr, Xh=None):
    """PairLogit on explicit pairs with hashed `pairs_weight` (gbdt-pair-logit
    fits them once, deterministic, at 0.03): on the greedy searcher plain,
    under the Bernoulli and Bayesian bootstraps and with score noise, and on
    the pointwise searcher at Cosine and NewtonL2. The first fit is the
    generated pairs at the same options, so a fault in the explicit-pair
    path moves every other part against it."""
    pw = dict(use_pointwise_searcher=True)
    return _gbdt_rank_fits(ml, X, yr, Xh, [
        ("generated", "PairLogit", {}, False),
        ("explicit", "PairLogit", {}, True),
        ("explicit_bernoulli", "PairLogit", dict(bootstrap_type="Bernoulli", subsample=0.7), True),
        ("explicit_bayesian_noise", "PairLogit",
         dict(bootstrap_type="Bayesian", bagging_temperature=1.0, random_strength=1.0), True),
        ("explicit_pw_cosine", "PairLogit", dict(pw, score_function="Cosine"), True),
        ("explicit_pw_newtonl2", "PairLogit", dict(pw, score_function="NewtonL2"), True),
    ])


# THE WEIGHTED AND HELD-OUT CONFIGURATIONS (lane gbdt-gaps, 2026-11-23). Until
# this lane the CPU column refused sample_weight outside Plain numeric Logloss
# and an eval set outside SymmetricTree Logloss, both of which the device fit
# reads (gbdt/mojolearn_gbdt_host_run.mojo); the host now trains them through
# the device's per-row bodies (gbdt/targets/pointwise_bodies.mojo) and the one
# weights column of gbdt/host/gbdt_oracle_losses.mojo, gbdt_oracle.mojo and
# gbdt_oracle_depthwise.mojo. These four lanes put every newly trained class
# on the CPU column and the GPU columns, so the release's one verification
# compares them across vendors (they replace a one-off CPU-against-GPU digest
# script). Every fit runs at `_GBDT_GAPS_RATE` (not a power of two, see
# `_GBDT_CAT_RATE`) with every option it reads passed, and hashes its
# predictions and its `digest_`; the held-out fits also hash their test-loss
# curve, best iteration and stop. The sample weights are hashed on [0.25, 4).
# Still refused by name (not a coverage choice): sample_weight with QueryRMSE,
# with Exact leaves, with categorical columns and with the multi-output losses.
_GBDT_GAPS_ROWS = 1500
_GBDT_GAPS_RATE = 0.1


def _gbdt_gaps_kw(**options):
    kw = dict(n_estimators=_GBDT_GAPS_TREES, max_depth=4, learning_rate=_GBDT_GAPS_RATE, l2_leaf_reg=3.0,
              border_count=128, boosting_type="Plain", random_state=7, bootstrap_type="No",
              random_strength=0.0)
    kw.update(options)
    return kw


def _gbdt_gaps_parts(parts, name, m, X):
    parts[name] = _h(m.predict(X))
    parts[name + ":digest"] = _h(np.frombuffer(str(m.digest_).encode(), dtype=np.uint8))


def _gbdt_gaps_weighted(ml, X, Xh, fits, tag, deal=None):
    """Fit every `(name, y, options)` with the hashed sample weights; the first
    fit answers the infer, model and batch columns. `deal`: the caller's `_Dealer` when the
    lane has more units after these (it goes on counting), else these fits are the lane's whole deal."""
    w = _hw((X.shape[0],), "gbdt-gaps:" + tag + ":sample_weight", 0.25, 4.0)
    parts, first = {}, None
    deal = _Dealer() if deal is None else deal
    for name, y, options in deal.units(fits):
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**options)).fit(X, y, sample_weight=w)
        _gbdt_gaps_parts(parts, name, m, X)
        first = first if first is not None else m
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-weighted-symmetric")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight on the symmetric searcher outside Logloss: RMSE (plain,
    under the Bayesian bootstrap with score noise and boost_from_average, and
    under Bernoulli), and the pointwise losses at the leaf methods they admit
    with weights (Gradient for the quantile family, Newton for the rest)."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    y = _pos(yr)
    # lane gbdt-units-10: the exponential-link losses at ONE Newton step get
    # a scale-free positive target (1..5 by rank of |y|, the same on every
    # fixture). `_pos(yr)` reaches ~1e4 on `wide` (columns scaled
    # 1e-4..1e4): Poisson's first leaf is sum(w * (y - 1)) / (sum w + l2),
    # about the target's scale, times rate 0.1 it takes the approximation
    # past 88 and exp of it past float32's largest value, so every split
    # scored non-finite on both columns ("All splits have infinite score").
    # The lanes that fit these losses at their multi-step defaults (the line
    # search bounds each step) keep `_pos`.
    y_link = (np.float32(1.0) + _rank_codes(np.abs(yr), [0.2, 0.4, 0.6, 0.8])).astype(np.float32)
    newton = dict(leaf_estimation_method="Newton", leaf_estimation_iterations=1)
    grad = dict(leaf_estimation_method="Gradient", leaf_estimation_iterations=1)
    return _gbdt_gaps_weighted(ml, X, Xh, [
        ("RMSE", yr, dict(loss="RMSE", boost_from_average=False, **newton)),
        ("RMSE_bayesian_noise_bfa", yr, dict(loss="RMSE", bootstrap_type="Bayesian", bagging_temperature=1.0,
                                             random_strength=1.0, boost_from_average=True, **newton)),
        ("RMSE_bernoulli", yr, dict(loss="RMSE", bootstrap_type="Bernoulli", subsample=0.7,
                                    boost_from_average=False, **newton)),
        ("MAE", y, dict(loss="MAE", boost_from_average=True, **grad)),
        ("Quantile", y, dict(loss="Quantile", loss_alpha=0.3, boost_from_average=False, **grad)),
        ("LogLinQuantile", y, dict(loss="LogLinQuantile", **grad)),
        ("Poisson", y_link, dict(loss="Poisson", **newton)),
        ("Lq", y, dict(loss="Lq", loss_q=3.0, **newton)),
        ("Expectile", y, dict(loss="Expectile", loss_alpha=0.3, **newton)),
        ("Tweedie", y_link, dict(loss="Tweedie", loss_variance_power=1.5, **newton)),
        ("Huber", y, dict(loss="Huber", loss_delta=1.0, **newton)),
        ("CrossEntropy", yc.astype(np.float32), dict(loss="CrossEntropy", **newton)),
    ], "symmetric")


@lane("gbdt-weighted-nonsym")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight on Depthwise and Lossguide trees: RMSE and Logloss under
    Newton leaves, Gradient leaves (Lossguide), and the Bernoulli and
    Bayesian bootstraps (the CPU column took Logloss at Newton without a
    bootstrap only)."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    dw = dict(grow_policy="Depthwise", score_function="Cosine")
    lg = dict(grow_policy="Lossguide", max_leaves=16, min_data_in_leaf=4)
    return _gbdt_gaps_weighted(ml, X, Xh, [
        ("depthwise_rmse", yr, dict(dw, loss="RMSE", boost_from_average=True,
                                    leaf_estimation_method="Newton", leaf_estimation_iterations=1)),
        ("depthwise_logloss_bernoulli", yc, dict(dw, loss="Logloss", bootstrap_type="Bernoulli", subsample=0.7,
                                                 leaf_estimation_method="Newton", leaf_estimation_iterations=10)),
        ("depthwise_logloss_bayesian", yc, dict(dw, loss="Logloss", bootstrap_type="Bayesian",
                                                bagging_temperature=1.0, leaf_estimation_method="Newton",
                                                leaf_estimation_iterations=10)),
        ("lossguide_rmse_bernoulli", yr, dict(lg, loss="RMSE", score_function="NewtonL2",
                                              bootstrap_type="Bernoulli", subsample=0.7,
                                              boost_from_average=False, leaf_estimation_method="Newton",
                                              leaf_estimation_iterations=1)),
        ("lossguide_logloss_gradient", yc, dict(lg, loss="Logloss", score_function="NewtonCosine",
                                                leaf_estimation_method="Gradient",
                                                leaf_estimation_iterations=3)),
    ], "nonsym")


@lane("gbdt-weighted-rank")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight with YetiRank and with PairLogit on generated pairs (the
    pairs take their weights from the rows, as `train` generates them), on
    the greedy searcher plain, under the Bernoulli bootstrap and with score
    noise; QueryRMSE with weights still refuses on the CPU column."""
    rows = min(_GBDT_RANK_ROWS, X.shape[0])
    Xr = np.ascontiguousarray(X[:rows])
    groups, rel = _rank_groups(rows), _relevance(yr[:rows])
    w = _hw((rows,), "gbdt-gaps:rank:sample_weight", 0.25, 4.0)
    parts, first = {}, None
    # lane fixtures-light-2, 2026-11-29: `_GBDT_GAPS_TREES` trees a fit (an explicit 10 had kept this lane out of
    # the trees-half cut its revision names) and the five option fits dealt (`_spread`: YetiRank, the infer, model
    # and batch columns' fit, on every cell; `base` runs all six). Both leaf_ulp arms fault a body tree one runs.
    for name, loss, options in _spread([
        ("YetiRank", "YetiRank", {}),
        ("YetiRank_bernoulli", "YetiRank", dict(bootstrap_type="Bernoulli", subsample=0.7)),
        ("YetiRank_noise", "YetiRank", dict(random_strength=1.0)),
        ("PairLogit", "PairLogit", {}),
        ("PairLogit_bayesian", "PairLogit", dict(bootstrap_type="Bayesian", bagging_temperature=1.0)),
        ("PairLogit_gradient3", "PairLogit", dict(leaf_estimation_method="Gradient",
                                                  leaf_estimation_iterations=3)),
    ]):
        kw = dict(loss=loss, max_depth=4, n_estimators=_GBDT_GAPS_TREES, leaf_estimation_method="Newton",
                  leaf_estimation_iterations=1)
        kw.update(options)
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xr, rel, group_id=groups, sample_weight=w)
        _gbdt_gaps_parts(parts, name, m, Xr)
        parts[name + ":ndcg"] = _h(_rank_ndcg(ml, groups, rel, m.predict(Xr)))
        first = first if first is not None else m
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-eval-gaps")
def _(ml, X, yc, yr, Xh=None):
    """An eval set where the CPU column refused one: the symmetric RMSE fit,
    and Depthwise and Lossguide under Logloss and RMSE. Each fit runs the
    Iter detector (wait 2) and use_best_model at an overfitting shape (rate
    1.0, held-out targets with noise the features cannot explain: every fifth
    label flipped, the regression targets shifted by a hashed term), so the
    detector stops and the shrink cuts before the last tree; the lane refuses
    a fit on which either goes inert. One plain fit (no detector, no shrink)
    per tree shape checks that an eval set leaves the learn fit alone."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    ych, yrh = labels_for(Xh, HELDOUT_SEED)
    Xe = np.ascontiguousarray(Xh[:rows])
    ycn = gbdt_eval_noisy_labels(ych[:rows])
    yrn = (yrh[:rows] + _hw((rows,), "gbdt-gaps:eval:noise", -3.0, 3.0)).astype(np.float32)
    dw = dict(grow_policy="Depthwise", score_function="Cosine")
    lg = dict(grow_policy="Lossguide", max_leaves=16, min_data_in_leaf=4)
    fits = [
        ("symmetric_rmse", yr, yrn, dict(loss="RMSE", boost_from_average=True)),
        ("depthwise_logloss", yc, ycn, dict(dw, loss="Logloss")),
        ("depthwise_rmse", yr, yrn, dict(dw, loss="RMSE", boost_from_average=True)),
        ("lossguide_logloss", yc, ycn, dict(lg, loss="Logloss", score_function="NewtonL2")),
        ("lossguide_rmse", yr, yrn, dict(lg, loss="RMSE", score_function="NewtonL2", boost_from_average=False)),
    ]
    # lane verify-light-1, 2026-11-28 (`_Dealer`): each shape's plain fit and its detector-and-shrink pair are two
    # units dealt to `base` and one other fixture each (the first plain fit is the anchor). The stop fits take 30
    # trees (lane vsmoke-fix-a, 2026-11-28): verify-light-1 cut them to 12 unmeasured, and on the CPU smoke of
    # 4f4aed78eb symmetric_rmse's held-out loss was still at its minimum on the 12th tree (argmin+1=12 of 12: the
    # detector fired on a plateau, the loss then fell again), so the shrink had nothing to cut and the lane refused.
    # The checks below still refuse a fit on which either goes inert.
    parts, first, deal = {}, None, _Dealer()
    for name, y, ye, options in fits:
        if deal.take():
            plain = ml.GradientBoosting(**_gbdt_gaps_kw(use_best_model=False, **options)).fit(X, y, eval_set=(Xe, ye))
            _gbdt_gaps_parts(parts, name + "_plain", plain, X)
            parts[name + "_plain:test_loss_curve"] = _h(np.asarray(plain.test_loss_curve_, dtype=np.float64))
            first = first if first is not None else plain
        if not deal.take():
            continue
        stop = dict(options, n_estimators=30, learning_rate=1.0, max_depth=6)
        od = ml.GradientBoosting(**_gbdt_gaps_kw(od_type="Iter", od_wait=2, use_best_model=False, **stop)
                                 ).fit(X, y, eval_set=(Xe, ye))
        sh = ml.GradientBoosting(**_gbdt_gaps_kw(use_best_model=True, best_model_min_trees=3, **stop)
                                 ).fit(X, y, eval_set=(Xe, ye))
        if not od.stopped_early_ or len(od.test_loss_curve_) >= stop["n_estimators"]:
            raise RuntimeError(
                "gbdt-eval-gaps: " + name + ": the Iter detector did not fire (trees="
                + str(len(od.test_loss_curve_)) + "); retune the overfitting shape")
        sh_curve = np.asarray(sh.test_loss_curve_, dtype=np.float64)
        sh_cut = int(np.argmin(sh_curve)) + 1
        if not 0 < sh_cut < len(sh_curve):
            raise RuntimeError(
                "gbdt-eval-gaps: " + name + ": ShrinkToBestIteration did not cut (argmin+1="
                + str(sh_cut) + " of " + str(len(sh_curve)) + ")")
        _gbdt_gaps_parts(parts, name + "_od", od, X)
        parts[name + "_od:test_loss_curve"] = _h(np.asarray(od.test_loss_curve_, dtype=np.float64))
        parts[name + "_od:learn_loss_curve"] = _h(np.asarray(od.loss_curve_, dtype=np.float64))
        parts[name + "_od:stop"] = _h(np.asarray([od.stopped_early_, len(od.test_loss_curve_),
                                                  od.best_iteration_, sh.best_iteration_], dtype=np.int64))
        _gbdt_gaps_parts(parts, name + "_shrunk", sh, X)
        parts[name + "_shrunk:test_loss_curve"] = _h(sh_curve)
    return _fit(parts, first, lambda e: (e.predict(Xh),))


# THE REST OF THE CPU GAPS (lane gbdt-cpu-rest, 2026-11-23). What the device
# fit trained and the CPU column still refused by name after lane gbdt-gaps,
# now trained on the host through the device's bodies (QueryRMSE's per-row
# math in gbdt/targets/query_bodies.mojo; the pointwise losses' in
# pointwise_bodies.mojo) and the one shared grid, sampler and estimators. The
# three lanes put each newly trained class on every column, so the release's
# one verification compares them across vendors. Every fit at
# `_GBDT_GAPS_RATE` with every option it reads passed; weights hashed on
# [0.25, 4). Still refused on both columns: the grouped losses on
# non-symmetric trees; on the CPU column alone: NaN beside categorical
# columns, the multi-output losses under feature_fraction, the pointwise
# searcher outside Logloss L2 Bayesian, an eval set with the symmetric
# pointwise and multi-output losses.
@lane("gbdt-weighted-rest")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight with the Exact leaf estimator (MAE, Quantile, MAPE), the
    multi-output losses (MultiClass times class weights, MultiClassOneVsAll)
    and categorical columns (Logloss and RMSE over CTR and one-hot columns,
    deterministic and at the stochastic defaults)."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    Xs, yc_s, yr_s = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    y = _pos(yr_s)
    t = _three_class_centered(Xs)
    exact = dict(leaf_estimation_method="Exact")
    deal = _Dealer()
    first = _gbdt_gaps_weighted(ml, Xs, Xh, [
        ("MAE_exact", y, dict(loss="MAE", boost_from_average=True, **exact)),
        ("Quantile_exact_bernoulli", y, dict(loss="Quantile", loss_alpha=0.3, boost_from_average=False,
                                             bootstrap_type="Bernoulli", subsample=0.7, **exact)),
        ("MAPE_exact", y, dict(loss="MAPE", **exact)),
        ("MultiClass_class_weights", t, dict(loss="MultiClass", class_weights=[1.0, 2.0, 0.5],
                                             leaf_estimation_method="Newton", leaf_estimation_iterations=1)),
        ("MultiClassOneVsAll", t, dict(loss="MultiClassOneVsAll", leaf_estimation_method="Newton",
                                       leaf_estimation_iterations=1)),
    ], "rest", deal)
    crows = min(_GBDT_CAT_ROWS, X.shape[0])
    Xc = _gbdt_cat_x(X[:crows])
    w = _hw((crows,), "gbdt-gaps:rest-cat:sample_weight", 0.25, 4.0)
    cat_parts = {}
    # lane verify-light-1, 2026-11-28; lane verify-strength-1: the lane's one dealer goes on counting after the
    # numeric fits above (no slot numbers written here)
    for name, loss, ys, (cols, cats), options in deal.units([
        ("logloss_all", "Logloss", yc[:crows], _GBDT_CAT_ALL, _GBDT_CAT_PLAIN),
        ("rmse_ctr_defaults", "RMSE", yr[:crows], _GBDT_CAT_CTR, _GBDT_CAT_DEFAULTS),
        ("logloss_onehot_bernoulli", "Logloss", yc[:crows], _GBDT_CAT_ONEHOT,
         dict(bootstrap_type="Bernoulli", subsample=0.7, random_strength=0.0)),
    ]):
        kw = dict(n_estimators=_GBDT_GAPS_TREES, max_depth=4, learning_rate=_GBDT_GAPS_RATE, l2_leaf_reg=3.0,
                  border_count=128, leaf_estimation_iterations=1, boosting_type="Plain",
                  random_state=7, loss=loss, cat_features=list(cats))
        kw.update(options)
        Xcs = np.ascontiguousarray(Xc[:, cols])
        m = ml.GradientBoosting(**kw).fit(Xcs, ys, sample_weight=w)
        _gbdt_gaps_parts(cat_parts, "cat_" + name, m, Xcs)
    # `first` is the `Fit` (a dict of parts) of the numeric fits, whose
    # first estimator answers the infer, model and batch columns
    first.update(cat_parts)
    return first


@lane("gbdt-weighted-special")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight with QueryRMSE (greedy and pointwise searchers),
    YetiRank and generated-pair PairLogit on the pointwise searcher,
    OrderedRMSE and the two-level FeatureFreq estimator."""
    rows = min(_GBDT_RANK_ROWS, X.shape[0])
    Xr = np.ascontiguousarray(X[:rows])
    groups, rel = _rank_groups(rows), _relevance(yr[:rows])
    w = _hw((rows,), "gbdt-gaps:special:sample_weight", 0.25, 4.0)
    pw = dict(use_pointwise_searcher=True)
    parts, first, deal = {}, None, _Dealer()
    for name, loss, options in deal.units([
        ("QueryRMSE", "QueryRMSE", {}),
        ("QueryRMSE_bayesian_noise", "QueryRMSE", dict(bootstrap_type="Bayesian", bagging_temperature=1.0,
                                                       random_strength=1.0)),
        ("QueryRMSE_pointwise_newtonl2", "QueryRMSE", dict(pw, score_function="NewtonL2")),
        ("YetiRank_pointwise_cosine", "YetiRank", dict(pw, score_function="Cosine")),
        ("PairLogit_pointwise_bernoulli", "PairLogit", dict(pw, score_function="Cosine",
                                                            bootstrap_type="Bernoulli", subsample=0.7)),
    ]):
        # lane fixtures-light-2, 2026-11-29: `_GBDT_GAPS_TREES` trees (was an explicit 10): leaf_ulp and
        # query_mean_weight fault bodies tree one runs; the OrderedRMSE fit below carries the cursor arm
        kw = dict(loss=loss, max_depth=4, n_estimators=_GBDT_GAPS_TREES, leaf_estimation_method="Newton",
                  leaf_estimation_iterations=1)
        kw.update(options)
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xr, rel, group_id=groups, sample_weight=w)
        _gbdt_gaps_parts(parts, name, m, Xr)
        parts[name + ":ndcg"] = _h(_rank_ndcg(ml, groups, rel, m.predict(Xr)))
        first = first if first is not None else m
    wo = _hw((X.shape[0],), "gbdt-gaps:special:ordered_weight", 0.25, 4.0)
    perm = np.argsort(_hashed_uniform(X.shape[0], 1, "ordered-permutation").reshape(-1), kind="stable")
    if deal.take():
        om = ml.OrderedRMSE(n_estimators=_GBDT_GAPS_TREES, max_depth=4).fit(X, yr, permutation=perm, sample_weight=wo)
        parts["OrderedRMSE_weighted"] = _h(om.predict(X))
    if deal.take():
        fm = ml.ExperimentalTwoLevelFeatureFreq(sources=[0, 1], random_state=7).fit(_coded(X), yr, sample_weight=wo)
        parts["FeatureFreq_weighted"] = _h(fm.predict(_coded(X)))
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-shape-gaps")
def _(ml, X, yc, yr, Xh=None):
    """The tree shapes and inputs the CPU column refused until lane
    gbdt-cpu-rest: X carrying NaN under RMSE (symmetric, Depthwise) and
    Lossguide Logloss; Cosine under Lossguide; the pointwise losses on
    Depthwise and Lossguide (Quantile, MAE Exact with an eval set, the Iter
    detector and use_best_model); feature_fraction 0.5 on the symmetric RMSE
    and Logloss fits and on Depthwise and Lossguide RMSE; the pointwise
    searcher without sample weights or an eval set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    Xn = np.ascontiguousarray(_with_nan(X))
    y = _pos(yr)
    dw = dict(grow_policy="Depthwise", score_function="Cosine")
    lg = dict(grow_policy="Lossguide", max_leaves=16, min_data_in_leaf=4)
    newton = dict(leaf_estimation_method="Newton", leaf_estimation_iterations=1)
    parts, first, deal = {}, None, _Dealer()
    for name, Xf, yf, options in deal.units([
        ("symmetric_rmse_ff", X, yr, dict(loss="RMSE", boost_from_average=False, feature_fraction=0.5, **newton)),
        ("symmetric_rmse_nan_min", Xn, yr, dict(loss="RMSE", boost_from_average=True, nan_mode="Min", **newton)),
        ("depthwise_rmse_nan_max", Xn, yr, dict(dw, loss="RMSE", boost_from_average=True, nan_mode="Max",
                                                 **newton)),
        ("lossguide_logloss_nan_cosine", Xn, yc, dict(lg, loss="Logloss", score_function="Cosine",
                                                      nan_mode="Min")),
        ("lossguide_logloss_cosine", X, yc, dict(lg, loss="Logloss", score_function="Cosine")),
        ("depthwise_quantile", X, y, dict(dw, loss="Quantile", loss_alpha=0.3,
                                          leaf_estimation_method="Gradient", leaf_estimation_iterations=1)),
        ("lossguide_mae_exact_bernoulli", X, y, dict(lg, loss="MAE", score_function="NewtonL2",
                                                     leaf_estimation_method="Exact", bootstrap_type="Bernoulli",
                                                     subsample=0.7)),
        ("symmetric_logloss_ff_bernoulli", X, yc, dict(loss="Logloss", feature_fraction=0.5,
                                                       bootstrap_type="Bernoulli", subsample=0.7)),
        ("depthwise_rmse_ff", X, yr, dict(dw, loss="RMSE", boost_from_average=True, feature_fraction=0.5,
                                          **newton)),
        ("lossguide_rmse_ff", X, yr, dict(lg, loss="RMSE", score_function="NewtonL2", boost_from_average=False,
                                          feature_fraction=0.5, **newton)),
        ("pointwise_unweighted", X, yc, dict(loss="Logloss", score_function="L2", use_pointwise_searcher=True,
                                             bootstrap_type="Bayesian", bagging_temperature=0.5,
                                             boost_from_average=True)),
    ]):
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**options)).fit(Xf, yf)
        _gbdt_gaps_parts(parts, name, m, Xf)
        first = first if first is not None else m
    # the pointwise losses on a non-symmetric tree with an eval set: the
    # held-out curve, the detector's stop and the shrink, hashed
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        yeh = labels_for(Xh, HELDOUT_SEED)[1][:rows]
        yen = (_pos(yeh) + _hw((rows,), "gbdt-gaps:shape:eval_noise", 0.0, 3.0)).astype(np.float32)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**dict(lg, loss="MAE", score_function="NewtonL2",
                                                        leaf_estimation_method="Exact", n_estimators=30,
                                                        learning_rate=1.0, max_depth=6, od_type="Iter", od_wait=2,
                                                        use_best_model=True, best_model_min_trees=3))
                                 ).fit(X, y, eval_set=(Xe, yen))
        _gbdt_gaps_parts(parts, "lossguide_mae_exact_eval", ev, X)
        parts["lossguide_mae_exact_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["lossguide_mae_exact_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                                ev.best_iteration_], dtype=np.int64))
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-rest-gaps")
def _(ml, X, yc, yr, Xh=None):
    """The last fits the CPU column refused until lane gbdt-cpu-rest-2
    (2026-11-23), each one now trained by the host owners: an eval set with
    the Iter detector and use_best_model on the symmetric pointwise losses
    (Quantile) and on MultiClass; feature_fraction 0.5 on the symmetric
    pointwise losses (MAE Exact), MultiClassOneVsAll and MultiClass under the
    Bayesian bootstrap; the pointwise searcher with RMSE (L2, Bayesian,
    Newton), with and without an eval set; NaN in a float column beside a CTR
    and a one-hot categorical column. Every fit is at rate 0.1 with every
    work-changing option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    y = _pos(yr)
    t3 = _three_class_centered(X).astype(np.float32)
    Xe = np.ascontiguousarray(Xh[:rows])
    yeh = labels_for(Xh, HELDOUT_SEED)[1][:rows]
    yen = (_pos(yeh) + _hw((rows,), "gbdt-rest-gaps:eval_noise", 0.0, 3.0)).astype(np.float32)
    te3 = _three_class_centered(Xh[:rows]).astype(np.float32)
    stop = dict(n_estimators=30, learning_rate=1.0, max_depth=6, od_type="Iter", od_wait=2,
                use_best_model=True, best_model_min_trees=3)
    pw_rmse = dict(loss="RMSE", score_function="L2", use_pointwise_searcher=True, bootstrap_type="Bayesian",
                   bagging_temperature=0.5, boost_from_average=True, leaf_estimation_method="Newton",
                   leaf_estimation_iterations=1)
    parts, first, deal = {}, None, _Dealer()
    for name, Xf, yf, options in deal.units([
        ("symmetric_mae_exact_ff", X, y, dict(loss="MAE", leaf_estimation_method="Exact", feature_fraction=0.5)),
        ("onevsall_ff", X, t3, dict(loss="MultiClassOneVsAll", feature_fraction=0.5,
                                    leaf_estimation_method="Newton", leaf_estimation_iterations=1)),
        ("multiclass_ff_bayesian", X, t3, dict(loss="MultiClass", feature_fraction=0.5,
                                               bootstrap_type="Bayesian", bagging_temperature=1.0,
                                               leaf_estimation_method="Newton", leaf_estimation_iterations=1)),
        ("pointwise_rmse", X, yr, pw_rmse),
    ]):
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**options)).fit(Xf, yf)
        _gbdt_gaps_parts(parts, name, m, Xf)
        first = first if first is not None else m
    # the held-out fits: the curve, the detector's stop and the shrink, hashed
    for name, yf, ye, options in deal.units([
        ("symmetric_quantile_eval", y, yen, dict(stop, loss="Quantile", loss_alpha=0.3,
                                                 leaf_estimation_method="Gradient",
                                                 leaf_estimation_iterations=1)),
        ("multiclass_eval", t3, te3, dict(stop, loss="MultiClass", leaf_estimation_method="Newton",
                                          leaf_estimation_iterations=1)),
        ("pointwise_rmse_eval", yr, yeh.astype(np.float32), dict(pw_rmse, n_estimators=30, learning_rate=1.0,
                                                                  od_type="Iter", od_wait=2,
                                                                  use_best_model=True,
                                                                  best_model_min_trees=3)),
    ]):
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**options)).fit(X, yf, eval_set=(Xe, ye))
        _gbdt_gaps_parts(parts, name, ev, X)
        parts[name + ":test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts[name + ":stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                               ev.best_iteration_], dtype=np.int64))
    # NaN in the float column 3 of the categorical input (every eighth row),
    # beside a CTR column (column 0) and a one-hot column (column 2)
    Xc = _gbdt_cat_x(X)
    Xc[::8, 3] = np.float32(np.nan)
    for name, (cols, cats) in deal.units([("cat_ctr_nan", _GBDT_CAT_CTR), ("cat_onehot_nan", _GBDT_CAT_ONEHOT)]):
        Xs = np.ascontiguousarray(Xc[:, cols])
        m = ml.GradientBoosting(**_gbdt_gaps_kw(loss="RMSE", cat_features=list(cats), nan_mode="Min",
                                                boost_from_average=False, leaf_estimation_iterations=1)
                                ).fit(Xs, yr)
        _gbdt_gaps_parts(parts, name, m, Xs)
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-pointwise-arms")
def _(ml, X, yc, yr, Xh=None):
    """The pointwise searcher's arms the CPU column refused until lane
    gbdt-rest-3 (2026-11-23), each now trained by the host owners: Logloss
    and RMSE at the NewtonL2, Cosine and NewtonCosine scores, the Bernoulli,
    Poisson and no bootstrap, Gradient leaves and random_strength 1 (the
    cosine scorer's per-feature noise), one with sample weights, two with
    class weights (lane gbdt-one-body: alone, and times the sample
    weights) and one with an eval set under the Iter detector; feature_fraction 0.5 on Logloss and
    RMSE and on the grouped searcher (QueryRMSE, YetiRank). Every fit is at
    rate 0.1 with every work-changing option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    pw = dict(use_pointwise_searcher=True, boost_from_average=True)
    parts, first, deal = {}, None, _Dealer()
    for name, loss, yf, options in deal.units([
        ("logloss_newtonl2_bernoulli", "Logloss", yc, dict(pw, score_function="NewtonL2",
                                                          bootstrap_type="Bernoulli", subsample=0.7,
                                                          leaf_estimation_method="Newton",
                                                          leaf_estimation_iterations=3)),
        ("logloss_cosine_poisson_noise", "Logloss", yc, dict(pw, score_function="Cosine",
                                                            bootstrap_type="Poisson", subsample=0.66,
                                                            random_strength=1.0,
                                                            leaf_estimation_method="Gradient",
                                                            leaf_estimation_iterations=4)),
        ("rmse_newtoncosine_noise", "RMSE", yr, dict(pw, score_function="NewtonCosine", bootstrap_type="No",
                                                     random_strength=1.0, leaf_estimation_method="Newton",
                                                     leaf_estimation_iterations=1)),
        ("rmse_cosine_bayesian_gradient", "RMSE", yr, dict(pw, score_function="Cosine",
                                                          bootstrap_type="Bayesian", bagging_temperature=0.5,
                                                          leaf_estimation_method="Gradient",
                                                          leaf_estimation_iterations=1)),
        ("logloss_l2_ff", "Logloss", yc, dict(pw, score_function="L2", bootstrap_type="Bayesian",
                                              bagging_temperature=1.0, feature_fraction=0.5,
                                              leaf_estimation_method="Newton", leaf_estimation_iterations=3)),
        ("rmse_cosine_ff_noise", "RMSE", yr, dict(pw, score_function="Cosine", bootstrap_type="No",
                                                  random_strength=1.0, feature_fraction=0.5,
                                                  leaf_estimation_method="Newton",
                                                  leaf_estimation_iterations=1)),
    ]):
        m = ml.GradientBoosting(**_gbdt_gaps_kw(loss=loss, **options)).fit(X, yf)
        _gbdt_gaps_parts(parts, name, m, X)
        first = first if first is not None else m
    # sample weights on the NewtonCosine arm
    w = _hw((rows,), "gbdt-pointwise-arms:sample_weight", 0.25, 4.0)
    if deal.take():
        mw = ml.GradientBoosting(**_gbdt_gaps_kw(loss="Logloss", **dict(
            pw, score_function="NewtonCosine", bootstrap_type="Bernoulli", subsample=0.7, random_strength=1.0,
            leaf_estimation_method="Newton", leaf_estimation_iterations=3))).fit(X, yc, sample_weight=w)
        _gbdt_gaps_parts(parts, "logloss_newtoncosine_weighted", mw, X)
    # class weights (lane gbdt-one-body, 2026-11-23): alone, and times the
    # sample weights (the device's one weight column)
    cw = dict(pw, score_function="Cosine", bootstrap_type="Bernoulli", subsample=0.7, class_weights=[1.0, 2.5],
              leaf_estimation_method="Newton", leaf_estimation_iterations=3)
    if deal.take():
        mc = ml.GradientBoosting(**_gbdt_gaps_kw(loss="Logloss", **cw)).fit(X, yc)
        _gbdt_gaps_parts(parts, "logloss_cosine_class_weights", mc, X)
    if deal.take():
        mcs = ml.GradientBoosting(**_gbdt_gaps_kw(loss="Logloss", **dict(
            pw, score_function="L2", bootstrap_type="Bayesian", bagging_temperature=1.0, class_weights=[1.0, 2.5],
            leaf_estimation_method="Newton", leaf_estimation_iterations=3))).fit(X, yc, sample_weight=w)
        _gbdt_gaps_parts(parts, "logloss_l2_class_and_sample_weights", mcs, X)
    # the held-out fit: the curve, the detector's stop and the shrink, hashed
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        yeh = labels_for(Xh, HELDOUT_SEED)[1][:rows].astype(np.float32)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**dict(
            pw, loss="RMSE", score_function="Cosine", bootstrap_type="Poisson", subsample=0.66, random_strength=1.0,
            leaf_estimation_method="Newton", leaf_estimation_iterations=1, n_estimators=30, learning_rate=1.0,
            max_depth=6, od_type="Iter", od_wait=2, use_best_model=True, best_model_min_trees=3))
        ).fit(X, yr, eval_set=(Xe, yeh))
        _gbdt_gaps_parts(parts, "rmse_cosine_poisson_eval", ev, X)
        parts["rmse_cosine_poisson_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["rmse_cosine_poisson_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                                ev.best_iteration_], dtype=np.int64))
    # feature_fraction on the grouped pointwise searcher
    rr = min(_GBDT_RANK_ROWS, rows)
    Xr = np.ascontiguousarray(X[:rr])
    groups, rel = _rank_groups(rr), _relevance(yr[:rr])
    for name, loss, options in deal.units([
        ("QueryRMSE_pw_ff", "QueryRMSE", dict(score_function="Cosine", random_strength=1.0)),
        ("YetiRank_pw_ff", "YetiRank", dict(score_function="NewtonL2", bootstrap_type="Bernoulli",
                                            subsample=0.7)),
    ]):
        kw = dict(loss=loss, use_pointwise_searcher=True, feature_fraction=0.5, leaf_estimation_method="Newton",
                  leaf_estimation_iterations=1)
        kw.update(options)
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xr, rel, group_id=groups)
        _gbdt_gaps_parts(parts, name, m, Xr)
        parts[name + ":ndcg"] = _h(_rank_ndcg(ml, groups, rel, m.predict(Xr)))
        first = first if first is not None else m
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-pointwise-rest")
def _(ml, X, yc, yr, Xh=None):
    """The rest of the pointwise searcher, which the CPU column refused by
    name until lane gbdt-cpu-rest-4-pwl (2026-11-23), each now trained by
    gbdt/host/gbdt_oracle_pointwise.mojo: the one-output losses beside
    Logloss and RMSE (CrossEntropy, MAE and MAPE at their Exact default,
    Quantile, LogLinQuantile, Poisson, Lq, Expectile, Tweedie, Huber),
    boost_from_average unset (resolved as train resolves it), class weights
    with an unset start on Logloss, sample weights on MAE, Median borders, an
    eval set under IncToDec with use_best_model, and a CTR and a one-hot
    categorical column. Every fit is at rate 0.1 with every work-changing
    option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    yp = _pos(yr)
    pw = dict(use_pointwise_searcher=True, score_function="Cosine", boost_from_average=False,
              leaf_estimation_method="Newton", leaf_estimation_iterations=1)
    parts, first, deal = {}, None, _Dealer()
    for name, loss, yf, options in deal.units([
        ("rmse_median_borders", "RMSE", yr, dict(pw, boost_from_average=True, feature_border_type="Median")),
        ("crossentropy_bayesian_bfa", "CrossEntropy", yc, dict(pw, boost_from_average=True,
                                                               bootstrap_type="Bayesian", bagging_temperature=1.0,
                                                               leaf_estimation_iterations=2)),
        ("quantile_exact_newtonl2", "Quantile", yr, dict(pw, boost_from_average=True, loss_alpha=0.3,
                                                         score_function="NewtonL2", bootstrap_type="Bernoulli",
                                                         subsample=0.7, leaf_estimation_method="Exact",
                                                         leaf_estimation_iterations=None)),
        ("mape_exact", "MAPE", yp, dict(pw, boost_from_average=True, leaf_estimation_method=None,
                                        leaf_estimation_iterations=None)),
        ("loglinquantile_gradient", "LogLinQuantile", yp, dict(pw, leaf_estimation_method="Gradient",
                                                               leaf_estimation_iterations=2)),
        ("poisson_newtoncosine_noise", "Poisson", yc, dict(pw, boost_from_average=None,
                                                           score_function="NewtonCosine", bootstrap_type="Poisson",
                                                           subsample=0.66, random_strength=1.0,
                                                           leaf_estimation_iterations=3)),
        ("lq_l2", "Lq", yr, dict(pw, loss_q=3.0, score_function="L2")),
        ("expectile_bayesian", "Expectile", yr, dict(pw, loss_alpha=0.3, bootstrap_type="Bayesian",
                                                     bagging_temperature=0.5)),
        ("tweedie_l2", "Tweedie", yc, dict(pw, loss_variance_power=1.5, score_function="L2")),
        ("huber", "Huber", yr, dict(pw, loss_delta=1.0)),
        ("logloss_class_weights_unset_start", "Logloss", yc, dict(pw, boost_from_average=None,
                                                                  class_weights=[1.0, 2.5],
                                                                  leaf_estimation_iterations=3)),
    ]):
        m = ml.GradientBoosting(**_gbdt_gaps_kw(loss=loss, **options)).fit(X, yf)
        _gbdt_gaps_parts(parts, name, m, X)
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    # sample weights on MAE at its Exact default, the start unset (True)
    w = _hw((rows,), "gbdt-pointwise-rest:sample_weight", 0.25, 4.0)
    if deal.take():
        mw = ml.GradientBoosting(**_gbdt_gaps_kw(loss="MAE", **dict(
            pw, boost_from_average=None, score_function="L2", leaf_estimation_method=None,
            leaf_estimation_iterations=None))).fit(X, yr, sample_weight=w)
        _gbdt_gaps_parts(parts, "mae_weighted_unset_start", mw, X)
    # the held-out fit under IncToDec: the curve, the detector's stop and the
    # shrink, hashed
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        yeh = labels_for(Xh, HELDOUT_SEED)[1][:rows].astype(np.float32)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**dict(
            pw, loss="Huber", loss_delta=1.0, n_estimators=30, learning_rate=1.0, max_depth=6,
            od_type="IncToDec", od_pvalue=0.01, od_wait=2, use_best_model=True, best_model_min_trees=3))
        ).fit(X, yr, eval_set=(Xe, yeh))
        _gbdt_gaps_parts(parts, "huber_inctodec_eval", ev, X)
        parts["huber_inctodec_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["huber_inctodec_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                           ev.best_iteration_], dtype=np.int64))
    # a CTR column (every permutation) and a one-hot column on this searcher
    Xc = _gbdt_cat_x(X)
    for name, loss, yf, (cols, cats) in deal.units([("ctr_logloss", "Logloss", yc, _GBDT_CAT_CTR),
                                         ("onehot_rmse", "RMSE", yr, _GBDT_CAT_ONEHOT)]):
        Xs = np.ascontiguousarray(Xc[:, cols])
        m = ml.GradientBoosting(**_gbdt_gaps_kw(loss=loss, cat_features=list(cats), **dict(
            pw, bootstrap_type="Bayesian", bagging_temperature=1.0))).fit(Xs, yf)
        _gbdt_gaps_parts(parts, name, m, Xs)
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-ordered-weights")
def _(ml, X, yc, yr, Xh=None):
    """Sample weights and class weights under boosting_type='Ordered', which
    the CPU column refused until lane gbdt-ordered-weights (2026-11-23): the
    weights reach the fold planes, every (permutation, fold) task's leaves,
    the estimation leaves, the starting average and the learn loss. Weighted
    Logloss (Cosine, no bootstrap), Logloss with class weights under the
    Bayesian bootstrap and score noise, Logloss with both under NewtonCosine
    and Bernoulli, weighted RMSE and MAE with boost_from_average (the weighted
    mean and median), weighted RMSE with every seventh weight zero and an eval
    set (Iter, use_best_model), and weighted Logloss over a CTR column. Each
    hashes its predictions, digest and learn curve; the held-out fit also its
    test-loss curve and stop. Every fit at rate 0.1 with every work-changing
    option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    w = _hw((rows,), "gbdt-ordered-weights:sample_weight", 0.25, 4.0)
    wz = w.copy()
    wz[::7] = np.float32(0.0)
    # lane fixtures-light-2, 2026-11-29: the Ordered option and CTR fits at 2 trees (were `_GBDT_GAPS_TREES`, 4):
    # ordered_fold_weight and leaf_ulp fault every (permutation, fold) task's leaves from tree one, tree two keeps
    # a later tree; the held-out fit sets its own 30
    ordered = dict(boosting_type="Ordered", score_function="Cosine", leaf_estimation_iterations=1,
                   boost_from_average=False, n_estimators=2)
    parts, first, deal = {}, None, _Dealer()
    for name, Xf, yf, wf, options in deal.units([
        ("logloss_weighted", X, yc, w, dict(loss="Logloss")),
        ("logloss_class_weights_bayesian_noise", X, yc, None,
         dict(loss="Logloss", class_weights=[1.0, 2.5], bootstrap_type="Bayesian", bagging_temperature=1.0,
              random_strength=1.0)),
        ("logloss_both_newtoncosine_bernoulli", X, yc, w,
         dict(loss="Logloss", class_weights=[1.0, 2.5], score_function="NewtonCosine",
              bootstrap_type="Bernoulli", subsample=0.7)),
        ("rmse_weighted_bfa", X, yr, w, dict(loss="RMSE", boost_from_average=True,
                                             score_function="NewtonCosine", bootstrap_type="Bayesian",
                                             bagging_temperature=1.0)),
        ("mae_weighted_bfa", X, yr, w, dict(loss="MAE", boost_from_average=True,
                                            leaf_estimation_method="Gradient")),
    ]):
        kw = dict(ordered)
        kw.update(options)
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xf, yf, sample_weight=wf)
        _gbdt_gaps_parts(parts, name, m, Xf)
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    # the held-out fit: zero weights in the learn pool, the curve, the stop
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        ye = labels_for(Xh, HELDOUT_SEED)[1][:rows].astype(np.float32)
        kw = dict(ordered, loss="RMSE", n_estimators=30, learning_rate=1.0, od_type="Iter", od_wait=2,
                  use_best_model=True, best_model_min_trees=3)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, yr, sample_weight=wz, eval_set=(Xe, ye))
        _gbdt_gaps_parts(parts, "rmse_zero_weights_eval", ev, X)
        parts["rmse_zero_weights_eval:loss_curve"] = _h(np.asarray(ev.loss_curve_, dtype=np.float64))
        parts["rmse_zero_weights_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["rmse_zero_weights_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                              ev.best_iteration_], dtype=np.int64))
    # weighted Logloss over one CTR column (40 categories), Poisson
    if deal.take():
        cols, cats = _GBDT_CAT_CTR
        Xc = np.ascontiguousarray(_gbdt_cat_x(X)[:, cols])
        kw = dict(ordered, loss="Logloss", cat_features=list(cats), bootstrap_type="Poisson", subsample=0.66)
        mc = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xc, yc, sample_weight=w)
        _gbdt_gaps_parts(parts, "logloss_weighted_ctr", mc, Xc)
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-nonsym-rest")
def _(ml, X, yc, yr, Xh=None):
    """The Depthwise / Lossguide combinations the CPU column refused by name
    until lane gbdt-cpu-rest-4-ns (2026-11-23), each now trained by the
    non-symmetric host driver with the device's leafwise statements: Logloss
    at L2, NewtonL2 and NewtonCosine under Depthwise and L2 under Lossguide;
    Depthwise RMSE with min_split_gain, min_child_hessian and
    min_data_in_leaf; Depthwise Logloss with Gradient leaves, the Poisson
    bootstrap and score noise; Lossguide RMSE with Gradient leaves at three
    iterations and Bernoulli; Lossguide CrossEntropy NewtonL2 with
    boost_from_average (a pointwise loss's Newton planes); weighted Depthwise
    CrossEntropy with class weights; and Depthwise Logloss with
    boost_from_average and an eval set (Iter, use_best_model). Each hashes
    its predictions, digest and learn curve; the held-out fit also its
    test-loss curve and stop. Every fit at rate 0.1 with every work-changing
    option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    w = _hw((rows,), "gbdt-nonsym-rest:sample_weight", 0.25, 4.0)
    dw = dict(grow_policy="Depthwise", leaf_estimation_method="Newton", boost_from_average=False)
    lg = dict(grow_policy="Lossguide", max_leaves=16, leaf_estimation_method="Newton", boost_from_average=False)
    parts, first, deal = {}, None, _Dealer()
    for name, yf, wf, options in deal.units([
        ("depthwise_logloss_l2", yc, None, dict(dw, loss="Logloss", score_function="L2")),
        ("depthwise_logloss_newtonl2", yc, None, dict(dw, loss="Logloss", score_function="NewtonL2")),
        ("depthwise_logloss_newtoncosine", yc, None, dict(dw, loss="Logloss", score_function="NewtonCosine")),
        ("lossguide_logloss_l2", yc, None, dict(lg, loss="Logloss", score_function="L2")),
        ("depthwise_rmse_growth_knobs", yr, None,
         dict(dw, loss="RMSE", score_function="NewtonCosine", min_split_gain=0.01, min_child_hessian=1.0,
              min_data_in_leaf=8)),
        ("depthwise_logloss_gradient_poisson_noise", yc, None,
         dict(dw, loss="Logloss", score_function="Cosine", leaf_estimation_method="Gradient",
              bootstrap_type="Poisson", subsample=0.7, random_strength=1.0)),
        ("lossguide_rmse_gradient3_bernoulli", yr, None,
         dict(lg, loss="RMSE", score_function="NewtonL2", leaf_estimation_method="Gradient",
              leaf_estimation_iterations=3, bootstrap_type="Bernoulli", subsample=0.7)),
        ("lossguide_crossentropy_newtonl2_bfa", yc, None,
         dict(lg, loss="CrossEntropy", score_function="NewtonL2", boost_from_average=True)),
        ("depthwise_crossentropy_class_weights_weighted", yc, w,
         dict(dw, loss="CrossEntropy", score_function="Cosine", class_weights=[1.0, 3.0])),
    ]):
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**options)).fit(X, yf, sample_weight=wf)
        _gbdt_gaps_parts(parts, name, m, X)
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    # the held-out fit: boost_from_average on Logloss, the curve, the stop
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        yce = labels_for(Xh, HELDOUT_SEED)[0][:rows].astype(np.float32)
        kw = dict(dw, loss="Logloss", score_function="Cosine", boost_from_average=True, n_estimators=30,
                  learning_rate=1.0, od_type="Iter", od_wait=2, use_best_model=True, best_model_min_trees=3)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, yc, eval_set=(Xe, yce))
        _gbdt_gaps_parts(parts, "depthwise_logloss_bfa_eval", ev, X)
        parts["depthwise_logloss_bfa_eval:loss_curve"] = _h(np.asarray(ev.loss_curve_, dtype=np.float64))
        parts["depthwise_logloss_bfa_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["depthwise_logloss_bfa_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                                  ev.best_iteration_], dtype=np.int64))
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-symmetric-rest")
def _(ml, X, yc, yr, Xh=None):
    """The greedy SymmetricTree and Ordered combinations the CPU column
    refused until lane gbdt-cpu-rest-4-sym (2026-11-23): the L2, NewtonL2
    and NewtonCosine scores (the L2 kernel for both L2 scores, the
    second-order search planes for the Newton ones) on Logloss, RMSE, MAE,
    CrossEntropy, MultiClass (L2) and a CTR column; Gradient leaves on
    Logloss and RMSE and RMSE Newton leaves at three iterations;
    boost_from_average on Logloss and CrossEntropy, Plain and Ordered (the
    log-odds start, the model's bias); class weights on MAE; one fit with
    sample weights and one with an eval set under the Iter detector. Each
    hashes its predictions, digest and learn curve; the held-out fit also its
    test-loss curve and stop. Every fit at rate 0.1 with every work-changing
    option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    w = _hw((rows,), "gbdt-symmetric-rest:sample_weight", 0.25, 4.0)
    y3 = np.digitize(yr, np.quantile(yr, [1.0 / 3.0, 2.0 / 3.0])).astype(np.float32)
    sym = dict(score_function="Cosine", leaf_estimation_iterations=1, boost_from_average=False)
    parts, first, deal = {}, None, _Dealer()
    for name, yf, wf, options in deal.units([
        # lane gbdt-units-7: no score noise under L2 -- the public API has
        # refused random_strength > 0 with L2 / NewtonL2 since 2026-08-21 on
        # both columns (catboost_options.check, gbdt_validate_search_options:
        # the L2 calcer has no noise term); the noise rides the NewtonCosine
        # fit below
        ("logloss_l2_bayesian", yc, None, dict(loss="Logloss", score_function="L2",
                                               bootstrap_type="Bayesian", bagging_temperature=1.0)),
        ("logloss_newtonl2_bernoulli", yc, None, dict(loss="Logloss", score_function="NewtonL2",
                                                      bootstrap_type="Bernoulli", subsample=0.7)),
        ("logloss_newtoncosine_weighted_noise", yc, w, dict(loss="Logloss", score_function="NewtonCosine",
                                                            random_strength=1.0)),
        ("rmse_l2_poisson_newton3_bfa", yr, None, dict(loss="RMSE", score_function="L2",
                                                       bootstrap_type="Poisson", subsample=0.66,
                                                       leaf_estimation_method="Newton",
                                                       leaf_estimation_iterations=3, boost_from_average=True)),
        ("logloss_cosine_gradient_bfa", yc, None, dict(loss="Logloss", leaf_estimation_method="Gradient",
                                                       leaf_estimation_iterations=4, boost_from_average=True)),
        ("mae_l2_exact_class_weights", yr, None, dict(loss="MAE", score_function="L2",
                                                      leaf_estimation_method="Exact", class_weights=[1.0, 2.0])),
        ("crossentropy_newtonl2_bfa", yc, None, dict(loss="CrossEntropy", score_function="NewtonL2",
                                                     boost_from_average=True)),
        ("multiclass_l2", y3, None, dict(loss="MultiClass", score_function="L2")),
        ("ordered_logloss_bfa", yc, None, dict(loss="Logloss", boosting_type="Ordered", boost_from_average=True)),
        ("ordered_crossentropy_newtoncosine_bfa", yc, None, dict(loss="CrossEntropy", boosting_type="Ordered",
                                                                 score_function="NewtonCosine",
                                                                 boost_from_average=True)),
    ]):
        kw = dict(sym)
        kw.update(options)
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, yf, sample_weight=wf)
        _gbdt_gaps_parts(parts, name, m, X)
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    # the held-out fit: NewtonCosine with Gradient leaves, the curve, the stop
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        ye = labels_for(Xh, HELDOUT_SEED)[1][:rows].astype(np.float32)
        kw = dict(sym, loss="RMSE", score_function="NewtonCosine", leaf_estimation_method="Gradient",
                  n_estimators=30, learning_rate=1.0, od_type="Iter", od_wait=2, use_best_model=True,
                  best_model_min_trees=3)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, yr, eval_set=(Xe, ye))
        _gbdt_gaps_parts(parts, "rmse_newtoncosine_gradient_eval", ev, X)
        parts["rmse_newtoncosine_gradient_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["rmse_newtoncosine_gradient_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                                       ev.best_iteration_], dtype=np.int64))
    # Logloss L2 with boost_from_average over one CTR column (40 categories)
    if deal.take():
        cols, cats = _GBDT_CAT_CTR
        Xc = np.ascontiguousarray(_gbdt_cat_x(X)[:, cols])
        kw = dict(sym, loss="Logloss", score_function="L2", cat_features=list(cats), boost_from_average=True)
        mc = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xc, yc)
        _gbdt_gaps_parts(parts, "logloss_l2_ctr_bfa", mc, Xc)
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-multi-walk")
def _(ml, X, yc, yr, Xh=None):
    """The multi-output losses' leaf walk the CPU column refused until lane
    gbdt-cpu-rest-4-tail (2026-11-23): MultiClass, MultiClassOneVsAll and
    MultiRMSE under Newton past one iteration and under Gradient (at the
    loss's default count and an explicit one), the device's
    `device_multi_walk_estimate` with its AnyImprovement line search; one
    MultiClass fit with sample weights, one with class weights, one with an
    eval set under the Iter detector, and a fit at border_count 255 (the
    top of `train`'s range). Each hashes its predictions, digest and learn
    curve; the held-out fit also its test-loss curve and stop. Every fit at
    rate 0.1 with every work-changing option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    w = _hw((rows,), "gbdt-multi-walk:sample_weight", 0.25, 4.0)
    y3 = np.digitize(yr, np.quantile(yr, [1.0 / 3.0, 2.0 / 3.0])).astype(np.float32)
    y2 = np.ascontiguousarray(np.stack([yr, (yc - np.float32(0.5)) * yr], axis=1).astype(np.float32))
    sym = dict(score_function="Cosine", boost_from_average=False)
    parts, first, deal = {}, None, _Dealer()
    for name, yf, wf, options in deal.units([
        ("multiclass_newton3", y3, None, dict(loss="MultiClass", leaf_estimation_method="Newton",
                                              leaf_estimation_iterations=3)),
        ("multiclass_gradient_default", y3, None, dict(loss="MultiClass", leaf_estimation_method="Gradient")),
        ("multiclass_gradient2_weighted_bayesian", y3, w,
         dict(loss="MultiClass", leaf_estimation_method="Gradient", leaf_estimation_iterations=2,
              bootstrap_type="Bayesian", bagging_temperature=1.0)),
        ("multiclass_gradient3_l2_class_weights", y3, None,
         dict(loss="MultiClass", score_function="L2", leaf_estimation_method="Gradient",
              leaf_estimation_iterations=3, class_weights=[1.0, 2.0, 0.5])),
        ("onevsall_gradient_default", y3, None, dict(loss="MultiClassOneVsAll", leaf_estimation_method="Gradient")),
        ("onevsall_newton2", y3, None, dict(loss="MultiClassOneVsAll", leaf_estimation_method="Newton",
                                            leaf_estimation_iterations=2)),
        ("multirmse_gradient3", y2, None, dict(loss="MultiRMSE", leaf_estimation_method="Gradient",
                                               leaf_estimation_iterations=3)),
        ("multirmse_newton2", y2, None, dict(loss="MultiRMSE", leaf_estimation_method="Newton",
                                             leaf_estimation_iterations=2)),
        ("logloss_border255", yc, None, dict(loss="Logloss", leaf_estimation_iterations=1, border_count=255)),
    ]):
        kw = dict(sym)
        kw.update(options)
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, yf, sample_weight=wf)
        _gbdt_gaps_parts(parts, name, m, X)
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    # the held-out fit: MultiClass Gradient, the curve, the stop
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        ye = labels_for(Xh, HELDOUT_SEED)[1][:rows]
        y3e = np.digitize(ye, np.quantile(yr, [1.0 / 3.0, 2.0 / 3.0])).astype(np.float32)
        kw = dict(sym, loss="MultiClass", leaf_estimation_method="Gradient", leaf_estimation_iterations=2,
                  n_estimators=30, learning_rate=1.0, od_type="Iter", od_wait=2, use_best_model=True,
                  best_model_min_trees=3)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, y3, eval_set=(Xe, y3e))
        _gbdt_gaps_parts(parts, "multiclass_gradient_eval", ev, X)
        parts["multiclass_gradient_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["multiclass_gradient_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                                ev.best_iteration_], dtype=np.int64))
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-pointwise-multiclass")
def _(ml, X, yc, yr, Xh=None):
    """MultiClass, MultiClassOneVsAll and MultiRMSE on the pointwise
    (doc-parallel) searcher, which both columns refused until lane gbdt-pw-multiclass
    (2026-11-23) because the device searched the tree on the first class's
    gradient alone: the split score now sums every approx dimension's term
    (the dimensions on the searcher's fold axis, one body on both columns).
    MultiClass under Cosine and under L2 at the Bayesian bootstrap;
    MultiClassOneVsAll under Cosine at Bernoulli with score noise (the
    multi-output noise deviation) and at feature_fraction 0.5; MultiClass
    with class weights and Gradient leaves, on four classes at depth 6, on
    two classes (one approx dimension and the pinned class) and over a CTR
    column; MultiRMSE on two target dimensions under Cosine with score noise
    and under L2 with Gradient leaves at the Bayesian bootstrap; and
    MultiClass with an eval set under the Iter detector. Each
    hashes its predictions, digest and learn curve; the held-out fit also its
    test-loss curve and stop. Every fit at rate 0.1 with every work-changing
    option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    X, yc, yr = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    y3 = np.digitize(yr, np.quantile(yr, [1.0 / 3.0, 2.0 / 3.0])).astype(np.float32)
    y4 = np.digitize(yr, np.quantile(yr, [0.25, 0.5, 0.75])).astype(np.float32)
    y2 = np.ascontiguousarray(np.stack([yr, (yc - np.float32(0.5)) * yr], axis=1).astype(np.float32))
    pw = dict(score_function="Cosine", boost_from_average=False, use_pointwise_searcher=True,
              leaf_estimation_method="Newton", leaf_estimation_iterations=1)
    parts, first, deal = {}, None, _Dealer()
    for name, yf, options in deal.units([
        ("multiclass_cosine", y3, dict(loss="MultiClass")),
        ("multiclass_l2_bayesian", y3, dict(loss="MultiClass", score_function="L2", bootstrap_type="Bayesian",
                                            bagging_temperature=1.0)),
        ("onevsall_cosine_bernoulli_noise", y3, dict(loss="MultiClassOneVsAll", bootstrap_type="Bernoulli",
                                                     subsample=0.7, random_strength=1.0)),
        ("onevsall_feature_fraction", y3, dict(loss="MultiClassOneVsAll", feature_fraction=0.5)),
        ("multiclass_gradient2_class_weights", y3, dict(loss="MultiClass", leaf_estimation_method="Gradient",
                                                        leaf_estimation_iterations=2,
                                                        class_weights=[1.0, 2.0, 0.5])),
        ("multiclass_four_depth6", y4, dict(loss="MultiClass", max_depth=6, leaf_estimation_iterations=3)),
        ("multiclass_two_classes", yc, dict(loss="MultiClass")),
        ("multirmse_cosine_noise", y2, dict(loss="MultiRMSE", random_strength=1.0)),
        ("multirmse_l2_gradient2_bayesian", y2, dict(loss="MultiRMSE", score_function="L2",
                                                     leaf_estimation_method="Gradient",
                                                     leaf_estimation_iterations=2,
                                                     bootstrap_type="Bayesian", bagging_temperature=1.0)),
    ]):
        kw = dict(pw)
        kw.update(options)
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, yf)
        _gbdt_gaps_parts(parts, name, m, X)
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    # over one CTR column (40 categories): predictions on the expanded rows
    if deal.take():
        cols, cats = _GBDT_CAT_CTR
        Xc = np.ascontiguousarray(_gbdt_cat_x(X)[:, cols])
        mc = ml.GradientBoosting(**_gbdt_gaps_kw(**dict(pw, loss="MultiClass", cat_features=list(cats)))).fit(Xc, y3)
        _gbdt_gaps_parts(parts, "multiclass_ctr", mc, Xc)
        parts["multiclass_ctr:loss_curve"] = _h(np.asarray(mc.loss_curve_, dtype=np.float64))
    # the held-out fit: the curve and the stop
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        ye = labels_for(Xh, HELDOUT_SEED)[1][:rows]
        y3e = np.digitize(ye, np.quantile(yr, [1.0 / 3.0, 2.0 / 3.0])).astype(np.float32)
        kw = dict(pw, loss="MultiClass", n_estimators=30, learning_rate=1.0, od_type="Iter", od_wait=2,
                  use_best_model=True, best_model_min_trees=3)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(X, y3, eval_set=(Xe, y3e))
        _gbdt_gaps_parts(parts, "multiclass_eval", ev, X)
        parts["multiclass_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["multiclass_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                       ev.best_iteration_], dtype=np.int64))
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-simple-leaves")
def _(ml, X, yc, yr, Xh=None):
    """`leaf_estimation_method='Simple'`, which the CPU column refused by
    name until lane gbdt-cpu-rest-4-simple (2026-11-23): the greedy
    SymmetricTree searcher's own leaves (`need_estimation` False: no
    estimation task, only the learn permutation's cursor moves), on both
    columns through one body (`searcher_leaf_body.searcher_leaf_value`).
    Logloss under Cosine, under L2 weighted at Bernoulli and the unset
    iteration count; RMSE under NewtonCosine at the Bayesian bootstrap with
    score noise and under NewtonL2 without it; Quantile, CrossEntropy under NewtonCosine, weighted MAE;
    greedy QueryRMSE and PairLogit on uneven queries; Logloss over two CTR
    and a one-hot column (four permutations), RMSE with feature
    combinations, Quantile over a CTR column and Logloss over a
    one_hot_features column; and RMSE with an eval set under the Iter
    detector. Each hashes its predictions and digest and learn curve; the
    held-out fit also its test-loss curve and stop. Every fit at rate 0.1
    with every work-changing option set."""
    rows = min(_GBDT_GAPS_ROWS, X.shape[0])
    Xn, ycn, yrn = np.ascontiguousarray(X[:rows]), yc[:rows], yr[:rows]
    w = _hw((rows,), "gbdt-simple-leaves:sample_weight", 0.25, 4.0)
    yce = (np.float32(0.25) + np.float32(0.5) * ycn).astype(np.float32)
    simple = dict(score_function="Cosine", boost_from_average=False, leaf_estimation_method="Simple",
                  leaf_estimation_iterations=1)
    parts, first, deal = {}, None, _Dealer()
    for name, yf, wf, options in deal.units([
        ("logloss_cosine", ycn, None, dict(loss="Logloss")),
        ("logloss_l2_weighted_bernoulli", ycn, w,
         dict(loss="Logloss", score_function="L2", bootstrap_type="Bernoulli", subsample=0.7,
              leaf_estimation_iterations=None)),
        # lane gbdt-units-7: the noise under NewtonCosine (L2 / NewtonL2
        # refuse random_strength > 0 on both columns, the L2 calcer has no
        # noise term), and NewtonL2 at the Bayesian bootstrap without it
        ("rmse_newtoncosine_bayesian_noise", yrn, None,
         dict(loss="RMSE", score_function="NewtonCosine", bootstrap_type="Bayesian", bagging_temperature=1.0,
              random_strength=1.0)),
        ("rmse_newtonl2_bayesian", yrn, None,
         dict(loss="RMSE", score_function="NewtonL2", bootstrap_type="Bayesian", bagging_temperature=1.0)),
        ("quantile_cosine", yrn, None, dict(loss="Quantile")),
        ("crossentropy_newtoncosine", yce, None, dict(loss="CrossEntropy", score_function="NewtonCosine")),
        ("mae_weighted", yrn, w, dict(loss="MAE")),
    ]):
        kw = dict(simple)
        kw.update(options)
        if kw.get("leaf_estimation_iterations", 1) is None:
            del kw["leaf_estimation_iterations"]
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xn, yf, sample_weight=wf)
        _gbdt_gaps_parts(parts, name, m, Xn)
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
        first = first if first is not None else m
    # the greedy ranking losses (YetiRank refuses Simple on both columns:
    # "changing the leaf_estimation_method parameter is prohibited")
    g, rel = _rank_groups(rows), _relevance(yrn)
    for loss in deal.units(("QueryRMSE", "PairLogit")):
        m = ml.GradientBoosting(**_gbdt_gaps_kw(loss=loss, **simple)).fit(Xn, rel, group_id=g)
        _gbdt_gaps_parts(parts, loss.lower() + "_greedy", m, Xn)
        parts[loss.lower() + "_greedy:loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
    # categorical columns: several permutations, feature combinations
    crows = min(_GBDT_CAT_ROWS, X.shape[0])
    Xc = _gbdt_cat_x(X[:crows])
    for name, (cols, cats), yf, options in deal.units([
        ("logloss_ctr_onehot", _GBDT_CAT_ALL, yc[:crows], dict(loss="Logloss", cat_features=None)),
        ("rmse_mcc2", _GBDT_CAT_MCC2, yr[:crows], dict(loss="RMSE", max_ctr_complexity=2, cat_features=None)),
        ("quantile_ctr", _GBDT_CAT_CTR, yr[:crows], dict(loss="Quantile", cat_features=None)),
        ("logloss_one_hot_features", _GBDT_CAT_ONEHOT, yc[:crows], dict(loss="Logloss", one_hot_features=[0])),
    ]):
        kw = dict(simple)
        kw.update(options)
        if "cat_features" in kw:
            kw["cat_features"] = list(cats)
        Xs = np.ascontiguousarray(Xc[:, cols])
        m = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xs, yf)
        parts[name] = _h(m.predict(Xs))
        parts[name + ":digest"] = _h(np.frombuffer(str(m.digest_).encode(), dtype=np.uint8))
        parts[name + ":loss_curve"] = _h(np.asarray(m.loss_curve_, dtype=np.float64))
    # the held-out fit: RMSE, the curve, the stop
    if deal.take():
        Xe = np.ascontiguousarray(Xh[:rows])
        ye = labels_for(Xh, HELDOUT_SEED)[1][:rows]
        kw = dict(simple, loss="RMSE", n_estimators=30, od_type="Iter", od_wait=2, use_best_model=True,
                  best_model_min_trees=3)
        ev = ml.GradientBoosting(**_gbdt_gaps_kw(**kw)).fit(Xn, yrn, eval_set=(Xe, ye))
        _gbdt_gaps_parts(parts, "rmse_eval", ev, Xn)
        parts["rmse_eval:test_loss_curve"] = _h(np.asarray(ev.test_loss_curve_, dtype=np.float64))
        parts["rmse_eval:stop"] = _h(np.asarray([ev.stopped_early_, len(ev.test_loss_curve_),
                                                 ev.best_iteration_], dtype=np.int64))
    return _fit(parts, first, lambda e: (e.predict(Xh),))


def _weighted_score_parts(clf, reg, X, yc, yr, tag):
    """score(X, y, sample_weight) on 1024 rows the fit did not see: hashed
    weights on [0.25, 4), the same weights with every seventh zeroed, unit
    weights, and the unweighted score beside them. Weights come from the
    hashed stream, never from the fixture's own floats."""
    lo, hi = 2000, 3024
    Xs = np.ascontiguousarray(X[lo:hi])
    ycs = np.ascontiguousarray(yc[lo:hi])
    yrs = np.ascontiguousarray(yr[lo:hi])
    w = _hw((hi - lo,), f"{tag}:w", 0.25, 4.0)
    wz = w.copy()
    wz[::7] = np.float32(0.0)
    ones = np.ones(hi - lo, dtype=np.float32)
    parts = {}
    for kind, m, y in (("clf", clf, ycs), ("reg", reg, yrs)):
        parts[f"{kind}_weighted"] = _h(np.float64(m.score(Xs, y, sample_weight=w)))
        parts[f"{kind}_zeroed"] = _h(np.float64(m.score(Xs, y, sample_weight=wz)))
        parts[f"{kind}_unit"] = _h(np.float64(m.score(Xs, y, sample_weight=ones)))
        parts[f"{kind}_unweighted"] = _h(np.float64(m.score(Xs, y)))
    return parts


@lane("gbdt-adapter-score-weighted")
def _(ml, X, yc, yr, Xh=None):
    """GradientBoostingClassifier.score and GradientBoostingRegressor.score
    with sample_weight (lane/cpu-training-small-gaps, 2026-09-15): scikit-
    learn's weighted accuracy and R2 on the pinned-sum path. A lane of its
    own so the adapter lanes' committed hashes do not move; 2000 training
    rows."""
    # lane verify-light-1, 2026-11-28: 3 trees a model (was 20; 22 s a cell on the 0.9.0 Apple record): the lane is
    # the weighted score on the pinned-sum path, which reads predictions, not the ensemble size
    clf = _gbdt(ml.GradientBoostingClassifier, n_estimators=3, max_depth=6).fit(X[:2000], yc[:2000])
    reg = _gbdt(ml.GradientBoostingRegressor, n_estimators=3, max_depth=6).fit(X[:2000], yr[:2000])
    return _fit(_weighted_score_parts(clf, reg, X, yc, yr, "gbdt-adapter-score-weighted"))


@lane("rf-score-weighted")
def _(ml, X, yc, yr, Xh=None):
    """RandomForestClassifier.score and RandomForestRegressor.score with
    sample_weight (lane/cpu-training-small-gaps, 2026-09-15), through the
    forest protocol's score that the Extra Trees share; 2000 training rows."""
    clf = ml.RandomForestClassifier(n_estimators=16, max_depth=8, random_state=7).fit(X[:2000], yc[:2000])
    reg = ml.RandomForestRegressor(n_estimators=16, max_depth=8, random_state=7).fit(X[:2000], yr[:2000])
    return _fit(_weighted_score_parts(clf, reg, X, yc, yr, "rf-score-weighted"))


# -- neural

@lane("mamba2-dtlimit")
@floor(seqlen=(8, "L=8 keeps everything this lane claims live: all three dt_limit changes are DETECTED "
                  "and all 8 sequence positions move the cell (2026-09-16, "
                  "the shrink-blindness audit). Length was never the "
                  "lever on the dead path here, which was the CLAMP: under the old (0.01, 0.1) every dt "
                  "saturated at the upper bound at L=16 as well as at L=8, so dt_bias was read "
                  "one-sidedly and a clamp pinned to a constant read IDENTICAL. Fixed by moving the "
                  "clamp, not the length (2026-09-16, lane/dead-arms)."))
def _(ml, X, yc, yr, Xh=None):
    """The active dt clamp (seam S9); at the default (0, inf) it cannot
    move a bit, which is what the mamba2 lane measures.

    THE CLAMP MUST BITE ON BOTH SIDES AND ALSO NOT BITE (2026-09-16,
    lane/dead-arms). Until today this lane ran `dt_limit=(0.01, 0.1)`, and
    the dt it makes lies in [0.283, 1.110] on `base` (measured off the
    library by bisecting each bound until the cell moves, over all nine
    fixtures). EVERY dt was therefore
    above the upper bound, so S9 returned `hi` for every value and the lane
    read one branch of a three-branch clamp:

      - `dt_bias` shifted by +0.01, +0.1, +0.25, +1, +4, +16 and by -1 left
        the cell UNMOVED at L=8 and at L=16; only -4 and -16 moved it;
      - the LOWER bound was inert: walking `lo` from 0 to 0.0999 with `hi`
        at 0.1 never moved the cell, on any of the nine fixtures;
      - `dt_limit=(0.1, 0.1)`, a clamp that returns a CONSTANT for every
        input, read IDENTICAL to the shipped cell. The lane exists for the
        clamp and could not tell it from a constant.

    (0.5, 0.9) sits inside that dt range, so some values clamp low, some
    clamp high and some pass through untouched. Measured over the nine
    fixtures: the lower bound is live on eight (not `ties`, whose dt starts
    at 0.645), the upper bound on eight (not `negative`, whose dt stops at
    0.589), the constant-clamp probe is DETECTED on nine, and a `dt_bias`
    shift of +/-0.01 is DETECTED on nine. No single pair can do better:
    `ties` starts above where `negative` ends."""
    dm, di, nh = 32, 64, 1
    cd, dip = di + 256, 2 * di + 256 + nh
    w = _block_weights("mamba2", {
        "block_norm.weight": (dm,), "in_proj.weight": (dip, dm), "conv1d.weight": (cd, 1, 4),
        "conv1d.bias": (cd,), "dt_bias": (nh,), "A_log": (nh,), "D": (nh,), "norm.weight": (di,),
        "out_proj.weight": (dm, di)},
        ones=("block_norm.weight", "norm.weight"))
    seqlen = 8                                   # FLOORED, see @floor above
    blk = _built(ml.Mamba2Block(w, dt_limit=(0.5, 0.9)), weights=w)
    parts = _block_fit(blk, _seq(X, 2, seqlen, dm), _seq(X, 2, seqlen, dm, skip=1024), {})
    return _fit(parts, blk, lambda e: (np.asarray(e.forward(_seq(Xh, 2, seqlen, dm))),))


@lane("transformer-window")
def _(ml, X, yc, yr, Xh=None):
    """Sliding-window attention: a different mask, a ring KV cache and a
    shorter key span than the full causal block the transformer lane runs."""
    dm, nh, nkv, hd, it = 32, 2, 1, 16, 64
    w = _block_weights("transformer", {
        "input_layernorm.weight": (dm,), "post_attention_layernorm.weight": (dm,),
        "q_proj.weight": (nh * hd, dm), "k_proj.weight": (nkv * hd, dm), "v_proj.weight": (nkv * hd, dm),
        "o_proj.weight": (dm, nh * hd), "gate_proj.weight": (it, dm), "up_proj.weight": (it, dm),
        "down_proj.weight": (dm, it)},
        # the two layernorms are the same shape; at ones they were bitwise
        # equal and a swap of them was invisible (2026-09-16, lane/dead-arms)
        near_one=("input_layernorm.weight", "post_attention_layernorm.weight"))
    blk = _built(ml.TransformerBlock(w, n_heads=nh, n_kv_heads=nkv, window=8), weights=w)
    parts = _block_fit(blk, _seq(X, 2, 16, dm), _seq(X, 2, 16, dm, skip=1024), dict(max_tokens=32))
    return _fit(parts, blk, lambda e: (np.asarray(_neural_inference(ml, "transformer-window", e).forward(_seq(Xh, 2, 16, dm))),))


@lane("byte-lm-resident")
@floor(steps=(1, "ONE is the weakest floor there is, and this lane is the case where that is the truthful "
                 "number. Its claim is the SESSION, not a shape or a schedule: the resident export must "
                 "equal the stateless path's gradient byte for byte, which `_same_bytes` below asserts at "
                 "whatever step count both run, and its per-tensor `grads` part catches a norm-weight "
                 "exchange on the WRITE side at one step. It is blind to the READ-side exchange by the "
                 "same mechanism byte-lm was (2026-09-16, "
                 "the shrink-blindness audit), and byte-lm, the shipped "
                 "profile of the same trainer, is floored at two steps to carry that class for both."))
def _(ml, X, yc, yr, Xh=None):
    """The device-owned session (resident=True, lean step results), the
    path the byte-lm lane's docstring says is bit-equal to the stateless
    one and measured on one H100 only.

    SHAPE (lane/neural-shape-shrink, 2026-09-16): one block at d_model 16,
    not the shipped two-block d_model-32 profile. THIS LANE'S CLAIM IS THE
    SESSION, not a shape: it asserts the resident export equals the
    stateless path's gradient BYTE FOR BYTE at whatever shape both are
    built at (`_same_bytes` below), so the claim is shape-independent and
    survives the cut. The shipped profile keeps its device column from the
    `byte-lm` lane, which is floored at it on purpose. Depth is the lever
    that removes Metal work here: cost on Metal is per-launch overhead, and
    halving the block count halves the launches (measured 1.380 s -> 0.849 s
    per resident step, and 0.644 s with d_model 16 and intermediate 32)."""
    shape = ml.ByteLanguageModelConfig(n_layers=1, d_model=16, n_heads=2, n_kv=1,
                                       head_dim=8, intermediate=32)
    named, _ = _byte_lm_params(shape)
    m = ml.SmallByteLanguageModelTrainer(named, data_schedule={"dataset": "identity_break", "order": "sequential"},
                                         shape=shape, resident=True, step_result="lean")
    steps = 1                                    # FLOORED, see @floor above
    ids = _ids(X, steps * shape.batch, shape.length + 1)
    losses = [np.float64(m.train_step(ids[2 * k:2 * k + 2])["loss"]) for k in range(steps)]
    # The exported gradient of the last step, flat and per tensor. Hash the
    # ARRAYS: `export_gradients()` returns a dict holding a nested dict, and
    # `np.asarray` of a dict is a zero-dimensional object array whose bytes
    # are the dict's address, which read MOVED on every fixture on the H100
    # and the MI300X on 2026-09-14 (the 118-lane record) and on this Mac,
    # with loss, params and logits equal to the byte-lm lane bit for bit.
    # That was this lane's hashing, not the session (fixed the same day).
    grads = m.export_gradients()
    flat = np.asarray(grads["flat_gradients"])
    named = {k: np.asarray(v) for k, v in grads["gradients"].items()}
    # Gate G1 of the device-owned step design (RUN OWED on the H100 since
    # 2026-09-11):
    # the resident export equals the stateless path's returned gradient for
    # the same three steps; a byte between them reads REFUSED with the pair
    # named, never a quiet hash.
    s = ml.SmallByteLanguageModelTrainer(_byte_lm_params(shape)[0],
                                         data_schedule={"dataset": "identity_break", "order": "sequential"},
                                         shape=shape, step_result="full")
    for k in range(steps):
        stateless = s.train_step(ids[2 * k:2 * k + 2])
    _same_bytes("resident export_gradients()['flat_gradients']", flat,
                "stateless train_step()['flat_gradients']", np.asarray(stateless["flat_gradients"]))
    state = m.export_state()
    return _fit(dict(loss=_h(np.asarray(losses)), params=_h(np.asarray(state["parameters"])),
                     moments=_h(np.asarray(state["m"]), np.asarray(state["v"])),
                     grads=_h(flat, *[named[k] for k in sorted(named)]),
                     logits=_h(np.asarray(m.logits(ids[:2, :-1])))),
                m, lambda e: (np.asarray(e.logits(_ids(Xh, shape.batch, shape.length))),))


@lane("byte-lm-host-infer-threaded")
def _(ml, X, yc, yr, Xh=None):
    """LanguageModelInference on its SHIPPED DEFAULT arm, threaded=True, a
    different host kernel (SIMD, a split fold) from the reference arm the
    byte-lm-host-infer lane pins. Two threads, the smallest split, so the
    fold's combine is exercised on every box the same way."""
    shape = ml.ByteLanguageModelConfig()
    _, flat = _byte_lm_params(shape)
    m = _built(ml.LanguageModelInference(flat, shape=shape, threaded=True, threads=2),
               parameters=flat, threaded=True, threads=2)
    ids = _ids(X, shape.batch, shape.length + 1)
    return _fit(dict(loss_bits=_h(np.uint32(m.loss_bits(ids))), logits=_h(np.asarray(m.logits(ids[:, :-1]))),
                     next=_h(np.asarray(m.next_bytes(ids[:, :-1])))),
                m, lambda e: (np.asarray(e.logits(_ids(Xh, shape.batch, shape.length))),))


def _optim_tensors(lane):
    """Three float32 parameter tensors and two gradient lists from the
    hashed stream, for the bare optimizer lanes."""
    shapes = ((16, 8), (16,), (3, 16))
    params = [_hw(s, f"{lane}:p{k}", -0.5, 0.5) for k, s in enumerate(shapes)]
    grads = [[_hw(s, f"{lane}:g{j}{k}", -1.0, 1.0) for k, s in enumerate(shapes)] for j in range(2)]
    return params, grads


@lane("optim-sgd")
def _(ml, X, yc, yr, Xh=None):
    """SGD with momentum, Nesterov, coupled weight decay, a clip on the
    step and a constant schedule with warmup; and a second optimizer with
    dampening. No lane above constructs SGD."""
    T = ml.training
    p1, g1 = _optim_tensors("sgd-nesterov")
    o1 = T.SGD(p1, lr=1e-2, momentum=0.9, dampening=0.0, nesterov=True, weight_decay=0.01,
               lr_schedule=T.ConstantLR(1e-2, warmup_steps=2))
    n1 = [np.float64(o1.step(g, max_norm=1.0)) for g in g1]
    p2, g2 = _optim_tensors("sgd-dampening")
    o2 = T.SGD(p2, lr=1e-2, momentum=0.9, dampening=0.5, nesterov=False)
    n2 = [np.float64(o2.step(g)) for g in g2]
    return _fit(dict(nesterov=_h(*p1), nesterov_norms=_h(np.asarray(n1)),
                     dampening=_h(*p2), dampening_norms=_h(np.asarray(n2))))


@lane("optim-adam-clip")
def _(ml, X, yc, yr, Xh=None):
    """Adam (coupled decay) under a warmup-linear schedule, AdamW at zero
    decay through the two-microbatch accumulated step, and a bare
    clip_grad_norm_ whose pre-clip norm and scaled gradients are hashed."""
    T = ml.training
    p1, g1 = _optim_tensors("adam")
    o1 = T.Adam(p1, lr=1e-3, weight_decay=0.01,
                lr_schedule=T.WarmupLinearLR(1e-3, warmup_steps=2, total_steps=8, min_lr=0.0))
    n1 = [np.float64(o1.step(g, max_norm=1.0)) for g in g1]
    p2, g2 = _optim_tensors("adamw0")
    o2 = T.AdamW(p2, lr=1e-3, weight_decay=0.0, accumulation_steps=2)
    n2 = np.float64(o2.step_accumulated(g2, 256))     # T = 256 at A = 2 is a split clause 9.2 admits
    p3, g3 = _optim_tensors("clip")
    total = np.float64(T.clip_grad_norm_(g3[0], 1.0))
    return _fit(dict(adam=_h(*p1), adam_norms=_h(np.asarray(n1)), adamw0=_h(*p2), adamw0_norm=_h(n2),
                     clip_norm=_h(total), clipped=_h(*g3[0])))


@lane("optim-maximize")
def _(ml, X, yc, yr, Xh=None):
    """maximize=True (2026-09-27, lane/neural option parity; DEVIATION 6200):
    SGD with momentum, Nesterov and coupled decay under the clip, Adam with
    coupled decay under the clip, AdamW with decoupled decay, two steps each.
    torch negates the gradient at the top of the step, so every step here
    reads the SIGN-FLIPPED gradient (training/maximize.mojo). The seam is the
    sign of a zero: every gradient carries planted +0.0 and -0.0 cells and
    every parameter a planted -0.0, where `-g` and `0.0 - g` part ways (SGD's
    first step copies the gradient into the momentum buffer, which is
    hashed). The clipped gradients the caller gets back are hashed too."""
    T = ml.training

    def planted(lane):
        ps, gs = _optim_tensors(lane)
        for p in ps:
            p.reshape(-1)[0] = np.float32(-0.0)
        for step in gs:                  # gs is one list of tensors per step
            for g in step:
                g.reshape(-1)[0] = np.float32(0.0)
                g.reshape(-1)[1] = np.float32(-0.0)
        return ps, gs

    p1, g1 = planted("max-sgd")
    o1 = T.SGD(p1, lr=1e-2, momentum=0.9, nesterov=True, weight_decay=0.01, maximize=True)
    n1 = [np.float64(o1.step(g, max_norm=1.0)) for g in g1]
    p2, g2 = planted("max-adam")
    o2 = T.Adam(p2, lr=1e-3, weight_decay=0.01, maximize=True)
    n2 = [np.float64(o2.step(g, max_norm=1.0)) for g in g2]
    p3, g3 = planted("max-adamw")
    o3 = T.AdamW(p3, lr=1e-3, weight_decay=0.01, maximize=True)
    for g in g3:
        o3.step(g)
    return _fit(dict(sgd=_h(*p1), sgd_buf=_h(np.asarray(o1.exp_avg)), sgd_norms=_h(np.asarray(n1)),
                     sgd_clipped=_h(*g1[-1]),
                     adam=_h(*p2), adam_moments=_h(np.asarray(o2.exp_avg), np.asarray(o2.exp_avg_sq)),
                     adam_norms=_h(np.asarray(n2)), adamw=_h(*p3),
                     adamw_moments=_h(np.asarray(o3.exp_avg), np.asarray(o3.exp_avg_sq))))


@lane("cross-entropy-arms")
def _(ml, X, yc, yr, Xh=None):
    """reduction='none', 'sum' with an explicit divisor, label smoothing
    above zero (a different kernel by the loss contract), and an
    ignore_index that masks rows. Logits from the hashed stream, targets
    from the fixture bytes."""
    T = ml.training
    logits = _hw((64, 16), "ce:logits", -2.0, 2.0)
    t = (_ids(X, 1, 64).reshape(64) % 16).astype(np.int32)
    tm = t.copy(); tm[::4] = 0
    none = T.cross_entropy(logits, t, reduction="none")
    ssum = T.cross_entropy(logits, t, reduction="sum", num_items=17)
    smooth, dsmooth = T.cross_entropy(logits, t, label_smoothing=0.1, return_grad=True)
    masked, dmasked = T.cross_entropy(logits, tm, ignore_index=0, return_grad=True)
    return _fit(dict(none=_h(np.asarray(none)), sum=_h(np.float64(ssum)),
                     smooth=_h(np.float64(smooth)), dsmooth=_h(np.asarray(dsmooth)),
                     masked=_h(np.float64(masked)), dmasked=_h(np.asarray(dmasked))))


# -- classical

@lane("kmeans-random")
@floor(rows=(8192, "8192 is the smallest fit that keeps the GPU centroid update on the privatized "
                   "accumulators: the per-cluster weight sum takes that arm only at n_samples >= "
                   "PRIVATE_MIN_WORK = 8192 (cluster/checks/reduce_by_key.mojo:102, :511). Chosen by "
                   "reading that guard on 2026-11-05 (lane/slow-verification-lanes), not by a sweep."))
def _(ml, X, yc, yr, Xh=None):
    # 8192 rows, not 20000 (2026-11-05, lane/slow-verification-lanes): the
    # random init, the three restarts and both accumulation arms are the
    # same; the host oracle's cost is linear in rows, so the CPU column
    # drops about 2.4x. predict(X) in the probe is held to labels_ on the
    # same 8192 rows.
    rows = 8192                                  # FLOORED, see @floor above
    m = ml.KMeans(n_clusters=8, init="random", n_init=3, random_state=3).fit(X[:rows])
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_)), m, _km_probe(X[:rows], Xh))


@lane("kmeans-array")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KMeans(n_clusters=8, init="array", init_centroids=np.ascontiguousarray(X[:8]), random_state=3).fit(X)
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_)), m, _km_probe(X, Xh))


@lane("kmeans-weighted")
def _(ml, X, yc, yr, Xh=None):
    w = _hw((X.shape[0],), "kmeans:sample_weight", 0.5, 1.5)
    m = ml.KMeans(n_clusters=8, random_state=3).fit(X, sample_weight=w)
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_)), m, _km_probe(X, Xh))


@lane("dbscan-brute-l1")
def _(ml, X, yc, yr, Xh=None):
    m = ml.DBSCAN(eps=0.9, min_samples=5, metric="manhattan", algorithm="brute",
                  prediction_data=True).fit(X[:6000, :4])
    return _fit(dict(labels=_h(m.labels_)), m, lambda e: (e.predict(Xh[:256, :4]),))


@lane("dbscan-weighted")
@floor(rows=(2000, "2000 rows keeps one adjacency batch on every device (dbscan/impl/dbscan.mojo:159, the "
                   "budget gives far more rows than this), and at eps=0.9 in four columns the weighted "
                   "fit still has core, border and noise points. Chosen 2026-11-05 on "
                   "lane/slow-verification-lanes from that reading; not measured below."))
def _(ml, X, yc, yr, Xh=None):
    # 2000 rows, not 6000 (2026-11-05, lane/slow-verification-lanes): the
    # brute adjacency is quadratic in rows, which was 1.1 s a cell on the M4.
    # The weights are a fresh _hw draw of length rows (the stream is keyed on
    # the length, so they are not the old 6000's prefix).
    rows = 2000                                  # FLOORED, see @floor above
    w = _hw((rows,), "dbscan:sample_weight", 0.5, 1.5)
    m = ml.DBSCAN(eps=0.9, min_samples=5, prediction_data=True).fit(X[:rows, :4], sample_weight=w)
    return _fit(dict(labels=_h(m.labels_)), m, lambda e: (e.predict(Xh[:256, :4]),))


def _kde_lane(kernel, metric):
    # cosine distance is undefined at the origin and the estimator refuses
    # an all-zero row by name (DEVIATION 553); `ties` has one in four
    # columns, so the cosine lane shifts its rows by a constant, which
    # moves every row off the origin and leaves the pathology (ties) intact
    shift = np.float32(8.0) if metric == "cosine" else np.float32(0.0)

    def body(ml, X, yc, yr, Xh=None):
        m = ml.KernelDensity(bandwidth=0.7, kernel=kernel, metric=metric).fit(X[:4096, :4] + shift)
        return _fit(dict(scores=_h(m.score_samples(X[4096:4352, :4] + shift))), m,
                    lambda e: (e.score_samples(Xh[:256, :4] + shift),))
    body.__doc__ = f"KernelDensity kernel={kernel!r} metric={metric!r}: leaving the gaussian-euclidean pair leaves the fused kernel."
    return body


# five kernels crossed with five metrics, one pair per lane; every kernel
# and every metric other than the kde lane's gaussian-euclidean appears once
for _kernel, _metric in (("tophat", "sqeuclidean"), ("epanechnikov", "l1"), ("exponential", "chebyshev"),
                         ("linear", "cosine"), ("cosine", "minkowski")):
    lane(f"kde-{_kernel}-{_metric}")(_kde_lane(_kernel, _metric))


@lane("kde-weighted")
def _(ml, X, yc, yr, Xh=None):
    w = _hw((4096,), "kde:sample_weight", 0.5, 1.5)
    m = ml.KernelDensity(bandwidth=0.7).fit(X[:4096, :4], sample_weight=w)
    return _fit(dict(scores=_h(m.score_samples(X[4096:4352, :4]))), m, lambda e: (e.score_samples(Xh[:256, :4]),))


@lane("pca-full-whiten")
def _(ml, X, yc, yr, Xh=None):
    """The dense SVD fit (svd_solver='full'), a different algorithm from
    the covariance eigensolve, with the whitened transform."""
    m = ml.PCA(n_components=4, whiten=True, svd_solver="full").fit(X)
    return _fit(dict(components=_h(m.components_), variance=_h(m.explained_variance_), transform=_h(m.transform(X[:256]))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("ols-no-intercept")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LinearRegression(fit_intercept=False).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("ols-weighted")
def _(ml, X, yc, yr, Xh=None):
    w = _hw((X.shape[0],), "ols:sample_weight", 0.5, 1.5)
    m = ml.LinearRegression().fit(X, yr, sample_weight=w)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("ridge-no-intercept")
def _(ml, X, yc, yr, Xh=None):
    m = ml.Ridge(alpha=1.0, fit_intercept=False).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("logistic-l1")
def _(ml, X, yc, yr, Xh=None):
    """An L1 penalty selects OWL-QN, a different solver from L-BFGS."""
    m = ml.LogisticRegression(penalty="l1", C=1.0, max_iter=50).fit(X, yc)
    return _fit(dict(coef=_h(m.coef_), proba=_h(m.predict_proba(X[:256]))), m, lambda e: (e.predict_proba(Xh[:256]),))


@lane("logistic-multiclass")
def _(ml, X, yc, yr, Xh=None):
    """More than two classes route through the softmax loss (the
    logistic-multiclass lane). Three classes from the fixture's own labels: the binary
    rule plus one for rows whose column 5 is above its median. Column 5 is
    one no fixture perturbs (denormal rewrites 0-2, dupes 14-15, the labels
    read 3-4), and the median split keeps all three classes present on
    every fixture (a sign split leaves `negative` with two)."""
    y3 = (yc + (X[:, 5] > np.median(X[:, 5]))).astype(np.int32)
    m = ml.LogisticRegression(max_iter=50).fit(X, y3)
    return _fit(dict(coef=_h(m.coef_), proba=_h(m.predict_proba(X[:256]))), m,
                lambda e: (e.predict_proba(Xh[:256]), e.predict(Xh[:256])))


@lane("logistic-elasticnet")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LogisticRegression(penalty="elasticnet", l1_ratio=0.5, max_iter=50).fit(X, yc)
    return _fit(dict(coef=_h(m.coef_), proba=_h(m.predict_proba(X[:256]))), m, lambda e: (e.predict_proba(Xh[:256]),))


@lane("logistic-unpenalized-no-intercept")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LogisticRegression(penalty=None, fit_intercept=False, max_iter=50).fit(X, yc)
    return _fit(dict(coef=_h(m.coef_), proba=_h(m.predict_proba(X[:256]))), m, lambda e: (e.predict_proba(Xh[:256]),))


# lane/expose-qn-objectives (2026-09-20): the six one-target quasi-Newton
# objectives, one lane each. The two classifiers and the two qn lanes take
# L-BFGS (an l2 penalty); the two SVR lanes keep the reference's default l1
# penalty, which is OWL-QN.

@lane("linear-svc")
def _(ml, X, yc, yr, Xh=None):
    m = ml.svm.LinearSVC(loss="hinge", C=1.0, max_iter=50).fit(X, yc)
    return _fit(dict(coef=_h(m.coef_), intercept=_h(m.intercept_), decision=_h(m.decision_function(X[:256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("linear-svc-squared-hinge")
def _(ml, X, yc, yr, Xh=None):
    m = ml.svm.LinearSVC(loss="squared_hinge", C=1.0, max_iter=50).fit(X, yc)
    return _fit(dict(coef=_h(m.coef_), intercept=_h(m.intercept_), decision=_h(m.decision_function(X[:256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("linear-svr")
def _(ml, X, yc, yr, Xh=None):
    m = ml.svm.LinearSVR(loss="epsilon_insensitive", C=1.0, epsilon=0.1, max_iter=50).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("linear-svr-squared")
def _(ml, X, yc, yr, Xh=None):
    m = ml.svm.LinearSVR(loss="squared_epsilon_insensitive", C=1.0, epsilon=0.1, max_iter=50).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("qn-squared")
def _(ml, X, yc, yr, Xh=None):
    m = ml.QNRegressor(loss="squared_error", l2_strength=1.0, max_iter=50).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("qn-absolute")
def _(ml, X, yc, yr, Xh=None):
    m = ml.QNRegressor(loss="absolute_error", l2_strength=1.0, max_iter=50).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("elasticnet-l2end-no-intercept")
def _(ml, X, yc, yr, Xh=None):
    """l1_ratio=0 is the end where the soft threshold never fires; no
    intercept skips the pre and post processing passes."""
    m = ml.ElasticNet(alpha=0.01, l1_ratio=0.0, fit_intercept=False, max_iter=200).fit(X, yr)
    return _fit(dict(coef=_h(m.coef_), predict=_h(m.predict(X[:256]))), m, lambda e: (e.predict(Xh[:256]),))


@lane("svc-linear")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SVC(C=1.0, kernel="linear", max_iter=200).fit(X[:2000], yc[:2000])
    return _fit(dict(decision=_h(m.decision_function(X[2000:2256])), predict=_h(m.predict(X[2000:2256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("svc-poly")
def _(ml, X, yc, yr, Xh=None):
    """SVC(kernel='poly') (lane/cpu-training-small-gaps, 2026-09-15): the
    identical linear Gram, then kernel_methods' polynomial epilogue (one fused
    multiply-add, an ascending repeated product; DEVIATION 1663) at degree 3,
    gamma 0.1 and coef0 1.0. Sized like the svc lane."""
    m = ml.SVC(C=1.0, kernel="poly", degree=3, gamma=0.1, coef0=1.0, max_iter=200).fit(X[:2000], yc[:2000])
    return _fit(dict(decision=_h(m.decision_function(X[2000:2256])), predict=_h(m.predict(X[2000:2256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("svr-linear")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SVR(C=1.0, kernel="linear", epsilon=0.1, max_iter=200).fit(X[:2000], yr[:2000])
    return _fit(dict(predict=_h(m.predict(X[2000:2256]))), m, lambda e: (e.predict(Xh[:256]),))


def _knn_lane(**kw):
    def body(ml, X, yc, yr, Xh=None):
        m = ml.NearestNeighbors(n_neighbors=8, **kw).fit(X[:4096])
        d, i = m.kneighbors(X[4096:4160])
        return _fit(dict(dist=_h(d), idx=_h(i)), m, lambda e: e.kneighbors(Xh[:64]))
    body.__doc__ = f"NearestNeighbors {kw}: a different distance op, or (rbc) a different search entry."
    return body


for _name, _kw in (("sqeuclidean", dict(metric="sqeuclidean")), ("manhattan", dict(metric="manhattan")),
                   ("chebyshev", dict(metric="chebyshev")), ("cosine", dict(metric="cosine")),
                   ("minkowski-p3", dict(metric="minkowski", p=3)), ("rbc", dict(algorithm="rbc"))):
    lane(f"knn-{_name}")(_knn_lane(**_kw))


@lane("knn-clf-distance")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KNeighborsClassifier(n_neighbors=8, weights="distance").fit(X[:4096], yc[:4096])
    return _fit(dict(predict=_h(m.predict(X[4096:4160])), proba=_h(m.predict_proba(X[4096:4160]))),
                m, lambda e: (e.predict(Xh[:64]), e.predict_proba(Xh[:64])))


@lane("knn-reg-distance")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KNeighborsRegressor(n_neighbors=8, weights="distance").fit(X[:4096], yr[:4096])
    return _fit(dict(predict=_h(m.predict(X[4096:4160]))), m, lambda e: (e.predict(Xh[:64]),))


def _radius_lane(**kw):
    def body(ml, X, yc, yr, Xh=None):
        index, q = X[:4096], X[4096:4160]
        r = _radius_for(index, q, kw["metric"] if kw["metric"] in ("manhattan", "chebyshev") else "euclidean")
        m = ml.RadiusNeighbors(radius=r, **kw).fit(index)
        lens, dd, ii = _ragged(m.radius_neighbors(q, sort_results=True))
        return _fit(dict(radius=_h(np.float32(r)), counts=_h(lens), dist=_h(dd), idx=_h(ii)),
                    m, lambda e: _ragged(e.radius_neighbors(Xh[:64], sort_results=True)))
    body.__doc__ = f"RadiusNeighbors {kw}: the ball-cover L1, Linf and Lp arms; the radius is _radius_for's, scaled to the fixture."
    return body


for _name, _kw in (("manhattan", dict(metric="manhattan")), ("chebyshev", dict(metric="chebyshev")),
                   ("minkowski-p3", dict(metric="minkowski", p=3))):
    lane(f"radius-{_name}")(_radius_lane(**_kw))


@lane("standard-scaler-no-mean")
def _(ml, X, yc, yr, Xh=None):
    m = ml.StandardScaler(with_mean=False).fit(X)
    t = m.transform(X[:256])
    return _fit(dict(var=_h(m.var_), scale=_h(m.scale_), transform=_h(t), inverse=_h(m.inverse_transform(t))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("standard-scaler-no-std")
def _(ml, X, yc, yr, Xh=None):
    m = ml.StandardScaler(with_std=False).fit(X)
    t = m.transform(X[:256])
    return _fit(dict(mean=_h(m.mean_), transform=_h(t), inverse=_h(m.inverse_transform(t))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("minmax-scaler-clip")
def _(ml, X, yc, yr, Xh=None):
    """A non-default range and the clamp, which only clip=True runs; the
    held-out rows reach outside the fitted range, so the clamp fires."""
    m = ml.MinMaxScaler(feature_range=(-1.0, 1.0), clip=True).fit(X[:4096])
    t = m.transform(X[4096:4352])
    return _fit(dict(scale=_h(m.scale_), min=_h(m.min_), transform=_h(t), inverse=_h(m.inverse_transform(t))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("spectral-precomputed")
def _(ml, X, yc, yr, Xh=None):
    """The precomputed affinity entry, a different binding from the
    nearest-neighbors graph; the affinity is _affinity's, host-derived in
    fixed order so the input is the same bytes on every box."""
    A = _affinity(X[:1000, :4])
    m = ml.SpectralClustering(n_clusters=4, affinity="precomputed", random_state=3,
                              prediction_data=True).fit(A)
    # infer (lane/spectral-predict, 2026-09-15, DEVIATION 2860): predict on
    # the affinity of 256 held-out rows to the 1000 training rows, under
    # _affinity's rule with the training matrix's threshold. The batch part
    # reads the same matrix from the estimator.
    Ah = _cross_affinity(Xh[:256, :4], X[:1000, :4])
    m._identity_heldout_affinity = Ah
    return _fit(dict(affinity=_h(A), labels=_h(m.labels_)), m, lambda e: (e.predict(Ah),))


@lane("spectral-embedding")
def _(ml, X, yc, yr, Xh=None):
    """SpectralEmbedding (lane/expose-spectral-embedding, 2026-09-20), its two
    bindings and the two switches the class fixes: the k-NN graph arm on the
    spectral lane's rows, the precomputed arm on the spectral-precomputed
    lane's affinity, and spectral_embedding with the unnormalized Laplacian
    and the trivial eigenvector kept. No out-of-sample method exists."""
    P = np.ascontiguousarray(X[:512, :4])
    m = ml.SpectralEmbedding(n_components=3, n_neighbors=10, random_state=3).fit(P)
    A = _affinity(X[:1000, :4])
    pre = ml.SpectralEmbedding(n_components=3, affinity="precomputed", random_state=3).fit(A)
    raw = ml.manifold.spectral_embedding(P, n_components=3, n_neighbors=10, random_state=3,
                                         norm_laplacian=False, drop_first=False)
    return _fit(dict(embedding=_h(m.embedding_), affinity=_h(A), precomputed=_h(pre.embedding_),
                     unnormalized=_h(raw)), m, "n/a:transductive")


@lane("holtwinters-multiplicative")
def _(ml, X, yc, yr, Xh=None):
    """The multiplicative decomposition: divide where additive subtracts,
    throughout the fit and the forecast."""
    series = (np.cumsum(X[:512, 0]) + 50.0).astype(np.float32)
    series = series - series.min() + 1.0
    m = ml.ExponentialSmoothing(series, seasonal="multiplicative", seasonal_periods=12).fit()
    return _fit(dict(forecast=_h(m.forecast(24))), m,
                lambda e: _same_bytes("forecast(h)", e.forecast(FORECAST_HORIZON),
                                      "forecast(h, index=0)", e.forecast(FORECAST_HORIZON, index=0)))


@lane("kpss")
def _(ml, X, yc, yr, Xh=None):
    """kpss_test, which had no lane: the undifferenced series and a
    seasonally differenced one with the statistic returned."""
    series = np.ascontiguousarray(X[:512, :4])      # (n_obs, n_series), a series per column
    flat = ml.kpss_test(series, d=0)
    diffed, stat = ml.kpss_test(series, d=1, D=1, s=12, return_statistic=True)
    return _fit(dict(flags=_h(np.asarray(flat)), diffed=_h(np.asarray(diffed)), stat=_h(np.asarray(stat))))


def _select_d_series(values):
    series = np.array(values, dtype=np.float32, order="C", copy=True)
    # Mixed stationary, integrated and twice-integrated series exercise
    # first-round success, a later success and the d_max fallback.
    series[:, 1] = np.cumsum(series[:, 1], dtype=np.float32)
    series[:, 2] = np.cumsum(np.cumsum(series[:, 2], dtype=np.float32), dtype=np.float32)
    return series


@lane("select-d")
def _(ml, X, yc, yr, Xh=None):
    """Public differencing-order selection, including caller-supplied seasonal D.

    This chooses ordinary d, not automatic seasonal D (which is not exposed).
    Hash the per-series results with both seasonal and nonseasonal inputs.
    """
    series = _select_d_series(X[:512, :4])
    return _fit({f"D{D}": _h(np.asarray(ml.select_d(series, D=D, s=12 if D else 0,
                                                   d_max=2-D))) for D in (0, 1)})


@lane("arima-011")
def _(ml, X, yc, yr, Xh=None):
    """Differencing and a moving-average term, and no intercept (trend
    None on a differenced series is k=0)."""
    series = np.ascontiguousarray(X[:512, :4].T)
    m = ml.ARIMA(order=(0, 1, 1)).fit(series)
    return _fit(dict(ma=_h(m.ma_), sigma2=_h(m.sigma2_), forecast=_h(m.forecast(24))),
                m, lambda e: _same_bytes("forecast(h)", e.forecast(FORECAST_HORIZON),
                                         "predict(n_obs, n_obs + h)",
                                         e.predict(e.n_obs_, e.n_obs_ + FORECAST_HORIZON)))


@lane("arima-seasonal-c")
@floor(observations=(128, "128 observations are 32 periods of the seasonal 4, ample for the seasonal AR start "
                          "and the rd = 5 Kalman recursion this lane hashes; the identical-mode filter walks "
                          "every step on one thread per series, so its cost is linear in them. Chosen "
                          "2026-11-05 on lane/slow-verification-lanes; nothing below 128 measured."))
def _(ml, X, yc, yr, Xh=None):
    """A seasonal AR block (period 4, so rd = 5 stays inside the
    implemented Kalman kernel; period 12 is refused by name at rd = 13)
    and an explicit intercept."""
    # 128 observations, not 512 (2026-11-05, lane/slow-verification-lanes).
    # The steady-state chunked scan (arima/impl/fast_kalman_scan.mojo) is
    # FAST only; identical runs the serial per-series loop at any length.
    observations = 128                           # FLOORED, see @floor above
    series = np.ascontiguousarray(X[:observations, :4].T)
    m = ml.ARIMA(order=(1, 0, 0), seasonal_order=(1, 0, 0, 4), trend="c").fit(series)
    return _fit(dict(ar=_h(m.ar_), sar=_h(m.sar_), mu=_h(m.mu_), sigma2=_h(m.sigma2_), forecast=_h(m.forecast(24))),
                m, lambda e: _same_bytes("forecast(h)", e.forecast(FORECAST_HORIZON),
                                         "predict(n_obs, n_obs + h)",
                                         e.predict(e.n_obs_, e.n_obs_ + FORECAST_HORIZON)))


#: The exogenous regressor columns of series `b` in the arima-exog lanes:
#: two fixture columns per series, `4 + 2b` and `5 + 2b` (columns 4 to 11,
#: which no fixture perturbs: denormal rewrites 0 to 2, dupes the last two).
_ARIMA_EXOG_PER_SERIES = 2


def _arima_exog_block(X, rows):
    """`(4, rows, 2)` float32: the regressors of the four series over the
    first `rows` rows of `X`, series major then time then regressor, which is
    `ARIMA`'s exog layout (DEVIATION 996)."""
    k = _ARIMA_EXOG_PER_SERIES
    return np.ascontiguousarray(
        np.stack([X[:rows, 4 + k * b: 4 + k * b + k] for b in range(4)]).astype(np.float32))


def _arima_exog_inputs(X):
    """The arima-exog lanes' training inputs: the arima lane's four series of
    512 observations, their regressors over the same 512 rows, and the
    regressors' next 24 rows (X[512:536]) for the train column's forecast(24),
    so no train cell reads the held-out draw."""
    series = np.ascontiguousarray(X[:512, :4].T)
    exog = _arima_exog_block(X, 512)
    fut24 = _arima_exog_block(X[512:], 24)
    return series, exog, fut24


def _arima_exog_probe(e, Xh):
    """The infer probe: FORECAST_HORIZON steps with the regressors' future
    values from the held-out rows, through `forecast(h, exog)` and
    `predict(n_obs, n_obs + h, exog)`, held to the same bytes."""
    F = _arima_exog_block(Xh, FORECAST_HORIZON)
    return _same_bytes("forecast(h, exog)", e.forecast(FORECAST_HORIZON, exog=F),
                       "predict(n_obs, n_obs + h, exog)",
                       e.predict(e.n_obs_, e.n_obs_ + FORECAST_HORIZON, exog=F))


@lane("arima-exog")
def _(ml, X, yc, yr, Xh=None):
    """Regression with ARIMA(1, 0, 0) errors and an intercept (lane/arima-exog,
    2026-09-15): two regressors per series, beta estimated by least squares
    before the ARMA start and then jointly with it by the L-BFGS, and added
    to every prediction as the observation intercept."""
    series, exog, fut24 = _arima_exog_inputs(X)
    m = ml.ARIMA(order=(1, 0, 0), trend="c").fit(series, exog)
    return _fit(dict(beta=_h(m.beta_), ar=_h(m.ar_), mu=_h(m.mu_), sigma2=_h(m.sigma2_),
                     forecast=_h(m.forecast(24, exog=fut24))),
                m, lambda e: _arima_exog_probe(e, Xh))


@lane("arima-exog-seasonal")
@floor(observations=(128, "128 observations keep 32 periods of the seasonal 4 and 127 differenced steps for "
                          "the least-squares beta start, the regressors' differencing and the rd = 6 Kalman "
                          "walk, whose identical-mode cost is linear in steps (19.5 s on the MI300X at 512). "
                          "Set 2026-11-05 on lane/slow-verification-lanes; nothing below 128 measured."))
def _(ml, X, yc, yr, Xh=None):
    """Differenced, seasonal, with two regressors (lane/arima-exog,
    2026-09-15): ARIMA(1, 1, 0)(1, 0, 0)_4, so the regressors are differenced
    beside y, their future values are differenced against their past
    (prepare_future_data) and the forecast is undifferenced after the
    observation intercept; rd = 6, r = 5, the implemented Kalman arms."""
    # 128 observations, not the arima-exog lane's 512 (2026-11-05,
    # lane/slow-verification-lanes): the same layout as _arima_exog_inputs,
    # built here so arima-exog keeps its inputs. The forecast regressors are
    # the 24 rows after the training ones, so no train cell reads Xh.
    observations = 128                           # FLOORED, see @floor above
    series = np.ascontiguousarray(X[:observations, :4].T)
    exog = _arima_exog_block(X[:observations], observations)
    fut24 = _arima_exog_block(X[observations:], 24)
    m = ml.ARIMA(order=(1, 1, 0), seasonal_order=(1, 0, 0, 4)).fit(series, exog)
    return _fit(dict(beta=_h(m.beta_), ar=_h(m.ar_), sar=_h(m.sar_), sigma2=_h(m.sigma2_),
                     forecast=_h(m.forecast(24, exog=fut24))),
                m, lambda e: _arima_exog_probe(e, Xh))


def _gp_lane(nu, length_scale):
    def body(ml, X, yc, yr, Xh=None):
        k = ml.ConstantKernel(1.0) * ml.Matern(length_scale, nu=nu) + ml.WhiteKernel(0.1)
        m = ml.GaussianProcessRegressor(kernel=k).fit(X[:256, :4], yr[:256])
        mean, std = m.predict(X[256:320, :4], return_std=True)
        return _fit(dict(alpha=_h(m.alpha_), L=_h(m.L_), lml=_h(np.float64(m.log_marginal_likelihood_value_)),
                         mean=_h(mean), std=_h(std)),
                    m, lambda e: e.predict(Xh[:64, :4], return_std=True))
    body.__doc__ = f"Matern nu={nu} length_scale={length_scale}: a kernel node kind the gp lane never launches; the vector length scale is the ARD divide loop."
    return body


@lane("gp-normalize-y")
def _(ml, X, yc, yr, Xh=None):
    """GaussianProcessRegressor(normalize_y=True) (lane/cpu-training-small-gaps,
    2026-09-15): the gp lane's kernel and slices with y centered and scaled by
    StandardScaler's pinned folds before the fit, and the predictive mean and
    std scaled back on the host. The target is shifted by 50 so the mean is
    not near zero."""
    k = ml.ConstantKernel(1.0) * ml.RBF(1.0) + ml.WhiteKernel(0.1)
    y = np.ascontiguousarray(yr[:256] + np.float32(50.0)).astype(np.float32)
    m = ml.GaussianProcessRegressor(kernel=k, normalize_y=True).fit(X[:256, :4], y)
    mean, std = m.predict(X[256:320, :4], return_std=True)
    return _fit(dict(alpha=_h(m.alpha_), L=_h(m.L_), lml=_h(np.float64(m.log_marginal_likelihood_value_)),
                     y_stats=_h(_saved_fields(m, "reals")[0][1:3].astype(np.float32)),
                     mean=_h(mean), std=_h(std)),
                m, lambda e: e.predict(Xh[:64, :4], return_std=True))


def _gp_sample_y_lane(normalize_y):
    def body(ml, X, yc, yr, Xh=None):
        k = ml.ConstantKernel(1.0) * ml.RBF(1.0) + ml.WhiteKernel(0.1)
        y = yr[:256]
        if normalize_y:
            y = np.ascontiguousarray(yr[:256] + np.float32(50.0)).astype(np.float32)
        m = ml.GaussianProcessRegressor(kernel=k, normalize_y=normalize_y).fit(X[:256, :4], y)
        s = m.sample_y(X[256:320, :4], n_samples=3, random_state=11)
        _same_bytes("sample_y(n_samples=3)", s, "sample_y(n_samples=3) again",
                    m.sample_y(X[256:320, :4], n_samples=3, random_state=11))
        return _fit(dict(sample=_h(s)), m,
                    lambda e: (e.sample_y(Xh[:64, :4], n_samples=4, random_state=2 ** 40 + 5),))
    body.__doc__ = (f"GaussianProcessRegressor.sample_y (2026-09-15) on the gp{'-normalize-y' if normalize_y else ''} "
                    "lane's fit: train hashes sample_y over 64 rows, 3 draws, held to a second call bit for bit; "
                    "infer hashes 4 draws over 64 held-out rows with a key whose high word is set. The posterior "
                    "covariance is factored by the identical Cholesky at 2^-20 and the normals are position-mapped "
                    "Philox (DEVIATION 2793). Separate lanes so the gp lanes' recorded cells do not move.")
    return body


lane("gp-sample-y")(_gp_sample_y_lane(False))
lane("gp-sample-y-normalize")(_gp_sample_y_lane(True))


def _gp_optimize_lane(restarts):
    def body(ml, X, yc, yr, Xh=None):
        if restarts:
            k = ml.ConstantKernel(1.0) * ml.Matern([1.0, 1.0, 1.0, 1.0], nu=2.5) + ml.WhiteKernel(0.1)
            m = ml.GaussianProcessRegressor(kernel=k, optimizer="fmin_l_bfgs_b", n_restarts_optimizer=2,
                                            random_state=7)
        else:
            k = ml.ConstantKernel(1.0) * ml.RBF(1.0) + ml.WhiteKernel(0.1)
            m = ml.GaussianProcessRegressor(kernel=k, optimizer="fmin_l_bfgs_b")
        m.fit(X[:64, :4], yr[:64])
        mean, std = m.predict(X[64:128, :4], return_std=True)
        runs = m.optimizer_runs_
        return _fit(dict(theta=_h(np.array(m.kernel_.theta, dtype=np.float64)),
                         params=_h(*_saved_fields(m, "params", "ls")),
                         runs=_h(np.array([[r[0], r[1]] for r in runs], dtype=np.int64),
                                 np.array([r[3] for r in runs], dtype=np.float64)),
                         lml=_h(np.float64(m.log_marginal_likelihood_value_)),
                         alpha=_h(m.alpha_), L=_h(m.L_), mean=_h(mean), std=_h(std)),
                    m, lambda e: e.predict(Xh[:64, :4], return_std=True))
    body.__doc__ = ("GaussianProcessRegressor(optimizer='fmin_l_bfgs_b') (lane/gp-optimizer, 2026-09-15): the kernel "
                    "hyperparameters maximize the log marginal likelihood through the identical gradient "
                    "(DEVIATION 2880) and the projected L-BFGS (DEVIATION 2881)"
                    + (", from the kernel's theta and two Philox restarts keyed by random_state=7, over an ARD Matern "
                       "nu=2.5 scaled by a constant plus white noise" if restarts else
                       ", over the gp lane's kernel") +
                    ". 64 training rows of four columns; train hashes the optimized theta, the float32 "
                    "hyperparameters, every run's iteration and evaluation counts and likelihood, the fit and the "
                    "prediction at 64 rows. Separate lanes so the recorded gp cells do not move.")
    return body


lane("gp-optimize")(_gp_optimize_lane(False))
lane("gp-optimize-restarts")(_gp_optimize_lane(True))


for _name, _nu, _ls in (("matern12", 0.5, 1.0), ("matern32", 1.5, 1.0), ("matern52-ard", 2.5, [1.0, 2.0, 0.5, 4.0])):
    lane(f"gp-{_name}")(_gp_lane(_nu, _ls))


@lane("gemm-transposed")
def _(ml, X, yc, yr, Xh=None):
    """OP_NT and OP_TN, the two GEMM ops the gemm-pinned lane (OP_NN) does
    not run."""
    a = np.ascontiguousarray(X[:256]).astype(np.float32)               # 256 x d
    b = np.ascontiguousarray(X[256:384]).astype(np.float32)            # 128 x d
    nt = ml.linalg.matmul(a, b, transpose_b=True, identical=True)      # 256 x 128
    at = np.ascontiguousarray(X[:256].T).astype(np.float32)            # d x 256
    c = np.ascontiguousarray(X[384:384 + at.shape[0]]).astype(np.float32)   # d x d
    tn = ml.linalg.matmul(at, c, transpose_a=True, identical=True)     # 256 x d
    return _fit(dict(nt=_h(nt), tn=_h(tn)))


@lane("linalg-qr")
def _(ml, X, yc, yr, Xh=None):
    """`linalg.qr` (python/mojolearn/_linalg_impl.py) through
    `_mojolearn_linalg_host::qr_r`: the Householder QR's R on BOTH slice
    arms. `host_qr_slice_count` halves from QR_MAX_SLICES while a slice
    would hold fewer than QR_SLICE_ROWS_PER_COL rows per column, so at
    n_cols=5 a 48-row matrix takes the TWO-slice arm (the scratch pass and
    the second reduction over it) and at n_cols=4 a 16-row matrix takes the
    ONE-slice arm. A lane that ran only one of them would read IDENTICAL
    while the other drifted. The third part is rank deficient by
    construction -- a duplicated column -- which puts an exact zero on R's
    diagonal and makes the reflector's sign choice observable."""
    tall = np.ascontiguousarray(X[:48, :5]).astype(np.float32)
    small = np.ascontiguousarray(X[:16, :4]).astype(np.float32)
    dup = np.ascontiguousarray(X[:48, [0, 1, 1, 2]]).astype(np.float32)
    return _fit(dict(two_slice=_h(ml.linalg.qr(tall, mode="r")),
                     one_slice=_h(ml.linalg.qr(small, mode="r")),
                     rank_deficient=_h(ml.linalg.qr(dup, mode="r"))))


def _fixture_gram(g):
    """Test input only: fixed float32 products and ascending-row sums.

    BLAS changes its reduction order with the platform and array layout.
    An eigensolver identity check must hand every device the same matrix.
    Keep multiplication and addition separate so neither BLAS nor a fused
    multiply-add can change the input's rounding.
    """
    g = np.asarray(g, dtype=np.float32)
    gram = np.zeros((g.shape[1], g.shape[1]), dtype=np.float32)
    for row in g:
        product = row[:, None] * row[None, :]
        np.add(gram, product, out=gram)
    return gram


@lane("linalg-eigh")
def _(ml, X, yc, yr, Xh=None):
    """`linalg.eigh` through `_mojolearn_linalg_host::eigh`: the symmetric
    Jacobi eigensolver under numpy's name and numpy's ASCENDING order, which
    is the reverse of the one `PCA` reads from the same sweep. Three parts.
    A generic Gram matrix. A matrix with a REPEATED eigenvalue (a scaled
    identity block), where the eigenvectors within the degenerate subspace
    are fixed only by the sweep order and the sign flip, so it is the part
    that moves if either changes. And a DIAGONAL matrix, where the sweep
    performs no rotation at all and the answer is the input -- the arm that
    catches an ordering permutation applied unconditionally."""
    g = np.ascontiguousarray(X[:64, :5]).astype(np.float32)
    gram = _fixture_gram(g)
    rep = np.ascontiguousarray(np.diag(np.array([4.0, 4.0, 4.0, 1.0], np.float32)))
    diag = np.ascontiguousarray(np.diag(np.array([3.0, 0.5, 2.0, 9.0], np.float32)))
    out = {}
    for name, m in (("gram", gram), ("repeated", rep), ("diagonal", diag)):
        w, v = ml.linalg.eigh(m)
        out[name + "_w"] = _h(w)
        out[name + "_v"] = _h(v)
    return _fit(out)


@lane("linalg-svdvals")
def _(ml, X, yc, yr, Xh=None):
    """`linalg.svdvals` through `_mojolearn_linalg_host::svdvals`: the QR
    then the one-sided Jacobi, read DESCENDING. The second part is rank
    deficient (a duplicated column), so its smallest singular value is an
    exact zero and the sort has a tie at the bottom; the third is scaled by
    a power of two, which changes every exponent and no mantissa, so the
    values must scale exactly and the ORDER must not move at all. The
    fourth has constant columns next to large-scale ones (istella's 21
    constant features): numerically null directions beside a huge one, the
    input the one-sided Jacobi refused before fix-svdvals-jacobi."""
    a = np.ascontiguousarray(X[:48, :5]).astype(np.float32)
    dup = np.ascontiguousarray(X[:48, [0, 1, 1, 2]]).astype(np.float32)
    scaled = np.ascontiguousarray(a * np.float32(0.125))
    return _fit(dict(generic=_h(ml.linalg.svdvals(a)),
                     rank_deficient=_h(ml.linalg.svdvals(dup)),
                     scaled=_h(ml.linalg.svdvals(scaled)),
                     constant_columns=_h(ml.linalg.svdvals(_svdvals_constant_columns(X)))))


def _svdvals_constant_columns(X):
    """64 x 10 float32: four data columns, two of them scaled by 1e4, and
    six constant columns (four parallel nonzero ones and two zero ones), so
    R carries null directions beside columns of squared norm ~1e10."""
    base = np.asarray(X[:64, :4], dtype=np.float32)
    big = base * np.asarray([1e4, 1.0, 1e4, 1.0], dtype=np.float32)
    const = np.asarray([1.0, 3.0, 0.0, 250.0, 0.0, 7.5], dtype=np.float32)
    return np.ascontiguousarray(np.hstack([big, np.broadcast_to(const, (64, 6))]).astype(np.float32))


@lane("metrics-classification")
def _(ml, X, yc, yr, Xh=None):
    """The nineteen metric functions the metrics lane does not call, and
    the averaging, zero-division, normalize, base and beta arms. Scores are
    a fixture column; an all-zero prediction makes the zero-division
    substitute observable."""
    mt = ml.metrics
    n = 3000
    yt = yc[:n]
    s = np.ascontiguousarray(X[:n, 3]).astype(np.float32)
    yp = (s > np.float32(0.0)).astype(np.int32)
    zeros = np.zeros(n, dtype=np.int32)
    lo, hi = float(s.min()), float(s.max())
    prob = np.clip((s - np.float32(lo)) / np.float32(hi - lo), np.float32(1e-3), np.float32(1 - 1e-3)).astype(np.float32)
    labels = np.asarray(ml.KMeans(n_clusters=4, random_state=3).fit(X[:n, :4]).labels_)
    parts = {}
    for avg in (None, "binary", "micro", "macro", "weighted"):
        for fn in (mt.precision_score, mt.recall_score, mt.f1_score):
            parts[f"{fn.__name__}:{avg}"] = _h(np.asarray(fn(yt, yp, average=avg), dtype=np.float64))
    for zd in (0, 1):
        parts[f"precision_zero_division:{zd}"] = _h(np.float64(mt.precision_score(yt, zeros, zero_division=zd)))
    parts["log_loss:mean"] = _h(np.float64(mt.log_loss(yt, prob)))
    parts["log_loss:sum"] = _h(np.float64(mt.log_loss(yt, prob, normalize=False)))
    parts["entropy:nats"] = _h(np.float64(mt.entropy(labels)))
    parts["entropy:base2"] = _h(np.float64(mt.entropy(labels, base=2)))
    parts["v_measure:beta2"] = _h(np.float64(mt.v_measure_score(yt, labels, beta=2.0)))
    parts["roc_auc"] = _h(np.float64(mt.roc_auc_score(yt, s)))
    parts["confusion"] = _h(np.asarray(mt.confusion_matrix(yt, yp)))
    parts["pr_curve"] = _h(*[np.asarray(a) for a in mt.precision_recall_curve(yt, s)])
    parts["mse"] = _h(np.float64(mt.mean_squared_error(yr[:n], yr[:n] * np.float32(0.9))))
    parts["mae"] = _h(np.float64(mt.mean_absolute_error(yr[:n], yr[:n] * np.float32(0.9))))
    parts["rmse"] = _h(np.float64(mt.root_mean_squared_error(yr[:n], yr[:n] * np.float32(0.9))))
    parts["rand"] = _h(np.float64(mt.rand_score(yt, labels)))
    parts["mutual_info"] = _h(np.float64(mt.mutual_info_score(yt, labels)))
    parts["homogeneity"] = _h(np.float64(mt.homogeneity_score(yt, labels)))
    parts["completeness"] = _h(np.float64(mt.completeness_score(yt, labels)))
    parts["kl"] = _h(np.float64(mt.kl_divergence(_exact_prob(64, "kl:P"), _exact_prob(64, "kl:Q"))))
    parts["trustworthiness"] = _h(np.float64(mt.trustworthiness(X[:512, :4], X[:512, :2], n_neighbors=5)))
    parts["silhouette_samples"] = _h(np.asarray(mt.silhouette_samples(X[:n, :4], labels)))
    return _fit(parts)


@lane("metrics-homogeneity-completeness")
def _(ml, X, yc, yr, Xh=None):
    """The public three-score convenience API, including nondefault beta.

    Its result order and beta forwarding were absent from the harness even
    though the individual metrics had lanes. Use all fixture labels and a
    distinct eight-way clustering; global contingency reductions have no
    row-wise batch-invariance promise.
    """
    mt = ml.metrics
    yt = np.ascontiguousarray(yc).astype(np.int32)
    split = ((X[:, 3] > 0).astype(np.int32) + 2 * (X[:, 4] > 0).astype(np.int32)
             + 4 * (X[:, 5] > 0).astype(np.int32)).astype(np.int32)
    parts = {}
    for beta in (0.5, 1.0, 2.0):
        got = np.asarray(mt.homogeneity_completeness_v_measure(yt, split, beta=beta), dtype=np.float64)
        expected = np.asarray((mt.homogeneity_score(yt, split), mt.completeness_score(yt, split),
                               mt.v_measure_score(yt, split, beta=beta)), dtype=np.float64)
        if got.shape != (3,) or got.tobytes() != expected.tobytes():
            raise AssertionError("homogeneity_completeness_v_measure order/beta differs from scalar APIs")
        parts[f"hcv:beta{beta}"] = _h(got)
    return _fit(parts)


@lane("metrics-fowlkes-mallows")
def _(ml, X, yc, yr, Xh=None):
    """fowlkes_mallows_score (lane/cpu-training-small-gaps, 2026-09-15),
    scikit-learn's definition over the integer contingency matrix. A lane
    of its own so metrics-classification's committed train hashes do not
    move. The clusterings are fixed host comparisons of fixture columns,
    no fit: an eight-way split on the signs of columns 3, 4 and 5 against
    the class labels, a relabeled copy (score 1.0), the all-singletons
    split (tk == 0, score 0.0), and a two-row call."""
    mt = ml.metrics
    n = 3000
    yt = np.ascontiguousarray(yc[:n]).astype(np.int32)
    split = ((X[:n, 3] > 0).astype(np.int32) + 2 * (X[:n, 4] > 0).astype(np.int32)
             + 4 * (X[:n, 5] > 0).astype(np.int32)).astype(np.int32)
    parts = dict(
        split=_h(np.float64(mt.fowlkes_mallows_score(yt, split))),
        reversed=_h(np.float64(mt.fowlkes_mallows_score(split, yt))),
        relabeled=_h(np.float64(mt.fowlkes_mallows_score(split, (np.int32(7) - split) * np.int32(3)))),
        singletons=_h(np.float64(mt.fowlkes_mallows_score(yt, np.arange(n, dtype=np.int32)))),
        two_rows=_h(np.float64(mt.fowlkes_mallows_score(yt[:2], split[:2]))),
    )
    return _fit(parts)


@lane("tokenizer")
def _(ml, X, yc, yr, Xh=None):
    """BpeTokenizer (python/mojolearn/tokenizer.py), host integers and
    tables through _mojolearn_tokenizer_host; no float arithmetic, so
    cross-vendor identity is by construction and what this measures is
    that the SAME binary bytes were built on every box. mojolearn ships no
    vocabulary, so the lane loads the synthetic one mojolearn trains itself
    (python/mojolearn/_tokenizer_synthetic.py, 512 ranks) at revision
    LANE_REVISIONS["tokenizer"]. The fixture bytes are the first 4,096 bytes
    of X viewed as bytes (the byte-lm lane's derivation without _ids'
    modulus), encoded with <|endoftext|> allowed, then decoded back; the
    held-out probe encodes Xh's first 4,096 bytes."""
    tok = _synthetic_bpe(ml)
    raw = np.ascontiguousarray(X).tobytes()[:4096]
    ids = np.asarray(tok.encode_bytes(raw, allow_endoftext=True), dtype=np.int32)
    back = np.frombuffer(tok.decode_bytes(ids.tolist()), dtype=np.uint8)
    # The round trip is a hashed part, not an assertion (2026-09-15): a
    # sabotaged binary must read DIVERGENT, and a raise would read REFUSED,
    # which the owed check (tools/cpu_identity_gate_check.py owed) does not
    # count as a catch. A production column hashes roundtrip=1 everywhere.
    roundtrip = np.int64(1 if back.tobytes() == raw else 0)
    # eot_token and vocabulary_source (lane arms-all-api-4, 2026-12-01): the tokenizer's two other public facts
    # (bindings/tokenizer_public_native_door.mojo `bpe_fact`), read beside n_vocab; before, only the generic attrs
    # lane read them, and no fault arm reaches that lane's GPU side for this class
    facts = _h(np.int64(tok.eot_token), np.frombuffer(str(tok.vocabulary_source).encode("utf-8"), dtype=np.uint8))
    return _fit(dict(ids=_h(ids), decoded=_h(back), roundtrip=_h(roundtrip), n_vocab=_h(np.int64(tok.n_vocab)),
                     facts=facts),
                tok, lambda e: (np.asarray(e.encode_bytes(np.ascontiguousarray(Xh).tobytes()[:4096],
                                                          allow_endoftext=True), dtype=np.int32),))


@lane("bpe-trainer")
def _(ml, X, yc, yr, Xh=None):
    """BpeVocabularyTrainer (python/mojolearn/tokenizer.py): TRAINING a
    byte-level BPE vocabulary, where the tokenizer lane only applies one.

    Host integers and tables -- counts, ids and one comparison -- with no
    float anywhere in the selection, so this is NOT a cross-vendor claim and
    there is no GPU column to owe: vocabulary training has no GPU path in any
    library. What the cell says is that the same corpus and config produce
    the same vocabulary BYTES on this box as on every other.

    The corpus is the first 4,096 bytes of X viewed as bytes, the same
    derivation the tokenizer lane uses, as ONE document. Both emitted formats
    are hashed, because both are what a user ships beside a model: ours
    (rank<TAB>hex) and the ecosystem's (tokenizer.json). `n_ties_broken` is
    hashed too, and it is the part that matters most -- it is how a reader
    can see the tie-break rule was REACHED on this fixture, without which the
    sabotage below would be inert.

    SABOTAGE: MOJOLEARN_BPE_TRAINER_SABOTAGE=1 reverses ONLY the tie-break
    (largest (left_id, right_id) among the pairs at the top count instead of
    smallest). It moves ALL FIVE parts. MEASURED on x86-64 EPYC, 2026-09-17,
    both fixtures (`verification/records/identity/2026-09-17_sabotage-sweep/
    e-python-lanes/`): `base` 302 tokens, 46 merges, 42 ties broken clean
    against 301, 45 and 41 sabotaged; `ties` 309/53/33 against 308/52/31.

    THIS PARAGRAPH USED TO SAY the arm "leaves `n_tokens` and `n_merges`
    alone -- the vocabulary still fills to vocab_size". It does not, and it
    never did on this fixture: `min_frequency=2` exhausts the pairs worth
    merging long before `vocab_size=320`, so the vocabulary's SIZE is an
    output of the merge sequence and not a constant, and one different
    tie-break costs one merge. Read as written, the old sentence invited a
    reader to drop the counters from the cell; the counters move too.

    The two artifact hashes are still the load-bearing parts, for the reason
    the old sentence was reaching for: they are what a user ships beside a
    model, and a counter that happened to agree would not make the
    vocabularies the same. The Mojo trainer carries the same arm as a build
    define, and `pixi run check-bpe-trainer-sabotage` is where THAT one is
    watched failing; this Python door's arm is watched failing in the
    directory above.

    THE DOOR NOW RUNS THE MOJO TRAINER (lane/bpe-builder-native,
    2026-09-18): `BpeVocabularyTrainer` defaults to `bpe_train` in the
    tokenizer host binding and falls back to the Python reference only when
    the binding lacks it. Before (main, Python) vs after (Mojo): IDENTICAL on
    all nine fixtures, `base` still 6ed8b49585df3d85. The binding built with
    -D MOJOLEARN_BPE_TRAINER_SABOTAGE=1 moves every cell (`base` ->
    f5172d25e6499662, the env arm's value) and the env arm now reaches the
    Mojo trainer as `break_ties_high`
    (verification/records/identity/2026-09-18_bpe-builder-native/)."""
    raw = np.ascontiguousarray(X).tobytes()[:4096]
    v = ml.tokenizer.BpeVocabularyTrainer(vocab_size=320, min_frequency=2).train([raw])
    ranks = np.frombuffer(v.render_ranks().encode("ascii"), dtype=np.uint8)
    tj = np.frombuffer(v.render_tokenizer_json().encode("ascii"), dtype=np.uint8)
    return _fit(dict(ranks=_h(ranks), tokenizer_json=_h(tj),
                     n_tokens=_h(np.int64(v.n_tokens)),
                     n_merges=_h(np.int64(len(v.merges))),
                     n_ties_broken=_h(np.int64(v.n_ties_broken)),
                     # the rule word the ties were broken by (lane arms-all-api-4, 2026-12-01)
                     tie_break=_h(np.frombuffer(str(v.tie_break).encode("utf-8"), dtype=np.uint8))))


@lane("bpe-vocabulary")
def _(ml, X, yc, yr, Xh=None):
    """TrainedBpeVocabulary (python/mojolearn/tokenizer.py), which had ZERO
    lanes while the trainer that returns it and the tokenizer it builds each
    had one (lane/tokenized-corpus, 2026-09-18). What a user does with a
    trained vocabulary is WRITE it and USE it, so that is what is hashed:
    the two files as written to disk (`write_ranks`, `write_tokenizer_json`),
    whether each is byte-equal to its `render_*` text, the vocabulary's
    identity (`identity`, the sha256 a model carries), and the ids and bytes
    of Xh's first 4,096 bytes through `tokenizer()` and through the WRITTEN
    rank file loaded back, which must agree.

    The vocabulary is re-made through the public constructor from the
    trainer's tokens, merges and stats, so the object hashed is one the lane
    built itself and not only one the trainer returned.

    SABOTAGE, two arms, both must move it. MEASURED on the M4, one core,
    `--repeats 2`, all nine fixtures DIVERGENT under each
    (verification/records/identity/2026-09-18_tokenized-corpus/):
    MOJOLEARN_BPE_TRAINER_SABOTAGE=1 (the trainer's reversed tie-break) moves
    `ranks`, `tokenizer_json`, `identity` and `ids` and leaves `decoded`,
    `roundtrip` and `flags` (a different vocabulary still round trips); the
    tokenizer host build with -D MOJOLEARN_TOKENIZER_HOST_SABOTAGE=1 (ids
    written in reverse) moves `ids`, `decoded` and `roundtrip` and leaves the
    files and the identity alone."""
    import tempfile
    TV = ml.tokenizer.TrainedBpeVocabulary
    raw = np.ascontiguousarray(X).tobytes()[:4096]
    held = np.ascontiguousarray(Xh).tobytes()[:4096]
    t = ml.tokenizer.BpeVocabularyTrainer(vocab_size=320, min_frequency=2).train([raw])
    v = TV(list(t.tokens), list(t.merges), dict(t.stats))
    with tempfile.TemporaryDirectory(prefix="ib-bpe-vocabulary-") as d:
        rp, jp = os.path.join(d, "v.ranks.tsv"), os.path.join(d, "v.tokenizer.json")
        v.write_ranks(rp)
        v.write_tokenizer_json(jp)
        with open(rp, "rb") as fh:
            ranks = fh.read()
        with open(jp, "rb") as fh:
            tj = fh.read()
        from_file = ml.tokenizer.BpeTokenizer.from_ranks_file(rp)
        ids_file = np.asarray(from_file.encode_bytes(held), dtype=np.int32)
        from mojolearn._verify_api_misc import bpe_file_ids
        file_pair = np.asarray(bpe_file_ids(ml.tokenizer.BpeTokenizer), dtype=np.int32)
    tok = v.tokenizer()
    ids = np.asarray(tok.encode_bytes(held), dtype=np.int32)
    back = tok.decode_bytes(ids.tolist())
    ident = json.dumps(v.identity, sort_keys=True).encode("ascii")
    flags = np.asarray([ranks == v.render_ranks().encode("ascii"), tj == v.render_tokenizer_json().encode("ascii"),
                        tok.identity == v.identity, from_file.identity == v.identity,
                        ids.tobytes() == ids_file.tobytes()], dtype=np.int64)
    return _fit(dict(gpt2_files=_h(file_pair), ranks=_h(np.frombuffer(ranks, dtype=np.uint8)), tokenizer_json=_h(np.frombuffer(tj, dtype=np.uint8)),
                     identity=_h(np.frombuffer(ident, dtype=np.uint8)), ids=_h(ids),
                     decoded=_h(np.frombuffer(back, dtype=np.uint8)),
                     roundtrip=_h(np.int64(1 if back == held else 0)), flags=_h(flags)))


@lane("tokenized-corpus")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.lm_corpus (lane/tokenized-corpus, 2026-09-18): a corpus
    tokenized ONCE with a vocabulary trained on it, cached, and read back as
    training batches. The corpus is X's first 16,384 bytes as a file with no
    manifest (one train range); `prepare` trains a 300-rank vocabulary on it
    with `BpeVocabularyTrainer`, cuts 4,096-byte documents at the last 0x0A,
    and writes the pinned id array. Hashed: the id array's bytes, the
    vocabulary identity, the ids of TokenBatches(2, 64) at steps 0, 1 and 7,
    the data schedule the trainer would carry, and flags: a second `prepare`
    reads the SAME cache entry, `tokenizer_for` accepts the model's own
    vocabulary and refuses the synthetic one by name, and the user-vocabulary
    arm (the trained rank file passed back as `vocab=`) lands on the same
    ids.

    SABOTAGE, MEASURED like bpe-vocabulary's (same directory), all nine
    fixtures DIVERGENT under each: MOJOLEARN_BPE_TRAINER_SABOTAGE=1 moves
    `tokens`, `identity`, `batches` and `schedule`; the tokenizer host
    sabotage build moves `tokens`, `batches` and `schedule` (the schedule
    carries the id array's sha256) and leaves `identity`."""
    import tempfile
    LC = ml.lm_corpus
    raw = np.ascontiguousarray(X).tobytes()[:16384]
    with tempfile.TemporaryDirectory(prefix="ib-tokenized-corpus-") as d:
        path = os.path.join(d, "corpus.txt")
        with open(path, "wb") as fh:
            fh.write(raw)
        cache = os.path.join(d, "cache")
        c = LC.prepare(path, cache_dir=cache, vocab_size=300, vocab_sample_bytes=16384, document_bytes=4096)
        again = LC.prepare(path, cache_dir=cache, vocab_size=300, vocab_sample_bytes=16384, document_bytes=4096)
        user = LC.prepare(path, cache_dir=cache, vocab=str(c.vocabulary_path), document_bytes=4096)
        with open(os.path.join(c.tokens_dir, "tokens.i32"), "rb") as fh:
            tokens = np.frombuffer(fh.read(), dtype="<i4")
        b = c.batches(2, 64)
        steps = np.concatenate([b.ids(k) for k in (0, 1, 7)])
        schedule = json.dumps(b.data_schedule(), sort_keys=True).encode("ascii")
        ok = LC.tokenizer_for(b.data_schedule(), c.vocabulary_path)
        try:
            LC.require_vocabulary(b.data_schedule(), _synthetic_bpe(ml))
            refused = 0
        except ValueError as exc:
            refused = int("vocabulary mismatch" in str(exc))
        flags = np.asarray([isinstance(c, LC.TokenizedCorpus), again.tokens_dir == c.tokens_dir,
                            user.manifest["sha256"] == c.manifest["sha256"],
                            ok.identity == c.vocabulary, refused, isinstance(b, LC.TokenBatches)], dtype=np.int64)
        ident = json.dumps(c.vocabulary, sort_keys=True).encode("ascii")
    return _fit(dict(tokens=_h(tokens), identity=_h(np.frombuffer(ident, dtype=np.uint8)), batches=_h(steps),
                     schedule=_h(np.frombuffer(schedule, dtype=np.uint8)), flags=_h(flags)))


# --------------------------------------------- the Hugging Face loading path
# THE NAMESPACE THAT HAD NO LANE (lane/models-namespace-lanes, 2026-09-19).
# `tools/verification_matrix.py --json` enumerates the public surface and
# names the lanes that reach each entry. On 2026-09-19 it reported FOURTEEN
# entries with no lane of any kind and every one of them was
# `mojolearn.models`: CausalLM, Checkpoint, SafetensorsFile, Tokenizer,
# ParallelCausalLM, plan_for, pretokenize and pattern_name, each counted
# twice where the package re-exports a submodule's name.
#
# WHAT WAS ALREADY THERE, AND WHY IT IS NOT A LANE. Two things, and neither
# produces a cell a record carries. `python/mojolearn/tests/
# test_models_loader.py` is 53 assertions over synthetic checkpoints, which
# say the loader agrees WITH ITSELF on one box and nothing about two boxes
# agreeing on a byte. `python -m mojolearn._verify_causal_lm` (lane/causal-
# lm-distributed-proof) is better than that -- it captures a loaded model's
# logits, prefill, decode and greedy ids for eight architectures and
# compares a CPU capture against a GPU one -- but it is a separate tool with
# its own file format: `--diff` cannot read it, the verification matrix
# cannot see it, `verify --all` does not run it, it has no fixture axis, and
# its own header says its fault controls "alter composition, not native
# arithmetic", so it carries no arithmetic negative control at all. The
# lanes below put the same claim where every other estimator's lives, with
# nine hostile fixtures under it and a build sabotage measured against each.
# They reuse that tool's own synthetic checkpoints
# (`python/mojolearn/_causal_lm_fixtures.py`) so the two are comparable.
#
# THREE LANES, CUT WHERE THE CODE PATHS CUT and not one per symbol:
#
#   hf-checkpoint  THE FILE, AND WHAT ITS SHAPE IS TAKEN TO BE.
#                  `SafetensorsFile` and `Checkpoint` -- the header, the
#                  mmap, the five admitted dtypes, the sharded index and the
#                  refusals -- and `plan_for`, the option matrix that decides
#                  which tensor name carries which weight. They are the two
#                  halves of `CausalLM.load` that run before one weight
#                  reaches a block and they read the same thing: a directory.
#   hf-tokenizer   THE TEXT. `Tokenizer.from_pretrained` over a
#                  `tokenizer.json`, the three pre-tokenization patterns
#                  (`pretokenize`, `pattern_name`), encode, decode, the
#                  added tokens and the SentencePiece refusals.
#   hf-causal-lm   THE ARITHMETIC. The assembled model's logits, one decode
#                  step held against the prefill, and greedy `generate`, on
#                  the column's own device (`device="auto"`, the public
#                  default: a GPU column runs the GPU blocks, a CPU column
#                  the `neural_inference` classes over
#                  `_mojolearn_neural_host`).
#
# `ParallelCausalLM` GETS NO LANE, deliberately. It raises
# NotImplementedError unless `_backend.vendor()` is 'cuda' or 'hip' -- in
# `load` before a file is opened and again in `__init__` -- so on the CPU
# column and on Apple there is no arithmetic to hash and its cell would be a
# REFUSED, which a column total cannot tell from a build that did not run.
# What pins it is python/mojolearn/tests/test_parallel_causal_lm.py, which
# is a TEST and not a lane and says so in its header.

#: The Llama-shaped checkpoint these lanes write: two layers, grouped-query
#: attention (4 heads over 2 KV heads, so q and k/v are not the same shape),
#: head_dim 8, a vocabulary that is not a power of two and an UNTIED head, so
#: every name the llama row of the option matrix lists exists in the file and
#: no two of them are the same shape by accident.
#: THE CHECKPOINTS THESE LANES WRITE ARE THE PACKAGE'S OWN, not a fourth
#: spelling of them. `python/mojolearn/_causal_lm_fixtures.py` already builds
#: a tiny config and its tensors for every architecture the option matrix
#: admits, and `python -m mojolearn._verify_causal_lm` (lane/causal-lm-
#: distributed-proof) captures a loaded model from exactly those; so do the
#: tests. Restating them here would be a second statement of the synthetic
#: checkpoint to drift from, and would make this lane's cells incomparable
#: with that tool's captures.
#:
#: `(architecture, tie_word_embeddings)`, the eight rows `family_fixture`
#: builds and `_verify_causal_lm.ARCHITECTURES` captures. The tied rows are
#: the ones whose `head_name` is None, where the head IS the embedding table
#: and `_read_weights` reads no `lm_head.weight`. `hf-checkpoint`'s `flags`
#: holds this tuple to that module's, so the two cannot drift apart quietly.
HF_ARCHITECTURES = (("llama", False), ("llama", True), ("mistral", False),
                    ("qwen2", False), ("qwen3", False), ("phi3", False),
                    ("mamba", True), ("mamba2", True))

#: Configs the option matrix must REFUSE and the words it must refuse them
#: with, one per clause a caller can trip without writing a checkpoint. Each
#: is the fixtures' Llama config with the named fields replaced, so the only
#: reason any of them is refused is the clause it names; the odd `head_dim`
#: replaces the whole shape, because 9 cannot also satisfy
#: `n_heads*head_dim == hidden_size`.
HF_PLAN_REFUSALS = (
    (dict(model_type="gpt2"), "is not in the option matrix"),
    (dict(model_type="gemma"), "model_type 'gemma'"),
    (dict(model_type="gemma2"), "model_type 'gemma2'"),
    (dict(num_local_experts=8), "mixture of experts"),
    (dict(rope_scaling={"rope_type": "linear", "factor": 2.0}), "rope_scaling"),
    (dict(hidden_act="gelu"), "SwiGLU"),
    (dict(use_sliding_window=True, max_window_layers=1), "sliding-window-alternating"),
    (dict(layer_types=["full_attention", "sliding_attention"]), "alternating attention kinds"),
    (dict(attention_dropout=0.1), "inference has no dropout"),
    (dict(num_key_value_heads=3), "is not a multiple of it"),
    (dict(num_attention_heads=5), "must equal hidden_size"),
    (dict(hidden_size=18, num_attention_heads=2, num_key_value_heads=2, head_dim=9,
          intermediate_size=36), "head_dim must be even"),
    (dict(num_hidden_layers="two"), "an integer is required"),
    (dict(vocab_size=None), "the field is required"),
    (dict(sliding_window=-1), "an integer width or null"),
)


def _hf_bytes(a):
    """A tensor's raw bytes as a uint8 array, whatever its dtype and rank.
    Hashing BYTES and not values is what lets one part carry five dtypes at
    once, and what makes a NaN payload a hashed fact rather than a value
    that compares unequal to itself."""
    return np.frombuffer(np.ascontiguousarray(np.asarray(a)).tobytes(), dtype=np.uint8)


def _hf_refused(fn, want):
    """1 when `fn()` raised with `want` in the message, else 0.

    A HASHED FLAG AND NOT AN ASSERTION, for the tokenizer lane's reason: a
    raise reads REFUSED, which the owed check does not count as a catch,
    while a hash that moves is a catch. The `want` strings are the
    load-bearing words of each refusal, so a refusal that stops naming its
    reason moves the cell. The MESSAGE is not hashed here because every
    safetensors and loader refusal carries the temporary directory's path,
    which differs run to run and would read MOVED on one box for no
    arithmetic reason."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return 1 if want in str(exc) else 0
    return 0


def _hf_plan_row(plan):
    """A plan as the table a checkpoint reader and a weight packer both index
    with: the kind, the sizes, every interface option with its value, the
    three top-level names and, per layer, `(block key, checkpoint name, row
    slice)`. Objects that are identities and not values (the `HFConfig`, the
    family's plan function) are left out; an address is not a fact about a
    model, and `_h` would hash the address."""
    return {
        "model_type": plan.model_type, "kind": plan.kind, "n_layers": plan.n_layers,
        "d_model": plan.d_model, "vocab_size": plan.vocab_size,
        "tie_embeddings": plan.tie_embeddings, "norm_eps": repr(plan.norm_eps),
        "max_position_embeddings": plan.max_position_embeddings,
        "n_heads": getattr(plan, "n_heads", None), "n_kv_heads": getattr(plan, "n_kv_heads", None),
        "head_dim": getattr(plan, "head_dim", None),
        "intermediate": getattr(plan, "intermediate", None),
        "block_options": {k: repr(v) for k, v in sorted(plan.block_options.items())},
        "block_kwargs": {k: repr(v) for k, v in sorted(plan.block_kwargs.items())},
        "embed_name": plan.embed_name, "norm_name": plan.norm_name, "head_name": plan.head_name,
        "checkpoint_names": plan.checkpoint_names(),
        "layer_weights": [[[k, n, list(rows) if rows is not None else None]
                           for k, n, rows in plan.layer_weights(i)] for i in range(plan.n_layers)],
    }


def _hf_text(s):
    """Text as a uint8 array: `_h` refuses a text dtype, and rightly."""
    return np.frombuffer(s.encode("utf-8"), dtype=np.uint8)


@lane("hf-checkpoint")
def _(ml, X, yc, yr, Xh=None):
    """`mojolearn.models.SafetensorsFile`, `Checkpoint` and `plan_for`: what
    a checkpoint directory HOLDS and what its shape is taken to be, the two
    halves of `CausalLM.load` that run before one weight reaches a block.

    WHY ONE LANE AND NOT TWO. They have one input (a directory), they fail
    together (a name the plan asks for and the file does not hold is one
    error, raised once by `_read_weights` across both), and neither has a
    GPU path to owe: the reader is a header, an mmap and one copy per
    tensor, and the option matrix is integers and strings. Two cells that
    always move together are one cell with extra bookkeeping.

    THE PARTS.

    `dtypes` is every dtype the reader admits, read back from a file the
    lane wrote, concatenated in NAME ORDER: F32, I32 and I64 as stored, F16
    widened by `safetensors.widen_f16`'s own bit construction, and BF16
    widened through `mojolearn.lowbit.widen_bf16` (the linalg host binding
    on a CPU column, the linalg extension on a GPU one). The F16 and BF16
    payloads are the FIXTURE'S BYTES read as bit patterns rather than as
    values, so the widening is asked about subnormals, infinities and NaN
    payloads on every fixture instead of about whatever nine well-behaved
    numbers a hand-written case would have carried. A NaN hashes as its
    bits, which is the point: a widening that dropped a payload moves it.

    `bits` is that same BF16 tensor read with `bf16="bits"` -- the form a
    block accepts directly, a `lowbit.BF16Weight` at rank 2 -- whose uint16
    must be the stored bits unchanged.

    `sharded` is the same tensors written as THREE shards with an index and
    read back through `Checkpoint`. `flags` carries what makes it a part and
    not a duplicate: that the sharded read is byte-equal to the single-file
    read and that `names()` agrees across the two layouts.

    `plan` is `plan_for` over all EIGHT rows of HF_ARCHITECTURES, hashed as
    each one's whole derived table (see `_hf_plan_row`). An off-by-one in a
    row slice is not a Python bug, it is a different model, and `phi3`'s
    fused `qkv_proj`/`gate_up_proj` is the one row that has a row slice at
    all. `flags` holds HF_ARCHITECTURES to `_verify_causal_lm.ARCHITECTURES`
    and the architecture set to `models.FAMILIES` minus the two SentencePiece
    families and the `smollm` alias, so a family added to the matrix and not
    to this lane is a flag that drops to 0 rather than a silent omission.

    `refusals` is the MESSAGES of HF_PLAN_REFUSALS joined, not merely the
    flags: `plan_for`'s refusals name the model_type, the field and the
    value and carry no path, so the words are hashable and a refusal that
    stops naming its reason moves the cell. `caught` is the same refusals as
    flags. The READER's refusals do carry a path, so they appear in `flags`
    only.

    `flags` also carries the RE-EXPORTS: `models.SafetensorsFile` must BE
    `models.safetensors.SafetensorsFile` and `models.plan_for` must BE
    `models.config.plan_for`, or the public names document objects that are
    not the ones that run (`language-model-config`'s alias part, for the
    same reason).

    SABOTAGE, AND THE ONE BINDING THIS LANE STANDS ON. The only native call
    in the whole lane is `lowbit.widen_bf16`'s `from_bf16` in the linalg
    host binding; everything else is a header parse, a memoryview cast and
    integer bookkeeping in Python. So the family's GENERIC arm is the wrong
    one and its OWN arm is the right one, and both were measured on the M4,
    one core, `--repeats 2`, nine fixtures, 2026-09-19
    (verification/records/identity/2026-09-19_models-namespace):

      -D MOJOLEARN_HOST_SABOTAGE=1 alone: THE CELL DOES NOT MOVE, on any
      fixture, in any of the eight parts (`base` stays 2e4e083eaea46d80).
      That arm is gemm_oracle's descending leaf and the factorizations; a
      bit shift has no accumulation order to perturb, so there is nothing
      in it for this lane to catch. A set built with it alone is not a
      negative control for this lane, exactly as it is not one for
      `bpe-trainer` or `lowbit-conversions`.

      -D MOJOLEARN_LOWBIT_CONVERT_SABOTAGE=1 (the four conversion seams'
      own arm, in GATE_SABOTAGE_OWN_DEFINES["linalg"]): the cell MOVES on
      every fixture, `base` 2e4e083eaea46d80 -> fb18c7b40e708e5b, through
      `dtypes` and `sharded` -- the two parts that carry the widened BF16
      tensor.

    THE OTHER SIX PARTS DO NOT MOVE UNDER EITHER ARM and cannot. `bits` is
    the STORED uint16, which no conversion touches by construction; `infos`,
    `plan`, `refusals`, `caught` and `flags` are integers, names and
    sentences with no float anywhere near them. What guards those is the
    recorded hash itself, which reads DIVERGENT on every column at once if
    an offset, a dtype table entry, a tensor name or a refusal sentence
    changes -- the guard `language-model-config`'s `derived` and `flags`
    parts already rest on."""
    from mojolearn import _causal_lm_fixtures as fx
    from mojolearn import _verify_causal_lm as capture
    S, C, plan_for = ml.models.SafetensorsFile, ml.models.Checkpoint, ml.models.plan_for
    st = ml.models.safetensors
    cfg0 = fx._llama_config()
    raw = np.ascontiguousarray(X).tobytes()
    bits = np.frombuffer(raw[:512], dtype="<u2")
    f32 = np.frombuffer(raw[512:512 + 256 * 4], dtype="<f4")
    i32 = np.frombuffer(raw[2048:2048 + 64 * 4], dtype="<i4")
    i64 = np.frombuffer(raw[4096:4096 + 32 * 8], dtype="<i8")
    tensors = {"t.f32": ("F32", (16, 16), f32.tobytes()), "t.f16": ("F16", (16, 16), bits.tobytes()),
               "t.bf16": ("BF16", (16, 16), bits.tobytes()), "t.i32": ("I32", (8, 8), i32.tobytes()),
               "t.i64": ("I64", (8, 4), i64.tobytes()), "t.f32s": ("F32", (), f32[:1].tobytes())}
    with tempfile.TemporaryDirectory(prefix="ib-hf-checkpoint-") as d:
        one = fx._write_checkpoint(os.path.join(d, "one"), cfg0, tensors, shards=1)
        many = fx._write_checkpoint(os.path.join(d, "many"), cfg0, tensors, shards=3)
        sf = S(os.path.join(one, "model.safetensors"))
        single = C.open(one)
        sharded = ml.models.safetensors.Checkpoint.open(many)
        try:
            names = sorted(sf.names())
            dtypes = np.concatenate([_hf_bytes(single.read(n)) for n in names])
            sharded_bytes = np.concatenate([_hf_bytes(sharded.read(n)) for n in sorted(sharded.names())])
            packed = single.read("t.bf16", bf16="bits")
            bitsback = _hf_bytes(getattr(packed, "bits", packed))
            infos = _hf_text("|".join(f"{t.name},{t.dtype},{t.shape},{t.nbytes},{t.size}"
                                      for t in (sf.info(n) for n in names)))
            empty = os.path.join(d, "empty")
            os.makedirs(empty, exist_ok=True)
            loose = fx._write_checkpoint(os.path.join(d, "loose"), cfg0, tensors, shards=2)
            os.remove(os.path.join(loose, st.INDEX_NAME))
            bad = os.path.join(d, "bad")
            os.makedirs(bad, exist_ok=True)
            badfile = fx.write_safetensors(os.path.join(bad, "x.safetensors"),
                                           {"t.f64": ("F64", (4,), b"\0" * 32)})
            flags = np.asarray([
                dtypes.tobytes() == sharded_bytes.tobytes(),
                names == sorted(sharded.names()),
                bitsback.tobytes() == bits.tobytes(),
                "t.f32" in single and "t.nope" not in single,
                _hf_refused(lambda: single.read("t.nope"), "no tensor"),
                _hf_refused(lambda: single.read("t.f32", bf16="raw"), "bf16 must be"),
                _hf_refused(lambda: st.SafetensorsFile(badfile).read("t.f64"), "refuses by name"),
                _hf_refused(lambda: C.open(empty), "holds neither"),
                _hf_refused(lambda: C.open(loose), "not an index"),
                _hf_refused(lambda: C.open(os.path.join(d, "nope")), "does not exist"),
                ml.models.SafetensorsFile is st.SafetensorsFile,
                ml.models.Checkpoint is st.Checkpoint,
                ml.models.plan_for is ml.models.config.plan_for,
                tuple(HF_ARCHITECTURES) == tuple(capture.ARCHITECTURES),
                sorted(set(a for a, _ in HF_ARCHITECTURES) | {"gemma", "gemma2", "smollm"})
                == sorted(ml.models.FAMILIES),
            ], dtype=np.int64)
        finally:
            sf.close()
            single.close()
            sharded.close()
    plans = [_hf_plan_row(plan_for(fx.family_fixture(arch, tied)[0]))
             for arch, tied in HF_ARCHITECTURES]
    messages, caught = [], []
    for over, want in HF_PLAN_REFUSALS:
        cfg = fx._llama_config()
        cfg.update(over)
        try:
            ml.models.config.plan_for(cfg)
            messages.append("<no refusal>")
            caught.append(0)
        except Exception as exc:  # noqa: BLE001
            messages.append(f"{type(exc).__name__}: {exc}")
            caught.append(1 if (want in str(exc)
                                and isinstance(exc, ml.models.UnsupportedModel)) else 0)
    return _fit(dict(dtypes=_h(dtypes), bits=_h(bitsback), sharded=_h(sharded_bytes),
                     infos=_h(infos), plan=_h(_hf_text(json.dumps(plans, sort_keys=True))),
                     refusals=_h(_hf_text("\n".join(messages))),
                     caught=_h(np.asarray(caught, dtype=np.int64)), flags=_h(flags)))


@lane("hf-tokenizer")
def _(ml, X, yc, yr, Xh=None):
    """`mojolearn.models.Tokenizer` over a `tokenizer.json`, with
    `pretokenize` and `pattern_name`: the THREE pre-tokenization patterns a
    byte-level BPE family can carry, which is the one thing
    `mojolearn.tokenizer.BpeTokenizer` does not parameterize (DEVIATION
    2960).

    THE VOCABULARY IS OURS. mojolearn ships none, so the lane trains one on
    the FIXTURE'S OWN BYTES with `BpeVocabularyTrainer` (the `bpe-trainer`
    lane's trainer, the Mojo one since lane/bpe-builder-native) and hands
    its tokens and merge pairs to `Tokenizer`. The vocabulary therefore
    moves with the fixture and so do the ids: `ties` trains on repeated
    bytes and `hashed` on a flat stream, and the two cut differently.

    WHAT RUNS WHERE, which is why this lane can move at all. For
    `pattern="gpt2"`, `_encode_ordinary` goes through
    `BpeTokenizer.from_token_bytes`, the compiled door in the tokenizer host
    binding. For `llama3` and `qwen2` the cut is Python over the byte codes
    (`_pretoken_end_llama`) and the merge is `_tokenizer_synthetic._bpe`,
    the Python reference the Mojo merge is held to. So `gpt2_ids` and
    `json_ids` are the parts with a build behind them, and `llama3_ids` and
    `qwen2_ids` pin the Python cut.

    THE PARTS. `bounds` is `pretokenize` on one hostile text under all three
    patterns -- contractions in both cases, a digit run (three at a time for
    llama3, one for qwen2, uncut for gpt2), a non-ASCII word, a run of
    spaces, CRLF and a trailing tab -- so the digit rule and the
    case-insensitive contraction are REACHED and not merely available.
    `names` is `pattern_name` over every spelling in `PATTERNS` plus one
    that is not a pattern, as indices into the sorted name list, which makes
    the two GPT-2 spellings' collapse onto one name a hashed fact.

    `gpt2_ids`, `llama3_ids` and `qwen2_ids` encode the FIXTURE'S OWN first
    4,096 bytes, and `text_ids` the hostile text; see the comment at `doc`
    for why the ids cannot be the hostile text's. `json_ids` encodes the
    same document through a tokenizer loaded from a `tokenizer.json` the
    lane wrote, held in `flags` to the directly-constructed one byte for
    byte, which is the claim `from_pretrained` makes. `specials` encodes a
    document carrying an added token BOTH WAYS (`allow_special` False, then
    True), and `decoded` is the round trip back to bytes.

    `flags` also carries the SENTENCEPIECE REFUSALS by name (a Unigram
    model, `byte_fallback`, a Metaspace pre-tokenizer, an unknown Split
    regex, a directory holding only `tokenizer.model`), the id outside the
    vocabulary, and the re-export: `models.Tokenizer` must BE
    `models.tokenizer.Tokenizer`.

    SABOTAGE: TWO ARMS OF THE TOKENIZER FAMILY, AND NEITHER ALONE REACHES
    EVERY PART. Measured on the M4, one core, `--repeats 2`, nine fixtures,
    2026-09-19 (verification/records/identity/2026-09-19_models-namespace);
    the cell moves under each, and both are in this family's
    GATE_SABOTAGE_OWN_DEFINES, so the gate's set carries both:

      -D MOJOLEARN_TOKENIZER_HOST_SABOTAGE=1, the ENCODER arm (it reverses
      the ids of every encoded document), moves `gpt2_ids`, `text_ids`,
      `json_ids`, `specials`, `decoded` and `flags` -- everything that goes
      through the compiled door, `flags` included, because a reversed
      encoder breaks the round trip the flags hold. `base`
      a66a961b530381ae -> 4bb26860b4f41795.

      -D MOJOLEARN_BPE_TRAINER_SABOTAGE=1, the TRAINER's arm (a reversed
      merge tie-break), moves `gpt2_ids`, `llama3_ids`, `qwen2_ids`,
      `json_ids` and `specials` -- every id part, because it moves the
      VOCABULARY the ids are drawn from, the Python patterns' ids with the
      compiled one's. `base` a66a961b530381ae -> dc2af787603953e6.

    `bounds` and `names` move under NEITHER: neither reads the vocabulary.
    `bounds` (and the gpt2 `pieces` the flags hold) is `pretokenize` through
    the view, so it is TWO-SIDED (lane vdl-pretok, 2026-11-24): on the CPU
    side the host cut (`pretokenize_pattern`, the tokenizer host binding's
    door), on the GPU side the GPU tokenizer image's native entry
    (TOK_GPU_OP_VOCAB_CUT, `pretokenize_gpu_into`). Its own arm is
    `coverage-tokenizer-gpu_cut` (tools/identity_lanes/coverage_sabotage.tsv,
    side gpu: the first interior boundary one byte later), which moves the
    GPU cell and leaves the CPU cell. `names` is the pattern-name lookup. `text_ids` does not move under the trainer arm, and that is
    a measurement: the hostile text is plain ASCII, and a vocabulary trained
    on float32 bytes has no merge that applies to it, so a different
    vocabulary gives the same ids. `decoded` does not move under the trainer
    arm either, because a differently-encoded document still round trips.
    What guards those four is the recorded hash.

    The generic -D MOJOLEARN_HOST_SABOTAGE=1 reaches NOTHING in the
    tokenizer binding, which is why this family has its own defines at all;
    a set built with it alone leaves this cell where it found it."""
    T = ml.models.Tokenizer
    tk = ml.models.tokenizer
    raw = np.ascontiguousarray(X).tobytes()[:8192]
    v = ml.tokenizer.BpeVocabularyTrainer(vocab_size=320, min_frequency=2).train([raw])
    tokens = list(v.tokens)
    merges = [(tokens[a], tokens[b]) for a, b, _ in v.merges]
    text = b"IT'S 12345 caf\xc3\xa9 hello  world\r\n\n  x-y \t"
    bounds = np.concatenate([np.asarray(ml.models.tokenizer.pretokenize(text, p), dtype=np.int64)
                             for p in ("gpt2", "llama3", "qwen2")])
    known = sorted(tk.PATTERNS)
    names = np.asarray([known.index(ml.models.tokenizer.pattern_name(s))
                        for _, spellings in sorted(tk.PATTERNS.items()) for s in spellings]
                       + [-1 if tk.pattern_name("not a pattern") is None else 0], dtype=np.int64)
    # THE DOCUMENT IS THE FIXTURE'S OWN BYTES and the hostile text above is
    # not, and the difference cost this lane its fixture axis once. Encoding
    # only `text` (plain ASCII) through a vocabulary trained on float32 bytes
    # reaches NO merge -- every merge in that vocabulary is over high byte
    # values ASCII never carries -- so the ids were the raw bytes and `base`
    # and `ties` hashed the SAME cell, a983a295bf677e0b on both, measured
    # 2026-09-19 before this line existed. Ids that cannot move with the
    # fixture cannot move under the trainer's arm either, which is the
    # negative control this lane rests on. So the three id parts encode the
    # first 4,096 bytes of X (the `tokenizer` lane's own derivation), where
    # the merges apply, and `text` keeps the pre-tokenizer parts, where the
    # patterns differ.
    doc = np.ascontiguousarray(X).tobytes()[:4096]
    ids = {}
    for p in ("gpt2", "llama3", "qwen2"):
        ids[p] = np.asarray(T(tokens, merges, pattern=p).encode_bytes(doc), dtype=np.int32)
    gpt2 = T(tokens, merges, pattern="gpt2")
    text_ids = np.asarray(gpt2.encode_bytes(text), dtype=np.int32)
    decoded = np.frombuffer(gpt2.decode_bytes(ids["gpt2"].tolist()), dtype=np.uint8)
    cut = tk.pretokenize(text, "gpt2")
    pieces = [text[a:b] for a, b in zip(cut, cut[1:])]
    from mojolearn._tokenizer_synthetic import byte_to_char
    spelled = byte_to_char()
    eot, eot_id = "<|endoftext|>", len(tokens)

    def spell(bs):
        return "".join(spelled[b] for b in bs)

    def tokenizer_json(regex, model_over=None, **over):
        vocab = {spell(t): i for i, t in enumerate(tokens)}
        vocab[eot] = eot_id
        model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix=None,
                     end_of_word_suffix=None, fuse_unk=False, byte_fallback=False,
                     ignore_merges=False, vocab=vocab,
                     merges=[[spell(a), spell(b)] for a, b in merges])
        model.update(model_over or {})
        pre = ({"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                "use_regex": True} if regex is None else
               {"type": "Sequence", "pretokenizers": [
                   {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated",
                    "invert": False},
                   {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                    "use_regex": False}]})
        out = dict(version="1.0", truncation=None, padding=None,
                   added_tokens=[dict(id=eot_id, content=eot, single_word=False, lstrip=False,
                                      rstrip=False, normalized=False, special=True)],
                   normalizer=None, pre_tokenizer=pre, post_processor=None,
                   decoder={"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                            "use_regex": False},
                   model=model)
        out.update(over)
        return out

    def write(root, data):
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "tokenizer.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        return root

    with tempfile.TemporaryDirectory(prefix="ib-hf-tokenizer-") as d:
        plain = write(os.path.join(d, "gpt2"), tokenizer_json(None))
        llama = write(os.path.join(d, "llama3"), tokenizer_json(tk.PATTERNS["llama3"][0]))
        loaded = T.from_pretrained(plain)
        loaded_llama = ml.models.tokenizer.Tokenizer.from_pretrained(llama)
        json_ids = np.asarray(loaded.encode_bytes(doc), dtype=np.int32)
        str_ids = np.asarray(loaded.encode(text.decode("utf-8", "replace"),
                                           add_special_tokens=False), dtype=np.int32)
        marked = doc + eot.encode() + doc[:8]
        plain_ids = np.asarray(loaded.encode_bytes(marked, allow_special=False), dtype=np.int32)
        special_ids = np.asarray(loaded.encode_bytes(marked, allow_special=True), dtype=np.int32)
        specials = np.concatenate([plain_ids, special_ids])
        sp = write(os.path.join(d, "unigram"), tokenizer_json(None, {"type": "Unigram"}))
        bf = write(os.path.join(d, "bytefallback"), tokenizer_json(None, {"byte_fallback": True}))
        ms = write(os.path.join(d, "metaspace"),
                   tokenizer_json(None, pre_tokenizer={"type": "Metaspace",
                                                       "replacement": "▁"}))
        odd = write(os.path.join(d, "oddregex"), tokenizer_json("(?i:'zz)|\\p{L}+"))
        onlymodel = os.path.join(d, "onlymodel")
        os.makedirs(onlymodel, exist_ok=True)
        with open(os.path.join(onlymodel, "tokenizer.model"), "wb") as fh:
            fh.write(b"\0")
        flags = np.asarray([
            json_ids.tobytes() == ids["gpt2"].tobytes(),
            str_ids.tobytes() == text_ids.tobytes(),
            np.asarray(loaded_llama.encode_bytes(doc),
                       dtype=np.int32).tobytes() == ids["llama3"].tobytes(),
            loaded.pattern == "gpt2" and loaded_llama.pattern == "llama3",
            loaded.n_ranks == len(tokens) and loaded.n_vocab == len(tokens) + 1,
            [bytes(p) for p in loaded.pretokenize(text)] == pieces,
            loaded.decode_bytes(special_ids.tolist()) == marked,
            eot_id in special_ids.tolist() and eot_id not in plain_ids.tolist(),
            _hf_refused(lambda: T.from_pretrained(sp), "Unigram"),
            _hf_refused(lambda: T.from_pretrained(bf), "byte_fallback"),
            _hf_refused(lambda: T.from_pretrained(ms), "Metaspace"),
            _hf_refused(lambda: T.from_pretrained(odd), "not one of the known patterns"),
            _hf_refused(lambda: T.from_pretrained(onlymodel), "SentencePiece family"),
            _hf_refused(lambda: T(tokens, merges, pattern="gpt3"), "unknown pattern"),
            _hf_refused(lambda: tk.pretokenize(text, "gpt3"), "unknown pattern"),
            _hf_refused(lambda: gpt2.decode_bytes([eot_id + 99]), "outside"),
            ml.models.Tokenizer is tk.Tokenizer,
        ], dtype=np.int64)
    return _fit(dict(bounds=_h(bounds), names=_h(names), gpt2_ids=_h(ids["gpt2"]),
                     llama3_ids=_h(ids["llama3"]), qwen2_ids=_h(ids["qwen2"]),
                     text_ids=_h(text_ids), json_ids=_h(json_ids), specials=_h(specials),
                     decoded=_h(decoded), flags=_h(flags)),
                gpt2, lambda e: (np.asarray(e.encode_bytes(np.ascontiguousarray(Xh).tobytes()[:4096]),
                                            dtype=np.int32),))


#: The ids `hf-causal-lm` runs: 4 rows of 12 tokens from the fixture bytes,
#: modulo the fixtures' vocabulary, and 6 tokens decoded past them. Four
#: rows so the batch part has rows to split, and a length the prefix part
#: can cut at 1, 7 and 11.
HF_LM_BATCH, HF_LM_LEN, HF_LM_NEW = 4, 12, 6

#: The fixtures' vocabulary, the one every architecture in HF_ARCHITECTURES
#: is built at (`_causal_lm_fixtures._llama_config`); the ids are taken
#: modulo it so one id stream feeds all eight models.
HF_LM_VOCAB = 64


@lane("hf-causal-lm")
def _(ml, X, yc, yr, Xh=None):
    """`mojolearn.models.CausalLM`: a checkpoint directory loaded and RUN, on
    the column's own device.

    `device="auto"` is the public default and is what this lane passes, so
    the cell means what a user means by it: a GPU column assembles
    `TransformerBlock`/`Mamba1Block` and the training extension's embedding,
    RMS norm and head, and a CPU column assembles the same block classes on
    their CPU route and `_CpuPrimitives` over `_mojolearn_neural_host`. The claim is the one the package exists
    to make: the same checkpoint gives the same logits on every vendor.

    EIGHT MODELS, the rows of HF_ARCHITECTURES, each assembled from the
    package's own synthetic checkpoint (`_causal_lm_fixtures.family_fixture`,
    the same one `python -m mojolearn._verify_causal_lm` captures) written
    as two shards. They are not eight spellings of one thing: `llama` tied
    and untied differ in whether `head_name` is None and a `lm_head.weight`
    is read at all, `mistral` carries a sliding window, `qwen2` the three
    attention biases, `qwen3` the q/k norms, `phi3` the fused projections
    split by rows, and the two Mamba rows take the mamba1 and mamba2 block
    classes instead of the transformer.

    THE PARTS. `every` is all eight forwards over the same ids, concatenated
    in HF_ARCHITECTURES order: the part that says the assembly of each row
    is right. `logits` is the Llama row's forward alone, so a moved `every`
    can be attributed. `generate` is greedy decoding, the prompt as one
    prefill and every later token as one `step`; it is the only public entry
    where argmax ties are visible (`_argmax_last` breaks them to the lowest
    index, a scan with a strict `>`), and on the `ties` fixture that rule is
    REACHED. `step` is the decode logits alone. `params` hashes
    `parameters()` in CHECKPOINT-NAME order, which is the name mapping read
    back: a weight that landed under the wrong block key comes back under
    the wrong name and moves it.

    `flags` carries the STEP-AGAINST-PREFILL equality -- a fresh state, the
    first L-1 tokens prefilled, then one `step`, held bitwise against
    position L-1 of the one-shot forward -- which is the property a serving
    system rests on and which `--step-full` measures for the blocks. It is a
    flag and not an assertion so a build where it fails reads DIVERGENT
    rather than REFUSED. It also holds the refusals (`device="tpu"`, an
    unknown `weight_format`, `max_positions` past the config's own, a state
    allocated on another model, float ids, a `greedy=False` decode, a
    `max_tokens` past the capacity) and the re-export: `models.CausalLM`
    must BE `models.causal_lm.CausalLM`.

    THE WEIGHTS ARE NOT THE FIXTURE'S. They come from the fixtures module's
    LCG, the same bytes on every machine, because `wide` puts 1e4 in every
    cell and `denormal` puts subnormals there, and either one inside a
    softmax makes `CausalLM.__init__`'s finiteness check raise -- the cell
    would read REFUSED on every fixture but `base` and the lane would be
    measuring the fixture's magnitude rather than the arithmetic. WHAT THE
    FIXTURE MOVES here is the TOKEN IDS, so every fixture decodes a
    different sequence through the same weights.

    SABOTAGE. On a CPU column, `-D MOJOLEARN_HOST_SABOTAGE=1` on the neural
    host family (gemm_oracle's descending leaf, the arm `mlp`,
    `transformer` and the Mamba lanes read DIVERGENT under) moves the cell
    on every fixture: MEASURED on the M4, one core, `--repeats 2`, nine
    fixtures, 2026-09-19 (verification/records/identity/
    2026-09-19_models-namespace), `base` 13d9b4ba89461093 ->
    9b87625cbfe914f6, through `every`, `logits` and `step`, and
    the infer and batch columns move with it.

    THREE PARTS DO NOT MOVE UNDER IT. `params` cannot: those are the bytes
    the reader handed over, which no arithmetic touches. `flags` cannot
    either: the arm perturbs the fold on BOTH sides of the
    step-against-prefill comparison at once, so the equality survives it,
    and every other flag is a refusal no build define reaches.

    `generate` NOT MOVING IS A MEASUREMENT AND NOT A DESIGN, and it is the
    same finding `language-model-config`'s `next` part carries: the arm
    changes the fold ORDER, the resulting logit changes are far below the
    gap between the top two logits at every position of this fixture, and
    greedy decoding is an argmax, so the ids come out the same. A lane
    whose ONLY part were `generate` would be a lane that cannot fail under
    this arm; that is why the logits are hashed beside it."""
    from mojolearn import _causal_lm_fixtures as fx
    M = ml.models
    ids = _ids(X, HF_LM_BATCH, HF_LM_LEN, HF_LM_VOCAB)
    probe_ids = _ids(Xh, HF_LM_BATCH, HF_LM_LEN, HF_LM_VOCAB)
    A = ml.Array.from_buffer
    with tempfile.TemporaryDirectory(prefix="ib-hf-causal-lm-") as d:
        roots, models = [], []
        for arch, tied in HF_ARCHITECTURES:
            cfg, tensors = fx.family_fixture(arch, tied)
            root = fx._write_checkpoint(os.path.join(d, f"{arch}-{int(tied)}"), cfg, tensors)
            roots.append(root)
            # fp32_v1 BY NAME: this lane's references were recorded under it
            # (the inference default became fixed15_v1 on 2026-09-29; a
            # fixed15_v1 lane is owed, with its own four columns)
            models.append(ml.models.causal_lm.CausalLM.load(root, numeric_profile="fp32_v1"))
        every = np.concatenate([_hf_bytes(np.asarray(one.forward(A(ids)))) for one in models])
        llama, m = roots[0], models[0]
        mamba = models[-2]  # ("mamba", True): the tied head, no lm_head.weight
        logits = np.asarray(m.forward(A(ids)))
        gen = np.asarray(m.generate(A(ids), HF_LM_NEW), dtype=np.int32)
        state = m.allocate_state(HF_LM_BATCH, HF_LM_LEN)
        m.forward(A(np.ascontiguousarray(ids[:, :HF_LM_LEN - 1])), state)
        step = np.asarray(m.step(A(np.ascontiguousarray(ids[:, HF_LM_LEN - 1:])), state))
        params = np.concatenate([_hf_bytes(w) for _, w in sorted(m.named_parameters())])
        other = mamba.allocate_state(HF_LM_BATCH, HF_LM_LEN)
        flags = np.asarray([
            step.tobytes() == np.ascontiguousarray(logits[:, HF_LM_LEN - 1, :]).tobytes(),
            gen[:, :HF_LM_LEN].tobytes() == ids.tobytes(),
            all(one.unused_names == [] for one in models),
            m.plan.head_name is not None and mamba.plan.head_name is None,
            [one.device for one in models] == [m.device] * len(models),
            all(one.weight_format == "float32" for one in models),
            sorted(name for name, _ in m.named_parameters()) == sorted(m.plan.checkpoint_names()),
            [one.plan.kind for one in models]
            == ["transformer"] * 6 + ["mamba1", "mamba2"],
            _hf_refused(lambda: M.CausalLM.load(llama, device="tpu"), "device must be"),
            _hf_refused(lambda: M.CausalLM.load(llama, weight_format="fp8"), "weight_format must be"),
            _hf_refused(lambda: M.CausalLM.load(llama, max_positions=4096),
                        "max_position_embeddings"),
            _hf_refused(lambda: m.step(A(np.ascontiguousarray(ids[:, :1])), other),
                        "belongs to another model"),
            _hf_refused(lambda: m.forward(A(np.ascontiguousarray(ids.astype(np.float32)))),
                        "ids must be integer"),
            _hf_refused(lambda: m.generate(A(ids), 1, greedy=False), "greedy=True"),
            _hf_refused(lambda: m.allocate_state(HF_LM_BATCH, 10 ** 6), "max_tokens"),
            ml.models.CausalLM is ml.models.causal_lm.CausalLM,
        ], dtype=np.int64)
    return _fit(dict(every=_h(every), logits=_h(logits), generate=_h(gen), step=_h(step),
                     params=_h(params), flags=_h(flags)),
                m, lambda e: (np.asarray(e.forward(A(probe_ids))),))


@lane("cross-val")
def _(ml, X, yc, yr, Xh=None):
    """cross_val_score, which had no lane: three unshuffled folds of the
    sklearn-style boosting regressor (cross-validation clones through
    get_params, which the classical estimators do not implement), scored
    by the adapter's own score."""
    # lane verify-light-1, 2026-11-28: 2 trees a fold (was 8; the batch part refits every fold alone, about 15 fold
    # fits a cell, 20 s on the worst 0.9.0 Apple cell): the lane is the clone, the folds and the score, not the size
    scores = ml.model_selection.cross_val_score(_gbdt(ml.GradientBoostingRegressor, n_estimators=2, max_depth=4), X, yr, cv=3)
    return _fit(dict(scores=_h(np.asarray(scores, dtype=np.float64))))


@lane("cross-val-folds")
def _(ml, X, yc, yr, Xh=None):
    """THE FOLD PARTITION ITSELF, AND WHAT IT FAILS TO PIN
    (lane/data-ordering-determinism, 2026-09-16).

    Data ordering is link 3 of the reproducible-pipeline chain. For the
    neural path it is
    deliberately outside our boundary: the byte-LM trainer does not fetch or
    reorder a corpus and takes a caller-supplied `data_schedule` descriptor
    instead. Fold assignment looked like the one piece of data ordering that
    IS ours end to end, and no lane hashed it.

    It turned out to be ours only halfway, which is the finding this lane
    carries. `model_selection._default_folds` NEVER READS X. The stratified
    branch is a function of the label sequence; the KFold branch is a function
    of `len(y)` alone, its folds being contiguous blocks of positions. So the
    four fold-index parts below CANNOT MOVE under a row permutation that
    preserves the label sequence, and the KFold two cannot move under any
    permutation at all, while the rows the estimator is fitted on change
    completely. Measured on 2048 rows, both classes 1024, 1010 label runs: a
    within-class rotation of all 2048 rows moved 0 of 4 index hashes and 4 of
    4 content hashes. That is why `content` is a part and not a comment.

    `descriptor` is the repair: `model_selection.split_descriptor` hashes X and
    y IN ARRIVAL ORDER beside the fold assignment, so a reproduction recipe has
    something that moves when the order does. It is the cross-validation
    analogue of `data_schedule`, and like `data_schedule` it records what is
    outside the boundary rather than pretending to control it.

    The `cross-val` lane above hashes the SCORES of a fitted boosting
    regressor. It would move if the folds moved, so it covers the fold
    assignment BY ARGUMENT; what it cannot do is say so anywhere a reader can
    check, because it needs a GPU or a host binding to produce a cell at all
    and reads REFUSED on a CPU-only install (`gather_rows_bytes`, measured
    2026-09-16). The fold-reference arm is Python over labels and split count.
    The descriptor arm now uses core's native CPU fold helpers through
    split_descriptor; it therefore needs a core host binding on a CPU-only
    wheel. Neither arm exercises GPU arithmetic.

    `partition` is a HASHED part and not an assertion, for the tokenizer lane's
    reason: a raise reads REFUSED, which the owed check does not count as a
    catch, while a hash that moves is a catch. It is 1 when every fold is
    nonempty, train and test are disjoint, train is exactly the complement, and
    the test blocks hold every row exactly once.

    NEGATIVE CONTROL: MOJOLEARN_FOLD_ORDER_SABOTAGE=1 with
    MOJOLEARN_HOST_ALLOW_SABOTAGE=1 rotates the row-to-fold assignment by one.
    Every invariant `partition` tests still passes and every fold keeps its
    size; only the assignment differs. So `partition` stays 1 and the four fold
    hashes MOVE. MEASURED both ways on 2026-09-16: with the switch defined and
    never called (the state this lane was found in) the arm is INERT and all
    nine parts hold still, which is a check that cannot fail; with it wired
    into `_default_folds` all eight order parts move and `partition` holds."""
    ms = ml.model_selection
    n = 2048
    Xn = np.ascontiguousarray(X[:n])
    parts, ok = {}, 1
    for tag, labels, clf in (("strat", np.ascontiguousarray(yc[:n]).tolist(), True),
                             ("kfold", np.ascontiguousarray(yr[:n]).tolist(), False)):
        for splits in (3, 5):
            # the product's route: cross_val_score's default folds for
            # cv=None or an integer are bindings/msel_split_door.mojo
            # `msel_default_folds` (the core fold helpers, the sabotage
            # control included), which the public
            # `model_selection.default_folds` returns: the native owner's
            # `family_msel_default_folds` operation, the same function
            # msel_fold_source calls (the Python definition the fold tests
            # hold it to stays mojolearn/tests/_fold_reference.py). Not
            # `check_cv(...).split`: that is StratifiedKFold's split, a
            # different assignment without the msel sabotage arm.
            folds = [(a.tolist(), b.tolist()) for a, b in ms.default_folds(labels, splits, classifier=clf)]
            train = [np.asarray(a, dtype=np.int64) for a, _ in folds]
            test = [np.asarray(b, dtype=np.int64) for _, b in folds]
            parts[f"{tag}{splits}"] = _h(*(train + test))
            # WHAT THE INDEX HASH MISSES: the rows themselves, in the order the
            # estimator is handed them.
            parts[f"{tag}{splits}content"] = _h(*[Xn[b] for b in test])
            if (len(folds) != splits
                    or any(a.size == 0 or b.size == 0 for a, b in zip(train, test))
                    or any(np.intersect1d(a, b).size for a, b in zip(train, test))
                    or any(a.size + b.size != n for a, b in zip(train, test))
                    or not np.array_equal(np.sort(np.concatenate(test)),
                                          np.arange(n, dtype=np.int64))):
                ok = 0
    parts["partition"] = _h(np.int64(ok))
    # Only classifier metadata is needed; no estimator is fitted. Use an
    # admitted native type rather than a Python estimator-protocol stand-in.
    # The descriptor does not hash the estimator or its numeric mode.
    d = ms.split_descriptor(Xn, np.ascontiguousarray(yc[:n]),
                            estimator=ml.LogisticRegression(numeric_mode="identical"), cv=5)
    parts["descriptor"] = _h(np.frombuffer(
        "|".join(f"{k}={d[k]}" for k in sorted(d)).encode("ascii"), dtype=np.uint8))
    return _fit(parts)


# ---------------------------------------------------------------- lanes (2026-09-14 evening, workstream D, the doors)
# The eight families that had oracles and no door (the claim-surface census,
# section 4) plus the six training primitives and the KMeans arms, given
# bindings and classes on lane/expose-d; the lane bodies were written there
# as separate files and merged here by the harness's owner
# without changing their arithmetic. Every derived input follows the
# fixed-order host rule (`_affinity`, `_hw`, `_ids`, `_seq`).

def _cauchy_spd(P):
    Q = P.astype(np.float64)
    d2 = np.zeros((Q.shape[0], Q.shape[0]), dtype=np.float64)
    for j in range(Q.shape[1]):
        c = Q[:, j]
        d2 += (c[:, None] - c[None, :]) ** 2
    A = 1.0 / (1.0 + d2)
    A[np.arange(Q.shape[0]), np.arange(Q.shape[0])] += 1.0
    return np.ascontiguousarray(A.astype(np.float32))


@lane("cholesky")
def _(ml, X, yc, yr, Xh=None):
    """Cholesky (python/mojolearn/_cholesky_impl.py) through _mojolearn_gp:
    potrf, logdet and potrs on a 256 x 256 Cauchy-kernel SPD matrix at the
    profile's pinned ridge. The GP lane already covers the same kernels
    behind a kernel matrix; this lane covers the door and the bare solve."""
    A = _cauchy_spd(X[:256, :4])
    c = ml.Cholesky().fit(A)
    assert c.info_ == 0, "cholesky lane: the Cauchy matrix did not factor (info=%d)" % c.info_
    B = np.ascontiguousarray(np.stack([yr[:256], yr[256:512]], 1).astype(np.float32))
    return _fit(dict(L=_h(c.L_), logdet=_h(np.float64(c.logdet_)), info=_h(np.int64(c.info_)),
                     nb=_h(np.int64(c.nb_)), jitter=_h(np.float32(c.jitter_)), solve=_h(c.solve(B))),
                c, lambda e: (e.solve(np.ascontiguousarray(Xh[:256, :2])),))


@lane("kernel-ridge")
def _(ml, X, yc, yr, Xh=None):
    """KernelRidge (python/mojolearn/kernel_methods.py) at the rbf kernel:
    the kernel matrix, the ridge, potrf and potrs, and the identical GEMM
    at OP_NN in predict. Train hashes dual_coef_ and the predictions on
    the training rows; infer predicts 64 held-out rows; the model column
    is n/a:no-save. vendor_used() reads the binding's compiled vendor
    (kernel_methods_vendor through the native mode metadata: the GPU binding
    on a device column, the host binding's GPU-named export on the CPU
    column); the string differs per column by design, so it is checked
    against the selected backend, never hashed."""
    m = ml.KernelRidge(alpha=0.1, kernel="rbf", gamma=0.5).fit(X[:256, :4], yr[:256])
    if m.vendor_used() != _side_vendor(ml):
        raise AssertionError("KernelRidge.vendor_used disagrees with the selected side")
    return _fit(dict(dual=_h(m.dual_coef_), info=_h(np.int64(m.info_)), predict=_h(m.predict(X[256:320, :4]))),
                m, lambda e: (e.predict(Xh[:64, :4]),))


@lane("nystroem")
def _(ml, X, yc, yr, Xh=None):
    """Nystroem at the rbf kernel with 32 components of 256 rows: the
    device permutation (km_basis_indices), the basis kernel, the Jacobi
    eigensolver with its sweep count, the sign flip, the clip and the
    transposed normalization (DEVIATION 1674). Train hashes every model
    array the estimator carries; infer transforms 64 held-out rows."""
    m = ml.Nystroem(kernel="rbf", gamma=0.5, n_components=32, random_state=7).fit(X[:256, :4])
    return _fit(dict(components=_h(m.components_), indices=_h(m.component_indices_), normalization=_h(m.normalization_),
                     eigenvalues=_h(m.eigenvalues_), eigenvectors=_h(m.eigenvectors_), sweeps=_h(np.int64(m.sweeps_)),
                     transform=_h(m.transform(X[256:320, :4]))),
                m, lambda e: (e.transform(Xh[:64, :4]),))


def _kernel_variant(ml, X, yr, Xh, family, kernel):
    # Fixed power-of-two input scaling keeps the polynomial matrix bounded
    # while preserving fixture ties and denormal/FTZ distinctions.
    x = np.ascontiguousarray(X[:48, :4] * np.float32(0.125))
    test = np.ascontiguousarray(X[48:64, :4] * np.float32(0.125))
    held = np.ascontiguousarray(Xh[:64, :4] * np.float32(0.125))
    kw = dict(kernel=kernel, gamma=0.5, coef0=0.25, degree=3)
    if family == "kernel-ridge":
        m = ml.KernelRidge(alpha=64.0, **kw).fit(x, yr[:48])
        return _fit(dict(dual=_h(m.dual_coef_), info=_h(np.int64(m.info_)),
                         predict=_h(m.predict(test))), m, lambda e: (e.predict(held),))
    m = ml.Nystroem(n_components=8, random_state=7, **kw).fit(x)
    return _fit(dict(components=_h(m.components_), indices=_h(m.component_indices_),
                     normalization=_h(m.normalization_), eigenvalues=_h(m.eigenvalues_),
                     eigenvectors=_h(m.eigenvectors_), sweeps=_h(np.int64(m.sweeps_)),
                     transform=_h(m.transform(test))), m, lambda e: (e.transform(held),))


@lane("kernel-ridge-poly")
def _(ml, X, yc, yr, Xh=None):
    return _kernel_variant(ml, X, yr, Xh, "kernel-ridge", "poly")


@lane("kernel-ridge-sigmoid")
def _(ml, X, yc, yr, Xh=None):
    return _kernel_variant(ml, X, yr, Xh, "kernel-ridge", "sigmoid")


@lane("kernel-ridge-laplacian")
def _(ml, X, yc, yr, Xh=None):
    return _kernel_variant(ml, X, yr, Xh, "kernel-ridge", "laplacian")


@lane("nystroem-poly")
def _(ml, X, yc, yr, Xh=None):
    return _kernel_variant(ml, X, yr, Xh, "nystroem", "poly")


@lane("nystroem-sigmoid")
def _(ml, X, yc, yr, Xh=None):
    return _kernel_variant(ml, X, yr, Xh, "nystroem", "sigmoid")


@lane("nystroem-laplacian")
def _(ml, X, yc, yr, Xh=None):
    return _kernel_variant(ml, X, yr, Xh, "nystroem", "laplacian")


@lane("rbf-sampler")
def _(ml, X, yc, yr, Xh=None):
    """RBFSampler with 64 random Fourier features over the 16 fixture
    columns: the Philox draws (weights and offsets), sigma and scale, and
    the identical GEMM at OP_NN plus cos in transform. The fit reads only
    n_features, so the train column's draws are the same on every fixture
    and only the transform moves with the data."""
    m = ml.RBFSampler(gamma=0.5, n_components=64, random_state=1).fit(X)
    return _fit(dict(weights=_h(m.random_weights_), offset=_h(m.random_offset_),
                     sigma=_h(np.float32(m.sigma_)), scale=_h(np.float32(m.scale_)), transform=_h(m.transform(X[:256]))),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("gmm")
def _(ml, X, yc, yr, Xh=None):
    """GaussianMixture (python/mojolearn/mixture.py), full covariance,
    four components, init through the identity-certified k-means. Train
    hashes every model array plus n_iter_, converged_ and lower_bound_
    (the estimator's header: part of the card); infer scores and labels
    64 held-out rows; the model column is n/a:no-save."""
    m = ml.GaussianMixture(n_components=4, max_iter=30, random_state=3).fit(X[:6000, :4])
    return _fit(dict(weights=_h(m.weights_), means=_h(m.means_), covariances=_h(m.covariances_),
                     precisions=_h(m.precisions_cholesky_), logdet=_h(m.log_det_chol_),
                     n_iter=_h(np.int64(m.n_iter_)), converged=_h(np.int64(int(m.converged_))),
                     lower_bound=_h(np.float32(m.lower_bound_)),
                     labels=_h(m.predict(X[:6000, :4])), proba=_h(m.predict_proba(X[:256, :4]))),
                m, lambda e: (e.score_samples(Xh[:64, :4]), e.predict(Xh[:64, :4]), e.predict_proba(Xh[:64, :4])))


@lane("gmm-random-init")
def _(ml, X, yc, yr, Xh=None):
    """The same fit under init_params='random' (position-mapped Philox
    responsibilities, DEVIATION 1733), the other implemented init."""
    m = ml.GaussianMixture(n_components=4, max_iter=30, random_state=3, init_params="random").fit(X[:6000, :4])
    return _fit(dict(weights=_h(m.weights_), means=_h(m.means_), covariances=_h(m.covariances_),
                     n_iter=_h(np.int64(m.n_iter_)), lower_bound=_h(np.float32(m.lower_bound_)),
                     labels=_h(m.predict(X[:6000, :4]))),
                m, lambda e: (e.score_samples(Xh[:64, :4]),))


def _gmm_sample_lane(init_params):
    def body(ml, X, yc, yr, Xh=None):
        m = ml.GaussianMixture(n_components=4, max_iter=30, random_state=3, init_params=init_params).fit(X[:6000, :4])
        xs, ys = m.sample(256)
        _same_bytes("sample(256) X", xs, "sample(256) X again", m.sample(256)[0])
        return _fit(dict(sample_X=_h(xs), sample_y=_h(ys)), m, lambda e: tuple(e.sample(1024)))
    body.__doc__ = (f"GaussianMixture.sample (2026-09-15) on the gmm{'' if init_params == 'kmeans' else '-random-init'} "
                    "lane's fit: train hashes sample(256), held to a second call bit for bit; infer hashes "
                    "sample(1024). Position-mapped Philox draws (DEVIATION 2791) through precisions_cholesky_ "
                    "(DEVIATION 2792). A separate lane so the gmm lanes' recorded cells do not move.")
    return body


lane("gmm-sample")(_gmm_sample_lane("kmeans"))
lane("gmm-random-init-sample")(_gmm_sample_lane("random"))


@lane("hdbscan")
@floor(rows=(4000, "the Boruvka round count this lane HASHES holds at 5 down to 4000 rows and falls to 4 "
                   "below it, measured across 6000/4000/3000/2000/1500/1000/750 (2026-09-16, "
                   "lane/identity-fixtures-light), and the fifth merge round is where a divergence first "
                   "shows. Detection is unchanged at 4000: the resolution ladder reads 1e-7 at 4000 and "
                   "at 6000 (the shrink-blindness audit)."))
def _(ml, X, yc, yr, Xh=None):
    """HDBSCAN (python/mojolearn/hdbscan.py), cuML's runner path at its
    defaults with excess-of-mass selection: the core distances, the
    Boruvka MST, single linkage, the condensed tree and the labels.
    Train hashes the labels, the core distances and the four integers the
    fit reports (cluster, outlier, Boruvka round and condensed cluster
    counts); the integer stages are where a divergence first shows.
    The fit keeps prediction_data (2026-09-15), which moves no train byte;
    infer is approximate_predict's labels and probabilities on 256
    held-out rows (hdbscan.pyx:1264, predict.cuh:220-262), then
    membership_vector on the same rows and all_points_membership_vectors
    (hdbscan.pyx:1180, :1114, soft_clustering.cuh:385-627, DEVIATION 1616)."""
    # 4000 rows, not 6000 (2026-09-16, lane/identity-fixtures-light). The row
    # count is a fixture size, not a claim, and 6000 was inherited from the
    # dbscan lane rather than chosen. MEASURED across 6000/4000/3000/2000/
    # 1500/1000/750: the Boruvka round count, which this lane HASHES, holds at
    # 5 down to 4000 and falls to 4 at 3000, so 4000 is the smallest size that
    # still reaches the fifth merge round. Below it the lane would hash a
    # structurally different fit. Costs 2.9 s instead of 6.4 s to build.
    rows = 4000                                  # FLOORED, see @floor above
    m = ml.HDBSCAN(min_cluster_size=5, prediction_data=True).fit(X[:rows, :4])
    return _fit(dict(labels=_h(m.labels_), core=_h(m.core_distances_),
                     counts=_h(np.asarray([m.n_clusters_, m.n_outliers_, m.n_boruvka_rounds_, m.n_condensed_clusters_], dtype=np.int64))),
                m, lambda e: tuple(ml.hdbscan.approximate_predict(e, Xh[:256, :4]))
                + (ml.hdbscan.membership_vector(e, Xh[:256, :4]), ml.hdbscan.all_points_membership_vectors(e)))


@lane("hdbscan-leaf")
@floor(rows=(2000, "leaf selection holds its fifth Boruvka round down to 2000 rows and loses it below, "
                   "measured across 6000/4000/3000/2000/1500/1000/750 (2026-09-16, "
                   "lane/identity-fixtures-light); the resolution ladder reads 1e-7 at 2000 and at 6000 "
                   "(the shrink-blindness audit), so the cut cost no "
                   "detection and the round count is what sets the floor."))
def _(ml, X, yc, yr, Xh=None):
    """The same fit under cluster_selection_method='leaf' with
    min_samples below min_cluster_size and allow_single_cluster, the
    other selection arm and the two knobs that change which condensed
    clusters become labels."""
    # 2000 rows, not 6000 (2026-09-16, lane/identity-fixtures-light), by the
    # same measurement as the hdbscan lane above. The leaf arm holds its
    # Boruvka round count at 5 all the way down to 2000 and falls to 4 at
    # 1500, so 2000 is its floor; it keeps 19 clusters and 37 condensed
    # clusters there, a structure with plenty left to disagree about. Costs
    # 0.7 s instead of 6.2 s to build.
    rows = 2000                                  # FLOORED, see @floor above
    m = ml.HDBSCAN(min_cluster_size=8, min_samples=3, cluster_selection_method="leaf", allow_single_cluster=True,
                   prediction_data=True).fit(X[:rows, :4])
    return _fit(dict(labels=_h(m.labels_), core=_h(m.core_distances_),
                     counts=_h(np.asarray([m.n_clusters_, m.n_outliers_, m.n_boruvka_rounds_, m.n_condensed_clusters_], dtype=np.int64))),
                m, lambda e: tuple(ml.hdbscan.approximate_predict(e, Xh[:256, :4]))
                + (ml.hdbscan.membership_vector(e, Xh[:256, :4]), ml.hdbscan.all_points_membership_vectors(e)))


@lane("bootstrap")
def _(ml, X, yc, yr, Xh=None):
    """resample.bootstrap over the first 1024 values of yr, 1024
    replicates: the Philox index map, the per-replicate folds (mean,
    std), the segmented sort (quantile), the paired two-column statistics
    (pearson, diff_means), the percentile and basic intervals and the
    standard error. Every distribution and every scalar is hashed; the
    r_first slice equality is asserted, as the surface promises it.

    The two SORTED statistics (quantile, trimmed_mean) are bounded by
    RESAMPLE_MAX_SORT_CELLS (1 << 22, resample/checks/statistics.mojo);
    at 2048 replicates of 4096 values the lane read REFUSED by name on
    every vendor (2026-09-14 night). 1024 * 1024 = 1 << 20 is inside it."""
    # 1024 values and 1024 replicates, not 4096 and 2048 (2026-11-05,
    # lane/slow-verification-lanes). Branch reasons: each replicate's fold is
    # one RESAMPLE_TPB = 256 block (resample/estimator.mojo:173), so 1024
    # draws still give every thread four; the segmented sort's SORT_BLOCK is
    # 512 (core/segmented_sort.mojo:98), so a 1024-draw replicate segment and
    # the 1024-replicate sorted_distribution each still span two sort blocks;
    # the r_first slice below is unchanged. The cost is n_resamples * n.
    rs = ml.resample
    x = np.ascontiguousarray(yr[:1024])
    two = np.ascontiguousarray(np.stack([yr[:1024], X[:1024, 3]], 1).astype(np.float32))
    parts = {}
    for name, kw in (("mean", dict(data=x, statistic="mean")),
                     ("std", dict(data=x, statistic="std", method="basic")),
                     ("quantile", dict(data=x, statistic="quantile", q_or_prop=0.25, alternative="less")),
                     ("trimmed", dict(data=x, statistic="trimmed_mean", q_or_prop=0.1, alternative="greater")),
                     ("pearson", dict(data=two, statistic="pearson")),
                     ("diff", dict(data=two, statistic="diff_means", method="basic"))):
        n_resamples = 1024
        b = rs.bootstrap(n_resamples=n_resamples, random_state=3, **kw)
        parts[name] = _h(b.distribution, b.sorted_distribution,
                         np.asarray([b.point_estimate, b.standard_error, b.confidence_interval[0], b.confidence_interval[1]], dtype=np.float64),
                         np.asarray([b.order_low, b.order_high], dtype=np.int64))
    whole = np.asarray(rs.bootstrap(x, n_resamples=1024, random_state=3).distribution)
    part = np.asarray(rs.bootstrap(x, n_resamples=512, random_state=3, r_first=256).distribution)
    assert np.array_equal(whole[256:768].view(np.uint32), part.view(np.uint32)), "bootstrap lane: r_first slice is not bit-identical"
    parts["r_first"] = _h(part)
    return _fit(parts)


@lane("permutation-test")
def _(ml, X, yc, yr, Xh=None):
    """resample.permutation_test between the fixture's two label groups
    of yr (the first 512 rows of each), 2048 permutations, three
    alternatives: the pooled Philox permutation map, the between-group
    fold and the conservative p-value (DEVIATION 1702). 512 rows per group
    (the pooled sample was bounded at 1024 = PERM_MAX_POOLED until the
    radix-select kernel lifted it on 2026-10-02; the fixture is kept)."""
    rs = ml.resample
    a = np.ascontiguousarray(yr[:4096][yc[:4096] == 0][:512])
    b = np.ascontiguousarray(yr[:4096][yc[:4096] == 1][:512])
    if a.size < 8 or b.size < 8:
        a, b = np.ascontiguousarray(yr[:512]), np.ascontiguousarray(yr[512:1024])
    parts = {}
    for alt in ("two-sided", "less", "greater"):
        p = rs.permutation_test(a, b, statistic="diff_means", n_resamples=2048, random_state=3, alternative=alt)
        parts[alt] = _h(p.null_distribution, np.asarray([p.statistic, p.pvalue], dtype=np.float64),
                        np.asarray([p.count_less, p.count_greater], dtype=np.int64))
    return _fit(parts)


@lane("monte-carlo")
def _(ml, X, yc, yr, Xh=None):
    """resample.monte_carlo_integrate, the three compiled integrands over
    a box whose corners come from the fixture's first two column minima
    and maxima (host min and max, exact), 65536 draws: the position-mapped
    Philox points and the chunked pinned fold. The closed forms are
    hashed beside the estimates."""
    rs = ml.resample
    lo = [float(np.min(X[:, 0])), float(np.min(X[:, 1]))]
    hi = [float(np.max(X[:, 0])), float(np.max(X[:, 1]))]
    if not (hi[0] > lo[0] and hi[1] > lo[1]):
        lo, hi = [0.0, 0.0], [1.0, 2.0]
    parts = {}
    for f in ("const", "sum", "product"):
        r = rs.monte_carlo_integrate(f, lo, hi, 65536, random_state=1)
        parts[f] = _h(np.asarray([r.integral, r.mean, r.volume, r.closed_form], dtype=np.float64))
    return _fit(parts)


@lane("ordered-gradient-sum")
def _(ml, X, yc, yr, Xh=None):
    """Public ordered shard reduction: preserve shard order and input bytes.

    Normal finite Float32 values keep the independent NumPy left-fold oracle
    outside FTZ subtleties. The first element cancels 2**100, so a balanced
    reduction returns zero where the required left fold returns three.
    """
    # Through the lane's `ml` (the device view), never an import of the
    # package (vdv-fragfix). Two-sided (lane ogs-cpu, 2026-11-24): the view
    # passes device="cpu" (the CPU fold, core/ordered_gradient_sum_host.mojo)
    # and device="gpu" (the GPU pair fold); both are held to the same NumPy
    # left-fold oracle and their digests to their columns.
    ordered_sum_gradients = ml.parallel_training.ordered_sum_gradients
    seed = np.where(X[:4, :8] >= 0, np.float32(1), np.float32(-1))
    shards = [[np.ascontiguousarray(seed * np.float32(i + 1)),
               np.array([i, -i, i + 1], dtype=np.float32)] for i in range(4)]
    for shard, value in zip(shards, (2.0**100, 1.0, -(2.0**100), 3.0)):
        shard[0][0, 0] = np.float32(value)
    before = [[a.tobytes() for a in shard] for shard in shards]
    expected = [a.copy() for a in shards[0]]
    for shard in shards[1:]:
        expected = [np.add(a, b, dtype=np.float32) for a, b in zip(expected, shard)]
    # Native product execution accepts concrete shard containers without invoking
    # Python iteration hooks. Keep the same shard order and numerical oracle.
    got = ordered_sum_gradients(shards)
    if len(got) != len(expected):
        raise AssertionError("ordered gradient sum lost a tensor")
    mismatch = False
    for actual, wanted in zip(got, expected):
        actual = np.asarray(actual)
        if actual.shape != wanted.shape or actual.dtype != wanted.dtype:
            raise AssertionError("ordered gradient sum changed tensor shape or dtype")
        mismatch |= actual.tobytes() != wanted.tobytes()
    if before != [[a.tobytes() for a in shard] for shard in shards]:
        raise AssertionError("ordered gradient sum mutated its inputs")
    parts = dict(gradients=_h(*(np.asarray(a) for a in got)))
    if mismatch:
        raise NumericalMismatch("ordered gradient sum differs from Float32 left fold", parts)
    return _fit(parts)


#: The (T, A) pairs `grad-accumulation` asks `accumulation_is_aligned`, one
#: per side of clause 9.2: a divisible split, an indivisible one, A = 1 (no
#: split at all), A = T (one token per microbatch) and a split with more
#: microbatches than tokens. The answers are the binding's, not Python's.
ACCUM_SPLITS = ((1024, 4), (1024, 3), (1024, 1), (1024, 1024), (12, 5), (7, 7), (100, 8))


@lane("grad-accumulation")
def _(ml, X, yc, yr, Xh=None):
    """GRADIENT ACCUMULATION by its public names: `training.accumulate_grads`
    and `training.accumulation_is_aligned` (optimizer contract clause 9.2).
    Lane lane/laneless-public-classes, 2026-09-19.

    WHAT IT IS. A step too large for one device is run as A microbatches and
    their weight gradients combined. Clause 9.2 says the combination is a
    BALANCED TREE in ascending microbatch index -- `ftz(ftz(x) + ftz(y))` at
    every node, never a running sum -- so that the combined bits are the
    unsplit step's bits, and `accumulation_is_aligned(T, A)` is the
    predicate that says for which (T, A) that holds. Both are native:
    `accumulate` and `accumulation_is_aligned` in the training binding,
    `training/host/samba_ops_oracle.mojo::host_samba_accumulate` on the CPU
    column. Until this lane the pair was reached only by the opt-in
    `--batch-grad` part, which no default record carries, so no column in
    any record held either of them.

    THE PARTS. `combined` is `accumulate_grads` over A = 4 microbatches of
    three tensors of different shapes, values cut from the fixture; the
    first element of the first tensor is DELIBERATELY NONZERO (see the
    sabotage note). `single` is the same call at A = 1, the no-split arm,
    which the contract says is `ftz` of the input. `unaligned` is the same
    microbatches with `tokens=None`, the explicit no-claim form, which must
    still be the same tree. `pairs` is a second shape set passed as bare
    arrays rather than lists, because `accumulate_grads` returns an array
    for an array input and a list for a list input and a caller can tell
    them apart. `aligned` is `accumulation_is_aligned` over ACCUM_SPLITS,
    the BINDING's answers as integers. `flags` holds the refusals the
    function owes by name: an empty microbatch list, a ragged tensor count,
    a shape that differs between microbatches and tokens < 1.

    SABOTAGE. `-D MOJOLEARN_HOST_SABOTAGE=1` on the training family reaches
    `host_samba_accumulate`, whose arm sets the FIRST combined element to
    0.0 (`training/host/samba_ops_oracle.mojo`: pairwise addition has no
    fold-order fault, so the arm corrupts a value). That arm is INERT on any
    fixture whose first combined element is already zero, which is why this
    lane builds its microbatches so that element is not, and the `+ 1.0`
    below is the whole of that defence. MEASURED, which is why it is there:
    `X[0, 0]` is exactly 0.0 on `denormal_ftz` and a subnormal that flushes
    to 0.0 on `denormal`, so microbatches cut straight from the fixture
    would have combined to 0.0 in that element and the arm -- which WRITES
    0.0 there -- would have left the cell exactly where it found it on two
    of the nine fixtures. A negative control that cannot fail on a fixture
    is not a negative control on that fixture.

    MEASURED on the M4, one core, `--repeats 2`, ALL NINE FIXTURES
    (`verification/records/identity/2026-09-19_laneless-public-classes/`):
    9 of 9 cells move (`base` 7914bf0b244d9142 -> c18d7abf3e2a978e), through
    `combined`, `unaligned` and `pairs`.

    THREE PARTS DO NOT MOVE UNDER IT, each for its own reason and none of
    them a defect. `single` is the A = 1 call, which `host_samba_accumulate`
    answers from an EARLY RETURN above the arm (`if a == 1`, the flushed
    input), so no define placed at the end of the fold can reach it; it is
    kept because A = 1 is the no-split boundary a caller passes when
    accumulation is configured off, and a defect in that branch would move
    it. `aligned` and `flags` are integers out of a predicate and a set of
    refusals with no float fold near them, so no arithmetic arm can reach
    them either; what guards those is the recorded hash itself, which reads
    DIVERGENT on every column at once if the predicate's answer changes."""
    T = ml.training
    base = np.ascontiguousarray(X[:16, :8]).astype(np.float32)
    # Three tensors per microbatch, four microbatches. `+ 1.0` keeps the
    # FIRST element of the first tensor away from zero on every fixture,
    # which is the only thing that makes the family's arm reach this cell.
    micro = [[np.ascontiguousarray(base * np.float32(k + 1) + np.float32(1.0)),
              np.ascontiguousarray(base[:4, :3] - np.float32(k)),
              np.array([k + 1, -(k + 1), 2 * k + 1], dtype=np.float32)]
             for k in range(4)]
    combined = T.accumulate_grads(micro, 1024)
    single = T.accumulate_grads([micro[0]], 1024)
    unaligned = T.accumulate_grads(micro, None)
    # arrays in, one array out (the shape a caller can tell from a list)
    flat = [np.ascontiguousarray(base * np.float32(k + 1) + np.float32(1.0)) for k in range(4)]
    pairs = T.accumulate_grads(flat, 1024)
    aligned = np.array([T.accumulation_is_aligned(t, a) for t, a in ACCUM_SPLITS], dtype=np.int64)

    def _refuses(fn, text):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            return text in str(exc)
        return False

    flags = np.array([
        _refuses(lambda: T.accumulate_grads([], 1024), "no microbatches"),
        _refuses(lambda: T.accumulate_grads([micro[0], micro[1][:2]], 1024), "tensors"),
        _refuses(lambda: T.accumulate_grads([micro[0], [micro[1][0][:4]] + micro[1][1:]], 1024), "shape"),
        _refuses(lambda: T.accumulate_grads(micro, 0), "tokens must be >= 1"),
        len(combined) == 3, len(single) == 3,
        # an array input returns one array, a list input a list of arrays
        not isinstance(pairs, list),
        isinstance(combined, list),
    ], dtype=np.int64)
    return _fit(dict(combined=_h(*(np.asarray(a) for a in combined)),
                     single=_h(*(np.asarray(a) for a in single)),
                     unaligned=_h(*(np.asarray(a) for a in unaligned)),
                     pairs=_h(np.asarray(pairs)),
                     aligned=_h(aligned), flags=_h(flags)))


@lane("training-primitives")
def _(ml, X, yc, yr, Xh=None):
    """embedding_forward/backward (the gather and the run-sorted fold),
    rms_norm_forward/backward, linear_forward/backward (the identical
    GEMM at OP_NT and the two backward products). Every output hashed;
    the probe runs the three forwards on a held-out slab."""
    T = ml.training
    V, D, N, K = 64, 32, 64, 16
    w_emb = _hw((V, D), "prim:emb", -0.25, 0.25)
    ids = (_ids(X, 1, N).reshape(N) % V).astype(np.int32)
    x = np.ascontiguousarray(_seq(X, 1, N, D).reshape(N, D))
    g = np.ascontiguousarray(np.abs(_hw((D,), "prim:rms", 0.5, 1.5)))
    w_lin = _hw((K, D), "prim:lin", -0.25, 0.25)
    dy = _hw((N, D), "prim:dy", -1.0, 1.0)
    dc = _hw((N, K), "prim:dc", -1.0, 1.0)
    emb = T.embedding_forward(w_emb, ids)
    demb = T.embedding_backward(dy, ids, V)
    rms = T.rms_norm_forward(x, g, 1e-5)
    dx, dg = T.rms_norm_backward(dy, x, g, 1e-5)
    lin = T.linear_forward(x, w_lin)
    da, dw = T.linear_backward(dc, x, w_lin)
    parts = dict(emb=_h(np.asarray(emb)), demb=_h(np.asarray(demb)), rms=_h(np.asarray(rms)),
                 drms=_h(np.asarray(dx), np.asarray(dg)), lin=_h(np.asarray(lin)), dlin=_h(np.asarray(da), np.asarray(dw)))
    xh = np.ascontiguousarray(_seq(Xh, 1, N, D).reshape(N, D))
    idh = (_ids(Xh, 1, N).reshape(N) % V).astype(np.int32)
    return _fit(parts, T, lambda e: (np.asarray(e.embedding_forward(w_emb, idh)), np.asarray(e.rms_norm_forward(xh, g, 1e-5)),
                                     np.asarray(e.linear_forward(xh, w_lin))))


@lane("ivf")
def _(ml, X, yc, yr, Xh=None):
    """IVFIndex (python/mojolearn/_ivf_impl.py), cuVS ivf_flat build plus
    search under one card: the coarse k-means quantizer, the CSR list
    layout, the probe selection and the per-list distance tiles. 16 lists
    and 4 probes over an index of 4096 rows, so the probe set is a real
    subset; 64 queries. Train hashes the distances, the original row ids
    (the tie class: ids diverging while distances agree) and the
    per-query candidate counts. The index does not cross, so the model
    column is n/a:no-save; the probe searches 64 held-out rows."""
    m = ml.IVFIndex(n_lists=16, n_probes=4, n_neighbors=8, random_state=3).fit(X[:4096])
    d, i = m.search(X[4096:4160])
    # The pickled copy (lane arms-all-api-4, 2026-12-01): IVFIndex.__getstate__ exports the index (a resident
    # build's list vectors first) and the copy must search to the same bytes; before, only generic-pickle-other
    # pickled an IVFIndex, on a 64-row fit no GPU fault arm reaches. Asserted, not a new part.
    import pickle
    twin = pickle.loads(pickle.dumps(m, protocol=pickle.HIGHEST_PROTOCOL))
    td, ti = twin.search(X[4096:4160])
    _same_bytes("search distances", d, "pickled copy search distances", td)
    _same_bytes("search ids", i, "pickled copy search ids", ti)
    return _fit(dict(dist=_h(d), idx=_h(i), cand=_h(m.n_candidates_)),
                m, lambda e: e.search(Xh[:64]) + (e.n_candidates_,))


@lane("ivf-euclidean")
def _(ml, X, yc, yr, Xh=None):
    """IVFIndex with metric='euclidean' (cuVS L2SqrtExpanded), the `ivf`
    lane's shape otherwise. A different quantizer (k-means under the rooted
    reduction, so a different inertia and possibly a different iteration
    count) and the root of the k selected squared distances
    (ivf_common.mojo::postprocess_distances). Refused at the door until
    2026-09-14: every norm was rooted and the search returned zeros
    (fix/ivf-l2sqrt, ivf_check's check_l2_sqrt_is_the_root_of_l2)."""
    m = ml.IVFIndex(n_lists=16, n_probes=4, n_neighbors=8, metric="euclidean", random_state=3).fit(X[:4096])
    d, i = m.search(X[4096:4160])
    return _fit(dict(dist=_h(d), idx=_h(i), cand=_h(m.n_candidates_)),
                m, lambda e: e.search(Xh[:64]) + (e.n_candidates_,))


def _ivf_copy(ml, index):
    """An independent IVFIndex holding the same index arrays: the public
    `save` then `IVFIndex.load` (a loaded index searches and extends, as its
    docstring says), where the lane used the private `_clone`. An extend on
    the copy leaves `index` as it was."""
    with tempfile.TemporaryDirectory(prefix="ib-ivf-copy-") as d:
        path = os.path.join(d, "index.npz")
        index.save(path)
        return ml.IVFIndex.load(path)


@lane("ivf-extend")
def _(ml, X, yc, yr, Xh=None):
    """IVFIndex.extend (python/mojolearn/_ivf_impl.py; lane/inference-embedding-
    ivf-cholesky stage 2, 2026-09-15), cuVS ivf_flat::extend with fixed
    centres. The `ivf` lane's index (16 lists, random_state 3) built on rows
    0..3072, extended by rows 3072..4096 in ONE call and, from a clone of the
    same built index, in TWO calls split at 3584: the two extended indexes
    must be the same bytes, and the new rows' lists the same, or the train
    cell reads REFUSED naming the array. Then 64 queries with 4 probes. Train
    hashes the extended CSR arrays, the new rows' lists and the search; the
    model column saves the extended index; the probe searches 64 held-out
    rows."""
    base = ml.IVFIndex(n_lists=16, n_probes=4, n_neighbors=8, random_state=3).fit(X[:3072])
    one = _ivf_copy(ml, base).extend(X[3072:4096])
    two = _ivf_copy(ml, base).extend(X[3072:3584])
    first = np.asarray(two.extend_labels_).copy()
    two.extend(X[3584:4096])
    for name in ("centers_", "center_norms_", "list_offsets_", "list_indices_", "list_data_"):
        _same_bytes(f"one-call extend {name}", getattr(one, name), f"two-call extend {name}", getattr(two, name))
    _same_bytes("one-call new-row lists", one.extend_labels_, "two-call new-row lists",
                np.concatenate([first, np.asarray(two.extend_labels_)]))
    d, i = one.search(X[4096:4160])
    return _fit(dict(offsets=_h(one.list_offsets_), carry=_h(one.list_indices_), data=_h(one.list_data_),
                     lists=_h(one.extend_labels_), dist=_h(d), idx=_h(i), cand=_h(one.n_candidates_)),
                one, lambda e: e.search(Xh[:64]) + (e.n_candidates_,))


@lane("embedding")
def _(ml, X, yc, yr, Xh=None):
    """Embedding (python/mojolearn/embedding.py), profile
    mojolearn.identical.embedding.fp32.v1: the gather, the ascending fold
    with padding_idx=3, the same fold without a padding row, and the
    microbatch carry. V=128, d=16, T=512 ids from the fixture's bytes (runs
    of several positions per row, so the fold order is exercised) and dY
    from the fixture's values (the denormal fixture puts subnormals in the
    fold, where the E-seam flush pins are the answer). The carry, split at
    t0=171, must equal the unsplit gradient byte for byte (contract 7.4) or
    the train cell reads REFUSED naming the pair. No model crosses; the
    probe gathers 512 held-out ids."""
    V, Dm, T = 128, 16, 512
    w = _hw((V, Dm), "emb:w", -0.25, 0.25)
    ids = (_ids(X, 1, T).reshape(T) % V).astype(np.int32)
    dy = np.ascontiguousarray(_seq(X, 1, T, Dm).reshape(T, Dm))
    e = ml.Embedding(V, Dm, padding_idx=3, weight=w)
    # The layer's compiled read-backs (embedding_vendor / embedding_numeric_mode
    # through the native mode metadata; on the CPU column the host binding's
    # GPU-named exports) must name the selected backend. Checked, not hashed:
    # the vendor string differs per column by design.
    if e.vendor_used() != _side_vendor(ml) or e.numeric_mode_used() != "identical":
        raise AssertionError("Embedding.vendor_used/numeric_mode_used disagree with the selected side")
    y = np.asarray(e.forward(ids))
    dw = np.asarray(e.backward(ids, dy))
    t0 = 171
    g1 = e.backward(ids[:t0], dy[:t0])
    g2 = np.asarray(e.backward(ids[t0:], dy[t0:], grad=g1))
    _same_bytes("carried dW (t0=171)", g2, "unsplit dW", dw)
    dw_nopad = np.asarray(ml.Embedding(V, Dm, weight=w).backward(ids, dy))
    idh = (_ids(Xh, 1, T).reshape(T) % V).astype(np.int32)
    return _fit(dict(fwd=_h(y), dw=_h(dw), dw_nopad=_h(dw_nopad)),
                e, lambda m: (np.asarray(m.forward(idh)),), model_na="n/a:input-table")


@lane("embedding-sort")
def _(ml, X, yc, yr, Xh=None):
    """Embedding(plan="sort"), contract section 6.2's PLAN_SORT (the device
    total-key bitonic sort) instead of PLAN_SCAN, on the `embedding` lane's
    exact inputs: V=128, d=16, T=512, padding_idx=3, the same fold without a
    padding row, and the carry split at t0=171. The plan is an execution plan
    and not the specification, so the lane also runs plan="scan" in the same
    process and the train cell reads REFUSED naming the pair unless every
    sort gradient equals its scan twin byte for byte (contract 11(d)); the
    recorded hashes are therefore the `embedding` lane's hashes too. The
    probe gathers 512 held-out ids."""
    V, Dm, T = 128, 16, 512
    w = _hw((V, Dm), "emb:w", -0.25, 0.25)
    ids = (_ids(X, 1, T).reshape(T) % V).astype(np.int32)
    dy = np.ascontiguousarray(_seq(X, 1, T, Dm).reshape(T, Dm))
    e = ml.Embedding(V, Dm, padding_idx=3, weight=w, plan="sort")
    y = np.asarray(e.forward(ids))
    dw = np.asarray(e.backward(ids, dy))
    t0 = 171
    g1 = e.backward(ids[:t0], dy[:t0])
    g2 = np.asarray(e.backward(ids[t0:], dy[t0:], grad=g1))
    _same_bytes("sort carried dW (t0=171)", g2, "sort unsplit dW", dw)
    dw_nopad = np.asarray(ml.Embedding(V, Dm, weight=w, plan="sort").backward(ids, dy))
    _same_bytes("sort dW", dw, "scan dW", np.asarray(ml.Embedding(V, Dm, padding_idx=3, weight=w).backward(ids, dy)))
    _same_bytes("sort dW without padding", dw_nopad, "scan dW without padding",
                np.asarray(ml.Embedding(V, Dm, weight=w).backward(ids, dy)))
    idh = (_ids(Xh, 1, T).reshape(T) % V).astype(np.int32)
    return _fit(dict(fwd=_h(y), dw=_h(dw), dw_nopad=_h(dw_nopad)),
                e, lambda m: (np.asarray(m.forward(idh)),), model_na="n/a:input-table")


@lane("kmeans-sqrt")
@floor(rows=(8192, "the sqrt-expanded fit keeps its weight-per-cluster sum on the privatized GPU arm "
                   "only while n_samples >= PRIVATE_MIN_WORK = 8192 (cluster/checks/reduce_by_key.mojo:511); "
                   "below it the plain arm runs. Read from that guard 2026-11-05, "
                   "lane/slow-verification-lanes; no smaller size measured."))
def _(ml, X, yc, yr, Xh=None):
    """metric='l2_sqrt_expanded': cuVS's L2SqrtExpanded, the root taken on
    the assignment's reduced distance (`metric_is_sqrt`, `identical_sqrt`,
    DEVIATION 2715) and so in the inertia, the row norms squared as under
    L2Expanded (DEVIATION 2716); a different inertia_ from the squared arm."""
    # 8192 rows, not 20000 (2026-11-05, lane/slow-verification-lanes): the
    # sqrt-expanded assignment and inertia are row-local, and 8192 keeps the
    # privatized weight accumulator the 20000-row fit took.
    rows = 8192                                  # FLOORED, see @floor above
    m = ml.KMeans(n_clusters=8, random_state=3, metric="l2_sqrt_expanded").fit(X[:rows])
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_),
                     inertia=_h(np.float64(m.inertia_)), scales=_h(np.asarray([m.sum_scale_, m.weight_scale_], dtype=np.float64))),
                m, _km_probe(X[:rows], Xh))


@lane("kmeans-classic-pp")
def _(ml, X, yc, yr, Xh=None):
    """oversampling_factor=0.0: the classic sequential k-means++ seeding
    (detail/kmeans.cuh:910-915's `== 0` arm), a different algorithm from
    the scalable k-means|| the default selects."""
    m = ml.KMeans(n_clusters=8, random_state=3, oversampling_factor=0.0).fit(X)
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_), inertia=_h(np.float64(m.inertia_))),
                m, _km_probe(X, Xh))


# ---------------------------------------------------------------- lanes (2026-09-14 evening, the multi-GPU drivers on ONE device)
# The ordered multi-GPU drivers (docs/multi_gpu/README.md) promise that a fit
# split into K logical shards or tree ranges reduces, in a fixed order, to
# the bits of the same fit on one device, and that the physical GPU count
# never selects the reduction order. So every driver has a lane here that
# runs with devices=_par_devices() and the smallest sharding that exercises the split,
# on every vendor including this Mac; where the driver's contract is
# equality to the plain fit, the lane holds the two to the same bytes and
# reads REFUSED with the pair named if they differ. A two-device run on the
# same commit must then hash equal to these cells, which is the claim the
# drivers' own two-H100 gates make and no three-vendor record has held yet.

#: AUDIT ONLY. MOJOLEARN_IDENTITY_WIDE=1 widens the neural par-* lanes'
#: models (byte LM d_model 256, head_dim 64, intermediate 1024; Samba d_model
#: 256, intermediate 1280) so their pooled gradient, optimizer and clipping
#: buffers pass 1 MiB. Recorded as `package.wide`; `--diff` refuses a mix.
WIDE_ENV = "MOJOLEARN_IDENTITY_WIDE"
PAR_WIDE = os.environ.get(WIDE_ENV, "0").strip() == "1"


def _par_devices():
    """The device tuple the par-* lanes hand the drivers: MOJOLEARN_PAR_DEVICES,
    comma-separated device indices, default "0". A two-device column names
    itself through the `package.par_devices` field the run records, and must
    hash equal, cell for cell, to the one-device column of the same commit;
    that equality is the drivers' whole claim."""
    raw = os.environ.get("MOJOLEARN_PAR_DEVICES", "0").strip() or "0"
    try:
        devs = tuple(int(x) for x in raw.split(",") if x.strip() != "")
    except ValueError:
        devs = ()
    if not devs or len(set(devs)) != len(devs) or any(d < 0 for d in devs):
        raise SystemExit(f"REFUSING: MOJOLEARN_PAR_DEVICES={raw!r} is not a list of distinct nonnegative device indices")
    return devs


# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# ---------------------------------------------------------------- the neural drivers' in-cell oracle (2026-09-19)
# THE DEGENERATE CELL THESE TWO HELPERS CLOSE. par-mlp, par-samba and
# par-samba-clip hashed the state after a sharded run and held it to NOTHING:
# `tools/lane_applicability.py --oracle-counts` read them `recorded`, so the
# cell passed by comparing today's bytes to a previous record of the same
# code, and on a box with no record it could not fail at all. Their own
# docstrings said why nobody had written one: the driver's contract is NOT a
# plain step over the concatenated rows, because each shard's loss is its own
# mean and the shard gradients are SUMMED, not averaged
# (parallel_training.ordered_sum_gradients: "Neither this fold nor the
# byte-LM fold divides by shard count"). A plain fit is therefore the wrong
# oracle here, and the right one is the fold itself, rebuilt from the public
# single-device doors: it is what `_parallel_worker` does on the far side of
# the pool, minus the pool.
#
# WHAT THIS CAN AND CANNOT CATCH. The reference shares the gradient and
# optimizer KERNELS with the driver, exactly as `par-forest`'s plain
# RandomForestClassifier shares the tree kernels with `fit_forest`. What it
# does not share is everything the driver exists to do: the DevicePool, the
# frozen-snapshot serialization, the host transport, the per-shard worker's
# state round trip, the shard ORDER of the fold and the cooperative update.
# A defect in any of those moves the two apart inside one cell, on one box,
# with no record. A defect in a kernel both call is invisible to it, and the
# cross-vendor record remains the only thing that sees that.


# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# ---------------------------------------------------------------- lanes (2026-09-14 night, the multi-GPU drivers the par-* lanes above missed)
# A repo-wide grep of this file on main e22374acd found no lane for the query
# drivers (parallel_neighbors.ParallelQueries,
# parallel_neighbors_reference.ReferenceShardedNeighbors), the graph drivers
# (parallel_graph.fit_graph, transform_umap), the ordered and two-level GBDT
# drivers and the pointwise searcher under fit_boosting,
# fit_exponential_smoothing, the layer-owned and host-offloaded byte-LM
# trainers, or the pooled clipping path of ParallelNeuralTrainer (reached
# only with a clip). Same rules as the lanes above: devices=_par_devices(),
# the smallest sharding that splits the work, and `_same_bytes` against the
# plain fit or the replica trainer wherever the driver's contract is
# equality. The pooled neural gradient buffers and the resident isolation
# forest model pool ride inside par-mlp, par-samba and par-iforest; those
# lanes' code paths are the pooled ones since the drivers changed.

# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# LAST ON PURPOSE (2026-08-29): on a RunPod RTX 4090 the isolation forest
# binding hung at its first fit in every tier (a second DeviceContext beside
# the caller's deadlocked at teardown on sm_89; fixed by DEVIATION 1944, the
# estimator now uses the caller's context), and a SECOND 4090 defect made the
# next GPU call after one RandomForest.fit hang -- DEVIATION 1946, the same
# class one call later: the binding's context was destroyed at its last use
# and its own buffers were freed behind it. 1946 is FIXED IN SOURCE AND UNRUN
# ON A 4090 (see verification/records/identity/RESULTS.md, RUN OWED). A hang
# cannot be caught from inside this process, so the JSON is written after
# every lane, the caller wraps the run in `timeout`, and the historically
# hanging lane runs last; a killed run still leaves every earlier lane on
# disk.
@lane("iforest")
def _(ml, X, yc, yr, Xh=None):
    m = ml.IsolationForest(n_estimators=16, random_state=5).fit(X)
    return _fit(dict(scores=_h(m.score_samples(X)), predict=_h(m.predict(X[:512]))),
                m, lambda e: (e.score_samples(Xh), e.predict(Xh[:512])))

@lane("iforest-tuned")
def _(ml, X, yc, yr, Xh=None):
    """An integer subsample, a column fraction, the with-replacement draw,
    a contamination percentile offset and an explicit depth cap: every
    isolation-forest knob the iforest lane leaves at its default. After
    iforest for the same reason it runs last."""
    m = ml.IsolationForest(n_estimators=16, random_state=5, max_samples=512, max_features=0.5,
                           bootstrap=True, contamination=0.1, max_depth=6).fit(X)
    return _fit(dict(scores=_h(m.score_samples(X)), predict=_h(m.predict(X[:512]))),
                m, lambda e: (e.score_samples(Xh), e.predict(Xh[:512])))

# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# ---------------------------------------------------------------- lanes (2026-09-14 night, drivers added by the multigpu lane)
# ParallelForestPredictor (resident RF/ET groves, 32 fixed logical groves) and
# fit_gaussian_mixture / predict_gaussian_mixture (row-sharded E-steps). Same
# rules as the par-* lanes above: devices=_par_devices() and `_same_bytes`
# against the one-device public path the driver promises to equal.

# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# ---------------------------------------------------------------- lanes (2026-09-15, the kernel-method and Cholesky drivers)
# fit_cholesky / solve_cholesky, fit_kernel_method / apply_kernel_method and
# transform_rbf_sampler. The shapes sit ABOVE 1 MiB on purpose: a 600 x 600
# float32 factor is 1.44 MiB, the size at which the device-to-device column
# solve read wrong columns on two MI300X
# (bench/results/multi_gpu/2026-09-14/cholesky-mi300x-diag/). Same rules as
# the par-* lanes above.

# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# ---------------------------------------------------------------- lanes (2026-09-16, lane/multigpu-audit)
# The ELEVEN public estimators a multi-GPU driver ALREADY ADMITS BY TYPE and
# that no par-* lane ever asked. Read from the drivers' admission checks, not
# from prose: `fit_forest` takes all four forest classes but only the RF
# classifier and the ET regressor had lanes; `fit_boosting` takes the two
# sklearn-style adapters beside GradientBoosting; `fit_gram_estimator` takes
# LinearRegression, PCA and TruncatedSVD beside Ridge; `fit_coordinate_descent`
# takes ElasticNet beside Lasso; `fit_svm`/`predict_svm` take SVR beside SVC;
# `fit_scaler` takes MinMaxScaler beside StandardScaler; and `ParallelQueries`
# takes NearestNeighbors beside the three estimators that had lanes. So the
# multi-GPU PATH existed and the identity record simply did not carry it.
# Nothing here is new capability: no driver, no binding flag, no Mojo.
#
# These eleven are GPU-ONLY ON PURPOSE. They are NOT added to any family's
# `training_lanes` in python/mojolearn/host_surface.py, so they never enter
# `covered_lanes()` and therefore never enter `record_covered_lanes()`. That
# is deliberate: the day `TRAINING_GPU_COLUMNS` is repointed at a record taken
# under a narrower scope, the 11 CPU-covered par-* lanes that ARE in the
# covered set lose their GPU columns unless dropped or admitted, and these
# eleven cannot join that problem because they were never claimed. Their cells
# come from an explicit two-device `par` leg (`--lanes`), not from a release
# record, and until such a leg runs they are simply absent from every column.
# They are NOT eligible for `--owed-json`: `_owed_status` admits a part as
# OWED only when a CPU column hashes it STABLE, and these have no CPU column
# by construction, so a diff naming them reports them short, never OWED.
# Same rules as every par lane above: devices=_par_devices(), the smallest
# sharding that splits the work, and `_same_bytes` against the plain fit.

# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# ---------------------------------------------------------------- lanes (2026-09-19, lane/laneless-public-classes)
# THE LAST PUBLIC CLASS WITH NO LANE. A census of `mojolearn.__all__` against
# this file on 2026-09-19 returned three names it never mentions:
# `DistributedIVFIndex`, `LanguageModelConfig` and `GPT2Tokenizer`. Two of
# the three are ALIASES that `tools/verification_matrix.py::package_index`
# already resolves -- `LanguageModelConfig = ByteLanguageModelConfig` in
# language_model.py and `GPT2Tokenizer -> BpeTokenizer` in
# tokenizer.py::_DEPRECATED_ALIASES -- so the lanes of the classes they name
# are their lanes, and what was missing for them was a check that the ALIAS
# still resolves and still warns, which is a test and not arithmetic
# (python/mojolearn/tests/test_public_aliases.py). `DistributedIVFIndex` was
# the real gap: a class of its own, in `__all__`, with no cell anywhere.
#
# ITS CPU ROUTE HAD TO BE BUILT FIRST, and that is the load-bearing part of
# this lane. The driver's workers call `ivf_flat_partial_search` and
# `ivf_finalize_distances`, two names the ivf HOST bindings did not register
# and `_parallel_pool.CPU_OPERATIONS` did not admit, so before this lane the
# class could not run on a CPU at all and a lane for it would have read
# REFUSED on every CPU column. `ivf/host/ivf_host.mojo::host_ivf_search`
# now carries the device search's `partial_storage` arms and both host
# bindings register both names; see those files for what each arm is.

def _refused(call, needle):
    """1 when `call()` raises with `needle` in the message, 0 when it raises
    something else, 0 when it does not raise. A REFUSAL HASHED AS A NUMBER,
    never asserted: a lane that raises reads REFUSED, and a REFUSED cell and a
    passing cell are the same thing in a column total (the `tokenizer` lane's
    `roundtrip` part, 2026-09-15). Recorded this way a lifted refusal reads
    DIVERGENT against the reference, which is a catch."""
    try:
        call()
    except Exception as exc:
        return 1 if needle in str(exc) else 0
    return 0


# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


# ------------------------------------------------- the six unlaned public algorithms
# lane/unlaned-public-algorithms (2026-09-20). `tools/verification_matrix.py
# --json` reported SIX public entries with no identity lane at all: the two
# resident decode sessions, `models.ParallelCausalLM`, the two
# `parallel_gaussian_process` classifier drivers and
# `parallel_model_selection.cross_val_score`. An algorithm with no lane cannot
# be missing a cell, so a lane census hides it entirely; these six now have
# names, parts and a written-down owed column.
#
# THEY DO NOT ALL COST THE SAME. Measured on this branch, on the M4's CPU
# host route, before a line of lane body was written:
#
#   `fit_gaussian_process_classifier` / `predict_gaussian_process_classifier`
#       refused with `no CPU implementation of the parallel worker operation
#       gpc_class_fit yet` -- a CPU_OPERATIONS gap and nothing more. The
#       class-level partition is the driver's own Python and each shard is the
#       gp family's host `gpc_fit`/`gpc_predict`, which the covered `gpc` and
#       `gpc-multiclass` lanes already hash, so the two operations were
#       admitted to `_parallel_pool.CPU_OPERATIONS` against that docstring's
#       bar (the reasoning is there, not here). Both lanes take a CPU column.
#
#   `Mamba1DecodeSession` / `TransformerDecodeSession` refuse BY NAME on the
#       host route: `mamba1_session_create` and
#       `transformer_decode_session_create` exist only in
#       `bindings/_mojolearn_mamba.mojo` and
#       `bindings/_mojolearn_transformer.mojo`. [SUPERSEDED 2026-09-20; see
#       below.]
#
#   `ParallelCausalLM` and `parallel_model_selection.cross_val_score` refuse
#       on anything that is not CUDA or HIP -- not only on the CPU column but
#       on Apple's too (`_backend.vendor() not in ('cuda', 'hip')`, raised
#       before either one touches a fold or a layer). [SUPERSEDED 2026-09-20;
#       see below.]
#
# ALL FOUR OF THOSE READINGS WERE WRONG, AND THE MEASUREMENTS BEHIND THEM
# WERE RIGHT (lane/cpu-routes-gpu-only-four, 2026-09-20). Each refusal was
# real, by name, on a CPU-only install; each was taken as a statement about
# the lane's ARITHMETIC, and none of them was one. A decode session's bytes
# are `mamba_step` and `transformer_decode_step`, the block at L = 1, which
# BOTH host bindings export under the per-call names -- what the host lacks
# is somewhere to keep them resident, which is a fact about cost. The two
# drivers checked a VENDOR, not their own work: their partitions and merges
# are the driver's own Python and their shards are host arithmetic covered
# lanes already hash, so on a CPU-only install a "device index" is one
# WORKER PROCESS and all of it runs. The four lanes now take a CPU column
# with an oracle in the cell, `GPU_ONLY_LANES` became empty at that time, and the question
# that was not asked -- "is the thing that refuses the thing the lane
# hashes?" -- is written down there as the bar for the next entry.
#
# WHAT THE CPU CELLS PROVE AND WHAT THEY DO NOT. The two GPC lanes hold the
# sharded driver to the plain fit byte for byte inside the cell, so they can
# fail on this box with no record at all. That is AGREEMENT, not rightness: if
# `gpc_fit`'s Newton loop were wrong, the driver and the plain fit would be
# wrong together and every column would say IDENTICAL. The device axis is not
# tested here either; at one device the partition is one worker process per
# class, which is what `_par_devices`'s docstring says of every `par-*` lane.
#
# FOUR OF THE SIX HAD NO SABOTAGE ARM ON THAT PASS, AND NOW THEY DO
# (lane/cpu-routes-gpu-only-four, 2026-09-20). The reason given then was that
# a negative control is a BUILD that computes a wrong answer through the same
# door the lane opens, and that these four opened no door on a CPU-only
# install. That was the same mistake in a second place: once each lane has a
# host route, the door is its family's own host binding and the arm is that
# family's own define -- the mamba binding for `mamba1-decode-session`, the
# transformer binding for `transformer-decode-session`, the neural binding for
# `par-causal-lm` and the gbdt binding for `par-cross-val`'s folds, which is
# exactly the list that paragraph predicted would serve them on a GPU column.
# Each was built `-D MOJOLEARN_HOST_SABOTAGE=1` against a CLEAN build of the
# SAME source and watched; what moves and what does not is on each lane.

# GPU_ONLY_LANES (lanes whose public surface had no CPU route) was removed on
# 2026-11-24 (lane vdv-tools): a lane with one side is declared with
# `_one_sided(lane, missing="cpu"|"gpu", reason=...)` (registry ONE_SIDED), and
# its missing side's cell reads `n/a:one-sided: ...` by name in every column
# run instead of being dropped from a CPU full column. The bar for adding one
# is unchanged: is the thing that refuses the thing the lane hashes?


def _decode_session_probe(blk, state_fn, rows, length, dm, Xh):
    """A resident decode session's outputs against the PER-CALL step, which
    is the session's whole documented contract ("Every output is BYTE FOR
    BYTE the per-call `step` on the same block and state").

    Returns `(parts, session_outputs)`. The session is opened on one fresh
    state and stepped `length` times; a second fresh state is stepped the
    same `length` times through `blk.step(x, state)` with no session at all,
    and the two are held to each other IN THE CELL. `sync_state` is then
    asked for the resident state and held to the per-call state's buffers,
    because a session whose outputs agree but whose state does not is a
    session that cannot be handed back."""
    x = _seq(Xh, rows, length, dm)
    session_out, per_call_out = [], []
    st = state_fn()
    with blk.decode_session(st) as sess:
        for t in range(length):
            session_out.append(np.ascontiguousarray(np.asarray(sess.step(np.ascontiguousarray(x[:, t:t + 1])))))
        sess.sync_state()
        resident = _decode_state_arrays(st)
    plain = state_fn()
    for t in range(length):
        per_call_out.append(np.ascontiguousarray(np.asarray(blk.step(np.ascontiguousarray(x[:, t:t + 1]), plain))))
    _same_bytes("decode_session step", np.concatenate(session_out, axis=1),
                "per-call block.step", np.concatenate(per_call_out, axis=1))
    _same_bytes("decode_session sync_state", np.concatenate(resident),
                "per-call state", np.concatenate(_decode_state_arrays(plain)))
    return session_out, resident


def _decode_state_arrays(state):
    """Every float buffer a decode state carries, in a fixed name order, so
    two states are comparable byte for byte."""
    out = []
    for name in ("conv_window", "h", "k_cache", "v_cache"):
        buf = getattr(state, name, None)
        if buf is not None:
            out.append(np.ascontiguousarray(np.asarray(buf)).reshape(-1))
    return out


@lane("mamba1-decode-session")
def _(ml, X, yc, yr, Xh=None):
    """`Mamba1Block.decode_session(state)` -> Mamba1DecodeSession
    (DEVIATION 2941), the RESIDENT decode path: one device context and one
    set of device structs built once and stepped, instead of per token.

    THE PARTS. `step` is the 16 decoded positions of two rows, the same
    weights and the same `_seq` slab the `mamba1` lane's held-out probe uses,
    so a reader can hold this lane's cells against that one. `state` is the
    resident `conv_window` and `h` after `sync_state()`. `flags` is the
    session's refusals, which are part of its contract and which no sabotage
    build can move: a closed session refuses to step, a state that already
    belongs to a session refuses to open a second one, and a row count that
    does not match the state's refuses by name. `reload` is four decoded
    positions after `load_state()` rewound the resident state to a synced one.

    THE ORACLE IS IN THE CELL. Both hashed parts are held BYTE FOR BYTE to
    the per-call `block.step` on a second fresh state, which is the session
    docstring's own claim, so this cell can fail on one box with no record.

    `batch` IS NOT A BATCH AXIS HERE, and this is the part of the declaration
    that needed thinking about rather than defaulting. The batch part asks
    "does a row's answer depend on which other rows were in the call"; a
    decode session is opened FOR a fixed batch size (`state.batch_size`, the
    resident device buffers are allocated for it) and `step` refuses a row
    count that is not the session's by name. Asking a batch of one of a
    session opened for two is not a smaller batch of the same call, it is a
    different session, and the answer it gives belongs to `mamba1`'s batch
    part, which already asks the per-call `step` the session is held to.
    `batchscale` is the same fact at serving scale. Declared n/a, with that
    reason, in the declarations below.

    THE CPU COLUMN EXISTS AS OF 2026-09-20 (lane/cpu-routes-gpu-only-four),
    and what made it possible was not new arithmetic. The host binding
    exports no `mamba1_session_*` entry and never will -- there is nothing on
    the host to keep resident -- but `step` IS `mamba_step`, the block at
    L = 1, which `bindings/_mojolearn_mamba_host.mojo` exports as
    `mamba1_decode_step` over `mamba_block_oracle`. The class now carries a
    HOST ARM that owns its copies of the ten weights and the two state pieces
    and calls that entry per token, in `Mamba1Block._call`'s own address
    order. So this cell's `step` part is the host oracle's bytes and its
    oracle is still the per-call `block.step` beside it in the cell. The arm
    makes NO speed claim: on the host it re-reads the weights every step.

    SABOTAGE, SEEN TO MOVE. The mamba family's own define,
    `-D MOJOLEARN_HOST_SABOTAGE=1` on `bindings/_mojolearn_mamba_host.mojo`
    (`gemm_oracle`'s descending leaf, which every projection reaches),
    against a CLEAN build of the SAME source. MEASURED on the M4, one core,
    `nice -n 19`, `--repeats 2`, all nine fixtures, 2026-09-20
    (verification/records/identity/2026-09-20_cpu-routes-gpu-only-four/):
    train, infer and stepfull DIVERGENT on 9 of 9. What does NOT move is
    written down too -- `flags` never, because a refusal is not arithmetic,
    and `step` on the `negative` fixture alone, where only `state` moves,
    which is why the state part is hashed beside it.

    OWED, to be taken in the coordinated three-column record:
      MOJOLEARN_NUMERIC_MODE=identical python3 tools/identity_break.py \\
        --lanes mamba1-decode-session --repeats 2 --step-full --batch-scale --ragged --batch-grad \\
        --json <column>.json"""
    dm, di, r = 32, 64, 2
    w = _block_weights("mamba1", {
        "norm.weight": (dm,), "in_proj.weight": (2 * di, dm), "conv1d.weight": (di, 1, 4),
        "conv1d.bias": (di,), "x_proj.weight": (r + 32, di), "dt_proj.weight": (di, r),
        "dt_proj.bias": (di,), "A_log": (di, 16), "D": (di,), "out_proj.weight": (dm, di)},
        ones=("norm.weight",))
    blk = _built(ml.Mamba1Block(w), weights=w)
    # The documented class, reached through the lane's `ml` (never an import of
    # the package) and unwrapped to the product class for the exact type check.
    Mamba1DecodeSession = _verify_device().unwrap(ml.mamba.Mamba1DecodeSession)
    steps, resident = _decode_session_probe(blk, lambda: blk.allocate_state(2), 2, 16, dm, X)
    held = blk.allocate_state(2)
    sess = blk.decode_session(held)
    sess.close()
    busy = blk.allocate_state(2)
    open_session = blk.decode_session(busy)
    flags = np.asarray([
        # THE DOOR RETURNS THE DOCUMENTED CLASS. `decode_session` is the only
        # public door onto it, so the name is checked here rather than assumed;
        # it is also what attributes this lane to `mamba.Mamba1DecodeSession`
        # in tools/verification_matrix.py, which reads the lane body's
        # references and not a hand-kept map.
        type(open_session) is Mamba1DecodeSession,
        int(open_session.is_open) and not sess.is_open,
        _refused(lambda: sess.step(np.zeros((2, 1, dm), dtype=np.float32)), "session is closed"),
        _refused(lambda: blk.decode_session(busy), "resident"),
        _refused(lambda: open_session.step(np.zeros((3, 1, dm), dtype=np.float32)), "rows"),
        _refused(lambda: blk.decode_session(None), "state is required"),
    ], dtype=np.int64)
    open_session.close()
    # load_state (Mamba1DecodeSession.load_state -> mamba_public_native.mojo
    # session_load -> mamba1_session_load_state): sync after four tokens, step
    # four tokens the reload throws away, reload, then step four more. Held
    # byte for byte to a per-call state that stepped the first four tokens and
    # then the same last four.
    xr = _seq(X, 2, 12, dm, skip=1024)

    def tok(t):
        return np.ascontiguousarray(xr[:, t:t + 1])

    st_r = blk.allocate_state(2)
    with blk.decode_session(st_r) as sr:
        for t in range(4):  # glue: four decode steps
            sr.step(tok(t))
        sr.sync_state()
        for t in range(4, 8):  # glue: four steps the reload discards
            sr.step(tok(t))
        sr.load_state()
        # The four tokens after the reload go through `decode` (one native
        # call, Mamba1DecodeSession.decode -> mamba1_session_decode): byte for
        # byte the four steps, held below to the per-call step.
        reload_out = np.asarray(sr.decode(np.ascontiguousarray(xr[:, 8:12])))
    plain_r = blk.allocate_state(2)
    for t in range(4):  # glue: the same first four steps, per call
        blk.step(tok(t), plain_r)
    want_r = np.concatenate([np.asarray(blk.step(tok(t), plain_r)) for t in range(8, 12)], axis=1)  # glue: four steps
    _same_bytes("mamba1 steps after load_state", reload_out, "per-call steps after the same four tokens", want_r)
    return _fit(dict(step=_h(*steps), state=_h(*resident), flags=_h(flags), reload=_h(reload_out)),
                blk, lambda e: (np.asarray(e.forward(_seq(Xh, 2, 16, dm))),))


@lane("transformer-decode-session")
def _(ml, X, yc, yr, Xh=None):
    """`TransformerBlock.decode_session(state)` -> TransformerDecodeSession
    (DEVIATION 2940), the RESIDENT decode path over one KV cache.

    THE PARTS. `step` is the 16 decoded positions of two rows on the
    `transformer` lane's weights and slab; `prefill` is the session's
    `forward(x)`, the chunked continuation on the resident cache, which the
    Mamba-1 session has no counterpart for; `state` is the resident k and v
    caches after `sync_state()`; `flags` is the refusals (a closed session, a
    state already owned by a session, a window that does not match the
    block's, a missing state). Both arithmetic parts are held BYTE FOR BYTE
    in the cell to the per-call `block.step` and `block.forward` on a second
    fresh state, which is the session docstring's own claim.

    `batch` and `batchscale` are n/a for the Mamba-1 session's reason, which
    is written out on that lane: the session is opened for a fixed
    `state.batch_size` and refuses any other row count by name, so there is
    no batch axis to vary without opening a different session.

    THE CPU COLUMN EXISTS AS OF 2026-09-20 (lane/cpu-routes-gpu-only-four),
    for the Mamba-1 session's reason: the host binding exports no
    `transformer_decode_session_*` entry, but `step` and `forward` ARE
    `transformer_decode_step` and `transformer_forward`, which
    `bindings/_mojolearn_transformer_host.mojo` exports over
    `transformer/host/transformer_block_host.mojo` -- the same file that
    already routes the GPU binding's decode step through the host oracles
    and converts the KV cache between the device layout and the oracle's.
    The class now carries a HOST ARM that owns its copies of the nine (plus
    optional) weights and of the k/v caches and calls those entries in
    `transformer_forward`'s address order, options tail included.
    The oracle is still the per-call `block.step`/`block.forward` beside it
    in the cell, and the arm makes NO speed claim.

    SABOTAGE, SEEN TO MOVE, AND IT TAKES TWO ARMS. The transformer family's
    own define, `-D MOJOLEARN_HOST_SABOTAGE=1` on
    `bindings/_mojolearn_transformer_host.mojo`, against a CLEAN build of the
    SAME source, moves `step`, `prefill`, `state` and `stepfull` on all nine
    fixtures -- and moves the HELD-OUT `infer` cell on NONE of them. That is
    not a miss: the held-out cell is `_neural_inference(ml, "transformer", e)`,
    which on a CPU column builds `TransformerBlock(device="cpu")` over the
    NEURAL family's binding and not this one's, so the transformer define cannot
    reach it and never could. The neural family's define is the second arm and
    is the mirror image: `infer` moves 9 of 9 and the train cell and
    `stepfull` do not move at all. Neither arm is redundant; each watches what
    the other cannot. MEASURED on the M4, one core, `nice -n 19`,
    `--repeats 2`, all nine fixtures, 2026-09-20
    (verification/records/identity/2026-09-20_cpu-routes-gpu-only-four/,
    `sabotage-transformer.json` and `sabotage-neural-transformer-session.json`).
    `flags` does NOT move under either and cannot.

    OWED:
      MOJOLEARN_NUMERIC_MODE=identical python3 tools/identity_break.py \\
        --lanes transformer-decode-session --repeats 2 --step-full --batch-scale --ragged --batch-grad \\
        --json <column>.json"""
    dm, nh, nkv, hd, it = 32, 2, 1, 16, 64
    w = _block_weights("transformer", {
        "input_layernorm.weight": (dm,), "post_attention_layernorm.weight": (dm,),
        "q_proj.weight": (nh * hd, dm), "k_proj.weight": (nkv * hd, dm), "v_proj.weight": (nkv * hd, dm),
        "o_proj.weight": (dm, nh * hd), "gate_proj.weight": (it, dm), "up_proj.weight": (it, dm),
        "down_proj.weight": (dm, it)},
        near_one=("input_layernorm.weight", "post_attention_layernorm.weight"))
    blk = _built(ml.TransformerBlock(w, n_heads=nh, n_kv_heads=nkv), weights=w)

    # through the lane's `ml`, unwrapped for the exact type check (see mamba1)
    TransformerDecodeSession = _verify_device().unwrap(ml.transformer.TransformerDecodeSession)

    def fresh():
        return blk.allocate_state(2, max_tokens=32)

    steps, resident = _decode_session_probe(blk, fresh, 2, 16, dm, X)
    # THE PREFILL HALF, which only the transformer session has: L tokens on
    # the resident cache in one call, held to the per-call forward on a
    # second fresh state.
    chunk = _seq(X, 2, 16, dm, skip=1024)
    st = fresh()
    with blk.decode_session(st) as sess:
        prefill = np.ascontiguousarray(np.asarray(sess.forward(chunk)))
    plain = fresh()
    _same_bytes("decode_session forward", prefill,
                "per-call block.forward", np.asarray(blk.forward(chunk, plain)))
    held = fresh()
    sess = blk.decode_session(held)
    sess.close()
    busy = fresh()
    open_session = blk.decode_session(busy)
    flags = np.asarray([
        # the door returns the documented class; see the mamba1 lane
        type(open_session) is TransformerDecodeSession,
        int(open_session.is_open) and not sess.is_open,
        _refused(lambda: sess.step(np.zeros((2, 1, dm), dtype=np.float32)), "session is closed"),
        _refused(lambda: blk.decode_session(busy), "resident"),
        _refused(lambda: blk.decode_session(None), "state is required"),
        _refused(lambda: blk.decode_session(blk.allocate_state(2, max_tokens=32, window=8)), "window"),
    ], dtype=np.int64)
    open_session.close()
    return _fit(dict(step=_h(*steps), prefill=_h(prefill), state=_h(*resident), flags=_h(flags)),
                blk, lambda e: (np.asarray(_neural_inference(ml, "transformer", e).forward(_seq(Xh, 2, 16, dm))),))


# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch


def _neural_inference(ml, lane_name, est):
    """The estimator a neural lane's held-out and batch cells ask
    (lane/inference-tokenizer-neural, 2026-09-15). On the CPU side
    (`_lane_side() == "cpu"`) it is the PUBLIC inference class built from the
    fitted model: the block class with ``device="cpu"`` on the block's
    weights (the CPU-by-class `*BlockInference` twins were removed
    2026-11-22: same kernels, same bits). On a GPU column it is the
    fitted estimator itself, as before, so no GPU cell changes meaning. The
    train rows never go through here. `ml` is the side's device view, so
    the inference class is built on the same side."""
    if _lane_side() != "cpu":
        return est
    lane_name = _lowbit_base(lane_name)
    # lane/inference-neural-forward (2026-09-15): the Mamba blocks from their
    # named weights, the Samba stack from its saved checkpoint and the byte LM
    # from its exported checkpoint, each through its public inference class.
    if lane_name in ("mamba1", "mamba2", "mamba3", "mamba2-dtlimit"):
        cls = dict(mamba1=ml.Mamba1Block, mamba3=ml.Mamba3Block).get(lane_name, ml.Mamba2Block)
        kw = dict(dt_limit=est.dt_limit) if cls is ml.Mamba2Block else {}
        return cls(_built_args(est)["weights"], device="cpu", **kw)
    if lane_name in ("byte-lm", "byte-lm-resident"):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "byte_lm.json")
            est.export_checkpoint(path)
            # from_checkpoint's defaults; the parameters are the trainer's
            # public `parameters_`, held to the loaded model's
            # parameters_sha256 where `_long_byte_lm` rebuilds from them
            return _built(ml.LanguageModelInference.from_checkpoint(path),
                          parameters=np.asarray(est.parameters_, dtype=np.float32), threaded=True, threads=None)
    return ml.TransformerBlock(_built_args(est)["weights"], n_heads=est.n_heads, n_kv_heads=est.n_kv_heads,
                               head_dim=est.head_dim, window=est.window, device="cpu")


#: The lanes whose infer, reload and batch cells ask the public CPU inference
#: class on a CPU column through `_public_est` (lane/inference-neural-forward).
#: transformer and transformer-window wrap theirs in the lane bodies and
#: batch declarations above, so they are named only for the opt-in parts.
NEURAL_PUBLIC_LANES = ("mamba1", "mamba2", "mamba3", "mamba2-dtlimit", "byte-lm", "byte-lm-resident",
                       # lane/identical-lowbit-inference (2026-09-17)
                       "mamba1-bf16w", "mamba1-int8w", "mamba2-bf16w", "mamba2-int8w",
                       "mamba3-bf16w", "mamba3-int8w")


#: lane/identical-lowbit-inference (2026-09-17): the `-bf16w` and `-int8w`
#: lanes are their base lane with the projection weights stored packed
#: (mojolearn.lowbit) and materialized exactly on the column; every helper
#: keyed by lane name reads the base name.
LOWBIT_SUFFIXES = ("-bf16w", "-int8w")


def _lowbit_base(name):
    for suf in LOWBIT_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return name
NEURAL_PUBLIC_PART_LANES = NEURAL_PUBLIC_LANES + ("transformer", "transformer-window")


def _public_est(name, est, lanes=NEURAL_PUBLIC_LANES):
    """`est`, or on a CPU column the public inference class built from it
    for a lane in `lanes`. GPU columns are unchanged."""
    if name not in lanes or est is None:
        return est
    return _neural_inference(device_view(sys.modules["mojolearn"], _lane_side(), name), name, est)


# ---------------------------------------------------------------- the batch part (2026-09-14)
# See the `batch` part in the module docstring. A declaration per lane, kept
# OUT of the lane bodies so no train, infer or model hash can move because
# of it. Each declaration is either an `n/a:<reason>` string or a function
# `(ml, est, Xh) -> [call, ...]` whose calls are _BatchRows or _BatchPrefix.

#: rows evaluated ALONE (batch of 1) per rows call; `--batch-alone` overrides
BATCH_ALONE = 16

#: the uneven split: chunks [0, 1), [1, 8), [8, n)
BATCH_SPLIT = (1, 8)

#: the sabotage switch: perturbs the WHOLE-batch evaluation of every call so
#: the part is SEEN TO FAIL; recorded as `batch_sabotage` in the JSON
BATCH_SABOTAGE_ENV = "MOJOLEARN_IDENTITY_BATCH_SABOTAGE"

BATCH = {}
# A batch-only revision never invalidates already recorded train/infer/model
# parts. Records must explicitly witness the revised batch protocol per lane.
BATCH_REVISIONS = {}


def _batch_decl(spec, *names, revision=None):
    for n in names:
        if n in BATCH:
            raise RuntimeError(f"identity_break: lane {n!r} has two batch declarations")
        BATCH[n] = spec
        if revision is not None:
            BATCH_REVISIONS[n] = revision


class _PerRow(list):
    """A ragged output: one array per row (a radius query's neighbors)."""


class _BatchRows:
    """One row-wise inference call. `R` is the held-out input whose axis 0
    is the batch; `fn(R[a:b])` returns a tuple of outputs whose axis 0 (or
    _PerRow index) is the same rows. The harness evaluates the whole batch,
    each of the first `BATCH_ALONE` rows alone, and the split 1, 7, rest.

    `min_batch` and `refusal` declare a method that REFUSES a smaller batch
    BY NAME. The coordinate descent predict matches cuML's `cdPredict`
    (`cd.cuh:341`, `ASSERT(n_rows > 1, "Parameter n_rows: number of rows
    cannot be less than two")`, restated in solver/impl/cd.mojo::cd_predict
    and bindings/_mojolearn_solver_host.mojo), so a row cannot be asked
    alone; until 2026-09-14 evening the part asked anyway and lasso and
    elasticnet read REFUSED on every fixture. With min_batch = m the harness
    first holds the call to its refusal (a batch of m - 1 must raise with
    `refusal` in the message, or the part reads REFUSED saying the refusal
    was lifted), then asks each of the first `BATCH_ALONE` rows inside the
    smallest admitted window, m rows starting at it, and splits into chunks
    of at least m rows. min_batch = 1 is the protocol above, byte for byte."""

    def __init__(self, label, R, fn, min_batch=1, refusal=None):
        self.label, self.R, self.fn = label, np.ascontiguousarray(R), fn
        if min_batch < 1 or (min_batch > 1 and not refusal):
            raise ValueError(f"{label}: min_batch {min_batch} needs the refusal sentence it mirrors")
        self.min_batch, self.refusal = int(min_batch), refusal


class _BatchPrefix:
    """One length call for a causal or sequential output. `fn(p)` returns a
    tuple of outputs whose `axis` is the length; the answer at length `p`
    must equal the first `p` positions of the answer at `full`."""

    def __init__(self, label, full, fn, axis):
        self.label, self.full, self.fn, self.axis = label, int(full), fn, axis


def _prefix_lengths(full):
    return sorted(p for p in {1, 7, full - 1} if 1 <= p < full)


def _first_byte_diff(x, y):
    """Index of the first differing byte of two equal-length byte strings
    (the caller knows they differ): one vectorised compare, the same index
    the per-byte `next(j for j in range(len(x)) if x[j] != y[j])` gave."""
    return int(np.flatnonzero(np.frombuffer(x, dtype=np.uint8) != np.frombuffer(y, dtype=np.uint8))[0])


#: 1-D output kinds whose row form (`np.ascontiguousarray(a[i])`, a NumPy
#: scalar boxed back into a (1,) array) is the element's own bytes, so the
#: whole output's buffer IS the rows. Not here, so read row by row: the text
#: and object kinds (refused or converted per element), and floats or complex
#: wider than 8 / 16 bytes (long double carries padding a scalar need not keep).
#: A 1-D bool is dense too, with the scalar's normalisation (any nonzero byte
#: is True, boxed back as 1) applied to the whole buffer.
_DENSE_ROW_KINDS = "biufcmM"


class _OutRows:
    """One output of one call in row form. DENSE: the whole C-contiguous
    array, every row of one dtype and shape, the row bytes the rows of the
    uint8 matrix `u` (n x row bytes). LISTED: one contiguous array per row
    (a _PerRow output, or an array whose rows are not its buffer's rows)."""
    __slots__ = ("dt", "shape", "u", "items")

    def __init__(self, dt=None, shape=None, u=None, items=None):
        self.dt, self.shape, self.u, self.items = dt, shape, u, items

    def row(self, i):
        if self.items is None:
            return (self.dt, self.shape, self.u[i].tobytes())
        v = self.items[i]
        return (v.dtype.str, v.shape, v.tobytes())

    def meta(self, i):
        """(dtype string, row byte count) of row i."""
        if self.items is None:
            return self.dt, self.u.shape[1]
        v = self.items[i]
        return v.dtype.str, v.nbytes

    def flip(self, i):
        """The sabotage bit: the lowest bit of row i's first byte, on a copy
        (the dense matrix may be the library's own output buffer)."""
        if self.items is None:
            self.u = self.u.copy()
            self.u[i, 0] ^= 1
        else:
            v = self.items[i]
            flipped = bytearray(v.tobytes())
            flipped[0] ^= 1
            self.items[i] = np.frombuffer(bytes(flipped), dtype=v.dtype).reshape(v.shape)


def _listed_rows(items, k, what):
    for v in items:
        if v.dtype == object or v.dtype.kind in "OUSV":
            raise TypeError(f"{what}: output {k} is dtype={v.dtype}; pass the numeric arrays")
    return _OutRows(items=items)


def _dense_rows(a, n, k, what):
    """Row form of an (n, ...) array without a Python step per row, or the
    per-row form when the array's rows are not its buffer's rows (see
    _DENSE_ROW_KINDS). The row dtype and shape are read from row 0 as the
    per-row form reads every row: `np.ascontiguousarray(a[i])`, so a 1-D
    output's rows are shape (1,)."""
    kind, size = a.dtype.kind, a.dtype.itemsize
    if (n == 0 or kind not in _DENSE_ROW_KINDS or (kind == "f" and size > 8) or (kind == "c" and size > 16)):
        return _listed_rows([np.ascontiguousarray(a[i]) for i in range(n)], k, what)
    r0 = np.ascontiguousarray(a[0])
    want = a.shape[1:] if a.ndim > 1 else (1,)
    if r0.dtype != a.dtype or r0.dtype.str != a.dtype.str or r0.shape != want:
        # a non-native byte order (a 1-D scalar comes back native) or any
        # other dtype whose element is not its own row: the per-row form
        return _listed_rows([np.ascontiguousarray(a[i]) for i in range(n)], k, what)
    A = np.ascontiguousarray(a)
    rb = r0.nbytes
    if rb == 0:
        u = np.zeros((n, 0), dtype=np.uint8)
    else:
        u = A.reshape(-1).view(np.uint8).reshape(n, rb)
        if kind == "b" and a.ndim == 1:
            # np.bool_(a[i]) boxes any nonzero byte as 1
            u = (u != 0).view(np.uint8)
    return _OutRows(dt=r0.dtype.str, shape=tuple(r0.shape), u=u)


class _Rows:
    """Per-row form of a call's outputs: `rows[i]` is row i as a list of
    (dtype, shape, bytes) per output, the form the per-row harness built for
    every row (`for r in rows` reads them in order). Dense outputs keep the
    whole buffer, so building, comparing and hashing touch no row in Python;
    `rows[i]` builds one row on demand (the mismatch message, the rows asked
    alone)."""
    __slots__ = ("n", "outs")

    def __init__(self, n, outs):
        self.n, self.outs = n, outs

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not -self.n <= i < self.n:
            raise IndexError(i)
        return [o.row(i % self.n) for o in self.outs]

    def __iter__(self):
        return (self[i] for i in range(self.n))

    def dense(self):
        return all(o.items is None for o in self.outs)


def _as_rows(outputs, n, what):
    """Per-row form of a call's outputs (a _Rows of n rows, each a list of
    (dtype, shape, bytes) per output). Refuses an output whose leading axis
    is not the n rows, and an object or text array (as `_h` does)."""
    outs = []
    for k, o in enumerate(outputs):
        if isinstance(o, _PerRow):
            if len(o) != n:
                raise ValueError(f"{what}: output {k} has {len(o)} rows, expected {n}")
            outs.append(_listed_rows([np.ascontiguousarray(np.asarray(v)) for v in o], k, what))
        else:
            a = np.asarray(o)
            if a.ndim == 0 or a.shape[0] != n:
                raise ValueError(f"{what}: output {k} has shape {a.shape}, expected leading axis {n}")
            outs.append(_dense_rows(a, n, k, what))
    return _Rows(n, outs)


def _host_outputs(outputs):
    """A call's outputs as host arrays (`np.asarray`, which is where a lazy or
    device result is copied down): LIBRARY work, kept inside the stage clock;
    _as_rows, the compares and the digest after it are the harness's own."""
    out = []
    for o in outputs:
        if not isinstance(o, _PerRow):
            try:
                o = np.asarray(o)
            except Exception:
                pass  # _as_rows raises it again, in output order, as before
        out.append(o)
    return out


def _elem_hex(b, itemsize, e):
    return "0x" + b[e * itemsize:(e + 1) * itemsize][::-1].hex()


def _row_mismatch(whole, other, name_other):
    """None when the two rows are the same bytes, else where they first
    differ, with both values in hex (little-endian element bytes)."""
    for k, ((dw, sw, bw), (do, so, bo)) in enumerate(zip(whole, other)):
        if dw != do or sw != so:
            return f"output {k}: whole {dw}{list(sw)} vs {name_other} {do}{list(so)}"
        if bw != bo:
            size = np.dtype(dw).itemsize
            e = _first_byte_diff(bw, bo) // size
            return (f"output {k} element {e}: whole {_elem_hex(bw, size, e)} "
                    f"vs {name_other} {_elem_hex(bo, size, e)}")
    if len(whole) != len(other):
        return f"whole has {len(whole)} outputs, {name_other} has {len(other)}"
    return None


def _first_moved_row(whole, at, part):
    """The first row i of `part` (rows `at`.. of `whole`) for which
    `_row_mismatch(whole[at + i], part[i])` is not None, else None, with no
    Python step per row for dense outputs: a dtype or shape difference moves
    every row, and the bytes are compared as two uint8 matrices."""
    m = part.n
    if m == 0:
        return None
    if len(whole.outs) != len(part.outs):
        return 0  # every row reads a differing output or the output count
    bad = np.zeros(m, dtype=bool)
    for W, P in zip(whole.outs, part.outs):
        if W.items is None and P.items is None:
            if W.dt != P.dt or W.shape != P.shape:
                return 0
            if W.u.shape[1]:
                bad |= (W.u[at:at + m] != P.u).any(axis=1)
        else:
            # a listed output (ragged rows): the per-row compare, as before
            for i in range(m):
                if not bad[i] and W.row(at + i) != P.row(i):
                    bad[i] = True
    hit = np.flatnonzero(bad)
    return int(hit[0]) if hit.size else None


def _digest_rows(digest, rows):
    """`digest.update(f"{dt}{shape}")` then `digest.update(bytes)` per row and
    output, in row order: for dense outputs the same byte stream laid out as
    one (rows x (header + row bytes)) matrix and hashed in one update."""
    if not rows.dense():
        for r in rows:
            for dt, shape, b in r:
                digest.update(f"{dt}{shape}".encode())
                digest.update(b)
        return
    if rows.n == 0 or not rows.outs:
        return
    blocks = []
    for o in rows.outs:
        head = np.frombuffer(f"{o.dt}{o.shape}".encode(), dtype=np.uint8)
        blk = np.empty((rows.n, head.size + o.u.shape[1]), dtype=np.uint8)
        blk[:, :head.size] = head
        blk[:, head.size:] = o.u
        blocks.append(blk)
    stream = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
    digest.update(np.ascontiguousarray(stream).data)


def _sabotage_rows(rows):
    """Flip the lowest bit of the first element of the first floating output
    of the whole-batch rows (one ulp for a float; an integer output is used
    when none floats), in place. A byte flip and not `np.nextafter`, which
    on NumPy 1.x promotes a float32 scalar against a Python float to float64
    and can round back to the same bits, and which leaves a NaN a NaN.
    The first row, then output, that holds a byte of the kind: with dense
    outputs only, every row has row 0's dtype and size, so row 0 decides."""
    for kinds in ("f", "iub"):
        for i in range(rows.n):
            for o in rows.outs:
                dt, nb = o.meta(i)
                if np.dtype(dt).kind not in kinds or not nb:
                    continue
                o.flip(i)
                return
            if rows.dense():
                break


def _split_bounds(n, min_batch=1):
    """[0, 1, 8, n] for min_batch 1 (the protocol since the part began);
    every chunk at least min_batch rows otherwise ([0, 2, 8, n] at 2)."""
    bounds = [0]
    for b in BATCH_SPLIT:
        b = max(b, bounds[-1] + min_batch)
        if b <= n - min_batch:
            bounds.append(b)
    return bounds + [n]


def _eval_batch_rows(call, alone, sabotage, digest):
    n, mb = call.R.shape[0], call.min_batch
    if n < mb:
        raise ValueError(f"{call.label}: {n} rows is below the declared min_batch {mb}")
    if mb > 1:
        # the declared refusal is part of the claim: a smaller batch must
        # still refuse with the mirrored sentence
        try:
            call.fn(np.ascontiguousarray(call.R[:mb - 1]))
        except Exception as exc:
            if call.refusal not in str(exc):
                raise RuntimeError(f"{call.label}: a batch of {mb - 1} raised something other than the declared "
                                   f"refusal {call.refusal!r}: {type(exc).__name__}: {exc}") from None
        else:
            raise RuntimeError(f"{call.label}: a batch of {mb - 1} no longer refuses ({call.refusal!r} was "
                               f"declared); the refusal was lifted, so drop min_batch and ask rows alone")
    # The library calls and their `np.asarray` run on the stage clock; the
    # row form, the compares and the digest run under _harness_work, which
    # CellTimer books to `<stage>-harness` (HARNESS_TIMING_VERSION 2).
    out = _host_outputs(call.fn(np.ascontiguousarray(call.R)))
    with _harness_work():
        whole = _as_rows(out, n, f"{call.label} whole")
        if sabotage:
            _sabotage_rows(whole)
    for i in range(min(alone, n)):
        a = min(i, n - mb)
        out = _host_outputs(call.fn(np.ascontiguousarray(call.R[a:a + mb])))
        with _harness_work():
            one = _as_rows(out, mb, f"{call.label} row {i} alone" if mb == 1 else f"{call.label} rows [{a},{a + mb})")
            where = "alone" if mb == 1 else f"in a batch of {mb}"
            m = _row_mismatch(whole[i], one[i - a], where)
        if m:
            return f"BATCH_MOVED:{call.label}:row {i} of {n} {where}:{m}"
    bounds = _split_bounds(n, mb)
    got = []
    for a, b in zip(bounds, bounds[1:]):
        out = _host_outputs(call.fn(np.ascontiguousarray(call.R[a:b])))
        with _harness_work():
            got.append((a, _as_rows(out, b - a, f"{call.label} chunk [{a},{b})")))
    split_name = "split " + ",".join(str(b - a) for a, b in zip(bounds, bounds[1:]))
    with _harness_work():
        # the chunks in row order: the first moved row of the first chunk
        # holding one is the first row the per-row walk reported
        for a, part in got:
            i = _first_moved_row(whole, a, part)
            if i is not None:
                m = _row_mismatch(whole[a + i], part[i], split_name)
                return f"BATCH_MOVED:{call.label}:row {a + i} of {n} in {split_name}:{m}"
        digest.update((f"rows:{call.label}:{n}" + (f":min_batch={mb}" if mb > 1 else "")).encode())
        _digest_rows(digest, whole)
    return None


def _eval_batch_prefix(call, sabotage, digest):
    full = [np.array(np.asarray(o), copy=True) for o in call.fn(call.full)]
    for o in full:
        if o.dtype == object or o.dtype.kind in "OUSV":
            raise TypeError(f"{call.label}: output is dtype={o.dtype}; pass the numeric arrays")
    if sabotage:
        # the same one-bit flip as _sabotage_rows, on the whole-length answer
        for kinds in ("f", "iub"):
            hit = next((i for i, o in enumerate(full) if o.dtype.kind in kinds and o.size), None)
            if hit is not None:
                o = np.ascontiguousarray(full[hit])
                flipped = bytearray(o.tobytes())
                flipped[0] ^= 1
                full[hit] = np.frombuffer(bytes(flipped), dtype=o.dtype).reshape(o.shape)
                break
    for p in (getattr(call, "lengths", None) or _prefix_lengths(call.full)):
        part = [np.asarray(o) for o in call.fn(p)]
        for k, (F, P) in enumerate(zip(full, part)):
            want = np.ascontiguousarray(np.take(F, np.arange(p), axis=call.axis))
            P = np.ascontiguousarray(P)
            where = f"BATCH_MOVED:{call.label}:length {p} of {call.full}"
            if want.dtype != P.dtype or want.shape != P.shape:
                return f"{where}:output {k}: whole {want.dtype.str}{list(want.shape)} vs prefix {P.dtype.str}{list(P.shape)}"
            wb, pb = want.tobytes(), P.tobytes()
            if wb != pb:
                size = want.dtype.itemsize
                e = _first_byte_diff(wb, pb) // size
                idx = np.unravel_index(e, want.shape)
                pos = int(idx[call.axis])
                return (f"{where}:position {pos} output {k} element {e}: whole {_elem_hex(wb, size, e)} "
                        f"vs prefix {_elem_hex(pb, size, e)}")
        if len(part) != len(full):
            return f"BATCH_MOVED:{call.label}:length {p}: {len(part)} outputs vs {len(full)}"
    digest.update(f"prefix:{call.label}:{call.full}:{call.axis}".encode())
    for o in full:
        o = np.ascontiguousarray(o)
        digest.update(f"{o.dtype.str}{o.shape}".encode())
        digest.update(o.tobytes())
    return None


def _probe_batch(fit, name, ml, Xh, alone, sabotage):
    """The batch part of ONE fit: (value, error). The value is a 16-hex hash
    of every call's whole-batch outputs when every alone, split and prefix
    evaluation is the same bytes, a `BATCH_MOVED:<call>:<where>:<values>`
    verdict at the first one that is not, or an `n/a:<reason>` string. A
    raise leaves the value None (REFUSED) with the stage in the error."""
    spec = BATCH.get(name, "n/a:UNDECLARED")
    if isinstance(spec, str):
        return spec, None
    try:
        calls = spec(ml, _public_est(name, fit.est), Xh)
        digest = hashlib.sha256()
        for call in calls:
            if isinstance(call, _BatchRows):
                moved = _eval_batch_rows(call, alone, sabotage, digest)
            else:
                moved = _eval_batch_prefix(call, sabotage, digest)
            if moved:
                return moved[:400], None
        return digest.hexdigest()[:16], None
    except Exception as exc:
        return None, _exc_text("batch", exc)
    finally:
        # drivers a declaration opened for the part (the query drivers)
        while _BATCH_CLOSE:
            _BATCH_CLOSE.pop()()


def _batch_column_verdict(values):
    """STABLE, MOVED (the hash disagreed across repeats), BATCH_MOVED (a
    repeat's whole batch disagreed with its rows alone, a split or a
    prefix), N/A or REFUSED."""
    if any(v is None for v in values):
        return "REFUSED"
    if all(v.startswith("n/a") for v in values):
        return "N/A"
    if any(v.startswith("BATCH_MOVED") for v in values):
        return "BATCH_MOVED"
    return "STABLE" if len(set(values)) == 1 else "MOVED"


# The declarations, every lane. Inputs are the lane's held-out slice and
# the lane's own method; a derived input (_coded, _with_nan, the kde cosine
# shift) is derived ONCE from the whole held-out slice, because a median or a
# stride recomputed on a chunk would hand the chunk different bytes.

def _rows_calls(*methods, sl=slice(None), prep=None, min_batch=1, refusal=None):
    def spec(ml, e, Xh):
        R = Xh[sl] if prep is None else prep(Xh)[sl]
        return [_BatchRows(m, R, (lambda m: lambda r: (getattr(e, m)(r),))(m), min_batch, refusal) for m in methods]
    return spec


# The 2026-10-20 installed PTX run exposed four missing batch declarations.
# Weighting affects fitting; the fitted trees still promise row-wise prediction.
# Revise only their batch evidence: existing train/infer/model hashes remain valid.
_batch_decl(_rows_calls("predict", "predict_proba"),
            "et-clf-weighted", "gbdt-class-weights", "gbdt-multiclass-offgrid",
            revision="weighted-trees-batch-2026-10-20-v1")
_batch_decl(_rows_calls("predict"), "et-reg-weighted",
            revision="weighted-trees-batch-2026-10-20-v1")
_batch_decl(_rows_calls("predict", "predict_proba"),
            "gbdt-ordered",
            "rf-clf", "et-clf", "gbdt-symmetric", "gbdt-symmetric-eval",
            "rf-clf-entropy-log2-noboot", "rf-clf-balanced-parallel",
            "et-clf-entropy-bestfirst", "gbdt-multiclass", "gbdt-onevsall", "gbdt-multiclass-defaults", "gbdt-pointwise-l2-bayesian-eval")
_batch_decl(_rows_calls("predict"),
            "rf-reg", "et-reg", "gbdt-depthwise", "gbdt-lossguide", "gbdt-rmse", "gbdt-ordered-rmse",
            "rf-reg-poisson", "rf-reg-gamma-ig", "et-reg-bootstrap-parallel", "gbdt-parametric-losses",
            "gbdt-lossguide-newtoncosine", "gbdt-exact-mae", "gbdt-adapter-reg",
            "gbdt-query-rmse", "gbdt-pair-logit", "gbdt-yeti-rank", "gbdt-ranking-defaults",
            "gbdt-query-rmse-pointwise", "gbdt-pair-logit-pointwise", "gbdt-yeti-rank-pointwise", "gbdt-border-types",
            "gbdt-ordered-bayesian-noise", "gbdt-bfa-quantile",
            "gbdt-catboost-defaults", "gbdt-stochastic-arms")
_batch_decl(_rows_calls("predict", prep=_coded), "gbdt-feature-freq", "gbdt-categorical-ctr")
_batch_decl(_rows_calls("predict", prep=_with_nan), "gbdt-nan-modes")
# 2026-11-05 (lane/slow-verification-lanes): gbdt-binary-columns and
# gbdt-adapter-clf ask the first 2048 held-out rows rather than all 20000.
# The harness's per-row compare is Python over every row, and 2048 rows are
# still several thread blocks at any block size up to 1024, the 1/7/rest
# split and the 16 rows alone; a derived input is still cut ONCE from the
# whole held-out slice (`prep(Xh)[sl]`). gbdt-categorical-ctr-tables keeps
# its whole slice: its CPU role reads checked-in GPU-saved models.
_GBDT_BATCH_ROWS = slice(0, 2048)
_batch_decl(_rows_calls("predict", "predict_proba", sl=_GBDT_BATCH_ROWS, prep=_gbdt_binary_columns),
            "gbdt-binary-columns")
_batch_decl(_rows_calls("predict", "predict_proba", prep=_ctr_tables_xh), "gbdt-categorical-ctr-tables")
_batch_decl(_rows_calls("predict", prep=_tensor_ctr_xh), "gbdt-tensor-ctr-tables")
_batch_decl(_rows_calls("predict", sl=_GBDT_BATCH_ROWS, prep=_gbdt_cat_xh),
            "gbdt-cat-rmse", "gbdt-cat-bootstrap", "gbdt-cat-noise", "gbdt-cat-ordered",
            # lane gbdt-cpu-rest-4-cat (2026-11-23) and its sub-lane -ns
            "gbdt-cat-rest", "gbdt-cat-nonsym")
_batch_decl(_rows_calls("predict"),
            "gbdt-rank-bootstrap", "gbdt-rank-leaves", "gbdt-rank-pointwise-arms", "gbdt-rank-pairs",
            "gbdt-lambdarank", "gbdt-rank-xendcg", "gbdt-query-softmax")
_batch_decl(_rows_calls("predict", prep=_rank_cat_input), "gbdt-rank-categorical-eval", "gbdt-rank-grouped-ctr")
_batch_decl(_rows_calls("predict"),
            "gbdt-weighted-symmetric", "gbdt-weighted-nonsym", "gbdt-weighted-rank", "gbdt-eval-gaps")
_batch_decl(_rows_calls("predict"),
            "gbdt-weighted-rest", "gbdt-weighted-special", "gbdt-shape-gaps", "gbdt-rest-gaps",
            "gbdt-pointwise-arms",
            "gbdt-ordered-weights",
            "gbdt-nonsym-rest",
            # lane gbdt-cpu-rest-4-sym (2026-11-23)
            "gbdt-symmetric-rest",
            # lane gbdt-cpu-rest-4-tail (2026-11-23)
            "gbdt-multi-walk",
            # lane gbdt-cpu-rest-4-simple (2026-11-23)
            "gbdt-simple-leaves",
            # lane gbdt-pw-multiclass (2026-11-23)
            "gbdt-pointwise-multiclass")
# lane gbdt-cpu-rest-4-pwl (2026-11-23)
_batch_decl(_rows_calls("predict"), "gbdt-pointwise-rest")


def _batch_gbdt_adapter_clf(ml, e, Xh):
    return (_rows_calls("predict", "predict_proba", sl=_GBDT_BATCH_ROWS)(ml, e, Xh)
            + _rows_calls("decision_function", sl=slice(0, 512))(ml, e, Xh))


_batch_decl(_batch_gbdt_adapter_clf, "gbdt-adapter-clf")


def _batch_iforest(ml, e, Xh):
    return (_rows_calls("score_samples")(ml, e, Xh)
            + _rows_calls("predict", sl=slice(0, 512))(ml, e, Xh))


_batch_decl(_batch_iforest, "iforest", "iforest-tuned")

_batch_decl(_rows_calls("predict", "transform"), "kmeans", "kmeans-array", "kmeans-weighted",
            "kmeans-classic-pp")
# The same two calls on 2048 held-out rows (2026-11-05, lane/slow-verification-lanes):
# the assignment is row-local, so the whole/alone/split protocol is unchanged and
# the host column stops scoring 20000 rows three times per call.
_batch_decl(_rows_calls("predict", "transform", sl=slice(0, 2048)), "kmeans-random", "kmeans-sqrt")
# The transductive clustering lanes (read 2026-09-15 against the Python
# estimator, the GPU binding, the CPU host binding and cuML v26.08.00).
#   DBSCAN and AgglomerativeClustering are NOT transductive since
#     lane/inference-transductive-predict (2026-09-15): with
#     prediction_data=True both have `predict` on the GPU and CPU host
#     estimators bindings (labeled_reference_predict, DEVIATION 2740, NEW
#     capability: cuML dbscan.pyx has fit (:301) and fit_predict (:478) only,
#     agglomerative.pyx fit (:139) and fit_predict (:216) only), so the part
#     asks predict on 64 held-out rows.
#   SpectralClustering is NOT transductive since lane/spectral-predict
#     (2026-09-15): with prediction_data=True it has `predict` on the GPU and
#     CPU host metrics bindings (spectral_predict, the Nystrom extension,
#     DEVIATION 2860, NEW capability: cuML spectral_clustering.pyx has fit
#     (:263) and fit_predict (:239) only), so the part asks predict on 64
#     held-out rows, or on their affinity rows for the precomputed lane.
#   HDBSCAN is NOT transductive since 2026-09-15: HDBSCAN(prediction_data=True)
#     and mojolearn.hdbscan.approximate_predict (cuML hdbscan.pyx:1264,
#     predict.cuh:220-262) on both bindings, below, and since the same day
#     membership_vector (:1180, soft_clustering.cuh:501-627, DEVIATION 1616),
#     which the part asks too. all_points_membership_vectors (:1114) has no
#     held-out rows; the lanes' infer probe hashes it.
_batch_decl(_rows_calls("predict", sl=np.s_[:64, :4]),
            "dbscan", "dbscan-brute-l1", "dbscan-weighted", "agglomerative")
_batch_decl(_rows_calls("predict", sl=np.s_[:64, :4]), "spectral")
_batch_decl(lambda ml, e, Xh: [_BatchRows("predict", e._identity_heldout_affinity[:64], lambda r: (e.predict(r),))],
            "spectral-precomputed")
_batch_decl("n/a:transductive (SpectralEmbedding embeds the fitted rows only; it has no transform, "
            "in the reference and in scikit-learn alike)", "spectral-embedding")


def _batch_hdbscan(ml, e, Xh):
    """approximate_predict's labels and probabilities and membership_vector's
    rows, 64 held-out rows."""
    return [_BatchRows("approximate_predict", Xh[:64, :4], lambda r: tuple(ml.hdbscan.approximate_predict(e, r))),
            _BatchRows("membership_vector", Xh[:64, :4], lambda r: (ml.hdbscan.membership_vector(e, r),))]


_batch_decl(_batch_hdbscan, "hdbscan", "hdbscan-leaf")


_batch_decl(_rows_calls("predict", "predict_proba", sl=(slice(0, 64), slice(0, 4))), "gpc", "gpc-multiclass")


def _batch_kneighbors(ml, e, Xh):
    return [_BatchRows("kneighbors", Xh[:64], lambda r: tuple(e.kneighbors(r)))]


_batch_decl(_batch_kneighbors, "knn", "knn-sqeuclidean", "knn-manhattan", "knn-chebyshev", "knn-cosine",
            "knn-minkowski-p3", "knn-rbc")
_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 64)), "knn-clf", "knn-clf-distance")
_batch_decl(_rows_calls("predict", sl=slice(0, 64)), "knn-reg", "knn-reg-distance")


def _batch_radius(ml, e, Xh):
    def fn(r):
        dists, idx = e.radius_neighbors(r, sort_results=True)
        n = len(idx)
        return (_PerRow(np.asarray(dists[i], dtype=np.float32).reshape(-1) for i in range(n)),
                _PerRow(np.asarray(idx[i]).reshape(-1).astype(np.int64) for i in range(n)))
    return [_BatchRows("radius_neighbors", Xh[:64], fn)]


_batch_decl(_batch_radius, "radius", "radius-manhattan", "radius-chebyshev", "radius-minkowski-p3")
def _batch_inverse(ml, e, Xh):
    """The inverse transform's batch axis is its SCORES' rows: the held-out
    rows' transform, reconstructed whole, alone and split (lane cpu,
    2026-09-27)."""
    Z = np.asarray(e.transform(Xh[:256]))
    return [_BatchRows("inverse_transform", Z, lambda r: (e.inverse_transform(r),))]


_batch_decl(_batch_inverse, "pca-inverse", "pca-whiten-inverse", "tsvd-inverse")
_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "pca", "pca-whiten", "pca-full-whiten", "tsvd",
            "standard-scaler", "minmax-scaler", "standard-scaler-no-mean", "standard-scaler-no-std",
            "minmax-scaler-clip", "rbf-sampler")
_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "ols", "ridge", "ols-no-intercept",
            "ols-weighted", "ridge-no-intercept", "svr", "svr-linear")
# The coordinate descent predict takes any batch, one row included (0.8.47:
# the two-row floor cuML's cdPredict keeps, cd.cuh:341, is on fit only).
_batch_decl(_rows_calls("predict", sl=slice(0, 256)),
            "lasso", "elasticnet", "elasticnet-l2end-no-intercept")
_batch_decl(_rows_calls("predict_proba", sl=slice(0, 256)), "logistic", "logistic-l1", "logistic-elasticnet",
            "logistic-unpenalized-no-intercept")
_batch_decl(_rows_calls("predict_proba", "predict", sl=slice(0, 256)), "logistic-multiclass")
_batch_decl(_rows_calls("decision_function", "predict", sl=slice(0, 256)), "svc", "svc-linear", "svc-poly")
_batch_decl(_rows_calls("decision_function", "predict", sl=slice(0, 256)), "linear-svc", "linear-svc-squared-hinge")
_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "linear-svr", "linear-svr-squared", "qn-squared", "qn-absolute")
_batch_decl(_rows_calls("score_samples", sl=(slice(0, 256), slice(0, 4))), "kde", "kde-weighted",
            "kde-tophat-sqeuclidean", "kde-epanechnikov-l1", "kde-exponential-chebyshev",
            "kde-cosine-minkowski")
# the cosine metric lane shifts every row by 8 (see _kde_lane); the shift is
# per element, so it is applied to the whole slice before any split
_batch_decl(_rows_calls("score_samples", sl=(slice(0, 256), slice(0, 4)),
                        prep=lambda Xh: (Xh + np.float32(8.0)).astype(np.float32)),
            "kde-linear-cosine")


def _batch_gp(ml, e, Xh):
    return [_BatchRows("predict(return_std=True)", Xh[:64, :4], lambda r: tuple(e.predict(r, return_std=True)))]


_batch_decl(_batch_gp, "gp", "gp-matern12", "gp-matern32", "gp-matern52-ard", "gp-normalize-y",
            "gp-optimize", "gp-optimize-restarts")
# GaussianProcessRegressor.sample_y factors the posterior covariance over ALL
# the rows of one call, so a row's draw depends on every other row asked with
# it: splitting the rows changes the covariance, by the reference's contract
# (gaussian_process/checks/sample_y.mojo, DEVIATION 2793)
_batch_decl("n/a:jointly-correlated (sample_y draws all rows of a call from one joint posterior)",
            "gp-sample-y", "gp-sample-y-normalize")
# UMAP.transform WAS batch-dependent by its own contract, and until
# lane/umap-batch-fix (2026-09-16) these two lanes carried a batch EXEMPTION
# saying so. It named four couplings, all of which are now per row
# (umap/transform.mojo and the CPU host restatement
# umap/host/umap_oracle.mojo, which stays character identical to it):
#   1. the sigma floor 0.001 * mean was over EVERY query's neighbor
#      distances and is now over the row's own k;
#   2. the edge schedule scaled each weight by the maximum over the whole
#      batch and now uses the row's own maximum;
#   3. the negative-sample counter hashed the batch-local edge ordinal
#      row * k + j, so a row's draws depended on its POSITION in the request,
#      and is now keyed on a hash of the row's own k neighbor indices;
#   4. with n_epochs == 0 the epoch count was 100 or 30 by n_queries and is
#      now 100 at every size. The lanes pass n_epochs=8, so this one was
#      never reached in any recorded column.
# So the exemption becomes a PART. A BATCH_MOVED here is now a defect, and it
# is the arm that would catch any of the four coming back. The claim it
# encodes was measured bitwise on the CPU host route and on Metal, both routes
# agreeing to the last bit, by umap/checks/batch_determinism_check.mojo,
# umap/checks/batch_determinism_device_check.mojo and
# umap/checks/batch_epoch_cliff_check.mojo.
# This is a deliberate divergence from cuML, whose transform couples a batch
# the same four ways (runner.cuh:549-554 epochs by inputs.n,
# fuzzy_simpl_set/naive.cuh:168 the mean_dist sigma floor,
# optimize_batch_kernel.cuh:267 Philox seeded by the batch COO row) and whose
# docstring says "the transform() function is stochastic" (umap.pyx:1475).
# The standing rule is not to reproduce a reference library's bug.


def _batch_umap(ml, e, Xh):
    """UMAP.transform, each row alone against the whole request."""
    return [_BatchRows("transform", np.ascontiguousarray(Xh[:64, :8]),
                       lambda r: (e.transform(r),))]


_batch_decl(_batch_umap, "umap")
def _kernel_variant_rows(X):
    return np.ascontiguousarray(X[:64, :4] * np.float32(0.125))


_batch_decl(_rows_calls("predict", prep=_kernel_variant_rows),
            "kernel-ridge-poly", "kernel-ridge-sigmoid", "kernel-ridge-laplacian")
_batch_decl(_rows_calls("transform", prep=_kernel_variant_rows),
            "nystroem-poly", "nystroem-sigmoid", "nystroem-laplacian")
_batch_decl(_rows_calls("predict", sl=(slice(0, 64), slice(0, 4))), "kernel-ridge")
_batch_decl(_rows_calls("transform", sl=(slice(0, 64), slice(0, 4))), "nystroem")
_batch_decl(_rows_calls("score_samples", "predict", "predict_proba", sl=(slice(0, 64), slice(0, 4))), "gmm")
_batch_decl(_rows_calls("score_samples", sl=(slice(0, 64), slice(0, 4))), "gmm-random-init")
# GaussianMixture.sample draws n_samples rows from the fitted model and reads no
# input rows, so there is no row axis to split (mixture/checks/sample.mojo)
_batch_decl("n/a:no-batch-axis (GaussianMixture.sample takes no input rows)", "gmm-sample", "gmm-random-init-sample")


def _batch_cholesky(ml, e, Xh):
    """The batch of a triangular solve is its right-hand sides, so each
    column of B is solved alone and against the whole B. Two columns, so the split is
    one and one."""
    B = np.ascontiguousarray(Xh[:256, :2])
    return [_BatchRows("solve (right-hand sides)", B.T,
                       lambda r: (np.asarray(e.solve(np.ascontiguousarray(r.T))).reshape(B.shape[0], -1).T,))]


_batch_decl(_batch_cholesky, "cholesky")


def _batch_forecast(ml, e, Xh):
    """No rows to split (a series batch would be a different fit); the
    held-out axis is the horizon, so the batch part asks for LENGTH
    invariance, forecast(p) equal to the first p steps of forecast(H)."""
    return [_BatchPrefix("forecast", FORECAST_HORIZON, lambda h: (e.forecast(h),), axis=-1)]


_batch_decl(_batch_forecast, "holtwinters", "holtwinters-multiplicative", "arima", "arima-011",
            "arima-seasonal-c")




def _batch_forecast_exog(ml, e, Xh):
    """The forecasters' LENGTH invariance with regressors (lane/arima-exog):
    forecast(p, exog=F[:, :p]) equal to the first p steps of forecast(H, F).
    A forecast step reads its own row of the future regressors and, when
    differenced, the rows `period` before it, never a later one, so a prefix
    of the future is enough for a prefix of the forecast."""
    F = _arima_exog_block(Xh, FORECAST_HORIZON)
    return [_BatchPrefix("forecast", FORECAST_HORIZON,
                         lambda h: (e.forecast(h, exog=np.ascontiguousarray(F[:, :h])),), axis=-1)]


_batch_decl(_batch_forecast_exog, "arima-exog", "arima-exog-seasonal")


def _batch_kpss(ml, e, Xh):
    """kpss_test takes a batch of series, one per column; each series tested
    alone against the four together."""
    S = np.ascontiguousarray(Xh[:512, :4])

    def fn(r):
        y = np.ascontiguousarray(r.T)
        k = r.shape[0]
        flat = ml.kpss_test(y, d=0)
        diffed, stat = ml.kpss_test(y, d=1, D=1, s=12, return_statistic=True)
        return tuple(np.asarray(a).reshape(k, -1) for a in (flat, diffed, stat))
    return [_BatchRows("kpss_test", S.T, fn)]


_batch_decl(_batch_kpss, "kpss")


def _batch_gemm_pinned(ml, e, Xh):
    """GEMM's batch is its row count m; contract 6.1 says the leaf size may
    not read it. Rows of A alone against the whole A, OP_NN."""
    B = np.ascontiguousarray(Xh[256:320].T).astype(np.float32)          # d x 64
    return [_BatchRows("matmul OP_NN", Xh[:256].astype(np.float32),
                       lambda r: (np.asarray(ml.linalg.matmul(r, B, identical=True)),))]


def _batch_gemm_transposed(ml, e, Xh):
    b = np.ascontiguousarray(Xh[256:384]).astype(np.float32)             # 128 x d
    c = np.ascontiguousarray(Xh[384:384 + Xh.shape[1]]).astype(np.float32)   # d x d
    a = Xh[:256].astype(np.float32)
    return [_BatchRows("matmul OP_NT", a, lambda r: (np.asarray(ml.linalg.matmul(r, b, transpose_b=True, identical=True)),)),
            _BatchRows("matmul OP_TN", a, lambda r: (np.asarray(ml.linalg.matmul(np.ascontiguousarray(r.T), c,
                                                                                 transpose_a=True, identical=True)),))]


_batch_decl(_batch_gemm_pinned, "gemm-pinned")
_batch_decl("n/a:profile lane; the products are hashed whole", "gemm-bf16", "gemm-int8", "gemm-int15")
# lane/linalg-public (2026-09-19). A factorization is a GLOBAL REDUCTION over
# every row of its input: the Householder QR folds each column's norm across
# all n_rows, and the Jacobi sweeps run to convergence on the whole matrix.
# Splitting the rows does not give a batch of the same call, it gives a
# DIFFERENT MATRIX with a different factorization, and there is no per-row
# output to hold against a whole-batch one. `eigh` has no row axis at all --
# its input is n x n and both axes are the same object.
_batch_decl("n/a:whole-matrix-decomposition (a factorization reduces over every row; "
            "splitting the rows gives a different matrix, not a batch of the same call, "
            "and there is no per-row output)",
            "linalg-qr", "linalg-eigh", "linalg-svdvals")
_batch_decl(_batch_gemm_transposed, "gemm-transposed")
# The function, tokenizer, optimizer and byte LM trainer lanes
# (lane/cpu-training-batch-fill-func, 2026-09-15). Each lane was read against
# its public API for an axis whose elements may not read their neighbors; the
# ones that have one declare it below, the rest name the missing method.

#: the batch of global replicate, fold or parameter-row indices these parts ask
BATCH_RANGE_ROWS = 64


def _range_rows(label, n, fn, min_batch=1, refusal=None):
    """A _BatchRows over the global indices [0, n) of a call whose `first`
    handle addresses a contiguous range (resample's r_first). The harness
    only ever hands contiguous windows R[a:b], so a window is the call
    `fn(first=a, count=b - a)`; anything else is refused, not re-indexed."""
    idx = np.arange(n, dtype=np.int64).reshape(n, 1)

    def call(r):
        first, count = int(r[0, 0]), int(r.shape[0])
        if not np.array_equal(r[:, 0], np.arange(first, first + count, dtype=np.int64)):
            raise ValueError(f"{label}: a range call needs a contiguous window, got {r[:, 0].tolist()}")
        return fn(first, count)
    return _BatchRows(label, idx, call, min_batch, refusal)


#: bootstrap refuses ONE replicate by name, because its standard error is the
#: ddof=1 deviation of the distribution (resample/checks/intervals.mojo); its
#: replicates are asked in windows of two, as the coordinate descent predict is
BOOTSTRAP_ONE_REFUSAL = "the standard error needs at least 2 resamples"


def _batch_resample_inputs(Xh, values=4096):
    """The bootstrap and permutation-test lanes' inputs, derived from the
    held-out rows by the same rules (labels_for's targets): yr's first
    `values` values, yr paired with column 3, and the two label groups' first
    512 rows (the lane's fallback when a group is short). Column 3 alone is
    constant over the first 1024 denormal rows, where pearson refuses by
    name; the lane's pairing is not. `values` is the lane's own sample size:
    the bootstrap lane passes 1024 (2026-11-05, lane/slow-verification-lanes),
    the permutation-test lane keeps the default."""
    ych, yrh = labels_for(Xh, HELDOUT_SEED)
    x = np.ascontiguousarray(yrh[:values]).astype(np.float32)
    two = np.ascontiguousarray(np.stack([yrh[:values], Xh[:values, 3]], 1).astype(np.float32))
    a = np.ascontiguousarray(yrh[:4096][ych[:4096] == 0][:512])
    b = np.ascontiguousarray(yrh[:4096][ych[:4096] == 1][:512])
    if a.size < 8 or b.size < 8:
        a, b = np.ascontiguousarray(yrh[:512]), np.ascontiguousarray(yrh[512:1024])
    return x, two, a, b


#: bootstrap statistics asked by the batch part: every STATISTICS arm, the
#: two sorted ones (quantile, trimmed_mean) and the two paired ones included
BATCH_BOOTSTRAP_ARMS = (("mean", dict(statistic="mean")), ("std", dict(statistic="std")),
                        ("quantile", dict(statistic="quantile", q_or_prop=0.25)),
                        ("trimmed_mean", dict(statistic="trimmed_mean", q_or_prop=0.1)),
                        ("pearson", dict(statistic="pearson")), ("diff_means", dict(statistic="diff_means")))


def _batch_resample(bootstrap, permutation_test, prefix="", values=4096):
    """resample's own batch-invariance handle (python/mojolearn/resample.py
    module docstring: "replicates [r_first, r_first + n_resamples) of one run
    are bit-identical to the corresponding slice of a whole run"): replicate
    r of `distribution` and permutation r of `null_distribution` alone
    (n_resamples=1, r_first=r) against 64 of them and the split 1, 7, 56.
    The point estimate, interval, standard error and p-value are reductions
    over the run and are not asked."""
    def spec(ml, e, Xh):
        x, two, a, b = _batch_resample_inputs(Xh, values)
        calls = []
        for name, kw in BATCH_BOOTSTRAP_ARMS:
            data = two if kw["statistic"] in ("pearson", "diff_means") else x
            calls.append(_range_rows(
                f"{prefix}bootstrap {name} distribution", BATCH_RANGE_ROWS,
                lambda first, count, data=data, kw=kw: (np.asarray(bootstrap(
                    data, n_resamples=count, r_first=first, random_state=3, **kw).distribution),),
                min_batch=2, refusal=BOOTSTRAP_ONE_REFUSAL))
        calls.append(_range_rows(
            f"{prefix}permutation_test diff_means null_distribution", BATCH_RANGE_ROWS,
            lambda first, count: (np.asarray(permutation_test(
                a, b, statistic="diff_means", n_resamples=count, r_first=first, random_state=3).null_distribution),)))
        return calls
    return spec


def _batch_bootstrap_lane(ml, e, Xh):
    # 1024 values, the lane body's own sample size (2026-11-05,
    # lane/slow-verification-lanes): the 126 range calls per cell scaled with it.
    return _batch_resample(ml.resample.bootstrap, ml.resample.permutation_test, values=1024)(ml, e, Xh)[:-1]


def _batch_permutation_lane(ml, e, Xh):
    return _batch_resample(ml.resample.bootstrap, ml.resample.permutation_test)(ml, e, Xh)[-1:]


def _batch_silhouette_chunks(ml, e, Xh):
    """silhouette_samples' batch is cuML's chunk, not a row subset: a
    sample's coefficient reads every other row, so rows alone would be a
    different input. The docstring (_metrics_impl.py::silhouette_score,
    chunksize) says chunk sizes are "gated to one byte pattern", and both the
    GPU binding and metrics/host/metrics_oracle.mojo take the chunk. A window
    [a, b) is therefore the whole sample scored at chunksize = b - a with rows
    [a, b) read back: row i at chunksize 1 and at 1, 7 and 248 against 256."""
    X4 = np.ascontiguousarray(Xh[:256, :4]).astype(np.float32)
    labels = (np.arange(256) % 4).astype(np.int32)
    idx = np.arange(256, dtype=np.int64).reshape(256, 1)

    def fn(r):
        a, b = int(r[0, 0]), int(r[-1, 0]) + 1
        s = np.asarray(ml.metrics.silhouette_samples(X4, labels, chunksize=b - a))
        return (np.ascontiguousarray(s[a:b]),)
    return [_BatchRows("silhouette_samples (chunksize = window rows)", idx, fn)]


def _batch_cross_val(ml, e, Xh):
    """cross_val_score's batch is its folds: a fresh clone per fold
    (model_selection.py, "fitting a fresh clone serially"), so fold k's
    score may not read the other folds. Three explicit unshuffled folds of
    768 held-out rows (column 0 the target, columns 1.. the features), passed
    as the index pairs `cv` accepts; each fold alone against the three."""
    Xf = np.ascontiguousarray(Xh[:768, 1:]).astype(np.float32)
    y = np.ascontiguousarray(Xh[:768, 0]).astype(np.float32)
    rows = np.arange(768)
    folds = [(np.ascontiguousarray(np.concatenate([rows[:256 * k], rows[256 * (k + 1):]])),
              np.ascontiguousarray(rows[256 * k:256 * (k + 1)])) for k in range(3)]
    idx = np.arange(3, dtype=np.int64).reshape(3, 1)
    return [_BatchRows("cross_val_score (folds)", idx, lambda r: (np.asarray(ml.model_selection.cross_val_score(
        _gbdt(ml.GradientBoostingRegressor, n_estimators=2, max_depth=4), Xf, y,
        cv=[folds[int(k)] for k in r[:, 0]]), dtype=np.float64),))]


def _batch_optim_rows(label, seed, make, steps):
    """An optimizer over ONE (64, 8) parameter tensor: rows of the tensor
    are the batch (the optimizer contract's parameter-count invariance clause
    is stated for max_norm=None, _training_impl.py::_Optimizer.step, so no
    call here clips; clip_grad_norm_ and max_norm are a function of every
    gradient in the registry by contract 3.5 and have no such axis). A
    window of rows is a fresh optimizer over those rows' parameters, stepped
    with those rows' gradients; the parameters and both moment buffers after
    the steps are compared row by row."""
    P = _hw((BATCH_RANGE_ROWS, 8), f"batch:{seed}:p", -0.5, 0.5)
    G = [_hw((BATCH_RANGE_ROWS, 8), f"batch:{seed}:g{j}", -1.0, 1.0) for j in range(4)]
    idx = np.arange(BATCH_RANGE_ROWS, dtype=np.int64).reshape(BATCH_RANGE_ROWS, 1)

    def fn(r):
        k = r[:, 0]
        p = np.ascontiguousarray(P[k])
        o = make(p)
        steps(o, [np.ascontiguousarray(g[k]) for g in G])
        n = p.shape[0]
        return (p, np.asarray(o.exp_avg).reshape(n, 8), np.asarray(o.exp_avg_sq).reshape(n, 8))
    return _BatchRows(label, idx, fn)


def _two_steps(o, g):
    o.step([g[0]])
    o.step([g[1]])


def _batch_optim_sgd(ml, e, Xh):
    """The optim-sgd lane's two SGD arms without the clip."""
    T = ml.training
    return [_batch_optim_rows("SGD nesterov weight_decay ConstantLR warmup", "sgd-nesterov",
                              lambda p: T.SGD([p], lr=1e-2, momentum=0.9, dampening=0.0, nesterov=True,
                                              weight_decay=0.01, lr_schedule=T.ConstantLR(1e-2, warmup_steps=2)),
                              _two_steps),
            _batch_optim_rows("SGD dampening", "sgd-dampening",
                              lambda p: T.SGD([p], lr=1e-2, momentum=0.9, dampening=0.5, nesterov=False),
                              _two_steps)]


def _batch_optim_adam(ml, e, Xh):
    """The optim-adam-clip lane's Adam and accumulated AdamW arms without
    the clip (T = 256 at A = 2, the lane's split)."""
    T = ml.training
    return [_batch_optim_rows("Adam weight_decay WarmupLinearLR", "adam",
                              lambda p: T.Adam([p], lr=1e-3, weight_decay=0.01,
                                               lr_schedule=T.WarmupLinearLR(1e-3, warmup_steps=2, total_steps=8,
                                                                            min_lr=0.0)),
                              _two_steps),
            _batch_optim_rows("AdamW step_accumulated A=2", "adamw0",
                              lambda p: T.AdamW([p], lr=1e-3, weight_decay=0.0, accumulation_steps=2),
                              lambda o, g: (o.step_accumulated([[g[0]], [g[1]]], 256),
                                            o.step_accumulated([[g[2]], [g[3]]], 256)))]


def _batch_saved_model_host(ml, e, Xh):
    """The saved-model host inference part: the LOADED HostForest's two
    prediction entries over held-out rows. A row's answer must not depend on
    how many other rows were in the call -- the forest host binding walks
    trees row by row and writes one output slab, so a row-block bug in that
    walk shows up here and nowhere else in this lane. Only the `est` model
    (the RandomForestClassifier archive) is reachable from a declaration;
    the GBDT and groves models are the lane body's."""
    R = np.ascontiguousarray(Xh[:64])
    return [_BatchRows("HostForest.predict", R, lambda r: (np.asarray(e.predict(r)),)),
            _BatchRows("HostForest.predict_proba", R, lambda r: (np.asarray(e.predict_proba(r)),))]


def _batch_lowbit_conversions(ml, e, Xh):
    """The low-bit part: `pack_one` and `materialize_one` over held-out
    rows. bf16 is elementwise, so its rows are trivially separable; INT8 IS
    NOT ELEMENTWISE -- the exponent is per row (contract L-3) -- and this is
    the part that says the row's exponent is a function of that row and not
    of the block it was packed with. The outputs' leading axis is the rows:
    the bf16 bits, the int8 codes, the per-row exponents and the two
    materialized float32 blocks."""
    R = np.ascontiguousarray(Xh[:64, :LOWBIT_COLS]).astype(np.float32)

    def fn(r):
        bf = ml.lowbit.pack_one(r, "bfloat16")
        q8 = ml.lowbit.pack_one(r, "int8")
        return (np.asarray(bf.bits), np.asarray(q8.codes), np.asarray(q8.exponents),
                np.asarray(ml.lowbit.materialize_one(bf)), np.asarray(ml.lowbit.materialize_one(q8)))

    return [_BatchRows("pack_one + materialize_one", R, fn)]


_batch_decl(_batch_saved_model_host, "saved-model-host-infer")
_batch_decl(_batch_lowbit_conversions, "lowbit-conversions")
# `grad-accumulation` HAS no batch axis to vary: the A microbatches ARE the
# split whose arithmetic the lane hashes, exactly as the optimizer lanes'
# step is (the `optimizer-step` and `training-step` reasons above). Asking
# the same call with fewer microbatches is a DIFFERENT accumulation, not the
# same answer in a smaller batch.
_batch_decl("n/a:accumulation-step (the A microbatches are the arithmetic the lane hashes; a call with "
            "fewer of them is a different accumulation, not a smaller batch of the same one)",
            "grad-accumulation")
_batch_decl("n/a:scalar-reduction (accuracy_score, adjusted_rand_score, v_measure_score, r2_score and "
            "silhouette_score each return one float over every row, python/mojolearn/_metrics_impl.py; the "
            "per-sample silhouette_samples is asked on metrics-classification)", "metrics")
_batch_decl(_batch_silhouette_chunks, "metrics-classification")
_batch_decl("n/a:global-contingency-reduction (three scalar scores over all labels; no per-row output)",
            "metrics-homogeneity-completeness")
_batch_decl("n/a:corpus-global-vocabulary-training (pair counts depend on the complete corpus; no per-row output)",
            "bpe-trainer", "bpe-vocabulary", "tokenized-corpus")
_batch_decl(_batch_cross_val, "cross-val")
# The fold PARTITION is metadata, not an inference call: the lane fits nothing
# and asks nothing for a row's answer, so there is no batch axis to vary
# (lane/data-ordering-determinism, 2026-09-16).
_batch_decl("n/a:function", "cross-val-folds")
# ---- lane/unlaned-public-algorithms (2026-09-20), the six laneless entries.
#
# THE DECODE SESSIONS HAVE NO BATCH AXIS TO VARY, and this needed thinking
# about rather than defaulting to the `predict`-shaped declaration every
# estimator gets. The batch part's question is "does a row's answer depend on
# which other rows were in the call". A resident decode session is opened FOR
# a fixed batch: `state.batch_size` sizes the device buffers the session
# builds once, and `step` refuses any other row count BY NAME
# (`the session holds N rows, x has B = M`). Asking two of the session's rows
# alone is therefore not the same call on a smaller batch, it is a DIFFERENT
# SESSION on a different state, whose answer belongs to the per-call `step`
# that `mamba1` and `transformer` already declare and that this lane's own
# cell holds the session to byte for byte. `batchscale` is the same fact at
# serving scale and is left at its default for the same reason.
_batch_decl("n/a:fixed-session-batch (a decode session is opened for state.batch_size and its step refuses any "
            "other row count by name, so a row alone is a different session and not a smaller batch of this "
            "call; the per-call step the session is held to carries the batch part on the mamba1 and "
            "transformer lanes)",
            "mamba1-decode-session", "transformer-decode-session")
# `language-model-config` (lane/laneless-public-classes, 2026-09-19) is a
# FROZEN DATACLASS. `parameter_shapes`, `offsets`, `n_total` and `profile`
# are functions of the CONFIG, not of any input rows -- the lane passes no
# data at all -- so there is no batch axis to hold a whole-batch answer
# against, and no smaller batch to ask for.
_batch_decl("n/a:no-input-rows (a frozen config object; its shapes and offsets are functions of the config, and the lane passes no data)", "language-model-config")
_batch_decl(_batch_bootstrap_lane, "bootstrap")
_batch_decl(_batch_permutation_lane, "permutation-test")
_batch_decl("n/a:scalar-fold (resample.monte_carlo_integrate returns only integral, mean, volume and closed_form "
            "folded over [i_first, i_first + n_samples) by the pinned chunk tree, python/mojolearn/resample.py:196; "
            "no per-sample output exists to compare an i_first range against)", "monte-carlo")
def _batch_tokenizer(ml, e, Xh):
    """BpeTokenizer.encode_batch and decode_bytes_batch
    (lane/inference-tokenizer-neural, 2026-09-15). A row of the held-out
    slice is one document: its 8 * d float64 bytes, so a batch is 64
    documents of binary text with every byte value in reach. Each
    document's ids in the whole batch must be its ids alone and in any
    split; the decode call reads the whole batch's ids back.
    MOJOLEARN_TOKENIZER_BATCH_SABOTAGE=1 in the binding swaps ids across
    document boundaries and must read BATCH_MOVED."""
    R = np.ascontiguousarray(Xh[:64])
    ids_rows = [np.asarray(i, dtype=np.int32)
                for i in e.encode_batch([r.tobytes() for r in R], allow_endoftext=True)]

    def enc(r):
        return (_PerRow(np.asarray(i, dtype=np.int32)
                        for i in e.encode_batch([row.tobytes() for row in r], allow_endoftext=True)),)

    def dec(r):
        return (_PerRow(np.frombuffer(b, dtype=np.uint8)
                        for b in e.decode_bytes_batch([ids_rows[int(k)].tolist() for k in r[:, 0]])),)

    return [_BatchRows("encode_batch", R, enc),
            _BatchRows("decode_bytes_batch", np.arange(len(R), dtype=np.int64).reshape(-1, 1), dec)]


_batch_decl(_batch_tokenizer, "tokenizer")


# ------------------------------------------- the Hugging Face loading path
# `hf-checkpoint` reads a file and plans a shape: no fitted model, no rows
# in and no per-row output, so there is no batch axis to vary.
_batch_decl("n/a:function (a header parse, a memoryview cast and the option matrix; the lane fits nothing and "
            "asks nothing for a row's answer)", "hf-checkpoint")
# `models.Tokenizer` has ONE document per call: `encode`, `encode_bytes`,
# `decode` and `decode_bytes` all take a single text (python/mojolearn/
# models/tokenizer.py). `BpeTokenizer.encode_batch` -- the entry the
# `tokenizer` lane's part uses -- has no counterpart here, and the GPT-2
# door this class opens is built per instance from the token bytes, so a
# batch call would be the harness's own loop and not a surface the class
# offers. The day `Tokenizer` grows a batch entry this becomes a part.
_batch_decl("n/a:no-batch-axis (mojolearn.models.Tokenizer encodes and decodes one document per call; it has no "
            "encode_batch, and a loop written here would test the harness, not the class)", "hf-tokenizer")


def _batch_hf_causal_lm(ml, e, Xh):
    """CausalLM.forward from a zero state: each sequence alone against the
    whole batch of 4, and every prefix length against L = 12. The API takes
    no padding and no ragged batch, so the batch is same-length sequences,
    as the Samba and byte LM parts' is. `e` is the lane's Llama model, the
    first of HF_ARCHITECTURES; the other seven are hashed in `every` and
    are not asked again here, because a batch part per architecture would
    cost eight times the calls to test one splitting rule."""
    ids = _ids(Xh, HF_LM_BATCH, HF_LM_LEN, HF_LM_VOCAB)

    def fwd(rows):
        return (np.asarray(e.forward(ml.Array.from_buffer(np.ascontiguousarray(rows)))),)

    return [_BatchRows("forward", ids, fwd),
            _BatchPrefix("forward", HF_LM_LEN, lambda p: fwd(ids[:, :p]), axis=1)]


_batch_decl(_batch_hf_causal_lm, "hf-causal-lm")


_batch_decl(_batch_optim_sgd, "optim-sgd")
_batch_decl(_batch_optim_adam, "optim-adam-clip")


def _batch_optim_maximize(ml, e, Xh):
    # As the existing optim-adam-clip batch arm, coordinate slicing excludes
    # global clipping (a reduction over every parameter), but retains maximize.
    T = ml.training
    return [_batch_optim_rows("maximize " + name + " (without global clip)", "maximize-" + name,
               lambda p, cls=cls, kw=kw: cls([p], maximize=True, **kw), _two_steps)
            for name, cls, kw in (
                ("SGD", T.SGD, dict(lr=1e-2, momentum=0.9, nesterov=True, weight_decay=0.01)),
                ("Adam", T.Adam, dict(lr=1e-3, weight_decay=0.01)),
                ("AdamW", T.AdamW, dict(lr=1e-3, weight_decay=0.01)))]


_batch_decl(_batch_optim_maximize, "optim-maximize", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:mean-reduction-fixed-batch (LanguageModelHostTrainer has train_step and loss only, and loss IS a "
            "step, python/mojolearn/_byte_lm_host.py:392-429; one loss and one update from mean cross-entropy "
            "over ids of the profile's fixed (batch, length + 1), so no output belongs to one sequence; the "
            "per-sequence logits are asked by byte-lm-host-infer; lane/batch-invariance-2's batchgrad records the "
            "same reason for this lane and its batchscale and ragged parts do not ask it)", "byte-lm-host-train")
# metrics.fowlkes_mallows_score (lane/cpu-training-small-gaps) keeps the reason main gave it
_batch_decl("n/a:function", "metrics-fowlkes-mallows")
_batch_decl("n/a:scalar-reduction (score(X, y, sample_weight) returns one float over every row it is "
            "handed, python/mojolearn/_gbdt_adapters.py and _forest_protocol.py; the predict and "
            "predict_proba it wraps keep their batch parts on gbdt-adapter-clf, gbdt-adapter-reg, "
            "rf-clf and rf-reg)", "gbdt-adapter-score-weighted", "rf-score-weighted")


def _batch_cross_entropy(ml, e, Xh):
    """reduction='none' is per row (the loss contract says N is a launch
    shape for everything except L12). Rows are indices into one logits slab and
    one target vector, so a chunk is handed exactly its rows' bytes."""
    T = ml.training
    logits = _hw((64, 16), "ce:logits", -2.0, 2.0)
    t = (_ids(Xh, 1, 64).reshape(64) % 16).astype(np.int32)
    idx = np.arange(64, dtype=np.int64).reshape(64, 1)
    return [_BatchRows("cross_entropy(reduction='none')", idx,
                       lambda r: (np.asarray(T.cross_entropy(np.ascontiguousarray(logits[r[:, 0]]),
                                                             np.ascontiguousarray(t[r[:, 0]]), reduction="none")),))]


def _batch_training_primitives(ml, e, Xh):
    T = ml.training
    V, D, N, K = 64, 32, 64, 16
    w_emb = _hw((V, D), "prim:emb", -0.25, 0.25)
    g = np.ascontiguousarray(np.abs(_hw((D,), "prim:rms", 0.5, 1.5)))
    w_lin = _hw((K, D), "prim:lin", -0.25, 0.25)
    xh = np.ascontiguousarray(_seq(Xh, 1, N, D).reshape(N, D))
    idh = (_ids(Xh, 1, N).reshape(N) % V).astype(np.int32)
    idx = np.arange(N, dtype=np.int64).reshape(N, 1)
    take = lambda a, r: np.ascontiguousarray(a[r[:, 0]])
    return [_BatchRows("embedding_forward", idx, lambda r: (np.asarray(T.embedding_forward(w_emb, take(idh, r))),)),
            _BatchRows("rms_norm_forward", idx, lambda r: (np.asarray(T.rms_norm_forward(take(xh, r), g, 1e-5)),)),
            _BatchRows("linear_forward", idx, lambda r: (np.asarray(T.linear_forward(take(xh, r), w_lin)),))]


def _batch_ivf(ml, e, Xh):
    """A search is row-wise in its queries (policy 3 rebuilds the same index
    from the same fit rows on every call), so each query alone against 64."""
    return [_BatchRows("search", Xh[:64], lambda r: e.search(r) + (e.n_candidates_,))]


def _batch_embedding(ml, e, Xh):
    """The gather is row-wise in the ids; each id alone against 64."""
    idh = (_ids(Xh, 1, 64).reshape(64) % e.num_embeddings).astype(np.int32)
    idx = np.arange(64, dtype=np.int64).reshape(64, 1)
    return [_BatchRows("forward", idx, lambda r: (np.asarray(e.forward(np.ascontiguousarray(idh[r[:, 0]]))),))]


# `par-ivf` (lane/laneless-public-classes, 2026-09-19) runs the SAME query
# through the distributed driver, so it takes the SAME batch part as its
# base lane -- the pattern every other `par-*` lane follows (par-iforest
# with iforest, par-svm with svc, par-gp with gp).
_batch_decl(_batch_ivf, "ivf", "ivf-euclidean")


def _batch_ivf_extend(ml, e, Xh):
    """extend is row-wise in the new rows' LISTS: a row's list comes from the
    fixed centres alone, so each held-out row extended alone, and in pieces,
    must name the list it names inside the whole batch of 64. Every call
    extends a fresh clone of the fitted index; the ids are not compared,
    because a row's id is its position in the extension by contract."""
    return [_BatchRows("extend (new-row lists)", Xh[:64],
                       lambda r: (np.asarray(_ivf_copy(ml, e).extend(r).extend_labels_),))]


_batch_decl(_batch_ivf_extend, "ivf-extend")
_batch_decl(_batch_embedding, "embedding", "embedding-sort")
_batch_decl(_batch_cross_entropy, "cross-entropy-arms")
def _batch_select_d(ml, e, Xh):
    # A sample here is a time series: split series columns, never time steps.
    series_rows = np.ascontiguousarray(_select_d_series(Xh[:256, :8]).T)
    return [_BatchRows(f"select_d D={D}", series_rows,
                      lambda rows, D=D: (np.asarray(ml.select_d(np.ascontiguousarray(rows.T),
                          D=D, s=12 if D else 0, d_max=2-D)),)) for D in (0, 1)]


_batch_decl(_batch_select_d, "select-d")

_batch_decl(_batch_training_primitives, "training-primitives")
_batch_decl("n/a:ordered-shard-reduction (the specified shard order defines the sum; no per-row prediction)",
            "ordered-gradient-sum")

#: the sequence models' held-out batch: 8 sequences of 16, so eight rows alone
SEQ_BATCH, SEQ_LEN = 8, 16


def _batch_byte_lm(ml, e, Xh):
    """logits `[B, L, vocab]`, each sequence alone against 16 of them, and
    every prefix length against the whole length (the model is causal and
    prefills from position 0, so position t may not read the length)."""
    shape = _byte_lm_shape(ml, e)
    ids = _ids(Xh, 16, shape.length)
    return [_BatchRows("logits", ids, lambda r: (np.asarray(e.logits(r)),)),
            _BatchPrefix("logits", shape.length, lambda p: (np.asarray(e.logits(np.ascontiguousarray(ids[:, :p]))),),
                         axis=1)]


_batch_decl(_batch_byte_lm, "byte-lm", "byte-lm-resident", "byte-lm-host-infer", "byte-lm-host-infer-threaded")


def _batch_block(ml, e, Xh):
    """forward `(B, L, d_model)` from a zero state, each sequence alone
    against 8, and every prefix length against L = 16. The API has no
    padding or ragged batch, so the batch is same-length sequences."""
    x = _seq(Xh, SEQ_BATCH, SEQ_LEN, 32)
    return [_BatchRows("forward", x, lambda r: (np.asarray(e.forward(r)),)),
            _BatchPrefix("forward", SEQ_LEN, lambda p: (np.asarray(e.forward(np.ascontiguousarray(x[:, :p, :]))),),
                         axis=1)]


_batch_decl(_batch_block, "mamba1", "mamba2", "mamba3", "mamba2-dtlimit",
            "mamba1-bf16w", "mamba1-int8w", "mamba2-bf16w", "mamba2-int8w", "mamba3-bf16w", "mamba3-int8w")
_batch_decl(lambda ml, e, Xh: _batch_block(ml, _neural_inference(ml, "transformer", e), Xh),
            "transformer", "transformer-window", "transformer-bf16w", "transformer-int8w")



# The 2026-09-14 night par-* lanes. The query drivers ARE inference, so their
# batch part goes through the driver: one driver is opened per part and
# reused by every alone, split and whole call (a pool per call would start
# twenty worker processes per call), then closed by _probe_batch.
_BATCH_CLOSE = []




# ---------------------------------------------------------------- the batchgrad part (2026-09-15)
# See `batchgrad` in the module docstring. The backward twin of the batch
# part, opt-in (`--batch-grad`), declared OUTSIDE the lane bodies like BATCH
# so no train, infer, model or batch hash moves because of it. A declaration
# is an `n/a:<reason>` string or a function `(ml, est, Xh) -> [call, ...]`
# whose calls are _BatchRows (a per-row gradient: every split is claimed),
# _GradAccum (a gradient summed over rows: only clause 9.2's aligned splits
# are claimed) or _GradCarry (the embedding carry: every split is claimed).

#: the batchgrad sabotage: `1` (or `bit`) flips one bit of every whole-batch
#: gradient, so every hashed cell MUST read BATCH_MOVED; `serial` replaces
#: clause 9.2 condition 5's balanced tree with a running pair sum, which the
#: contract says is inert at A <= 2 and fixture-dependent at A = 4, so its
#: result is recorded and not required
BATCHGRAD_SABOTAGE_ENV = "MOJOLEARN_IDENTITY_BATCHGRAD_SABOTAGE"

#: the microbatch counts asked of every accumulated gradient; the ones clause
#: 9.2 refuses at the call's token count are recorded n/a with that reason
GRAD_ACCUM_SPLITS = (2, 4, 8)

#: the reason the batch part's uneven split (1, 7, rest) is never asked of an
#: accumulated gradient, from training/IDENTICAL_OPTIMIZER_CONTRACT.md
GRAD_UNEVEN_SPLIT_NA = ("n/a:split 1,7,rest (optimizer contract clause 9.2: three unequal pieces, "
                        "A = 3 is not a power of two (condition 4) and the pieces are not complete "
                        "subtrees (condition 3))")

BATCHGRAD = {}


def _batchgrad_decl(spec, *names):
    for n in names:
        if n in BATCHGRAD:
            raise RuntimeError(f"identity_break: lane {n!r} has two batchgrad declarations")
        BATCHGRAD[n] = spec


class _GradAccum:
    """One gradient that is a SUM over the rows of a call (a weight
    gradient). `fn(a, b)` returns `{name: array}` for rows [a, b) of the
    call's input; `n` rows of `tokens_per_row` tokens make the call's token
    count T. The harness computes the whole-batch gradient, then for every A
    in GRAD_ACCUM_SPLITS asks `training.accumulation_is_aligned(T, A)`; an
    aligned split is computed as A equal row pieces combined by
    `training.accumulate_grads(pieces, tokens=T)` (the balanced tree,
    condition 5) and every tensor in `claimed` must equal the whole batch
    byte for byte. A tensor NOT in `claimed` is REPORTED: its contraction is
    not the v1 GEMM over the token count (a serial fold, the run-sorted
    embedding fold), so clause 9.2 does not reach it; whether it moved is
    part of the hash (the same arithmetic on every vendor gives the same
    pattern) and never a failure. A split the clause refuses is the negative
    control: it is combined with `tokens=None` (the tree with no alignment
    claim) and the number of claimed tensors that MOVED is recorded, not
    required. `why` names the source that sorts the tensors."""

    def __init__(self, label, n, tokens_per_row, fn, claimed, why):
        self.label, self.n, self.tokens_per_row, self.fn = label, int(n), int(tokens_per_row), fn
        self.claimed, self.why = frozenset(claimed), why


class _GradCarry:
    """One gradient accumulated by CARRY (embedding contract 7.4: the second
    microbatch's fold continues from the first's stored accumulator, bit
    exact at EVERY split, no alignment condition). `fresh(a, b)` is the
    gradient of positions [a, b) from +0.0 and `carry(a, b, g)` continues
    `g`. Asked at the batch part's uneven split and at a split every
    `BATCH_ALONE` positions."""

    def __init__(self, label, n, fresh, carry):
        self.label, self.n, self.fresh, self.carry = label, int(n), fresh, carry


def _as_named(out):
    return {k: np.ascontiguousarray(np.asarray(v)) for k, v in out.items()}


def _flip_first_float(a):
    a = np.ascontiguousarray(a)
    raw = bytearray(a.tobytes())
    if raw:
        raw[0] ^= 1
    return np.frombuffer(bytes(raw), dtype=a.dtype).reshape(a.shape)


def _first_diff(a, b):
    ab, bb = a.tobytes(), b.tobytes()
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"whole {a.dtype.str}{list(a.shape)} vs {b.dtype.str}{list(b.shape)}"
    size = a.dtype.itemsize
    e = _first_byte_diff(ab, bb) // size
    return f"element {e}: whole {_elem_hex(ab, size, e)} vs {_elem_hex(bb, size, e)}"


def _eval_grad_accum(ml, call, sabotage, digest, notes):
    T = ml.training
    whole = _as_named(call.fn(0, call.n))
    names = sorted(whole)
    unknown = sorted(call.claimed - set(names))
    if unknown:
        raise ValueError(f"{call.label}: claimed tensors {unknown} are not in the gradient {names}")
    if sabotage in ("1", "bit"):
        hit = next((k for k in names if k in call.claimed), names[0])
        whole[hit] = _flip_first_float(whole[hit])
    tokens = call.n * call.tokens_per_row
    reported, asked = [], []
    notes.append(f"{call.label}: {GRAD_UNEVEN_SPLIT_NA}")
    for a in GRAD_ACCUM_SPLITS:
        if call.n % a:
            notes.append(f"{call.label}: A={a} n/a:{call.n} rows are not divisible into {a} equal pieces")
            continue
        aligned = bool(T.accumulation_is_aligned(tokens, a))
        rows = call.n // a
        pieces = [_as_named(call.fn(j * rows, (j + 1) * rows)) for j in range(a)]
        for j, p in enumerate(pieces):
            if sorted(p) != names:
                raise ValueError(f"{call.label}: piece {j} of A={a} has tensors {sorted(p)}, whole has {names}")
        if sabotage == "serial" and aligned:
            acc = [pieces[0][k] for k in names]
            for p in pieces[1:]:
                acc = T.accumulate_grads([acc, [p[k] for k in names]], tokens=None)
            comb = acc
        else:
            comb = T.accumulate_grads([[p[k] for k in names] for p in pieces], tokens=tokens if aligned else None)
        comb = dict(zip(names, (np.ascontiguousarray(np.asarray(c)) for c in comb)))
        moved = [k for k in names if comb[k].tobytes() != whole[k].tobytes()]
        if not aligned:
            n_claimed = sum(k in call.claimed for k in moved)
            notes.append(f"{call.label}: A={a} n/a:clause 9.2 refuses T={tokens} at A={a}; negative control "
                         f"(tokens=None): {n_claimed} of {len(call.claimed)} claimed tensors moved")
            asked.append(f"A{a}:refused:{n_claimed}")
            continue
        asked.append(f"A{a}:aligned")
        for k in moved:
            if k in call.claimed:
                return (f"BATCH_MOVED:{call.label}:A={a} of T={tokens} (clause 9.2 aligned) tensor {k} "
                        f"{_first_diff(whole[k], comb[k])}")
            reported.append(f"A{a}:{k}")
    if reported:
        notes.append(f"{call.label}: REPORTED (not claimed; {call.why}) moved at aligned splits: {reported}")
    digest.update(f"accum:{call.label}:{call.n}x{call.tokens_per_row}:{','.join(asked)}:"
                  f"claimed={','.join(sorted(call.claimed))}:reported-moved={','.join(reported)}".encode())
    for k in names:
        digest.update(f"{k}{whole[k].dtype.str}{whole[k].shape}".encode())
        digest.update(whole[k].tobytes())
    return None


def _eval_grad_carry(ml, call, sabotage, digest, notes):
    whole = np.ascontiguousarray(np.asarray(call.fresh(0, call.n)))
    if sabotage in ("1", "bit"):
        whole = _flip_first_float(whole)
    splits = [_split_bounds(call.n), list(range(0, call.n, BATCH_ALONE)) + [call.n]]
    for bounds in splits:
        g = None
        for a, b in zip(bounds, bounds[1:]):
            g = call.fresh(a, b) if g is None else call.carry(a, b, g)
        g = np.ascontiguousarray(np.asarray(g))
        if g.tobytes() != whole.tobytes():
            name = ",".join(str(b - a) for a, b in zip(bounds, bounds[1:]))
            if len(bounds) > 5:
                name = f"{len(bounds) - 1} pieces of {BATCH_ALONE}"
            return f"BATCH_MOVED:{call.label}:carry over split {name} {_first_diff(whole, g)}"
    digest.update(f"carry:{call.label}:{call.n}".encode())
    digest.update(f"{whole.dtype.str}{whole.shape}".encode())
    digest.update(whole.tobytes())
    return None


def _grad_rows(label, x, g, fn):
    """A per-row gradient over rows of (x, g): the rows are index rows, so a
    chunk is handed exactly its rows' bytes of both operands."""
    idx = np.arange(x.shape[0], dtype=np.int64).reshape(-1, 1)
    take = lambda a, r: np.ascontiguousarray(a[r[:, 0]])
    return _BatchRows(label, idx, lambda r: (np.asarray(fn(take(x, r), take(g, r))),))


#: the batchgrad slab for the sequence blocks: 8 sequences of 64 tokens, so
#: T = 512 and clause 9.2 admits A = 2 and A = 4 and refuses A = 8
GRAD_SEQ_BATCH, GRAD_SEQ_LEN = 8, 64

#: the tensors whose token contraction IS the v1 GEMM at k' = the token
#: count, per block, read from the public backward's source on 2026-09-15.
#: Transformer: every weight gradient, the seven projections through
#: `_route_b` and both RMSNorm weights as `ones . dprod` (DEVIATION 1410),
#: autograd/kernels/transformer.mojo. Mamba-1: the four
#: projections' dB and the RED_* reductions (`mamba_backward_reduce_into`,
#: OP_NN at (1, W, M)), NOT `A_log` ("T4 dA over t: t DESCENDING ... NOT
#: routed", "T5 parameter fold over b", autograd/kernels/mamba1_proj.mojo),
#: modeling_mamba_prefill_backward.mojo. Mamba-2: the two projections and
#: the block norm, gated norm and D reductions, NOT conv1d.weight,
#: conv1d.bias, dt_bias or A_log, which autograd/kernels/mamba2_ssd.mojo
#: folds serially over every (row, position) in one thread per channel
#: (`mamba2_conv_backward_kernel`, `mamba2_dt_backward_kernel`,
#: `mamba2_da_product_backward_kernel`). Mamba-3: every weight gradient (the
#: two projections and the seven RED3_* reductions),
#: autograd/kernels/mamba3_prefill.mojo.
GRAD_CLAIMED = {
    "transformer": ("input_layernorm.weight", "post_attention_layernorm.weight", "q_proj.weight", "k_proj.weight",
                    "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight"),
    "mamba1": ("norm.weight", "in_proj.weight", "conv1d.weight", "conv1d.bias", "x_proj.weight", "dt_proj.weight",
               "dt_proj.bias", "D", "out_proj.weight"),
    "mamba2": ("block_norm.weight", "in_proj.weight", "D", "norm.weight", "out_proj.weight"),
    "mamba3": ("block_norm.weight", "in_proj.weight", "dt_bias", "B_norm.weight", "C_norm.weight", "B_bias",
               "C_bias", "D", "out_proj.weight"),
}


def _batchgrad_block(kind):
    def spec(ml, blk, Xh):
        dm = blk.d_model
        x = _seq(Xh, GRAD_SEQ_BATCH, GRAD_SEQ_LEN, dm)
        g = _seq(Xh, GRAD_SEQ_BATCH, GRAD_SEQ_LEN, dm, skip=GRAD_SEQ_BATCH * GRAD_SEQ_LEN * dm)
        # The row-invariance proof and the accumulation proof deliberately
        # ask several of the same exact slices (the whole batch and every
        # one-row piece).  A backward call returns both x and weight
        # gradients, so running it again merely to select the other half is
        # duplicate production work, not independent evidence.  Key by the
        # complete input bytes: distinct slices still execute independently,
        # while an exactly repeated claim reuses the one native result it is
        # supposed to compare.
        cache = {}

        def backward_cached(xr, gr):
            xr, gr = np.ascontiguousarray(xr), np.ascontiguousarray(gr)
            key = (xr.dtype.str, xr.shape, xr.tobytes(), gr.dtype.str, gr.shape, gr.tobytes())
            if key not in cache:
                cache[key] = blk.backward(xr, gr)
            return cache[key]

        piece = lambda a, b: {k: v for k, v in backward_cached(x[a:b], g[a:b]).items() if k != "x"}
        return [_grad_rows("backward x (per row)", x, g, lambda xr, gr: backward_cached(xr, gr)["x"]),
                _GradAccum("backward weights", GRAD_SEQ_BATCH, GRAD_SEQ_LEN, piece, GRAD_CLAIMED[kind],
                           "a serial fold over tokens, not the v1 GEMM at k' = T; see GRAD_CLAIMED")]
    return spec


_batchgrad_decl(_batchgrad_block("transformer"), "transformer", "transformer-window", "transformer-bf16w", "transformer-int8w")
_batchgrad_decl(_batchgrad_block("mamba1"), "mamba1", "mamba1-bf16w", "mamba1-int8w")
_batchgrad_decl(_batchgrad_block("mamba2"), "mamba2", "mamba2-dtlimit")
_batchgrad_decl(_batchgrad_block("mamba3"), "mamba3")




def _batchgrad_cross_entropy(ml, e, Xh):
    """dlogits under reduction='sum' with the divisor fixed at the whole
    batch's N (`num_items`), so a row's gradient is its slice of the whole
    one: loss contract 7.1, L14-L16 read one row and never N (only L12, the
    scalar loss, reads N, and it is not asked). Three kernels: plain, label
    smoothing above zero (a different kernel, 6.2(c)) and an ignore_index
    that masks rows (7.3)."""
    T = ml.training
    logits = _hw((64, 16), "ce:logits", -2.0, 2.0)
    t = (_ids(Xh, 1, 64).reshape(64) % 16).astype(np.int32)
    tm = t.copy(); tm[::4] = 0
    grad = lambda lg, tg, **kw: T.cross_entropy(lg, tg[:, 0].astype(np.int32), reduction="sum", num_items=64,
                                                 return_grad=True, **kw)[1]
    return [_grad_rows("dlogits sum/num_items=64", logits, t.reshape(-1, 1), grad),
            _grad_rows("dlogits label_smoothing=0.1", logits, t.reshape(-1, 1),
                       lambda lg, tg: grad(lg, tg, label_smoothing=0.1)),
            _grad_rows("dlogits ignore_index=0", logits, tm.reshape(-1, 1),
                       lambda lg, tg: grad(lg, tg, ignore_index=0))]


_batchgrad_decl(_batchgrad_cross_entropy, "cross-entropy-arms")


def _batchgrad_training_primitives(ml, e, Xh):
    """linear_backward and rms_norm_backward over M = 512 rows: the input
    gradients per row, the weight gradients accumulated. Both weight
    gradients are the v1 GEMM at k' = M (`linear_backward`'s docstring names
    the clause 9.2 contraction; `rms_norm_backward` runs
    training/samba_ops.mojo::samba_rms_norm_backward_host, the transformer's
    `bwd_rms_norm`, `ones . dprod`), so both are claimed. embedding_backward
    is the run-sorted fold, which clause 9.3 reports and does not claim."""
    T = ml.training
    V, D, M, K = 64, 32, 512, 16
    x = np.ascontiguousarray(_seq(Xh, 1, M, D).reshape(M, D))
    dy = np.ascontiguousarray(_seq(Xh, 1, M, D, skip=M * D).reshape(M, D))
    dc = _hw((M, K), "prim:grad:dc", -1.0, 1.0)
    w_lin = _hw((K, D), "prim:lin", -0.25, 0.25)
    gam = np.ascontiguousarray(np.abs(_hw((D,), "prim:rms", 0.5, 1.5)))
    ids = (_ids(Xh, 1, M).reshape(M) % V).astype(np.int32)
    lin = lambda a, b: dict(zip(("da", "dweight"), T.linear_backward(dc[a:b], x[a:b], w_lin)))
    rms = lambda a, b: dict(zip(("dx", "dweight"), T.rms_norm_backward(dy[a:b], x[a:b], gam, 1e-5)))
    return [_grad_rows("linear_backward da (per row)", dc, x, lambda d_, xr: T.linear_backward(d_, xr, w_lin)[0]),
            _GradAccum("linear_backward dweight", M, 1, lambda a, b: {"dweight": lin(a, b)["dweight"]},
                       ("dweight",), "-"),
            _grad_rows("rms_norm_backward dx (per row)", dy, x, lambda d_, xr: T.rms_norm_backward(d_, xr, gam, 1e-5)[0]),
            _GradAccum("rms_norm_backward dweight", M, 1, lambda a, b: {"dweight": rms(a, b)["dweight"]},
                       ("dweight",), "-"),
            _GradAccum("embedding_backward", M, 1,
                       lambda a, b: {"dweight": T.embedding_backward(dy[a:b], ids[a:b], V)}, (),
                       "the run-sorted ascending fold, reported by clause 9.3")]


_batchgrad_decl(_batchgrad_training_primitives, "training-primitives")


def _batchgrad_embedding(ml, e, Xh):
    """Embedding.backward's carry (contract 7.4, bit exact at every split),
    T = 512 held-out ids with the lane's padding_idx and plan."""
    n, d = 512, e.embedding_dim
    ids = (_ids(Xh, 1, n).reshape(n) % e.num_embeddings).astype(np.int32)
    dy = np.ascontiguousarray(_seq(Xh, 1, n, d).reshape(n, d))
    return [_GradCarry("backward carry", n, lambda a, b: e.backward(ids[a:b], dy[a:b]),
                       lambda a, b, g: e.backward(ids[a:b], dy[a:b], grad=g))]


_batchgrad_decl(_batchgrad_embedding, "embedding", "embedding-sort")

# The lanes that train and are NOT asked, each with the reason from its own
# source. Every other lane has no gradient call on its public surface.
_batchgrad_decl("n/a:mean-reduction-fixed-batch (the byte LM trainers step mean cross-entropy over ids of the "
                "profile's fixed (batch, length + 1); ByteLanguageModelConfig.batch is part of the profile)",
                "byte-lm", "byte-lm-resident", "byte-lm-host-train")
_batchgrad_decl("n/a:optimizer-step (no gradient is computed; accumulate_grads is asked by the block, samba "
                "and primitive lanes)", "optim-sgd", "optim-adam-clip")

#: every undeclared lane: its public surface has no backward, gradient or
#: partial_fit (the scalers' partial_fit raises NotImplementedError by name)
BATCHGRAD_DEFAULT = "n/a:no-backward"


# ---------------------------------------------------------------- the batchscale part (2026-09-15)
# See `batchscale` in the module docstring. Opt-in (`--batch-scale`). The
# batch part asks at most 16 rows alone and a split of 1, 7 and the rest;
# checks/batch_invariance_check.mojo asks the blocks at B in {1, 17, 64}.
# This part asks the PUBLIC surface at serving sizes: a whole call of
# SCALE_WHOLE rows, and sub-batches of SCALE_BATCHES rows at the start, the
# middle and the end of it, every row of every sub-batch equal to its row
# of the whole call; and the causal sequence models at a long length,
# every prefix in SCALE_PREFIXES equal to the first positions of the whole.

SCALE_BATCHES = (1, 17, 64, 256)
SCALE_WHOLE = 1024
#: the long length of the causal sequence models (only their specs read it).
#: 300, as RAGGED_LONG_LENGTHS: past the Mamba-2 chunk (256) so the long call
#: has two chunks and an inter-chunk carry, past two v1 GEMM leaves (128) so
#: the key-position contraction folds three leaves, and past four Mamba-3
#: chunks (64). It was 1024 until 2026-11-05 (lane/slow-verification-lanes):
#: the prefixes 511-1023 crossed no boundary 257 does not already cross and
#: made this part most of the sequence lanes' wall time.
SCALE_LONG_L = 300
#: 64 is the Mamba-3 chunk, 128 the v1 GEMM leaf, 256 the Mamba-2 chunk: each
#: boundary minus one, at, and plus one, then the whole length minus one
SCALE_PREFIXES = (1, 7, 63, 64, 65, 127, 128, 129, 255, 256, 257, 299)

BATCHSCALE = {}


def _batchscale_decl(spec, *names):
    for n in names:
        if n in BATCHSCALE:
            raise RuntimeError(f"identity_break: lane {n!r} has two batchscale declarations")
        BATCHSCALE[n] = spec


class _ScaleRows:
    """One row-wise call asked at serving sizes. `fn(R[a:b])` returns a
    tuple of outputs whose axis 0 is the rows, as for _BatchRows."""

    def __init__(self, label, R, fn):
        self.label, self.R, self.fn = label, np.ascontiguousarray(R), fn


def _eval_scale_rows(call, sabotage, digest, notes):
    n = call.R.shape[0]
    out = _host_outputs(call.fn(call.R))
    with _harness_work():
        whole = _as_rows(out, n, f"{call.label} whole B={n}")
        if sabotage:
            _sabotage_rows(whole)
    # THE BATCHES THIS CALL ACTUALLY ASKED, not SCALE_BATCHES (2026-09-20).
    # A sub-batch wider than the whole call cannot be taken, and until this
    # date the skip was silent: the digest was seeded with the whole tuple
    # and the JSON recorded `batches=[1,17,64,256]`, so a cell asserted a
    # size it never ran. `_eval_grad_accum` is the model: the digest carries
    # what was asked and an `n/a:` note says what was not. Every _ScaleRows
    # in the tree today holds SCALE_WHOLE=1024 rows, so `asked` is the whole
    # tuple and no committed cell moves; the claim is now true by
    # construction rather than by the value of a constant.
    asked = []
    for b in SCALE_BATCHES:
        if b > n:
            notes.append(f"{call.label}: B={b} n/a:the whole call is {n} rows, narrower than the sub-batch")
            continue
        asked.append(b)
        for a in sorted({0, (n - b) // 2, n - b}):
            out = _host_outputs(call.fn(np.ascontiguousarray(call.R[a:a + b])))
            with _harness_work():
                got = _as_rows(out, b, f"{call.label} B={b} at {a}")
                i = _first_moved_row(whole, a, got)
                if i is not None:
                    m = _row_mismatch(whole[a + i], got[i], f"B={b} starting at row {a}")
                    return f"BATCH_MOVED:{call.label}:row {a + i} of {n} in B={b} starting at row {a}:{m}"
    with _harness_work():
        digest.update(f"scale:{call.label}:{n}:{','.join(map(str, asked))}".encode())
        _digest_rows(digest, whole)
    return None


def _tiled(X, shape):
    """`shape` float32 values from the fixture, row-major and wrapped (the
    serving sizes ask for more values than some fixtures hold; the fixture
    lengths do not divide the row sizes, so wrapped rows are not copies)."""
    return np.ascontiguousarray(np.resize(np.ascontiguousarray(X).reshape(-1), int(np.prod(shape))).reshape(shape))


def _tiled_ids(X, b, l, vocab=256):
    raw = np.frombuffer(np.ascontiguousarray(X).tobytes(), dtype=np.uint8)
    return np.ascontiguousarray((np.resize(raw, b * l).astype(np.int32) % vocab).reshape(b, l))


def _scale_prefix(label, full, fn):
    call = _BatchPrefix(label, full, fn, axis=1)
    call.lengths = [p for p in SCALE_PREFIXES if p < full]
    return call


#: the whole call of the causal sequence models' serving-scale rows (the three
#: specs below; the classical serving set keeps SCALE_WHOLE). 128 rows of
#: SEQ_LEN = 2048 tokens: wider than the 64-row sub-batch, so B = 1, 17 and 64
#: each run at three distinct offsets (0, middle, end), and many thread blocks
#: on every column. B = 256 is wider than the call and `_eval_scale_rows`
#: records it n/a in the notes and leaves it out of the digest. No sequence
#: kernel selects a path by batch row count (the only row bound on these
#: surfaces is a refusal, BYTE_LOGITS_MAX_BATCH = 1024 in
#: training/byte_lm_logits.mojo), and a Mamba-2 row costs one full 256-token
#: chunk at any L <= 256 (mamba/impl/modules/ssd_minimal.mojo, "every
#: intra-chunk structure is ALWAYS length Q"), so the 1024-row call and its
#: 256-row sub-batches were the bulk of this part. 1024 until 2026-11-05
#: (lane/slow-verification-lanes).
SEQ_SCALE_WHOLE = 128


def _batchscale_block(ml, blk, Xh):
    dm = blk.d_model
    x = _tiled(Xh, (SEQ_SCALE_WHOLE, SEQ_LEN, dm))
    xl = _tiled(Xh[::-1], (2, SCALE_LONG_L, dm))
    return [_ScaleRows(f"forward L={SEQ_LEN}", x, lambda r: (np.asarray(blk.forward(r)),)),
            _scale_prefix(f"forward B=2 L={SCALE_LONG_L}", SCALE_LONG_L,
                          lambda p: (np.asarray(blk.forward(np.ascontiguousarray(xl[:, :p, :]))),))]


_batchscale_decl(_batchscale_block, "mamba1", "mamba2", "mamba3", "mamba2-dtlimit", "transformer",
                 "transformer-window", "mamba1-bf16w", "mamba1-int8w", "mamba2-bf16w", "mamba2-int8w",
                 "mamba3-bf16w", "mamba3-int8w", "transformer-bf16w", "transformer-int8w")


def _long_byte_lm(ml, e):
    """The lane's model at length SCALE_LONG_L. A byte LM registry does not
    depend on the length (RoPE, no position table), so the same flat
    parameters load into THE LANE'S OWN shape with only `length` changed.
    Read the shape from the fit rather than assuming the shipped profile:
    since 2026-09-16 byte-lm-resident runs one block at d_model 16."""
    shape = ml.ByteLanguageModelConfig(**dict(_byte_lm_shape(ml, e).to_dict(), length=SCALE_LONG_L))
    if isinstance(e, ml.LanguageModelInference):
        a = _built_args(e)
        long_m = ml.LanguageModelInference(a["parameters"], shape=shape, threaded=a["threaded"],
                                           threads=a["threads"])
        if long_m.parameters_sha256() != e.parameters_sha256():
            raise RuntimeError("identity_break: the long byte LM's parameters are not the lane model's "
                               f"({long_m.parameters_sha256()} != {e.parameters_sha256()})")
        return long_m
    return ml.SmallByteLanguageModelTrainer(np.asarray(e.parameters_),
                                            data_schedule={"dataset": "identity_break", "order": "sequential"},
                                            shape=shape)


def _batchscale_byte_lm(ml, e, Xh):
    shape = _byte_lm_shape(ml, e)
    ids = _tiled_ids(Xh, SEQ_SCALE_WHOLE, shape.length)
    long_m = _long_byte_lm(ml, e)
    idl = _tiled_ids(Xh[::-1], 2, SCALE_LONG_L)
    return [_ScaleRows(f"logits L={shape.length}", ids, lambda r: (np.asarray(e.logits(r)),)),
            _scale_prefix(f"logits B=2 L={SCALE_LONG_L}", SCALE_LONG_L,
                          lambda p: (np.asarray(long_m.logits(np.ascontiguousarray(idl[:, :p]))),))]


_batchscale_decl(_batchscale_byte_lm, "byte-lm", "byte-lm-resident", "byte-lm-host-infer",
                 "byte-lm-host-infer-threaded")




def _scale_calls(*methods, sl=slice(None), prep=None):
    def spec(ml, e, Xh):
        R = (Xh if prep is None else prep(Xh))[sl][:SCALE_WHOLE]
        return [_ScaleRows(m, R, (lambda m: lambda r: (getattr(e, m)(r),))(m)) for m in methods]
    return spec


def _batchscale_kneighbors(ml, e, Xh):
    return [_ScaleRows("kneighbors", Xh[:SCALE_WHOLE], lambda r: tuple(e.kneighbors(r)))]


# The representative classical set the gap named: neighbors, forests, GBDT
# predict, linear models and a decomposition.
_batchscale_decl(_batchscale_kneighbors, "knn")
_batchscale_decl(_scale_calls("predict", "predict_proba"), "rf-clf", "gbdt-symmetric")
_batchscale_decl(_scale_calls("predict"), "rf-reg", "gbdt-rmse", "ols", "ridge")
_batchscale_decl(_scale_calls("predict_proba"), "logistic")
_batchscale_decl(_scale_calls("transform"), "pca")

BATCHSCALE_DEFAULT = "n/a:not-in-the-serving-set"


# ---------------------------------------------------------------- the ragged part (2026-09-15)
# See `ragged` in the module docstring. Opt-in (`--ragged`). The causal
# sequence models take `lengths=` since 2026-09-15 (python/mojolearn/_ragged.py):
# a right-padded batch whose real positions must equal each row alone at its
# own length and whose padding outputs must be exactly +0.0. The padding
# INPUT is filled with junk (NaN for the float blocks, out-of-vocabulary ids
# for the token models) so a padding value that reached any real position,
# or any refusal, is seen.

#: row lengths of the short ragged batch (L = SEQ_LEN) and of the long one;
#: the long lengths straddle the Mamba-3 chunk (64), the v1 GEMM leaf (128)
#: and the Mamba-2 chunk (256)
RAGGED_LENGTHS = (16, 1, 7, 9, 16, 3, 12, 15)
RAGGED_LONG_LENGTHS = (300, 1, 65, 129, 257, 128)

RAGGED = {}


def _ragged_decl(spec, *names):
    for n in names:
        if n in RAGGED:
            raise RuntimeError(f"identity_break: lane {n!r} has two ragged declarations")
        RAGGED[n] = spec


class _RaggedCall:
    """One ragged call. `x` is (B, L, ...) with junk at the padding
    positions, `padded(x, lengths)` returns a tuple of outputs whose axis 0
    is the rows, and `alone(x_row)` the same outputs for one row cut to its
    length. `axes[k]` is output k's length axis (1), or None for a per-row
    output (next_bytes) compared whole."""

    def __init__(self, label, x, lengths, padded, alone, axes=(1,)):
        self.label, self.x, self.lengths = label, np.ascontiguousarray(x), tuple(lengths)
        self.padded, self.alone, self.axes = padded, alone, tuple(axes)


def _eval_ragged(call, sabotage, digest):
    outs = [np.array(np.asarray(o), copy=True) for o in call.padded(call.x, call.lengths)]
    if len(outs) != len(call.axes):
        raise ValueError(f"{call.label}: {len(outs)} outputs, {len(call.axes)} axes declared")
    if sabotage:
        outs[0] = _flip_first_float(outs[0])
    for i, n in enumerate(call.lengths):
        alone = [np.asarray(o) for o in call.alone(np.ascontiguousarray(call.x[i:i + 1, :n]))]
        for k, (O, A, ax) in enumerate(zip(outs, alone, call.axes)):
            A = np.ascontiguousarray(A)
            want = np.ascontiguousarray(O[i:i + 1] if ax is None else O[i:i + 1, :n])
            where = f"BATCH_MOVED:{call.label}:row {i} (length {n} of {call.x.shape[1]}) output {k}"
            if want.shape != A.shape or want.dtype != A.dtype:
                return f"{where}: padded {want.dtype.str}{list(want.shape)} vs alone {A.dtype.str}{list(A.shape)}"
            if want.tobytes() != A.tobytes():
                return f"{where} real positions: {_first_diff(want, A).replace('whole', 'padded', 1).replace(' vs ', ' vs alone ', 1)}"
            if ax is not None:
                pad = np.ascontiguousarray(O[i, n:])
                if pad.tobytes() != bytes(pad.nbytes):
                    first = int(np.flatnonzero(np.frombuffer(pad.tobytes(), dtype=np.uint8))[0]) // pad.dtype.itemsize
                    return f"{where}: padding output element {first} is not +0.0"
    digest.update(f"ragged:{call.label}:{list(call.x.shape)}:{call.lengths}".encode())
    for o in outs:
        o = np.ascontiguousarray(o)
        digest.update(f"{o.dtype.str}{o.shape}".encode())
        digest.update(o.tobytes())
    return None


def _junk_float(x, lengths):
    x = np.array(x, dtype=np.float32, copy=True)
    for i, n in enumerate(lengths):
        x[i, n:] = np.float32("nan")
    return x


def _junk_ids(ids, lengths, vocab):
    ids = np.array(ids, dtype=np.int32, copy=True)
    for i, n in enumerate(lengths):
        ids[i, n:] = vocab + 7
    return ids


def _ragged_block(ml, blk, Xh):
    dm = blk.d_model
    L2 = max(RAGGED_LONG_LENGTHS)
    x = _junk_float(_seq(Xh, len(RAGGED_LENGTHS), SEQ_LEN, dm), RAGGED_LENGTHS)
    xl = _junk_float(_tiled(Xh, (len(RAGGED_LONG_LENGTHS), L2, dm)), RAGGED_LONG_LENGTHS)
    fwd = lambda a, lens: (np.asarray(blk.forward(a, lengths=lens)),)
    one = lambda r: (np.asarray(blk.forward(r)),)
    return [_RaggedCall(f"forward(lengths) L={SEQ_LEN}", x, RAGGED_LENGTHS, fwd, one),
            _RaggedCall(f"forward(lengths) L={L2}", xl, RAGGED_LONG_LENGTHS, fwd, one)]


_ragged_decl(_ragged_block, "mamba1", "mamba2", "mamba3", "mamba2-dtlimit", "transformer", "transformer-window",
             "mamba1-bf16w", "mamba1-int8w", "mamba2-bf16w", "mamba2-int8w", "mamba3-bf16w", "mamba3-int8w",
             "transformer-bf16w", "transformer-int8w")


def _ragged_byte_lm(ml, e, Xh):
    shape = _byte_lm_shape(ml, e)
    lens = tuple(min(n * 2, shape.length) for n in RAGGED_LENGTHS)
    ids = _junk_ids(_ids(Xh, len(lens), shape.length), lens, shape.vocab_size)
    both = lambda a, ls: (np.asarray(e.logits(a, lengths=ls)), np.asarray(e.next_bytes(a, lengths=ls), dtype=np.int64))
    one = lambda r: (np.asarray(e.logits(r)), np.asarray(e.next_bytes(r), dtype=np.int64))
    calls = [_RaggedCall(f"logits, next_bytes(lengths) L={shape.length}", ids, lens, both, one, axes=(1, None))]
    long_m = _long_byte_lm(ml, e)
    L2 = max(RAGGED_LONG_LENGTHS)
    idl = _junk_ids(_tiled_ids(Xh, len(RAGGED_LONG_LENGTHS), L2), RAGGED_LONG_LENGTHS, shape.vocab_size)
    calls.append(_RaggedCall(f"logits(lengths) L={L2}", idl, RAGGED_LONG_LENGTHS,
                             lambda a, ls: (np.asarray(long_m.logits(a, lengths=ls)),),
                             lambda r: (np.asarray(long_m.logits(r)),)))
    return calls


_ragged_decl(_ragged_byte_lm, "byte-lm", "byte-lm-resident", "byte-lm-host-infer", "byte-lm-host-infer-threaded")



RAGGED_DEFAULT = "n/a:no-sequence-axis"


# ---------------------------------------------------------------- stepfull (lane/stateful-cpu-decoding, 2026-09-16)
# THE DECODE IS THE PREFILL. A model that decodes one token at a time with a
# carried state must answer, at every position, the bits the same model
# answers when the whole sequence is run as one fresh-state forward pass. If
# it does not, the streaming path is a different model wearing the same
# name, and no cross-vendor statement about the prefill says anything about
# what a user who streams actually gets.
#
# This part runs both, POSITION BY POSITION, through the PUBLIC class (the
# `*Inference` wrappers on a CPU column, `_public_est` over
# NEURAL_PUBLIC_PART_LANES). A mismatch is reported as the FIRST differing
# position with both values, never a count. The hash is the full pass's
# bytes, so it is the same bytes on every column where the equality holds
# and `--diff` carries the cross-vendor statement.
#
# `tools/step_vs_full_check.py` is the same comparison outside the harness,
# with a deeper fail-first arm: it moves ONE carried cache cell by ONE ULP
# and requires the per-position check to fire. This part's own sabotage
# (BATCH_SABOTAGE_ENV, as ragged's) perturbs the full pass so every hashed
# cell MUST read BATCH_MOVED.

#: rows and positions decoded one at a time
STEPFULL_ROWS, STEPFULL_LENGTH = 2, 16

STEPFULL = {}


def _stepfull_decl(spec, *names):
    for n in names:
        if n in STEPFULL:
            raise RuntimeError(f"identity_break: lane {n!r} has two stepfull declarations")
        STEPFULL[n] = spec


class _StepFullCall:
    """One model's two runs of the same sequence. `full(x)` is ONE
    fresh-state forward pass over all of it; `alloc()` makes the zero state
    and `step(x_t, state)` decodes position t carrying it. Both outputs
    have the positions on axis 1."""

    def __init__(self, label, x, full, alloc, step):
        self.label, self.x = label, np.ascontiguousarray(x)
        self.full, self.alloc, self.step = full, alloc, step


def _eval_stepfull(call, sabotage, digest):
    whole = np.ascontiguousarray(np.asarray(call.full(call.x)))
    if sabotage:
        whole = _flip_first_float(whole)
    state = call.alloc()
    got = np.empty_like(whole)
    for t in range(call.x.shape[1]):
        one = np.asarray(call.step(np.ascontiguousarray(call.x[:, t:t + 1]), state))
        one = np.ascontiguousarray(one).reshape(whole.shape[0], 1, -1)
        if one.shape != whole[:, t:t + 1].shape or one.dtype != whole.dtype:
            return (f"BATCH_MOVED:{call.label}: position {t} step "
                    f"{one.dtype.str}{list(one.shape)} vs full "
                    f"{whole.dtype.str}{list(whole[:, t:t + 1].shape)}")
        got[:, t:t + 1] = one
    for t in range(whole.shape[1]):
        want = np.ascontiguousarray(whole[:, t:t + 1])
        have = np.ascontiguousarray(got[:, t:t + 1])
        if want.tobytes() != have.tobytes():
            return (f"BATCH_MOVED:{call.label}: FIRST DIFFERING POSITION {t} of "
                    f"{whole.shape[1]}: {_first_diff(want, have).replace('whole', 'full', 1)}")
    digest.update(f"stepfull:{call.label}:{list(call.x.shape)}".encode())
    whole = np.ascontiguousarray(whole)
    digest.update(f"{whole.dtype.str}{whole.shape}".encode())
    digest.update(whole.tobytes())
    return None


def _stepfull_block_spec(state_kw=None):
    """A bare block: `forward(x)` against `allocate_state` + `step`."""
    def spec(ml, blk, Xh, _kw=state_kw):
        kw = dict(max_tokens=STEPFULL_LENGTH) if _kw == "kv" else {}
        x = _seq(Xh, STEPFULL_ROWS, STEPFULL_LENGTH, blk.d_model)
        return [_StepFullCall(
            f"forward(x) vs allocate_state + step, L={STEPFULL_LENGTH}", x,
            lambda a: blk.forward(np.ascontiguousarray(a)),
            lambda: blk.allocate_state(STEPFULL_ROWS, **kw),
            lambda a, st: blk.step(a, st))]
    return spec




def _stepfull_session_spec(state_kw=None):
    """lane/unlaned-public-algorithms (2026-09-20). THE RESIDENT DECODE IS
    THE PREFILL. The ordinary stepfull spec asks the block's per-call
    `step`; these two lanes' subject is the SESSION, whose whole claim is
    that its output is the per-call step's, so the part asks the block's
    fresh-state `forward` against the SESSION's streaming `step`. That is a
    strictly stronger statement than either half alone: the lane's own cell
    holds the session to the per-call step, and this holds the same session
    to the prefill."""
    def spec(ml, blk, Xh, _kw=state_kw):
        kw = dict(max_tokens=STEPFULL_LENGTH) if _kw == "kv" else {}
        x = _seq(Xh, STEPFULL_ROWS, STEPFULL_LENGTH, blk.d_model)
        sessions = []

        def alloc():
            st = blk.allocate_state(STEPFULL_ROWS, **kw)
            sessions.append(blk.decode_session(st))
            return sessions[-1]

        return [_StepFullCall(
            f"forward(x) vs decode_session step, L={STEPFULL_LENGTH}", x,
            lambda a: blk.forward(np.ascontiguousarray(a)),
            alloc,
            lambda a, sess: sess.step(a))]
    return spec


_stepfull_decl(_stepfull_session_spec(), "mamba1-decode-session")
_stepfull_decl(_stepfull_session_spec("kv"), "transformer-decode-session")

STEPFULL_DEFAULT = "n/a:no-decode-state"


# THE SERVING PARTS OF THE SLOWEST SEQUENCE LANES ARE DEALT OVER THE FIXTURES (lane verify-light-1, 2026-11-28;
# AGENTS.md "Verification has light fixtures"; `_spread`). On the 0.9.0 Apple record these lanes spent most of a cell
# in the serving parts, not the fit: byte-lm-resident 30.9 s rlpair, 22.4 s batchscale and 8.8 s ragged against a
# 4.6 s train on `base`; transformer-window 5.7 s rlpair against a 0.4 s train. Each part probes the fitted model's
# serving property (decode against the trainer, the batch scale, ragged lengths, the gradient over a batch, the
# stepped against the full pass), not the fixture's pathology, so for these lanes each part runs on ONE fixture,
# part i of _DEALT_PARTS on FIXTURES[i + 1], and ALSO ON `base` (lane verify-strength-1, 2026-11-28: a base-only
# verify, which is the default, `--quick` and the default cross-check, reached none of these five parts for these
# lanes (eight then; six since the two Samba lanes left, 2026-12-01); `base` runs every part again, as before the deal), and reads `n/a:dealt to base and <fixture>` on the
# other seven. Every part runs twice per side and every arm that faults it moves its lane on those two cells. Record and verify both reach the parts through `_probe_part` and `_probe_rlpair`.
_DEALT_PARTS = ("batchgrad", "batchscale", "ragged", "stepfull", "rlpair")
_DEALT_PART_LANES = frozenset({"byte-lm-resident", "transformer-window",
                               "mamba1-int8w", "mamba2-bf16w", "mamba2-dtlimit", "transformer-bf16w"})


def _dealt_part(name, part):
    """`n/a:dealt to base and <fixture>` when lane `name` deals `part` to other fixtures than this cell's, else None."""
    if name not in _DEALT_PART_LANES or part not in _DEALT_PARTS or not _cell_fixture():
        return None
    slot = _DEALT_PARTS.index(part)
    if _cell_takes(slot):
        return None
    return "n/a:dealt to " + _DEAL_ALL + " and " + _dealt_fixture(slot)


# ---------------------------------------------------------------- the opt-in parts, one runner

#: part name -> (declarations, default, CLI flag, sabotage env)
EXTRA_PARTS = {
    "batchgrad": (BATCHGRAD, BATCHGRAD_DEFAULT, "batch_grad", BATCHGRAD_SABOTAGE_ENV),
    "batchscale": (BATCHSCALE, BATCHSCALE_DEFAULT, "batch_scale", BATCH_SABOTAGE_ENV),
    "ragged": (RAGGED, RAGGED_DEFAULT, "ragged", BATCH_SABOTAGE_ENV),
    "stepfull": (STEPFULL, STEPFULL_DEFAULT, "step_full", BATCH_SABOTAGE_ENV),
}

#: THE FOUR PROPERTY PARTS, collected by default since 2026-09-20.
PROPERTY_PARTS = tuple(EXTRA_PARTS)
#: every part a run may be told to leave out. `train`, `infer` and `model`
#: are not here: they are the column, not a part of it.
NARROWABLE_PARTS = ("batch", "rlpair") + PROPERTY_PARTS


def resolve_omitted_parts(args):
    """The parts this run will NOT collect, sorted, from `--partial-column`
    and the two older `--no-*` flags. Raises SystemExit on an unknown name.

    The four old opt-in flags (`--batch-grad`, `--batch-scale`, `--ragged`,
    `--step-full`) are read nowhere: since 2026-09-20 their parts are on by
    default and the flags are accepted only so a leg that was already running
    when the default flipped keeps working."""
    asked = [p.strip() for p in str(getattr(args, "partial_column", "") or "").split(",") if p.strip()]
    omit = set()
    for name in asked:
        if name == "properties":
            omit |= set(PROPERTY_PARTS)
        elif name in NARROWABLE_PARTS:
            omit.add(name)
        else:
            raise SystemExit(f"REFUSING: --partial-column names no part: {name!r}; the parts are "
                             f"{', '.join(NARROWABLE_PARTS)} or 'properties'")
    if getattr(args, "no_batch", False):
        omit.add("batch")
    if getattr(args, "no_rlpair", False):
        omit.add("rlpair")
    return sorted(omit)


def _part_protocol(part, alone):
    if part == "batchgrad":
        return dict(rows=dict(alone=alone, split=list(BATCH_SPLIT) + ["n"]), accum_splits=list(GRAD_ACCUM_SPLITS),
                    uneven_split=GRAD_UNEVEN_SPLIT_NA, carry_splits=[list(BATCH_SPLIT) + ["n"], f"every {alone}"],
                    seq=[GRAD_SEQ_BATCH, GRAD_SEQ_LEN])
    if part == "batchscale":
        # seq_whole: the sequence lanes' whole-call rows (SEQ_SCALE_WHOLE), stamped so a
        # column taken at another whole-call size reads "protocol differs", not DIVERGENT.
        return dict(batches=list(SCALE_BATCHES), whole=SCALE_WHOLE, seq_whole=SEQ_SCALE_WHOLE,
                    long_l=SCALE_LONG_L, prefixes=list(SCALE_PREFIXES))
    if part == "stepfull":
        return dict(rows=STEPFULL_ROWS, length=STEPFULL_LENGTH,
                    full="forward(x) from a zero state, one pass",
                    stepped="allocate_state then step(x_t, state) at every position",
                    compared="bitwise, position by position")
    return dict(lengths=list(RAGGED_LENGTHS), long_lengths=list(RAGGED_LONG_LENGTHS), padding="nan/vocab+7")


def _probe_part(part, fit, name, ml, Xh, alone, sabotage):
    """One opt-in part of ONE fit: (value, error, notes), the value as in
    _probe_batch. `sabotage` is the part's env value, '' when off."""
    table, default = EXTRA_PARTS[part][0], EXTRA_PARTS[part][1]
    spec = table.get(name, default)
    notes = []
    dealt = _dealt_part(name, part)
    if dealt and not isinstance(spec, str):
        return dealt, None, notes
    if isinstance(spec, str):
        return spec, None, notes
    flip = sabotage not in ("", "0", "serial")
    try:
        # batchgrad differentiates the fitted block, which no inference class can
        calls = spec(ml, fit.est if part == "batchgrad" else _public_est(name, fit.est, NEURAL_PUBLIC_PART_LANES), Xh)
        digest = hashlib.sha256()
        for call in calls:
            if isinstance(call, _BatchRows):
                moved = _eval_batch_rows(call, alone, flip, digest)
            elif isinstance(call, _BatchPrefix):
                moved = _eval_batch_prefix(call, flip, digest)
            elif isinstance(call, _GradAccum):
                moved = _eval_grad_accum(ml, call, sabotage, digest, notes)
            elif isinstance(call, _GradCarry):
                moved = _eval_grad_carry(ml, call, sabotage, digest, notes)
            elif isinstance(call, _ScaleRows):
                moved = _eval_scale_rows(call, flip, digest, notes)
            elif isinstance(call, _RaggedCall):
                moved = _eval_ragged(call, flip, digest)
            elif isinstance(call, _StepFullCall):
                moved = _eval_stepfull(call, flip, digest)
            else:
                raise TypeError(f"{part}: unknown call type {type(call).__name__}")
            if moved:
                return moved[:400], None, notes
        return digest.hexdigest()[:16], None, notes
    except Exception as exc:
        return None, _exc_text(part, exc), notes
    finally:
        while _BATCH_CLOSE:
            _BATCH_CLOSE.pop()()


# ---------------------------------------------------------------- rlpair (2026-09-15)
# THE RL PAIR. Reinforcement learning on a language model samples with one
# program and trains with another, and the policy-gradient arithmetic
# assumes the log-probability the sampler recorded for a token is the one
# the trainer recomputes for it. This part holds the public surface to that,
# bit for bit, per lane; the cross-vendor and CPU statements come from
# `--diff` over the records, because the hash is the same bytes wherever
# every assertion below holds. The module docstring's `rlpair` entry is the
# protocol; IDENTITY_PATHS.md says what is proven and what is not.

#: the sabotage switch: flips the lowest bit of the first sampler
#: log-probability, so every hashed rlpair cell MUST read RLPAIR_MOVED
RLPAIR_SABOTAGE_ENV = "MOJOLEARN_IDENTITY_RLPAIR_SABOTAGE"

#: sequences, prompt length and decoded tokens. 5, 4, 8 since 2026-11-05
#: (lane/slow-verification-lanes; 5, 4, 12 before): every decoded token is
#: one native step plus one cross-entropy call per sampler row set, and the
#: five per-row samplers make most of this part's calls. Eight decoded
#: tokens keep every event the twelve had: the joiner runs alone for 2
#: steps, the joined batch for 3, the batch after the leaver for 2
#: (RLPAIR_LEAVE_AFTER below), and the window-8 transformer's ring KV cache
#: still fills during decode (positions 4-7) and wraps at position 8, inside
#: the joined batch. 12 positions in all, the KV cache's `max_tokens`
RLPAIR_SEQS, RLPAIR_PROMPT, RLPAIR_DECODE = 5, 4, 8

#: the trainer's uneven microbatch split of the RLPAIR_SEQS rows: [0, 2), [2, 5)
RLPAIR_SPLIT = (2,)

#: continuous batching: sequence 4 is prefilled and decoded ALONE for its
#: first RLPAIR_JOIN_AT tokens, then its state joins the running batch of the
#: other four at row RLPAIR_JOIN_ROW; sequence 1 leaves once its token
#: RLPAIR_LEAVE_AFTER is chosen
RLPAIR_JOINER, RLPAIR_JOIN_AT, RLPAIR_JOIN_ROW = 4, 3, 2
#: RLPAIR_LEAVE_AFTER < RLPAIR_DECODE - 1, so the batch steps on without
#: the leaver (8 of 12 until 2026-11-05, 5 of 8 since)
RLPAIR_LEAVER, RLPAIR_LEAVE_AFTER = 1, 5

#: the vocabulary of the head the harness puts on a bare sequence block
RLPAIR_BLOCK_VOCAB = 48

RLPAIR = {}


def _rlpair_protocol(enabled=True):
    return dict(seqs=RLPAIR_SEQS, prompt=RLPAIR_PROMPT, decode=RLPAIR_DECODE,
                trainer_split=list(RLPAIR_SPLIT) + ["n"], joiner=RLPAIR_JOINER,
                join_at=RLPAIR_JOIN_AT, join_row=RLPAIR_JOIN_ROW, leaver=RLPAIR_LEAVER,
                leave_after=RLPAIR_LEAVE_AFTER, block_vocab=RLPAIR_BLOCK_VOCAB,
                logprob="training.cross_entropy(reduction='none')", enabled=enabled)


def _rlpair_decl(spec, *names):
    for n in names:
        if n in RLPAIR:
            raise RuntimeError(f"identity_break: lane {n!r} has two rlpair declarations")
        RLPAIR[n] = spec


class _RLSampler:
    """One sampler: `prefill(prompts (B, P) int32) -> (state, logits (B, V))`,
    `step(tokens (B,) int32, state) -> (state, logits (B, V))`, and the row
    operations continuous batching needs, `take(state, rows)` and
    `cat(states)`, on the caller-owned state the lane's API documents."""

    def __init__(self, name, prefill, step, take=None, cat=None):
        self.name, self.prefill, self.step = name, prefill, step
        self.take = take or _rl_take
        self.cat = cat or _rl_cat


def _rl_logits(a, what, lead):
    """A float32 logits array whose leading axes are `lead`; refuses any
    other dtype rather than casting (a cast would be bits no side made)."""
    a = np.asarray(a)
    if a.dtype != np.float32:
        raise TypeError(f"{what}: logits are {a.dtype}, the part compares float32 bits")
    if a.ndim != len(lead) + 1 or tuple(a.shape[:len(lead)]) != tuple(lead):
        raise ValueError(f"{what}: logits have shape {a.shape}, expected leading axes {lead}")
    return np.array(a, copy=True)


def _rl_nll(ml, logits, targets):
    """-log softmax(logits)[target] per row, through the LIBRARY's own
    cross-entropy: `mojolearn.training.cross_entropy(..., reduction='none')`,
    label smoothing 0.0 (the loss profile `mojolearn.identical.loss.ce.fp32.v1`,
    the kernel SambaStack's loss calls), never numpy. The log-probability is
    its negation, which is exact, so the part stores and compares the NLL."""
    y = np.ascontiguousarray(np.asarray(targets).reshape(-1).astype(np.int32))
    out = np.asarray(ml.training.cross_entropy(np.ascontiguousarray(logits), y, reduction="none"))
    if out.dtype != np.float32 or out.shape != y.shape:
        raise TypeError(f"cross_entropy(reduction='none') returned {out.dtype}{out.shape}")
    return np.array(out, copy=True)


def _rl_decode(ml, side, prompts):
    """Greedy decode of every prompt row together: token k is the argmax
    (lowest index on a tie) of the logits the prefill (k = 0) or the step
    that consumed token k - 1 returned. Returns (ids (B, T) int32, nll
    (B, T) float32, logits (B, T, V) float32), each nll computed from that
    step's (B, V) logits in one cross-entropy call."""
    b = prompts.shape[0]
    st, lg = side.prefill(np.ascontiguousarray(prompts))
    lg = _rl_logits(lg, f"{side.name} prefill", (b,))
    ids = np.zeros((b, RLPAIR_DECODE), dtype=np.int32)
    nll = np.zeros((b, RLPAIR_DECODE), dtype=np.float32)
    logits = np.zeros((b, RLPAIR_DECODE, lg.shape[1]), dtype=np.float32)
    for k in range(RLPAIR_DECODE):
        if k:
            st, lg = side.step(np.ascontiguousarray(ids[:, k - 1]), st)
            lg = _rl_logits(lg, f"{side.name} step {k}", (b,))
        tok = np.argmax(lg, axis=1).astype(np.int32)
        ids[:, k], logits[:, k], nll[:, k] = tok, lg, _rl_nll(ml, lg, tok)
    return ids, nll, logits


def _rl_continuous(ml, side, prompts):
    """The same greedy decode with the batch changing under it: the joiner
    runs alone, then joins; the leaver leaves. Returns per sequence the
    (ids, nll, logits) it produced, the leaver's cut at its last token."""
    b, J = prompts.shape[0], RLPAIR_JOINER
    got = {s: ([], [], []) for s in range(b)}
    last = {}

    def record(rows, lg, what):
        lg = _rl_logits(lg, what, (len(rows),))
        tok = np.argmax(lg, axis=1).astype(np.int32)
        nll = _rl_nll(ml, lg, tok)
        for r, s in enumerate(rows):
            got[s][0].append(tok[r]); got[s][1].append(nll[r]); got[s][2].append(lg[r])
            last[s] = tok[r]

    active = [s for s in range(b) if s != J]
    st, lg = side.prefill(np.ascontiguousarray(prompts[active]))
    record(active, lg, f"{side.name} continuous prefill")
    jst, jlg = side.prefill(np.ascontiguousarray(prompts[J:J + 1]))
    record([J], jlg, f"{side.name} continuous joiner prefill")
    for k in range(1, RLPAIR_DECODE):
        if k < RLPAIR_JOIN_AT:
            jst, jlg = side.step(np.asarray([last[J]], dtype=np.int32), jst)
            record([J], jlg, f"{side.name} continuous joiner step {k}")
        elif k == RLPAIR_JOIN_AT:
            st = side.cat([side.take(st, range(0, RLPAIR_JOIN_ROW)), jst,
                           side.take(st, range(RLPAIR_JOIN_ROW, len(active)))])
            active = active[:RLPAIR_JOIN_ROW] + [J] + active[RLPAIR_JOIN_ROW:]
        if k == RLPAIR_LEAVE_AFTER + 1:
            keep = [r for r, s in enumerate(active) if s != RLPAIR_LEAVER]
            st = side.take(st, keep)
            active = [active[r] for r in keep]
        st, lg = side.step(np.asarray([last[s] for s in active], dtype=np.int32), st)
        record(active, lg, f"{side.name} continuous step {k}")
    return {s: (np.asarray(v[0], dtype=np.int32), np.asarray(v[1], dtype=np.float32),
                np.asarray(v[2], dtype=np.float32)) for s, v in got.items()}


def _rl_train(ml, trainer, prompts, ids, bounds):
    """Teacher-forced: the realized sequences (prompt then the sampled
    tokens) through the TRAINING forward in the chunks `bounds` names, one
    cross-entropy call per chunk over every position of the chunk (targets
    shifted by one, as a loss is), then the decoded positions kept.
    Returns (ids, nll, logits) shaped as `_rl_decode`'s."""
    S = np.ascontiguousarray(np.concatenate([prompts, ids], axis=1).astype(np.int32))
    inp, tgt = np.ascontiguousarray(S[:, :-1]), S[:, 1:]
    nlls, lgs = [], []
    for a, c in zip(bounds, bounds[1:]):
        lg = _rl_logits(trainer(np.ascontiguousarray(inp[a:c])), f"trainer rows [{a},{c})", (c - a, inp.shape[1]))
        nll = _rl_nll(ml, lg.reshape(-1, lg.shape[2]), tgt[a:c]).reshape(c - a, inp.shape[1])
        nlls.append(nll); lgs.append(lg)
    p = RLPAIR_PROMPT - 1
    return (ids.copy(), np.ascontiguousarray(np.concatenate(nlls)[:, p:]),
            np.ascontiguousarray(np.concatenate(lgs)[:, p:, :]))


def _rl_mismatch(pair, ref, got, seqs=None):
    """None when (ids, nll, logits) are the same bytes, else the earliest
    decoded token (then the lowest sequence) where any of the three differ,
    naming which differ and the first differing value of each in hex."""
    names = ("ids", "nll", "logits")
    if seqs is None:
        seqs = list(range(ref[0].shape[0]))
    for name, r, g in zip(names, ref, got):
        if r.shape != g.shape or r.dtype != g.dtype:
            return f"{pair}:{name} {r.dtype.str}{list(r.shape)} vs {g.dtype.str}{list(g.shape)}"
    masks = []
    ref = tuple(np.ascontiguousarray(a) for a in ref)
    got = tuple(np.ascontiguousarray(a) for a in got)
    for r, g in zip(ref, got):
        w = r.view(np.uint32 if r.dtype.itemsize == 4 else np.uint8)
        v = g.view(np.uint32 if g.dtype.itemsize == 4 else np.uint8)
        m = w != v
        masks.append(m.reshape(m.shape[0], m.shape[1], -1).any(axis=2))
    any_m = masks[0] | masks[1] | masks[2]
    if not any_m.any():
        return None
    tok = int(np.nonzero(any_m.any(axis=0))[0][0])
    row = int(np.nonzero(any_m[:, tok])[0][0])
    parts = []
    for name, r, g, m in zip(names, ref, got, masks):
        if m[row, tok]:
            rr, gg = np.ascontiguousarray(r[row, tok]).reshape(-1), np.ascontiguousarray(g[row, tok]).reshape(-1)
            e = int(np.nonzero(rr.view(np.uint32 if rr.dtype.itemsize == 4 else np.uint8)
                               != gg.view(np.uint32 if gg.dtype.itemsize == 4 else np.uint8))[0][0])
            size = rr.dtype.itemsize
            parts.append(f"{name}" + (f" element {e}" if rr.size > 1 else "")
                         + f" {_elem_hex(rr.tobytes(), size, e)} vs {_elem_hex(gg.tobytes(), size, e)}")
    return f"RLPAIR_MOVED:{pair}:seq {seqs[row]} token {tok}:" + "; ".join(parts)


def _rl_flip(a):
    """The sabotage: the lowest bit of the first element, in place (on the
    array's own bytes; `reshape` of a non-contiguous view would flip a copy)."""
    if not a.flags.c_contiguous:
        raise ValueError("rlpair sabotage needs a C-contiguous array")
    a.view(np.uint8).reshape(-1)[0] ^= 1


def _rl_bounds(n, cuts):
    return [0] + [c for c in cuts if 0 < c < n] + [n]


def _probe_rlpair(fit, name, ml, Xh, sabotage):
    """The rlpair part of ONE fit: (value, error, sides). The value is a
    16-hex hash of the prompts, the sampled ids, the log-probabilities (as
    NLL) and the logits when every assertion holds, `RLPAIR_MOVED:<pair>:
    <where>:<values>` at the first that does not, or an `n/a:<reason>`
    string. A raise leaves the value None (REFUSED) with the error."""
    spec = RLPAIR[name]
    dealt = _dealt_part(name, "rlpair")
    if dealt and not isinstance(spec, str):
        return dealt, None, []
    if isinstance(spec, str):
        return spec, None, []
    sides = []
    try:
        model = spec(ml, fit.est, Xh)
        prompts = np.ascontiguousarray(model["prompts"].astype(np.int32))
        samplers, (tname, trainer) = model["samplers"], model["trainer"]
        sides = [f"sampler:{s.name}" for s in samplers] + [f"trainer:{tname}"] + list(model.get("notes", []))
        n = prompts.shape[0]
        # 1. the sampler at B1 = n against the trainer at B2 = n
        ref = _rl_decode(ml, samplers[0], prompts)
        if sabotage:
            _rl_flip(ref[1])
        whole = _rl_train(ml, trainer, prompts, ref[0], [0, n])
        moved = _rl_mismatch(f"sampler B={n} vs trainer B={n}", whole, ref)
        if moved:
            return moved[:500], None, sides
        # 2. B2 = 1 and the microbatch split, against the trainer at B2 = n
        alone = [_rl_train(ml, trainer, prompts[i:i + 1], ref[0][i:i + 1], [0, 1]) for i in range(n)]
        alone = tuple(np.ascontiguousarray(np.concatenate([a[j] for a in alone])) for j in range(3))
        moved = _rl_mismatch("trainer B=1 vs trainer B=%d" % n, whole, alone)
        if moved:
            return moved[:500], None, sides
        bounds = _rl_bounds(n, RLPAIR_SPLIT)
        split = _rl_train(ml, trainer, prompts, ref[0], bounds)
        sname = ",".join(str(c - a) for a, c in zip(bounds, bounds[1:]))
        moved = _rl_mismatch(f"trainer split {sname} vs trainer B={n}", whole, split)
        if moved:
            return moved[:500], None, sides
        # 2. B1 = 1 on the first sampler, and every further sampler at B1 = n
        for i in range(n):
            one = _rl_decode(ml, samplers[0], prompts[i:i + 1])
            moved = _rl_mismatch(f"sampler B=1 vs trainer B={n}", tuple(x[i:i + 1] for x in whole), one, seqs=[i])
            if moved:
                return moved[:500], None, sides
        for s in samplers[1:]:
            other = _rl_decode(ml, s, prompts)
            moved = _rl_mismatch(f"sampler {s.name} B={n} vs trainer B={n}", whole, other)
            if moved:
                return moved[:500], None, sides
        # 3. continuous batching on the first sampler
        cont = _rl_continuous(ml, samplers[0], prompts)
        for s in range(n):
            k = cont[s][0].shape[0]
            moved = _rl_mismatch(f"continuous (join row {RLPAIR_JOINER} at token {RLPAIR_JOIN_AT}, leave row "
                                 f"{RLPAIR_LEAVER} after token {RLPAIR_LEAVE_AFTER}) vs trainer B={n}",
                                 tuple(x[s:s + 1, :k] for x in whole), tuple(c[None] for c in cont[s]), seqs=[s])
            if moved:
                return moved[:500], None, sides
        digest = hashlib.sha256()
        for a in (prompts,) + whole:
            a = np.ascontiguousarray(a)
            digest.update(f"{a.dtype.str}{a.shape}".encode())
            digest.update(a.tobytes())
        return digest.hexdigest()[:16], None, sides
    except Exception as exc:
        return None, _exc_text("rlpair", exc), sides


def _rlpair_column_verdict(values):
    """STABLE, MOVED (the hash disagreed across repeats), RLPAIR_MOVED (an
    assertion failed in a repeat), N/A or REFUSED."""
    if any(v is None for v in values):
        return "REFUSED"
    if all(v.startswith("n/a") for v in values):
        return "N/A"
    if any(v.startswith("RLPAIR_MOVED") for v in values):
        return "RLPAIR_MOVED"
    return "STABLE" if len(set(values)) == 1 else "MOVED"


# the caller-owned states, row by row. A state class's pieces whose axis 0 is
# the batch, and the cursors one batch shares (a batch cannot hold two).
_RL_ROW_PIECES = {
    "Mamba1State": (("conv_window", "h"), ()),
    "Mamba2State": (("conv_window", "h", "buffer_xbc", "buffer_dtraw"), ("buffered_tokens",)),
    "Mamba3State": (("theta", "h", "buffer_qrot", "buffer_krot", "buffer_v", "buffer_dt", "buffer_sig",
                     "buffer_adt", "pending_k", "pending_v"), ("buffered_tokens", "pending")),
}


def _rl_kv_block(st):
    """Floats per batch row in a TransformerState buffer: the linear cache is
    packed at stride cached_tokens, the ring at stride window (its class
    docstring), so row r is the flat slice [r * block, (r + 1) * block)."""
    stride = st.window if st.window > 0 else st.cached_tokens
    return st.n_kv_heads * stride * st.head_dim, st.n_kv_heads * st.capacity * st.head_dim


def _rl_take(st, rows):
    import copy
    rows = list(rows)
    kind = type(st).__name__
    if isinstance(st, np.ndarray):
        return np.ascontiguousarray(st[rows])
    new = copy.copy(st)
    if kind in _RL_ROW_PIECES:
        for p in _RL_ROW_PIECES[kind][0]:
            setattr(new, p, np.ascontiguousarray(np.asarray(getattr(st, p))[rows]))
    elif kind == "TransformerState":
        blk, cap = _rl_kv_block(st)
        for p in ("k_cache", "v_cache"):
            src = np.asarray(getattr(st, p)).reshape(-1)
            dst = np.zeros(len(rows) * cap, dtype=np.float32)
            for j, r in enumerate(rows):
                dst[j * blk:(j + 1) * blk] = src[r * blk:(r + 1) * blk]
            setattr(new, p, dst)
        new.batch_size = len(rows)
    else:
        raise TypeError(f"rlpair: no row layout for a {kind}")
    return new


def _rl_cat(states):
    import copy
    first = states[0]
    kind = type(first).__name__
    if isinstance(first, np.ndarray):
        return np.ascontiguousarray(np.concatenate(states, axis=0))
    new = copy.copy(first)
    if kind in _RL_ROW_PIECES:
        pieces, cursors = _RL_ROW_PIECES[kind]
        for c in cursors:
            if len(set(getattr(s, c) for s in states)) != 1:
                raise ValueError(f"rlpair: {kind}.{c} differs across the joined rows; the state holds one per batch")
        for p in pieces:
            setattr(new, p, np.ascontiguousarray(np.concatenate([np.asarray(getattr(s, p)) for s in states])))
    elif kind == "TransformerState":
        for c in ("cached_tokens", "window", "max_tokens", "n_kv_heads", "head_dim"):
            if len(set(getattr(s, c) for s in states)) != 1:
                raise ValueError(f"rlpair: TransformerState.{c} differs across the joined rows; the cache holds one per batch")
        blk, cap = _rl_kv_block(first)
        total = sum(s.batch_size for s in states)
        for p in ("k_cache", "v_cache"):
            dst = np.zeros(total * cap, dtype=np.float32)
            at = 0
            for s in states:
                src = np.asarray(getattr(s, p)).reshape(-1)
                dst[at * blk:(at + s.batch_size) * blk] = src[:s.batch_size * blk]
                at += s.batch_size
            setattr(new, p, dst)
        new.batch_size = total
    else:
        raise TypeError(f"rlpair: no row layout for a {kind}")
    return new


def _rl_prefix_sampler(name, logits_fn):
    """A sampler for a model with NO decode state API (the byte LM): the
    state is the id prefix and every step recomputes the forward over it,
    reading the last position. That is a real sampler (no KV cache), and it
    is the only one the byte LM surface can express."""
    def prefill(prompts):
        return prompts.copy(), np.asarray(logits_fn(prompts))[:, -1, :]

    def step(tokens, st):
        st = np.ascontiguousarray(np.concatenate([st, tokens.reshape(-1, 1)], axis=1).astype(np.int32))
        return st, np.asarray(logits_fn(st))[:, -1, :]
    return _RLSampler(name, prefill, step)


def _rlpair_byte_lm(ml, e, Xh):
    """The GPU trainer (`SmallByteLanguageModelTrainer.logits`, the device
    forward its loss uses, DEVIATION 2658). Sampler 1 recomputes the prefix
    through that same entry; sampler 2 is the CPU inference class on the
    trainer's parameters (threaded, two threads), when this install has the
    host binding: sample on the CPU, train on the GPU, in one process."""
    shape = _byte_lm_shape(ml, e)
    samplers = [_rl_prefix_sampler("trainer.logits prefix recompute", e.logits)]
    notes = []
    try:
        cpu = ml.LanguageModelInference(np.asarray(e.parameters_), shape=shape, threaded=True, threads=2)
        samplers.append(_rl_prefix_sampler("LanguageModelInference threaded=True threads=2 (CPU)",
                                           lambda ids: cpu.logits(ids)))
    except ImportError as exc:
        notes.append(f"absent:CPU sampler ({str(exc)[:120]})")
    return dict(prompts=_ids(Xh, RLPAIR_SEQS, RLPAIR_PROMPT, vocab=shape.vocab_size), samplers=samplers,
                trainer=("trainer.logits", e.logits), notes=notes)


def _rlpair_byte_lm_host(ml, e, Xh):
    """LanguageModelInference on the CPU. The CPU training step
    (LanguageModelHostTrainer) exposes no logits, so the trainer side is the
    REFERENCE forward, `logits(threaded=False)`, the oracles as written; the
    samplers are the lane's own arm and the other arm."""
    shape = e.shape
    other = not _built_args(e)["threaded"]
    samplers = [_rl_prefix_sampler("lane arm prefix recompute", lambda ids: e.logits(ids)),
                _rl_prefix_sampler(f"threaded={other} prefix recompute",
                                   lambda ids: e.logits(ids, threaded=other, threads=2 if other else None))]
    return dict(prompts=_ids(Xh, RLPAIR_SEQS, RLPAIR_PROMPT, vocab=shape.vocab_size), samplers=samplers,
                trainer=("logits(threaded=False)", lambda ids: e.logits(ids, threaded=False)))


def _rlpair_block(ml, blk, table_seed, state_kw):
    """A bare block has no vocabulary, so the harness closes it into the
    smallest language model SambaStack's training forward is made of:
    `embedding_forward` (a hashed (48, d) table on [-1/8, 1/8)) -> the
    block -> the final `rms_norm_forward` (ones, eps 1e-5) -> an UNTIED
    `linear_forward` head (hashed on [-1/2, 1/2)). A head tied to the
    table decoded the prompt's last token twelve times on every block (the
    residual carries the input embedding straight to the head), which asks
    the decode path one question over and over. The sampler carries the
    block's own state (`allocate_state`, `forward(x, state)`, `step`); the
    trainer is the block's stateless `forward(x)`, the forward its
    zero-state backward recomputes and the one SambaStack's training
    forward calls."""
    T_ = ml.training
    V, d = RLPAIR_BLOCK_VOCAB, blk.d_model
    E = _hw((V, d), f"rlpair:{table_seed}:embed", -0.125, 0.125)
    W = _hw((V, d), f"rlpair:{table_seed}:head", -0.5, 0.5)
    g = np.ones(d, dtype=np.float32)

    def emb(ids):
        b, l = ids.shape
        return np.asarray(T_.embedding_forward(E, np.ascontiguousarray(ids.reshape(-1)))).reshape(b, l, d)

    def head(y):
        b, l = y.shape[0], y.shape[1]
        hn = np.asarray(T_.rms_norm_forward(np.ascontiguousarray(y), g, 1e-5))
        return np.asarray(T_.linear_forward(np.ascontiguousarray(hn.reshape(b * l, d)), W)).reshape(b, l, V)

    def prefill(prompts):
        st = blk.allocate_state(prompts.shape[0], **state_kw)
        return st, head(np.asarray(blk.forward(emb(prompts), st)))[:, -1, :]

    def step(tokens, st):
        return st, head(np.asarray(blk.step(emb(tokens.reshape(-1, 1)), st)))[:, 0, :]

    return dict(prompts=None,
                samplers=[_RLSampler("allocate_state + forward(x, state) + step", prefill, step)],
                trainer=("forward(x) stateless", lambda ids: head(np.asarray(blk.forward(emb(ids))))))


def _rlpair_block_spec(state_kw=None):
    def spec(ml, e, Xh, _kw=state_kw):
        kw = dict(max_tokens=RLPAIR_PROMPT + RLPAIR_DECODE) if _kw == "kv" else {}
        m = _rlpair_block(ml, e, type(e).__name__, kw)
        m["prompts"] = _ids(Xh, RLPAIR_SEQS, RLPAIR_PROMPT, vocab=RLPAIR_BLOCK_VOCAB)
        return m
    return spec




# ---------------------------------------------------------------- run / diff

def _save_load(est):
    """The (save method, load classmethod, suffix) an estimator offers.
    `save`/`load` on the forests, the boosting lanes and, since the
    classical host inference lane (2026-09-13 evening), ols, ridge, tsvd,
    logistic and pca, plus kde and svc since the kde svc host lane
    (2026-09-14), written to `.npz` as always, or
    `save_checkpoint`/`from_checkpoint` on the trainers and SambaStack
    (2026-09-13), a JSON envelope. None where it has neither."""
    if est is None:
        return None
    for s, l, suffix in (("save", "load", ".npz"), ("save_checkpoint", "from_checkpoint", ".json")):
        if callable(getattr(est, s, None)) and callable(getattr(type(est), l, None)):
            return s, l, suffix
    return None


def _has_save_load(est):
    return _save_load(est) is not None


#: PUBLIC CPU INFERENCE (lane/inference-gbdt-modes, 2026-09-15). `1` for
#: every lane, or a comma list of lanes: the infer cell is the held-out probe
#: asked of `mojolearn.host_model(<the saved file>)` (HostForest, HostGBDT or
#: a classical host model, the shipped wheel families) instead of the fitted
#: estimator, and the model cell hashes that file. The reload cell stays the
#: estimator class's own `load`, so a host answer that differs from the
#: class's reads RELOAD-MOVED here as well as DIVERGENT against the GPU
#: columns. A file host_model refuses reads REFUSED. The JSON records the
#: lanes under `host_infer`.
HOST_INFER_ENV = "MOJOLEARN_IDENTITY_HOST_INFER"


def _host_infer_lanes():
    raw = os.environ.get(HOST_INFER_ENV, "").strip()
    if not raw or raw == "0":
        return None
    return True if raw == "1" else set(p.strip() for p in raw.split(",") if p.strip())


def _host_infer_on(name):
    lanes = _host_infer_lanes()
    return lanes is True or (lanes is not None and name in lanes)


#: The forest host binding's key in `mojolearn.runtime_report()["bindings"]`
#: (host bindings load as `mojolearn._host.<basename>`; the bare basename was
#: never a key, so this check matched nothing before 2026-11-15).
FOREST_HOST_BINDING = "mojolearn._host._mojolearn_forest_host"


def _require_named_forest_binding(ml):
    """Refuse when the loaded forest host binding is not the file
    MOJOLEARN_FOREST_HOST_BINARY names (a sabotage build's binary must be the
    one that predicts), and, when the variable is unset, when it is not this
    install's own forest host binding (the old check, unchanged in scope).
    Both paths come from the public runtime report's binding row: the LOADED
    `path`, and the `expected_path` the product resolves for that binding
    (the variable, else the install's binding as `_backend.host_module_path`
    resolves it; `_backend.door_host_binary_path`). A loaded row with no path
    or no expected path is refused, never passed. A binding not loaded yet
    has answered nothing."""
    entry = (ml.runtime_report().get("bindings") or {}).get(FOREST_HOST_BINDING) or {}
    if not entry.get("loaded"):
        return
    bound, want = entry.get("path"), entry.get("expected_path")
    if not bound or not want:
        raise RuntimeError(f"the runtime report's {FOREST_HOST_BINDING} row has path {bound!r} and "
                           f"expected_path {want!r}; the binding that predicted cannot be named")
    if os.path.realpath(bound) != os.path.realpath(want):
        raise RuntimeError(f"the forest binding in this process is {bound}, "
                           f"not MOJOLEARN_FOREST_HOST_BINARY {want}")


def _probe_fit_host(fit, name):
    """`_probe_fit` under HOST_INFER_ENV: save, then predict through
    `host_model`. Same return shape."""
    if not _has_save_load(fit.est):
        return None, None, None, "infer: host infer asked of an estimator with no save"
    save, load, suffix = _save_load(fit.est)
    ml = sys.modules["mojolearn"]
    try:
        with tempfile.TemporaryDirectory(prefix="identity_break_host_") as tmp:
            path = os.path.join(tmp, f"{name}{suffix}")
            getattr(fit.est, save)(path)
            model = _hfile(path)
            try:
                host = ml.host_model(path)
                # THE BINARY THAT PREDICTED IS THE ONE NAMED (2026-09-15): host_record
                # loads MOJOLEARN_HOST_DIR's forest binding under the module name
                # _forest_host reuses from sys.modules, so a MOJOLEARN_FOREST_HOST_BINARY
                # pointing elsewhere (a sabotage build) was silently not the one asked,
                # and a forest sabotage column read IDENTICAL on a RunPod x86 pod.
                if type(host).__name__ in ("HostGBDT", "HostForest"):
                    _require_named_forest_binding(ml)
                infer = _h(*fit.probe(ml.host_model(path)))
            except Exception as exc:
                return None, None, None, _exc_text("infer (host_model)", exc)
            reload = _h(*fit.probe(_verify_device().side_call(getattr(type(fit.est), load), path)))
    except Exception as exc:
        return None, None, None, _exc_text("model", exc)
    if fit.model_na:
        # The same n/a as `_probe_fit` (Fit.model_na): the host answer is
        # still the infer cell, the file of caller-given bytes is not a cell.
        return infer, fit.model_na, None, None
    return infer, model, reload, None


def _probe_saved_host(fit, name):
    """The infer, model and reload columns of a CPU fit that LOADED a GPU
    column's saved file (GBDT_CTR_MODELS_ENV): the held-out probe of a fresh
    `host_model(<file>)`, the model part n/a, and the probe of a second fresh
    load. The same binary guard as `_probe_fit_host`.

    The model part is n/a on a CPU column since lane/cpu-verifier-gaps-7
    (2026-09-15): the file is the GPU column's bytes, which the CPU column
    did not write, so its hash is not a CPU cell, and the CPU gate's
    sabotage arm could never move it (every OWED part must move). The GPU
    columns still hash the file they wrote. A second load that predicts
    differently from the first is refused (the model part reads REFUSED),
    because an n/a model part skips the RELOAD-MOVED comparison."""
    ml = sys.modules["mojolearn"]
    path = fit.est.identity_saved_path
    try:
        host = ml.host_model(path)
        _require_named_forest_binding(ml)
        infer = _h(*fit.probe(host))
    except Exception as exc:
        return None, None, None, _exc_text("infer (saved model)", exc)
    try:
        reload = _h(*fit.probe(ml.host_model(path)))
    except Exception as exc:
        return infer, None, None, _exc_text("model (saved model)", exc)
    if reload != infer:
        return infer, None, None, (f"model (saved model): a second host_model load of {path} predicts "
                                   f"{reload}, the first {infer}")
    return infer, "n/a:gpu-saved-file (a CPU column loads the GPU column's model and writes none)", None, None


def _probe_fit(fit, name):
    result = _probe_fit_impl(fit, name)
    if "model" in REQUIRED_NUMERIC_PARTS.get(name, ()):
        infer, model, reload, error = result
        if not isinstance(model, str) or re.fullmatch(r"[0-9a-f]{16}", model) is None:
            return infer, None, reload, (error or
                f"model: {name} requires saved-model bytes; received {model!r}")
    return result


def _probe_fit_impl(fit, name):
    """The infer and model columns of ONE fit. Returns (infer, model, reload,
    error) where infer and model are a hash or an `n/a:<reason>` string,
    reload is the held-out hash of the loaded-back file or None, and error is
    the exception text of whichever stage raised (with the stage name). A
    stage that raised leaves its column None, which reads REFUSED."""
    if not callable(fit.probe):
        return fit.probe, "n/a:no-save", None, None
    if getattr(fit.est, "identity_saved_path", None):
        return _probe_saved_host(fit, name)
    if _host_infer_on(name):
        return _probe_fit_host(fit, name)
    try:
        infer = _h(*fit.probe(_public_est(name, fit.est)))
    except Exception as exc:
        return None, None, None, _exc_text("infer", exc)
    if fit.model_na:
        return infer, fit.model_na, None, None
    if not _has_save_load(fit.est):
        return infer, "n/a:no-save", None, None
    save, load, suffix = _save_load(fit.est)
    try:
        with tempfile.TemporaryDirectory(prefix="identity_break_") as tmp:
            path = os.path.join(tmp, f"{name}{suffix}")
            try:
                getattr(fit.est, save)(path)
            except NotImplementedError:
                # the sklearn-style GBDT adapters carry save/load that refuse
                # by name (archives are not implemented; pickle keeps the
                # state), which is an absence, not a broken file
                return infer, "n/a:save-not-implemented", None, None
            model = _hfile(path)
            # the reload is on the fit's side: a loader that takes `device`
            # is handed the running side, so the CPU side never reloads on a GPU
            back = _verify_device().side_call(getattr(type(fit.est), load), path)
            reload = _h(*fit.probe(_public_est(name, back)))
    except Exception as exc:
        return infer, None, None, _exc_text("model", exc)
    return infer, model, reload, None


def _column_verdict(values, reloads=None, infers=None):
    """STABLE, MOVED, RELOAD-MOVED, N/A or REFUSED for one column over the
    repeats of a cell. `values` holds one entry per repeat, a hash or an
    `n/a:` string, or None where that repeat's stage raised. `reloads` and
    `infers` are passed for the model column only; a repeat whose loaded
    file predicts differently from the model in memory is RELOAD-MOVED."""
    if any(v is None for v in values):
        return "REFUSED"
    if all(isinstance(v, str) and v.startswith("n/a") for v in values):
        return "N/A"
    if reloads is not None and any(r != i for r, i in zip(reloads, infers)):
        return "RELOAD-MOVED"
    return "STABLE" if len(set(values)) == 1 else "MOVED"


def _shown(verdict, values):
    if verdict in ("STABLE", "N/A"):
        return values[0]
    if verdict == "MOVED":
        return "MOVED " + values[0][:8]
    return verdict


def run(args):
    if getattr(args, "record_per_lane", False):
        return _run_per_lane(args)
    return _run_reference(args)


#: the placeholder a `--record-per-lane` run's --json / --cpu-json carries, replaced by each lane's name
LANE_PLACEHOLDER = "{lane}"


def _run_per_lane(args):
    """`--record-per-lane` (lane verify-speed-1, 2026-11-30): MANY LANES, ONE PROCESS, ONE RECORD PER LANE.

    WHY. The L40S smoke of 79542eaaa0 ran 1,107 lanes, one process each, in 14,603 process-seconds, of which the
    lanes' cells took 1,538: every process paid about 10 s before and between its sides (interpreter, numpy, the
    package and its native core, 78 lane fragments, the device context, the runtime report, the host record and the
    source digest) whatever its lane computed (`x-huber`: 10.2 s for 0.32 s of cells). This runs the lanes named by
    --lanes one after another in this process, each exactly as `--lanes <lane>` alone would run it (the same
    namespace with `lanes` set to that one lane and `{lane}` in --json / --cpu-json replaced by its name), so every
    record is the record of the lane run alone: the same cells, hashes, verdicts and options
    (`resume_signature` leaves this flag out). What a lane needs is loaded once and kept for the next.

    A lane that refuses (SystemExit) or raises is reported and the next lane runs; the exit code is the worst lane's.
    A native crash ends the process: the caller reruns the lanes whose records are missing or not finished, each
    alone (tools/ops/wheel_verify_smoke.py does), so a crash is still attributed to its lane."""
    if not args.lanes:
        raise SystemExit("REFUSING: --record-per-lane runs the lanes --lanes names; name them")
    if not args.json or LANE_PLACEHOLDER not in args.json:
        raise SystemExit(f"REFUSING: --record-per-lane writes one record per lane: --json must contain {LANE_PLACEHOLDER}")
    if getattr(args, "cpu_json", "") and LANE_PLACEHOLDER not in args.cpu_json:
        raise SystemExit(f"REFUSING: --record-per-lane: --cpu-json must contain {LANE_PLACEHOLDER}")
    if args.skip:
        raise SystemExit("REFUSING: --record-per-lane runs exactly the lanes --lanes names; drop --skip")
    names = [n for n in args.lanes.split(",") if n]
    unknown = [n for n in names if n not in LANES]
    if unknown:
        raise SystemExit(f"REFUSING: --lanes names no lane: {unknown}; lanes are {sorted(LANES)}")
    if len(set(names)) != len(names):
        raise SystemExit("REFUSING: --record-per-lane: a lane is named twice")
    codes = {}
    for name in _bases_first(names):
        one = argparse.Namespace(**vars(args))
        one.record_per_lane = False
        one.lanes = name
        one.json = args.json.replace(LANE_PLACEHOLDER, name)
        if getattr(args, "cpu_json", ""):
            one.cpu_json = args.cpu_json.replace(LANE_PLACEHOLDER, name)
        started = time.perf_counter()
        print(f"# LANE-RECORD {name} start", flush=True)
        try:
            code = _run_reference(one)
        except SystemExit as exc:
            # the lane alone would have exited here: its message, its code (SystemExit("text") is exit 1)
            if exc.code not in (None, 0) and not isinstance(exc.code, int):
                print(exc.code, flush=True)
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        except Exception:                       # the lane alone would have died with this traceback
            traceback.print_exc()
            sys.stdout.flush()
            code = 1
        _FULL_ERRORS.clear()
        codes[name] = int(code or 0)
        print(f"# LANE-RECORD {name} exit={codes[name]} {time.perf_counter() - started:.3f}s", flush=True)
    bad = [n for n, c in codes.items() if c]
    print(f"# LANE-RECORDS {len(names)} lanes, {len(bad)} nonzero" + (f": {','.join(bad)}" if bad else ""), flush=True)
    return max(codes.values()) if codes else 0


def _run_reference(args):
    """One column per side, both sides in this process (2026-11-24).

    `--side cpu` records the CPU column (device="cpu", vendor label
    `cpu-<cpu model>`, the `host` object), `--side gpu` the GPU vendor's
    column, `--side both` the GPU column to `--json` and then the CPU column
    to `--cpu-json`, in one process. The default is the installation's own
    side. No MOJOLEARN_VENDOR child: the side is the public `device=`."""
    import mojolearn as ml
    side = getattr(args, "side", None) or ("cpu" if ml.vendor() == "cpu" else "gpu")
    if side == "both":
        if not args.json or not getattr(args, "cpu_json", ""):
            raise SystemExit("REFUSING: --side both writes two columns: give --json (the GPU column) "
                             "and --cpu-json (the CPU column)")
        if getattr(args, "vendor", None) and str(args.vendor).startswith("cpu"):
            raise SystemExit("REFUSING: with --side both, --vendor labels the GPU column; "
                             "the CPU column's label is --cpu-vendor (default cpu-<cpu model>)")
        codes = []
        for one, out, label in (("gpu", args.json, args.vendor),
                                ("cpu", args.cpu_json, getattr(args, "cpu_vendor", None))):
            sided = argparse.Namespace(**vars(args))
            sided.side, sided.json, sided.vendor = one, out, label
            # a side whose file does not exist yet starts fresh (resume only what was written)
            sided.resume = bool(getattr(args, "resume", False)) and os.path.isfile(out)
            _FULL_ERRORS.clear()
            codes.append(_run_reference(sided))
        return max(codes)
    if side not in SIDES:
        raise SystemExit(f"REFUSING: --side is cpu, gpu or both, not {side!r}")
    # THE PREAMBLE'S OWN CLOCK (lane verify-speed-1, 2026-11-30): what a side pays before its first cell, step by
    # step, printed on one `# PREAMBLE` line (log only: no record field, no hash reads it), so the fixed cost of a
    # lane process is read from its log, not inferred from timestamps.
    preamble = [("start", time.perf_counter())]
    if getattr(args, "require_cpu", False) and ml.vendor() != "cpu":
        raise SystemExit("REFUSING: --require-cpu loaded a GPU backend")
    required = getattr(args, "require_backend", None)
    if required and ml.vendor() != required:
        raise SystemExit(f"REFUSING: requested {required} backend, loaded {ml.vendor()}")
    if side == "gpu" and not gpu_side_available(ml):
        raise SystemExit("REFUSING: --side gpu on an installation with no GPU (mojolearn.vendor() is cpu)")
    mode = ml.numeric_mode()
    want = os.environ.get("MOJOLEARN_NUMERIC_MODE", "fast").strip().lower() or "fast"
    if mode != want:
        raise SystemExit(f"REFUSING TO MEASURE: asked for {want!r}, loaded {mode!r}")
    if mode == "fast" and not args.allow_fast:
        raise SystemExit("REFUSING: this is a bitwise question and FAST makes no "
                         "bitwise promise; use MOJOLEARN_NUMERIC_MODE=identical")
    # PROVENANCE BEFORE THE FIRST FIT. The label and the commit are refused
    # here, in seconds, not after nine fixtures of fits.
    # THE PTX COLUMN (Andrew 2026-10-10: PTX is a normal target; no flag). A CUDA
    # record is the `ptx` device class exactly when the PTX set ran, and its label
    # says so (`nvidia-ptx-<gpu>-sm80`): an A100 or H100 record taken through the
    # PTX set must never stand for the native NVIDIA column, nor the reverse.
    gpu_arch = code_format = None
    if side == "gpu" and ml.vendor() == "cuda":
        # mojolearn.runtime_report(): `gpu_arch`, and `code_kind` "ptx" exactly
        # when the PTX baseline set was selected (before: _backend.gpu_arch()
        # and _backend.baseline_selection_receipt() is not None). `code_mode`
        # is the compiled numeric mode and never said "ptx": every PTX record
        # was refused as native until 2026-11-15.
        report = ml.runtime_report()
        gpu_arch = report["gpu_arch"]
        code_format = report["code_kind"]
        if code_format not in ("ptx", "native"):
            raise SystemExit(f"REFUSING: runtime_report()['code_kind'] is {code_format!r}, not 'ptx' or 'native'")
    preamble.append(("report", time.perf_counter()))
    commit, commit_source = commit_witness()
    host = host_record(ml) if side == "cpu" else None
    preamble.append(("commit_host", time.perf_counter()))
    timing_env = timing_environment()
    preamble.append(("timing_env", time.perf_counter()))
    # THE RUN BLOCK (lane post-record-device-time; see run_facts_static): the
    # device, drivers, toolchain, wheel and box, read once here; the times and
    # per-lane seconds at every write. Provenance only, never hashed.
    run_started = time.time()
    # Read once per process and kind of side (lane verify-speed-1, 2026-11-30): the facts do not change while the
    # process lives, and on a GPU side they cost two `nvidia-smi` runs, which a `--record-per-lane` process would
    # otherwise repeat for every lane. A copy each time, so no record shares an object with another.
    # The key holds what the facts are read from (the backend, the package, the device count, the environment
    # variables they read, and the reader itself), so a changed input reads them again.
    facts_args = ("cpu" if side == "cpu" else str(ml.vendor()), os.path.dirname(ml.__file__), max(1, len(_par_devices())))
    facts_key = (run_facts_static,) + facts_args + tuple(
        os.environ.get(k) for k in (RUN_BOX_ENV, RUN_WHEELS_ENV, "MOJOLEARN_MOJO_VERSION", "MOJOLEARN_CPU_THREADS",
                                    "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
    if facts_key not in _RUN_FACTS_STATIC:
        try:
            _RUN_FACTS_STATIC[facts_key] = run_facts_static(*facts_args)
        except Exception as exc:                        # never lose a column over provenance
            _RUN_FACTS_STATIC[facts_key] = dict(schema=RUN_FACTS_SCHEMA,
                                                unavailable=dict(run=f"{type(exc).__name__}: {exc}"[:200]))
    run_static = copy.deepcopy(_RUN_FACTS_STATIC[facts_key])
    preamble.append(("run_facts", time.perf_counter()))
    run_previous = None
    package = dict(version=getattr(ml, "__version__", "unknown"), package_dir=os.path.dirname(ml.__file__), side=side,
                   loaded_backend=ml.vendor(), numpy=np.__version__, python=platform.python_version(),
                   par_devices=",".join(str(d) for d in _par_devices()))
    if gpu_arch is not None:
        package.update(gpu_arch=gpu_arch, cuda_code_format=code_format)
    if N != 20000:
        package["fixture_n"] = N
    if PAR_WIDE:
        package["wide"] = True
    vendor = check_vendor_label(args.vendor if args.vendor is not None else
                                default_vendor_label(ml, side, code_format, (run_static.get("device") or {}).get("model")))
    if (side == "cpu") != str(vendor).startswith("cpu"):
        raise SystemExit(f"REFUSING: the {side} side's column is labelled {vendor!r}; a CPU column's label "
                         "starts with cpu and only a CPU column's does")
    if side == "gpu" and ml.vendor() == "cuda":
        if (code_format == "ptx") != ("ptx" in str(vendor).lower()):
            raise SystemExit(f"REFUSING: the {code_format} CUDA set ({gpu_arch}) is loaded and the vendor label is "
                             f"{vendor!r}; a PTX record is labelled nvidia-ptx-<gpu>-sm80 and only a PTX record is")
    print(f"# side={side} vendor={vendor} commit={commit} ({commit_source})"
          + (f" host.cpu_model={host['cpu_model']!r} host.column={host['column']} "
             f"host.families={sorted(host['families'])}" if host else ""))

    if args.lanes:
        unknown = [n for n in args.lanes.split(",") if n and n not in LANES]
        if unknown:
            raise SystemExit(f"REFUSING: --lanes names no lane: {unknown}; lanes are {sorted(LANES)}")
    lanes = _bases_first(n for n in LANES if not args.lanes or n in args.lanes.split(","))
    skip = set(x for x in args.skip.split(",") if x)
    lanes = [n for n in lanes if n not in skip]
    if skip:
        print(f"# SKIPPED on request: {sorted(skip)}")
    # THE RELEASE RECORD'S SCOPE (RECORD_EXCLUDED_PREFIXES, above). A
    # FULL-COLUMN run leaves these out. `--lanes` names lanes explicitly and is
    # never filtered here, so the two-device par legs and the CPU identity
    # gate, which both pass --lanes, are unaffected.
    if not args.lanes:
        out_of_scope = [n for n in lanes if n.startswith(RECORD_EXCLUDED_PREFIXES)]
        if out_of_scope:
            lanes = [n for n in lanes if n not in out_of_scope]
            print(f"# OUT OF RECORD SCOPE ({len(out_of_scope)} lanes): {sorted(out_of_scope)}")
    # A lane with no side here (`_one_sided`, registry ONE_SIDED) is not
    # dropped: its cell reads `n/a:one-sided: no <SIDE> implementation: ...`
    # by name (the per-lane loop below), so the record says which side is owed.
    # Broad Apple matrices are explicit diagnostics, not release requirements.
    _apple_refusal = refuse_routine_apple_column(lanes, host)
    if _apple_refusal:
        raise SystemExit(_apple_refusal)
    unknown_fixtures = set(filter(None, args.fixtures.split(","))) - set(FIXTURES)
    if unknown_fixtures:
        raise SystemExit(f"REFUSING: unknown fixtures: {sorted(unknown_fixtures)}")
    if args.repeats < 1:
        raise SystemExit("REFUSING: --repeats must be positive")
    if getattr(args, "resume", False) and not args.json:
        raise SystemExit("REFUSING: --resume requires --json")
    fixtures = [f for f in FIXTURES if not args.fixtures or f in args.fixtures.split(",")]
    # Built once per process and fixture (lane verify-speed-1, 2026-11-30); every side and every lane of a
    # `--record-per-lane` process is handed fresh copies of the same bytes, so no lane sees what another wrote.
    data = {f: tuple(a.copy() for a in _fixture_once(f)[0]) for f in fixtures}
    held = {f: _fixture_once(f)[1].copy() for f in fixtures}
    # THE FIXTURE IS PART OF THE RESULT. Every vendor must be handed the same
    # bytes, and --diff refuses to compare columns whose fixtures differ. The
    # held-out draw is recorded under its own key so a JSON that predates it
    # still matches on `fixtures`.
    fixture_hashes = {f: dict(X=_h(X), y_clf=_h(yc), y_reg=_h(yr))
                      for f, (X, yc, yr) in data.items()}
    heldout_hashes = {f: dict(X=_h(X)) for f, X in held.items()}
    preamble.append(("fixtures", time.perf_counter()))
    cells = {}
    # WHAT THIS RUN LEAVES OUT, DECIDED ONCE (2026-09-20). Every part is
    # collected unless it is named here, and a run that names any part is a
    # partial column and stamps itself as one.
    omitted = resolve_omitted_parts(args)
    no_batch = "batch" in omitted
    no_rlpair = "rlpair" in omitted
    if omitted:
        print(f"# PARTIAL COLUMN: {len(omitted)} of {len(NARROWABLE_PARTS)} parts left out: "
              f"{', '.join(omitted)}. This JSON is stamped partial_column=true and "
              "_verify_reference.admit() refuses it; it is a local loop, not a record.")
    batch_sabotage = os.environ.get(BATCH_SABOTAGE_ENV, "").strip() not in ("", "0")
    if args.batch_alone < 1:
        raise SystemExit("REFUSING: --batch-alone must be at least 1")
    batch_protocol = dict(alone=args.batch_alone, split=list(BATCH_SPLIT) + ["n"], prefix="1,7,full-1",
                          enabled=not no_batch)
    if batch_sabotage:
        print(f"# {BATCH_SABOTAGE_ENV} is ON: every whole-batch evaluation is perturbed by one "
              "low-bit flip; every batch cell with a hash MUST read BATCH_MOVED. This JSON is not evidence.")
    # THE NON-COOPERATIVE DRIVERS' ARM (lane/par-sabotage-defines, 2026-09-20): the same two
    # variables the native drivers read at call time (bindings/parallel_shard_common_door.mojo
    # `shard_read_shift`), BOTH `MOJOLEARN_PAR_DRIVER_SABOTAGE=1` and
    # `MOJOLEARN_HOST_ALLOW_SABOTAGE=1`, so the column cannot say "clean" while the drivers
    # shift. It is NOT a harness switch: nothing in this file is perturbed. What moves is the
    # SHIPPED partition of `parallel_ensemble`, `parallel_preprocessing`, `parallel_classical`
    # and `parallel_neighbors`, which is product code and is exactly what a `par-*` lane checks.
    # (The Python helper that read them moved to python/mojolearn/tests/ on 2026-11-06.)
    par_driver_sabotage = (os.environ.get("MOJOLEARN_PAR_DRIVER_SABOTAGE") == "1"
                           and os.environ.get("MOJOLEARN_HOST_ALLOW_SABOTAGE") == "1")
    if par_driver_sabotage:
        print("# MOJOLEARN_PAR_DRIVER_SABOTAGE is ON: every non-cooperative driver shard after "
              "the first reads one position early while the merge still writes at the true "
              "offset. This JSON is a NEGATIVE CONTROL and is not a reference column.")
    rlpair_sabotage = os.environ.get(RLPAIR_SABOTAGE_ENV, "").strip() not in ("", "0")
    rlpair_protocol = _rlpair_protocol(enabled=not no_rlpair)
    if rlpair_sabotage:
        print(f"# {RLPAIR_SABOTAGE_ENV} is ON: the first sampler log-probability of every rlpair cell is "
              "perturbed by one low-bit flip; every rlpair cell with a hash MUST read RLPAIR_MOVED. "
              "This JSON is not evidence.")
    undeclared = [n for n in lanes if n not in BATCH]
    if undeclared and not no_batch:
        print(f"# WARNING: no batch declaration for {undeclared}; their batch part reads n/a:UNDECLARED")
    # THE FOUR PROPERTY PARTS RUN UNLESS NARROWED (2026-09-20). They were
    # opt-in from 2026-09-15, which is how 245 of 559 admissible committed
    # columns ended up four-part and `stepfull` -- a MANDATORY member of
    # `_verify_reference.PARTS` -- ended up absent from 310 of them.
    extra = [part for part in EXTRA_PARTS if part not in omitted]
    extra_sabotage = {part: os.environ.get(EXTRA_PARTS[part][3], "").strip().lower() for part in extra}
    extra_sabotage = {k: ("" if v == "0" else v) for k, v in extra_sabotage.items()}
    for part in extra:
        if extra_sabotage[part]:
            print(f"# {EXTRA_PARTS[part][3]}={extra_sabotage[part]} is ON for the {part} part: "
                  + ("the tree is replaced by a running pair sum (recorded, not required to move)"
                     if extra_sabotage[part] == "serial" else
                     "every hashed cell MUST read BATCH_MOVED") + ". This JSON is not evidence.")

    signature = None
    if args.json:
        signature = resume_signature(args, package["package_dir"], __file__,
                                     dict(commit=commit, mode=mode, vendor=vendor,
                                          platform=platform.platform(), python=platform.python_version(),
                                          numpy=np.__version__, fixtures=fixture_hashes, heldout=heldout_hashes))
    preamble.append(("signature", time.perf_counter()))
    leases = [execution_lease()]
    timing_attempts = []
    if getattr(args, "resume", False):
        cells.update(resume_cells(args.json, signature))
        with open(args.json) as stream:
            previous = json.load(stream)
        package["bindings"] = previous.get("package", {}).get("bindings", [])
        # the retained cells' process loads too (lane post090-verify-split-1): a resumed record lists both attempts'
        # loads, and only when the first attempt recorded them is it `lane-loads-v1` evidence
        _prev = previous.get("package", {})
        package["_loads_previous"] = (_prev.get("loaded_python") or []) if _prev.get("loads_protocol") else None
        # Keep the lease that produced retained cells as well as this attempt's
        # lease. These are provenance, not inputs to the equality guard above.
        leases = list(previous.get("execution_leases", [])) + leases
        # the first attempt's start and every attempt's seconds carry over
        run_previous = previous.get("run")
        # Retained cells were timed by the earlier attempts: keep their
        # timing environments next to this one (timing record only).
        timing_attempts = list(previous.get("timing_env_attempts")
                               or ([previous["timing_env"]] if previous.get("timing_env") else []))
        print(f"# RESUME {len(cells)} completed cells", flush=True)

    _dumped = [float("-inf")]

    def checkpoint():
        """`dump(False)` when IDENTITY_DUMP_SECONDS have passed since the last write (the first cell always)."""
        if args.json and time.monotonic() - _dumped[0] >= IDENTITY_DUMP_SECONDS:
            dump(False)
            _dumped[0] = time.monotonic()

    _degenerate = {}

    def dump(complete):
        record = dict(mode=mode, repeats=args.repeats, platform=platform.platform(),
                      vendor=vendor, side=side, commit=commit, commit_source=commit_source,
                      heldout_seed=HELDOUT_SEED, fixtures=fixture_hashes,
                      heldout=heldout_hashes, cells=cells, complete=complete,
                      skipped=sorted(skip), batch_protocol=batch_protocol,
                      batch_sabotage=batch_sabotage, rlpair_protocol=rlpair_protocol,
                      rlpair_sabotage=rlpair_sabotage,
                      par_driver_sabotage=par_driver_sabotage,
                      lane_revisions=dict(LANE_REVISIONS),
                      batch_revisions=dict(BATCH_REVISIONS),
                      # WHICH PARTS THIS COLUMN CARRIES, IN THE COLUMN ITSELF
                      # (2026-09-20). `complete` answers "did the run finish",
                      # never "what did it collect", and for five years of
                      # columns the two were read as the same question: a
                      # four-part column and a nine-part column were both
                      # `complete: true` and `admit()` could not tell them
                      # apart. These two keys are what it reads now.
                      parts_collected=sorted(set(NARROWABLE_PARTS) - set(omitted)),
                      parts_omitted=list(omitted), partial_column=bool(omitted))
        # A DEGENERATE CELL READS AS COVERAGE (2026-09-19). `verify_lanes.py`
        # asks `lane_applicability.check()` whether a lane can state its
        # proposition on the column being run, and REFUSES the ones that
        # cannot. Running THIS FILE directly bypasses that: on 2026-09-19 the
        # three host-routed lanes were run against an Apple column and each
        # produced NINE STABLE CELLS, which in any summary is indistinguishable
        # from coverage. The column now says so about itself, so a reader and
        # `_verify_reference.admit` can both see it without re-deriving the
        # rule. Recorded, not refused: a record that names its own weakness is
        # worth more than one that was never written.
        # The check reads the source tree (tools/, bindings/*.mojo), so it runs
        # only from a checkout; the installed package's copy of this file says
        # so plainly instead of recording an import error.
        _here = os.path.dirname(os.path.abspath(__file__))

        class _SourceTreeOnly(Exception):
            pass
        try:
            if not os.path.isfile(os.path.join(_here, "lane_applicability.py")):
                raise _SourceTreeOnly()
            sys.path.insert(0, _here)
            import lane_applicability as _la
            _la.use_harness(sys.modules[__name__])   # never exec this file twice
            # FROM THE LOADED BACKEND, NOT A FLAG. `identity_break.py` has no
            # `--backend`; the first draft of this check read one and was
            # therefore INERT -- it could never fire, which is the same defect
            # it exists to catch. `ml.vendor()` is what actually ran.
            _col = dict(cpu="cpu-host", metal="apple-metal",
                        cuda="nvidia-1gpu", hip="amd-1gpu").get("cpu" if side == "cpu" else str(ml.vendor()))
            if _col:
                if _col not in _degenerate:          # invariant for the process: derived once per column
                    _degenerate[_col] = set(_la.degenerate(_col))
                _deg = _degenerate[_col]
                _hit = sorted({k.split("/", 1)[0] for k in cells} & _deg)
                if _hit:
                    record["degenerate_lanes"] = _hit
                    record["degenerate_column"] = _col
        except _SourceTreeOnly:
            record["degenerate_check"] = ("not run: it needs the source tree "
                                          "(tools/lane_applicability.py); run from a checkout")
        except Exception as exc:        # never lose a column over this check
            record["degenerate_check_error"] = f"{type(exc).__name__}: {exc}"[:200]
        # WAS THIS GPU RUN SERIALISED? (2026-09-19) Concurrent Metal jobs on one
        # M4 return NaN, constant and zero output -- a sabotage-free way to get
        # a wrong answer that still hashes stably. `verify_lanes.py` routes
        # every backend through `tools/mac_slot.py`, which takes
        # /tmp/mojolearn-metal-slot. RUNNING THIS FILE DIRECTLY TAKES NO LOCK,
        # and on 2026-09-19 a job doing exactly that held the GPU for 18
        # minutes while the slot read `free` -- so a second agent could not
        # tell it was there. The column now records what the lock said, so a
        # reader can see whether the run was serialised instead of assuming
        # it. Recorded, never refused: a legitimate diagnostic run is allowed
        # to be unlocked, it just should not be mistaken for a clean column.
        try:
            if side == "gpu":
                _lk = pathlib.Path(os.environ.get("MOJOLEARN_METAL_LOCK",
                                                 "/tmp/mojolearn-metal-slot"))
                _pid = (_lk / "pid").read_text().strip() if (_lk / "pid").exists() else ""
                # THREE STATES, AND THE MIDDLE ONE IS THE HAZARD. `held by
                # another` means a second GPU job is live while this one
                # runs -- concurrent Metal on one M4 returns NaN, constant
                # and zero output that still hashes stably. `mac_slot.py`
                # marks its own children with MOJOLEARN_SLOT_TOKEN, so a run
                # under the slot is distinguishable from one merely racing it.
                _mine = bool(os.environ.get("MOJOLEARN_SLOT_TOKEN"))
                if not _lk.exists():
                    record["gpu_slot"] = "FREE (run not serialised)"
                elif _mine:
                    record["gpu_slot"] = f"held by this run (pid={_pid})" if _pid else "held by this run"
                else:
                    record["gpu_slot"] = (
                        f"HELD BY ANOTHER RUN (pid={_pid}) -- concurrent GPU work, "
                        "these cells are not evidence")
        except Exception as exc:
            record["gpu_slot_error"] = f"{type(exc).__name__}: {exc}"[:200]
        host_infer = _host_infer_lanes()
        if host_infer is not None:
            record["host_infer"] = "all" if host_infer is True else sorted(host_infer)
        for part in extra:
            record[f"{part}_protocol"] = _part_protocol(part, args.batch_alone)
            record[f"{part}_sabotage"] = extra_sabotage[part] or False
        if host is not None:
            record["host"] = host
        # every binding this process loaded, hashed, so the column is tied
        # to the BYTES it ran and not only to a commit (2026-09-14); a
        # column from an installed wheel and one from a source build of the
        # same commit are different evidence, and the 0.8.5 release legs
        # caught two packaging regressions a source column could not see
        package["binding_provenance_protocol"] = "loaded-native-v2"
        # WHAT THE LANE'S PROCESS LOADED, AND NOTHING ELSE (lane post090-verify-split-1, 2026-12-01). The
        # provenance came from `mojolearn._verify`, whose import runs `_families.load_all()`: every record listed
        # every binding of every family, and with --record-per-lane every later lane of the process ran on that
        # whole set. `_verify_provenance` imports nothing of the package, so `bindings` (and `loaded_python`,
        # the package's Python modules) is what `import mojolearn` and the lanes of this process loaded, which
        # tools/release_families.py `record_problems` checks against each lane's declared families
        # (`lane_tests` of bindings/release_families.json). `loads_protocol` marks a record taken this way.
        _previous_loads = package.get("_loads_previous", [])   # read every write, never popped
        try:
            from mojolearn._verify_provenance import loaded_python_modules
            package["loaded_python"] = sorted(set(loaded_python_modules()) | set(_previous_loads or ()))
            if _previous_loads is not None:
                package["loads_protocol"] = "lane-loads-v1"
        except Exception as exc:                        # never lose a column over provenance
            package["loaded_python_error"] = f"{type(exc).__name__}: {exc}"[:200]
        try:
            from mojolearn._verify_provenance import binding_artifacts
            artifacts = {b["module"]: b for b in package.get("bindings", [])}
            artifacts.update({b["module"]: dict(module=b["module"], sha256=b["sha256"], size=b["size"],
                                               file=b.get("file"), path_source=b.get("path_source"))
                              for b in binding_artifacts()})
            package["bindings"] = list(artifacts.values())
            package.pop("bindings_error", None)
        except Exception as exc:                        # never lose a column over provenance
            package["bindings_error"] = f"{type(exc).__name__}: {exc}"[:200]
        record["package"] = {k: v for k, v in package.items() if k != "_loads_previous"}
        record["resume_signature"] = signature
        record["execution_leases"] = leases
        try:
            record["run"] = run_block(run_static, cells, run_started, run_previous)
        except Exception as exc:                        # never lose a column over provenance
            record["run"] = dict(run_static, unavailable=dict(run_static.get("unavailable") or {},
                                                              run=f"{type(exc).__name__}: {exc}"[:200]))
        # The wall-clock environment (timing record only; see
        # timing_environment). `timing_env_attempts` lists every attempt's
        # environment, oldest first, when a resume carried cells over.
        record["timing_env"] = timing_env
        if timing_attempts:
            record["timing_env_attempts"] = timing_attempts + [timing_env]
        atomic_json(args.json, record)
        # The untruncated text of every refusal, beside the JSON. A cell's
        # own error field is capped; this file never is.
        write_error_sidecar(args.json)

    if not _STARTUP_PRINTED:
        _STARTUP_PRINTED.append(True)
        age = _process_age_seconds()
        print(f"# STARTUP process_age={'unknown' if age is None else f'{age:.2f}s'} "
              f"harness_module={_MODULE_SECONDS.get('module', 0.0):.2f}s "
              f"lane_fragments={_MODULE_SECONDS.get('fragments', 0.0):.2f}s (log only)", flush=True)
    print(f"# PREAMBLE side={side} " + " ".join(f"{name}={t - prev:.2f}s" for (_, prev), (name, t)
                                               in zip(preamble, preamble[1:]))
          + f" total={preamble[-1][1] - preamble[0][1]:.2f}s (log only)", flush=True)
    print(f"# identity_break  mode={mode}  {time.strftime('%Y-%m-%d %H:%M:%S')}  "
          f"{platform.platform()}")
    print("# per lane: the train row, then an `infer` row (held-out rows), a `model` row "
          "(saved bytes) and a `batch` row (whole batch vs rows alone, a split and prefixes) where the lane has them")
    W = 22
    print(f"| {'lane':<{W}} | " + " | ".join(f"{f:<16}" for f in fixtures) + " |")
    print(f"|{'-'*(W+2)}|" + "|".join("-" * 18 for _ in fixtures) + "|")
    na = {}
    # A CHECKPOINT, NOT A WRITE PER CELL (lane light-fixtures, 2026-12-02). `dump` rebuilds and re-serialises the
    # whole record (every cell so far, indent=1, fsync), so writing it after every cell cost O(cells^2): a
    # 2493-cell CPU record spent 277 s of its 440 s outside its cells. The record is written after the first
    # cell, then at most every IDENTITY_DUMP_SECONDS, at the end, and on any interruption (the except below),
    # so a resume still finds every finished cell; only a SIGKILL or a native crash can lose the cells of the
    # last interval, which the resume runs again.
    try:
        for name in lanes:
            row, row_infer, row_model, row_batch, row_rl = [], [], [], [], []
            row_extra = {}
            for f in fixtures:
                if f"{name}/{f}" in cells:
                    cached = cells[f"{name}/{f}"]
                    display = cached["hashes"][0] if cached["verdict"] == "STABLE" else cached["verdict"]
                    row.append(f"{display:<16}")
                    for col, target in (("infer", row_infer), ("model", row_model), ("batch", row_batch),
                                        ("rlpair", row_rl)) + tuple((part, row_extra.setdefault(part, [])) for part in extra):
                        if col == "rlpair" and name not in RLPAIR:
                            continue
                        verdict = cached.get(f"{col}_verdict", "REFUSED")
                        target.append(_shown(verdict, cached.get(col, [])))
                    print(f"# REUSED {name}/{f} {cached['verdict']}", flush=True)
                    continue
                timer = CellTimer(f"{name}/{f}")
                X, yc, yr = data[f]
                absent = one_sided_na(name, side)
                if absent is not None:
                    # THE MISSING SIDE OF A ONE-SIDED LANE (`_one_sided`): named, never
                    # run, never a hash; every part reads the same n/a sentence.
                    cell = dict(verdict="N/A", hashes=[absent], parts=[], infer=[absent], infer_verdict="N/A",
                                model=[absent], model_verdict="N/A", batch=[absent], batch_verdict="N/A")
                    for part in extra:
                        cell.update({part: [absent], f"{part}_verdict": "N/A"})
                    if name in RLPAIR:
                        cell.update(rlpair=[absent], rlpair_verdict="N/A", rlpair_sides=[])
                    cell["timing"] = timer.result()
                    cells[f"{name}/{f}"] = cell
                    if args.json:
                        checkpoint()
                    print(f"# CELL {name}/{f} N/A {absent}", flush=True)
                    row.append(f"{'N/A':<16}")
                    for target in (row_infer, row_model, row_batch) + tuple(row_extra.setdefault(part, []) for part in extra):
                        target.append(absent)
                    if name in RLPAIR:
                        row_rl.append(absent)
                    na.setdefault(f"{name} {side}", absent)
                    continue
                # the lane and every probe of its fit see the package bound to
                # this side (device=side on every public call), in this process
                lml = device_view(ml, side, name)
                side_scope = on_side(side)
                side_scope.__enter__()
                hs, parts, err = [], [], None
                infers, models, reloads, errs2 = [], [], [], []
                oracle_errors = []
                batches, errs3 = [], []
                extras = {part: dict(values=[], errors=[], notes=None) for part in extra}
                rls, errs4, rl_sides = [], [], None
                for repeat in range(args.repeats):
                    try:
                        # each fit gets its own held-out bytes, so a lane cannot
                        # hand the next fit rows it wrote to
                        global _DUMP_TAG
                        _DUMP_TAG = f"{name}/{f}/{repeat}"
                        with timer.stage(f"repeat={repeat + 1}/train"):
                            Xh_fit = held[f].copy()
                            # a base another lane reuses leaves its Fit for that lane (_base_fit); the key is taken before the call
                            base_key = _base_key(name, X, yc, yr, Xh_fit) if name in _reused_bases() else None
                            p = LANES[name](lml, X, yc, yr, Xh_fit)
                            if base_key is not None:
                                _remember_base(base_key, p)
                        parts.append(dict(p))
                        hs.append(_train_hash(p))
                    except NumericalMismatch as exc:
                        # Repeat the actual computation and retain its bytes. An
                        # oracle mismatch is a failed numerical check, never a
                        # STABLE reference and never an arbitrary REFUSED control.
                        parts.append(exc.parts)
                        hs.append(_train_hash(exc.parts))
                        oracle_errors.append(str(exc))
                        continue
                    except Exception as exc:
                        err = _exc_text(None, exc)
                        if args.verbose:
                            traceback.print_exc()
                        break
                    with timer.stage(f"repeat={repeat + 1}/infer-save-reload"):
                        inf, mod, rel, err2 = _probe_fit(p, name)
                    infers.append(inf); models.append(mod); reloads.append(rel)
                    if err2:
                        errs2.append(_clip_error(err2, f"{name}/{f} infer-model"))
                        if args.verbose:
                            traceback.print_exc()
                    # the batch part runs after the infer and model columns so it
                    # cannot change what they hash; its own copy of the held-out rows
                    if args.no_batch:
                        bat, err3 = "n/a:skipped (--no-batch)", None
                    else:
                        with timer.stage(f"repeat={repeat + 1}/batch"):
                            bat, err3 = _probe_batch(p, name, lml, held[f].copy(), args.batch_alone, batch_sabotage)
                    batches.append(bat)
                    if err3:
                        errs3.append(_clip_error(err3, f"{name}/{f} batch"))
                        if args.verbose:
                            print(err3)
                    for part in extra:
                        with timer.stage(f"repeat={repeat + 1}/{part}"):
                            val, errp, notes = _probe_part(part, p, name, lml, held[f].copy(), args.batch_alone,
                                                           extra_sabotage[part])
                        extras[part]["values"].append(val)
                        if errp:
                            extras[part]["errors"].append(_clip_error(errp, f"{name}/{f} {part}"))
                            if args.verbose:
                                print(errp)
                        if extras[part]["notes"] is None:
                            extras[part]["notes"] = notes
                    # the rlpair part last, on the lanes that declare it; a lane
                    # that does not carries no rlpair key at all
                    if name in RLPAIR:
                        if args.no_rlpair:
                            rl, err4, sd = "n/a:skipped (--no-rlpair)", None, []
                        else:
                            with timer.stage(f"repeat={repeat + 1}/rlpair"):
                                rl, err4, sd = _probe_rlpair(p, name, lml, held[f].copy(), rlpair_sabotage)
                        rls.append(rl)
                        rl_sides = rl_sides if rl_sides is not None else sd
                        if err4:
                            errs4.append(_clip_error(err4, f"{name}/{f} rlpair"))
                            if args.verbose:
                                print(err4)
                side_scope.__exit__(None, None, None)
                if err:
                    cell = dict(verdict="REFUSED", error=_clip_error(err, f"{name}/{f} train"),
                                hashes=hs, parts=parts)
                    shown = "REFUSED"
                elif oracle_errors:
                    cell = dict(verdict="DIVERGENT", hashes=hs, parts=parts, oracle_errors=oracle_errors)
                    shown = "DIVERGENT"
                elif len(set(hs)) == 1:
                    cell = dict(verdict="STABLE", hashes=hs, parts=parts)
                    shown = hs[0]
                else:
                    cell = dict(verdict="MOVED", hashes=hs, parts=parts)
                    shown = "MOVED " + hs[0][:8]
                # the two new columns; a REFUSED train column has no fit to probe
                if not err and not oracle_errors:
                    iv = _column_verdict(infers)
                    has_reload = all(r is not None for r in reloads)
                    mv = _column_verdict(models, reloads if has_reload else None, infers)
                    cell.update(infer=infers, infer_verdict=iv, model=models, model_verdict=mv)
                    if any(r is not None for r in reloads):
                        cell["reload"] = reloads
                    if errs2:
                        cell["probe_error"] = errs2[0]
                    bv = _batch_column_verdict(batches)
                    cell.update(batch=batches, batch_verdict=bv)
                    if errs3:
                        cell["batch_error"] = errs3[0]
                    row_infer.append(_shown(iv, infers))
                    row_model.append(_shown(mv, models))
                    row_batch.append("BATCH_MOVED" if bv == "BATCH_MOVED" else _shown(bv, batches))
                    if name in RLPAIR:
                        rv = _rlpair_column_verdict(rls)
                        cell.update(rlpair=rls, rlpair_verdict=rv, rlpair_sides=rl_sides or [])
                        if errs4:
                            cell["rlpair_error"] = errs4[0]
                        row_rl.append("RLPAIR_MOVED" if rv == "RLPAIR_MOVED" else _shown(rv, rls))
                        if rv == "N/A":
                            na.setdefault(f"{name} rlpair", rls[0])
                    if iv == "N/A":
                        na.setdefault(f"{name} infer", infers[0])
                    if mv == "N/A":
                        na.setdefault(f"{name} model", models[0])
                    if bv == "N/A":
                        na.setdefault(f"{name} batch", batches[0])
                    for part in extra:
                        vals = extras[part]["values"]
                        pv = _batch_column_verdict(vals)
                        cell.update({part: vals, f"{part}_verdict": pv})
                        if extras[part]["errors"]:
                            cell[f"{part}_error"] = extras[part]["errors"][0]
                        if extras[part]["notes"]:
                            cell[f"{part}_notes"] = extras[part]["notes"]
                        row_extra.setdefault(part, []).append("BATCH_MOVED" if pv == "BATCH_MOVED" else _shown(pv, vals))
                        if pv == "N/A":
                            na.setdefault(f"{name} {part}", vals[0])
                else:
                    row_infer.append("REFUSED"); row_model.append("REFUSED"); row_batch.append("REFUSED")
                    for part in extra:
                        row_extra.setdefault(part, []).append("REFUSED")
                    if name in RLPAIR:
                        row_rl.append("REFUSED")
                cell["timing"] = timer.result()
                cells[f"{name}/{f}"] = cell
                # the cell's fit (and the model it holds) is done with: drop the last reference this frame keeps and
                # what `_built` recorded, outside the cell's clock (lane verify-speed-2, 2026-11-28)
                p = None
                _end_cell()
                if args.json:
                    checkpoint()
                print(f"# CELL {name}/{f} {cell['verdict']} {cell['timing']['total_seconds']:.3f}s", flush=True)
                row.append(f"{shown:<16}")
            _end_lane()
            print(f"| {name:<{W}} | " + " | ".join(row) + " |", flush=True)
            for label, r in (("infer", row_infer), ("model", row_model), ("batch", row_batch), ("rlpair", row_rl)) + tuple(row_extra.items()):
                if any(not s.startswith("n/a") for s in r):
                    print(f"| {name + ' ' + label:<{W}} | " + " | ".join(f"{s:<16}" for s in r) + " |", flush=True)
    except BaseException:
        if args.json:
            try:
                dump(False)
            except Exception as exc:                # the interruption is the error to raise; say this one too
                print(f"# CHECKPOINT FAILED on interruption: {type(exc).__name__}: {exc}"[:300], flush=True)
        raise

    refused = {k: v["error"] for k, v in cells.items() if v["verdict"] == "REFUSED"}
    moved = [k for k, v in cells.items() if v["verdict"] in ("MOVED", "DIVERGENT")]
    moved2 = [k for k, v in cells.items()
              if v.get("infer_verdict") == "MOVED" or v.get("model_verdict") in ("MOVED", "RELOAD-MOVED")]
    refused2 = {k: v["probe_error"] for k, v in cells.items() if v.get("probe_error")}
    moved3 = [k for k, v in cells.items() if v.get("batch_verdict") == "MOVED"]
    batch_moved = [k for k, v in cells.items() if v.get("batch_verdict") == "BATCH_MOVED"]
    refused3 = {k: v["batch_error"] for k, v in cells.items() if v.get("batch_error")}
    moved4 = [k for k, v in cells.items() if v.get("rlpair_verdict") == "MOVED"]
    rl_moved = [k for k, v in cells.items() if v.get("rlpair_verdict") == "RLPAIR_MOVED"]
    refused4 = {k: v["rlpair_error"] for k, v in cells.items() if v.get("rlpair_error")}
    print()
    print(f"cells={len(cells)} stable={len(cells)-len(refused)-len(moved)} "
          f"moved={len(moved)} refused={len(refused)}")
    for col in ("infer", "model", "batch", "rlpair") + tuple(extra):
        vs = [v.get(f"{col}_verdict") for v in cells.values() if v.get(f"{col}_verdict")]
        if col == "rlpair" and not vs:
            continue
        print(f"{col}: " + " ".join(f"{k.lower()}={vs.count(k)}" for k in
                                    ("STABLE", "MOVED", "RELOAD-MOVED", "BATCH_MOVED", "RLPAIR_MOVED", "REFUSED", "N/A")
                                    if vs.count(k)))
    if na:
        print("n/a: " + ", ".join(f"{k} {v}" for k, v in sorted(na.items())))
    for k in moved:
        print(f"MOVED   {k}: {cells[k]['hashes']}")
    for k in moved2:
        c = cells[k]
        print(f"MOVED   {k}: infer={c['infer_verdict']} {c['infer']} model={c['model_verdict']} {c['model']}"
              + (f" reload={c['reload']}" if c.get("reload") else ""))
    for k, e in refused.items():
        print(f"REFUSED {k}: {e}")
    for k, e in refused2.items():
        print(f"REFUSED {k}: {e}")
    for k in moved3:
        print(f"MOVED   {k}: batch={cells[k]['batch']}")
    # BATCH_MOVED is a defect under IDENTICAL only: FAST promises no bits, so
    # it is RECORDED there
    batch_fails = bool(batch_moved) and mode == "identical"
    for k in batch_moved:
        first = next(b for b in cells[k]["batch"] if b.startswith("BATCH_MOVED"))
        print(f"{'BATCH_MOVED' if batch_fails else 'BATCH_MOVED (' + mode + ', recorded, not a failure)'} {k}: {first}")
    for k, e in refused3.items():
        print(f"REFUSED {k}: {e}")
    extra_fail = False
    for part in extra:
        for k, c in cells.items():
            pv = c.get(f"{part}_verdict")
            if pv == "MOVED":
                print(f"MOVED   {k}: {part}={c[part]}")
                extra_fail = True
            elif pv == "BATCH_MOVED":
                first = next(b for b in c[part] if b and b.startswith("BATCH_MOVED"))
                fails = mode == "identical"
                extra_fail = extra_fail or fails
                print(f"{'BATCH_MOVED' if fails else 'BATCH_MOVED (' + mode + ', recorded, not a failure)'} "
                      f"{k} {part}: {first}")
            if c.get(f"{part}_error"):
                print(f"REFUSED {k} {part}: {c[f'{part}_error']}")
            for note in c.get(f"{part}_notes") or []:
                if "REPORTED" in note:
                    print(f"REPORTED {k} {part}: {note}")
    for k in moved4:
        print(f"MOVED   {k}: rlpair={cells[k]['rlpair']}")
    # RLPAIR_MOVED is a defect under IDENTICAL only, as BATCH_MOVED is
    rl_fails = bool(rl_moved) and mode == "identical"
    for k in rl_moved:
        first = next(b for b in cells[k]["rlpair"] if b.startswith("RLPAIR_MOVED"))
        print(f"{'RLPAIR_MOVED' if rl_fails else 'RLPAIR_MOVED (' + mode + ', recorded, not a failure)'} {k}: {first}")
    for k, e in refused4.items():
        print(f"REFUSED {k}: {e}")
    if args.json:
        dump(True)
        print(f"wrote {args.json}")
        sidecar = write_error_sidecar(args.json)
        if sidecar:
            print(f"wrote {sidecar} ({len(_FULL_ERRORS)} refusal(s), untruncated)")
    elif _FULL_ERRORS:
        # No JSON to sit beside: the whole point is that nothing is thrown
        # away, so the full text goes to the log the run is read from.
        print()
        print(f"# FULL REFUSAL TEXT ({len(_FULL_ERRORS)}); pass --json to have it written beside the record")
        for key in sorted(_FULL_ERRORS):
            print(f"===== {key} =====")
            print(_FULL_ERRORS[key])
    refused_any = refused or refused2 or refused3 or refused4 or any(
        c.get(f"{part}_error") for c in cells.values() for part in extra)
    return 1 if (moved or moved2 or moved3 or batch_fails or moved4 or rl_fails or extra_fail
                 or (getattr(args, "fail_on_refused", False) and refused_any)) else 0


def _diff_column(cols, k, col):
    """One row of the second table: the per-column shown values and the
    verdict for `col` (infer, model or batch) of cell `k`. A column that
    lacks the key is `(no column)` and is never compared: a JSON written
    before the batch part (2026-09-14) has no `batch_verdict`, so its batch
    cells read NOT-COMPARED, or are counted as not compared when no JSON
    carries them, never DIVERGENT. A BATCH_MOVED from an IDENTICAL column is
    BATCH_MOVED (a failure); from a FAST column only, it is
    BATCH_MOVED-RECORDED (reported, not a failure)."""
    shown, hashes, missing, na, identical_bm = [], [], False, False, False
    for _, j in cols:
        c = j["cells"].get(k)
        if c is None:
            shown.append("(not run)"); continue
        if c.get("verdict") == "REFUSED":
            shown.append("REFUSED"); continue
        if c.get("verdict") == "DIVERGENT":
            shown.append("DIVERGENT"); hashes.append("DIVERGENT"); continue
        if f"{col}_verdict" not in c:
            shown.append("(no column)"); missing = True; continue
        v = c[f"{col}_verdict"]
        if v == "N/A":
            shown.append(c[col][0]); na = True; continue
        if v in ("MOVED", "RELOAD-MOVED", "REFUSED", "BATCH_MOVED", "RLPAIR_MOVED"):
            shown.append(v); hashes.append(v)
            identical_bm = identical_bm or (v in ("BATCH_MOVED", "RLPAIR_MOVED") and j.get("mode") == "identical")
            continue
        shown.append(c[col][0]); hashes.append(c[col][0])
    real = [h for h in hashes if h not in ("DIVERGENT", "MOVED", "RELOAD-MOVED", "REFUSED", "BATCH_MOVED", "RLPAIR_MOVED")]
    if "DIVERGENT" in hashes:
        verdict = "DIVERGENT"
    elif "RELOAD-MOVED" in hashes:
        verdict = "RELOAD-MOVED"
    elif "MOVED" in hashes:
        verdict = "MOVED"
    elif "BATCH_MOVED" in hashes:
        verdict = "BATCH_MOVED" if identical_bm else "BATCH_MOVED-RECORDED"
    elif "RLPAIR_MOVED" in hashes:
        verdict = "RLPAIR_MOVED" if identical_bm else "RLPAIR_MOVED-RECORDED"
    elif len(real) >= 2:
        verdict = f"IDENTICAL x{len(real)}" if len(set(real)) == 1 else "DIVERGENT"
    elif missing:
        verdict = "NOT-COMPARED"
    elif len(real) == 1:
        verdict = "ONE-COLUMN"
    elif na:
        verdict = "N/A"
    else:
        verdict = "REFUSED"
    return verdict, shown


def _real_count(verdict):
    """How many real hashes a diff verdict rests on: `IDENTICAL xK` is K,
    ONE-COLUMN is 1, REFUSED is 0; DIVERGENT, MOVED, RELOAD-MOVED and
    BATCH_MOVED already fail on their own and are not counted here; N/A,
    NOT-COMPARED and BATCH_MOVED-RECORDED are None (no requirement applies,
    as for a FAST column's infer and model cells)."""
    if verdict.startswith("IDENTICAL x"):
        return int(verdict.split("x", 1)[1])
    if verdict == "ONE-COLUMN":
        return 1
    if verdict == "REFUSED":
        return 0
    return None


#: the per-column verdicts that are already a failure on their own; a cell
#: carrying one is never OWED
_OWED_BLOCKING = ("DIVERGENT", "MOVED", "RELOAD-MOVED", "REFUSED", "BATCH_MOVED", "RLPAIR_MOVED")


def _owed_status(cols, key, col):
    """Whether a cell part that rests on fewer real hashes than
    --require-columns demands is OWED rather than short (2026-09-15,
    lane/cpu-gate-owed-cells). GPU records are taken only at PyPI releases,
    so a CPU lane can carry a cell part no committed GPU record hashes yet.
    DERIVED, never hand-listed: the part is OWED only when
      - every CPU column (a JSON with `host`) hashes it STABLE (one repeat is
        enough since 2026-10-10), and at least one CPU column is given;
      - every other column either hashes it or has NO hash for it: the cell
        is absent (a lane not in that record), the part key is absent, or
        the part is n/a;
      - no column REFUSED the cell or the part and none reads MOVED,
        RELOAD-MOVED, BATCH_MOVED or RLPAIR_MOVED.
    Agreement among the columns that do hash it is the caller's verdict:
    DIVERGENT is never short and never OWED. Returns (missing column names,
    "") when OWED, else ([], the reason it is not)."""
    missing, cpu_seen = [], False
    for name, j in cols:
        c = j["cells"].get(key)
        is_cpu = bool(j.get("host"))
        if c is None:
            if is_cpu:
                return [], f"CPU column {name} has no cell"
            missing.append(name); continue
        if c.get("verdict") == "REFUSED":
            return [], f"column {name} REFUSED the cell"
        if col == "train":
            v, values = c.get("verdict"), c.get("hashes") or []
        elif f"{col}_verdict" not in c:
            if is_cpu:
                return [], f"CPU column {name} carries no {col} part"
            missing.append(name); continue
        else:
            v, values = c[f"{col}_verdict"], c.get(col) or []
        if v in _OWED_BLOCKING:
            return [], f"column {name} reads {v}"
        if v == "N/A":
            if is_cpu:
                return [], f"CPU column {name} reads N/A"
            missing.append(name); continue
        if is_cpu:
            cpu_seen = True
            # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix,
            # never a reason to rerun. One STABLE sample is a value.
            if v != "STABLE" or len(values) < 1 or len(set(values)) != 1:
                return [], f"CPU column {name} is not STABLE ({v}, {len(values)} repeat(s))"
    if not cpu_seen:
        return [], "no CPU column hashes it"
    if not missing:
        return [], "no column lacks a hash"
    return missing, ""


def diff(paths, require_columns=0, require_lanes=None, owed_json=None):
    cols = []
    for p in paths:
        with open(p) as fh:
            j = json.load(fh)
        cols.append((j.get("vendor") or os.path.basename(p), j))
    for name, j in cols:
        stale = stale_revision_lanes(j)
        dropped = [k for k in j["cells"] if k.split("/")[0] in stale]
        if dropped:
            for k in dropped:
                del j["cells"][k]
            print(f"NOTE: column {name} hashed {', '.join(stale)} at an older lane revision "
                  f"(LANE_REVISIONS); its {len(dropped)} cell(s) there are not compared and read as absent")
    # ------------------------------------------------------------------
    # A DIFF THAT CANNOT FAIL IS NOT A PASS (2026-09-20).
    #
    # MEASURED on pod 70i7hnr5avagda: a two-device par leg whose one-device
    # column timed out at 13 cells and whose two-device column timed out at 1,
    # both `complete:false`. `--diff` compared them, found no cell where both
    # sides carried a usable value AND disagreed, printed "no DIVERGENT or
    # MOVED cell in the one-vs-two diff", and EXITED 0. The leg's own gate
    # file recorded that as a pass. Only `admit()`, asked separately afterwards
    # because a rule forced it, refused both halves for "incomplete
    # identity_break checkpoint". A leg that did not print `admit()` would have
    # committed that as a clean two-device column.
    #
    # THE REFUSAL BELONGS HERE AND NOT IN THE CALLER. `--require-columns`
    # exists for adjacent reasons and 36 of 37 `--diff` call sites in leg
    # scripts omit it. A safety property that every caller must opt into is one
    # the next leg script will forget, which is how this arrived.
    #
    # This is the same shape as the solo-re-run selector that matched
    # DIVERGENT|MOVED and silently dropped ONE-COLUMN: the check passed because
    # it never ran.
    for (name, j), p in zip(cols, paths):
        if j.get("complete") is False:
            raise SystemExit(
                f"REFUSING TO DIFF: column {name} ({p}) is an INCOMPLETE checkpoint "
                f"(complete:false) carrying {len(j['cells'])} cell(s). A truncated column "
                f"credits nothing, and comparing one reports agreement over the cells it "
                f"never reached. Re-run the column, or pass the pair to `admit()` and read "
                f"its verdict instead of this one.")

    keys = sorted(set(k for _, j in cols for k in j["cells"]))
    # AND THE TWO SIDES MUST ACTUALLY MEET. Absence is not agreement: a key
    # only one column carries is reported ONE-COLUMN and is not a disagreement,
    # so a pair with little or no overlap can read clean while having compared
    # almost nothing. Refuse on an empty intersection, and on one so small that
    # "they agree" is a statement about the cells that are missing.
    #
    # ONLY FOR A BARE TWO-COLUMN PAIR, and the exception is not a loophole.
    # `--require-columns` (with `--owed-json`) is the mode built to compare
    # columns that DO carry different cell sets: a cell short of the required
    # count is reported OWED, by name, with the columns that lack it. Its own
    # test diffs apple=2, nvidia=2, amd=1, cpu=2 on purpose, and this rule
    # refused it -- caught by tools/test_cpu_identity_gate.py before it
    # shipped. That mode already says out loud what is missing, so the silent
    # pass this rule exists to stop cannot happen there. A diff of three or
    # more columns is the same situation: their common intersection is
    # naturally small and the per-cell verdicts carry the detail.
    if len(cols) == 2 and not require_columns:
        sets = [set(j["cells"]) for _, j in cols]
        shared = set.intersection(*sets)
        widest = max(len(s) for s in sets)
        floor = max(2, (widest + 3) // 4)          # a quarter of the widest, at least 2
        if not shared or len(shared) < floor:
            counts = ", ".join(f"{n}={len(s)}" for (n, _), s in zip(cols, sets))
            raise SystemExit(
                f"REFUSING TO DIFF: the columns share {len(shared)} comparable cell(s) "
                f"(cells per column: {counts}; widest {widest}, minimum overlap {floor}). "
                f"A cell only one side carries reads ONE-COLUMN and is not a disagreement, "
                f"so a verdict over this pair would be a statement about what is missing "
                f"rather than about the arithmetic.")
    if require_lanes:
        # --lanes SCOPES the diff (2026-09-14 night): the verdicts, the
        # summaries and the exit status are over the named lanes only. Until
        # then it scoped only --require-columns, so a DIVERGENT cell on a lane
        # a CPU column does not cover failed the CPU gate's covered-lanes diff.
        outside = len(set(k.split("/")[0] for k in keys) - set(require_lanes))
        keys = [k for k in keys if k.split("/")[0] in set(require_lanes)]
        print(f"NOTE: --lanes scopes this diff to {len(set(require_lanes))} lane(s); {outside} other lane(s) the JSONs carry are not compared")
    # A LANE NAMED BY --lanes THAT NO JSON CARRIES IS A GAP, WITH OR WITHOUT
    # --require-columns (2026-09-20). This check used to live inside
    # `if require_columns:`, which made `--lanes` on its own FULLY INERT: it
    # narrowed the table and then could not report that the narrowing left
    # nothing. `--lanes a-lane-nobody-hashed` printed a scoped diff of zero
    # rows and exited 0.
    lane_gaps = sorted(set(require_lanes or ()) - set(k.split("/")[0] for k in keys))
    names = [c for c, _ in cols]
    if require_columns and require_columns > len(cols):
        print(f"REQUIRE FAIL: --require-columns {require_columns} with {len(cols)} JSONs given")
    required = set(require_lanes) if require_lanes else (set(k.split("/")[0] for k in keys) if require_columns else set())
    short, owed = [], []
    if owed_json and not require_columns:
        raise SystemExit("REFUSING: --owed-json needs --require-columns (OWED is a cell short of that count)")

    def require(key, col, verdict):
        """Records a short cell part and returns the verdict to count and
        print: `OWED xK` for a part --owed-json admits (K real hashes, all
        equal), else the verdict unchanged."""
        if not require_columns or key.split("/")[0] not in required:
            return verdict
        n = _real_count(verdict)
        if n is not None and n < require_columns:
            why = ""
            if owed_json and n > 0:
                missing_cols, why = _owed_status(cols, key, col)
                if missing_cols:
                    lane_name, fixture = key.split("/", 1)
                    owed.append(dict(lane=lane_name, fixture=fixture, part=col, missing=missing_cols,
                                     present=[nm for nm, _ in cols if nm not in missing_cols], real_hashes=n))
                    return f"OWED x{n}"
            short.append((key, col, verdict, n, why))
        return verdict

    fixture_ns = set(((j.get("package") or {}).get("fixture_n", 20000), bool((j.get("package") or {}).get("wide")))
                     for _, j in cols)
    if len(fixture_ns) > 1:
        raise SystemExit(f"REFUSING TO DIFF: the columns hash different fixture sizes {sorted(fixture_ns)} "
                         f"({FIXTURE_N_ENV}, {WIDE_ENV}); their cells are different questions")
    for n_, (_, j) in zip(names, cols):
        if j.get("host"):
            h = j["host"]
            print(f"NOTE: column {n_} is a CPU column: cpu_model={h.get('cpu_model')!r} "
                  f"column={h.get('column')} families={sorted(h.get('families', {}))} commit={j.get('commit')}")
    for n, (_, j) in zip(names, cols):
        if j.get("batch_sabotage"):
            print(f"NOTE: column {n} ran with {BATCH_SABOTAGE_ENV} ON; its batch cells are a sabotage "
                  "run and must read BATCH_MOVED, they are not evidence")
        for part in EXTRA_PARTS:
            if j.get(f"{part}_sabotage"):
                print(f"NOTE: column {n} ran the {part} part with sabotage {j[f'{part}_sabotage']!r}; "
                      "its cells are not evidence")
        if j.get("rlpair_sabotage"):
            print(f"NOTE: column {n} ran with {RLPAIR_SABOTAGE_ENV} ON; its rlpair cells are a sabotage "
                  "run and must read RLPAIR_MOVED, they are not evidence")
    protocols = set(json.dumps(j.get("batch_protocol"), sort_keys=True) for _, j in cols if j.get("batch_protocol"))
    if len(protocols) > 1:
        print(f"NOTE: the columns ran different batch protocols {sorted(protocols)}; the batch hash is "
              "the whole-batch output and compares, but the verdicts rest on different row counts")
    rlp = set(json.dumps({k: v for k, v in j["rlpair_protocol"].items() if k != "enabled"}, sort_keys=True)
              for _, j in cols if j.get("rlpair_protocol"))
    if len(rlp) > 1:
        print(f"NOTE: the columns ran different rlpair protocols {sorted(rlp)}; the rlpair hash covers the "
              "decoded tokens, so a protocol difference reads DIVERGENT for that reason and no other")
    for n, (_, j) in zip(names, cols):
        if not j.get("complete", True):
            print(f"NOTE: column {n} is INCOMPLETE (the run was killed); lanes after the last one written are absent, not clean")
        # INCOMPLETE AND PARTIAL ARE DIFFERENT FAULTS (2026-09-20). The line
        # above says the run stopped early; this one says the run never asked
        # for those parts at all, which no count of cells can show.
        if j.get("partial_column"):
            print(f"NOTE: column {n} is a PARTIAL COLUMN: it left out "
                  f"{', '.join(j.get('parts_omitted') or ['(unnamed)'])}. Those parts are absent because "
                  "they were not run, not because they agree; it is refused as a record")
        if j.get("skipped"):
            print(f"NOTE: column {n} SKIPPED {j['skipped']} on request")
    # Refuse to blame the library for a fixture the vendors did not share.
    fx = [j.get("fixtures") for _, j in cols]
    if all(fx):
        for f in sorted(set(k for x in fx for k in x)):
            vals = [json.dumps(x.get(f), sort_keys=True) for x in fx]
            if len(set(vals)) != 1:
                print(f"FIXTURE MISMATCH on {f!r}: the columns were not handed the same bytes; "
                      f"cells on it are the fixture's divergence, not the library's")
                for n, x in zip(names, fx):
                    print(f"    {n}: {x.get(f)}")
    else:
        print("NOTE: a column carries no fixture hashes (older harness); fixture equality unchecked")
    hx = [j.get("heldout") for _, j in cols]
    if all(hx):
        for f in sorted(set(k for x in hx for k in x)):
            vals = [json.dumps(x.get(f), sort_keys=True) for x in hx]
            if len(set(vals)) != 1:
                print(f"HELD-OUT MISMATCH on {f!r}: the columns were not handed the same held-out bytes; "
                      f"infer and model cells on it are the fixture's divergence, not the library's")
                for n, x in zip(names, hx):
                    print(f"    {n}: {x.get(f)}")
    elif any(hx):
        print("NOTE: a column carries no held-out hashes (it predates the infer/model columns); "
              "its infer and model cells read NOT-COMPARED")
    print(f"| {'lane/fixture':<28} | {'verdict':<10} | " + " | ".join(f"{n:<16}" for n in names) + " |")
    print(f"|{'-'*30}|{'-'*12}|" + "|".join("-" * 18 for _ in names) + "|")
    bad, counts = 0, {}
    for k in keys:
        vals, shown, na_seen = [], [], False
        for _, j in cols:
            c = j["cells"].get(k)
            if c is None:
                shown.append("(not run)"); continue
            if c["verdict"] == "REFUSED":
                shown.append("REFUSED"); continue
            if c["verdict"] == "N/A":
                # a by-design CPU refusal (CPU_BY_DESIGN_NA): no hash to compare
                shown.append("N/A"); na_seen = True; continue
            if c["verdict"] in ("MOVED", "DIVERGENT"):
                shown.append(c["verdict"]); vals.append(c["verdict"]); continue
            shown.append(c["hashes"][0]); vals.append(c["hashes"][0])
        ran = [v for v in vals]
        if "DIVERGENT" in ran:
            verdict = "DIVERGENT"
        elif "MOVED" in ran:
            verdict = "MOVED"
        elif len(ran) < 2:
            verdict = "ONE-COLUMN" if len(ran) == 1 else ("N/A" if na_seen else "REFUSED")
        elif len(set(ran)) == 1:
            verdict = f"IDENTICAL x{len(ran)}"
        else:
            verdict = "DIVERGENT"
        if verdict in ("MOVED", "DIVERGENT"):
            bad += 1
        if verdict == "DIVERGENT":
            # localise: which named part disagrees
            per = {}
            for n, (_, j) in zip(names, cols):
                c = j["cells"].get(k)
                if c and c.get("parts"):
                    for pk, pv in c["parts"][0].items():
                        per.setdefault(pk, []).append(pv)
            diverging = [pk for pk, pv in per.items() if len(set(pv)) > 1]
            agreeing = [pk for pk, pv in per.items() if len(set(pv)) == 1]
            if per:
                shown[0] = f"parts differ: {','.join(diverging) or '?'}; agree: {','.join(agreeing) or '-'}"
        verdict = require(k, "train", verdict)
        counts[verdict.split(" ")[0]] = counts.get(verdict.split(" ")[0], 0) + 1
        print(f"| {k:<28} | {verdict:<10} | " + " | ".join(f"{s:<16}" for s in shown) + " |")
    print()
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    # THE SECOND TABLE: infer (held-out rows), model (saved bytes) and batch
    # (whole batch vs rows alone, a split and prefixes), cell by cell,
    # printed where at least one column carries the key. Cells no column
    # carries are counted as not compared, never as divergent.
    # Two summary lines, `summary (infer/model):` exactly as it read before
    # the batch part (the CPU gate greps it) and `summary (batch):` beside it;
    # until 2026-09-14 evening the batch branch merged the two into one
    # `summary (infer/model/batch):` line, which no committed gate grep matches.
    rows = []
    # the opt-in parts (2026-09-15) are their own groups and print only where
    # a column carries them, so a diff of records that never asked reads as
    # it always did
    # A THIRD LINE, `summary (rlpair):` (2026-09-15), over the lanes that
    # declare the rlpair part (RLPAIR) or whose cells carry it; the other
    # lanes have no rlpair question and are not counted at all.
    extra_cols = tuple(part for part in EXTRA_PARTS
                       if any(f"{part}_verdict" in c for _, j in cols for c in j["cells"].values()))
    uncarried = {"infer/model": 0, "batch": 0, "rlpair": 0, **{part: 0 for part in extra_cols}}
    counts2 = {"infer/model": {}, "batch": {}, "rlpair": {}, **{part: {} for part in extra_cols}}
    for k in keys:
        for col in ("infer", "model", "batch", "rlpair") + extra_cols:
            group = col if col in extra_cols or col in ("batch", "rlpair") else "infer/model"
            carried = any(f"{col}_verdict" in (j["cells"].get(k) or {}) for _, j in cols)
            if not carried:
                if col != "rlpair" or k.split("/")[0] in RLPAIR:
                    uncarried[group] += 1
                continue
            verdict, shown = _diff_column(cols, k, col)
            if verdict in ("MOVED", "DIVERGENT", "RELOAD-MOVED", "BATCH_MOVED", "RLPAIR_MOVED"):
                bad += 1
            verdict = require(k, col, verdict)
            c2 = counts2[group]
            c2[verdict.split(" ")[0]] = c2.get(verdict.split(" ")[0], 0) + 1
            rows.append((k, col, verdict, shown))
    print()
    if rows:
        print(f"| {'lane/fixture':<28} | {'column':<6} | {'verdict':<12} | " + " | ".join(f"{n:<16}" for n in names) + " |")
        print(f"|{'-'*30}|{'-'*8}|{'-'*14}|" + "|".join("-" * 18 for _ in names) + "|")
        for k, col, verdict, shown in rows:
            print(f"| {k:<28} | {col:<6} | {verdict:<12} | " + " | ".join(f"{s:<16}" for s in shown) + " |")
        print()
    for group in ("infer/model", "batch", "rlpair") + extra_cols:
        c2 = counts2[group]
        if uncarried[group]:
            c2["NOT-COMPARED"] = c2.get("NOT-COMPARED", 0) + uncarried[group]
            print(f"{group}: {uncarried[group]} column cells not compared (no JSON here carries them; "
                  f"they predate the {'columns' if group == 'infer/model' else group + ' part'})")
        print(f"summary ({group}): " + ", ".join(f"{k}={v}" for k, v in sorted(c2.items())))
    if require_columns:
        if require_columns > len(cols):
            bad += 1
        for key, col, verdict, n, why in short:
            print(f"REQUIRE FAIL {key} {col}: {verdict} rests on {n} real hash(es), "
                  f"--require-columns {require_columns} demands that many; a column that "
                  "should cover this lane is refusing, which is not a pass"
                  + (f" (not OWED: {why})" if why else ""))
        bad += len(short)
        # The lane list is printed when `--lanes` named it, because then it IS
        # the scope the caller asked for; otherwise it is every lane the JSONs
        # carry and a count says the same thing in one line.
        scope = sorted(required) if require_lanes else f"{len(required)} lane(s)"
        print(f"require-columns {require_columns} over {scope}: "
              f"{'OK' if not short and not lane_gaps else str(len(short) + len(lane_gaps)) + ' short'}"
              + (f" ({len(owed)} OWED)" if owed_json else ""))
    for lane_name in lane_gaps:
        print(f"REQUIRE FAIL {lane_name}: no JSON carries a cell for this lane")
    bad += len(lane_gaps)
    if owed_json:
        for o in owed:
            print(f"OWED {o['lane']}/{o['fixture']} {o['part']}: no hash in {','.join(o['missing'])}; "
                  f"rests on {o['real_hashes']} ({','.join(o['present'])})")
        with open(owed_json, "w") as fh:
            json.dump(dict(columns=names, require_columns=require_columns,
                           lanes=sorted(required), owed=owed), fh, indent=1)
        print(f"summary (owed): OWED={len(owed)}; the next release record owes exactly these cell parts; "
              f"wrote {owed_json}")
    return 1 if bad else 0


#: the keys every part of one column must agree on before --merge joins them
#: `parts_omitted` is here (2026-09-20) because two parts that collected
#: DIFFERENT parts are not two parts of one column, and joining them would
#: hand `admit()` a record whose `partial_column` flag described only the
#: first part read.
MERGE_SAME = ("vendor", "side", "commit", "mode", "repeats", "heldout_seed", "fixtures", "heldout",
              "batch_protocol", "batch_sabotage", "rlpair_protocol", "rlpair_sabotage",
              "par_driver_sabotage", "lane_revisions", "batch_revisions",
              "parts_omitted") + tuple(
    f"{part}_{k}" for part in EXTRA_PARTS for k in ("protocol", "sabotage"))


def _build_digests(j):
    """The binding bytes one column part ran: every loaded GPU binding
    (`package.bindings`) and, on a CPU column, every host binding file
    (`host.families[*].sha256`, recorded since 2026-09-15). Sorted
    (module, sha256) pairs; empty when the part recorded neither."""
    dig = [(b["module"], b["sha256"]) for b in (j.get("package") or {}).get("bindings", [])]
    dig += [("host:" + name, fam["sha256"]) for name, fam in ((j.get("host") or {}).get("families") or {}).items()
            if fam.get("sha256")]
    return sorted(dig)


def _host_without_digests(j):
    """A CPU part's `host` object with the per-binding bytes removed, so two
    parts of one machine compare equal on everything but the build."""
    host = j.get("host")
    if not host:
        return host
    host = dict(host)
    host["families"] = {name: {k: v for k, v in fam.items() if k not in ("sha256", "size")}
                        for name, fam in (host.get("families") or {}).items()}
    return host


def merge(paths, out, allow_separate_builds=False):
    """ONE column from the parts a leg split across processes (two
    one-device processes on a two-GPU box, 2026-09-14 night). Refuses parts
    that are not the same column: any MERGE_SAME key differing, a
    different `package.par_devices`, or different binding digests (the
    parts must have loaded the SAME build, byte for byte), a sabotage part,
    and a cell two parts both carry with different contents. The merged
    JSON orders cells by LANES and FIXTURES, is `complete` only if every
    part is, and lists its parts under `merged_from`."""
    parts = []
    for p in paths:
        with open(p) as fh:
            parts.append((p, json.load(fh)))
    first = parts[0][1]
    for p, j in parts:
        for k in MERGE_SAME:
            if json.dumps(j.get(k), sort_keys=True) != json.dumps(first.get(k), sort_keys=True):
                raise SystemExit(f"REFUSING --merge: {p} differs from {parts[0][0]} on {k!r}")
        if j.get("batch_sabotage") or any(j.get(f"{part}_sabotage") for part in EXTRA_PARTS):
            raise SystemExit(f"REFUSING --merge: {p} is a batch sabotage run")
        if j.get("rlpair_sabotage"):
            raise SystemExit(f"REFUSING --merge: {p} is an rlpair sabotage run")
        if j.get("par_driver_sabotage"):
            raise SystemExit(f"REFUSING --merge: {p} is a par-driver sabotage run")
        pk, fk = j.get("package") or {}, first.get("package") or {}
        if pk.get("par_devices") != fk.get("par_devices"):
            raise SystemExit(f"REFUSING --merge: {p} ran par_devices={pk.get('par_devices')!r}, "
                             f"{parts[0][0]} ran {fk.get('par_devices')!r}")
        if json.dumps(_host_without_digests(j), sort_keys=True) != json.dumps(_host_without_digests(first), sort_keys=True):
            raise SystemExit(f"REFUSING --merge: {p} differs from {parts[0][0]} on 'host' (the machine, "
                             "the host bindings built or what they read back)")
        dig = _build_digests(j)
        same_build = dig and dig == _build_digests(first)
        if not same_build and not (allow_separate_builds and dig):
            raise SystemExit(f"REFUSING --merge: {p} loaded different (or unrecorded) binding bytes than "
                             f"{parts[0][0]}; the parts of one column must run one build")
    cells = {}
    for p, j in parts:
        for k, c in j["cells"].items():
            if k in cells and {a: b for a, b in cells[k].items() if a != "timing"} != {
                    a: b for a, b in c.items() if a != "timing"}:
                raise SystemExit(f"REFUSING --merge: cell {k} is in two parts with different contents")
            cells[k] = c
    lane_rank = {n: i for i, n in enumerate(LANES)}
    fx_rank = {f: i for i, f in enumerate(FIXTURES)}
    order = sorted(cells, key=lambda k: (lane_rank.get(k.split("/")[0], len(lane_rank)), k.split("/")[0],
                                         fx_rank.get(k.split("/", 1)[1], len(fx_rank))))
    record = {k: first[k] for k in first if k != "cells"}
    record["cells"] = {k: cells[k] for k in order}
    record["complete"] = all(j.get("complete", False) for _, j in parts)
    # A part whose leg hit its lease is `complete: false` with its finished
    # lanes on disk; a later part that ran exactly the missing lanes makes
    # the column whole. Complete by coverage means every lane of this
    # harness has a cell on every fixture the parts were handed.
    covered = all(f"{n}/{f}" in cells for n in LANES for f in (first.get("fixtures") or {}))
    record["complete_by_coverage"] = bool(covered and first.get("fixtures"))
    record["complete"] = record["complete"] or record["complete_by_coverage"]
    record["skipped"] = sorted(set(s for _, j in parts for s in j.get("skipped", [])))
    record["merged_from"] = [dict(file=os.path.basename(p), cells=len(j["cells"]), complete=j.get("complete"),
                                  platform=j.get("platform"), bindings=(j.get("package") or {}).get("bindings"),
                                  timing_env=j.get("timing_env"))
                             for p, j in parts]
    # Shards ran side by side: the merged record states how many, beside the
    # first part's environment (timing record only).
    if any(j.get("timing_env") for _, j in parts):
        record["timing_env_parts"] = len(parts)
    run = merged_run_block([j.get("run") for _, j in parts], record["cells"])
    if run is not None:
        record["run"] = run
    record["merged_separate_builds"] = len(set(json.dumps(_build_digests(j)) for _, j in parts)) > 1
    # A MERGE NEVER LAUNDERS A PARTIAL PART INTO A WHOLE COLUMN (2026-09-20).
    # MERGE_SAME already refuses parts whose `parts_omitted` differ, so this
    # only restates it where the record is written; if every part left the
    # same parts out, so does their join.
    if any(j.get("partial_column") for _, j in parts):
        record["partial_column"] = True
    with open(out, "w") as fh:
        json.dump(record, fh, indent=1)
    print(f"merged {len(parts)} parts, {len(cells)} cells, complete={record['complete']} -> {out}")
    return 0


def _strip_driver_args(argv):
    """Remove arguments owned by the process supervisor from a child argv."""
    out, i = [], 0
    valued = {"--jobs", "--json", "--lanes", "--side", "--cpu-json", "--cpu-vendor"}
    while i < len(argv):
        arg = argv[i]
        if arg in valued:
            i += 2
            continue
        if any(arg.startswith(name + "=") for name in valued):
            i += 1
            continue
        out.append(arg)
        i += 1
    return out


def _job_shards(lanes, count):
    """Contiguous, ordered lane shards; no estimator can cross a process."""
    count = min(count, len(lanes))
    return [lanes[len(lanes) * i // count:len(lanes) * (i + 1) // count]
            for i in range(count)]


def _allocated_cores(cgroup_root="/sys/fs/cgroup"):
    """The cores this process may run on: its CPU affinity, bounded by a
    cgroup v2 `cpu.max` (or v1 cfs) quota when one is set. Stdlib only (the
    harness ships in the wheel)."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    quota = None
    try:
        text = Path(cgroup_root, "cpu.max").read_text().split()
        if text and text[0] != "max":
            quota = int(text[0]) / int(text[1])
    except (OSError, ValueError, IndexError):
        try:
            q = int(Path(cgroup_root, "cpu", "cpu.cfs_quota_us").read_text())
            period = int(Path(cgroup_root, "cpu", "cpu.cfs_period_us").read_text())
            if q > 0 and period > 0:
                quota = q / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        cores = min(cores, max(1, int(-(-quota // 1))))
    return max(1, cores)


def run_jobs(args, argv=None):
    """Run CPU-side lane shards in isolated processes and merge their records.

    This deliberately does not share fitted estimators, fixtures, Python
    modules, or native runtimes between workers. Every child records the CPU
    side (`--side cpu`, device="cpu" on every public call), on a CPU-only
    install or a GPU one: concurrent jobs on one accelerator would invalidate
    the evidence, so no child records a GPU side.
    Part JSONs are durable checkpoints and are merged only after every child
    exits, in deterministic shard order.
    """
    if not args.json:
        raise SystemExit("REFUSING: --jobs > 1 requires --json for durable shard checkpoints")
    if getattr(args, "side", None) not in (None, "cpu"):
        raise SystemExit("REFUSING: --jobs > 1 records the CPU side only; a GPU side runs in one process")
    # THE ALLOCATION, NOT A FIXED CAP (AGENTS.md part 1, 100 percent of rented
    # CPU; 2026-11-24 replaced min(8, cpu_count)): at most one shard per core
    # of this process's allocation (affinity and cgroup cpu.max).
    cap = _allocated_cores()
    if args.jobs > cap:
        raise SystemExit(f"REFUSING: --jobs {args.jobs} exceeds this allocation's {cap} cores")
    requested = [n for n in args.lanes.split(",") if n]
    unknown = [n for n in requested if n not in LANES]
    if unknown:
        raise SystemExit(f"REFUSING: --lanes names no lane: {unknown}; lanes are {sorted(LANES)}")
    lanes = requested or [n for n in LANES if not n.startswith(RECORD_EXCLUDED_PREFIXES)]
    skip = set(filter(None, args.skip.split(",")))
    lanes = [n for n in lanes if n not in skip]
    if not lanes:
        raise SystemExit("REFUSING: --jobs has no lanes to run after --skip")
    shards = _job_shards(lanes, args.jobs)
    final = Path(args.json)
    part_dir = final.with_name(final.name + ".jobs")
    part_dir.mkdir(parents=True, exist_ok=True)
    parts = [part_dir / f"part-{i:02d}.json" for i in range(len(shards))]
    logs = [part_dir / f"part-{i:02d}.log" for i in range(len(shards))]
    if not args.resume:
        for path in parts + logs:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
    base = _strip_driver_args(list(sys.argv[1:] if argv is None else argv))
    base = [arg for arg in base if arg != "--resume"]
    # Every child is the CPU side (device="cpu" through the public parameter),
    # which makes --jobs intrinsically CPU-only on any installation. The old
    # forced --require-cpu (a CPU-only install) is no longer needed for that.
    base += ["--side", "cpu"]
    running = []
    print(f"# JOBS {len(shards)} isolated CPU shards (allocation {cap} cores); checkpoints={part_dir}", flush=True)
    try:
        for i, (shard, part, log) in enumerate(zip(shards, parts, logs)):
            cmd = [sys.executable, os.path.abspath(__file__)] + base + [
                "--jobs", "1", "--lanes", ",".join(shard), "--json", str(part)]
            if args.resume and part.is_file():
                cmd.append("--resume")
            stream = open(log, "a" if args.resume else "w")
            # Each child records that it ran as shard i of N side by side
            # (timing_env.concurrency; timing record only).
            child_env = dict(os.environ, **{TIMING_CONCURRENCY_ENV: f"{i}/{len(shards)}"})
            proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=child_env)
            running.append((i, proc, stream))
            print(f"# JOB {i} pid={proc.pid} lanes={','.join(shard)}", flush=True)
        codes = {}
        for i, proc, stream in running:
            codes[i] = proc.wait()
            stream.close()
    except BaseException:
        for _, proc, stream in running:
            if proc.poll() is None:
                proc.terminate()
        for _, proc, stream in running:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            stream.close()
        raise
    for i, log in enumerate(logs):
        print(f"\n=== identity shard {i} exit={codes[i]} ===", flush=True)
        try:
            sys.stdout.write(log.read_text())
        except OSError as exc:
            print(f"REFUSED to read shard log: {exc}")
    missing = [str(p) for p in parts if not p.is_file()]
    if missing:
        print(f"REFUSING: shard records missing: {missing}", file=sys.stderr)
        return 1
    merge(parts, str(final))
    bad = [i for i, code in codes.items() if code]
    if bad:
        print(f"# JOBS FAILED shards={bad}; merged evidence retained at {final}", file=sys.stderr)
        return 1
    print(f"# JOBS COMPLETE merged={final}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", default="")
    ap.add_argument("--require-backend", choices=("cpu", "metal", "cuda", "hip"),
                    help="refuse a different loaded backend before fitting")
    ap.add_argument("--require-cpu", action="store_true",
                    help="refuse any GPU backend before fitting (internal CPU oracle jobs)")
    ap.add_argument("--fail-on-refused", action="store_true",
                    help="exit nonzero if any requested stage refuses (used by iteration runner)")
    ap.add_argument("--resume", action="store_true",
                    help="reuse completed cells from --json only when sources, binaries and protocol match")
    ap.add_argument("--jobs", type=int, default=1, metavar="N",
                    help="CPU only: run independent lane shards in N isolated processes (requires --json; "
                         "each shard is resumable and the final record is merged in lane order)")
    ap.add_argument("--lanes", default="")
    ap.add_argument("--skip", default="", help="lanes to leave out, comma separated; each is reported as SKIPPED")
    ap.add_argument("--fixtures", default="")
    # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a
    # reason to rerun. One fit per cell by default; the second witness is the
    # other GPU vendor's column. --repeats 2 stays for the in-process
    # second-call tests that ask for it by name.
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--vendor", default=None,
                    help="the box label, ^[a-z0-9][a-z0-9_.-]*$ and not a placeholder; default "
                         "cpu-<cpu model slug> on CPU, nvidia-ptx-<gpu>-sm80 on PTX, platform.machine() otherwise")
    ap.add_argument("--side", choices=("cpu", "gpu", "both"), default=None,
                    help="the column this run records, through the public device= parameter in this "
                         "process: cpu (device='cpu'), gpu (device='gpu') or both (the GPU column to "
                         "--json, then the CPU column to --cpu-json); default the installation's own side")
    ap.add_argument("--cpu-json", default="",
                    help="with --side both: where the CPU column is written")
    ap.add_argument("--cpu-vendor", default=None,
                    help="with --side both: the CPU column's label (default cpu-<cpu model slug>)")
    ap.add_argument("--allow-fast", action="store_true")
    ap.add_argument("--batch-alone", type=int, default=BATCH_ALONE, metavar="N",
                    help="rows evaluated alone per batch call (default %(default)s); the split and the "
                         "prefixes are fixed, and the part's hash does not depend on N")
    # THE FULL PART SET IS THE DEFAULT (2026-09-20, lane/full-part-set-by-default).
    # See the module docstring. `--no-batch`, `--no-rlpair` and the four old
    # opt-in flags all funnel into ONE narrowing option so there is exactly
    # one place a column can be made smaller, and exactly one stamp
    # (`partial_column`) that says it was.
    ap.add_argument("--partial-column", default="", metavar="PART[,PART...]",
                    help="RUN A PARTIAL COLUMN, leaving out these parts: "
                         + ", ".join(NARROWABLE_PARTS) + ", or 'properties' for the four property parts. "
                         "The parts left out are NOT collected, the JSON is stamped partial_column=true "
                         "with parts_omitted, and _verify_reference.admit() REFUSES it, so it can never be "
                         "read as a record. For a fast local loop only")
    ap.add_argument("--no-batch", action="store_true",
                    help="equivalent to --partial-column batch; kept for the legs that pass it")
    ap.add_argument("--no-rlpair", action="store_true",
                    help="equivalent to --partial-column rlpair; kept for the legs that pass it")
    # ACCEPTED AND INERT. Until 2026-09-20 each of these turned its part ON.
    # The parts are now on by default, so the flags ask for what already
    # happens. They stay accepted, not removed, because legs were mid-flight
    # when the default flipped and a removed flag would have killed them.
    for _flag, _part in (("--batch-grad", "batchgrad"), ("--batch-scale", "batchscale"),
                         ("--ragged", "ragged"), ("--step-full", "stepfull")):
        ap.add_argument(_flag, action="store_true",
                        help=f"accepted and inert since 2026-09-20: the {_part} part is collected by default")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--record-per-lane", action="store_true",
                    help="run the lanes --lanes names one after another in this process, each written to its own "
                         "record exactly as `--lanes <lane>` alone writes it: --json (and --cpu-json with --side "
                         "both) contain {lane}, replaced by each lane's name")
    ap.add_argument("--diff", nargs="+", default=None, metavar="JSON",
                    help="compare JSONs cell by cell: the train column, then infer and model where carried")
    ap.add_argument("--require-columns", type=int, default=None, metavar="N",
                    help="with --diff: exit non-zero unless every compared cell of the lanes named by "
                         "--lanes (every lane when --lanes is empty) rests on at least N real hashes; "
                         "--lanes also scopes which cells --diff compares at all. DEFAULTS TO 2 when "
                         "two or more JSONs are given: a cell only one column hashed was not compared, "
                         "and a diff that reports nothing over a table of ONE-COLUMN prints is not a "
                         "pass. Pass 0 to turn the floor off explicitly")
    ap.add_argument("--owed-json", default="", metavar="PATH",
                    help="with --diff --require-columns: a cell part short ONLY because a record has no hash "
                         "for it (cell absent, part absent or n/a) reads OWED xK instead of failing, when every "
                         "CPU column hashes it STABLE over two or more repeats, no column refused or moved it, "
                         "and the columns that hash it agree; the owed cell parts are written to PATH. Their "
                         "sabotage check is tools/cpu_identity_gate_check.py owed")
    ap.add_argument("--merge", nargs="+", default=None, metavar="JSON",
                    help="join the parts of ONE column (same vendor, commit, fixtures, build) into --json")
    ap.add_argument("--allow-separate-builds", action="store_true",
                    help="with --merge: admit parts whose binding digests differ (two legs, two builds of the "
                         "same commit on the same box type); every part's digests are kept under merged_from")
    ap.add_argument("--provenance-lines", default="", metavar="JSON",
                    help="print the run_* provenance.txt lines of a record (its `run` block) and exit")
    args = ap.parse_args()
    if args.provenance_lines:
        with open(args.provenance_lines) as fh:
            print("\n".join(run_provenance_lines(json.load(fh))))
        return 0
    if args.jobs < 1:
        raise SystemExit("REFUSING: --jobs must be positive")
    if args.record_per_lane and (args.jobs > 1 or args.merge or args.diff):
        raise SystemExit("REFUSING: --record-per-lane records lanes in this process; not with --jobs, --merge or --diff")
    if args.jobs > 1:
        if args.merge or args.diff:
            raise SystemExit("REFUSING: --jobs cannot be combined with --merge or --diff")
        return run_jobs(args)
    if args.merge:
        if not args.json:
            raise SystemExit("REFUSING: --merge needs --json <out>")
        return merge(args.merge, args.json, args.allow_separate_builds)
    if args.diff:
        lanes = [n for n in args.lanes.split(",") if n] if args.lanes else None
        if lanes:
            unknown = [n for n in lanes if n not in LANES]
            if unknown:
                raise SystemExit(f"REFUSING: --lanes names no lane: {unknown}; lanes are {sorted(LANES)}")
        # THE FLOOR IS ON BY DEFAULT (2026-09-20). `--require-columns` defaulted
        # to 0, and with no floor `bad` counts only MOVED, DIVERGENT,
        # RELOAD-MOVED, BATCH_MOVED and RLPAIR_MOVED: a table of nothing but
        # ONE-COLUMN and REFUSED cells -- nothing compared at all -- exited 0.
        # Of the 37 executable `tools/*.sh` sites that run `--diff`, ONE passed
        # the flag. Two is the minimum that makes the word "diff" true: a cell
        # only one column hashed was not compared with anything.
        #
        # It is a CLI default and not a default of `diff()`, so every
        # programmatic caller and every test keeps the old behaviour until it
        # asks otherwise.
        require = args.require_columns
        if require is None:
            require = 2 if len(args.diff) >= 2 else 0
            if require:
                print("NOTE: --require-columns defaults to 2 (2026-09-20): every compared cell must "
                      "rest on at least two real hashes, or it was not compared. Pass "
                      "--require-columns 0 to turn the floor off, or a higher N to demand more.")
            else:
                print(f"NOTE: {len(args.diff)} JSON given, so nothing is compared with anything and "
                      "the --require-columns floor does not apply.")
        if args.owed_json and args.require_columns is None:
            raise SystemExit("REFUSING: --owed-json needs an EXPLICIT --require-columns (OWED is a "
                             "cell short of that count, and the count has to be the one you meant)")
        return diff(args.diff, require, lanes, args.owed_json or None)
    return run(args)


# ------------------------------------------------ the algorithm expansion's lanes
#: THE EXPANSION LANES' IDENTITY LANES (lane/algos-prep, 2026-09-27). Nine lanes
#: add algorithms in parallel, and this file would be the one every one of
#: them edits. So none of them edits it: each owns ONE fragment,
#: `tools/identity_lanes/<lane>.py`, written against this module's own API
#: (`@lane("x")`, `_fit`, `_h`, `_batch_decl`, `_batchgrad_decl`, ...), and it
#: is executed HERE, in this module's namespace, after every helper and
#: registry above exists. A wheel carries each fragment beside the harness copy
#: as `mojolearn/_identity_lane_<lane>.py` (packaging/linux/pack_wheel.py,
#: packaging/macos/build_release_wheel.sh).
#:
#: A FRAGMENT MAY ADD ITS OWN LANES AND NOTHING ELSE, and that is checked, not
#: trusted, because tools/lane_select.py attributes a change to a fragment to
#: exactly the lanes that fragment registers:
#:   * it rebinds no module-level name that already exists (`_`, the throwaway
#:     name every lane body is defined under, excepted), so it cannot shadow a
#:     helper another lane calls, or another fragment's helper;
#:   * it mutates no module-level list, dict or set, except that the per-lane
#:     registries below may gain keys that are lanes THIS fragment registered;
#:   * every lane it registers is new, and is spelled literally, `lane("x")` or
#:     `@lane("x")`, so a reader of the text (tools/lane_accounting.py, the
#:     selector's history reads) sees exactly what the import sees.
#: With every fragment empty the harness is byte for byte what it was.
LANE_FRAGMENTS = {}
#: The per-lane registries a fragment may add ITS OWN lanes to.
#: LANE_REVISIONS is not among them: a revision marks input that moved after
#: a record was taken, and an expansion lane has no record yet.
_FRAGMENT_REGISTRIES = ("LANES", "BATCH", "BATCH_REVISIONS", "BATCHGRAD", "BATCHSCALE", "RAGGED", "STEPFULL", "RLPAIR",
                        "ONE_SIDED")


def lane_fragment_paths(here=None):
    """(fragment id, path) for every expansion fragment, in id order: the
    checkout's `identity_lanes/<id>.py` beside tools/identity_break.py, else a
    wheel's `_identity_lane_<id>.py` beside mojolearn/_identity_break.py. A
    harness copied somewhere on its own (a sabotage test's temp copy) has
    neither, and loads no fragment."""
    here = here or os.path.dirname(os.path.abspath(__file__))
    tree = os.path.join(here, "identity_lanes")
    if os.path.isdir(tree):
        return [(p.stem, str(p)) for p in sorted(Path(tree).glob("*.py")) if not p.stem.startswith("_")]
    return [(p.stem[len("_identity_lane_"):], str(p)) for p in sorted(Path(here).glob("_identity_lane_*.py"))]


def _container_state(obj):
    if isinstance(obj, dict):
        return ("dict", tuple((k, id(v)) for k, v in obj.items()))
    if isinstance(obj, list):
        return ("list", tuple(id(v) for v in obj))
    if isinstance(obj, set):
        return ("set", frozenset(id(v) for v in obj))
    return None


def _fragment_code(fid, path, text):
    """The fragment's code object from its cached bytecode (`__pycache__`, validated against the source's size and
    modification time by the import system's own loader, and written there when absent), else compiled from `text`.
    Lane verify-speed-1, 2026-11-30: the 78 fragments (23,000 lines, 1.3 MB) were compiled from source in every lane
    process; the wheel's installer has already written their bytecode. Same code, same file name, so a lane's
    `__code__.co_filename` is still the fragment's path. ONLY THE WHEEL'S COPIES (`_identity_lane_<id>.py`, never
    edited after install): a checkout's `identity_lanes/<id>.py` is compiled from its text every time, because the
    loader's check (whole-second mtime and size) could miss a same-size edit within one second, which a test or a
    sabotage patch can make."""
    if not os.path.basename(path).startswith("_identity_lane_"):
        return compile(text, path, "exec")
    try:
        from importlib.machinery import SourceFileLoader
        name = f"_identity_lane_{fid}"
        code = SourceFileLoader(name, path).get_code(name)
        if code is not None and os.path.abspath(code.co_filename) == os.path.abspath(path):
            return code
    except Exception:            # an unreadable or stale cache: compile the text as before
        pass
    return compile(text, path, "exec")


def _load_lane_fragments():
    g = globals()
    registered = re.compile(r'''(?:^@lane|\blane)\(\s*["']([a-z0-9][a-z0-9-]*)["']\s*\)''', re.M)
    for fid, path in lane_fragment_paths():
        if fid in LANE_FRAGMENTS:
            raise RuntimeError(f"identity_break: two lane fragments named {fid!r}")
        before = dict(g)
        state = {n: _container_state(v) for n, v in before.items()
                 if n not in _FRAGMENT_REGISTRIES and _container_state(v) is not None}
        snap = {r: dict(g[r]) for r in _FRAGMENT_REGISTRIES}
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        exec(_fragment_code(fid, path, text), g)  # noqa: S102 -- the fragment is this module's own source
        why = f"identity_break: lane fragment {path}"
        for name, obj in before.items():
            if name != "_" and (name not in g or g[name] is not obj):
                raise RuntimeError(f"{why} rebinds or deletes the module-level name {name!r}; "
                                   "prefix a fragment's own helpers with its lane id")
        for name, st in state.items():
            if _container_state(g[name]) != st:
                raise RuntimeError(f"{why} mutates the module-level {name!r}; a fragment may only add "
                                   f"its own lanes to {', '.join(_FRAGMENT_REGISTRIES)}")
        new = [n for n in LANES if n not in snap["LANES"]]
        literal = set(registered.findall(text))
        for n in new:
            if n not in literal:
                raise RuntimeError(f"{why} registers {n!r} by a computed name; spell it lane({n!r})")
            code = getattr(LANES[n], "__code__", None)
            if code is None or os.path.abspath(code.co_filename) != os.path.abspath(path):
                raise RuntimeError(f"{why}: lane {n!r} must be a function defined in the fragment")
        for r in _FRAGMENT_REGISTRIES:
            old, now = snap[r], g[r]
            for k in old:
                if k not in now or now[k] is not old[k]:
                    raise RuntimeError(f"{why} changes {r}[{k!r}], which it does not own")
            for k in now:
                if k not in old and k not in new:
                    raise RuntimeError(f"{why} adds {r}[{k!r}]: not a lane this fragment registered")
        LANE_FRAGMENTS[fid] = tuple(new)


_fragments_t0 = time.perf_counter()
_load_lane_fragments()
_MODULE_SECONDS.update(fragments=time.perf_counter() - _fragments_t0, module=time.perf_counter() - _MODULE_T0)
del _fragments_t0


if __name__ == "__main__":
    sys.exit(main())
