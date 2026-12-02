# Byte LM training on a CPU

The CPU training step is `LanguageModelTrainer(device="cpu")`. The class this document calls
`LanguageModelHostTrainer` ran the same composed host step and was folded into it on 2026-11-22
(the two gave the same loss, gradient, parameter and moment bytes on the same seed and data); the
records below keep the name they were taken under.

DEVIATION 2680. The CPU runs one byte LM training step, forward, backward and
the AdamW update, and reproduces the recorded GPU bytes exactly. Two statements,
and the difference between them matters: seven CPUs reproduce every recorded
step when handed that step's own starting state, and one CPU, handed only the
first step's state, free-runs all 128 and ends on the recorded final parameters
and both Adam moments. The second is below under "The free-running run".

## What has been measured

On all seven CI runners (five x86-64 Linux draws, ARM64 Linux on Azure Cobalt
100, and Apple M1 macOS), replaying steps of the retained capture from each
step's own parameters, Adam moments, token ids and recorded optimizer. This is
the per-step statement; the free-running one is a separate section below:

| | |
|---|---|
| CPU step against the recorded Metal bytes | 640 of 640 array comparisons equal, **all 128 steps** |
| arrays compared per step | gradient, loss bits, post-step parameters, post-step `m`, post-step `v` |
| negative control, a wrong-gradient build | caught on every runner, 2 of 10 equal |
| certified CPU inference, unmoved | loss gate 33 of 33, DEVIATION 2612 catch 24 of 33 |

Because `vendors` mode separately shows Apple, CUDA and HIP agreeing on all 128
steps and all 11 arrays, a step that equals the Apple bytes equals all three
vendors. So the CPU step agrees bitwise with AMD and NVIDIA as well, through the
capture rather than through a fresh rental.

**The control fires for the right reason, which is the part worth checking.**
The wrong-gradient build got 8 of 10 arrays wrong and 2 right, and the 2 right
are the loss: a backward-only corruption leaves the forward exact and then
propagates from the gradient into both moments and the updated parameters. The
gate named the tensor, `block0.w_q` element 0, with both bit patterns.
- The shared trainer class on a CPU-only install, initially added for the
  verifier (2026-09-15, lane/cpu-training-embedding-ivf) and available through
  the public CPU API since 2026-09-20. Select `MOJOLEARN_VENDOR=cpu` before
  import; `_cpu_reference.reference_training()` is now a compatibility no-op.
  `SmallByteLanguageModelTrainer` and its alias `LanguageModelTrainer`,
  stateless or `resident=True`, run through
  `python/mojolearn/_byte_lm_trainer_host.py`, which serves the GPU binding's
  single-device entries (the step, evaluation, logits and the resident session)
  over this binding's step, loss and reference-path logits and holds no
  arithmetic; the multi-GPU entries are absent and refuse by name because they
  require multiple GPUs. `LanguageModelHostTrainer` also remains available.
  The `byte-lm` and
  `byte-lm-resident` identity_break lanes (three AdamW steps at that time, two
  and one now; weight decay
  0.01, the exported gradient, the logits, the checkpoint bytes and the batch
  part) read IDENTICAL x4 on all 72 train, infer, model and batch cells against
  the 166-lane record's Apple M4, NVIDIA H100 and AMD MI325X columns on the
  M4's CPU column (one core), and a build with `-D MOJOLEARN_HOST_SABOTAGE=1`
  (the host GEMM oracle's descending leaf) reads DIVERGENT on all 72. Before
  that change `byte_lm_host_sabotage` did not report that arm, and such a build
  loaded outside the gate reading clean.

## What this does NOT say

- Every step is covered, so this limit is retired. CI runs all 128 on every
  push, on all seven runners. An earlier revision sampled `every:16` because a
  replay was estimated at ten seconds per step; measured, the full job takes
  2m23s against the sample's 2m6s, so the sample bought seventeen seconds and
  cost 119 steps.
- One model profile, one batch shape. Nine of the gradients contract over the
  token count, so the same tokens in a different batch or microbatch schedule
  are a different sum. Identity here is per shape, exactly as inference is.
  This limit does not retire when a second shape passes. Each shape is its own
  certificate, so a third shape would be a third certificate. Everything
  measured above is the two-row shape `b2-l32` and nothing else.
- A second shape now holds, and it is a SECOND certificate rather than a wider
  first one. DEVIATION 2682 moves the shape into one shared helper,
  `tools/byte_lm_shape.py`, gives the capture harness and the verifiers a
  `--shape` argument, and commits the four-row schedule as
  `training/corpus/tinyshakespeare/manifest-b4-l32.json`, batch 4 length 32,
  128 tokens a step against the default's 64, over the same pinned corpus and
  the same 512 held-out target bytes.

| | |
|---|---|
| CPU step against the recorded four-row CUDA bytes | 640 of 640 per runner, **4480 of 4480** across seven CPUs, all 128 steps |
| capture | NVIDIA L40S, `bench/results/resume/2026-09-12-root-byte-lm-b4l32-nvidia` |
| held-out loss over the run | 5.5412992 to 2.7471306, ratio 0.4958 against a 0.9 threshold fixed beforehand |
| negative control at this shape | caught on every runner, 8 of 10 wrong, the 2 right being the losses |
| step cost | 44.5 to 72.5 ms on the Linux draws, 106.2 ms on Apple M1 |

  **One vendor.** That tree is CUDA on an L40S, so this is a CPU against CUDA
  statement at this shape. AMD and Apple at four rows are not captured and are
  not claimed, which is the difference between this shape and the two-row one,
  where the three retained vendor trees agree and byte equality is transitive.
  The single-vendor learning admission is also still owed here, because the
  tree was captured before the source inventory was fixed and genuinely lacks
  an entry the comparator requires.
- The reference path only, one thread, and that is a deliberate stop rather
  than an unfinished job. **Measured on 2026-09-12 across the seven runners of
  run 34701581834: a whole step is 23.5 to 38.7 ms on the Linux draws and
  68.9 ms on Apple M1**, forward, backward and the AdamW update, so all 128
  steps replay in under five seconds. Threading it would need
  two fast GEMM orientations that do not exist (the host fast kernel is NT only;
  the backward needs NN and TN) and leaf-parallel folding to keep the weight
  gradients' summation order exact, because they sum across every row and so
  cross every thread boundary. That is a large build whose payoff is making an
  already-fast thing faster, against a real risk to the bit identity that is the
  point. It should be justified by a workload for which 37 ms a step is too slow,
  not by the limit's existence.
- Nothing about other algorithm families. Trees and the classical models have
  no backward pass; the CPU paths they do have are the host bindings in the
  table under "Where this sits in the CPU surface" below, not this trainer.
- `LanguageModelHostTrainer` is exported from `mojolearn/__init__.py` as of
  `31af2404`. What it promises is this profile and this shape, and a binding
  built before the training entry existed is refused at construction by name.

## The free-running run

The table above replays each step from its own recorded starting state, which is
what makes a disagreement at step 87 debuggable without the 86 steps before it.
It leaves one thing unsaid: whether a CPU left alone for a whole run arrives
where the GPU did. That should follow from the table by induction, since
`post_p`, `post_m` and `post_v` all agree at every step and so step N's output
is step N+1's input, but an induction argument is not a measurement and a
re-seed is exactly where a drift would hide. So it was run.

`tools/byte_lm_cpu_train_freerun.py` reads step 1's `initial_p`, `initial_m` and
`initial_v` and no recorded state after that. The model keeps its own parameters
and moments for the rest of the run; per step it reads only `ids`, because token
ids are the input data a training run consumes rather than state. The optimizer
is fixed at construction, so the tool refuses a capture whose steps disagree on
any hyperparameter rather than running 128 steps under step 1's numbers, and it
refuses a non-contiguous step range, which would feed one step's tokens to a
model that never consumed the step before it.

| | |
|---|---|
| free-running steps, no re-seeding after step 1 | 128 |
| arrays compared per step | 5: gradient, loss bits, post-step parameters, `m`, `v` |
| comparisons per vendor | **640 of 640 equal** |
| vendors | Apple Metal, NVIDIA CUDA and AMD HIP, 640 of 640 each |
| final state after step 128 | `post_p`, `post_m` and `post_v` all equal to the recorded bytes |
| recorded digests verified per run | 1408, being 128 steps of 11 arrays |
| step cost | 36.7 to 37.0 ms, reference path, one thread |
| whole run | 4.7 s |

The four-row shape free-runs too, and it is a second certificate rather than a
widening of the first, for the same reason the per-step result is: nine weight
gradients contract over the token count.

| | `b2-l32` | `b4-l32` |
|---|---|---|
| free-running comparisons | 640 of 640, three times | 640 of 640 |
| vendors | Apple, CUDA and HIP | CUDA only, no other capture exists |
| final `post_p`, `post_m`, `post_v` | all equal | all equal |
| step cost | 36.7 to 37.0 ms | 83.5 ms |
| whole run | 4.7 s | 10.7 s |

The step cost rises 2.2x for 2x the tokens, which is the shape doubling and not
a path that quietly reused the two-row batches.

So the per-step result composes. A CPU given the initialization a GPU started
from, and the same token stream, ends on that GPU's parameters and both Adam
moments bit for bit: on all three vendors at two rows, and on CUDA at four.

**One CPU, not seven.** These four runs are the bare-metal Apple M4 at commit
`8c8a500c`, host binding `eaada7a1`. The seven-runner result above is the
per-step one and stays that way; CI does not free-run yet. Widening this to the
other six runners is measurement, not construction.

Both captures recorded the same optimizer configuration, so one construction per
run is valid and the tool's refusal for a capture whose hyperparameters move
between steps has never fired. That guard is written, not exercised.

**What falsifies it.** The free run compares the same five arrays the `cpu` mode
of the gate compares, so the GEMM backward arm that fires there corrupts the
same arithmetic here. For compounding specifically, flipping one mantissa bit of
step 1's `initial_p` diverges `post_p` at step 1 and never recovers, ending on
different final parameters, with the difference localized to `embed` element 0
and tracking one ULP for all 128 steps. Both moments stayed equal under that
perturbation, so it is evidence about parameter propagation and says nothing
about the `post_m` and `post_v` comparisons. Those two are falsified only
through the gradient today: no sabotage arm reaches the AdamW update on this
path, because the host step calls `optimizer_step_oracle` and the twentyone
`MOJOLEARN_OPT_SABOTAGE_*` arms live in the device file, not the oracle. An arm
inside the host oracle, gated so it can never compile into a shipped binary and
reported by `byte_lm_host_sabotage`, is what would close that and it does not
exist.

## The initialization is a seed, not a gift

The free run above still reads step 1's parameters out of the capture, so the
statement it supports is "given these starting bytes". A reader can fairly answer
that the run was handed its initialization. It was not: the starting bytes are a
pinned deterministic function of an index, and the three retained trees all
record it under the same identifier,
`u32-avalanche-index-xor-42595445-top8-centered128-div1024-norm1.v1`.

    h = fmix32((i + 1) ^ 0x42595445)          # Murmur3 finalizer, UInt32
    value = Float32(Int(h >> 24) - 128) * 2^-10
    # then the four RMS norm vectors are overwritten with exactly 1.0

**This is bit-exact by construction rather than by a measurement that passed.**
`h >> 24` is eight bits, so the numerator is an integer in [-128, 127] and the
divisor is a power of two; both are exactly representable in FP32 and the
quotient is exact, so there is nothing to round differently on another vendor.
There is no accumulator, so no fold order exists to disagree about, and no
transcendental, which is where cross-vendor agreement actually breaks
(DEVIATIONS 2260 to 2266). Element `i` depends on `i` alone, so no thread layout
can move a value. The draw lands on a 257-value dyadic grid: 256 points spanning
[-0.125, 0.125] plus the 1.0 the norm vectors carry.

`training/byte_lm_init.mojo` is the library surface and
`tools/byte_lm_seeded_init_gate.py` is the gate. The gate carries an INDEPENDENT
reimplementation rather than importing the generator in
`tools/byte_lm_real_text_capture.py`, because comparing that function against the
bytes it produced would prove nothing.

| | |
|---|---|
| vendor trees reproduced from the seed | Apple, CUDA and HIP, all three |
| parameters per tree | 34944 of 34944 bytes equal |
| recorded `initial_parameters_sha256` | `b87a6075...` on all three trees |
| distinct values | 257, the dyadic grid |
| **Mojo host implementation, full vector** | sha256 `b87a6075...`, byte-identical to the recorded `initial_p.f32` |
| negative control, XOR constant off by one | refused on all three, naming `embed` element 0, `3d080000` against `bdb00000` |

So the chain closes: a seed fixes the initialization, the initialization and the
token stream fix the trained weights, and both halves hold on a CPU and across
the three vendors. **No new capture and no rented GPU were needed** -- the
retained trees already recorded a reproducible initialization; nothing had
written down that it was reproducible.

**Two limits.** The seed here is the XOR constant inside a fixed index hash, so
this says the initialization is a pinned deterministic function, not that an
arbitrary seed gives a cross-vendor identical draw; that would need the hash
swept over many constants. And the proof above is the HOST path. Vendor agreement
comes from the three captures sharing one recorded digest, not from running a
device kernel; a device initializer that must equal the host vector is owed.

The run behind the table is retained in full at
`bench/results/gh-actions/2026-09-12_1513-byte-lm-cpu-gate-run34701581834`,
one directory per runner, each holding its own `cpu_train.json`,
`cpu_train_sab.json`, `train_capture.json`, the two inference gate reports and
the build logs. `local-three-vendor-train-capture.json` beside them is the
`vendors` mode run over all three retained trees, which the runners cannot do
because CI sparse-checkout fetches one.

## Why a gate came first

The retained three-vendor capture
(`bench/results/resume/2026-09-07-root-byte-lm-three-vendor`) holds, for every
one of the 128 training steps and on each of Apple Metal, NVIDIA CUDA and AMD
HIP, the full FP32 tensors of that step. The parameters, both Adam moments and
the state flags before the step, the token ids it consumed, the loss, the
gradient, and the parameters, moments and flags after the update. Nothing is
sampled and nothing is reduced to a digest; the digests in each `capture.json`
sit on top of the bytes.

So a CPU training step can be certified against recorded bytes from three
vendors without renting a GPU. Each step records its own starting state, so a
step is judged in isolation and a disagreement at step 87 needs no replay of
the 86 before it.

Until today nothing read those gradients. `tools/byte_lm_host_gate.py` reads
parameters and loss, and takes `comparison.json`'s `identity_admitted` flag on
trust for everything else. The one comparison that did cover gradients and
moments was root-only evidence code that ran once and compared the vendors to
each other.

## The gate

`tools/byte_lm_cpu_train_gate.py`, two modes.

`vendors` re-derives the three-vendor agreement from the raw bytes. For each
selected step, every array of every pair of vendor trees must be equal byte for
byte, and every array must match the SHA-256 its own `capture.json` records.
This needs no GPU, no binding and no build, and runs in about a second.

| | |
|---|---|
| steps | 128 of 128 |
| arrays per step | 11, including `grad`, `post_m`, `post_v` |
| comparisons | 4224 of 4224 equal |
| recorded digests verified | 4224 |
| vendors | Apple M4 Metal, NVIDIA CUDA, AMD MI325X HIP |

`cpu` is the gate proper and it runs. It replays selected steps through
`LanguageModelHostTrainer` and compares `grad`, `loss`, `post_p`, `post_m` and
`post_v` against one vendor tree, taking each step's optimizer configuration
from that step's own `capture.json` rather than from defaults. If the surface is
absent it still refuses with exit 2 and names what has to appear, rather than
reporting a pass over nothing.

`--expect-mismatch` inverts the verdict, which is how the wrong-gradient build
is required to be caught. CI runs both arms on every push: the clean binding
must agree, and a binding built with
`-D MOJOLEARN_GEMM_SABOTAGE_BWD_UNTRANSPOSED=1` must disagree.

That arm was chosen because **DEVIATION 2612's arm cannot reach this path.**
2612 reverses a fold inside `byte_host_logits`, and the training step calls
`gemm_oracle` directly, so a 2612 build computes a correct training step. Until
this control existed the training gate had never been shown capable of failing.
`byte_lm_host_sabotage` was widened in the same change, because it reported the
2612 flag alone and a binding carrying a GEMM backward arm would otherwise
compute wrong gradients while reading back as clean.

A difference is reported by tensor. The registry is a fixed order of 21
tensors, so a flat element index is localized to a name, an index inside that
tensor and the two IEEE-754 bit patterns.

## What a pass will and will not say

A pass is a statement about this model profile
(`mojolearn.byte-lm.b2-l32-d32-h4-kv2-ff64-v256-blocks2.fp32.v1`), this batch
shape and this optimizer configuration, which the byte LM trainer restricts to
plain positive-lr AdamW.

It will not say anything about other batch schedules. The weight gradient
contracts over the token count, and `gemm/checks/gemm_backward.mojo` states the
consequence directly: the gradient at 1024 tokens is not the same bits as the
gradient at 512 tokens accumulated twice, and cannot be under any fixed
partition, because the two are different sums over different partitions. The
microbatch schedule is part of a training run's numerical specification. So CPU
training identity is claimed per shape, exactly as the inference sweep claims
it per shape.

The harness and the verifiers now take a `--shape` argument and a second
schedule is committed, which changes what can be attempted and changes nothing
about what has been shown. A pass recorded for one shape is evidence for that
shape alone. The `b4-l32` certificate is owed.

## What is still missing

That table was wrong when first written and is corrected here. Almost none of
it was missing. The decoder block backward exists in full as a host oracle,
`transformer/checks/transformer_backward_oracle.mojo`, 1598 lines, all 37
stages, alongside host RMS norm, SiLU, RoPE and softmax backward and the host
GEMM backward routing. `training/checks/train_step_check.mojo` already composes
an entire host step out of these and reports thirteen stages compared against
the device bitwise with four negative controls firing, at a one block fixture
with its own registry, on one device.

| Piece | Status |
|---|---|
| AdamW | normative host oracle, `training/checks/optimizer_oracle.mojo`, seams O1 to O14 |
| Cross-entropy backward | normative host oracle, `training/checks/loss_oracle.mojo` |
| Embedding gradient | normative host oracle, fixed ascending fold over sorted runs |
| GEMM backward | host routing over the reference GEMM, `_gemm_bwd_a` / `_gemm_bwd_b` |
| Decoder block backward, 37 stages | normative host oracle, already written |
| Byte LM shaped composition, two blocks | `training/byte_lm_host_backward.mojo`, compiles and **runs correctly on seven CPUs** |
| Binding entry | `byte_lm_host_train_step`, eight addresses, five AdamW scalars, returns the loss bits |
| Python surface | `LanguageModelHostTrainer`, unexported on purpose |
| The `cpu` mode of the gate | runs, and its negative control fires |

Nothing in the list above is now missing. What remains is coverage rather than
capability. One profile, one certified batch shape, and the reference path
only. The step sampling limit is gone, because CI replays all 128 on every
push. An earlier revision of this paragraph still said nine of 128 and was
stale. Widening what is left is measurement, not construction, and the second
shape is the case in point. Its schedule and its `--shape` plumbing are
committed, and its capture has not been taken, so nothing here counts it.

## Where this sits in the CPU surface

The byte LM host binding is one of the host families the package builds
for a CPU. The whole surface is declared once, in
`python/mojolearn/host_surface.py`, and this table is generated from it by
`tools/docs_facts.py --write` (`pixi run check-docs-facts` fails when they
disagree). The next wheels include **every** family in the table, built
by the two wheel builders through the same shims, read back
as vendor cpu and the CPU column, and (on Linux) byte-compared across the
three architecture legs before packing; 0.8.5 and earlier carry only the
byte LM's, and 0.8.6 was folded into 0.8.7 and never published, so 0.8.7 is
the first published release to carry all thirty-two. The sixteen training
families joined on 2026-09-16 (lane/ship-cpu-host-families): with them out,
an installed wheel could check 39 lanes, because a lane's host binding was
not in it; with them in, a measured `verify --all` checks 122. Do not quote
a registry total beside those two. It moves as lanes are added, and it moved
the same day: `tools/lane_select.py --count` read 211 in the morning and 212
by the evening. Ask the registry instead. Shipping the binding did not make
ordinary CPU `fit` public; it still refuses outside the verifier's scope. Each also builds from source through
`bindings/build_host_family.sh`, one shim per family.

<!--fact:host_surface_table-->| family | binding under `mojolearn/host/` | routes (CPU-only install) | internal CPU reference lanes | predicts on a CPU from a saved model | gate | in a wheel |
|---|---|---|---|---|---|---|
| byte_lm | `_mojolearn_byte_lm_host.so` | loaded by path | byte-lm-host-infer, byte-lm-host-infer-threaded, byte-lm-host-train, byte-lm, byte-lm-resident, language-model-config, nn-tr-byte-lm | LanguageModelInference, SmallByteLanguageModelTrainer | .github/workflows/byte-lm-cpu-gate.yml and tools/identity_break.py (cpu-identity-gate.yml) | yes |
| forest | `_mojolearn_forest_host.so` | loaded by path | gbdt-categorical-ctr-tables, gbdt-tensor-ctr-tables, saved-model-host-infer, saved-model-host-infer-trees, fn-host-predict | RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor, GradientBoosting, OrderedRMSE, ExperimentalTwoLevelFeatureFreq (rf_classifier, rf_regressor, et_classifier, et_regressor, gbdt_symmetric, gbdt_depthwise, gbdt_lossguide, gbdt_rmse, gbdt_ordered_rmse, gbdt_feature_freq, gbdt_pointwise_bayesian_eval, gbdt_categorical_onehot) | tools/forest_host_gate.py (.github/workflows/forest-host-gate.yml) | yes |
| tokenizer | `_mojolearn_tokenizer_host.so` | loaded by path | tokenizer, bpe-trainer, bpe-vocabulary, tokenized-corpus, hf-tokenizer, cross-vendor-fold, hf-model-surface, public-set-params, nn-pg-array, nn-pg-bpe-decode | BpeTokenizer | pixi run check-tokenizer and python/mojolearn/tests/test_tokenizer_surface.py | yes |
| neural | `_mojolearn_neural_host.so` | loaded by path | hf-causal-lm, hf-causal-lm-stream, hf-causal-lm-text, nn-ep-mamba-blocks, nn-pg-causal-lm, numeric-profile-parts | no | python/mojolearn/tests/test_neural_inference.py, tools/step_vs_full_check.py and tools/identity_break.py (transformer, transformer-window, transformer-decode, mamba1, mamba2, mamba3, mamba1-decode, mamba2-decode, mamba3-decode, mamba2-dtlimit) | yes |
| core | `_mojolearn_core_host.so` | `_mojolearn` | native-schedule-series, knn, knn-clf, knn-reg, kmeans, kmeans-random, kmeans-array, kmeans-weighted, knn-sqeuclidean, knn-clf-distance, knn-reg-distance, knn-manhattan, knn-chebyshev, knn-cosine, knn-minkowski-p3, knn-rbc, radius, radius-manhattan, radius-chebyshev, radius-minkowski-p3, kmeans-sqrt, kmeans-classic-pp, forest-shard, neighbors-reference-shard, knn-clf-score, m-kmeans-fit-predict, m-kmeans-score, m-knn-reg-score, nn-tr-generator, psd-queries-knn, psd-reference-proba | NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor, KMeans, RadiusNeighbors (knn, knn-clf, knn-reg, knn-sqeuclidean, knn-manhattan, knn-chebyshev, knn-cosine, knn-minkowski-p3, knn-rbc, knn-clf-distance, knn-reg-distance, radius, radius-manhattan, radius-chebyshev, radius-minkowski-p3, kmeans, kmeans-random, kmeans-array, kmeans-weighted, kmeans-sqrt, kmeans-classic-pp) | tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| linalg | `_mojolearn_linalg_host.so` | `_mojolearn_linalg` | gemm-pinned, gemm-transposed, cholesky, gemm-bf16, gemm-int8, gemm-int15, linalg-qr, linalg-eigh, linalg-svdvals, safetensors-widen-f16, lowbit-conversions, hf-checkpoint, cholesky-profile-jitter, fn-linalg-dequantize-int15, fn-linalg-dequantize-int8, fn-linalg-eigh, fn-linalg-from-bf16, fn-linalg-matmul, fn-linalg-matmul-bf16, fn-linalg-matmul-int15, fn-linalg-matmul-int8, fn-linalg-qr, fn-linalg-quantize-int15, fn-linalg-quantize-int8, fn-linalg-svd, fn-linalg-svdvals, fn-linalg-to-bf16 | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| estimators | `_mojolearn_estimators_host.so` | `_mojolearn_estimators` | ols, ridge, logistic, x-ols-square, x-ridge-rank-deficient, ols-no-intercept, ols-weighted, ridge-no-intercept, logistic-unpenalized-no-intercept, logistic-l1, logistic-elasticnet, logistic-multiclass, linear-svc, linear-svc-squared-hinge, linear-svr, linear-svr-squared, qn-squared, qn-absolute, classical-float16-sequences, classical-float64-admission, check-function, fn-msel-scorers, linear-svc-score, linear-svr-score, m-linear-ridge-score, qn-absolute-score | LinearRegression, Ridge, LogisticRegression, LinearSVC, LinearSVR, QNRegressor (ols, ridge, logistic, logistic-multiclass, ols-no-intercept, ols-weighted, ridge-no-intercept, logistic-l1, logistic-elasticnet, logistic-unpenalized-no-intercept) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| decomp | `_mojolearn_decomp_host.so` | `_mojolearn_decomp` | pca, pca-whiten, tsvd, pca-full-whiten, pca-inverse, pca-whiten-inverse, tsvd-inverse, tsvd-inverse-fit-transform | TruncatedSVD, PCA (tsvd, pca, pca-whiten, pca-full-whiten) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| density | `_mojolearn_density_host.so` | `_mojolearn_density` | kde, dbscan, dbscan-brute-l1, kde-tophat-sqeuclidean, kde-epanechnikov-l1, kde-exponential-chebyshev, kde-linear-cosine, kde-cosine-minkowski, kde-weighted, dbscan-weighted, dbscan-fit-predict, kde-score, psd-queries-kde | KernelDensity, DBSCAN, AgglomerativeClustering (kde, kde-tophat-sqeuclidean, kde-epanechnikov-l1, kde-exponential-chebyshev, kde-linear-cosine, kde-cosine-minkowski, kde-weighted, dbscan, agglomerative) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| metrics | `_mojolearn_metrics_host.so` | `_mojolearn_metrics` | metrics, metrics-classification, metrics-fowlkes-mallows, metrics-homogeneity-completeness, fn-metrics-accuracy-score, fn-metrics-adjusted-rand-score, fn-metrics-completeness-score, fn-metrics-confusion-matrix, fn-metrics-entropy, fn-metrics-f1-score, fn-metrics-fowlkes-mallows-score, fn-metrics-homogeneity-completeness-v-measure, fn-metrics-homogeneity-score, fn-metrics-kl-divergence, fn-metrics-log-loss, fn-metrics-mean-absolute-error, fn-metrics-mean-squared-error, fn-metrics-mutual-info-score, fn-metrics-precision-recall-curve, fn-metrics-precision-score, fn-metrics-r2-score, fn-metrics-rand-score, fn-metrics-recall-score, fn-metrics-roc-auc-score, fn-metrics-root-mean-squared-error, fn-metrics-silhouette-samples, fn-metrics-silhouette-score, fn-metrics-trustworthiness, fn-metrics-v-measure-score | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| score | `_mojolearn_score_host.so` | `_mojolearn_score` | no | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| spectral | `_mojolearn_spectral_host.so` | `_mojolearn_spectral` | spectral, spectral-precomputed, spectral-embedding, fn-spectral-embedding, spectral-embedding-fit-transform, spectral-diffmap, spectral-dpt, spectral-fit-predict | SpectralClustering, SpectralEmbedding, manifold.spectral_embedding, manifold.DiffusionMap, manifold.diffusion_pseudotime (spectral, spectral-precomputed) | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| umap | `_mojolearn_umap_host.so` | `_mojolearn_umap` | umap, umap-fit-transform, umap-neighbors-graph, umap-neighbors-graph-ivf, umap-supplied-graph | UMAP (umap) | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| preprocessing | `_mojolearn_preprocessing_host.so` | `_mojolearn_preprocessing` | standard-scaler, minmax-scaler, standard-scaler-no-mean, standard-scaler-no-std, minmax-scaler-clip, scaler-fit-transform, psd-scaler, psd-scaler-minmax | StandardScaler, MinMaxScaler (standard-scaler, standard-scaler-no-mean, standard-scaler-no-std, minmax-scaler, minmax-scaler-clip) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| tsa | `_mojolearn_tsa_host.so` | `_mojolearn_tsa` | holtwinters, holtwinters-multiplicative, kpss, select-d, fn-kpss-test, fn-select-d, holtwinters-methods, psd-forecast-holtwinters, psd-holtwinters | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| solver | `_mojolearn_solver_host.so` | `_mojolearn_solver` | lasso, elasticnet, elasticnet-l2end-no-intercept, x-lasso-short, elasticnet-score, lasso-score | Lasso, ElasticNet (lasso, elasticnet, elasticnet-l2end-no-intercept) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| linkage | `_mojolearn_linkage_host.so` | `_mojolearn_linkage` | agglomerative, agglomerative-fit-predict | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| svm | `_mojolearn_svm_host.so` | `_mojolearn_svm` | svc, svc-linear, svr, svr-linear, svc-poly, svc-gamma-scale, m-svr-gamma-scale-score | SVC, SVR (svc, svc-linear, svc-poly, svr, svr-linear) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| iforest | `_mojolearn_iforest_host.so` | `_mojolearn_iforest` | iforest, iforest-tuned, iforest-decision-function, iforest-fit-predict | IsolationForest (iforest, iforest-tuned) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| dart | `_mojolearn_dart_host.so` | `_mojolearn_dart` | trees-dart-reg, trees-dart-clf, trees-dart-options, m-dart-score | no | tools/algos_lane_check.sh | yes |
| trees | `_mojolearn_trees_host.so` | `_mojolearn_trees` | et-clf, et-reg, et-clf-entropy-bestfirst, et-reg-bootstrap-parallel, et-clf-weighted, et-reg-weighted, et-clf-methods, m-et-reg-methods | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| rf | `_mojolearn_rf_host.so` | `_mojolearn_rf` | rf-clf, rf-reg, rf-clf-entropy-log2-noboot, rf-clf-balanced-parallel, rf-reg-poisson, rf-reg-gamma-ig, rf-score-weighted, m-rf-methods | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| gp | `_mojolearn_gp_host.so` | `_mojolearn_gp` | gp, gp-matern12, gp-matern32, gp-matern52-ard, gp-normalize-y, gpc, gpc-multiclass, gp-sample-y, gp-sample-y-normalize, gp-optimize, gp-optimize-restarts, gp-lml-theta, gp-score, gpc-methods, psd-gpc, gp-fingerprint | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| kernel_methods | `_mojolearn_kernel_methods_host.so` | `_mojolearn_kernel_methods` | rbf-sampler, kernel-ridge, nystroem, kernel-ridge-poly, kernel-ridge-sigmoid, kernel-ridge-laplacian, nystroem-poly, nystroem-sigmoid, nystroem-laplacian, kernel-ridge-wide, kernel-ridge-laplacian-fit-transform, kernel-ridge-score, rbf-sampler-fit-transform | KernelRidge, Nystroem, RBFSampler (kernel-ridge, nystroem, rbf-sampler, kernel-ridge-poly, kernel-ridge-sigmoid, kernel-ridge-laplacian, nystroem-poly, nystroem-sigmoid, nystroem-laplacian) | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| mixture | `_mojolearn_mixture_host.so` | `_mojolearn_mixture` | gmm, gmm-random-init, gmm-sample, gmm-random-init-sample, gmm-fit-predict, gmm-methods | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| mixture_infer | `_mojolearn_mixture_infer_host.so` | loaded by path | no | GaussianMixture (gmm, gmm-random-init, gmm-sample, gmm-random-init-sample) | tools/classical_host_gate.py | yes |
| hdbscan | `_mojolearn_hdbscan_host.so` | `_mojolearn_hdbscan` | hdbscan, hdbscan-leaf, hdbscan-fit-predict | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| gp_infer | `_mojolearn_gp_infer_host.so` | loaded by path | no | GaussianProcessRegressor, GaussianProcessClassifier (gp, gp-matern12, gp-matern32, gp-matern52-ard, gp-normalize-y, gpc, gpc-multiclass) | tools/classical_host_gate.py | yes |
| hdbscan_infer | `_mojolearn_hdbscan_infer_host.so` | loaded by path | no | hdbscan.approximate_predict, hdbscan.membership_vector, hdbscan.all_points_membership_vectors (hdbscan, hdbscan-leaf) | tools/classical_host_gate.py | yes |
| gbdt | `_mojolearn_gbdt_host.so` | `_mojolearn_gbdt` | gbdt-symmetric, gbdt-rmse, gbdt-depthwise, gbdt-lossguide, cross-val, gbdt-nan-modes, gbdt-adapter-clf, gbdt-adapter-reg, gbdt-parametric-losses, gbdt-exact-mae, gbdt-lossguide-newtoncosine, gbdt-multiclass, gbdt-onevsall, gbdt-multiclass-defaults, gbdt-class-weights, gbdt-multiclass-offgrid, gbdt-ordered-rmse, gbdt-feature-freq, gbdt-pointwise-l2-bayesian-eval, gbdt-categorical-ctr, gbdt-adapter-score-weighted, gbdt-query-rmse, gbdt-pair-logit, gbdt-yeti-rank, gbdt-ranking-defaults, gbdt-query-rmse-pointwise, gbdt-pair-logit-pointwise, gbdt-yeti-rank-pointwise, gbdt-border-types, gbdt-ordered, gbdt-ordered-bayesian-noise, gbdt-binary-columns, gbdt-bfa-quantile, gbdt-catboost-defaults, gbdt-symmetric-eval, gbdt-stochastic-arms, gbdt-cat-rmse, gbdt-cat-bootstrap, gbdt-cat-noise, gbdt-cat-ordered, gbdt-rank-bootstrap, gbdt-rank-leaves, gbdt-rank-pointwise-arms, gbdt-rank-pairs, gbdt-lambdarank, gbdt-rank-xendcg, gbdt-query-softmax, gbdt-rank-categorical-eval, gbdt-rank-grouped-ctr, gbdt-weighted-symmetric, gbdt-weighted-nonsym, gbdt-weighted-rank, gbdt-eval-gaps, gbdt-weighted-rest, gbdt-weighted-special, gbdt-shape-gaps, gbdt-rest-gaps, gbdt-pointwise-arms, gbdt-ordered-weights, gbdt-nonsym-rest, gbdt-pointwise-rest, gbdt-symmetric-rest, gbdt-cat-rest, gbdt-cat-nonsym, gbdt-multi-walk, gbdt-simple-leaves, gbdt-pointwise-multiclass, m-gbdt-readbacks, psd-cross-val, gbdt-monotone, gbdt-interaction, gbdt-reg-alpha, gbdt-max-delta-step, gbdt-scale-pos-weight | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| training | `_mojolearn_training_host.so` | `_mojolearn_training` | optim-owner-lifecycle, optim-io-capability, optim-sgd, optim-adam-clip, optim-maximize, cross-entropy-arms, training-primitives, ordered-gradient-sum, grad-accumulation, training-chunked-lm-head, training-mlp-sessions, public-residual-dropout, public-numeric-metadata, fn-catboost-auto-learning-rate, fn-training-accumulate-grads, fn-training-chunked-lm-head-loss, fn-training-clip-grad-norm, fn-training-cross-entropy, fn-training-embedding-backward, fn-training-embedding-forward, fn-training-linear-backward, fn-training-linear-forward, fn-training-mlp-inference-sessions, fn-training-residual-dropout, fn-training-residual-dropout-backward, fn-training-rms-norm-backward, fn-training-rms-norm-forward, nn-tr-optim-state | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| resample | `_mojolearn_resample_host.so` | `_mojolearn_resample` | bootstrap, permutation-test, monte-carlo, resample-bca, resample-unpaired, resample-perm-samples, resample-utils, fn-resample-bootstrap, fn-resample-indices, fn-resample-monte-carlo, fn-resample-permutation-test, fn-resample-resample | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| mamba | `_mojolearn_mamba_host.so` | `_mojolearn_mamba` | mamba2, mamba2-dtlimit, mamba1, mamba3, mamba1-bf16w, mamba1-int8w, mamba2-bf16w, mamba2-int8w, mamba3-bf16w, mamba3-int8w, mamba1-decode-session, mamba2-decode-session, mamba3-decode-session | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| arima | `_mojolearn_arima_host.so` | `_mojolearn_arima` | arima, arima-011, arima-seasonal-c, arima-exog, arima-exog-seasonal, psd-arima, psd-forecast-arima | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| embedding | `_mojolearn_embedding_host.so` | `_mojolearn_embedding` | embedding, embedding-sort, nn-ep-embedding | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| embedding_infer | `_mojolearn_embedding_infer_host.so` | `_mojolearn_embedding` when its reference binding is not built | no | Embedding (embedding) | tools/classical_host_gate.py and tools/identity_break.py | yes |
| ivf | `_mojolearn_ivf_host.so` | `_mojolearn_ivf` | ivf, ivf-euclidean, ivf-extend, ivf-filter, ivf-short-fill, ivf-distributed | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| ivf_search | `_mojolearn_ivf_search_host.so` | `_mojolearn_ivf` when its reference binding is not built | no | IVFIndex (ivf, ivf-euclidean, ivf-extend, ivf-filter) | tools/classical_host_gate.py and tools/identity_break.py | yes |
| forecast | `_mojolearn_forecast_host.so` | `_mojolearn_arima`, `_mojolearn_tsa` when its reference binding is not built | no | ARIMA, ExponentialSmoothing, kpss_test (arima, arima-011, arima-seasonal-c, holtwinters, holtwinters-multiplicative, arima-exog, arima-exog-seasonal) | tools/classical_host_gate.py and tools/identity_break.py | yes |
| transformer | `_mojolearn_transformer_host.so` | `_mojolearn_transformer` | transformer, transformer-window, transformer-bf16w, transformer-int8w, transformer-decode-session, transformer-decode-load-state, nn-ep-transformer-block | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| runtime_classical | `_mojolearn_runtime_classical_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_trees | `_mojolearn_runtime_trees_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_family | `_mojolearn_runtime_family_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_cluster | `_mojolearn_runtime_cluster_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_metrics | `_mojolearn_runtime_metrics_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_linalg | `_mojolearn_runtime_linalg_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_prep | `_mojolearn_runtime_prep_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_composition | `_mojolearn_runtime_composition_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_decomp | `_mojolearn_runtime_decomp_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_linear | `_mojolearn_runtime_linear_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_catalog | `_mojolearn_runtime_catalog_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_xseq | `_mojolearn_runtime_xseq_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_byte_trainer | `_mojolearn_runtime_byte_trainer_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_parallel | `_mojolearn_runtime_parallel_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_neural | `_mojolearn_runtime_neural_host.so` | loaded by path | no | no | python/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries | yes |
| runtime_sequential | `_mojolearn_runtime_sequential_host.so` | loaded by path | no | Sequential | python/mojolearn/tests/test_runtime_sequential_partition.py | yes |
| runtime_manifold | `_mojolearn_runtime_manifold_host.so` | loaded by path | umap, x-ann-tsne, x-ann-tsne-pca, x-decomp-manifold, x-decomp-umap-options | UMAP, TSNE, Isomap, ClassicalMDS, MDS, LocallyLinearEmbedding | python/mojolearn/tests/test_runtime_manifold_partition.py | yes |
| runtime_model_selection | `_mojolearn_runtime_model_selection_host.so` | loaded by path | x-metrics-splitters | model_selection.KFold, model_selection.LeavePOut, model_selection.GridSearchCV | python/mojolearn/tests/test_runtime_model_selection_partition.py | yes |
| nlme | `_mojolearn_nlme_host.so` | `_mojolearn_nlme` | nlme, pmx-nlme-replicates, nlme-saem, nlme-nmtran | no | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| nlme_ext | `_mojolearn_nlme_ext_host.so` | `_mojolearn_nlme_ext` | no | no | tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml) | yes |
| pkpd | `_mojolearn_pkpd_host.so` | `_mojolearn_pkpd` | fn-pkpd-expm, fn-pkpd-expm-multiply, fn-pkpd-simulate-analytic, fn-pkpd-simulate-expm, fn-pkpd-simulate-rk45, fn-pkpd-simulate-bdf | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| pharmadev | `_mojolearn_pharmadev_host.so` | `_mojolearn_pharmadev` | fn-pharmadev-nca, fn-pharmadev-bioequivalence, fn-pharmadev-drm, fn-pharmadev-pbpk | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| mcrisk | `_mojolearn_mcrisk_host.so` | `_mojolearn_mcrisk` | fn-mcrisk-bs, fn-mcrisk-iv, fn-mcrisk-sde, fn-mcrisk-price, fn-mcrisk-american, fn-mcrisk-var, fn-mcrisk-mcvar, fn-mcrisk-copula | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| geostat | `_mojolearn_geostat_host.so` | `_mojolearn_geostat` | fn-geostat-variogram, fn-geostat-fit, fn-geostat-kriging, fn-geostat-local | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| chem | `_mojolearn_chem_host.so` | `_mojolearn_chem` | chem-read, chem-morgan, chem-paths, chem-descriptors, chem-select | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_linear | `_mojolearn_x_linear_host.so` | `_mojolearn_x_linear` | x-sgd-clf, x-sgd-reg, x-glm-poisson, x-glm-gamma, x-glm-tweedie, x-huber, x-bayes-ridge, x-ard, x-lars, x-lasso-lars, x-quantile, x-perceptron, x-pa-clf, x-pa-reg, x-sgd-ocsvm, x-ridge-clf, x-ridge-cv, x-lasso-cv, x-enet-cv, x-logistic-cv, x-isotonic, x-glm-poisson-sw, x-huber-sw, x-quantile-sw, x-sgd-clf-w, x-sgd-reg-sw, x-ridge-clf-w, x-ridge-cv-sw, x-bayes-ridge-sw, x-logistic-cv-w, x-lasso-lars-pos, x-lasso-cv-pos, x-huber-outliers, x-sgd-clf-proba, x-logistic-cv-proba, x-ridge-cv-kfold, check-generic-linear, generic-attrs-linear, generic-digest-linear, generic-params-linear, generic-pickle-linear, check-generic-kernel, generic-attrs-kernel, generic-digest-kernel, generic-params-kernel, generic-pickle-kernel, m-huber-score, x-ard-score, x-bayes-ridge-score, x-enet-cv-score, x-glm-gamma-score, x-glm-poisson-score, x-glm-tweedie-score, x-isotonic-fit-transform, x-isotonic-methods, x-lars-score, x-lasso-cv-score, x-lasso-lars-score, x-logistic-cv-score, x-pa-clf-score, x-pa-reg-score, x-perceptron-score, x-quantile-score, x-ridge-clf-score, x-ridge-cv-score, x-sgd-clf-score, x-sgd-ocsvm-score-samples, x-sgd-reg-score | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_cluster | `_mojolearn_x_cluster_host.so` | `_mojolearn_x_cluster` | x-cluster-minibatch-kmeans, x-cluster-bisecting-kmeans, x-cluster-meanshift, x-cluster-optics, x-cluster-affinity-propagation, x-cluster-bgmm, x-cluster-minibatch-options, x-cluster-bisecting-options, x-cluster-meanshift-binned, x-cluster-optics-metrics, x-cluster-ap-precomputed, x-cluster-bgmm-inits, x-cluster-bgmm-covtypes, x-cluster-minibatch-partial, x-cluster-gmm-options, x-cluster-dbscan-metrics, x-cluster-hdbscan-epsilon, x-cluster-kmeans-init, x-cluster-agglo-linkages, x-cluster-agglo-connectivity, x-cluster-spectral-affinities, x-cluster-harmony, x-cluster-som, x-cluster-flowsom, check-generic-cluster, generic-attrs-cluster, generic-digest-cluster, generic-params-cluster, generic-pickle-cluster, x-cluster-affinity-propagation-fit-predict, x-cluster-bgmm-fit-predict, x-cluster-bgmm-score, x-cluster-bisecting-kmeans-fit-calls, x-cluster-bisecting-kmeans-score, x-cluster-meanshift-fit-predict, x-cluster-minibatch-kmeans-fit-calls, x-cluster-minibatch-kmeans-score, x-cluster-optics-fit-predict | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_neighbors | `_mojolearn_x_neighbors_host.so` | `_mojolearn_x_neighbors` | x-neighbors-lof, x-neighbors-nearest-centroid, x-neighbors-ocsvm, x-neighbors-kpca, x-neighbors-poly-sketch, x-neighbors-additive-chi2, x-neighbors-skewed-chi2, x-neighbors-label-propagation, x-neighbors-label-spreading, x-neighbors-knn-imputer, x-neighbors-pagerank, x-neighbors-connected-components, x-neighbors-louvain, x-neighbors-leiden, x-neighbors-snn, x-neighbors-paga, x-neighbors-svgp, x-neighbors-fingerprint, x-neighbors-fingerprint-knn, x-neighbors-phenograph, x-neighbors-gamma-scale, x-neighbors-svm-weights, x-neighbors-svc-sigmoid, x-neighbors-svc-multiclass, x-neighbors-krr-options, x-neighbors-svm-precomputed, x-neighbors-km-kernels, x-neighbors-gp-cov, x-neighbors-metrics, x-neighbors-svr-kernels, x-neighbors-svc-probability, check-generic-neighbors, fn-connected-components, generic-attrs-neighbors, generic-digest-neighbors, generic-params-neighbors, generic-pickle-neighbors, x-decomp-eigh-wide-kpca-fit, x-neighbors-additive-chi2-fit-transform, x-neighbors-knn-imputer-fit-transform, x-neighbors-label-propagation-score, x-neighbors-label-spreading-score, x-neighbors-lof-decision-function, x-neighbors-louvain-fit-predict, x-neighbors-leiden-fit-predict, x-neighbors-nearest-centroid-score, x-neighbors-ocsvm-fit-predict, x-neighbors-ocsvm-score-samples, x-neighbors-poly-sketch-fit-transform, x-neighbors-skewed-chi2-fit-transform, x-neighbors-svc-multiclass-score, x-neighbors-svgp-score, x-neighbors-spatial-neighbors, x-neighbors-spatial-autocorr, x-neighbors-spatial-ripley, x-neighbors-spatial-nhood, x-neighbors-radius-estimators | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_decomp | `_mojolearn_x_decomp_host.so` | `_mojolearn_x_decomp` | x-decomp-ipca, x-decomp-grp, x-decomp-srp, x-decomp-nmf, x-decomp-fastica, x-decomp-factor-analysis, x-decomp-spectral-rbf, x-decomp-lu, x-decomp-lstsq-rsvd, x-decomp-pls, x-decomp-dict-learning, x-decomp-sparse-pca, x-decomp-lda, x-decomp-manifold, x-decomp-robust-cov, x-decomp-als, x-decomp-pca-randomized, x-decomp-umap-options, x-decomp-eigh-wide-linalg, x-decomp-eigh-wide-fastica, x-decomp-eigh-wide-rotation, x-decomp-eigh-wide-factor-analysis, x-decomp-eigh-wide-mincovdet, x-decomp-eigh-wide-kpca, x-decomp-rsvd-rank-deficient, public-sparse-encode, check-generic-decomp, fn-jl-min-dim, fn-lstsq, fn-lu-factor, fn-lu-solve, fn-randomized-svd, fn-solve, fn-sparse-encode, generic-attrs-decomp, generic-digest-decomp, generic-params-decomp, generic-pickle-decomp, m-isomap-reconstruction-error, m-robust-cov-methods, x-decomp-dict-learning-inverse, x-decomp-factor-analysis-score, x-decomp-ipca-fit-calls, x-decomp-lda-fit-calls, x-decomp-lda-perplexity, x-decomp-pls-fit-calls, x-decomp-robust-cov-fit-predict, x-decomp-sparse-pca-fit-calls, x-decomp-srp-fit-calls, x-decomp-pca-csr | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_prep | `_mojolearn_x_prep_host.so` | `_mojolearn_x_prep` | x-prep-robust-scaler, x-prep-maxabs-scaler, x-prep-ordinal-encoder, x-prep-onehot-encoder, x-prep-target-encoder, x-prep-simple-imputer, x-prep-kbins, x-prep-gaussian-nb, x-prep-multinomial-nb, x-prep-bernoulli-nb, x-prep-lda, x-prep-qda, x-prep-quantile-transformer, x-prep-power-transformer, x-prep-normalizer, x-prep-total-count-normalizer, x-prep-log1p-transformer, x-prep-clipped-standard-scaler, x-prep-highly-variable-genes, x-prep-regress-out, x-prep-scrublet, x-prep-arcsinh-transformer, x-prep-polynomial-features, x-prep-spline-transformer, x-prep-binarizer, x-prep-label-encoder, x-prep-label-binarizer, x-prep-multilabel-binarizer, x-prep-iterative-imputer, x-prep-variance-threshold, x-prep-select-kbest, x-prep-mutual-info, x-prep-rfe, x-prep-rfe-no-round, x-prep-complement-nb, x-prep-categorical-nb, x-prep-priors, x-prep-robust-scaler-unit-variance, x-prep-simple-imputer-indicator, x-prep-inverse-transforms, x-prep-encoder-options, x-prep-da-solvers, x-prep-nb-weights, x-prep-score-edges, x-prep-encoder-categories, x-prep-user-objects, x-prep-nb-partial, x-prep-infrequent, x-prep-label-binarizer-multilabel, x-prep-kbins-methods, x-prep-mi-discrete, x-prep-kbins-weights, x-prep-spline-options, x-prep-iterative-options, x-prep-scaler-options, check-generic-prep, fn-chi2, fn-rank-genes-groups, fn-rank-genes-logreg, fn-woe-binning, fn-scorecard-points, fn-stability-index, fn-ks-2samp, fn-logistic-inference, fn-select-features-by-iv, fn-rankdata, fn-f-classif, fn-f-regression, fn-mutual-info-classif, fn-mutual-info-regression, fn-r-regression, generic-attrs-prep, generic-digest-prep, generic-params-prep, generic-pickle-prep, m-gridsearch-methods, x-prep-bernoulli-nb-methods, x-prep-binarizer-fit-transform, x-prep-categorical-nb-methods, x-prep-complement-nb-methods, x-prep-encoder-categories-fit-transform, x-prep-gaussian-nb-methods, x-prep-inverse-transforms-fit-transform, x-prep-iterative-imputer-fit, x-prep-label-encoder-inverse, x-prep-lda-methods, x-prep-maxabs-scaler-fit-transform, x-prep-mi-discrete-fit-transform, x-prep-multilabel-binarizer-fit-calls, x-prep-multinomial-nb-methods, x-prep-normalizer-fit-transform, x-prep-qda-methods, x-prep-robust-scaler-fit-transform, x-prep-score-edges-rfe-fit-transform, x-prep-score-edges-rfe-methods, x-prep-simple-imputer-fit-transform, x-prep-spline-options-fit-transform, x-prep-variance-threshold-fit-transform | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_sequence | `_mojolearn_x_sequence_host.so` | `_mojolearn_x_sequence` | sequence-lstm, sequence-gru, sequence-rmsprop, sequence-adagrad, sequence-autoarima, sequence-stl, sequence-var, sequence-mlp-classifier-partial, sequence-mlp-regressor-partial, sequence-mlp, sequence-rnn, sequence-lion, sequence-adafactor, sequence-adafactor-maximize, sequence-lamb, sequence-adamax, sequence-nadam, sequence-lr-schedulers, sequence-layernorm, sequence-theta, sequence-croston, sequence-ets, sequence-garch, sequence-prophet, sequence-moe, sequence-tape-sequential, sequence-tape-program, sequence-blocks-cnn1d, sequence-blocks-resnet1d, sequence-blocks-inceptiontime, sequence-blocks-gru-lengths, sequence-blocks-lstm-lengths, sequence-composed-transformer, sequence-composed-mamba1, sequence-composed-mamba2, sequence-composed-mamba3, sequence-composed-recurrent, sequence-composed-conv1d, sequence-composed-losses, sequence-composed-losses-3, sequence-composed-losses-4, sequence-composed-log-softmax-ctc, sequence-blocks-bigru-lengths, sequence-blocks-bilstm, sequence-projected-lstm, sequence-blocks-projected-lstm, sequence-rnn-weighted-steps, sequence-rnn-bidi-options, sequence-rnn-step-widths, sequence-rnn-padding-labels, sequence-rnn-partial-step, sequence-attention-encoder, sequence-attention-cross, sequence-nnconv-transpose, sequence-nnconv-pools, sequence-nnconv-pads, sequence-nnconv-upsample, sequence-nnconv-shuffle, sequence-composed-activations, sequence-composed-activations-2, sequence-composed-train-step, sequence-composed-train-step-ce, sequence-composed-train-steps, sequence-composed-blocks, sequence-composed-mamba1-block, sequence-composed-mamba2-block, sequence-composed-moe, sequence-composed-state, sequence-composed-cov-act, sequence-composed-pads2d-grad, sequence-language-model, sequence-norms-resnet1d-gn, sequence-norms-instance, sequence-optim-rmsprop, sequence-optim-adagrad, sequence-optim-lamb, sequence-optim-adafactor, sequence-optim-nadam-radam, sequence-optim-adamax-adadelta, sequence-composed-conv3d, sequence-composed-pool3d, sequence-composed-unet, sequence-autocast-unet, sequence-autocast-dense, sequence-autocast-conv1d, sequence-autocast-conv3d, sequence-autocast-sliding-window, sequence-resident-weights, sequence-composed-conv-transpose3d, sequence-composed-upsample3d, sequence-composed-layer-objects, sequence-composed-unet3d, sequence-composed-3d-flip, sequence-sliding-window, sequence-composed-afno2d, sequence-moe-backward, sequence-export-roundtrip, sequence-onnx-import, sequence-program-save-load, sequence-device-tensor, sequence-onnx-import-ops, sequence-onnx-import-readers, sequence-adafactor-device, sequence-lamb-device, sequence-optimizer-state, sequence-layernorm-backward, public-theta-variants, check-generic-sequence, fn-layer-norm-backward, fn-layer-norm-forward, generic-attrs-sequence, generic-digest-sequence, generic-params-sequence, generic-pickle-sequence, m-autoarima-predict, m-prophet-add-seasonality, nn-ep-layernorm, nn-ep-moe, nn-ep-rnn-state, nn-ep-sequential-conv, nn-ep-sequential-dense, nn-ep-sequential-lm, nn-pg-imported-program, nn-pg-program-decode, nn-pg-session-blocks, ops-per-step-weighted-embedding, ops-loss-fold-num-den, nn-tr-schedules, nn-tr-seqopt-state, ops-scan-cell, public-theta-variants-forecast, sequence-croston-forecast, sequence-ets-forecast, sequence-theta-forecast, ops-param-groups, ops-param-groups-program-fit, training-param-groups, ops-scatter-segment, sequential-param-groups, ops-attention-qkv, nn-cbw-custom-vjp, nn-gradcheck, ops-batch-source-resume, ops-composed-cases, ops-resize, ops-conv-layers, ops-pool-window, ops-pool-adaptive, ops-public-tensor-math, ops-public-control-graph, ops-layer-norms, ops-layer-activations, ops-layer-attention, ops-layer-losses, ops-layer-ctc, ops-layer-ssm, ops-select-reduce, ops-special-count, ops-flip, ops-count-samplers, neural-scvi, ops-gnn-nn-conv, ops-gnn-dmpnn, ops-gnn-mesh-block, ops-scatter-nd-nms, ops-scatter-nd-grad, ops-spectral | no | tools/algos_lane_check.sh (pass 1: CPU == GPU bitwise) | yes |
| x_trees | `_mojolearn_x_trees_host.so` | `_mojolearn_x_trees` | trees-dt-clf, trees-dt-reg, trees-dt-random, trees-rf-weighted, trees-et-deviance, trees-gbdt-multirmse, trees-gbdt-importances, trees-bagging-clf, trees-bagging-reg, trees-adaboost-clf, trees-adaboost-reg, trees-random-embedding, trees-voting-clf, trees-voting-reg, trees-stacking-clf, trees-stacking-reg, trees-multioutput, trees-onevsrest, trees-calibrated, trees-oob-cv-link, trees-shap-tree, trees-shap-kernel, trees-shap-permutation, trees-import-model, trees-shap-interactions, trees-shap-gbdt, multioutput-ridge, check-generic-trees, generic-attrs-trees, generic-digest-trees, generic-params-trees, generic-pickle-trees, m-dt-reg-methods, m-multioutput-clf-score, m-multioutput-ridge-score, m-stacking-reg-calls, m-voting-clf-calls, trees-adaboost-clf-methods, trees-adaboost-reg-score, trees-bagging-clf-score, trees-bagging-reg-score, trees-calibrated-score, trees-dt-clf-methods, trees-onevsrest-score, trees-random-embedding-fit-transform, trees-stacking-clf-fit-transform, trees-stacking-clf-score, trees-voting-reg-fit-transform, trees-voting-reg-methods | no | tools/algos_lane_check.sh | yes |
| x_cnn | `_mojolearn_x_cnn_host.so` | `_mojolearn_x_cnn` | x-cnn-conv2d, x-cnn-conv1d, x-cnn-pool, x-cnn-trainer, x-cnn-batchnorm, x-cnn-dropout2d, x-cnn-globalpool, x-cnn-resnet-block, x-cnn-gcn, x-cnn-sage, x-cnn-conv-options, x-cnn-pool-options, x-cnn-bn-options, x-cnn-gnn-options, x-cnn-gnn-disabled-options, x-cnn-trainer-options, public-cnn-layer-fit, public-cnn-classifier-predict, nn-ep-cnn-fits, nn-ep-cnn-layers | no | tools/identity_break.py (tools/algos_lane_check.sh) | yes |
| x_ann | `_mojolearn_x_ann_host.so` | `_mojolearn_x_ann` | x-ann-ivf-pq, x-ann-tsne, x-ann-tsne-pca, x-ann-cagra, x-ann-cagra-filter, x-ann-ivf-sq, x-ann-refine, x-ann-refine-euclidean, x-ann-filter, x-ann-ivf-rabitq, fn-refine, x-ann-knn-graph, x-ann-knn-graph-ivf, x-ann-knn-graph-ivf-all | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_metrics | `_mojolearn_x_metrics_host.so` | `_mojolearn_x_metrics` | x-metrics-classification, x-metrics-regression, x-metrics-ranking, x-metrics-cluster, x-metrics-splitters, x-metrics-search, x-metrics-classification-report, x-metrics-permutation-test-score, public-scorer-factories, public-validation-learning-curves, public-randomized-search, check-generic-other, check-generic-series, check-generic-survival, check-generic-survx, check-generic-stats, check-generic-causal, check-generic-seqmc, check-generic-randstreams, check-generic-geostat, check-generic-nlme, check-generic-tokenizer, check-generic-msel, fn-metrics-adjusted-mutual-info-score, fn-metrics-auc, fn-metrics-average-precision-score, fn-metrics-balanced-accuracy-score, fn-metrics-brier-score-loss, fn-metrics-calinski-harabasz-score, fn-metrics-class-likelihood-ratios, fn-metrics-classification-report, fn-metrics-cohen-kappa-score, fn-metrics-contingency-matrix, fn-metrics-coverage-error, fn-metrics-d2-absolute-error-score, fn-metrics-d2-brier-score, fn-metrics-d2-log-loss-score, fn-metrics-d2-pinball-score, fn-metrics-d2-tweedie-score, fn-metrics-davies-bouldin-score, fn-metrics-dcg-score, fn-metrics-det-curve, fn-metrics-explained-variance-score, fn-metrics-fbeta-score, fn-metrics-hamming-loss, fn-metrics-hinge-loss, fn-metrics-jaccard-score, fn-metrics-label-ranking-average-precision-score, fn-metrics-label-ranking-loss, fn-metrics-matthews-corrcoef, fn-metrics-max-error, fn-metrics-mean-absolute-percentage-error, fn-metrics-mean-gamma-deviance, fn-metrics-mean-pinball-loss, fn-metrics-mean-poisson-deviance, fn-metrics-mean-squared-log-error, fn-metrics-mean-tweedie-deviance, fn-metrics-median-absolute-error, fn-metrics-multilabel-confusion-matrix, fn-metrics-ndcg-score, fn-metrics-normalized-mutual-info-score, fn-metrics-pair-confusion-matrix, fn-metrics-precision-recall-fscore-support, fn-metrics-roc-curve, fn-metrics-root-mean-squared-log-error, fn-metrics-top-k-accuracy-score, fn-metrics-zero-one-loss, fn-msel-check-cv, fn-msel-cross-val-predict, fn-msel-cross-val-score, fn-msel-cross-validate, fn-msel-default-folds, fn-msel-learning-curve, fn-msel-permutation-test-score, fn-msel-split-descriptor, fn-msel-train-test-split, fn-msel-validation-curve, generic-attrs-other, generic-digest-other, generic-params-other, generic-pickle-other, generic-attrs-series, generic-digest-series, generic-params-series, generic-pickle-series, generic-attrs-survival, generic-digest-survival, generic-params-survival, generic-pickle-survival, generic-attrs-survx, generic-digest-survx, generic-params-survx, generic-pickle-survx, generic-attrs-stats, generic-digest-stats, generic-params-stats, generic-pickle-stats, generic-attrs-causal, generic-digest-causal, generic-params-causal, generic-pickle-causal, generic-attrs-seqmc, generic-digest-seqmc, generic-params-seqmc, generic-pickle-seqmc, generic-attrs-randstreams, generic-digest-randstreams, generic-params-randstreams, generic-pickle-randstreams, generic-attrs-geostat, generic-digest-geostat, generic-params-geostat, generic-pickle-geostat, generic-attrs-nlme, generic-digest-nlme, generic-params-nlme, generic-pickle-nlme, generic-attrs-tokenizer, generic-digest-tokenizer, generic-params-tokenizer, generic-pickle-tokenizer, generic-attrs-msel, generic-digest-msel, generic-params-msel, generic-pickle-msel | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_fft | `_mojolearn_x_fft_host.so` | `_mojolearn_x_fft` | fn-fft-c2c, fn-fft-real, fn-fft-nd, fn-fft-helpers, fn-fft-sht | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_image | `_mojolearn_x_image_host.so` | `_mojolearn_x_image` | fn-image-resample | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_pmx | `_mojolearn_x_pmx_host.so` | `_mojolearn_x_pmx` | pmx-vpc, pmx-vpc-pc-blq, pmx-npde, pmx-npde-inverse | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_survival | `_mojolearn_x_survival_host.so` | `_mojolearn_x_survival` | fn-survival-km, fn-survival-logrank, fn-survival-cox, fn-survival-metrics | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_stats | `_mojolearn_x_stats_host.so` | loaded by path | fn-stats-rank, fn-stats-ttest, fn-stats-fdr | mannwhitneyu, ranksums, wilcoxon, ttest_ind, ttest_rel, ttest_1samp, false_discovery_control, multipletests | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_randstreams | `_mojolearn_x_randstreams_host.so` | `_mojolearn_x_randstreams` | fn-randstreams-draws, fn-randstreams-qmc | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_statespace | `_mojolearn_x_statespace_host.so` | `_mojolearn_x_statespace` | fn-statespace-kf, fn-statespace-nl, fn-statespace-uc | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_seqmc | `_mojolearn_x_seqmc_host.so` | `_mojolearn_x_seqmc` | fn-seqmc-hmm-categorical, fn-seqmc-hmm-gaussian, fn-seqmc-pf-bootstrap, fn-seqmc-pf-auxiliary | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_signal | `_mojolearn_x_signal_host.so` | `_mojolearn_x_signal` | fn-signal-lfilter, fn-signal-sos, fn-signal-filtfilt, fn-signal-resample, fn-signal-design, fn-signal-spectral, fn-signal-stft, fn-signal-wavelet, fn-signal-changepoint | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_astro | `_mojolearn_x_astro_host.so` | `_mojolearn_x_astro` | fn-astro-attitude, fn-astro-frames, fn-astro-geodesy, fn-astro-orbits | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_optimize | `_mojolearn_x_optimize_host.so` | `_mojolearn_x_optimize` | fn-optimize-qp, fn-optimize-lp-pdlp, fn-optimize-lp-simplex, fn-optimize-minimize, usermodel-optimize | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_survx | `_mojolearn_x_survx_host.so` | `_mojolearn_x_survx` | fn-survx-aj, fn-survx-finegray, fn-survx-csh, fn-survx-aft | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_mixedmodels | `_mojolearn_x_mixedmodels_host.so` | `_mojolearn_x_mixedmodels` | fn-mixed-gee, fn-mixed-lmm, fn-mixed-glmm | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_causal | `_mojolearn_x_causal_host.so` | loaded by path | fn-causal-ipw, fn-causal-dr, fn-causal-match, fn-causal-uplift | LogisticRegressionPropensityModel, IPWEstimator, DRLearner, NearestNeighborMatch, SLearner, TLearner, XLearner | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_conformal | `_mojolearn_x_conformal_host.so` | `_mojolearn_x_conformal` | fn-conformal-split-regression, fn-conformal-split-classification, fn-conformal-cross, fn-conformal-cqr, fn-conformal-aci, fn-conformal-split-estimators | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_bayes | `_mojolearn_x_bayes_host.so` | `_mojolearn_x_bayes` | bayes-nuts, bayes-hmc-rwm, bayes-diagnostics, usermodel-bayes | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_pde | `_mojolearn_x_pde_host.so` | `_mojolearn_x_pde` | fn-pde-heat, fn-pde-transport, fn-pde-shallow-water, fn-pde-spectral | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_medimg | `_mojolearn_x_medimg_host.so` | `_mojolearn_x_medimg` | fn-medimg-seg-metrics, fn-medimg-regions, fn-medimg-registration | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_neuralops | `_mojolearn_x_neuralops_host.so` | `_mojolearn_x_neuralops` | fn-neuralops-graph, fn-neuralops-gat, fn-neuralops-mpnn, fn-neuralops-operators | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_portfolio | `_mojolearn_x_portfolio_host.so` | `_mojolearn_x_portfolio` | fn-portfolio-qp, fn-portfolio-risk-parity | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
| x_survx_rsf | `_mojolearn_x_survx_rsf_host.so` | `_mojolearn_x_survx_rsf` | fn-survx-rsf | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |<!--/fact-->

## The import question, measured

`transformer_backward_oracle.mojo` computes entirely on the host but imports
three names from `gemm/checks/gemm_backward.mojo`, which imports
`max.gpu.host`, and `IdentityTrace` from `core/identity_trace.mojo`, which does
too. `bindings/_mojolearn_byte_lm_host.mojo` says "HOST ONLY. No DeviceContext,
no kernel, no GPU, and nothing imported from the GPU side." Whether that rule
is enforced decided whether a CPU trainer needed a refactor of shared certified
files, so it was measured rather than argued from the comment.

`training/checks/byte_lm_host_bwd_probe.mojo` imports the oracle and the host
step and compiles with no accelerator target. **Exit 0 on all seven runners,
x86-64, ARM64 and Apple.** So the rule is policy the toolchain does not enforce
here, no shared file has to move, and no GPU code path is touched.

The same probe compiles `byte_lm_host_backward.mojo`, which nothing else
imports and which therefore no build would otherwise check. Its first pass
produced three errors, all the same rule, that reading a `List` out of a tuple
is an explicit copy or a transfer. Nothing structural failed, no import was
rejected and no oracle was missing.

The GPU backward is a useful starting point rather than a translation problem.
It contains no float atomic anywhere. Every place that needs a fold or a
scatter is written so one thread owns one output cell and accumulates in a
fixed ascending order, or work is partitioned so ownership is exclusive, and
there is an "eager" attention backward whose kernels are one thread per output
cell with serial chains. That is a sequential algorithm that happens to run on
a GPU.

One thing to establish rather than assume: the GPU's default attention
backward is the fused path, and a host version would follow the eager one, so the
two must be shown to agree bitwise.
