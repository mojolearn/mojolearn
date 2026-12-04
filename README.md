# Mojolearn

[![PyPI](https://img.shields.io/pypi/v/mojolearn.svg)](https://pypi.org/project/mojolearn/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23829035.svg)](https://doi.org/10.5281/zenodo.23829035)

**Bitwise-Identical Machine Learning Across GPU and CPU Vendors.**

Mojolearn is a machine-learning library whose default configuration produces
bitwise-identical results across Apple M-series, NVIDIA and AMD GPUs, and Arm and
x86-64 CPUs. Results agree bit for bit, not merely within a numerical tolerance.
It supports training and inference for over 100 machine-learning algorithms in
over a dozen families, from decision trees to neural networks.

- **Over 100 machine-learning algorithms in over a dozen families.** Neural
  networks from MLPs, CNNs and recurrent networks to transformers, Mamba,
  attention/state-space hybrids and decoder language models; gradient boosting,
  random forests and other tree ensembles; linear models, kernel methods and
  Gaussian processes; clustering, nearest neighbors and vector search;
  decomposition and manifold learning; time series; statistics, survival analysis
  and causal inference; pharmacometrics and single-cell omics.
- **Check the claim yourself.** `python -m mojolearn verify` runs the library's
  identity checks on your own machine against the recorded reference, and every
  fitted model has a `digest_`: print it on two machines and compare.
- **[Compose your own algorithms](https://docs.mojolearn.org/user_guide/custom_models.html).**
  Models you build from Mojolearn's operations inherit the same bitwise
  identity across GPU and CPU vendors.
- **Serve models trained elsewhere.** Neural models trained in other
  frameworks can be served with identical outputs across vendors.
- **Move training between vendors, or share it across them.** A training run can
  be handed off from one GPU vendor to another mid-run, or shared by GPUs of
  different vendors at once, and the training state after every step is bitwise
  identical to a single-device run's.
- **A language model trained twice, the same bits.** Two instances of a
  162-million-parameter GPT-3 Small-shaped model were trained along different
  hardware routes across Apple, NVIDIA and AMD GPUs, including a segment trained
  jointly by an NVIDIA H100 and an AMD MI325X in separate machines, and agreed bit
  for bit at all 5,000 optimizer steps
  ([training experiment](https://mojolearn.org/#experiment)).
- **Full FP32 training.** Neural training runs in full FP32 floating-point
  arithmetic. Transformer inference uses a 15-bit integer profile with exact
  sums by default, and full FP32 is one setting away
  ([numeric profiles](https://docs.mojolearn.org/user_guide/numeric_modes.html#numeric-profiles)).
- **Every algorithm runs on the Mac's own GPU**, where other libraries do not run
  decision trees and classical machine learning.

One Mojo codebase implements these algorithms across Metal, CUDA and HIP
under a shared numerical contract. Mojo compiles code for different GPUs,
but maintaining that contract and implementing the algorithms is original
work.

## Why it matters

A model may serve predictions on NVIDIA GPUs, run locally on an Apple laptop
and later be evaluated on an AMD server. With identical weights and inputs,
different GPUs normally return different output bits, so hardware becomes
another variable in serving, regression testing and auditing. In a tree
learner one rounding difference can change the winning split and every node
beneath it. In a training loop it perturbs a gradient, then the optimizer
state, then every step after that.

Mojolearn removes hardware from that list. A team can test a deployed model
on different hardware, replay a recorded decision during an audit, replace
serving hardware without numerical change, and resume a checkpoint on
another vendor's GPU on the same trajectory as uninterrupted training.

## How it works

Floating-point addition is not associative, and GPU vendors differ in
reduction order, fused multiply-add contraction, denormal handling, square
root, tie-breaking and elementary functions. Recompiling does not fix any of
that. Mojolearn's numerical contract fixes the operations that determine
model bits, including reduction order, rounding and elementary functions,
and leaves tiling, thread layout, memory placement and kernel scheduling
free, so each backend can be tuned for its own hardware without changing a
bit. The kernels are Mojolearn's own, written in Mojo, and replace vendor
math routines wherever their results would depend on the backend. The Python
package is the public API and the PyPI distribution; every numerical kernel
runs in Mojo.

## Algorithms

The table shows representative methods, with related estimator variants grouped together.

| family | algorithms and components |
|---|---|
| neural blocks and optimizers | transformers, cross-attention, grouped-query attention, Mamba-1/2/3, MLPs, RNNs, LSTMs, GRUs, custom recurrent cells, mixture of experts, layer normalization, embeddings, sequential model builder, Adam, AdamW, SGD, RMSprop, Adagrad, Adamax, NAdam, Lion, Adafactor, LAMB, step, exponential and one-cycle learning-rate schedules, gradient clipping |
| convolutional and graph networks | 1-D, 2-D and 3-D convolutions, 1-D, 2-D and 3-D transposed convolutions, pixel shuffle, max, average and adaptive pooling, dropout, batch normalization, upsampling, residual blocks, CNN classifiers, U-Net, adaptive Fourier neural operators, GCN, GraphSAGE, GAT, GIN and message-passing convolutions, spectral convolutions, DeepONet |
| language models and tokenization | decoder language models, byte-level language models, byte-level BPE tokenization |
| boosting | symmetric-tree, depth-wise, loss-guided and ordered boosting; AdaBoost, DART |
| trees and ensembles | decision trees, random forests, extremely randomized trees, isolation forests, bagging, voting, stacking, random trees embedding, one-vs-rest and multi-output wrappers, probability calibration, tree, kernel and permutation SHAP explainers, imported XGBoost and LightGBM models |
| clustering | k-means, mini-batch and bisecting k-means, DBSCAN, HDBSCAN, agglomerative, spectral, mean shift, OPTICS, affinity propagation, Gaussian and Bayesian Gaussian mixtures, self-organizing maps, Louvain |
| neighbors, density and search | nearest neighbors, k-NN, radius neighbors, random ball cover, nearest centroid, kernel density, local outlier factor, label propagation and spreading, IVF-Flat, IVF-PQ, IVF-SQ, IVF-RaBitQ, CAGRA, Tanimoto and MinMax fingerprint similarity search, PageRank, connected components |
| linear models | least squares, ridge, lasso, elastic net, logistic regression, SGD, Huber, Poisson, Gamma, Tweedie, Bayesian ridge, ARD, Lars, quantile and isotonic regression, perceptron, passive-aggressive |
| kernel methods and Gaussian processes | SVMs, one-class SVM, kernel ridge, Gaussian process regression and classification, sparse variational GP, Nyström, random Fourier and chi-square features, polynomial count sketch |
| decomposition and manifold | PCA, incremental and kernel PCA, truncated SVD, NMF, ICA, factor analysis, PLS, CCA, dictionary learning, sparse PCA, latent Dirichlet allocation, UMAP, t-SNE, Isomap, MDS, LLE, spectral embedding, alternating least squares, Gaussian and sparse random projections |
| time series | ARIMA, AutoARIMA, Holt-Winters, ETS, STL, VAR, Theta, Croston, GARCH, Prophet-style forecasting, KPSS |
| preprocessing and probabilistic models | scalers, encoders, imputers, discretization, quantile and power transforms, polynomial and spline features, feature selection, naive Bayes, discriminant analysis, robust covariance estimation (minimum covariance determinant), elliptic-envelope outlier detection, bootstrap, permutation tests, Monte Carlo integration |
| statistics and survival | Mann-Whitney, Wilcoxon, t and Kolmogorov-Smirnov tests with permutation and Monte Carlo p-values, multiple-testing corrections, logistic-regression inference, Kaplan-Meier, log-rank tests, Cox proportional hazards, concordance, time-dependent AUC and Brier scores, weight-of-evidence binning, scorecards, stability indices, Aalen-Johansen and Fine-Gray competing risks, cause-specific Cox, Weibull, exponential, log-normal and log-logistic accelerated failure time models, random survival forests |
| pharmacometrics | population nonlinear mixed-effects models (FO, FOCE, FOCEI, Laplace, SAEM), NONMEM control streams, compartment and ODE dosing simulation, visual predictive checks, NPDE, noncompartmental analysis, bioequivalence, dose-response models, PBPK simulation |
| single-cell and spatial omics | normalization, highly variable genes, Scrublet, Harmony, scVI, Leiden, PhenoGraph, PAGA, diffusion pseudotime, FlowSOM, marker genes, spatial neighbors and statistics |
| mixed models and causal inference | linear mixed models, mixed GLMs, GEE, propensity scores, inverse probability weighting, doubly robust learner, S-, T- and X-learners, nearest-neighbor matching, uplift and Qini curves |
| conformal prediction and Bayesian inference | split, cross, conformalized-quantile and adaptive conformal prediction, random-walk Metropolis, Hamiltonian Monte Carlo, NUTS, R-hat and effective sample size |
| state space and sequential Monte Carlo | Kalman, extended and unscented Kalman filters, unobserved components, categorical and Gaussian hidden Markov models, particle filters |
| geostatistics and random streams | empirical variograms, variogram models, simple, ordinary, universal and 3-D ordinary kriging, random streams, Sobol and Halton sequences |
| optimization and PDE solvers | linear and quadratic programming, nonlinear minimization, heat, advection, wave and shallow-water solvers, spectral Poisson, heat and Burgers solvers |
| chemistry | SMILES parsing, Morgan and path fingerprints, molecular descriptors, Butina clustering, MaxMin picking |
| medical imaging | Dice, IoU, Hausdorff and surface-distance metrics, connected components, binary morphology, rigid and affine registration |
| quantitative finance | Black-Scholes prices and Greeks, implied volatility, GBM, Ornstein-Uhlenbeck and Heston paths, Monte Carlo European, Asian, barrier and American options, value at risk and expected shortfall, Gaussian, Student-t, Clayton, Gumbel and Frank copulas, minimum-variance, mean-variance, maximum-Sharpe and risk-parity portfolios |
| astrodynamics and geodesy | quaternion algebra and interpolation, geodetic, ECEF, ENU, NED and ECI frame transforms, haversine and Vincenty distances |
| linear algebra and transforms | matrix products, Cholesky, QR, LU, eigendecomposition, SVD, least squares, fast Fourier and spherical harmonic transforms |
| signal processing | IIR, FIR and second-order-section filtering, zero-phase filtering, Butterworth, Chebyshev and windowed FIR design, polyphase resampling, Welch and periodogram spectra, short-time Fourier transforms and spectrograms, cross spectral density, discrete, continuous and packet wavelet transforms, CUSUM, PELT and Bayesian online changepoint detection |

Also provided: user-defined models and backward rules; activation checkpointing; evaluation metrics; cross-validation; CPU inference for saved models; stepwise decoding with explicit state; checkpoint-loaded causal language models; BF16 and INT8 weight storage; tokenized corpora; image and volume resampling; multi-GPU execution plans; the verifier.

## Numeric modes

`identical` is the default. You can request `fast` on Apple, NVIDIA and AMD
GPUs for every family whose wheel carries fast kernels; the
[support matrix](SUPPORT_MATRIX.md#numeric-modes) lists them.

| mode | contract |
|---|---|
| `identical` | The default. In `identical` mode, Mojolearn returns the same bits on Apple M-series, NVIDIA and AMD GPUs. |
| `fast` | Opt-in mode for throughput. Results can vary across runs and devices. |

The `identical` contract is across hardware within one release. Mojolearn is
alpha: a release may change `identical` output bits (a faster or more accurate
route), provided the new bits agree on every supported vendor and the CPU.
Compare runs made with the same release.

Select a mode per estimator with `numeric_mode=`, per process with
`mojolearn.set_numeric_mode(...)`, or before import with
`MOJOLEARN_NUMERIC_MODE`. A configuration that cannot meet its mode's
contract raises a named error rather than silently returning something
weaker.

## Install

```sh
pip install mojolearn   # Mac: Apple GPU; Linux: NVIDIA or AMD GPU, or CPU
```

macOS arm64 wheels include Apple Metal support. On Linux x86-64,
`pip install mojolearn` installs `mojolearn-core` with both GPU packages,
`mojolearn-nvidia` and `mojolearn-amd`, and selects the backend for the GPU it
finds. To install one vendor only:

```sh
pip install mojolearn-nvidia   # Linux: mojolearn-core + NVIDIA
pip install mojolearn-amd      # Linux: mojolearn-core + AMD
```

Both platforms also support CPU training and inference.

Optional extras install the libraries of optional front-ends; none changes a numerical result:

```sh
pip install "mojolearn[verify]"     # NumPy, for the verifier's fixtures
pip install "mojolearn[torch]"      # PyTorch and ONNX export, for run_torch
pip install "mojolearn[anndata]"    # anndata and mudata, for the AnnData and MuData front-ends
pip install "mojolearn[medimage]"   # nibabel and pydicom, for NIfTI and DICOM files
```

The NVIDIA wheel includes native `sm_89` kernels for Ada GPUs and `sm_80` PTX
for NVIDIA GPUs with compute capability 8.0 or later, including A100 and H100.
The AMD wheel includes `gfx942` kernels for MI300X and MI325X. See [NVIDIA PTX](docs/NVIDIA_PTX_IDENTITY.md).

Mojolearn never substitutes the CPU for a GPU it cannot serve.

```sh
mojolearn doctor
```

reports what the installed wheel supports on this machine.

## Quick start

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((100_000, 20), dtype=np.float32)
y = (X[:, 0] + X[:, 1] > 1.0).astype(np.float32)

model = mojolearn.GradientBoosting(loss="Logloss", n_estimators=200, max_depth=6)
model.fit(X, y)
print(model.predict_proba(X[:5]))
print(model.numeric_mode_used(), mojolearn.vendor())
print(model.digest_)
```

Run the example on two supported devices and compare the printed digests.
For your own data, use the same input bytes in the same row order, seed,
settings and Mojolearn release on both machines.

## Rank items within queries

Pass one contiguous group of rows per query and supply one query ID per row.
For integer relevance grades from 0 to 30, use
`GradientBoosting(loss="lambdarank")` or `GradientBoosting(loss="rank_xendcg")`.
Both objectives support symmetric, depth-wise and leaf-wise trees. Set
`grow_policy="Lossguide"` for leaf-wise growth and `cat_features` for categorical
columns. Pass `eval_set=(X_valid, relevance_valid, query_ids_valid)` and
`eval_at=k` to select the best iteration by mean held-out NDCG@k. The default
cutoff is 30. `test_loss_curve_` reports one minus this score. `predict` returns
a score per item and `loss_curve_` reports one minus training NDCG@30.

Use `loss="QuerySoftMax"` for nonnegative, real-valued relevance. Pass query IDs
and optional per-row weights. The training curve reports the weighted mean
negative log probability at CatBoost's default scale and curvature regularization.
It accepts numeric features on symmetric trees and takes its query groups from the training set.

For `QueryRMSE`, `PairLogit`, and `YetiRank`, specify categorical columns on the
estimator and supply the validation set's own query IDs when fitting.

```python
ranker = mojolearn.GradientBoosting(loss="QueryRMSE", cat_features=[0])
ranker.fit(X_train, relevance, group_id=query_ids,
           eval_set=(X_valid, valid_relevance, valid_query_ids))
```

## Build your own model

`mojolearn.Sequential` builds and trains a model layer by layer, and `mojolearn.ops.Session` gives you
the operations, losses, metrics and data steps themselves, with gradients, so you can compose your own
algorithm on the GPU. What you build keeps the same bits on Apple M-series, NVIDIA and AMD GPUs and on
Arm and x86-64 CPUs in `identical` mode. See
[Compose your own models](https://docs.mojolearn.org/user_guide/custom_models.html) and the
[autograd reference](https://docs.mojolearn.org/user_guide/autograd.html).

## Check it yourself

You do not have to take the claim on trust. The wheel ships the results
recorded on Apple, NVIDIA, AMD and the CPU, and a verifier that checks your
machine against them. Install the `verify` extra (NumPy, for the verifier's
fixtures) first:

```sh
python -m pip install "mojolearn[verify]"
```

Verification has two profiles, classic (classical training and inference,
saved-model inference) and neural (neural training, backward and optimizer
checks), and `--all` runs both:

```sh
python -m mojolearn verify             # classic lanes on the base fixture
python -m mojolearn verify --quick     # one representative classic lane per family
python -m mojolearn verify --classic   # every classic lane, all nine fixtures
python -m mojolearn verify --neural    # every neural training, backward and optimizer lane, all nine fixtures
python -m mojolearn verify --all       # both profiles in one run and one report
```

**What it checks.** Each lane is fitted on your machine and its output hashes are
compared with the references recorded on Apple, NVIDIA, AMD and the CPU; on a GPU
install the GPU and CPU results are also compared directly. `--all` adds the
single-device checks: captured programs, graphs, generation, loaded language
models and saved programs. Every report names what it ran and what it left out.
It runs on a CPU-only install, or on one GPU for the GPU checks.

**See that it can fail.** `python -m mojolearn verify --tamper-test` changes one
input by one ULP and shows verify catch it. `verify --coverage` lists which APIs
the fixtures exercise and which injected faults each lane catches; release
testing builds the kernels with each fault and records that the check fails.

**See the two paths.** `python -m mojolearn verify --show-paths [LANE]` shows what
the CPU and the GPU each did to reach the same bits, from the saved record.

**Your own model.** A saved program carries its report (`Program.save` writes
`<file>.verify.json`), and `python -m mojolearn verify-model <file>` checks each output
against it on another device.

Each check reports its comparison with the recorded references; a missing
reference reads OWED and an inapplicable property is named. The base install
does not need NumPy; the `verify` extra adds it. [docs/VERIFY.md](docs/VERIFY.md)
describes the verifier and [docs/VERIFY_EXTERNALLY.md](docs/VERIFY_EXTERNALLY.md)
shows how to check the claims from outside the project.

## Scope

The guarantee holds for the same code revision, numerical profile, input
bytes, hyperparameters and seed, in identical mode, on configurations the
verification record covers. Weights trained in
another framework reproduce under Mojolearn's arithmetic, not that
framework's. [SUPPORT_MATRIX.md](SUPPORT_MATRIX.md) lists the verified
devices and configurations.

## Documentation

- **[docs.mojolearn.org](https://docs.mojolearn.org)**: install, user guide and API reference
  (source in [docs-site/](docs-site/))
- [Install picker](https://mojolearn.org/get-started) and project site: [mojolearn.org](https://mojolearn.org)
- [Support matrix](SUPPORT_MATRIX.md)
- [Verification](docs/VERIFY.md)
- [Changelog](CHANGELOG.md)
- [Roadmap](ROADMAP.md)
- [Getting started as a contributor](docs/START_HERE.md)
- [Contributing](CONTRIBUTING.md) and [governance](GOVERNANCE.md)

## Trademarks and affiliation

Mojolearn is an independent project by Andrew Hendel, licensed under
Apache-2.0. It is not affiliated with, sponsored by, or endorsed by Modular,
Inc. MAX® and Mojo® are trademarks of Modular, Inc. Binary wheels include
unmodified Modular runtime components redistributed under Modular's own
license; see [NOTICE](NOTICE).

## Citation

To cite Mojolearn, cite the paper: Andrew Hendel, *Bitwise-Identical Machine Learning
Across GPU and CPU Vendors*, 2026, [10.5281/zenodo.23829035](https://doi.org/10.5281/zenodo.23829035)
([CITATION.cff](CITATION.cff)). To refer to the software, use the concept DOI
[10.5281/zenodo.22068632](https://doi.org/10.5281/zenodo.22068632), which resolves to the newest release.

The paper's measurements were taken on the 0.8.9 and 0.8.10 releases (September 2026;
evidence archive [10.5281/zenodo.22864165](https://doi.org/10.5281/zenodo.22864165)).
Releases 0.8.55 through 0.8.64 carry a known timing regression; a fix is in progress.
This affects speed only, not the bits.
