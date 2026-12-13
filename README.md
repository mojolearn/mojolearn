# Mojolearn

[![PyPI](https://img.shields.io/pypi/v/mojolearn.svg)](https://pypi.org/project/mojolearn/)
<!-- generated DOI badge (tools/ops/gen_adapters.py --lang citation, from capi/citation.json; do not edit) -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23829034.svg)](https://doi.org/10.5281/zenodo.23829034)
<!-- end generated DOI badge -->

**Bitwise-Identical Machine Learning Across GPU and CPU Vendors.**

Train a model on an NVIDIA GPU, serve it from an AMD server, check it on a Mac:
the output bits are the same. Not close, not within a tolerance: the same.
Mojolearn does this for over 100 machine-learning algorithms in over a dozen
families, from decision trees to transformers, for training and for inference,
on Apple M-series, NVIDIA and AMD GPUs and on Arm and x86-64 CPUs.

One core library serves 433 estimators and 540 functions, with packages for
Python, C, C++, R, Rust, Go, Julia, Mojo, MATLAB and GNU Octave.

**The proof.** Two instances of a 162-million-parameter GPT-3 Small-shaped model
were trained along different hardware routes across Apple, NVIDIA and AMD GPUs,
including a segment trained jointly by an NVIDIA H100 and an AMD MI325X in
separate machines. They agreed bit for bit at all 5,000 optimizer steps
([training experiment](https://mojolearn.org/#experiment)).

## Quick start

```sh
pip install mojolearn   # Mac: Apple GPU; Linux: NVIDIA or AMD GPU, or CPU
```

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((100_000, 20), dtype=np.float32)
y = (X[:, 0] + X[:, 1] > 1.0).astype(np.float32)

model = mojolearn.GradientBoosting(loss="Logloss", n_estimators=200, max_depth=6)
model.fit(X, y)
print(mojolearn.vendor(), model.digest_)
```

Run it on a Mac, an NVIDIA machine and an AMD machine. The digest is the same on all three.

The same model from R and from C++, through the same core library:

```r
library(mojolearn)
m <- kmeans_fit(X, n_clusters = 2, random_state = 7)
predict(m, X)
fitted_digest(m)
```

```cpp
mojolearn::KMeans::Params params;
params.n_clusters = 2;
params.random_state = 7;
mojolearn::KMeans km(params);
km.fit(mojolearn::MatrixView<const double>(X, rows, cols));
std::cout << km.fitted_digest() << "\n";
```

The language packages are generated from the core library's description of itself, so a name has the same
parameters, defaults and error messages in each
([language packages](https://docs.mojolearn.org/user_guide/language_packages.html)).

## Check it yourself

The wheel ships the results recorded on Apple, NVIDIA, AMD and the CPU, and a
verifier that checks your machine against them:

```sh
mojolearn doctor                      # what the installed wheel supports on this machine
python -m mojolearn verify --quick    # one representative lane per family, against the recorded references
```

`python -m mojolearn verify --tamper-test` changes one input by one ULP and shows
the verifier catch it. Every fitted model has a `digest_`: print it on two
machines and compare. The verifier is part of the core library too, so every
language package runs it (`verify_lanes`, `verify_model`, `verify_recipe`).
The full protocol, every profile and how to check the
claims from outside the project are in [docs/VERIFY.md](docs/VERIFY.md) and
[docs/VERIFY_EXTERNALLY.md](docs/VERIFY_EXTERNALLY.md).

## What you get

- **Over 100 machine-learning algorithms in over a dozen families.** Neural
  networks from MLPs, CNNs and recurrent networks to transformers, Mamba,
  attention/state-space hybrids and decoder language models; gradient boosting,
  random forests and other tree ensembles; linear models, kernel methods and
  Gaussian processes; clustering, nearest neighbors and vector search;
  decomposition and manifold learning; time series; statistics, survival analysis
  and causal inference; pharmacometrics and single-cell omics.
- **[Compose your own algorithms](https://docs.mojolearn.org/user_guide/custom_models.html).**
  Models you build from Mojolearn's operations inherit the same bitwise
  identity across GPU and CPU vendors.
- **Serve models trained elsewhere.** Neural models trained in other
  frameworks can be served with identical outputs across vendors.
- **Move training between vendors, or share it across them.** A training run can
  be handed off from one GPU vendor to another mid-run, or shared by GPUs of
  different vendors at once, and the training state after every step is bitwise
  identical to a single-device run's.
- **Full FP32 training.** Neural training runs in full FP32 floating-point
  arithmetic. Transformer inference uses a 15-bit integer profile with exact
  sums by default, and full FP32 is one setting away
  ([numeric profiles](https://docs.mojolearn.org/user_guide/numeric_modes.html#numeric-profiles)).
- **Every algorithm runs on the Mac's own GPU**, where other libraries do not run
  decision trees and classical machine learning.
- **One library, nine languages.** C programs call the core library
  directly; the C++, R, Rust, Go, Julia, Mojo, MATLAB / GNU Octave and
  Python-over-C packages are generated from its own description of itself.
  A model file saved in one language loads in another.
- **Sparse data and medical images.** Sparse matrices (CSR, CSC, COO) go in
  as they are; NIfTI, Analyze, MGH, PAR/REC and DICOM files are read and
  written by the core.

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
math routines wherever their results would depend on the backend. Everything
runs in one core library written in Mojo, behind a plain C interface
(`capi/mojolearn_core.h`); each language package passes its arrays to that
library and returns its results, and computes nothing itself.

## Numeric modes

| mode | contract |
|---|---|
| `identical` | The default. In `identical` mode, Mojolearn returns the same bits on Apple M-series, NVIDIA and AMD GPUs. |
| `fast` | Opt in for peak throughput on one device. Results can vary across runs and devices. |

`identical` puts cross-vendor reproducibility first: a fixed arithmetic order
and Mojolearn's own portable kernels on every device. `fast` is available on
Apple, NVIDIA and AMD GPUs for every family whose wheel carries fast kernels;
the [support matrix](SUPPORT_MATRIX.md#numeric-modes) lists them.

**Versioning.** Within a release, the bits are the same on every supported GPU
and CPU. Between releases the bits can change as kernels get faster and more
accurate, always on every vendor together. Compare runs made with the same
release.

**Strict by design.** Mojolearn fails fast with a named error instead of
silently falling back. In `identical` mode, an option that would break the
same-bits guarantee (an unpinned value, an unseeded start, a vendor-dependent
path) is refused. In `fast` mode those options are accepted wherever a `fast`
kernel exists, including multi-GPU runs; an option with no `fast` kernel yet is
refused with an error that says so. In both modes nothing is silently
substituted: the CPU never stands in for a GPU it cannot serve, and a request
for several devices never quietly runs on one.

Select a mode per estimator with `numeric_mode=`, per process with
`mojolearn.set_numeric_mode(...)`, or before import with
`MOJOLEARN_NUMERIC_MODE`.

The guarantee holds for the same release, numerical profile, input bytes,
hyperparameters and seed, in `identical` mode, on supported devices and
configurations. Weights trained in another framework reproduce under
Mojolearn's arithmetic, not that framework's.
[SUPPORT_MATRIX.md](SUPPORT_MATRIX.md) lists the supported devices and
configurations.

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
pip install "mojolearn[torch]"      # PyTorch and ONNX export, for run_torch
pip install "mojolearn[anndata]"    # anndata and mudata, for the AnnData and MuData front-ends
```

NIfTI and DICOM files are read and written by the core itself and need no extra.

The NVIDIA wheel includes native `sm_89` kernels for Ada GPUs and `sm_80` PTX
for NVIDIA GPUs with compute capability 8.0 or later, including A100 and H100.
The AMD wheel includes `gfx942` kernels for MI300X and MI325X. See [NVIDIA PTX](docs/NVIDIA_PTX_IDENTITY.md).

`mojolearn doctor` reports what the installed wheel supports on this machine.

The other language packages load the core library of one device and mode:
`libmojolearn_core` (the CPU, `identical`) or
`libmojolearn_core_<target>_<identical|fast>` for a GPU (`metal`, `sm_80`,
`sm_89`, `gfx942`). Each package's README in this repository ([C](capi/README.md),
[C++](cpp/README.md), [R](r/README.md), [Rust](rust/README.md),
[Go](go/mojolearn/README.md), [Julia](julia/Mojolearn.jl/README.md),
[MATLAB and Octave](matlab/README.md), [Python over C](python_capi/README.md))
says how to build and load it.

## Build your own model

`mojolearn.Sequential` builds and trains a model layer by layer, and `mojolearn.ops.Session` gives you
the operations, losses, metrics and data steps themselves, with gradients, so you can compose your own
algorithm on the GPU. What you build keeps the same bits on Apple M-series, NVIDIA and AMD GPUs and on
Arm and x86-64 CPUs in `identical` mode. See
[Compose your own models](https://docs.mojolearn.org/user_guide/custom_models.html) and the
[autograd reference](https://docs.mojolearn.org/user_guide/autograd.html). Sessions, programs, `Sequential`,
the optimizers, schedules and blocks are part of the core library, so the same composition is available from
every language package, and a recipe file describes a model and its data for any of them to fit and compare
([compose models in any language](https://docs.mojolearn.org/user_guide/compose_any_language.html)).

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

Ranking objectives for gradient boosting (LambdaRank, XE-NDCG, QuerySoftMax,
QueryRMSE, PairLogit, YetiRank) are described in [docs/RANKING.md](docs/RANKING.md).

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

<!-- generated citation (tools/ops/gen_adapters.py --lang citation, from capi/citation.json; do not edit) -->
To cite Mojolearn, cite the paper: Andrew Hendel, *Bitwise-Identical Machine Learning Across GPUs and CPUs*, 2026, [doi:10.5281/zenodo.23829034](https://doi.org/10.5281/zenodo.23829034) ([PDF](https://mojolearn.org/paper.pdf), [CITATION.cff](CITATION.cff)).
To refer to the software, use the concept DOI [doi:10.5281/zenodo.22068632](https://doi.org/10.5281/zenodo.22068632), which resolves to the newest release.
<!-- end generated citation -->

Using a specific release? Run `python -m mojolearn --cite` to generate BibTeX with your exact installed version.

The paper's measurements were taken on the 0.8.9 and 0.8.10 releases (September 2026;
evidence archive [10.5281/zenodo.22864165](https://doi.org/10.5281/zenodo.22864165)).
Releases 0.8.55 through 0.8.64 carry a known timing regression; a fix is in progress.
This affects speed only, not the bits.
