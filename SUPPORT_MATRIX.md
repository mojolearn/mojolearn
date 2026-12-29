# Support matrix

This page states what Mojolearn supports: platforms, Python versions, devices,
numeric modes, the public API by family and what runs on a CPU. Release notes
are in [CHANGELOG.md](CHANGELOG.md), and `mojolearn doctor` reports what the
installed wheel supports on the machine it runs on.

## Platforms and wheels

| Wheel | GPU backend | GPU architectures carried | CPU |
|---|---|---|---|
| macOS arm64 | Apple Metal | Apple silicon (built at the M1 ISA floor) | Apple silicon host |
| Linux x86-64 | NVIDIA CUDA (`mojolearn-nvidia`) and AMD HIP (`mojolearn-amd`), each installed with `mojolearn-core`; `pip install mojolearn` installs both | CUDA native `sm_89` and `sm_80` PTX, HIP `gfx942` | x86-64 host |

Both wheels carry every CPU host binding listed under
[The CPU surface](#the-cpu-surface), so both train and predict on a machine
with no GPU. The NVIDIA loader prefers compatible native code. On other
NVIDIA GPUs with compute capability 8.0 or later, including A100 and H100,
the driver compiles the bundled PTX. On AMD, the GPU architecture must
match the packaged code.

## Python versions

CPython 3.10, 3.11, 3.12, 3.13 and 3.14 on both wheels.

## Language packages

The core library, `libmojolearn_core`, serves 435 estimators and 562 functions through a C interface
(`src/capi/mojolearn_core.h`). One library file serves one device and one numeric mode:

| Library | Device | Mode |
|---|---|---|
| `libmojolearn_core` | CPU (macOS arm64, Linux x86-64) | `identical` |
| `libmojolearn_core_metal_identical`, `_metal_fast` | Apple GPU | `identical`, `fast` |
| `libmojolearn_core_sm_80_*` | NVIDIA GPU, compute capability 8.0 or newer | `identical`, `fast` |
| `libmojolearn_core_sm_89_identical` | NVIDIA GPU, compute capability 8.9 | `identical` |
| `libmojolearn_core_gfx942_*` | AMD GPU (MI300X, MI325X) | `identical`, `fast` |

In the Python wheels, the GPU libraries of each vendor ship compressed in one archive, and the files of the library
chosen for your GPU are unpacked the first time it is loaded
([Install](docs-site/install.md#the-gpu-libraries)). The native archives for the other languages carry them unpacked.

| Language | Package | Minimum version |
|---|---|---|
| C | `src/capi/` | a C compiler |
| C++ | `cpp/` | C++17 |
| R | `r/mojolearn` | R 4.0 |
| Rust | `rust/` | Rust 1.77 |
| Go | `go/mojolearn` | Go 1.21 |
| Julia | `julia/Mojolearn.jl` | Julia 1.9 |
| Mojo | `src/mojo_api/` | the Mojo toolchain the library is built with |
| MATLAB and GNU Octave | `matlab/mojolearn` | Octave 7 |
| Python over the C library | `python_capi/` | Python 3.10 |

Each generated package lists, at the top of its generated files, any name it does not offer and why.

## Supported devices

The installation requirements above apply to the current wheel.

| Vendor | Device | Architecture | Backend |
|---|---|---|---|
| Apple | M4 | Apple silicon | Metal |
| NVIDIA | H100 | `sm_90a` | CUDA |
| NVIDIA | A100 | `sm_80` | CUDA |
| NVIDIA | RTX 4090, L40S | `sm_89` | CUDA |
| AMD | MI325X | `gfx942` | HIP |
| AMD | MI300X | `gfx942` | HIP |
| CPU | x86-64 (Linux) | x86-64 | CPU library |
| CPU | Apple silicon (macOS) | arm64 | CPU library |

## Numeric modes

| Mode | Contract |
|---|---|
| `identical` | The default. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. CPU coverage is documented per API. |
| `fast` | Opt-in mode for throughput. Results can vary across runs and devices. |

`fast` runs on a GPU whose wheel carries fast kernels for the selected family:

| Family | Apple GPUs | NVIDIA and AMD GPUs (Linux) |
|---|---|---|
| Trees: gradient boosting, random forests, extra trees | `fast` | `fast` |
| Classical ML: clustering, neighbors, decomposition, linear and kernel models, SVM, Gaussian processes, mixtures, preprocessing, metrics, time series, manifold learning, linear algebra | `fast` | `fast` |
| Neural blocks: transformer, Mamba, embedding, training primitives, MLP inference sessions | `fast` | `fast` |
| Byte-level language-model training | `fast` | `fast` |
| Byte-level language-model inference, `CausalLM` | `fast` | `identical` |

`device='cpu'` runs `identical`. On a CPU-only Linux installation, a request
for `fast` uses the identical kernels.

Options refused only to keep the same-bits guarantee are refused in
`identical`; `fast` accepts them wherever it has a kernel, including the
multi-GPU drivers. What `fast` accepts and what it still refuses is listed in
[Numeric modes](https://docs.mojolearn.org/user_guide/numeric_modes.html#refusals).

Select a process mode with `mojolearn.set_numeric_mode(...)` or the
`MOJOLEARN_NUMERIC_MODE` environment variable. Estimators that accept
`numeric_mode=` override the process mode per call. Asking a
family for a mode it does not ship
raises a named error rather than returning something weaker.

`identical` is a claim about certified fixtures and configurations, not about
arbitrary shapes, parameters, hardware, drivers or future builds. The enforced
identity paths are listed in the [identity-path ledger](IDENTITY_PATHS.md).

## Public API by family

Every name below is exported from `mojolearn` or one of its submodules.

| Family | Public API |
|---|---|
| Gradient boosting | `GradientBoosting`, `GradientBoostingClassifier`, `GradientBoostingRegressor`, `OrderedRMSE`, `ExperimentalTwoLevelFeatureFreq` |
| Random forests and Extra Trees | `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, `IsolationForest` |
| Saved-model tree inference | `load_model(path, device="cpu")`, `GradientBoosting.from_text`, the forests' `from_arrays` |
| Neighbors | `NearestNeighbors` (with `radius_neighbors` and `kneighbors_graph`), `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` |
| Clustering | `KMeans` (including `metric=` and `oversampling_factor=`), `DBSCAN`, `AgglomerativeClustering`, `SpectralClustering`, `HDBSCAN`, `hdbscan.approximate_predict`, `hdbscan.membership_vector`, `hdbscan.all_points_membership_vectors` |
| Mixture models | `GaussianMixture` |
| Linear models | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, `QNRegressor` |
| Support vector machines | `SVC`, `SVR`, `LinearSVC`, `LinearSVR` |
| Kernel methods | `KernelRidge`, `Nystroem`, `RBFSampler` |
| Gaussian processes | `GaussianProcessRegressor`, `GaussianProcessClassifier`, kernels `RBF`, `Matern`, `ConstantKernel`, `WhiteKernel` |
| Decomposition and manifolds | `PCA`, `TruncatedSVD`, `UMAP`, `SpectralEmbedding`, `manifold.spectral_embedding` |
| Density | `KernelDensity` |
| Preprocessing | `StandardScaler`, `MinMaxScaler` |
| Linear algebra | `Cholesky`, `matmul`, `linalg`, `lowbit` (bf16 and int8 weight storage) |
| Nearest-neighbor search index | `IVFIndex` |
| Resampling | `stats.bootstrap`, `stats.permutation_test`, `resample.monte_carlo_integrate` |
| Time series | `ARIMA`, `ExponentialSmoothing`, `kpss_test`, `select_d` |
| Metrics | `metrics` (classification, ranking, regression and clustering scores, `silhouette_score`, `trustworthiness` and more) |
| Model selection | `model_selection.cross_val_score` |
| Neural building blocks | `Embedding`, `TransformerBlock`, `Mamba1Block`, `Mamba2Block`, `Mamba3Block`, with their state classes |
| Neural inference | the blocks with `device="cpu"` |
| Training | `SGD`, `Adam`, `AdamW`, `clip_grad_norm_`, `cross_entropy`, and the `training` primitives `embedding_forward`, `embedding_backward`, `rms_norm_forward`, `rms_norm_backward`, `linear_forward`, `linear_backward` |
| Language models | `LanguageModelTrainer` (and its `for_inference`; on several GPUs with `devices=`, `schedule="replica"`, `"model_pool"` or `"offload"`), `LanguageModelConfig` |
| Tokenizers | `BpeTokenizer` (the user supplies the vocabulary), `lm_corpus` |
| Multi-GPU | the `devices` parameter of the estimators above that spread their fit and predictions (for example `LogisticRegression(devices=(0, 1))`), of `stats.bootstrap`, `stats.permutation_test`, `resample.monte_carlo_integrate` and of `model_selection.cross_val_score`; the queries of `NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor` and `KernelDensity`, the predictions of the forests and the search of `IVFIndex` with `devices`; `CausalLM(devices=...)`, one device per layer; `device_plan_log` |
| Cross-vendor training (experimental) | `mojolearn.cross_vendor` |
| Runtime | `numeric_mode`, `set_numeric_mode`, `vendor`, `gpu_arch` |

Querywise and pairwise gradient boosting losses and ranking metrics that are
not implemented are listed in [src/gbdt/NOT_IMPLEMENTED.tsv](src/gbdt/NOT_IMPLEMENTED.tsv).
Ordered multi-GPU training is described in
[docs/multi_gpu/README.md](docs/multi_gpu/README.md), and live training across
GPUs from different vendors in
[docs/CROSS_VENDOR_TRAINING.md](docs/CROSS_VENDOR_TRAINING.md).

## The CPU surface

A machine with a supported GPU trains on it. Every installation also carries the
CPU library, so a CPU-only install trains and predicts on the CPU, and saved
models predict on the CPU. The CPU column runs in `identical` mode and gives the
same bits as the Apple, NVIDIA and AMD columns; `python -m mojolearn verify`
checks it on the user's machine ([docs/VERIFY.md](docs/VERIFY.md)). An estimator
or function the CPU column does not serve refuses by name.

<!--fact:cpu_surface_counts-->954 of the 984 estimators and functions run on both the CPU and the GPU, 23 on the GPU only and 7 on the CPU only<!--/fact-->.

**Byte-level language model.** `LanguageModelTrainer.for_inference(..., device="cpu")` runs the forward pass
([docs/BYTE_LM_CPU_INFERENCE.md](docs/BYTE_LM_CPU_INFERENCE.md)) and
`LanguageModelTrainer(device="cpu")` runs training steps, forward, backward and the
AdamW update, reproducing the recorded GPU bytes. Identity is
claimed per model profile and batch shape. Saved forest and gradient boosting
engines are described in
[docs/FOREST_INFERENCE_ENGINES.md](docs/FOREST_INFERENCE_ENGINES.md).

The table below lists every estimator, function and method of an object that does
not run on both devices. It is generated from the C library's manifest
(`src/capi/mojolearn_api.json`, each entry's `devices`) by
`tools/docs_facts.py --write`, and `python3 tools/docs_facts.py --check` fails
when the table and the manifest disagree.

<!--fact:cpu_surface_table-->| name | kind | family or module | runs on |
|---|---|---|---|
| `HostGBDT` | estimator | GBDT | CPU only |
| `HostGBDT.from_file` | estimator | GBDT | CPU only |
| `IVFIndex` | estimator | NEIGHBORS | GPU only |
| `LanguageModelInference` | estimator | LM_BYTE | CPU only |
| `LanguageModelInference.from_checkpoint` | estimator | LM_BYTE | CPU only |
| `apply_kernel_method` | function | parallel_classical | GPU only |
| `bootstrap` | function | parallel_classical | GPU only |
| `fit_cholesky` | function | parallel_classical | GPU only |
| `fit_coordinate_descent` | function | parallel_classical | GPU only |
| `fit_dbscan` | function | parallel_classical | GPU only |
| `fit_gaussian_mixture` | function | parallel_classical | GPU only |
| `fit_gaussian_process` | function | parallel_classical | GPU only |
| `fit_gram_estimator` | function | parallel_classical | GPU only |
| `fit_hdbscan` | function | parallel_classical | GPU only |
| `fit_kernel_method` | function | parallel_classical | GPU only |
| `fit_kmeans` | function | parallel_classical | GPU only |
| `fit_logistic` | function | parallel_classical | GPU only |
| `fit_svm` | function | parallel_classical | GPU only |
| `from_bf16` | function | linalg_fast | GPU only |
| `host_model` | function |  | CPU only |
| `host_predict` | function |  | CPU only |
| `host_predict_proba` | function |  | CPU only |
| `matmul_bf16` | function | linalg_fast | GPU only |
| `monte_carlo_integrate` | function | parallel_classical | GPU only |
| `permutation_test` | function | parallel_classical | GPU only |
| `predict_gaussian_mixture` | function | parallel_classical | GPU only |
| `predict_gaussian_process` | function | parallel_classical | GPU only |
| `predict_svm` | function | parallel_classical | GPU only |
| `solve_cholesky` | function | parallel_classical | GPU only |
| `to_bf16` | function | linalg_fast | GPU only |<!--/fact-->

## Checking an install

`python -m mojolearn verify` checks the installed package against shipped
reference cards. See [verification](docs/VERIFY.md) and
[conformance bundles](docs/CONFORMANCE.md).
