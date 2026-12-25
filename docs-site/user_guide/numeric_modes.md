# Numeric modes

Every Mojolearn computation runs under one of two numeric modes. The mode is a promise about the
output bits, not a different algorithm: the estimator, its hyperparameters and its API are the same in
every mode.

## What each mode promises

| Mode | Promise |
|---|---|
| `identical` | The default. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. |
| `fast` | Opt-in mode for throughput. Results can vary across runs and devices. |

Four things to know about `identical`:

- It holds within one release. Bits may change between releases, for example when a kernel moves to a
  faster or more accurate fold order. Compare runs made with the same release.
- It covers the supported configurations: the families, settings and devices listed in the
  [support matrix](../notes/support_matrix.md).
- It is an FP32 guarantee about Mojolearn's own arithmetic. Weights trained in another framework
  reproduce under Mojolearn's arithmetic, not that framework's.
- Every NaN Mojolearn gives back has one bit pattern: the quiet NaN with the sign bit clear and an empty
  payload (float32 `0x7FC00000`, float64 `0x7FF8000000000000`, float16 `0x7E00`, bfloat16 `0x7FC0`).
  This holds for outputs, fitted attributes, parameters, saved models and digests. A NaN you pass in
  and get back, such as a missing value an imputer keeps, an identity transform's output or an array
  transformed in place with `copy=False`, also comes back in this pattern, not with its original
  payload or sign. NaN still compares as NaN, so only code that inspects the bits sees the change.

## Which kernels run

`fast` runs on a GPU whose wheel carries fast kernels for the family:

| Family | Apple GPUs | NVIDIA and AMD GPUs (Linux) |
|---|---|---|
| Trees: gradient boosting, random forests, extra trees | `fast` | `fast` |
| Classical ML: clustering, neighbors, decomposition, linear and kernel models, SVM, Gaussian processes, mixtures, preprocessing, metrics, time series, manifold learning, linear algebra | `fast` | `fast` |
| Neural blocks: transformer, Mamba, embedding, training primitives, MLP inference sessions | `fast` | `fast` |
| Byte-level language-model training | `fast` | `fast` |
| Byte-level language-model inference, `CausalLM` | `fast` | `identical` only |

`device="cpu"` runs `identical`. On a CPU-only Linux installation, a request for `fast` uses the
`identical` kernels. Asking for `fast` where the family has no fast kernels raises an error that says
so and names `numeric_mode="identical"`.

### In the language packages

The C, C++, R, Rust, Go, Julia, Mojo, MATLAB and Lean 4 packages load one core library per device and mode (see
[Language packages](language_packages.md)):

| Library | Device | Mode |
|---|---|---|
| `libmojolearn_core` | CPU | `identical` |
| `libmojolearn_core_<target>_identical` | the GPU of `<target>` (`metal`, `sm_80`, `sm_89`, `gfx942`) | `identical` |
| `libmojolearn_core_<target>_fast` | the same GPU | `fast` |

A model made by a library runs on that library's device in that library's mode; `numeric_mode=None` means
the library's mode. Asking an `identical` library for `fast` runs its `identical` kernels, and asking a
`fast` library for `identical` is refused with an error that names the library to load instead. Each package
reports what it loaded (`column()` in most packages, `mojolearn_column()` in R and Julia).

## Selecting a mode

There are three ways to choose a mode. A narrower choice overrides a wider one.

| Scope | How |
|---|---|
| Process, before import | Set `MOJOLEARN_LIB_NAME` to a `fast` library, such as `mojolearn_core_sm_80_fast`, the `fast` library of every NVIDIA GPU (see [Devices and the CPU](devices.md#which-column-runs)) |
| Process, at runtime | `mojolearn.set_numeric_mode("fast")`, which returns the previous mode |
| One estimator | `numeric_mode=` on estimators whose constructor has it |

```python
import mojolearn

print(mojolearn.numeric_mode())                  # "identical" unless you changed it
previous = mojolearn.set_numeric_mode("fast")
# ... work under fast ...
mojolearn.set_numeric_mode(previous)             # restore
```

`set_numeric_mode` loads the requested mode's binaries immediately, so a mode that cannot be honored
fails on that line, not at a later `fit`.

Estimators that take `numeric_mode=` include `RandomForestClassifier`, `RandomForestRegressor`,
`ExtraTreesClassifier`, `ExtraTreesRegressor`, `DecisionTreeClassifier`, `GradientBoostingClassifier`,
`GradientBoostingRegressor`, `StandardScaler`, `MinMaxScaler`, `MLPClassifier` and the sequence and
time-series estimators except `ExponentialSmoothing` and `AutoARIMA`, which always use the process mode. Check an estimator's signature in the [API reference](../api/index.rst).
The default `numeric_mode=None` means "use the process mode".

```python
import numpy as np
from mojolearn import RandomForestClassifier

rng = np.random.default_rng(0)
X = rng.random((10_000, 20), dtype=np.float32)
y = (X[:, 0] > 0.5).astype(np.float32)

clf = RandomForestClassifier(n_estimators=100, numeric_mode="identical").fit(X, y)
print(clf.numeric_mode_used())
```

`numeric_mode_used()` reports the mode the estimator actually ran on, read back from the binary it
loaded rather than from the string you passed, and `vendor_used()` the backend (`"metal"`, `"cuda"`,
`"hip"` or `"cpu"`). Record them alongside results.

## Refusals

Asking a family for a mode it does not ship raises a `ValueError` that names the binding and the
missing mode. Mojolearn never runs a weaker mode in its place.

Some options are refused only because they would break the same-bits guarantee: an unpinned value, a start
with no seed, or a split over several GPUs whose arithmetic is not pinned. `identical` refuses them. `fast`
accepts them wherever it has a kernel. In both modes nothing is silently substituted: a request for several
GPUs never runs on one instead.

What `fast` accepts that `identical` refuses:

- **Training on device-resident arrays**: device-resident optimizer parameters and the training primitives on
  device arrays, residual dropout, and MLP inference sessions.
- **A seed of `None`** for the Lanczos eigensolver, which then draws a seed from the clock.
- **`PCA(svd_solver="full")`** on data with more columns than rows.
- **Coordinate descent over several GPUs** (`fit_coordinate_descent` with more than one device).
- **The `haversine` metric** for nearest neighbors on two-column latitude and longitude data, in radians.
- **Minkowski distances with a subnormal `p`**, computed in float64 on NVIDIA and AMD GPUs.
- **A NaN statistic in `bootstrap`**: a Pearson correlation of a constant column, or a BCa interval whose
  bias or acceleration is undefined, returns NaN as SciPy does.
- **The `amsgrad` option of Adam and AdamW** for parameters held on the host.
- **`weight=` of `cross_entropy`** on the GPU.
- **`initial_point` in `fit`** of `WeibullAFTFitter`, `LogNormalAFTFitter`, `LogLogisticAFTFitter` and
  `ExponentialAFTFitter`.
- **Matrix products in float64** on NVIDIA and AMD GPUs.

What stays refused in `fast`, each with an error that says so:

- mixed-precision training and the distributed optimizer;
- `Sequential` layers in a dtype other than float32;
- matrix products in float64 on Apple GPUs, which have no float64 arithmetic.

An unknown mode name raises `ValueError("numeric_mode must be fast, identical or None")`.
The verifier checks which kernels were loaded and requires identical arithmetic.
See [Verify on your hardware](verify.md).

## Numeric profiles

A numeric profile is a separate setting from the numeric mode. The mode is the promise; the profile is
the number format the matrix products compute in. Transformer language-model inference (`CausalLM`) uses `fixed15_v1` by default; every other family, Mamba models and all training use
`fp32_v1`. Other profiles are opt-in and apply only to the families they list. See
[Language models](language_models.md#hugging-face-checkpoints) for what `fixed15_v1` computes and how to choose `fp32_v1`
instead.

| Function | Purpose |
|---|---|
| `mojolearn.numeric_profile(use="inference")` | The profile a call that names none runs under |
| `mojolearn.set_numeric_profile(name, use="inference")` | Set the process default; returns the previous value |
| `mojolearn.numeric_profiles()` | Every registered profile, as dicts |
| `mojolearn.numeric_profile_measured(profile, vendor=None)` | Measured rows for a profile |

A profile under `identical` keeps the cross-vendor promise, just as `fp32_v1` does. Choosing a profile
never changes the mode. See [Runtime and numeric modes](../api/runtime.rst).

## What to use when

- **Report and publish in `identical`.** It is the default and the only mode whose results another
  person can reproduce on other supported hardware with the same release.
- **Explore in `fast`** on a GPU, for example during hyperparameter search, then rerun the
  configuration you keep in `identical`.
- Record `mojolearn.__version__`, `numeric_mode_used()`, `mojolearn.vendor()` and
  `mojolearn.gpu_arch()` with any result you intend to compare.
