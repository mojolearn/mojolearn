# Devices and the CPU

Mojolearn runs on Apple, NVIDIA and AMD GPUs, and trains and predicts on the CPU when no GPU is
present. An installation holds one compiled library per column (the CPU, or one GPU architecture) and
numeric mode, and `import mojolearn` opens exactly one of them for the whole process.

## Which column runs

```python
import mojolearn

print(mojolearn.column())     # {'device': 'gpu', 'vendor': 'cuda', 'numeric_mode': 'identical', 'library': ...}
print(mojolearn.vendor())     # 'metal', 'cuda', 'hip', or 'cpu' for the CPU column
print(mojolearn.gpu_arch())   # e.g. 'sm_89' or 'gfx942'; None for the CPU column and on Apple GPUs
```

`column()`, `vendor()` and `gpu_arch()` are read back from the loaded library, not guessed from the
platform. `gpu_arch_how()` says how the architecture was chosen.

The library is chosen at import, in this order:

1. `MOJOLEARN_LIB_NAME`, when it is set, names the library: `mojolearn_core` (the CPU column) or
   `mojolearn_core_<target>_<identical|fast>`, for example `mojolearn_core_sm_89_identical` or
   `mojolearn_core_metal_fast`. It must be one the installation holds; otherwise the import fails and
   lists the ones it holds.
2. Otherwise the installed `identical` GPU library whose device is present: on Apple silicon the Metal
   library; with an NVIDIA GPU the library built for its compute capability, else the portable library
   when the capability is 8.0 or newer; with an AMD GPU the library built for its architecture.
   With `MOJOLEARN_NUMERIC_MODE=fast` the same order picks a `fast` library: every NVIDIA GPU of
   compute capability 8.0 or newer uses `mojolearn_core_sm_80_fast`.
3. Otherwise the CPU library.

`MOJOLEARN_LIB_NAME=mojolearn_core`, set before import, runs the CPU column on purpose on any machine.

Two more variables point the import at a library outside the installed package, for a build from
source: `MOJOLEARN_LIB_DIR` (the directory holding the Mojolearn libraries) and
`MOJOLEARN_RUNTIME_LIB_DIR` (the directory holding the Mojo runtime libraries; it defaults to
`MOJOLEARN_LIB_DIR`).

## Choosing the device for one call

Estimators and functions that take `device=` run where it says: `None` (the default) on this
installation's device, `"cpu"` on the CPU even on a GPU machine, and `"gpu"` on the GPU (it
requires a GPU column and refuses otherwise). Both devices give the same bits, so a result
computed on the GPU can be checked on the CPU of the same machine.

```python
import numpy as np

X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
here = mojolearn.tanimoto_similarity(np.packbits(X > 0.5, axis=1))                   # this installation's device
on_cpu = mojolearn.tanimoto_similarity(np.packbits(X > 0.5, axis=1), device="cpu")
```

A fitted estimator's `vendor_used()` names the backend it ran on (`"metal"`, `"cuda"`, `"hip"` or
`"cpu"`), read back from the library it used.

Calls from several threads are safe: GPU work on one GPU runs one call at a time, so a `predict` started while
another thread's `fit` runs on the same GPU waits for that fit to finish.

## Architecture matching

GPU device code is specific to an architecture. In {{release}} the wheels carry:

| Vendor | Package | Architectures | Examples |
|---|---|---|---|
| Apple | `mojolearn` (macOS arm64) | Apple silicon, built at the M1 instruction-set floor | M1 to M4 families |
| NVIDIA | `mojolearn-nvidia` | {{nvidia_arches}} | {{nvidia_examples}} |
| AMD | `mojolearn-amd` | {{amd_arches}} | {{amd_examples}} |

The import matches the device against what the installation carries:

- **NVIDIA:** the library built for the device's compute capability, or else the portable library,
  which serves every device of compute capability 8.0 or newer.
- **AMD:** the match must be exact. AMD code objects are ISA-specific, so a device other than
  {{amd_arches}} has no GPU library.
- **Apple:** the Metal library needs macOS {{macos_minimum}} or later. On an older macOS, or when Metal cannot start,
  the CPU library is used and one message says why ([details](../install.md#metal-on-macos)).
- `MOJOLEARN_LIB_NAME` names a library explicitly; it must be one the installation carries.

A GPU architecture the release does not carry needs a [source build](../install.md#from-source).

## A GPU without its library

When the machine's GPU has no matching library in the installation (its package is not installed, or
the release does not carry its architecture), the import opens the CPU library. Every result then
comes from the CPU column, and `mojolearn.column()` says so: check it when a GPU was expected. To use
the GPU, install its package at the same version as `mojolearn-core`, for example:

```sh
pip install "mojolearn-nvidia=={{release}}"
```

## The CPU surface

Every installation carries the CPU library, so a machine with no GPU still imports Mojolearn and
`vendor()` answers `cpu`.

| Task | On a CPU-only install |
|---|---|
| Training | `fit` trains on the CPU for every estimator the CPU column serves. Others refuse by name. |
| Prediction from a saved model | Forests, gradient boosting, neighbors, linear models, PCA and SVD, scalers, kernel methods, SVMs, Gaussian mixtures and processes, HDBSCAN, UMAP transform, IVF-Flat search, ARIMA and Holt-Winters forecasts, among others. |
| Language models | `LanguageModelTrainer.for_inference` runs the forward pass; the trainer trains on the CPU too. |
| Numeric mode | The CPU column computes `identical` bits. |

The CPU column gives the same bits as the GPU columns. A model trained on any supported GPU can therefore be
saved and served on a CPU machine; see [Saving and loading models](saving_models.md).

An estimator the CPU column does not serve refuses by name on a CPU-only install. See the
[support matrix](../notes/support_matrix.md#the-cpu-surface).

A refusal looks like any other Python error: it names the estimator and the missing operation, and
nothing else runs in its place.

`MOJOLEARN_CPU_THREADS` sets the number of host threads for forest and gradient boosting prediction on
the CPU (`0` or unset is one
per physical core, `1` is the calling thread). Each thread owns whole rows, so no output bit depends on
the thread count.

## Check your installation

```sh
mojolearn doctor
mojolearn doctor --json --output doctor.json
```

`mojolearn doctor` reports what the installation holds on this machine: the version, the libraries it
carries and the column the import opens. It runs in a separate module, so it still works
when importing `mojolearn` fails, which is when you most need it. It omits private environment data such
as usernames and home directories.

For an issue, `mojolearn bug-report reproducer.py` builds a support bundle for you to review before
uploading.

To confirm results, not just the installation, run the verifier; see
[Verify on your hardware](verify.md).
