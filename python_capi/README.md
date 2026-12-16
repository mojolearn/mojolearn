# mojolearn (the Python adapter over the C library)

**Bitwise-Identical Machine Learning Across GPU and CPU Vendors**

Mojolearn natively supports Python. The Python package calls the shared library directly.
The estimators follow the scikit-learn API style. In `identical` mode, training and inference produce
the same bits on Apple M-series, NVIDIA and AMD GPUs and on Arm and x86-64 CPUs.

This directory is the package users install: `pip install mojolearn` gives `import mojolearn` (the generated tree
`mojolearn_capi/` installed under the import name `mojolearn`, `pyproject.toml` `package-dir`). The released wheels,
with the core libraries of every column inside, are written by `tools/ops/capi_wheel.py`; the release is
`tools/release_capi.py`.

```python
import numpy as np
import mojolearn as ml

X = np.random.default_rng(0).random((200, 3), dtype=np.float32)   # one row per sample, one column per feature
model = ml.KMeans(n_clusters=3, random_state=7).fit(X)            # X goes to the core as it is: no copy
labels = model.predict(X)                                         # int32 array, clusters numbered from 0
centers = model.cluster_centers_                                  # (3, 3) float32 array
model.fitted_digest()                                             # 64 hex digits, the same for this fit on every column
ml.column()                                                       # {'device': 'cpu', 'vendor': 'cpu', 'numeric_mode': 'identical', ...}
model.close()                                                     # optional: frees the native state now
```

## Install

`pip install mojolearn` (macOS: one wheel with the CPU and Metal libraries; Linux: `mojolearn-core` with the CPU
library, `mojolearn-nvidia` and `mojolearn-amd` with the GPU libraries; `pip install mojolearn` installs all three).

From a checkout: build the core library (`tools/ops/capi_build.sh`), generate the package (`python3
tools/ops/gen_adapters.py --lang python`), then from the repository root:

```bash
pip install -e python_capi            # installs the import package `mojolearn`
```

The tests below import the checkout's tree directly as `mojolearn_capi` (python_capi/tests/conftest.py).

The library is found at import through these variables:

| variable | what it names |
|---|---|
| `MOJOLEARN_LIB_DIR` | the directory holding `libmojolearn_core.so` (Linux) or `.dylib` (macOS); default: the package's `lib/` directory |
| `MOJOLEARN_RUNTIME_LIB_DIR` | the directory holding `libKGENCompilerRTShared` and `libAsyncRTMojoBindings` (the pixi environment's `lib`, `<repo>/.pixi/envs/default/lib`); default: `MOJOLEARN_LIB_DIR` |
| `MOJOLEARN_LIB_NAME` | optional: `mojolearn_core` (the CPU column, the default) or `mojolearn_core_<target>_<identical\|fast>` (a GPU column, `target` = `metal`, `sm_80`, `sm_89` or `gfx942`) |

A missing library is refused at import with a message naming the variables. The package refuses a library of another
C API version or estimator schema: regenerate it from the checkout the library was built from.

Python 3.10 or later. No dependency: ctypes from the standard library. numpy is used when it is installed (outputs
are numpy arrays; lists and other dtypes are converted once); without it, inputs are buffers (`array.array`,
`memoryview`, any object with `__array_interface__`) and outputs are `mojolearn_capi.Array` objects.

## What is served

Every estimator and function the C library serves, with scikit-learn's names, signatures and defaults (taken from the
core's schema), `get_params`, `set_params`, `clone`, pickling, `copy` / `deepcopy` and scikit-learn's tags. The list of
what is not offered yet, with the reason for each, is at the top of `mojolearn_capi/_generated_estimators.py` and
`_generated_functions.py`.

- Arrays: X is passed by pointer when it is a dense float32, float64, int32 or int64 array in C or Fortran order;
  anything else (a list, a DataFrame, another dtype, a strided view) is converted once by numpy.
- Labels: numeric labels and str labels go to the core as they are; `classes_` and `predict` give them back.
- Framework arrays: PyTorch, JAX, TensorFlow and CuPy arrays in host memory are read through DLPack without a copy;
  one on a GPU is copied to host memory once by its own library (`x.cpu()`, `cupy.asnumpy`, NumPy), and the answer is
  that library's array.
- Parameter grids: `ParameterGrid` / `ParameterSampler` candidates are dicts of the core's copies of the values given
  (an estimator candidate is the estimator object given).
- Errors: the core's refusal is raised as the Python exception its class word names (`ValueError`, `TypeError`,
  `NotFittedError`, ...) with the core's message; `mojolearn_capi.core_text(e)` gives the whole text.
- Warnings a fit leaves are raised as Python warnings of their class.
- Threads: different estimators may be used from different threads; one estimator is used by one thread at a time
  (the package locks it); a family the core does not mark as thread-safe runs one call at a time per process.
- Lifetime: an estimator's native state is freed when the estimator is collected, or at once by `close()` (or a
  `with` block). An array given to a constructor or to `set_params` is lent to the core, not copied: the estimator
  keeps it until it is freed or the value is replaced, so do not modify it in place meanwhile.
- Model files: `save(path)` / `Class.load(path)` where the core writes a model file for the class;
  `mojolearn_capi.load_model(path)` loads any model file as an estimator of its own class. Fitted attributes that are
  estimators (`best_estimator_`, `kernel_`, `estimators_`) come back as estimators of their own class.
- Methods with several outputs return a tuple (also readable by name); `STL(...).fit()` returns a
  `DecomposeResult` with `observed`, `seasonal`, `trend`, `resid` and `weights`.
- The package loads only a core library of the C API version it was generated for.

## Tests

```bash
MOJOLEARN_LIB_DIR=... MOJOLEARN_RUNTIME_LIB_DIR=... python -m pytest -n auto python_capi/tests
```

`test_runtime.py` covers the runtime itself. The adapter's forms test runs over a stub library, with no estimator
math: `test_stub_forms.py` and the generated `test_stub_forms_typed.py` (from the repository root,
`bash tools/ops/adapter_forms.sh python`).
