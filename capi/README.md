# capi: the core as a plain C library

`capi/` is the thin layer that lets a language other than Python (R first) use the mojolearn core with
nothing from the Python adapter (`bindings/`) and no Python in the process. It is core-side: it may
import core modules; core never imports `capi/`; `capi/` never imports `bindings/` or Python
(`tools/ops/check_python_only_in_adapter.py --adapter-imports` enforces all three).

| file | what |
|---|---|
| `mojolearn_core.h` | THE CONTRACT: the flat C functions, the codes, the ownership rules. Plain C types only. |
| `mojolearn_core_capi.mojo` | the library root: the `@export ... abi("C")` functions of the header |
| `capi_abi.mojo` | `CAPI_ABI_VERSION` (mirrors `MOJOLEARN_CORE_ABI_VERSION`) |
| `capi_error.mojo` | the per-thread last-error text |
| `tests/capi_smoke.c` | a plain C test (no Python, no Mojo) against the built library |

The member routes (which kernel tables serve a family on the host) are resolved in core:
`core/member_route_resolve.mojo`. The header's `#define`s mirror the Mojo constants and are checked by
`tools/ops/check_capi_header.py` (in `tools/ops/merge_checks.sh` as `capi`).

## Build and test

```
pixi run capi-build      # tools/ops/capi_build.sh: build/capi/libmojolearn_core.dylib (.so on Linux),
                         # its exported mojolearn_* symbols listed, a libpython link refused
pixi run capi-smoke      # tools/ops/capi_smoke.sh: cc capi/tests/capi_smoke.c against it, run
```

The compile line (CPU column, identical mode):

```
pixi run mojo build --emit shared-lib -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . \
    -o build/capi/libmojolearn_core.dylib capi/mojolearn_core_capi.mojo
```

## The calling pattern

```c
int64_t state = 0;
double p[6] = {0, 1, 1, 0, 0, 1};                     /* StandardScaler */
if (mojolearn_member_new(MOJOLEARN_FAMILY_SCALER, p, 6, MOJOLEARN_DEVICE_CPU, &state)) fail();
if (mojolearn_member_fit(MOJOLEARN_FAMILY_SCALER, state, x, n, d, MOJOLEARN_DTYPE_F32,
                         NULL, 0, 0, 0, NULL, 0, 0, 0)) fail();
int64_t cols, dtype;
mojolearn_member_outputs(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, d, 0, &cols, &dtype);
mojolearn_member_call(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, x, n, d, MOJOLEARN_DTYPE_F32,
                      NULL, 0, 0, 0, dst, n, cols, MOJOLEARN_DTYPE_F32, 0, NULL);
mojolearn_member_free(MOJOLEARN_FAMILY_SCALER, state);
/* on any nonzero return: */
char text[1024]; mojolearn_core_last_error(text, sizeof text);
```

## Decisions

- **Errors per thread, not per handle.** A refusal at `mojolearn_member_new` has no handle to hang the
  text on, and C callers know the errno / dlerror pattern. The text is kept in a small process-wide table
  keyed by `pthread_self` (`capi/capi_error.mojo`); the success path never touches it.
- **The handle is the member's own state handle.** No wrapper object: the family's store already refuses
  a freed or foreign handle in words (generation check), so a stale handle from R is an error text, not
  a crash. The route is re-derived from the family on every call (compile-time names; KMeans asks its
  host entry one metadata word), so no per-handle table exists in the library.
- **Inputs are borrowed for the call only.** After a fit, a kind whose state would keep reading the fit
  buffers (`MEMBER_BORROWS_FIT`) is told to copy them (`MEMBER_EXPORT_OWN`), once per fit, so R may free
  or move its vectors after any call returns.
- **No dtype conversion in the library.** The dtype word goes through to the member, which refuses what
  it does not take. Converting R's doubles to float32 is the R adapter's (one copy, where R has it).

## The four first-slice families (host column)

Hyperparameter words, in order (the family's own documentation beside its entry is authoritative).
An int64 travelling in a double "as bits" is `memcpy`'d (exact for every value).

**StandardScaler / MinMaxScaler**: `MOJOLEARN_FAMILY_SCALER` (core/scaler_member.mojo), 6 words:
`[kind 0 StandardScaler / 1 MinMaxScaler, with_mean (MinMax: clip), with_std, range lower, range upper,
numeric mode 1]`. FIT reads x (float32) and optional weights (StandardScaler only). TRANSFORM /
INVERSE_TRANSFORM: float32 rows x features. Blocks by index: 0 SCALARS (float64), 1 STATS
(`MOJOLEARN_BLOCK_FAMILY`, float32 3 x features: mean, var, scale).

**KMeans**: `MOJOLEARN_FAMILY_KMEANS` (core/kmeans_member.mojo), 8 words: `[n_clusters, init (0
k-means++, 1 random), n_init, max_iter, tol, random_state as int64 bits, metric 0, oversampling_factor]`.
FIT reads x (float32), optional weights. PREDICT writes int32 labels (rows x 1). Centers: EXPORT
`MOJOLEARN_BLOCK_FAMILY`, float32 n_clusters x features.

**LinearRegression / Ridge**: `MOJOLEARN_FAMILY_LINEAR` (glm/linear_member.mojo), 3 words: `[kind 0
LinearRegression / 1 Ridge, fit_intercept, alpha]`. FIT reads x, y (float32 rows x 1; Ridge also rows x
targets), optional weights. PREDICT writes float32 rows x 1. Blocks: COEF float32 1 x features,
SCALARS float64 `[intercept, y mean]`. SCORE is not served on this route (the R^2 metrics entry is not in
the route; a caller predicts and scores).

**RandomForestClassifier / Regressor**: `MOJOLEARN_FAMILY_FOREST` (core/forest_member_run.mojo), 13 + 3S
words: `[kind 0 classifier / 1 regressor, layout 0 (RF), criterion (classifier 0 gini / 1 entropy;
regressor 2 squared_error), max_features form (0 all, 1 sqrt, 2 log2, 3 count, 4 fraction), its count,
its fraction, 0, 0, 0 (identical tier), 0 (sequential predict engine), 0 (importances), 0 (oob), S = 16]`
then S triples `(int value as int64 bits, the same value as a double, 0)` for the RF slots in
order: 0 rows, 1 cols, 2 classes (these three are written by the fit: give 0), 3 n_estimators,
4 max_depth (2147483647: unlimited), 5 max_leaves (-1), 6 feature fraction (written by the fit: 0),
7 n_bins (128), 8 min_samples_leaf (1), 9 min_samples_split (2), 10 min_impurity_decrease (0.0),
11 bootstrap (1), 12 max_samples (1.0), 13 random_state (0), 14 n_streams (4), 15 max_batch_size (4096).
FIT: x float32, y int32 codes with `classes` (classifier) or float32 (regressor), optional weights.
PREDICT: int32 codes (classifier) or float32 (regressor); PREDICT_PROBA float32 rows x classes.

## Beside a Python image in one process

The core's process-wide state lives in named slots (`core/shared_slot.mojo`): the runtime keys them by
NAME only, across every module in the process. This library and a Python image built from the same
sources therefore SHARE every slot they both name (the member state stores, the kernel registries): a
handle minted by one is valid in the other. Built from different sources with a changed slot layout,
the first touch of that slot stops the process (`mojolearn: mixed binary versions (<name>)`). The
library's own slot (`MojolearnCapiLastErrorV1`) is named by no image. Not verified by a run.
