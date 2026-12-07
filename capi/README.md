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
| (core) `core/member_state_table.mojo` | the C states' table: each handle's plan and record, read once per call |
| (core) `core/member_schema_state.mojo` | a state's record (named values, mask, call words, fit labels and shape), held in its table entry |
| (core) `core/member_labels.mojo` | numeric class labels encoded once by the core; classes_ kept in the state's record (ABI 6) |
| (core) `core/member_convert.mojo` | an output or attribute written once in the caller's dtype and layout (ABI 6) |
| `mojolearn_estimators.h` | GENERATED: one `#define` set per schema estimator, MOJOLEARN_SCHEMA_HASH |
| `mojolearn_api.json` | GENERATED: THE MANIFEST every adapter's wrappers are generated from (`tools/ops/gen_adapters.py`) |
| `tests/conformance.json`, `.h` | GENERATED: the conformance cases every adapter replays |
| (core) `core/member_schema*.mojo` | the schema: table, packing and stages, methods and attributes by name |
| (core) `core/member_host_door.mojo` | admission + fit / call + the lifetime rule, named construction: shared with `mojo_api/` |
| (core) `core/member_digest.mojo` | the fitted digest: Python's `digest_` members from the schema's "digest" (spec C45), shared with `mojo_api/` |
| (core) `core/member_route_resolve.mojo` | the member routes of the library's column (host or one GPU vendor), no Python, no image |
| (core) `core/member_route_rule.mojo` | the library's column and mode, and the request rule (device, mode) with its refusal texts (ABI 7) |
| (core) `core/member_route_rows.mojo` | each routed family's ONE route row, shared with the Python adapter's member doors (ABI 7) |
| (core) `core/member_host_surface.mojo` | the doors' input admission, constructor defaults, fitted shape |
| `tests/capi_smoke.c` | a plain C test (no Python, no Mojo) against the built library |

The member routes (which kernel tables serve a family on the library's column) are resolved in core:
`core/member_route_resolve.mojo`, over each family's one route row (`core/member_route_rows.mojo`,
`core/linear_route.mojo`), the rows the Python adapter's member doors fill too. The header's `#define`s mirror the Mojo
constants and are checked by `tools/ops/check_capi_header.py` (in `tools/ops/merge_checks.sh` as `capi`).

## The libraries: one per column and mode (ABI 7)

The GPU wheels ship one binary set per numeric tier (bindings/merged_build.sh: one compile per tier directory); the C
library does the same, ONE mechanism:

| library | column | mode | built on |
|---|---|---|---|
| `libmojolearn_core` | CPU (host) | identical (the host column is identical only, as the host wheel set) | macOS or Linux |
| `libmojolearn_core_metal_identical` / `_metal_fast` | Apple GPU | identical / fast | macOS (Apple silicon) |
| `libmojolearn_core_sm_80_*`, `_sm_89_*` | NVIDIA GPU | identical / fast | Linux, `--target-accelerator sm_80` / `sm_89` |
| `libmojolearn_core_gfx942_*` | AMD GPU (MI300X) | identical / fast | Linux, `--target-accelerator gfx942` |

A library serves its own column only: every member it makes runs there (a state is used with the library that made
it). How an adapter finds the right one: it loads the library of the column and mode it wants and checks it with
`mojolearn_core_column` (device, vendor, mode). C links or `dlopen`s the file; R picks it at install
(`MOJOLEARN_LIB_NAME`, r/mojolearn/configure; `mojolearn_column()` answers); the Mojo API is compiled into the program
with the column's defines. For `device='cpu'` beside a GPU, or both modes, an adapter loads both libraries (they share
the core's named process slots, so one process holds them). `device=None` (`MOJOLEARN_DEVICE_DEFAULT`) is the
library's column; `numeric_mode=None` its mode; `fast` asked of an identical library runs its identical kernels on
every platform (the Python selector's answer where the loaded set has no fast binaries); `identical` asked of a
fast library is refused. Every refusal names the library that serves the request.

On a GPU column the member's device kernels upload the caller's host buffers once per call, on the library's
process-lifetime device context (`process_ctx[...]`, created at the first GPU member, never per call), as under the
Python door; the input cast and the admission scans run before the member call, as the Python door's UNPACK does
(on a GPU column X's finite test is made where the Python GPU door makes it: by the member or its device entry,
`member_host_x_deferred` in core/member_host_surface.mojo);
a family with no kernel on the column is refused, never run on the CPU.

## Build and test

```
pixi run capi-build      # tools/ops/capi_build.sh: build/capi/libmojolearn_core.dylib (.so on Linux),
                         # its exported mojolearn_* symbols listed, a libpython link refused
pixi run capi-smoke      # tools/ops/capi_smoke.sh: cc capi/tests/capi_smoke.c against it, run
pixi run capi-build --target sm_89 --mode identical   # a GPU column (Linux); the same arguments to capi-smoke run
                                                      # every smoke case on that GPU (a box with it)
```

The compile line (CPU column, identical mode; a GPU column drops `-D MOJOLEARN_COLUMN_CPU=1`, adds one
`--target-accelerator`, and keeps `-D MOJOLEARN_NUMERIC_IDENTICAL=1` for identical only):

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
                         NULL, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, 0, 0, 0)) fail();
int64_t cols, dtype;
mojolearn_member_outputs(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, d, 0, &cols, &dtype);
mojolearn_member_call(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, x, n, d, MOJOLEARN_DTYPE_F32,
                      NULL, 0, 0, 0, NULL, 0, 0, dst, n, cols, MOJOLEARN_DTYPE_F32, 0, NULL);
mojolearn_member_free(MOJOLEARN_FAMILY_SCALER, state);
/* on any nonzero return: */
char text[1024]; mojolearn_core_last_error(text, sizeof text);

/* BY NAME (ABI 5; every adapter generated from the manifest calls only these): */
const char *keys[] = {"n_clusters", "random_state"};
int64_t kinds[] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ints[] = {3, 42};
double nums[] = {0, 0};
int64_t family, km;
mojolearn_estimator_new_named("KMeans", 2, keys, kinds, nums, ints, NULL, NULL, &family, &km);
/* a tuple of numbers (MinMaxScaler's feature_range): kind MOJOLEARN_VALUE_NUMBERS, ints[i] its length,
 * tuples[i] its doubles: const double range[2] = {2, 3}; const double *tuples[] = {range}; ... */
mojolearn_member_fit(family, km, x, n, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                     0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
int64_t r, c, t;
mojolearn_estimator_attribute("KMeans", km, "cluster_centers_", NULL, 0, -1, &r, &c, &t);   /* size */
mojolearn_estimator_attribute("KMeans", km, "cluster_centers_", centers, sizeof centers, -1, &r, &c, &t);
mojolearn_member_free(family, km);

/* ABI 6: numeric labels (the core encodes them), a fit keyword, labels predicted as doubles, column-major: */
const char *kw[] = {"feature_importances"};
int64_t kw_kind[] = {MOJOLEARN_VALUE_BOOL};
double yes[] = {1};
mojolearn_member_fit(family, rf, x, n, d, MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, labels, n, 1,
                     MOJOLEARN_DTYPE_F64, w, n, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0,
                     1, kw, kw_kind, yes, NULL, NULL, NULL);
mojolearn_member_call(family, rf, MOJOLEARN_OP_PREDICT, q, m, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0,
                      predicted, m, 1, MOJOLEARN_DTYPE_F64, 0, NULL);   /* the labels themselves */
```

## Decisions

- **Errors per thread, not per handle.** A refusal at `mojolearn_member_new` has no handle to hang the
  text on, and C callers know the errno / dlerror pattern. The text is kept in a small process-wide table
  keyed by `pthread_self` (`capi/capi_error.mojo`); the success path never touches it.
- **The handle is the core's state-table word (lane PASS2-WIRE).** The route of a state depends on its
  estimator's kind (Density, XCluster, XNeighbors, Decomposition, XDecomp), so it is resolved ONCE, when the
  state is made, and kept with the state in `core/member_state_table.mojo`; every later call reads it back
  with no lock, no scan and no route resolution. The handle stays an opaque integer: the table refuses a
  freed or foreign handle in words (generation check), so a stale handle from R is an error text, not a
  crash.
- **Inputs are borrowed for the call only.** After a fit, a kind whose state would keep reading the fit
  buffers (`MEMBER_BORROWS_FIT`) is told to copy them (`MEMBER_EXPORT_OWN`), once per fit, so R may free
  or move its vectors after any call returns.
- **The core casts X once, for every adapter (ABI 5).** A float32 row-major X (and a column-major one of one row
  or one column: the same layout) is read as it is, no copy. A float64 / int32 / int64 X, or a column-major one
  (`MOJOLEARN_LAYOUT_COLUMN_MAJOR` or-ed into its dtype word: an R or Julia matrix as it is), and a float64 or
  column-major float y, are cast once per call into row-major float32 by core/member_host_door.mojo
  `member_host_cast` (core/admitted_input.mojo `admitted_cast_f32`: the Python door's cast and float64 overflow
  refusal, row tasks split over the host's cores, into an uninitialised buffer: one pass). It runs where the Python
  door admits X: after a named state's fit-stage checks, so the refusal order is Python's. The Mojo API shares it.
  No adapter keeps a cast-transpose loop. Since ABI 6 the sample weights too (`weights_dtype` float64).
- **The core writes outputs as the caller holds them (ABI 6).** A call's dst, a fit output and an attribute are
  written in the dtype and layout the caller names (float64 / int64, `MOJOLEARN_LAYOUT_COLUMN_MAJOR`), once, over the
  host's cores (core/member_convert.mojo); a float32 / int32 row-major dst is written by the member itself, as
  before. No adapter keeps an output copy loop (the R glue's `ml_to_r` / `ml_vector_f32` are deleted).
- **Numeric class labels are the core's (ABI 6).** `classes` = MOJOLEARN_CLASSES_LABELS: y holds the caller's float /
  int labels; the core refuses what the Python door refuses of a classifier target (same words), encodes them with
  the Python door's own encoder (core/labels_prepare.mojo), keeps the sorted classes (`classes_`, by name, float64 or
  int64 as the labels were), predicts labels and scores labels (an unseen label is a miss). TEXT LABELS ARE THE
  CORE'S TOO (ABI 9 amended, lane P3-W1B; no adapter encodes labels): a TEXT y (MOJOLEARN_DTYPE_TEXT: the labels' UTF-8
  bytes, each followed by a NUL, in one buffer) with MOJOLEARN_CLASSES_LABELS is encoded by the Python door's str-label
  encoder (code-point order: `classes_` and the fitted bits equal Python's); `classes_` is TEXT (whole, or item by item
  through the list calls); PREDICT writes the class index, which the adapter maps through `classes_` (an index lookup);
  SCORE takes TEXT y; digest_ is refused in words. The classes are not in the exported blocks: a SAVE
  also reads `classes_`, and a RESTORE hands it back after the import with `mojolearn_member_labels_restore` (an
  import forgets the state's labels). An integer output dtype that cannot hold a label or a value is refused, never
  wrapped.
- **A fit method's keywords are schema data (ABI 6).** core/schema JSON: the fit method's `"params"` (the constructor's
  format, packed into option words the member reads with MEMBER_FIT_OPTIONS); `mojolearn_member_fit` takes them by
  name; an unknown one is refused in Python's words. RandomForest's `feature_importances=True` serves
  `feature_importances_` on every adapter.

## ADDING A LANGUAGE (lane ADAPTER-GEN)

A language adapter is TWO things, and adding one changes nothing in the core, the header or any other adapter. THE
LANGUAGE ADAPTERS (C_LIBRARY_PASS3_SPEC.md 7.3; each one runtime, one template, one conformance runner):

| language | runtime | template | runner |
|---|---|---|---|
| R | `r/mojolearn/R/model.R`, `r/mojolearn/src/mojolearn_glue.c` | `tools/ops/adapter_templates/r_template.py` | `r/mojolearn/tests/testthat` |
| Mojo | `mojo_api/member.mojo` | `tools/ops/adapter_templates/mojo_template.py` | `mojo_api/tests` |
| C++ | `cpp/include/mojolearn/mojolearn.hpp` (header-only C++17, RAII) | `tools/ops/adapter_templates/cpp_template.py` | `cpp` CTest conformance |
| Rust | `rust/mojolearn-sys`, `rust/mojolearn` (Drop frees, `Result`) | `tools/ops/adapter_templates/rust_template.py` | `cargo test` |
| Go | `go/mojolearn` (cgo, finalizers, `error`) | `tools/ops/adapter_templates/go_template.py` | `go test` |
| Julia | `julia/Mojolearn.jl` (`ccall`, finalizers, column-major as it is) | `tools/ops/adapter_templates/julia_template.py` | `Pkg.test` |
| MATLAB / Octave | `matlab/mojolearn/+mojolearn/Model.m`, `matlab/mojolearn/private/mojolearn_mex.c` (one C MEX gateway, handle objects, column-major as it is) | `tools/ops/adapter_templates/matlab_template.py` | `matlab/mojolearn/tests/run_tests.m` |
| Python | last (spec 7.4): the generated glue calls this library through `ctypes` | (wave 4) | (wave 4) |

(The C++, Rust, Go and Julia trees live on their adapter branches until wave 3 merges; their exact paths are those
lanes'.) Every adapter follows the header's THREADS and NULL RULES paragraphs and the LABELS RULE
(`MOJOLEARN_CLASSES_LABELS`). The two pieces:

1. **A small hand-written RUNTIME**, generic over estimators: it never names an estimator, a parameter, a default,
   a choice, a word position or where an attribute is stored. Its five duties:
   1. *Load and check.* Load `libmojolearn_core`; refuse, naming both numbers, unless
      `mojolearn_core_abi_version() == MOJOLEARN_CORE_ABI_VERSION` and `mojolearn_core_schema_hash()` equals the
      `"schema_hash"` of the `capi/mojolearn_api.json` the wrappers were generated from.
   2. *Values.* Turn each language value into the core's `(kind, number, integer, text, tuple)` by the manifest
      parameter's `"value"` type (an int as an exact int64 in `integers`, never through a double: R sends a
      whole double exactly and a bit64::integer64 by its bits; a `"tuple"` as MOJOLEARN_VALUE_NUMBERS, its length
      in `integers`, its doubles in `tuples`; None, bool, str as such) and make the model with
      `mojolearn_estimator_new_named`. A parameter after `"*"` (`"keyword_only": true`) takes no positional value
      in a language that has positional arguments. Every check, default and refusal text is the core's.
   3. *Arrays in and out.* X, a regressor's y and the sample weights as the language holds them (float32 / float64
      / int32 / int64, row- or column-major: `MOJOLEARN_LAYOUT_COLUMN_MAJOR`): the core casts them once; a
      classifier's NUMERIC labels as they are with `MOJOLEARN_CLASSES_LABELS` when the method's inputs carry
      `MOJOLEARN_INPUT_Y_LABELS` (the core encodes them, predicts them back and keeps `classes_`), its TEXT labels as
      one packed TEXT y with the same `MOJOLEARN_CLASSES_LABELS` (the core encodes them; PREDICT answers the class
      index, mapped through `classes_`); class codes with their count stay valid;
      `mojolearn_member_outputs` sizes an output (ask with the call's flags and rows, allocate, call); a fit method
      with a `fit_output` writes the training rows' output
      in the same `mojolearn_member_fit`. Every output and attribute is written by the core in the dtype and layout
      the language names (dst_dtype), so the runtime allocates the language's own array and copies nothing.
      Outputs come back by the method's role: `MOJOLEARN_ROLE_CLASS_CODES` maps codes to the language's text labels
      (labels of a numeric fit come back as labels), `MOJOLEARN_ROLE_CLUSTER_LABELS` gains 1 in a language numbering
      from 1. Attributes: `mojolearn_estimator_attribute` (size, then copy). The fit method's keywords (the
      manifest method's `"params"`) go by name to `mojolearn_member_fit`.
   4. *Errors.* A nonzero return raises the language's error with `mojolearn_core_last_error`'s text.
   5. *Lifetime.* The language's finalizer calls `mojolearn_member_free(family, state)` exactly once; a freed or
      foreign handle is refused by the core in words, never dereferenced.
   R: `r/mojolearn/R/model.R` + `r/mojolearn/src/mojolearn_glue.c`. Mojo: `mojo_api/member.mojo`.
2. **One TEMPLATE module**, `tools/ops/adapter_templates/<lang>_template.py`: `LANG` and
   `render(manifest, conformance, function_conformance=None) -> {repo-relative path: text}` (the function cases,
   inline, from `capi/tests/function_conformance.json`; lane P3-W1B), listed in `TEMPLATES` of
   `tools/ops/gen_adapters.py`. It writes the language's estimator wrappers (constructors with the manifest's
   names, order and defaults; one method per manifest method; one accessor per attribute) and the conformance
   cases as the language's data. Only the language's IDIOM lives in it (a name style, a type mapping, aliases).
   `python3 tools/ops/gen_adapters.py --lang <lang>` writes; `--check` (merge_checks `schema`) keeps it current.

**The conformance runner** (a few lines per language): replay `capi/tests/conformance.json` (the template writes
it as the language's data): for each estimator, construct with the defaults; then construct with the case's one
named value and expect the core's exact text at the case's stage: at construction for `construct`, else at a fit
on the shared fixture (y = the fixture's class codes when the fit's inputs carry Y_CODES, its targets when they
carry Y). The C smoke (`capi/tests/capi_smoke.c` `conformance_case`, from `capi/tests/conformance.h`) and the R
tests (`r/mojolearn/tests/testthat/test-conformance.R`) are the two runners.

## ADDING AN ESTIMATOR (lane ADAPTER-GEN)

One schema entry, zero C symbols, zero adapter code:

1. `core/schema/<family>.json` (a new file for a new family): the estimator's `name`, `kind`, `role`, `python`
   (its class's module), `doc`, `signature` (the Python `__init__` names in order, `"*"` before the keyword-only
   ones), its NEW word layout, its params in the order the Python door CHECKS them (stage, kind texts, reading,
   pack, rules, `value` type, `doc`), its methods (operation, inputs, output, `role`) and attributes (storage,
   shape, dtype, `doc`). `tools/ops/gen_member_schema.py`'s docstring is the format.
2. `python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py`: the core's table, the header's
   estimator section, the manifest, the conformance cases and every language's wrappers are regenerated. The
   check refuses a JSON whose `signature` or defaults differ from the Python class (DEFAULTS CANNOT DRIFT).
3. Core work stays per family, never per adapter: the family's route row (`core/member_route_rows.mojo`, filled by
   the Python door from the published entries and by `core/member_route_resolve.mojo` from the compiled-in tables:
   one branch per column, the host image's entries and the GPU image's), its `"devices"` / `"modes"` in the schema
   file (and `MEMBER_ROUTE_FAMILIES`), and its admission rows (`core/member_host_surface.mojo`), and its Python doors
   switched to the schema and the row in the same pass (the family brief:
   `~/mojolearn-evidence/briefs-20261205/capi-family-brief-v2.md`). A GPU image whose forest / kernel entry lives in
   its binding is moved Python-free into core first (the RandomForest GPU image: ensemble/mojolearn_rf_gpu_run.mojo).

A parameter whose values the schema's value kinds (int, float, bool, str, None, a tuple of numbers) cannot carry is
the one case that is not data: a new value kind is core work (core/member_schema_types.mojo SCHEMA_VALUE_*, a
reading in core/member_schema.mojo), generator work and one line in each template, done once for every estimator
that needs it (the tuple kind: lane AUDIT-GEN, for MinMaxScaler's feature_range).

No signature of the header grows: every adapter calls only the generic functions (`mojolearn_estimator_new_named`,
`mojolearn_member_fit`, `mojolearn_member_call`, `mojolearn_member_outputs`, `mojolearn_estimator_method`,
`mojolearn_estimator_attribute`, export / import, free).

## Changes by ABI version (update the R glue on each)

- **9, amended before release** (lane P3-W1B, no new number): TEXT labels through the core (a TEXT y with
  `MOJOLEARN_CLASSES_LABELS`; `classes_` TEXT, a list read by item; PREDICT the class index; TEXT SCORE y and restore);
  `mojolearn_estimator_get_param(..., text_buf, text_cap, *text_length, *handle)`;
  `mojolearn_function_output(..., name_buf, cap, *length, *kind, *dtype, *rank)`; `mojolearn_function_describe(...,
  *flags)` (the thread word); `mojolearn_member_outputs(family, state, op, flags, rows, features, targets, *out_rows,
  *out_cols, *out_dtype)` (the two-call protocol; a query sized by its schema rule or refused); `MOJOLEARN_OUTPUT_RESULT`,
  `MOJOLEARN_STAGE_*`, `MOJOLEARN_SCORE_*`, `MOJOLEARN_INPUT_Y_OPTIONAL` (a missing required y refused in Python's
  words); the header's THREADS and NULL RULES; the manifest's `"positional"` per method; the function conformance
  cases inline. The R glue's calls are updated (NULL for the new outputs).
- **9** (lane P3-W1, ONE bump for pass 3; docs/plans/C_LIBRARY_PASS3_SPEC.md section 9): nested estimators as state
  handles (`MOJOLEARN_VALUE_ESTIMATOR` / `_ESTIMATOR_LIST`, `mojolearn_estimator_new_with_handles`; a meta-estimator
  clones them), `mojolearn_member_call_named` (method keywords, two outputs, X-less methods, a RESULT handle),
  `mojolearn_estimator_method_output`, list and text attributes (`_attribute_items` / `_item`,
  `MOJOLEARN_DTYPE_TEXT`), `_set_params` / `_get_param` / `_grid` / `_folds`, a fit's warnings as text
  (`mojolearn_estimator_notice`), the public functions with ranks 0-8 (`mojolearn_function_*`) and RESULT handles
  (`mojolearn_result_*`), the pass-3 family numbers 44-61. Every ABI 8 entry keeps its signature. R glue: nested
  models, param_grid, warnings, `.ml_function_call`.
- **7** (lane CAPI-DEVICES: ONE bump for the GPU columns, both numeric modes and the fitted digest): one library per
  column and mode ("The libraries" above; tools/ops/capi_build.sh `--target`, `--mode`); `MOJOLEARN_DEVICE_DEFAULT`,
  `MOJOLEARN_MODE_*`, `MOJOLEARN_VENDOR_*`; `mojolearn_core_column(&device, &vendor, &mode)`;
  `mojolearn_member_route_check(family, device, mode)`; `mojolearn_member_capabilities(family, state, &mask, &devices,
  &modes)`; `mojolearn_member_digest(family, state, buf, cap, &length)` (core/fitted_digest.mojo `fitted_digest_hex`;
  since lane CAPI-STATE over the members Python's `digest_` hashes, as the estimator's schema "digest" describes them
  (spec C45): core/member_digest.mojo `member_digest_hex`, the same string as `model.digest_`, or refused in words;
  Mojo `Member.digest`, R `fitted_digest()`). Schema: a family file's `"devices"` / `"modes"`
  (the manifest's per-estimator data, `MOJOLEARN_EST_<X>_DEVICES` / `_MODES`), an estimator's `"mode_word"` (the
  scalers' word 5, the forests' word 8, written from the library's mode), an enum's `"fast_spellings"` (the forests'
  inference_engine `auto` is parallel_groves in fast); `device=None` of a state made by name is the library's column,
  `numeric_mode` follows the library's rule at its stage. R glue: `ml_column`, `ml_digest`; `MOJOLEARN_LIB_NAME`.

- **6** (lane CORE-ADMIT: ONE bump for Andrew's three decisions' C side): `mojolearn_member_fit` takes
  `weights_dtype` after `weights_len` (float64 weights, cast once by the core) and appends the fit method's
  keywords `n_keywords, keywords, kinds, numbers, integers, texts, tuples` (named values as in
  `mojolearn_estimator_new_named`; a state made by name); `classes` may be `MOJOLEARN_CLASSES_LABELS` (numeric
  labels encoded by the core; `classes_`; PREDICT writes labels, SCORE takes labels; `mojolearn_member_outputs`
  answers the labels' dtype); every dst (call, fit output) is written in the dtype and layout its dtype word names
  (float64 / int64, `MOJOLEARN_LAYOUT_COLUMN_MAJOR`); `mojolearn_estimator_attribute` takes `dst_dtype` after
  `dst_bytes` (-1: as stored); `MOJOLEARN_INPUT_Y_LABELS`; an attribute's info dtype -1 is the labels' own
  (`classes_`). Schema: method keyword `"params"`, input `"y:labels[n]"`, attribute `"labels"` and `"lead"` (Ridge's
  `intercept_` one per target), param `"range_after"` (the KMeans n_clusters < 1 order) and `"count_text"` (an
  exact max_features count against X's width). R glue: weights, outputs, attributes and numeric labels as R holds
  them (`ml_vector_f32`, `ml_to_r`, `ml_at` deleted); man pages generated.

- **1** (f341a65731): the first header.
- **2** (the R lane's findings, RADAPT-RESULT.md):
  - `mojolearn_member_fit` takes `fit_output, dst, dst_rows, dst_cols, dst_dtype` (5 arguments appended):
    KMeans fit_predict labels, LinearRegression / Ridge training predictions, scaler fit_transform in the
    fit call; the forests refuse a fit output (their member has none).
  - `mojolearn_member_export` appends `int64_t *name, int64_t *count` (the block's name under
    `MOJOLEARN_BLOCK_BY_INDEX`, the block count): SAVE is an export of every index.
  - new `mojolearn_member_import(family, state, block, flags, src, rows, cols, dtype, classes)` and
    `MOJOLEARN_IMPORT_DONE`: RESTORE is NEW with the same words, then every block, the last with DONE.
  - new `mojolearn_member_defaults(family, kind, dst, cap, &n)`: the Python constructors' default words
    from one place (core/member_host_surface.mojo `member_host_defaults`).
  - new `mojolearn_member_shape(family, state, &features, &outputs, &classes)`.
  - the ADMISSION below on every fit and call.
  - random_state=None: no new word. The forests' None IS seed 0 in the Python adapter (`_rf_base`); KMeans
    takes no None (its default is 0).
  - float64 / column-major X: NOT accepted; none of the four members reads them, so the copy stays the
    caller's (one cast-transpose per X). A later step can do that copy in the library in parallel.

- **3** (Andrew: the full R adapter): every estimator the core schema describes is made BY NAME from named
  parameters: `mojolearn_estimator_count / _name / _describe / _param / _new_named` and `MOJOLEARN_VALUE_*`;
  `capi/mojolearn_estimators.h` (GENERATED from `core/schema/*.json` by `tools/ops/gen_member_schema.py`) has
  one `#define` set per estimator (name, family, kind, parameter count) and its parameters, methods and
  attributes. The defaults and the refusal texts and order are the Python surface's (core/member_schema.mojo).
  R passes R integers as INT, doubles as FLOAT, logicals as BOOL, strings as TEXT, NULL as NONE.

- **4** (one timing for every adapter): no signature change. `mojolearn_estimator_new_named` refuses only what the
  Python constructor refuses (unknown / repeated names, the construct-stage checks: the forests' constructor
  checks); every other invalid value is refused by `mojolearn_member_fit` of that state, at the point the Python fit
  raises it (stage fit before X, fit_xy after X and y, fit_data after the weights), with the same text. R glue:
  expect parameter errors from `fit`, not from the constructor, for StandardScaler, KMeans, LinearRegression and
  Ridge. The stages are in `capi/mojolearn_estimators.h` and `core/schema/*.json`. Infinity in a StandardScaler X is
  refused at fit (the scaler core's own test, core/scaler_fit_impl.mojo, the same on every path).

- **5** (lane ADAPTER-GEN: ONE bump for methods / attributes by name and exact integers, built to stop the churn;
  completed by lane AUDIT-GEN before it was first built: number tuples, refused short name buffers, the cast in core):
  `mojolearn_estimator_method(estimator, method, index, ...)` and `mojolearn_estimator_attribute_info(...)` enumerate
  or name a method (its operation, fit output, inputs mask MOJOLEARN_INPUT_*, output form MOJOLEARN_OUTPUT_*, dtype,
  role MOJOLEARN_ROLE_*) or a fitted attribute (rank, dtype); `mojolearn_estimator_attribute(estimator, state, name,
  dst, dst_bytes, &rows, &cols, &dtype)` reads one (size, then copy): no adapter knows where an attribute is stored
  (core/member_schema_run.mojo); a name buffer too short for the whole name is refused, nothing written
  (`_method`, `_attribute_info`, `_param`). `mojolearn_estimator_new_named` takes `const int64_t *integers` after
  `numbers` and `const double *const *tuples` after `texts` (MOJOLEARN_VALUE_NUMBERS: a tuple of numbers, its
  length in `integers`; MinMaxScaler's feature_range):
  an INT value travels as an exact int64 (a seed above 2**53 keeps its bits); a whole number a member reads as a
  float64 word (or an int code of an enum) is refused beyond 2**53 at its stage, never rounded.
  `mojolearn_core_schema_hash()` == MOJOLEARN_SCHEMA_HASH (capi/mojolearn_estimators.h) == "schema_hash" of
  capi/mojolearn_api.json, computed from the manifest's adapter-visible body (names, signatures, value types,
  defaults, choices, stages, docs, methods, attributes; not refusal texts or word positions): an adapter generated
  from other data refuses at load. X (and a float y) of float64 / int32 / int64 or column-major
  (`MOJOLEARN_LAYOUT_COLUMN_MAJOR` or-ed into the dtype word) is cast once by the core (row-major float32 X is read
  as it is). R glue: rewritten generic (r/mojolearn/src/mojolearn_glue.c), passes R's matrices as they are.

## Admission: the Python doors' input checks on the C path

`core/member_host_surface.mojo` `member_host_admit`, called before every fit and data call, with the doors'
words. Dtype and shape refusals are the members' own (they read only dense row-major views of their dtypes).

| check | scaler | kmeans | linear | forest | where on the C path |
|---|---|---|---|---|---|
| X dtype float32, dense row-major | done | done | done | done | the member (`_dense`, its words) |
| X columns = fitted columns | done | done | done | done | the member |
| empty X (0 rows / 0 columns) | done | done | done | done | admission (`admitted_rows_shape`) |
| X NaN / infinity | n/a (NaN is data) | done | done | done | KMeans: its kernel; linear, forest: admission |
| X infinity for the scalers | not verified | | | | the scaler door's inf rule not traced |
| y finite (regression) | | | done | done (regressor) | admission |
| y class codes in 0 .. classes-1 | | | | done | admission (C only: Python encodes labels) |
| numeric class labels to codes, their target checks | | | | done | the core (ABI 6, core/member_labels.mojo; the Python door's encoder and words) |
| text class labels to codes | | | | done | the core (ABI 9 amended, lane P3-W1B: a TEXT y, core/member_labels.mojo `member_labels_encode_text`, the Python door's str-label encoder) |
| a missing required y | | | done | done | the core (ABI 9 amended: Python's argument-binding words, `MOJOLEARN_INPUT_Y_OPTIONAL` absent) |
| at least 2 classes | | | | done | the member |
| X / y row counts agree | | | done | done | the member |
| weights finite | not verified | done | done | done | KMeans: member; linear, forest: admission (float64 weights cast first, ABI 6) |
| weights non-negative | | | | done | admission |
| class_weight, oob_score with bootstrap, max_samples range, refused params | | | | done | the schema's construct stage (ABI 3 / 4; `class_weight='balanced'` refused in words: the C path takes codes) |
| hyperparameter ranges and kinds (n_clusters >= 1, alpha >= 0, ...) | done | done | done | done | the schema (core/member_schema.mojo), at the Python stage: `mojolearn_estimator_new_named` (construct) or `mojolearn_member_fit` (fit stages) of a state made by name; a state made by `mojolearn_member_new` gets the members' own checks only |
| regression target vs deviance criterion (poisson) | | | | missing | the door's `forest_target_check` (C path: squared_error only) |

## The four first-slice families (host column)

Hyperparameter words, in order (the family's own documentation beside its entry is authoritative;
`mojolearn_member_defaults` gives the Python constructors' defaults).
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
its fraction (form 4: the fraction; else 1.0), 0, 0, 0 (identical tier), 0 (sequential predict engine), 0 (importances), 0 (oob), S = 16]`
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
sources therefore SHARE every slot they both name (the member state stores, the kernel registries). A C
handle is a word of the C library's own state table (`MojolearnMemberStateTableV1`, named by no image), so a
Python image never sees it; two C libraries in one process share that table and a state keeps the plan of
the library that made it. Built from different sources with a changed slot layout,
the first touch of that slot stops the process (`mojolearn: mixed binary versions (<name>)`). The
library's own slot (`MojolearnCapiLastErrorV1`) is named by no image. Not verified by a run.

## Citing

<!-- generated citation (tools/ops/gen_adapters.py --lang citation, from capi/citation.json; do not edit) -->
Homepage: <https://mojolearn.org>. To cite Mojolearn, cite the paper: Andrew Hendel, *Bitwise-Identical Machine Learning Across GPUs and CPUs*, 2026, [doi:10.5281/zenodo.23829034](https://doi.org/10.5281/zenodo.23829034). `CITATION.cff` at the top of the repository has the same in machine-readable form.
<!-- end generated citation -->
