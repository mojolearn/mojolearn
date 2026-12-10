# The Rust adapter

Mojolearn is in beta. Two crates over the C library `libmojolearn_core` (`src/capi/mojolearn_core.h`). The
adapter computes nothing: every default, check, refusal text, algorithm and route is the core's.

| crate | what | written how |
|---|---|---|
| `mojolearn-sys` | `src/lib.rs`: every function of the header as an `extern "C"` declaration, every `#define` of `mojolearn_core.h` and `mojolearn_estimators.h` as a constant, the header comments as docs | GENERATED from the header (no bindgen, nothing at build time) |
| | `build.rs`: finds the library and emits the link lines | hand-written |
| `mojolearn` | `src/runtime.rs`: values, views, handles with `Drop`, errors, the threads rule, functions | hand-written (the only `unsafe` besides the sys crate, each block with a `SAFETY` comment citing the header) |
| | `src/estimators.rs`, `src/functions.rs`, `src/constants.rs` | GENERATED from `src/capi/mojolearn_api.json` |
| | `tests/conformance.rs`, `tests/runtime.rs`, `tests/abi10.rs`, `tests/text_buffer.rs` | hand-written (`tests/conformance.rs` reads the one shared case file, `src/capi/tests/conformance.cases`, and the runner's hidden registry `estimators::registry`) |

The template is `tools/ops/adapter_templates/rust_template.py`; its docstring states the naming rule.
`samples/` holds hand-written samples of the generated files (three estimators of different kinds, one function, a
few declarations, constants and cases) to compare with the first generator run; nothing builds them.

## Generate, build, test

```sh
python3 tools/ops/gen_member_schema.py          # the manifest and headers, when src/core/schema changed
python3 tools/ops/gen_adapters.py --lang rust   # writes the four generated files above
export MOJOLEARN_LIB_DIR=<dir of libmojolearn_core>            # the R package's variables (r/mojolearn/configure)
export MOJOLEARN_RUNTIME_LIB_DIR=<repo>/.pixi/envs/default/lib
export MOJOLEARN_LIB_NAME=mojolearn_core                       # optional; a GPU column: mojolearn_core_<target>_<mode>
cd rust && cargo build && cargo test --features conformance \
  && cargo clippy --all-targets --features conformance -- -D warnings && cargo test --features ndarray
```

Every cargo command (clippy, check and doc included) runs `mojolearn-sys/build.rs`, which needs the two directories.
`rust/.cargo/config.toml` gives the repository's defaults (`<repo>/build/capi`, where `tools/ops/capi_build.sh` writes
the library, and `<repo>/.pixi/envs/default/lib`), so in a checkout with the library built nothing needs exporting;
an exported variable overrides its default.

Written for Rust 1.77 or later (`c"..."` literals), edition 2021. Dependencies: none beyond `std` and
`mojolearn-sys`; `ndarray` only behind the `ndarray` feature (off by default). Tests need no dependency: the
conformance runner parses the one shared case file itself (`src/capi/tests/conformance.cases`; `$MOJOLEARN_CASES`
names another copy) and needs the test-only `conformance` feature (`cargo test --features conformance`), which compiles
its table of the generated types (`estimators::registry`, doc-hidden) into the crate.

## Rules the runtime keeps

- Inputs are passed by pointer from the caller's slices; the adapter copies none. The core reads a float32 row-major
  X as it is and converts any other accepted dtype (float64, int32, int64) or a column-major layout once. A
  classifier takes numeric labels, text labels or class codes; the core encodes labels (the header's LABELS RULE).
  Text labels are the one copy: Rust strings are not NUL-ended, so `PackedText::new` copies them once into one buffer
  of NUL-ended UTF-8 values, which every fit and score then borrows. A fit on text labels reads `classes_` once;
  a prediction is the class index the core writes, read through it (`TextLabels`: an index lookup, no string built per
  row). Parameter values are owned by the builder (an array parameter is copied once into it, at construction) and
  moved into the estimator, which keeps them for `to_saved_state`. ABI 11: an array value of a construction or
  `set_params` is LENT to the core (`MOJOLEARN_VALUE_LENT`, no copy): the estimator keeps it (shared, an `Arc`) for
  its state's life, and a clone shares it.
- Outputs are one zero-filled `Vec` per call that the core writes in the requested dtype, or the caller's buffer
  (`*_into`, no allocation). Every output is sized by the header's two-call protocol: one `mojolearn_member_outputs`
  ask with the call's flags (its query) and X's rows, then an allocation of the rows x columns it answers; a fit's
  output (`fit_transform`, `fit_predict`) is asked of the state before the fit. No width is guessed here. A function's
  data-sized outputs are copied once out of its RESULT handle, which is then freed.
- A method's operation, inputs, query and output are asked of the core once per process (a static `OnceLock`); a
  function's id, outputs and thread word likewise. The per-call cost is the sizing ask, the C call, the output
  allocation, the keyword packing when keywords are given, and the process lock for a kind without
  `MOJOLEARN_GIL_FREE`.
- Locks, exactly as the header's THREADS paragraph states them (ABI 10): ONE process-wide lock for every kind without
  `MOJOLEARN_GIL_FREE`, whatever its family (resolved once at construction; none for a `GIL_FREE` kind), held for each
  call that names such a state, for every function call whose `mojolearn_function_describe` flags do not say
  `GIL_FREE`, and for a model load (the kind is not known before it); no lock for the info calls, the schema and
  function-description reads, construction, free and the RESULT reads (the core's own tables lock them).
  The core's per-device lock guards the device only; it does not replace the process lock. A state handed out as a
  nested value (`state_ref`, `Value::from(&est)`) gets a use lock from then on: its own calls and its free hold it, and
  so does every call that passes it (a construction, `set_params`, `grid`, a method's or a function's keywords), all
  such locks taken in one order before the process lock, so the core never reads a nested state while another thread
  fits or frees it (the header: "do not free or fit that nested state on another thread during it"). A state never
  handed out pays one atomic load per call for it.
- Text read from the core (a parameter's text, a function output's name) follows the text buffer protocol: ask the
  length (buffer NULL), then read it into length + 1 bytes; no fixed buffer, never a cut text.
- An `Estimator` owns its state: `Drop` frees it once; `release()` frees it and reports the status. `Send`, never
  `Sync`, no `Clone`. A handle given as a nested estimator (`Value::from(&est)`) is checked by the core's state table:
  a freed handle is refused in words.
- `to_saved_state` exports every fitted block by index (`mojolearn_member_export`) and a classifier's `classes_` as stored
  (numbers or TEXT); `restore_state` makes the estimator by name from the kept values, imports every block (the last
  with `MOJOLEARN_IMPORT_DONE`) and hands the classes back (`mojolearn_member_labels_restore`). `SavedState::to_bytes`
  writes a small self-describing format (little-endian words, the machine's byte order recorded for the block bytes);
  a nested estimator's handle is refused there (it lives in one process).
- ABI 10: a generated type's `save_bytes()` / `save_to(path)` give the MODEL FILE (the Python package's `save` bytes:
  one format for every language) and `<Estimator>::load_bytes(bytes, device)` / `load_from(path, device)` make a fitted
  model from one (a loaded classifier's `classes_` is read once, so it predicts its labels as after a fit;
  `to_saved_state` refuses a loaded model, whose values are the core's). `clone_unfitted()` is scikit-learn's `clone`;
  `training_digest()`, `runtime_numeric_mode()` and `runtime_vendor()` (Python's `numeric_mode_used()` and
  `vendor_used()`), `kernel_devices()` / `kernel_modes()`, `release()` (frees the state now). These runtime members are
  named so that no core method or attribute meets them: a generated method keeps the core's name (Session's `close`,
  CausalLM's `vendor_used`, Sequential's `load`); the generic `Estimator` names its helpers the same (`release`,
  `runtime_vendor`, `runtime_numeric_mode`, `to_saved_state`, `save_bytes`, `load_bytes`: one name per helper in the
  crate); a fit output (`fit_transform`) is sized from its own X
  (`MOJOLEARN_SIZE_FIT_OUTPUT`). Methods whose outputs are a RESULT (a splitter's `split`, data-sized outputs, the
  names of `get_feature_names_out`) give `Outputs` by field name; a method without X is called with x NULL;
  `__len__` / `__iter__` / `__getitem__` are `len` (with `is_empty`) / `items` / `get` (no `Index` impl: `Index`
  lends a reference into the value and cannot fail, and each item is the core's answer to a call; no `IntoIterator`:
  the core answers every item in one RESULT call that can refuse, so `items()` returns it whole). An attribute whose rank a
  setting decides is an `NdArray` of the state's shape; a handle-valued attribute gives owned `Estimator`s; a RESULT
  attribute (a search's `cv_results_` / `best_estimator_`, a meta-estimator's `estimators_` / `named_estimators_`) is an
  `AttributeResult` in the form the core gives it (a value, one estimator, a list, or them by name;
  `Estimator::attribute_result` by name); a list of byte strings (`tokens`) is a `Vec<Vec<u8>>`. A method that is no
  fit and answers the estimator itself (Sequential's layer verbs and `compile`, `load_state_dict`, `to`) changes it in
  place and returns `()`, as a fit does (its warnings are the estimator's `warnings()`, as a fit's); a complex output
  (`RealSHT`'s `call`) is an `NdArray` of the core's dtype, complex64 or complex128 (`NdArray::complex64` /
  `complex128`: row-major `[re, im]` pairs of `f32` / `f64`); a method's named arrays (`load_state_dict`'s weights,
  `connectivity`, `graph`) go by name through `Options::array` on its `_with` form, on every call path; a rank-1 X (`ProphetForecaster`'s dates) is a slice or a `DateTimes`. Values gain
  `Value::Integers` / `Value::Texts`; nested values are `Value::List`, `Value::Tuple` (a tuple of values of any kind;
  `Value::Numbers` is a tuple of numbers) and `Value::Map`, and `Value::ByteString` is Python's bytes (what
  `digest(value)` takes); `get_param` answers a value's elements. `SparseMatrix` (CSR / CSC / COO over the
  caller's slices, the header's `mojolearn_sparse` descriptor) passes where X goes; `View::sequences` is X of rank 3.
- Two ways to keep a fitted model, one per case (the manifest decides, ABI 11 `model_file` / `model_format`): `save_bytes()`
  is the core's model file, offered only on a class the core serves one for (`HAS_MODEL_FILE`, `MODEL_FORMAT`; one
  format for every language; Python reads it); `to_saved_state()` is the header's block recipe (export / import / labels
  restore) for the others, and its `to_bytes` form is this crate's only.
- ABI 11: a loaded model, a clone and every state of a handle-valued attribute are estimators of their own class as the
  core keeps it (`mojolearn_estimator_class`; `Estimator::load_any(bytes, device)` loads a file of any class); several
  outputs, keyword-sized and X-less rows (`kneighbors`, `sample`, `get_covariance`) come back as `Outputs` in Python's
  order (`Outputs::nested(a, b)` for a dict of dicts); `get_feature_names_out` is a `Vec<String>`; `exog`, `lengths` and
  `classes` go by name in `Options`; a function's `out=` is a builder method taking your `&mut [T]`, and an array list
  takes an iterator of `ArrayRef`s. Function arrays take `u8`, `u32`, `i8`, `[f32; 2]` and `[f64; 2]` (complex) through
  `ArrayRef::of`; `NdArray::dtype` / `complex64` / `complex128` / `u32s` / `i8s` read such outputs; a datetime X is a
  `DateTimes` (nanoseconds, converted once).

## Installing

The crates are built from this repository (`publish = false` in both manifests): add `rust/mojolearn` as a path
dependency, with `MOJOLEARN_LIB_DIR` and `MOJOLEARN_RUNTIME_LIB_DIR` naming the core library and its runtime
libraries, as above.
