# The Rust adapter

Two crates over the C library `libmojolearn_core` (`capi/mojolearn_core.h`, ABI 9). The adapter computes nothing:
every default, check, refusal text, algorithm and route is the core's.

| crate | what | written how |
|---|---|---|
| `mojolearn-sys` | `src/lib.rs`: every function of the header as an `extern "C"` declaration, every `#define` of `mojolearn_core.h` and `mojolearn_estimators.h` as a constant, the header comments as docs | GENERATED from the header (no bindgen, nothing at build time) |
| | `build.rs`: finds the library and emits the link lines | hand-written |
| `mojolearn` | `src/runtime.rs`: values, views, handles with `Drop`, errors, the threads rule, functions | hand-written (the only `unsafe` besides the sys crate, each block with a `SAFETY` comment citing the header) |
| | `src/estimators.rs`, `src/functions.rs`, `src/constants.rs` | GENERATED from `capi/mojolearn_api.json` |
| | `tests/generated/conformance_cases.rs` | GENERATED from `capi/tests/conformance.json` and `function_conformance.json` |
| | `tests/conformance.rs`, `tests/runtime.rs` | hand-written |

The template is `tools/ops/adapter_templates/rust_template.py`; its docstring states the naming rule.
`samples/` holds hand-written samples of the generated files (three estimators of different kinds, one function, a
few declarations, constants and cases) to compare with the first generator run; nothing builds them.

## Generate, build, test

```sh
python3 tools/ops/gen_member_schema.py          # the manifest and headers, when core/schema changed
python3 tools/ops/gen_adapters.py --lang rust   # writes the five generated files above
export MOJOLEARN_LIB_DIR=<dir of libmojolearn_core>            # the R package's variables (r/mojolearn/configure)
export MOJOLEARN_RUNTIME_LIB_DIR=<repo>/.pixi/envs/default/lib
export MOJOLEARN_LIB_NAME=mojolearn_core                       # optional; a GPU column: mojolearn_core_<target>_<mode>
cd rust && cargo build && cargo test && cargo clippy --all-targets && cargo test --features ndarray
```

Written for Rust 1.77 or later (`c"..."` literals), edition 2021. Dependencies: none beyond `std` and
`mojolearn-sys`; `ndarray` only behind the `ndarray` feature (off by default). Tests need no dependency: the
conformance cases are Rust data.

## Rules the runtime keeps

- Inputs are passed by pointer from the caller's slices; the adapter copies none. The core reads a float32 row-major
  X as it is and converts any other accepted dtype (float64, int32, int64) or a column-major layout once. A
  classifier takes numeric labels (the core encodes them) or class codes; text labels are not taken until the core
  takes them through C (encoding them is computation, the core's). Parameter values are owned by the builder (an
  array parameter is copied once into it, at construction).
- Outputs are one zero-filled `Vec` per call that the core writes in the requested dtype, or the caller's buffer
  (`*_into`, no allocation). Rows outputs are sized by one `mojolearn_member_outputs` call; a function's data-sized
  outputs are copied once out of its RESULT handle, which is then freed.
- A method's operation, inputs, query and output are asked of the core once per process (a static `OnceLock`); a
  function's id and outputs likewise. The per-call cost is the C call, the output allocation, the keyword packing
  when keywords are given, and the process lock for a family without `MOJOLEARN_GIL_FREE`. Construction, the schema
  reads, the functions and the result handles take the same lock, in one helper (`ffi_unruled` in runtime.rs), until
  the header states a thread rule for them.
- An `Estimator` owns its state: `Drop` frees it once; `close()` frees it and reports the status. `Send`, never
  `Sync`, no `Clone`. A handle given as a nested estimator (`Value::from(&est)`) is checked by the core's state table:
  a freed handle is refused in words.

## What a publication to crates.io would need (nothing is published)

Both manifests say `publish = false` until Andrew decides otherwise. A prebuilt or discoverable `libmojolearn_core` for users (a `-sys` crate cannot build it: the core is Mojo); a
decision on the crate names `mojolearn` / `mojolearn-sys` (check they are free); a repository URL in the manifests;
the generated files committed (crates.io packages the tree as it is); `cargo publish --dry-run` of both crates; and
docs.rs builds, which have no core library (a `docs` feature or a `DOCS_RS` branch in `build.rs` that skips linking).
