# Typed core: Python as a thin adapter over typed Mojo (0.9.1)

Andrew, 2026-12-04: Python becomes a thin adapter over a typed Mojo core. This file is the contract every follow-up
lane converts to, the shared blocks it uses, the template family (MaxAbsScaler) and the family split. Measurement it
rests on: `~/mojolearn-evidence/briefs-20261203/boundary-measure-RESULT.md` (doors do UNPACK, RUN and PACK inline,
and UNPACK/PACK decide bits today: casts, routes, label coding).

## 1. The contract

Every public operation is three steps, in this order, in one door function:

| step | takes | gives | may | may not |
|---|---|---|---|---|
| UNPACK | Python objects (model fields, args, context) | a typed request: `ArrayDesc`/`PinnedArray` per operand, typed scalars, the selected image's entries and capability bits | read and type-check; refuse in the family's words; select the compiled image the request's mode names | change a value (no dtype cast that changes bits, no clipping, no rounding), choose a route, code a label, loop over values, compute |
| RUN | typed Mojo values (Int, Bool, Float64, `ArrayDesc`, typed plans) | typed buffers and typed results | every decision: routes, layouts, thresholds, casts (as named, keyed conversions), label coding, refusals that depend on values, the program | import Python or name `PythonObject` (tools/python_free_dirs.sh fails it) |
| PACK | RUN's buffers and results | Python objects (arrays wrapping RUN's buffers, fitted fields) | wrap, set fields | decide anything: no argmax, no decode, no gather, no value loop |

- A cast that changes values, a route choice or a label code that today sits in UNPACK or PACK moves into RUN as a
  named function (`<family>_fit_route`, `<family>_fit_plan`, `<family>_encode_labels`), whose inputs are typed words,
  so its decision is keyed by what it reads and visible in one place.
- Selecting the compiled image for the requested numeric mode is part of the request (the mode is a typed field of
  it; the image's capability bits are typed words). Routes WITHIN an image are RUN decisions.
- Native checks and oracle checks call RUN: the same plan/program functions the door calls, never a hand copy of
  the door's arithmetic. A native member (core/*_member.mojo) builds the same plans as the door.
- The transport call (`xprep_run_caps`, an entry-table call, a GIL-released kernel launch) is the step between
  RUN's plan and PACK. Where the transport still takes a Python record (x_prep's arena storage and input records),
  the door hands it the owner pin of the `PinnedArray`; the typed x_prep request is follow-up work of the x_prep
  owner lane, not of each family.
- No value may change in the conversion (stricter than the standing bits rule): every moved decision lists its old
  and new site with the arithmetic shown equal (see section 4).

## 2. Files and names

| what | where | name |
|---|---|---|
| RUN of a family | beside its kernels, in a Python-free directory (`x_prep/`, `core/`, the family's own dir) or `bindings/<family>_run.mojo` (any `*_run.mojo` is held Python-free) | `<family>_<op>_plan`, `<family>_<op>_program`, `<family>_<op>_route`, `<family>_check_<what>`, `<family>_<op>_refuse` |
| the door | `bindings/<family>_native_door.mojo` (or the existing door file) | `<family>_lifecycle_c` (C entry), `<family>_<op>` per operation, `<family>_<what>_unpack`, `<family>_<op>_pack` |
| keys table | spec `tools/keys_tables/<family>.keys`, generated `bindings/<family>_keys_unpack.mojo` | `<family>_keys()`, `<PREFIX>_OPN_<OP>` |
| typed request structs | the door file (they hold Python pins) | `<Family>Selection`, `PinnedArray` per operand |
| typed plans | the RUN file | `<Family><Op>Plan` (plain Int/Bool words, `@fieldwise_init`, `ImplicitlyCopyable`) |

Plans are plain words and the program is built by a separate `<family>_<op>_program(mut program, plan)`: no struct
owns a `List` that has to be moved out of a field (AGENTS.md part 6, moving a nested field).

## 3. The shared blocks (lane typed-core-pilot)

| block | file | what | replaces |
|---|---|---|---|
| B1 scalars | `bindings/py_scalars.mojo` | `builtin_types()` (int, float, bool, str, list, tuple, dict, type, bytes, bytearray, range, complex, memoryview, slice held for the process: one slot fetch), `read_bool`, `read_int`, `read_int_or`, `read_float`, `read_str_choice` | per-family `_int/_float/_truth/_word` (741 defs) and the per-call `native_loaded_module("builtins")` + `b.int` reads |
| B2 arrays | `core/array_desc.mojo` (`ArrayDesc`, Python-free), `bindings/py_array_desc.mojo` (`PinnedArray`, `pinned_xprep`, `pinned_dense_f32`) | address, shape, element strides, dtype, finite verdict; the owner pin beside it; owners moved in, never copied | the `values[3]`, `values[4]` reads and the untyped record tuples handed around |
| B3 errors | `bindings/py_error_raise.mojo` | `native_error_raise(error, classes)`, `native_error_raise_ctx(error, classes, args_ptr, at)` with `ERR_*` bits (incl. ZeroDivision, Interrupted, Overflow, FileNotFound, OS, Assertion, ModuleNotFound, StopIteration, Exception, Value; fallthrough `ERR_DEFAULT_TYPE` / `ERR_DEFAULT_RAW`): the door states the classes its old ladder raised; every other prefix is ValueError with its text, as before | 418 ladder rungs in 105 files |
| B5 entry trivia | `bindings/py_entry_common.mojo` | `entry_numeric_mode`, `entry_host_numeric_mode`, `entry_vendor` (COMPILED_VENDOR), `entry_host_vendor`, `entry_host_column`, `entry_host_sabotage`, `entry_flag[FLAG]` (a family's compile-time sabotage flag): one body each; every entry registers them under its own names with literal `def_function[...]("<name>")` lines (so tools/mojo_registrations.py still reads them) | 622 per-entry bodies in 164 entries (lane typed-core-L8; codemod `tools/ops/typed_core_entry_trivia.py --check`); 2 stay (byte LM host's runtime flag, metrics' `umap_numeric_mode_binding` named by a comment) |
| B10 C entry | `bindings/py_c_entry.mojo` | `c_entry_args(packed, arity, words)`: the borrow, the arity read, the refusal text; the entry keeps its own try/except and reporter | the 3-line borrow + `len(args) != N` check (486 sites; the x_sequence pair's 23 converted, the family doors' are lanes 1-7's) |
| B6 keys | `tools/gen_keys_table.py` + `tools/keys_tables/<family>.keys` | one spec line per name or operation; the tool writes field, None and fill; `--check` fails a table that differs from its spec | the three hand-written copies of each name in 40 `*_keys_unpack.mojo` |

Not done here, owned by the follow-up lanes: B4 refusal words (wording must stay per family), B8 pack helpers, B9
`require_fitted`. B7 (GPU/host twin entries) is open: the identical-text twin bodies (x_neighbors 78 defs / 814 lines,
x_cnn 42, x_sequence 31, decomp 13, ...) call the same names bound to different modules (`x_neighbors/device_ops` vs
`host_ops`, `pca_fit_host` vs `pca_fit_host_run`); only ~70 lines read nothing column-specific. Sharing the rest needs a
compile-time op selector (one module the twin imports, binding each op name to its column's module) that only a compile
can show builds on the host column without the device modules; the integrator decides it with the first -O0 check.

Hot path (AGENTS.md "No refactor adds cost on a hot path"): every handle (keys, builtin types) is one slot fetch per
door call, fetched outside loops and passed down by pointer; readers are `@always_inline` pointer compares; owners
are moved into typed records; refusal text is a `StaticString` turned into an `Error` only on the raise path.

## 4. The template: MaxAbsScaler

Files: `bindings/maxabs_native_door.mojo` (UNPACK, PACK, the C entry), `x_prep/maxabs_native_run.mojo` (RUN),
`bindings/maxabs_keys_unpack.mojo` (generated from `tools/keys_tables/maxabs.keys`). The member
(`core/prep_member.mojo` `_fit_maxabs`, `_transform_maxabs`) and the native check
(`checks/native_tests/prep_scalers_sklearn.mojo` `maxabs_case`) build the same RUN plans; the oracle check
(`checks/native_tests/oracle_prep.mojo`, MaxAbsScaler.oracle) reaches them through the member.

Every moved decision, old site -> new site (the arithmetic is the same expression, so no value changes):

| decision | old | new |
|---|---|---|
| fit route (direct entry vs program) | door `maxabs_fit`: `if direct is not None` | RUN `maxabs_fit_route(has_direct)` |
| blocks, scratch, host, fused, dest, bound refusal, device_scratch, arena size | door `maxabs_fit` and member `_fit_maxabs` (two copies) | RUN `maxabs_fit_plan` (one) |
| part / ma offsets and the three stages | `_maxabs_fit_program(program, work, fused, n, d, blocks, host, sc, dest)` | `maxabs_fit_plan` (part, ma) + `maxabs_fit_program(program, plan)`: same expressions on the post-fusion host |
| infinite-input refusal | door and member, two `scaler_refuse_infinite(..., same words)` | RUN `maxabs_fit_refuse` |
| feature-count refusal | door (`type is int and value == d`) and member (`x.cols != d`) | RUN `maxabs_check_features(fitted, d)`; UNPACK gives -1 for a non-int (`read_int_or`) |
| transform dest, bound refusal, dev_out, host | door `_maxabs_apply` and member `_transform_maxabs` | RUN `maxabs_apply_plan`; `maxabs_apply_large` is the 2^27 threshold, read before the capability bits are fetched as before |
| transform stage 3 | `_stage(program,3,n*d,0,n*d,d,-1,n*d or -1,dest)` twice | RUN `maxabs_apply_program` |

## 5. The follow-up lanes

`python3 tools/ops/typed_core_family_split.py --lanes 8 --out <dir>` recomputes this from the tree. Families by file
prefix (boundary-measure `family_of`); code lines exclude blanks, comments and docstrings. Base 66c0e260e1: 359
families, 1,458 files, 311,683 code lines.

| lane | families | files | code lines | families (largest first) |
|---|---|---|---|---|
| 1 | 30 | 193 | 40,146 | member sequence cluster cfb logistic scaler linear manifold mamba tsvd minmax radius autoarima numeric ipca kpca ivf robust label maxabs spectral lda lr ica p3nc standard mamba3 meta kit graph |
| 2 | 27 | 153 | 40,142 | prep metrics mcls tsa signal conformal survx optimize pls public hotpath neighbor full params prophet pde estimator arima jl fingerprint affinity recurrent cpython samba small framework init |
| 3 | 26 | 146 | 40,149 | trees linalg arena neural lm archive labels generation seqmc kmeans astro mcrisk scvi feature mode device boundary als normal harmony preprocessing score usermodel compiled optics sha256 |
| 4 | 28 | 196 | 40,145 | host xcnn gp xseq svc tokenizer gbdt nlme svm embedding pharmadev forest model kde family nmf backend lowbit metric ocsvm gnn classifier borrowed torch nearest py2mojo residual fit |
| 5 | 27 | 185 | 40,148 | causal native classical byte resample array kernel stats hdbscan neuralops statespace mixedmodels pkpd generator dbscan chem pcs flowsom apple frame rp tensor svr holtwinters parameter core lof |
| 6 | 27 | 188 | 40,142 | parallel x neighbors optimizer decomp training admitted transformer mixture user geostat xtrees qn mcd p3 randstreams fitted portfolio batch density class declared tree dev runtime schedule rf |
| 7 | 27 | 210 | 40,146 | msel autograd sequential mani cross pca operation survival dict medimg bayes nn forecast pandas hierarchy arrow str umap agglo session fa iforest function base perf2 perf3 pmx |
| 8 | 167 | 187 | 30,665 | mechanical: `py_*` shared primitives and the 166 `_mojolearn*` entry bindings (B5 trivia, B7 twins, B10 C-entry wrapper, the GPU trivia) |

The scalers (scaler, minmax, robust, standard, maxabs) are one unit in lane 1: they share
`bindings/scaler_route_unpack.mojo` and `scaler_lifecycle_native_door.mojo`.

Order: (0) the shared blocks and the template (lane typed-core-pilot, done); (1) lane 8 first, alone: it touches
every entry binding, and the family lanes then import the finished blocks; (2) lanes 1-7 in parallel, each family
converted end to end as section 4 (keys spec, op codes, one ladder, typed request, RUN plans the checks call, the
old/new table of every moved decision, `tools/check_admitted_call.py` DEBT lowered in the same commit); (3) one
integration branch, one -O0 check, one GitHub build, the verify smoke (`tools/ops/wheel_verify_smoke.sh`).
