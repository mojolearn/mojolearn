# NOT IN CORE (lane not-in-core, 2026-12-07): every piece of logic that runs outside the Mojo core

Worktree `~/mojolearn-wt/not-in-core`, branch `lane/not-in-core` (cut at 60d72c1223, "merged parity29 and
leftovers"). Read with rg / grep and bounded ranges; nothing run. Line numbers are of that head.

Classes: **LOGIC** (chooses, validates, computes, sequences, sets a default, generates data, reads or writes a format,
or converts beyond laying bytes out: must move into core behind C); **layout** (turns a language value into C
arguments or back, ties the core's free to the language's destructor, raises the class the core's word names:
allowed); **test tool** (verification / evidence tooling, not product execution). "Size" is lines of the item.
"Adapters": which of the nine have the same logic (py = python_capi, jl, go, rs, cpp, R, m = MATLAB, mojo = mojo_api;
the C header has ONE helper, the `MOJOLEARN_X_STEPS(t)` macro, capi/mojolearn_core.h:369, layout). Logic one adapter
has and another lacks is marked "py only" etc.

OUT OF SCOPE (said once): build-time generators (`tools/ops/gen_*.py`, the adapter templates as generators), tests,
benchmarks and the repo's own tooling. The templates are read only for the code they EMIT into every package.

Checks made on the way: no core directory imports `bindings` (0 files, grep `from bindings.` over every non-adapter
tree); no core file uses Python (3 hits, all comments: core/launch_log.mojo:35, core/discriminant_member.mojo:331,
core/naive_bayes_member.mojo:539 — the last two name a `core/prep_classify_prog_run.mojo` import that is gone).
`to_device` (MoEBlock, Embedding, LayerNorm) is a core admit method (`_admit`), no adapter logic.

## 1. The generated Python adapter: python_capi/mojolearn_capi/_runtime.py (5089 lines, read whole), __init__.py (142), and what python_template.py emits

### 1a. LOGIC (must move)

| # | where | what it does | class | size | core entry it should become / call | adapters |
|---|---|---|---|---|---|---|
| 1 | _runtime.py:739-744 `_shape_refusal` | refuses a 1-D X / wrong rank with ITS OWN words ("Expected a 2D array ... reshape it") | LOGIC (validation + refusal text) | 6 | pass the array's rank to member_fit / member_call / function_call; core refuses in its words | py, jl (runtime.jl "2D array" x8), R, m (Model.m x10); go/rs/cpp typed |
| 2 | _runtime.py:755-807 `_target_dtype`, `_to_numpy`; 1455-1458, 1329-1332 | chooses the dtype a foreign array is converted into (bool/float16/uint8 -> float64 or int64, complex64/128, the "only integer dtype" rule) and copies strided / column-major arrays to C order | LOGIC (AGENTS: dtype and layout are converted once, in core) | 60 | core admission takes U8/bool/F16/I8/U32 words and strides (a strides block) on every array entry and converts once | all nine (jl `_matrix_arg` copy to Float64 :1096; R glue; m `as_float` :554; go/rs/cpp refuse other types) |
| 3 | _runtime.py:893-910 `_x_given_in`, 1339-1348 `_datetimes_value` | converts datetime64 of any unit / lists of datetime to nanoseconds | LOGIC (unit conversion) | 22 | a DATETIME dtype word with a unit field; core converts | all (jl `_ns` :1198, go `NewTimes` :423, m `nanoseconds` :960, rs, cpp, R) |
| 4 | _runtime.py:1009-1013 `_target_in`; 3246-3257 (`_fit` y routing) | decides an integer y is copied to float64 (else "read as class codes"); refuses `y_codes` without `y_labels` with its own NotImplementedError text | LOGIC (decision + refusal text) | 17 | member_fit takes y as given with its role word; core casts and refuses | py, jl `_fit_y` :1624, go, rs, cpp, R, m |
| 5 | _runtime.py:1020-1075 (labels rule), 3310-3322 `_read_text_classes`, 3340-3345 `_map_classes`, 3418-3451 (`_apply` text_labels / numeric label dtype), 4286-4303 `_restore_labels`, 2935-2936 | THE LABELS MAPPING: predict writes a class INDEX, the adapter maps it through classes_ it read; numeric labels echoed in the fit's dtype; label kind decided from classes_' dtype after a load | LOGIC (decoding with decisions; state kept in the adapter: `_labels`, `_classes`) | 90 | core writes the labels themselves: a TEXT dst / RESULT texts for text labels, the fit's dtype for numbers (member_outputs answers it) | all eight non-C (jl `_label_map` :1270, go `labelsOf` :1892, rs `text_labels` :2805, cpp `classes_text` (mojolearn.hpp:24-35), R, m `map_output` :1800, mojo member.mojo) |
| 6 | _runtime.py:3324-3338 `_ragged_out` (template :1285-1288) | MultiLabelBinarizer.inverse_transform: cuts flat codes by counts and maps each through classes_ into tuples | LOGIC (label decoding + regrouping) | 15 | the method's RESULT carries the labels (TEXT) and counts; adapter only splits | py only |
| 7 | _runtime.py:3271-3284, 3428-3447 | output dtype fallback chain (o_dtype -> slot dtype -> F32), vector vs matrix from `slot.shape` and the fit's `y_matrix`, rank-3 reshape | LOGIC (output form decided outside core; `_y_matrix` kept in the adapter) | 25 | member_outputs answers rank and extents (core keeps whether the fit's y was a vector) | all (jl `_out_type` :1554 / `_out_vector` :1566, go `output` :1854, rs, cpp, R, m) |
| 8 | _runtime.py:3988-4059 `_read_attribute` / `_read_one` | classes_ presented in the labels' dtype; U8 attribute read as bool; rank inferred "r != 1 -> matrix" for rank -1 | LOGIC (form decisions) | 20 | attribute_info answers presented dtype and rank for every attribute | all |
| 9 | _runtime.py:2437-2457 `_SentinelAttribute` (template :1912-1916) | sentinel value -> None; an empty array -> None (OneHotEncoder.drop_idx_) | LOGIC (decoding decision) | 21 | the attribute as an optional-int list (DTYPE_NONE items) from core | all nine (jl `_sentinel_attribute` :869, go :363, rs, cpp :3503, R :1405, m :317, mojo :1219) |
| 10 | _runtime.py:1590-1650 `_digest_parts` (template :2357-2368 "adapter_filled") | digest(value): walks a Python value and WRITES the structure text of core/runtime_digest_value.mojo; chooses that an object is `__class__` + its public `vars()`, that a dict subclass is an object, bool arrays as `B` | LOGIC (format writer; the walk itself is irreducible, the choices are not) | 61 | core owns the grammar and the object rule (a documented "record" form); adapters walk only | py, jl :883, go runtime_admit.go:396, rs :4558, cpp :1490, R :617, m :1137 (seven encoders, seven object rules); mojo lacks |
| 11 | _runtime.py:1847-1850 (`json_text` reading), 2645-2648 (`_make`), 2917-2918 (`_send_params`), 4660-4661 (`_function_call`), 5020-5042 `_state_dict_out` / `_state_dict_in` | JSON-ENCODES values (Worker address pair, expected_commits, checkpoints, the non-array part of a state dict) and merges / splits a state dict into JSON text + arrays | LOGIC (format write / read) | 40 | core takes these as named values (DICT / nested list kinds) and answers a state dict as typed RESULT fields | py only (other adapters make the caller pass JSON text: go `JSON` type, R `toJSON`-free) |
| 12 | _runtime.py:1656-1679 `_lift_dicts`, `_held_groups` (template :1775-1785) | torch-style param groups: each dict -> ParamGroup(**d), arrays flattened in group order, counts per group | LOGIC (structure decided) | 24 | bind_params takes the groups as a list of named DICTs with their arrays | py only |
| 13 | _runtime.py:1682-1698 `_nest_flat`, 1713-1733 `_flatten_dict` | optimizer state_dict: dotted names <-> nested dict; digit segment -> int key; rank-1 -> list; one element -> scalar; numeric leaves -> DICT | LOGIC (format decisions; lossy scalar/array choice) | 39 | state_dict RESULT with typed leaves (scalar vs array) and explicit nesting | py only |
| 14 | _runtime.py:1744-1749 `_is_tensor_id`, 1772-1781 `_is_mapping`, `_is_bytes_like`; template :1798-1833 (forward -> `_forward_tensor` / `_forward_array`), :1358-1361, :1382-1389, :1411-1423, :1444-1447 | DISPATCH: picks which of two core methods runs from the argument's type (a tensor id vs an array; a path vs a mapping of tensors; text vs bytes) | LOGIC (choice of operation) | 40 | one method entry taking either value kind (TENSORS / ARRAY, TEXT / U8, path / named arrays); core chooses | py only (cpp/rs/go expose both methods) |
| 15 | _runtime.py:3108-3220 `__reduce__`, `_save`, `_attribute_bytes`, `_restore_from`; 4424-4435 `_restore`; 1834-1839 `_rebuild_from_state` + template :1838-1843 | PICKLING / SAVED STATE: an adapter-defined format {abi, schema_hash, classes, blocks, labels, label_kind, y_matrix}, the export-by-index walk, the import walk with IMPORT_DONE, labels restore; for model_file:false classes, `cls(**get_params())` then `load_state_dict` | LOGIC (format + sequencing) | 150 | ONE state blob from core for every kind (mojolearn_model_save / _load extended to CAN_EXPORT kinds and to optimizers / schedules); adapters pass bytes | seven formats: py (dict), jl `SavedState` :2654-2765, go `Save` :3447-3632, rs binary "MOJOLEARN-RS-STATE-1" :3902-4200, cpp (mojolearn.hpp:35), R (model.R save_state), m `save_state` :407 / `restore_state` :538; mojo lacks |
| 16 | _runtime.py:2751-2763 (`__setattr__` pending), 2809-2889 `set_params`, 2891-2902 `_check_values`, 2904-2938 `_send_params`, 2961-2979 `_apply_pending`, 2981-3007 `_replace_state`; 3238-3239 | scikit-learn set_params: `name__key` routing to nested estimators and named list members, member replacement, carry-the-fit-or-make-a-new-state fallback (try/except), a scratch state to validate, grid / folds params forcing a new state, deferred params applied at the next fit | LOGIC (routing, sequencing, validation) | 200 | estimator_set_params takes `a__b` keys and list-member names, carries or replaces the state itself (grid and folds included) and validates in core | py only (jl `set_params!` :2285, go `SetParams` :3148, rs :3663, cpp :2220, m :368 send flat keys; R :1587 refuses a grid in its own words) |
| 17 | _runtime.py:2769-2807 `get_params(deep)`, `_list_members` | flattens nested params as `name__key` and named list members | LOGIC (structure) | 39 | a get_param_names(deep) entry; core answers the flattened set | py only |
| 18 | _runtime.py:2688-2712 `_grids` | validates the grid's shape with its own words ("a grid is a dict of candidate lists", "candidates ... are a list or a tuple"), types candidates by the nested estimator's value types | LOGIC (validation + typing) | 25 | estimator_grid takes the whole grid value and checks it | py, jl `_grids!` :987 (same words), R :379, m `grid` :834; go/rs/cpp per entry |
| 19 | _runtime.py:4307-4350 `__sklearn_clone__` | falls back to the constructor when params are pending, the class has grid / folds params, or the core's text starts "NotImplementedError:" (META states) | LOGIC (sequencing on a refusal-text match) | 44 | estimator_clone serves META states and grid / folds states | py only (jl `clone_model` :2523, go `clone` :2939, rs `clone_unfitted` :2577 call core only) |
| 20 | _runtime.py:2247-2251 `_wrap_state` | a parameter the core keeps no value for takes the Python class's default | LOGIC (default) | 5 | get_param answers every parameter of every state | py only |
| 21 | _runtime.py:4279-4282 `load_bytes` | refuses a model file of another class in its own words | LOGIC (validation) | 4 | model_load takes the expected class name and refuses | py, jl `load_model` :2572, go `loadModel` :2861, rs `load_named` :2474 |
| 22 | _runtime.py:4374-4383 `_device_word` | validates `device` (None/'gpu'/'cpu') with its own words | LOGIC (validation) | 10 | the device as TEXT; core refuses in its words | py, cpp, R glue, m mex, mojo; jl/go/rs enums |
| 23 | _runtime.py:1998-2016 `_Record.check` | fabricates a check verdict for result objects ("mojolearn.check-both.v1", ran False, reason texts) | LOGIC (a reply made up in the adapter) | 19 | the core check refuses a result object in its words | py only |
| 24 | _runtime.py:4090-4144 `_read_result` | guesses the form of a meta RESULT: the handles field is "the attribute's own, else the one int64 field beside family"; a lone TEXT field becomes dict keys | LOGIC (heuristic) | 30 | estimator_result declares its form (handles field, names field) | py; jl `_state_attribute` :2115, go `Estimators` :3046, R :1450, m `attribute_models` :1812 each decide their own way |
| 25 | _runtime.py:3875-3884 `_sparse_call` | an absent structure field defaults to X's own (result shares X's structure); falls back to SparseOutput | LOGIC (small choice) | 10 | the RESULT always answers indices / indptr (or a "shares X" flag) | py, go `sparseCall` :2189, rs (:3069) |
| 26 | template :1240-1245 (`python_input_alias`), :1255-1271 (`python_flags`: exclusive-count check, dispatch to another method, NotImplementedError text) | alias precedence; two-flags check; a flag selects another method | LOGIC (validation + dispatch) | 30 | the method entry takes the alias and the flags; core refuses and selects | py only |
| 27 | template :1429-1435 (`python_block_keywords`: `flag=(x is not None)`, `count=len(x)`) | derives a param's value from another argument | LOGIC (computed values) | 7 | core derives flag / count from the array block | py only |
| 28 | template :1741-1794 (held arrays bound by a second call, a dict param delivered by a second call `_construct_with`, construct_input then fit); _runtime.py:3801-3811 `_construct_with` | construction SEQUENCED as two or three C calls (new, then bind_params / load, then fit) | LOGIC (sequencing) | 55 | mojolearn_estimator_new_with_handles takes an array block (held / named arrays) and a fit-on-construct flag: one call | all nine (jl `_construct_with` :825, `_bind_held` :838, `_deliver_named` :853, `_construct_input` :937; go `bindHeld` :307, `deliverNamed` :323; m `bind_held` :1346, `deliver_named` :1369; rs, cpp, R, mojo) |
| 29 | template :1834-1837 (`python_tuple_property`: CausalLM.blocks) | calls `blocks(i)` n_layers times to build a tuple | LOGIC (loop sequencing) | 4 | a method answering the list of block states | py only |
| 30 | template :1880-1886 (`list_of` count) | item count from `len(get_params()[p])` or `len(_held)` | LOGIC (computed count) | 6 | the RESULT answers its own item count | py only |
| 31 | _runtime.py:2948-2959 `_restore_settings` (template :1561-1567) | SCVI set_state: applies init_params by set_params, then pending, before the restore | LOGIC (sequencing) | 12 | set_state takes init_params and applies them in core | py only |

### 1b. layout (allowed; listed so the count is complete)

| # | where | what it does | class | size | note |
|---|---|---|---|---|---|
| L1 | _runtime.py:153-408 | load the libraries, declare entries once, ABI / schema-hash refusal | layout | 255 | loader |
| L2 | _runtime.py:410-535; 457-460 | exception classes by the core's class word, sklearn NotFittedError bridge; `EXCEPTION_MODULES` hand table | layout | 125 | the module table is hand-typed: better from the schema |
| L3 | _runtime.py:541-558, 4198-4216 | column / vendor / mode code -> word tables | layout | 30 | each adapter repeats the vendor table: core could answer text |
| L4 | _runtime.py:574-588 | locks by the GIL_FREE word | layout | 15 | |
| L5 | _runtime.py:604-736, 839-886, 913-980, 4558-4644, 1927-1974, 1815-1831 | arrays by pointer (`_BufferHold`, `_interface_in`, `_buffer_in`, `_x3_in`, `_sparse_in`, `_dst_in`, `_out_buffer`, `_function_array`, `_block_arrays`, `_keyword_array_block`) | layout | 420 | |
| L6 | _runtime.py:1195-1503, 1558-1584, 983-1006 | named values (`_Named`, `_pack`, `_pack_array`, `_pack_dict`, `_texts_value`, `_integers_value`, `_pack_tensors`, `_pack_bytes`, `_pack_classes`, `_estimator_list`, NUL checks) | layout | 330 | |
| L7 | _runtime.py:1530-1552, 1752-1812, 1865-1920, 5004-5051 | `_columns`, `_given`, `_tuple_items`, `_dict_given`, `_dict_entry`, `_with_arrays`, `_x_items`, `_ragged`, `_ragged_labels`, `_item`, `_item_or` | layout | 140 | |
| L8 | _runtime.py:1081-1189, 1977-2073, 4814-4997, 5054-5080, 3886-3924 | outputs: `Array`, `_empty`, `_result_field`, `_list_fields`, `_sparse_fields`, `_folds_of`, `_shape_result`, `_decode_text` (JSON decode of a core-chosen format), records, named tuples, `*arrays` flattening (4791-4796) | layout | 430 | |
| L9 | _runtime.py:2257-2541 | attribute descriptors (`_Attribute`, `_Live`, `_State`, `_None`, `_Self`, `_Method`, `_PropertySetter`, `_Dict`, `_Param`, `_Text`, `_Ragged`, `_Compose`, `_Unavailable`) | layout | 285 | |
| L10 | _runtime.py:2195-2199, 2621-2747, 4363-4371 | lifetime: finalizer, `_adopt`, close, lent holds | layout | 140 | |
| L11 | _runtime.py:3347-3366, 4438-4444, 4893-4911 | notices -> Python warnings | layout | 45 | |
| L12 | _runtime.py:2583-2617, 3081-3104, 3926-3940 | sklearn idioms: user-subclass params, `__repr__` (non-defaults), tags (exempt), `_grid_candidates` (positions -> the caller's own values, keys sorted) | layout | 85 | |
| L13 | _runtime.py:4220-4284, 4386-4421 | model file bytes to / from a path | layout | 85 | core's bytes; core could take a path |
| L14 | __init__.py:15-142 | module layout, deprecated-alias warnings (text from the schema), class methods | layout | 128 | |
| L15 | _runtime.py:4946-4960; template :2459-2539 | verify(): one C call, rows decoded | layout | 95 | |
| L16 | _runtime.py:4447-4474 | `_construct_by_name` (conformance replay), `estimator_names` | layout | 28 | |

## 2. The other eight adapters

The clusters of section 1 recur; which runtime holds each (grep over julia runtime.jl, go runtime.go +
runtime_admit.go, rust runtime.rs, cpp mojolearn.hpp, R model.R + mojolearn_glue.c, MATLAB Model.m + mojolearn_mex.c,
mojo_api member.mojo): rows 2, 3, 4, 5, 7, 8, 9, 10, 15, 28 are in every adapter (each its own copy; row 15 is seven
different saved-state formats, row 10 seven encoders); rows 11, 12, 13, 14, 16, 17, 19, 20, 23, 26, 27, 29, 30, 31 are
Python only (the other eight lack them: the plainest sign they are core's). Adapter-only items outside those:

| # | where | what it does | class | size | core entry it should become / call | adapters |
|---|---|---|---|---|---|---|
| 32 | r/mojolearn/R/frames.R:9-47 `.ml_feature_names`, `.ml_by_name` | keeps feature_names_in_ in the R model; matches a later table's columns BY NAME and reorders | LOGIC (validation + reordering) | 40 | core keeps feature names with the state (a names input on fit) and checks / reorders | R only (py: 0 `feature_names_in_` in the generated estimators) |
| 33 | r/mojolearn/R/tidymodels.R:61-225 `.ml_count`, `.ml_parsnip_translate` | parsnip -> estimator params, with arithmetic: logistic_reg `C = 1 / penalty` (:144), ElasticNet objective rescaling (:111), `mtry` as a count | LOGIC (computes parameters) | 165 | schema "kwargs" aliases with core-side conversion (the GradientBoosting alias mechanism) | R only |
| 34 | r/mojolearn/R/single_cell.R:61-120 | `mojolearn.densify_limit` default 5e7 and the densify-or-not choice | LOGIC (default + choice) | 60 | core sparse admission (no densify in the adapter) | R only |
| 35 | r/mojolearn/R/model.R:1587 | set_params refuses a grid in its own words | LOGIC (refusal text) | 1 | row 16 | R only |
| L17 | julia runtime.jl:757 `_from0`; m Model.m:554 `as_float`, :960 `nanoseconds`; go runtime.go:423 `NewTimes`; julia ext/MojolearnSparseArraysExt.jl (70) | language idioms (1-based positions, MATLAB doubles, Go time, Julia sparse descriptor) | layout | ~110 | | |

## 3. The old Python package `bindings/mojolearn` (1459 .py files, 321,576 lines) and its commands

Public names: docs/plans/PYTHON_ADAPTER_PARITY.md (generated at this head) gives 938 names, 927 served through C with
nothing lacking, 11 served with something lacking. Those 11: nine are positional-vs-keyword argument forms only
(layout: SGD/Adam/AdamW step*, Sequential layer methods, SCVI fit/..., ops.Session, CausalLM / ParallelCausalLM
load_state_dict), plus the two rows below and two module-placement lacks (L18).

| # | where | what it does | class | size | served through C today? | adapters |
|---|---|---|---|---|---|---|
| 36 | bindings/mojolearn/_gbdt_host.py:114 `HostGBDT.from_file`, its `feature_importances_`; bindings/host_archive_native_door.mojo | loads a GBDT from model text; no core entry (`from_file` in no core/schema file) | LOGIC (format read) | ~70 | NO | py-old only |
| L18 | parity rows 932, 939 | `signal.Pelt`, `signal.WaveletPacket`, `causal.OverlapResult`, `causal.overlap_diagnostics` not laid out in their module | layout | - | names served; placement missing | |
| 37 | bindings/mojolearn/adapters/anndata.py (1355): table :86-940, `_pack` :1162, `_write` :1256 | Scanpy/Squidpy names mapped to estimators, with constant ("fixed") keywords = adapter-chosen defaults, parameter renames, obs codes built, densify/one dtype conversion, results written into AnnData slots | LOGIC (defaults, renames, choices) + layout (slot writes) | 1355 | NO (python_capi has no adapters module) | py-old only (R single_cell.R is the Bioconductor analogue, row 34) |
| 38 | bindings/mojolearn/adapters/mudata.py (285) :148-245 | joint inputs over modalities, `intersect_obs` | LOGIC (sequencing, selection) | 285 | NO | py-old only |
| 39 | bindings/mojolearn/adapters/medimage.py (537): `_dicom` :235, `_nifti` :223, `_slices` :203, `one_hot` :309, `write_nifti` :425, `write_dicom` :465 | NIfTI / DICOM read and write (nibabel, pydicom), slice ordering by position, one_hot as a sequence of Session ops | LOGIC (format read/write, sequencing) | 537 | NO (`predict_labels` calls the model's core method) | py-old only |
| L19 | adapters/max.py (251), adapters/torch.py (23), adapters/_torch_compile.py (12) | MAX / Torch buffer interchange, torch.compile backend hook | layout | 286 | NO (no generated framework adapters) | py-old only |

`python -m mojolearn` (bindings/mojolearn/__main__.py, 764 lines) subcommands. The core verify is
`mojolearn_verify_run` / `_coverage` (core/core_verify.mojo: every lane's light fixture, digest vs one reference,
tamper); the core check is core/check_entry.mojo (core/schema/functions/check.json: check, recipe, digest); the
core model verify is core/model_verify_entry.mojo.

| # | where | what it computes / sequences | class | size | served through C today? |
|---|---|---|---|---|---|
| 40 | `verify` default / --classic / --neural / --all / --smoke / --quick / --lanes / --fixtures / --repeats / --cell-* / --tamper-test / --coverage / --report: _verify.py (1688), _verify_all.py (5307), _verify_api*.py (13 files, 2370), _verify_light*.py (477), _verify_worker.py (458), _verify_extended.py (395), _verify_small.py (108), _verify_device.py (468), _verify_native_runtime.py (346), _verify_paths/_provenance/_resources/_public (393) | API/TAPE checks with fault controls, cell workers and fresh processes, models lanes, a coverage report | test tool | ~12,400 | PART: lane digests + tamper + coverage are core (verify_run / verify_coverage); the API fault checks, worker/cell orchestration and models lanes are not |
| 41 | `verify --cross-check / --commitment* / --challenge* / --reference-table / --records / --emit-reference / --confirm-reference / --record-out`: _verify_ledger.py (188), _verify_reference.py (1285) | ledger, commitments, challenges, reference cards | test tool | ~1,470 | NO |
| 42 | `verify --recipe / --against`: _verify_recipe.py (1296) | recipe runs and their records | test tool | 1296 | PART: `recipe` is core (check.json); the record / against flow is not |
| 43 | `verify --check / --fit-both / --fit-*`: _verify_check.py (151), _check_both.py (1101) | two-library comparison of one estimator | test tool | 1252 | YES: core/check_entry.mojo |
| 44 | `verify-model`: _verify_model.py (385) | model file verify | test tool | 385 | YES: core/model_verify_entry.mojo (model_verify.json `read`) |
| 45 | `verify-generation`: _verify_generation.py (196) | generation, sampling, streaming, resume | test tool | 196 | NO |
| 46 | `verify-graph`: _verify_graph.py (1846) | captured graph execution | test tool | 1846 | NO |
| 47 | `verify-distributed-program`: _verify_distributed_program.py (151) | distributed program | test tool | 151 | NO (leftovers2 3(a): its make chain needs the Session/Program capture form in core_verify) |
| 48 | `verify-partitioned-program`: _verify_partitioned_program.py (160) | partitioned program | test tool | 160 | NO (same) |
| 49 | `verify-causal-lm`: _verify_causal_lm.py (227) | loaded-model logits, decode, batch, reset, reload capture / compare | test tool | 227 | NO |
| 50 | `install-reference`, `env`, `check-fixture`: _verify.py cmd_install_reference / cmd_env / cmd_check_fixture | card install, environment block, fixture rebuilt in numpy and hashed | test tool | (in 40) | NO |
| 51 | `conformance export / validate / diff`: _conformance.py (1055) | conformance bundles, SHA-256 manifests, first-divergence diff | test tool | 1055 | NO |
| 52 | `identity`: _identity.py (370) | identity harness against the admitted table | test tool | 370 | NO |

## 4. Door files `bindings/*_door.mojo`, `*_unpack.mojo`, `*_pack.mojo` (1157 files)

No door launches a kernel (0 files with enqueue_function / block_idx / thread_idx). A table of every door file (lines,
non-bindings imports, range loops, arithmetic tokens) is `~/mojolearn-evidence/briefs-20261207/not-in-core-doors.tsv`;
the doors with no core import are Python UNPACK / PACK helpers. AGENTS.md "The order": every door is deleted when the
generated Python adapter serves its family, so a door body is a capability only where core lacks it. Doors with a
body core lacks, from the parity table and today's lane RESULTs:

| # | where | what it does | class | size | core entry |
|---|---|---|---|---|---|
| 53 | bindings/causal_lm_public_door.mojo: `_resident_forward` :1812-1953, `_run_engine` :2068-2215, `_run` / `_run_prepared` :2340-2489, `causal_lm_forward_binding` :2489-2541, `causal_lm_resident_binding` :2724-2836, `causal_lm_generate_resident_binding` :2850-2936, `_read_typed` :3580-3843 | the Python CausalLM's FORWARD and DECODE over its own Python model object (caller-owned Arrays, resident sessions); lm3c RESULT (3): "not switched to the core model record"; the decode PROGRAM is one body with core (transformer/causal_lm_core.mojo calls it) | LOGIC (duplicate route; sequencing) | ~1,100 | transformer/causal_lm_core.mojo (exists); the door is switched or deleted at the Python pass. Lane causal-routes (2026-12-07): the core model now has the door's four routes (resident session program, the engine's kept-plan walk = the per-layer route's calls, placed), chosen by the door's rule once per build (transformer/causal_route_core.mojo `causal_core_route_rule`, which the door's `_resident_forward_ok` / `_read_typed` now call), plus the resident read; the resident session calls (layer call, grouped call, layer open, model open) are one body the door calls with its Arrays' addresses. Still in the door: its UNPACK of Python model / state objects into those calls and its engine admission (`GenerationEngineAdmission` over Python fields), because the core record's weights and state pieces are NN3's owned lists (mamba/nn_block_member.mojo `NNBlockSlot.weights` / `.pieces`), so pointing the door at `CausalCoreModel` without a copy needs that slot to hold borrowed addresses (NN3's file) |
| 54 | bindings/host_archive_native_door.mojo (2666) + host_archive_helpers_door.mojo (126) | HostGBDT / HostForest model-text read (row 36) | LOGIC (format read) | part | none yet |

LIMIT (honest): the 1157 door files were not read function by function; rows 53-54 are those the parity table and the
lane RESULTs name. Any other door body core lacks would show as a parity lack, and the parity table shows none.

## 5. Tools users run

| # | where | what | class | size | note |
|---|---|---|---|---|---|
| 55 | tools/ops/xlang_identity.py | builds and runs each language's runner, hashes outputs, compares languages x devices | test tool | 796 | repo tooling, not in the wheel |
| 56 | tools/ops/custom_model_evidence.py | custom-model evidence runs and compare | test tool | 256 | repo tooling, not in the wheel |

## Counts

- LOGIC: 41 rows, 40 capabilities (section 1: 31, about 1,130 lines of _runtime.py plus template-emitted code;
  section 2: 4, R only; section 3: 4 (HostGBDT.from_file, AnnData, MuData, medimage); section 4: 2 (53 CausalLM
  door forward / decode; 54 is row 36's door, the same capability)).
- layout: 19 rows (L1-L19; the nine positional-form parity rows are one note under section 3).
- test tool: 15 rows (40-52 the old `python -m mojolearn` verify commands, of which 43 and 44 are served by core and
  40 and 42 in part; 55-56 repo tools).
- Logic present in EVERY adapter (each its own copy, so the clearest core gaps): labels mapping (5), output form (7),
  attribute form (8), sentinel (9), dtype / datetime admission (2, 3), y routing (4), digest encoder (10), saved state
  (15: seven formats), construction sequencing (28).

## Proposed move lanes (disjoint file sets; core first, the adapters' deletions last in one lane)

1. **core-labels-out** (rows 4-9, 24, 25): core writes labels (TEXT / fit dtype), answers output rank, attribute
   form, sentinel items, RESULT forms. Files: core/member_labels.mojo, core/member_result.mojo,
   core/member_host_surface.mojo, core/member_partial_classes.mojo, the attribute readers of core/member_state_ops.mojo.
2. **core-params** (rows 11, 12, 16-18, 20, 26, 27, 33, 35): set_params `a__b` / list members / carry-or-replace /
   grid / folds; get_params deep; whole-grid admission; params as named DICTs instead of JSON; param groups; aliases,
   flags and derived params; parsnip conversions as schema aliases. Files: core/member_host_params.mojo,
   core/member_host_door.mojo (grid stage), the family schema JSONs of the touched params.
3. **core-state** (rows 13, 15, 19, 21, 28-31): one state blob for every kind (incl. optimizers / schedules), clone of
   META / grid states, load with an expected class, construction with an array block and fit-on-construct, typed
   state_dict RESULT, block lists, set_state settings. Files: core/member_meta_archive.mojo, core/member_lent.mojo,
   core/member_state_table.mojo's NEW path is WIRE's: the lane writes its WIRING; core/model-file modules.
4. **core-admission** (rows 1-3, 10, 14, 22, 23, 32, 34): rank / dtype / strides / datetime-unit admission in core,
   one method per value kind (tensor vs array, path vs mapping, text vs bytes), device as text, the digest grammar's
   object rule, check of a result object, feature names kept with the state, sparse admission without densify.
   Files: core/input_device.mojo and the admission modules, core/member_host_sparse.mojo, core/runtime_digest_value.mojo,
   core/check_entry.mojo.
5. **core-verify-commands** (rows 40-52 parts marked NO / PART, and leftovers2 3(a)(b)): generation, graph,
   distributed, partitioned, causal-lm, conformance bundle, identity, reference / ledger flows into the core verify.
   Files: core/core_verify.mojo, core/verify_*.mojo, core/model_verify_entry.mojo.
6. **core-formats** (rows 36-39, 54): HostGBDT / HostForest model-text reader, NIfTI / DICOM readers and writers and
   one_hot as core functions, the AnnData / MuData tables' defaults and renames as schema data. Files: new core
   reader modules, gbdt host archive code in core, the anndata / mudata / medimage schema JSONs.
7. **python-pass CausalLM** (row 53): switch the door's forward / decode to transformer/causal_lm_core.mojo or delete
   the door with the generated Python adapter. Files: bindings/causal_lm_*_door.mojo only.
8. **adapters-delete** (after 1-6): the ONE owner of python_capi/mojolearn_capi/_runtime.py, __init__.py,
   tools/ops/adapter_templates/*, julia/go/rust/cpp/R/MATLAB/mojo_api runtimes: deletes each copy as its core entry
   lands (rows 1-35's adapter side), layout rows untouched.
   WIRE (existing) keeps capi/*, core/member_* wiring files and tools/ops/gen_*.py for every lane above.
