# WIRE MOVE CONTRACT: lane wire5-core (Mojo / C) and lane wire5-gen (generators, manifest, adapters)

2026-12-07. The move lanes (core-state, core-admission, core-labels-out, core-params, recipe-core, leftovers2,
leftovers3, fast-refusals 1 and 2, causal-door, parity-classic2, parity-nn2, genfix2) put the adapters' logic in core.
This file names what the C library offers for it, so the generators and the nine adapters call it and delete their
own copies. Interface version **14** (ONE bump for every addition below; still unreleased; `mojolearn_core_abi_version()`
answers 14). One mechanism per capability: where two lanes asked for one thing under two names, the name here wins.

Part A is wire5-core's (C entries, header words, compiled fields and the schema key each comes from). Part B is
wire5-gen's half (each schema key -> generated field / manifest entry; what each adapter now calls).

## A1. New C entries (capi/mojolearn_core.h, capi/mojolearn_core_capi.mojo, capi/mojolearn_api.json "entries")

Every entry answers MOJOLEARN_OK (0) or a refusal code with the words in mojolearn_last_error, as every other entry.

```c
/* lane core-state W-CS1 (NOT_IN_CORE row 28): THE ONE-CALL CONSTRUCTION. As mojolearn_estimator_new_with_handles, then
 * in the same call the construction's ARRAY BLOCK (the C54 block of mojolearn_member_call_named) handed to every method
 * the schema delivers it to (core/member_construct_steps.mojo member_construct_steps: CausalLM's weights ->
 * load_state_dict, an optimizer's params -> bind_params, a dict param's method), then, for a class that fits on its data
 * (member_construct_fit: WaveletPacket(data), BatchFeed(batches)), that fit on x (rows x cols of x_dtype; x NULL with the
 * fit's arrays in the block). Any refusal frees the state; *state 0. */
int64_t mojolearn_estimator_new_with_block(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
    const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
    const int64_t *const *handles, int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
    const int64_t *ranks, const int64_t *const *shapes, const int64_t *array_dtypes, const void *x, int64_t rows,
    int64_t cols, int64_t x_dtype, int64_t *family, int64_t *state);

/* lane core-state W-CS4 (rows 15, 21): THE STATE BLOB of any state made by name, fitted or not (pickle, copy, every
 * language's saved state). Two-call protocol of mojolearn_model_save (buf NULL sizes it; a short buffer refused). */
int64_t mojolearn_state_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length);
/* A state from a blob (borrowed). device MOJOLEARN_DEVICE_DEFAULT: the saved state's own device setting. expected: the
 * class restored into (NULL or "": any); another class or another library build refused in words. */
int64_t mojolearn_state_load(const void *bytes, int64_t length, int64_t device, const char *expected, int64_t *family,
                             int64_t *state);
/* mojolearn_model_load refusing a model file of another class than expected (NULL or "": as mojolearn_model_load). */
int64_t mojolearn_model_load_as(const void *bytes, int64_t length, int64_t device, const char *expected,
                                int64_t *family, int64_t *state);

/* lane core-admission W-ADM1 (row 22): `device` as text. device NULL: None (MOJOLEARN_DEVICE_DEFAULT); is_text 1: its
 * UTF-8 text ('gpu', 'cpu'); is_text 0: the language's repr of a non-text value (always refused). The constructor's
 * words ("device must be None, 'gpu' or 'cpu', got ..."). Any time, any thread. */
int64_t mojolearn_device_word(const char *device, int64_t is_text, int64_t *word);

/* lane core-labels-out W2 (rows 5, 7): THE PRESENTED FORM of an output, asked as mojolearn_member_outputs (same op,
 * flags, rows, features, targets) plus the coming y's dtype word (-1 none; with MOJOLEARN_LAYOUT_Y_MATRIX for a 2-D y)
 * for a fit-output ask. form[8]: rows, cols, dtype, rank (1 .. 3), extent0, extent1, extent2, call form
 * (MOJOLEARN_CALL_FORM_DST / _RESULT). */
int64_t mojolearn_member_output_form(int64_t family, int64_t state, int64_t op, int64_t flags, int64_t rows,
                                     int64_t features, int64_t targets, int64_t y_dtype, int64_t *form);
/* lane core-labels-out W3 (rows 8, 9): THE PRESENTED FORM of a fitted attribute: form[6] = kind (MOJOLEARN_PRESENT_*),
 * rank, extent0, extent1, extent2, dtype. Once per first read after a fit. */
int64_t mojolearn_estimator_attribute_form(const char *estimator, int64_t state, const char *attribute, int64_t *form);

/* lane core-params W4 (rows 17, 20): get_params(deep) KEYS of a state made by name, joined by "\x1f" (the text buffer
 * protocol: buf NULL asks *length), *count their number; deep != 0: name__key of nested estimators and the named members
 * of a list parameter, depth first. Each value: mojolearn_estimator_get_param (which takes name__key). */
int64_t mojolearn_estimator_param_names(int64_t state, int64_t deep, char *buf, int64_t cap, int64_t *length,
                                        int64_t *count);
/* lane core-params W4 (row 33): a state made from another framework's model description: framework "parsnip"
 * (model "logistic_reg", mode "classification", parsnip's main arguments by parsnip's names, set_engine()'s by the
 * estimator's). *family, *state as mojolearn_estimator_new_named. */
int64_t mojolearn_estimator_new_framework(const char *framework, const char *model, const char *mode, int64_t n,
                                          const char *const *keys, const int64_t *kinds, const double *numbers,
                                          const int64_t *integers, const char *const *texts,
                                          const double *const *tuples, const int64_t *const *handles,
                                          int64_t *family, int64_t *state);
/* lane core-params W4 (row 26): the method a call of `method` (its index in the estimator's methods) with these
 * keywords runs: a flag keyword set (GaussianProcessRegressor.predict's return_std, RFE.get_support's indices) selects
 * another method (*chosen); none set: `method`. Two flags, or a flag whose method is not served: refused in words. */
int64_t mojolearn_estimator_method_for(int64_t state, int64_t method, int64_t n, const char *const *keys,
                                       const int64_t *kinds, const double *numbers, const int64_t *integers,
                                       const char *const *texts, const double *const *tuples,
                                       const int64_t *const *handles, int64_t *chosen);
```

Entries whose BEHAVIOUR changes (no signature change):
- `mojolearn_estimator_clone`: a META state and a state with a grid or folds clone too (core `meta_clone`, row 19).
- `mojolearn_estimator_result`: CausalLM's "blocks" (row 29: NN_BLOCK states); every RESULT it mints carries the form
  fields of A3 (row 24).
- `mojolearn_member_fit` and the FIT paths of `mojolearn_member_call_named`: classes MOJOLEARN_CLASSES_GIVEN; y_dtype
  may carry MOJOLEARN_LAYOUT_Y_MATRIX; a waiting set_params (core-params row 16) is applied first.
- `mojolearn_member_call_named`: a method with a "settings" param (SCVI.set_state's init_params) applies it first
  (row 31); a `_tensor` sibling runs when no X and a sibling-only keyword is given (row 14); keyword "Y" is y (alias);
  block keywords' flag / count params filled by the core (row 27); ParamGroup TREE values lifted (row 12); a fit
  output of TEXT labels answered as a RESULT field of labels (row 5); reserved keyword "feature_names_in" (row 32).
- `mojolearn_estimator_set_params`: `a__b` at any depth, list members by name, a whole grid as ONE TREE value (rows 16,
  35); `mojolearn_estimator_get_param` takes `a__b` keys (row 20).
- `mojolearn_function_call`: a "json_text" param takes a TREE / TEXTS / DICT / NUMBERS / INTEGERS / scalar value and
  the core writes its JSON (row 11); every array slot takes a strided descriptor (A2); a function whose schema modes
  lack "fast" in a fast library is refused "NotImplementedError: mojolearn core: <path> has no fast kernel; it runs in
  the identical library (libmojolearn_core_<target>_identical)".
- every entry that takes named values: kind MOJOLEARN_VALUE_TREE (A2).

## A2. Header words (manifest-visible; tools/ops/check_capi_header.py mirrors each against its core constant)

| header word | value | core constant (file) | lane |
|---|---|---|---|
| MOJOLEARN_CORE_ABI_VERSION | 14 | CAPI_ABI_VERSION (capi/capi_abi.mojo) | all |
| MOJOLEARN_CLASSES_GIVEN | -2 | MEMBER_CLASSES_GIVEN (core/member_labels.mojo) | core-labels-out |
| MOJOLEARN_LAYOUT_STRIDED | 2048 | ADMIT_LAYOUT_STRIDED (core/admission_array.mojo) | core-admission |
| MOJOLEARN_LAYOUT_Y_MATRIX | **4096** (the lane wrote 2048: it collides with LAYOUT_STRIDED in y_dtype; renumbered) | MEMBER_Y_MATRIX (core/member_present.mojo) | core-labels-out |
| MOJOLEARN_STRIDED_WORDS | 22 | ADMIT_STRIDED_WORDS | core-admission |
| MOJOLEARN_STRIDED_SWAP | 1 | ADMIT_STRIDED_SWAP | core-admission |
| MOJOLEARN_DTYPE_BOOL / _I16 / _U16 / _U64 / _DATETIME | 16 / 17 / 18 / 19 / 20 | ADMIT_DTYPE_* | core-admission |
| struct mojolearn_strided | data, dtype, rank, unit, flags, count, extents[8], strides[8] (22 words) | core/admission_array.mojo | core-admission |
| MOJOLEARN_VALUE_STRIDED | 64, or-ed into kinds[i] of an INTEGERS / DATETIMES / ARRAY value: tuples[i] is a mojolearn_strided | capi `_c_named` | core-admission |
| MOJOLEARN_SPARSE_DENSIFY | 4 (a mojolearn_sparse flag; last word the limit, 0: 5e7) | SPARSE_DENSIFY (core/sparse_admit.mojo) | core-admission |
| MOJOLEARN_CALL_FORM_DST / _RESULT | 0 / 1 | PRESENT_CALL_DST / _RESULT (core/member_present_entry.mojo) | core-labels-out |
| MOJOLEARN_PRESENT_ARRAY .. _OPTIONAL | 0 ARRAY, 1 SCALAR, 2 TEXTS, 3 BOOL, 4 LIST, 5 NONE, 6 STATE, 7 STATES, 8 OPTIONAL | core/member_present.mojo | core-labels-out |
| MOJOLEARN_RESULT_FORM_VALUE .. _NAMED_STATES | 0 VALUE, 1 FIELDS, 2 STATE, 3 STATES, 4 NAMED_STATES | RESULT_FORM_* (core/member_result.mojo) | core-labels-out |
| MOJOLEARN_NESTING_LIST / _TUPLE | 1 / 2 | RESULT_FORM_LIST / _TUPLE (core/result_store.mojo) | core-state |
| MOJOLEARN_VALUE_TREE | 16 | SCHEMA_VALUE_TREE (core/member_param_tree.mojo) | core-params |
| MOJOLEARN_TREE_LIST / _TUPLE / _DICT / _ARRAY | 20 / 21 / 22 / 23 | TREE_* (core/member_param_tree.mojo) | core-params |
| MOJOLEARN_HAS_CORE_PARAMS | 1 | (none) | core-params |
| MOJOLEARN_NONE_NAN_BITS | 0x7FF800004E4F4E45 (a None inside NUMBERS / a DICT number) | SCHEMA_NONE_NAN_BITS (training/optim_schema.mojo) | leftovers3 W-LO9 |

THE TREE value (kind 16): integers[i] n nodes; handles[i] the address of 2n int64 words (node j: words[2j] = its kind |
(its child count << 8), words[2j+1] an INT's exact value, an ESTIMATOR's handle or an ARRAY node's position in the
call's array block, else 0); tuples[i] n doubles (a FLOAT's or BOOL's value); texts[i] n NUL-ended UTF-8 texts back to
back (a TEXT node's text, "" otherwise). Node kinds: VALUE_INT 0, FLOAT 1, BOOL 2, TEXT 3, NONE 4, ESTIMATOR 8,
TREE_LIST 20, TREE_TUPLE 21, TREE_DICT 22 (child count = ENTRIES, each a key node then its value node), TREE_ARRAY 23.
Pre-order. Borrowed for the call.

## A3. Reserved names (no schema param; the core reads them)

| name | where | meaning | lane |
|---|---|---|---|
| keyword "feature_names_in" (TEXTS) | fit and every later call of mojolearn_member_call_named | the caller's column names: kept at fit; a later call's names reorder X by name (R's rule) | core-admission row 32 |
| attribute "feature_names_in_" | mojolearn_estimator_attribute* | the kept names (TEXT list); none kept: Python's AttributeError words | core-admission row 32 |
| RESULT fields "@form", "@handles", "@names" | every mojolearn_estimator_result RESULT | the RESULT's presented form (A2 RESULT_FORM_*), the handle field, the naming field | core-labels-out row 24 |
| RESULT fields "@nesting", "@nesting_forms", "@nesting_counts" | state_dict / state / optimizer_state_dict RESULTs | the nesting of the fields (paths TEXT, forms int64 NESTING_*, counts int64). **Renamed from "nesting" / "nesting_forms" / "nesting_counts"** (core-state): every core form field starts with '@', so RESULT_FORM_FIELDS ("every field not starting with '@'") never shows them as keys (core-state's open doubt) | core-state rows 13, 30 |
| RESULT field "blocks" + "family" | estimator_result(CausalLM, "blocks") | the NN_BLOCK states | core-state row 29 |
| check param `result_class` (TEXT) | function check | a result object's class: nothing compared, the report says why | core-admission row 23 |

## A4. Compiled fields and the schema key each comes from (the generators write them)

Default = the value when the generator writes nothing. "exists" = the field is in core at d0db51b5f2; "NEW" = added by
wire5-core in this pass.

| compiled field (core/member_schema_types.mojo unless named) | type, default | schema key -> generated line | state |
|---|---|---|---|
| SchemaEstimator.construct_fit | Int, -1 | estimator "construct_input" -> `eN.construct_fit = <index of the estimator's fit method>` | exists |
| SchemaEstimator.drops_values | Bool, True | no param with "keep": false -> `eN.drops_values = False` | exists |
| SchemaEstimator.tree_params | Bool, **True** | no param of the estimator AND none of any of its methods with "json_text" or "python_dict_lift", and no param that reads param_grid -> `eN.tree_params = False` (the CARE flag: a construction / set_params of such an estimator skips the json / grid / group passes, its record build skips the methods' dict_lift scan). A FUNCTION's params need no line: `function_plan_make` sets it once per plan from the params' json_text. | NEW |
| SchemaMethod.settings_param | Int, -1 | method param "settings": true -> `mK.settings_param = <its index in the method's params>` | exists |
| SchemaMethod.shape_form | Int, 0 | output shape / rank3 -> `mK.shape_form = <1 "[n]", 2 "[n,k]", 3 "[n,t]", 4 rank-3>` | exists |
| SchemaMethod.out_roles | List[Int] | outputs[k].role -> `mK.out_roles.append(<0, 1 class_codes, 2 cluster_labels>)` | exists |
| SchemaMethod.names_ignores_input | Bool, False | names "ignores_input": true -> `mK.names_ignores_input = True` | exists |
| SchemaAttribute.has_none_sentinel / none_sentinel | Bool False / Int -1 | attribute "none_sentinel": k -> `aK.has_none_sentinel = True`, `aK.none_sentinel = k` | exists |
| SchemaParam.json_text | Bool, False | param "json_text": true -> `pJ.json_text = True` (estimator AND function params) | NEW |
| SchemaParam.dict_lift | String, "" | param "python_dict_lift": "<Class>" -> `pJ.dict_lift = String("<Class>")` | NEW |
| SchemaMethod.flag_names / flag_methods / flag_exclusive | List[String] / List[Int] / String "" | "python_flags": each flag -> `mK.flag_names.append("<flag>")`, `mK.flag_methods.append(<index in e.methods of its method, -1 none>)`; "exclusive" -> `mK.flag_exclusive = String("<text>")` | NEW |
| SchemaMethod.alias_names / alias_targets | List[String] | "python_input_alias" {alias: target} -> `mK.alias_names.append("<alias>")`, `mK.alias_targets.append("<target>")` (target must be "y") | NEW |
| SchemaMethod.block_items / block_flags / block_counts | List[String] | "python_block_keywords" [{name, flag, count}] -> one append each (`""` for an absent flag / count) | NEW |
| MemberSchemaRecord.pending / pending_text (core/member_schema_state.mojo) | Int 0 / String | runtime only (a waiting set_params) | NEW |
| MemberSchemaRecord.feature_names (core/member_schema_state.mojo) | List[String] | runtime only (row 32) | NEW |
| VerifyLane.peer / peer_method / skip_fields / file_names / file_texts / state_fields / after; VerifyMake.on_function (core/verify_types.mojo) | | W-LO10 keys "peer", "skip_fields", "files", "state_fields", "after", make "function"; "before_make" REMOVED | exists |

## A5. One mechanism each (decisions)

- The layout bits of a dtype word: COLUMN_MAJOR 256, SPARSE 1024, STRIDED 2048, Y_MATRIX 4096. Y_MATRIX applies to a
  DENSE y only (a strided y carries its rank in the descriptor).
- A bool array: MOJOLEARN_DTYPE_BOOL 16 (core-admission W-ADM4) is THE form; the digest's `B<k>;` marker (W-LO1) stays
  parsed for older adapters but no adapter writes it: every array leaf is `a<k>;`, a bool one lent with dtype 16.
- Every adapter conversion of an array (dtype, strides, byte order, Fortran order, datetime unit) is the strided
  descriptor; MOJOLEARN_VALUE_LENT keeps its meaning for dense float64 construction arrays.
- The state blob (`mojolearn_state_save` / `_load`) is THE saved-state form of every language (pickle, saveRDS,
  serialize, MATLAB save, Julia SavedState, Go / Rust / C++ saved states); the model file (`mojolearn_model_save` /
  `_load_as`) stays the cross-language fitted-model file.
- Constructions: `mojolearn_estimator_new_with_block` replaces the adapters' new + deliver + fit sequences. ParamGroup
  lifting (core-params row 12) reads its TREE_ARRAY nodes from the SAME array block: a construction that hands arrays
  calls new_with_block; new_named / new_with_handles keep working for constructions without arrays.
- JSON text of a value: ONE writer (core/member_param_tree.mojo `tree_json_text`) for estimator params, set_params and
  function params alike, keyed by SchemaParam.json_text (no separate function field).
- verify --recipe: the function `verify_recipe` (route row core/function_rows_recipe.mojo); no C entry of its own.
- A value None inside NUMBERS / a DICT number: the NONE NaN (MOJOLEARN_NONE_NAN_BITS), never a plain NaN.

## A6. Checked against origin/lane/wire5-gen 5799a1eaeb (wire5-core, end of pass)

Agree: every compiled field name of A4 the generator writes (json_text, dict_lift, flag_* / alias_* / block_*,
settings_param, construct_fit, drops_values, shape_form, out_roles, has_none_sentinel / none_sentinel, tree_params).
OWED by wire5-gen:
- `tree_params_of(e["params"])` (gen_member_schema.py ~4605) must also read every METHOD's params (Session
  .param_group_optimizer and Sequential.compile take a "python_dict_lift" method param): else the core skips their
  call form and no ParamGroup is lifted.
- schema / conformance JSON, no Mojo change needed: fast-refusals WIRING (2) (parallel_classical.bootstrap's
  numeric_mode='fast' case identical-library only); core-admission W-ADM5 (check.json `result_class`, TEXT lent at
  address 3 / int 6, int 10 = 1 when given: core/check_entry.mojo CHECK_FORM_RESULT_OBJECT reads them).
- mojo_api Member.fit / partial_fit / free: core-params W5 / W6 (`member_host_apply_pending`, `member_host_pending_drop`)
  where the Mojo API does not go through core/member_state_ops.mojo.
- leftovers3 W-LO13 "delivered_forms": the adapter's NEW + delivering call is now ONE mojolearn_estimator_new_with_block.

## B. wire5-gen's half

(lane wire5-gen, branch lane/wire5-gen; checked against A1-A6 of 58562bc860: they agree. Nothing run.)

### B1. Schema key -> generated table line (tools/ops/gen_member_schema.py; gen_function_schema.py for functions)

| schema key | generated line (A4 field) | where |
|---|---|---|
| method "output" shape / X rank 3 | `mK.shape_form = 1..4` (0 none: nothing) | `output_shape_form`, `method_pass3_lines` |
| outputs[k].role | `mK.out_roles.append(0 / 1 / 2)` | `method_pass3_lines` |
| method param "settings": true | `mK.settings_param = j` | `method_pass3_lines` |
| "python_flags" / "python_input_alias" (target "y" only, else SchemaError) / "python_block_keywords" | `mK.flag_names` / `flag_methods` / `flag_exclusive`, `alias_names` / `alias_targets`, `block_items` / `block_flags` / `block_counts` | `core_params_method_lines` |
| attribute "none_sentinel" | `aK.has_none_sentinel = True`, `aK.none_sentinel = k` | `estimator_lines` |
| estimator "construct_input" | `e.construct_fit = <first FIT method's index>` (no FIT: nothing) | `estimator_lines` |
| no param "keep": false | `e.drops_values = False` | `estimator_lines` |
| no estimator OR METHOD param with "json_text" / "python_dict_lift" / type param_grid (A6 owed item 1: method params counted) | `e.tree_params = False` (estimators; and every function's params estimator) | `estimator_lines`, gen_function_schema `params_lines` |
| param "json_text" (estimator, method and function params) | `pJ.json_text = True` | `mojo_param` |
| param "python_dict_lift" | `pJ.dict_lift = String("<Class>")` | `mojo_param` |
| conformance_verify "peer" / "skip_fields" / "files"; function verify "files" / "state_fields" / "after", make "construct_of" | VerifyLane.peer + peer_method / skip_fields / file_names + file_texts / state_fields / after (gen_verify_table.py) | W-LO10; "before_make" REMOVED from both generators |
| "$name" verify call | its class is the maker's state output "kind_name" (checked against that class) | `_verify_calls` |

Keys accepted (manifest only): param "settings", "delivered_forms", "dict_arrays", "ints_exact"; method "c_only"; attribute
"dict_types_of"; array "dict_of". check.json gains param `result_class` (c_only, TEXT at address 3 / length int 6:
A6 owed item 2; the int 10 = 1 flag: core/check_entry.mojo reads it when the text is given; if the core reads ints[10]
only, a pack word for it is OWED, see wire5-gen RESULT). The bootstrap numeric_mode='fast' case is column
"gpu_identical" (CASE_COLUMNS code 2: every case runner skips it on a fast library: capi smoke runner OWED to wire5-core).

### B2. Manifest (capi/mojolearn_api.json)

- `"core_words"`: every A2 word (CLASSES_GIVEN, LAYOUT_Y_MATRIX 4096, LAYOUT_STRIDED, STRIDED_*, DTYPE_F16 / BOOL / I16 /
  U16 / U64 / DATETIME, SPARSE_DENSIFY, VALUE_STRIDED, VALUE_TREE, TREE_*, CALL_FORM_*, PRESENT_*, RESULT_FORM_*,
  NESTING_*, NONE_NAN_BITS), each the HEADER's value when capi/mojolearn_core.h defines it (`manifest_core_words`).
- `"value_kinds"` gains "tree": 16; `"value_flags"` gains "strided": 64 (check_capi_header's both-ways rule).
- `"framework_adapters"`: core/schema/adapters/*.json verbatim by "adapter" (core-formats W4).
- params carry "delivered_forms", "dict_arrays", "adapter_filled", "settings", "ints_exact" (functions); methods "c_only";
  arrays "dict_of"; attributes "dict_types_of".
- tools/ops/check_capi_header.py: MOVE_DEFINES pins version 14 and A2's numbers; mirrors ADMIT_* / PRESENT_* /
  RESULT_FORM_* / TREE_* / RESULT_FORM_LIST/_TUPLE (nesting) / CAPI_VALUE_STRIDED; the ten new entries REQUIRED.

### B3. What each adapter calls now

| row | Python | Julia | Go | Rust | C++ | R | MATLAB | Mojo API |
|---|---|---|---|---|---|---|---|---|
| 15 state blob | state_save / state_load (pickle) | yes | yes | yes | yes | yes | yes | yes (core direct) |
| 21 load_as | yes | yes | yes | yes | yes | yes | yes | - |
| 1-3 strided | yes | no | no | no | no | no | no | - |
| 4-9 y as given, output_form, attribute_form, RESULT form | yes | no | no | no | no | no | no | no |
| 10 digest `r` node, bool as dtype 16 | yes | no | no | no | no | no | no | - |
| 11, 18 TREE (json_text, grid) | yes | no | no | no | no | no | no | - |
| 16, 17, 20 set_params one call, param_names | yes | - | - | - | - | - | - | W5/W6 pending |
| 19 clone | yes | - | - | - | - | - | - | - |
| 22 device_word | yes | no | no | no | no | no | no | - |
| 26 method_for, alias | yes | - | - | - | - | - | - | - |
| 28 new_with_block | yes | no | no | no | no | no | no | - |
"no" = owed (wire5-gen RESULT lists them); "-" = the language never had the logic.
