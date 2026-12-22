# WIRE WAVE 1: the contract between lane wire-core (Mojo / C) and lane wire-gen (generators, templates, tools)

2026-12-07. Wave 1 of "everything behind the C interface" (sixteen lanes: mlpseq misc-b p1c sparse p1a nn2b lm1
misc-a lm2 nn1 lm3 nn3 p1b lack-a lack-b causal). One mechanism per need, never one per lane. Interface version
**13** (ONE bump for every addition below; `mojolearn_core_abi_version()` answers 13).

Part A is wire-core's (the compiled names the generated tables write and the C forms the templates call). Part B is
wire-gen's half (each new schema key -> the field or manifest entry it becomes); wire-gen writes it on its branch.
Where a lane's schema file spells a thing differently from this text, wire-gen changes the schema file to this text.

## A1. Family numbers (core/member_families.mojo, capi/mojolearn_core.h, gen_member_schema.py family map)

| number | name (`MEMBER_FAMILY_*` / `MOJOLEARN_FAMILY_*`) | schema "family" | lane | state |
|---|---|---|---|---|
| 54 | CAUSAL | "CAUSAL" | causal | existed; the lane's code and schema use it (its RESULT's "76" was a slip: nothing in its files says 76) |
| 56 | EXPLAIN | "EXPLAIN" | misc-a (ImportedTreeModel kind 3) | existed |
| 62 | NN_SESSION | "NN_SESSION" | nn1 | new |
| 63 | NN_SEQUENTIAL | "NN_SEQUENTIAL" | nn2a (wave 2) | reserved constant, no route yet |
| 64 | NN_LAYER | "NN_LAYER" | nn2a (wave 2) | reserved constant, no route yet |
| 65 | NN_BLOCK | "NN_BLOCK" | nn3 | new |
| 66 | NN_OPTIM | "NN_OPTIM" | nn2b2 (wave 2) | reserved constant, no route yet |
| 67 | NN_SCHEDULE | "NN_SCHEDULE" | nn2b | new |
| 68 | NN_GENERATOR | "NN_GENERATOR" | nn2b | new |
| 69 | NN_SCVI | "NN_SCVI" | nn2a (wave 2) | reserved constant, no route yet |
| 70 | LM_TOKENIZER | "LM_TOKENIZER" | lm1 | new |
| 71 | LM_BYTE | "LM_BYTE" | lm2 | new |
| 72 | LM_CAUSAL | "LM_CAUSAL" | lm3 | new |
| 76 | PARALLEL | "PARALLEL" | p1b | new |
| 77 | CROSS_VENDOR | "CROSS_VENDOR" | p1c | new |

`MEMBER_FAMILY_COUNT` / `MOJOLEARN_FAMILY_COUNT` = **78**. 73-75 are BIOMED, SIGNAL_SPATIAL, COVARIANCE (unchanged).
The reserved numbers get their constant and name now (so the generator's map and the header agree), and their route
row when their lane lands. The next free number is 78.

## A2. MemberCall: the appended words (core/member_abi.mojo; layout word unchanged, every word 0 in `__init__`,
`out_state_kind` -1). ONE set of names (nn1's); nn3's `_array_at` and p1c's array table read these now.

| word | type | meaning |
|---|---|---|
| `values` | Int | address of the reader's FINALS (`List[SchemaValue]` elements, the method's params in schema order) |
| `value_count` | Int | their count |
| `arrays` | Int | address of the array pointers (`const void *const *`), in the method's declared order (C54) |
| `array_count` | Int | their count (a variadic list's arrays last) |
| `array_ranks` | Int | address of `int64_t[array_count]` |
| `array_shapes` | Int | address of `const int64_t *[array_count]` (row-major extents) |
| `array_dtypes` | Int | address of `int64_t[array_count]` (MEMBER dtype, `| MEMBER_LAYOUT_COLUMN_MAJOR 256`, `| ARRAY_INOUT 512`) |
| `array_keys` | Int | address of the caller's names (`const char *const *`) for a method whose arrays are `"named": true` with no declared names (state_dict-like); 0 otherwise |
| `dsts` | Int | address of the caller's output pointers (`void *const *`) |
| `dst_count` | Int | their count |
| `dst_ranks` | Int | address of `int64_t[dst_count]` |
| `dst_shapes` | Int | address of `const int64_t *[dst_count]` |
| `dst_dtypes` | Int | address of `int64_t[dst_count]` |
| `result_sink` | Int | address of the caller's `List[ResultArray]` (a member appends RESULT fields: core/member_result.mojo) |
| `out_state` | Int | written by a member: the MEMBER handle of a new state it made (a "state" output); 0 none |
| `out_state_kind` | Int | written by a member: that state's kind (its schema estimator's `kind`); -1 none |

Flag `MEMBER_VALUES_GIVEN` (core/member_abi.mojo, a `call.flags` bit beside MEMBER_FAMILY_QUERY): the call carries
`values` (an admit method, C59). A member that reads none of these words ignores them.

## A3. The C forms of `mojolearn_member_call_named` (signature unchanged since ABI 9; its semantics widen)

1. **ARRAY BLOCK** (`n_arrays`, `array_keys`, `arrays`, `ranks`, `shapes`, `array_dtypes`): accepted for
   (a) a method whose schema declares `"arrays"` (C54): `array_keys` NULL = the declared order (no copy: the caller's
   words are passed through); keys given = matched by name into the declared order (a variadic list's key repeats),
   an unknown name refused in the method's `unknown_text` (or "TypeError: {estimator}.<method>() got an unexpected
   array '<name>'"); `"named": true` with no declared names: passed through with `call.array_keys`;
   (b) op FIT (fit_output 0, or a fit method with a RESULT): the fit's KEYWORD ARRAYS by name (GradientBoosting's
   `eval_set` (repeated key, one entry per tuple item), `group_id`, `pairs`, `pairs_weight`, `subgroup_id`), into
   core/member_fit_arrays.mojo `member_fit_arrays`; a fit method that declares `"arrays"` (C54: BatchFeed's
   `batches`) gets them in `call.arrays` instead;
   (c) a SPARSE keyword array (sparse W.5: UMAP `fit(graph=)`, AgglomerativeClustering `connectivity=`): an array of
   a C54 list whose `dtypes` include "SPARSE" takes an entry whose dtype word has the existing
   `MOJOLEARN_LAYOUT_SPARSE` (1024): `arrays[i]` is then a `mojolearn_sparse` descriptor (rank 2, shape [rows,
   cols]); it reaches the member in `call.arrays` with its dtype word as given, and the member admits it with
   core/member_csr_input.mojo `member_csr_admit` (CSR / CSC / COO, the core's one sparse admission). One mechanism
   with (a): a sparse keyword array is a C54 array. Any other array block is refused in words.
   `MOJOLEARN_ARRAY_INOUT 512`: written in place; must be float32 row-major (refused in words otherwise).
2. **DST BLOCK** (`n_dst`, `dsts`, `dst_ranks`, `dst_shapes`, `dst_dtypes`): an admit method (C59) takes up to its
   declared output count, each of rank 0-8, passed raw in `call.dsts` ...; every other method keeps outputs 0-1 of
   rank 0-2, plus **rank 3** for output 0 (`[n, t, f]`: written as n x (t*f) row-major; misc-a's rank-3
   predict_interval / shap_values, nn3's block forward).
3. **VALUE KINDS** (`kinds[i]`): `MOJOLEARN_VALUE_TENSORS 10` is now taken: `integers[i]` the count n, `handles[i]`
   n int64 tensor ids; decoded into the core's NUMBERS (cols 0, `exact` the ids). NEW `MOJOLEARN_VALUE_BYTES 15`: a
   list of byte strings that may hold NUL bytes (lm1's `from_token_bytes`, `TrainedBpeVocabulary(tokens=)`):
   `integers[i]` the item count n, `texts[i]` the items' bytes back to back, `handles[i]` the address of n int64
   lengths; decoded into the core's `SCHEMA_VALUE_BYTES 15` (`texts` the items, each String holding the raw bytes;
   `exact` their lengths; `integer` n). Read only by a param with `takes_bytes`; any other param refuses it in its
   TEXT kind words.
4. **ADMIT METHODS** (C59, `SchemaMethod.admit`): the reader checks the values at the call stage and hands the
   FINALS (`call.values`), the array block (A3.1a) and the dst block (A3.2) to the member with
   `call.flags = MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN`, `call.block` = the query, `call.result_sink` = the
   call's RESULT list; no X cast, no admission, no option packing. `*value` = `call.value`. Pending methods
   (c_pending) are refused first, as for every method.
5. **STATE OUTPUTS** (C55 kind "state"; ONE mint, core/member_state_ops.mojo `member_state_output_mint`): after the
   call the core takes (kind, member handle) from `call.out_state_kind` / `call.out_state` (admit methods, functions'
   entries) or, for a method whose state output names an export `block` (`SchemaMethod.out_blocks[k]`), from that
   block's two int64 words [kind, member handle]; mints a state of the same family (the calling state's route,
   resolved once there; LM_TOKENIZER's members adopt through `tokenizer/corpus_entry.mojo tok_state_mint`); then
   HOLDS (`"holds"`): "self" = the calling state, a param name = that estimator param's state: `member_state_hold`
   once at the mint, `member_state_unhold` once at the new state's free (the table entry keeps the held handles,
   deferred free of a held state: C_LIBRARY_NN_SURFACE.md 3.3). The output is written as TWO int64 words (family,
   C handle) into dst k when given, else a RESULT field `<name>` (I64 [2]). A function's "state" output: the same
   mint, from the entry's `out_state` / `out_state_kind` words of `FunctionRun` (A5).
6. **SPARSE RESULT OUTPUT**: a method whose manifest "sparse" has `"output": "csr"` (HighlyVariableGenes.transform of
   a sparse X) answers its result as RESULT fields `data`, `indices`, `indptr` (int64) and `shape` (int64 [2]);
   `mojolearn_result_get` reads them as any RESULT field. No new export.

## A4. The schema table's compiled names (core/member_schema_types.mojo; the generator writes them as
`mK.<field> = ...` / `pK.<field> = ...` lines after the constructors, as today's `sparse_rule` lines)

SchemaParam:
- `reads = SCHEMA_TENSOR` (22): "type": "tensor" (C52); packs nothing, the value stays in the finals. `tensor_list`
  (Bool: "list": true), `tensor_scalar_list` (Bool: "scalar_as_list": "all"). The kinds a tensor param accepts are
  its `kind_texts` ("" = accepted), which GEN derives from "what" (INT accepted; NUMBERS accepted only with list;
  BOOL refused "TypeError: {what} must be an integer").
- `est_fitted` (Int): SCHEMA_FITTED_CLONE 0 (default), SCHEMA_FITTED_PREFIT 1 (today's `est_prefit` stays and is set
  with it), SCHEMA_FITTED_BORROW 2, SCHEMA_FITTED_KEEP 3 (C53).
- `path` (Int): SCHEMA_PATH_NONE 0, SCHEMA_PATH_READ 1, SCHEMA_PATH_WRITE 2, SCHEMA_PATH_DIR 3 (C58); the reader
  refuses an empty text "ValueError: <name> must be a non-empty path".
- `takes_bytes` (Bool): the param reads a BYTES value (A3.3).
- `state_word` (Int, -1 none): nn3's `"pack": {"state_words": k}`: words k..k+4 = [1 given / 0 None, the nested
  state's MEMBER state word low32, high32, its C handle low32, high32] (the reader packs them from the handle).

SchemaArray (NEW struct; `SchemaArray(name, role, dtypes, rank_lo, rank_hi, optional, variadic)` then fields
`same_count_as` (index, -1), `shape_rule` (0 none, 1 rows_of, 2 like), `shape_of` (index, -1)): role
SCHEMA_ARRAY_INPUT 0 / _OUTPUT 1 / _INOUT 2; `dtypes` a bit mask of (1 << MEMBER dtype code) (BOOL = U8's bit).

SchemaMethod:
- `admit` (Bool, C59).
- `arrays` (List[SchemaArray], appended by `mK.arrays.append(SchemaArray(...))`), `arrays_named` (Bool),
  `arrays_unknown_text` (String).
- `out_kinds` (List[Int], one per output, aligned with `out_names`): SCHEMA_OUT_DST 0 (today's outputs: dst or
  RESULT as `out_blocks` says), SCHEMA_OUT_TENSOR 1, _TENSORS 2, _STATE 3, _DATA 4, _SCALAR 5, _INT 6, _SELF 7,
  _NONE 8. A method with no `out_kinds` line keeps today's meaning everywhere.
- `out_state_index` (List[Int]): the schema estimator index a STATE output makes (-1 otherwise; GEN resolves
  "estimator" / "kind_name" + "family" to it).
- `out_holds` (List[Int]): bit 1 "self"; `out_hold_params` (List[String]): the estimator params whose states the new
  state holds, joined by "," ("" none).
- `out_when` (List[Int]): a cond index (-1 always written).
- `out_ranks` (existing) takes 3 for a rank-3 output; -3 "any rank" (a data output whose rank the member decides).

SchemaEstimator:
- `constructs` (Int, -1): C56, the estimator a named constructor makes.
- `admit` (String): C59's function text (documentation only; the core dispatches by family).

## A5. Functions (core/function_call.mojo, core/function_route.mojo)

- An ESTIMATOR param of a function may take a TEXT value where its `kind_texts[3]` (TEXT) is "" (lm1 G7; a TEXTS value
  is decoded into the core's TEXT kind, so the same kind text admits it): GEN lists the param in the function's
  "texts" (address a, length {"int": k}); a pair of texts (encoder.json, vocab.bpe) is lent as item 0 at (a, k) and
  item 1 at (a + 1, k + 1): the entry's layout reserves both.
- A function's "state" output (nn2b import_model / onnx.read, lm1 prepare / tokenizer_for, causal's p_model): the
  ENTRY mints the state itself (core/member_state_ops.mojo `member_state_output_mint`, the one mint; lm1's
  `tok_state_mint` is its LM_TOKENIZER body) and answers its C HANDLE as the output's value (a scalar I64 output with
  "result": true, lm1's and causal's form). No new function word. The manifest marks such an output
  `"state": {"family": F}` so a template wraps the handle as an estimator object of that family.
- `"inplace": true` on a list param whose items are float32 (nn2b W7): the entry writes the caller's items; the C
  form is unchanged (the header documents the items as written).

## A6. The core verify (core/verify_types.mojo, core/core_verify.mojo; written by gen_verify_table.py)

- `VerifyMake.fit` (Bool): the make is FITTED on the lane's fixture before it is handed over (p1b V1, p1a W3).
- A FUNCTION lane reads `makes` and `refs` as an estimator lane does (misc-a W-VERIFY-1, p1a W3): the makes are made
  (and fitted when `fit`), handed to the function's params by handle, and freed after; `digest_make` (Int, -1): the
  lane's digest is make k's member digest after the call (a function that fits a state in place), else the call's
  outputs.
- `VerifyLane.calls` (List[VerifyCall]): THE MULTI-CALL FORM (nn1 W9; nn3's `arrays` / `call_make` / `refs_call` /
  `then_digest` are written in it by GEN). `VerifyCall(method)` with fields `on` (-1 the lane's state, k >= 0 the
  state output kept by call k, -2 - j make j), `keys` / `values` (values; an INT value whose key is listed in
  `slot_keys` is replaced by the tensor id / state handle call `slot_refs[i]` produced), `arrays` (List[VerifyArray];
  an array whose dtype is VERIFY_FILL_RAMP (-7) is filled by nn3's rule over its shape: element k of array j =
  ((k * 37 + j * 11) % 17 - 8) / 256, +1 for array 0), `digest` (Bool: this call's outputs, or the state it made,
  are the lane's digest; the last call with digest wins). A call's outputs (tensor id, state handle) are kept by
  index for later calls.
- FIXTURES (reconciled by wire-gen2 with A9 / B5.6: 10-12 are symbols / intervals / batches): `text` = 14 (lm1 G8:
  X = U8 1 x 44, the two documents back to back; y = I64 [22, 22]); `sequence_d8` = 15 (B 2, L 6, d_model 8, ramp X
  as rank 3); `sequence_d32` = 16 (B 1, L 5, d_model 32); the core reads none of these numbers (A9). A lane whose call's output is
  a STATE digests the minted state's `member_digest_hex` and frees it. `VerifyFixture` gains `bytes` (List[UInt8]),
  `lengths` (List[Int64]) and `steps` (Int, the L of a rank-3 X): the generated `verify_fixture` sets them after the
  constructor (`fx.bytes = ...`).
- THE C FUNCTION SMOKE (capi/tests/function_smoke.c, lane P1a W3 / W4): `mojolearn_function_case` gains a trailing
  `int64_t gpu` (1: a case of capi/tests/function_gpu_cases_<lane>.json, skipped on the CPU library); the estimator
  cases of capi/tests/function_estimator_cases_<lane>.json are emitted as `MOJOLEARN_FUNCTION_ESTIMATOR_CASES[]` /
  `MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT` in the field order of `mojolearn_function_estimator_case` (function,
  fixture, gpu, estimator, n_construct, construct_keys / _kinds / _numbers / _integers / _texts, fit_x, fit_rows,
  fit_cols, fit_x_dtype, fit_y, fit_y_rows, fit_y_cols, fit_y_dtype, fit_classes, n_values, keys, kinds, numbers,
  integers, texts, n_arrays, array_keys, arrays, ranks, shapes, dtypes, same_fit, same_op, same_flags, same_x,
  same_rows, same_cols, same_x_dtype, same_y, same_y_rows, same_y_cols, same_y_dtype, field, same_field).

## A9. Agreement with B (wire-core, after reading wire-gen's half at 153fd611d5)

Taken as B writes them (core side done on lane/wire-core): B5.1 `SCHEMA_NAMED_ARRAYS = 23` + `SchemaParam.delivered_by`
(the reader packs nothing for it); B5.2 `SchemaParam.est_family` / `est_kinds` (the reader refuses another family or
class in the param's ESTIMATOR kind text, else "TypeError: {estimator}: <param> must be a <class> (got a <class>)");
B5.3 `SchemaAttribute.ragged_block`; B5.4 `SCHEMA_SPARSE_OUTPUT_CSR = 2`; B5.5 `out_when` a method keyword index (the
core skips a state output the member did not make, so it reads no `out_when` today); B5.6 fixtures text 14,
sequence_d8 15, sequence_d32 16 (the core verify reads `VerifyFixture.bytes` / `lengths` / `steps`, never a number);
B5.7 `names_rule` gone (A8); B6 `FUNCTION_OUTPUT_STATE = 3` with `FunctionOutputSpec.state_family` / `state_kind`
(the spec stores it as an entry-minted DATA field, `is_state`), `FunctionTextSpec.pair`, `mojolearn_function_case`'s
last field `column`, and `mojolearn_function_estimator_case` in B6's order (capi/tests/function_smoke.c defines it before
the include; the n_same_* blocks named same_array_keys / same_arrays / same_rows / same_cols / same_dtypes and
same_keyword_keys / _kinds / _numbers / _integers / _texts / _tuples). A5's "result word" form is replaced by B6's
RESULT field [family, handle].

## A10. Wave 2 (lane wire-core2, 2026-12-07; ABI stays 13): what core now defines, and what GEN must write

Core side DONE (Mojo / C, lane/wire-core): B7 taken as written (`VerifyCall.on` -1 the lane's state / k make k,
`refs`, `ref_keys`, `ref_calls`; `VerifyMake.fit_arrays`, `fill_method`, `fill_rule` (1 = VERIFY_FILL_NN3_RAMP),
`fill_keys`, `fill_values`, `on_make`, `on_method`; `VerifyLane.digest_call`, `calls_first`, `ref_keys`, `ref_calls`,
`fill_*`; A6's `slot_keys` / `slot_refs` and the `-2 - j` make spelling are GONE); `SchemaMethod.out_absent_when_empty`
(bit mask); `SchemaParam.handle_option` (pack "word_bits_option"); `SchemaAttribute.state_blocks` /
`none_negative`; `MemberSchemaRecord.fit_epoch`; families 63 / 64 (by kind, NEW word 0) / 69 routed, 66 reserved;
DICT text values (header text beside MOJOLEARN_VALUE_DICT).

GEN must (lane wire-gen2):
1. THE FILL'S SHAPES: write each C54 array's schema "shape" as `mK.arrays[j].shape.append(String("<extent>"))`
   (SchemaArray.shape, new). The core evaluates an extent as a sum of products of integers and the fill's words, so a
   conformance_verify "arrays" fill's "words" must name EVERY symbol its method's shapes use (nn_blocks.json's
   Mamba1Block load_state_dict uses d_model, d_inner, dt_rank: words {"d_model": 8} alone is refused at verify time
   with "the fill gives no word 'd_inner'"). Either the schema verify entries list the derived words, or GEN writes
   the evaluated shapes into the fill (then core reads them as given): say which in B.
2. core/schema/nn_session.json's BatchSource hook is now `autograd/batch_source_schema.mojo batch_source_new_hook` (a
   leaf: the schema table imported autograd/session_member.mojo, which imports the table: a module cycle).
3. The Mojo API (mojo_api/member.mojo) constructs PARALLEL (76) and NN_SCVI (69) only after
   `member_state_publish_late(family)` (core/member_state_ops.mojo): their member entries are late-bound
   (core/member_late_entry.mojo) to break two module cycles through the resolver.
4. A param marked "keep": false that takes an ARRAY (the byte LM's `parameters`): the adapters pass it as
   MOJOLEARN_VALUE_LENT (the record keeps the view; a copied value is dropped from the record and set_params / clone
   rebuild without it).
5. function_smoke refuses an estimator case with compare 1 and no listed outputs: list every output by name.

## A8. One feature-names rule (FOLLOWUPS "DUPLICATE MECHANISM")

`SchemaMethod.names_kind` is THE rule (lane lack-b's field and numbers); lane lack-a's `names_rule` field is GONE.
GEN writes `mK.names_kind = <n>` for every non-prefixed rule: one_to_one 0, prefixed 1 (default, no line), masked 2
(RFE and the selectors: one body), onehot 3, polynomial 4, spline 5, kbins 6, keep_indicator 7, target 8, voting 9
(SCHEMA_NAMES_VOTING), trees_embedding 11 (SCHEMA_NAMES_TREES_EMBEDDING), knn_imputer 12, additive_chi2 13; and
(wire-gen2, lack-a2's two rules folded in) stacking 10 (SCHEMA_NAMES_STACKING) and keep_indicator 7 for
IterativeImputer too (no attribute needed for these two). OWED IN CORE (wire-core): core/member_names.mojo still tests
`m.names_rule == SCHEMA_NAMES_STACKING / _KEEP_INDICATOR`, which GEN no longer writes: dispatch kind 10 to
`_stacking_names` (exclude 10 from the `member_names_by_rule` branch) and kind 7 to ONE keep-then-indicators body whose
two index blocks are the PREP member's (EXTRA, ANCHOR) or the IterativeImputer owner's (FAMILY+14, +16) by the state's
family; then the `names_rule` field and its four constants go.

## A7. Header (capi/mojolearn_core.h)

`MOJOLEARN_CORE_ABI_VERSION 13`; the family defines of A1 and `MOJOLEARN_FAMILY_COUNT 78`; `MOJOLEARN_VALUE_BYTES 15`;
the version note "13 (2026-12-07, wave 1 wiring)" listing A2-A6. Items for `tools/ops/check_capi_header.py`
(wire-gen): ABI 13, FAMILY_COUNT 78, the thirteen family defines of A1 (62-72 incl. the reserved ones, 76, 77),
VALUE_BYTES 15. (A sparse array entry uses the existing MOJOLEARN_LAYOUT_SPARSE 1024: no new flag.) In a C54
"dtypes" list GEN takes "SPARSE" as the bit (1 << 16) of `SchemaArray.dtypes`.

## B. wire-gen's half

(lane wire-gen, on lane/wire-gen: each new schema key -> the field of A4 / the manifest entry it becomes. The
generator writes A's names; where B needs a field A does not list, it says so under B5.)

### B0. One spelling where two lanes wrote two (schema files changed by wire-gen)

| thing | kept | renamed / folded (files) |
|---|---|---|
| a feature-names rule | `"names": {"kind": ...}` with lack-b's numbers (the old package's `_feature_names.py` kinds): one_to_one 0, prefixed 1 (default), masked 2, onehot 3, polynomial 4, spline 5, kbins 6, keep_indicator 7, target 8, voting 9, trees_embedding 11, knn_imputer 12, additive_chi2 13; and `"block"`, `"word"`, `"unfitted"` (lack-b2) | lack-a's `"rule"` (ensemble_select.json RFE masked, ensemble_vote.json voting x2, trees_extra.json trees_embedding) is now `"kind"`. Table: `names_kind` only. SchemaMethod.names_rule and SCHEMA_NAMES_PREFIXED / _MASKED / _VOTING / _TREES_EMBEDDING are no longer written: core/member_names.mojo dispatches lack-a's MASKED (over an attribute), VOTING and TREES_EMBEDDING on `names_kind` (2 / 9 / 11) and the `names_rule` field goes (wire-core) |
| a Python result class | `"result_class": {"name": <Class>, "python"?, "doc"?, "fields"?, "parts"?, "note"?}` on FUNCTIONS (the class of the RESULT) and on ESTIMATORS (Python's results class whose instance is the fitted estimator itself; name / doc / python only) | misc-b's strings (`"result_class": "BootstrapResult"` in functions/resample.json, portfolio.json; estimator `"results_class"` in mixedmodels.json x3, statespace.json) are `{"name": ...}`; `results_class` is gone |
| a state output's class | `"family"` + `"kind_name"` (nn1's), `"holds"` a list | nn3's `"estimator"` (nn_blocks.json x8) and lm1's `"estimator"` (lm_tokenizer.json x4, which also gains `"family": "LM_TOKENIZER"`) are `"kind_name"`; nn1's `"holds": "self"` is `["self"]`. A non-admit method's state output keeps its export `"block"` ([kind, member handle], A3.5); an admit method's has none (call.out_state) |
| predict's flag returning a second array | `"python_flags"` on the PRIMARY method (lack-a, gp.json) | lack-b2's `"python_form"` on xlinear.json predict_std is `"python_flags"` on its predict |
| C59 | method `"admit": "<path>.mojo <fn>"`, estimator `"admit"` the same text (nn1's) | (lm3's files already write "admit") |
| BatchFeed's construction | `"construct_input": "batches"`, signature `["*", "start_step"]` (the data parameter is no schema param, as WaveletPacket's) | cross_vendor.json signature had "batches"; its fit array's role "data" is C54's "input" |

### B1. Param lines (SchemaParam; A4's names)

- `"type": "tensor"` (C52): `SchemaParam(name, SCHEMA_TENSOR)` (22); `pK.tensor_list = True` ("list": true);
  `pK.tensor_scalar_list = True` ("scalar_as_list": "all"); the kind texts are GEN's, from "what": one id: INT "",
  every other kind "TypeError: <what> must be an integer" (None "" with "none": true); a list: NUMBERS / ARRAY "",
  INT "" with scalar_as_list else "TypeError: object of type '{type}' has no len()", FLOAT / BOOL / None the same
  len() text, TEXT / DICT "TypeError: <what> must be an integer" (Python iterates them). No pack.
- `"type": "named_arrays"` (nn3): `SchemaParam(name, SCHEMA_NAMED_ARRAYS)` (**23: not in A4, B5**) and
  `pK.delivered_by = <method index>` (**B5**); no kind text (the dict travels as the method's named array block).
- estimator `"fitted": "borrow" | "keep"`: `pK.est_fitted = 2 | 3` (prefit also writes `pK.est_fitted = 1` beside
  `est_prefit = True`); `"family"`: `pK.est_family = <number>` (**B5**); `"kinds"`: `pK.est_kinds.append(String(..))`
  per class (**B5**).
- `"path"`: `pK.path = 1 | 2 | 3`.
- `"bytes": true` (the schema's spelling of A3.3's reader): `pK.takes_bytes = True`.
- `"pack": {"state_words": k}`: `pK.state_word = k` and NO pack code (the param packs nothing else); on a method keyword
  it covers option words k .. k + 4 (the generator's option-word accounting).
- `"keyword_only": true`, `"json_text": true`: manifest only (no table line).

### B2. Method lines (SchemaMethod; A4's names)

- `"admit"`: `mK.admit = True`; the method's words are (op, 0, SCHEMA_INPUT_NO_X, SCHEMA_OUTPUT_RESULT, 0, values).
- `"arrays"`: `mK.arrays.append(SchemaArray(<name>, <role 0/1/2>, <dtype mask>, <rank_lo>, <rank_hi>, <optional>,
  <variadic>))`, then `mK.arrays[j].same_count_as = i`, `mK.arrays[j].shape_rule = 1 | 2`, `mK.arrays[j].shape_of = i`
  when given; dtype bits `1 << MOJOLEARN_DTYPE_*` (F32 0, F64 1, I32 2, I64 3, U8 4 (= BOOL), F16 6, BF16 7, U32 9, I8 10),
  SPARSE `1 << 16`; `"named": true`: `mK.arrays_named = True`; `"unknown_text"`: `mK.arrays_unknown_text = <text>`.
- C55: for an admit method, or any method with an output of kind tensor / tensors / state / int / self / none, every
  output appends `mK.out_kinds` (SCHEMA_OUT_DST 0 for a non-admit method's array / scalar / data output; else
  TENSOR 1, TENSORS 2, STATE 3, DATA 4, SCALAR 5, INT 6, SELF 7, NONE 8), `mK.out_state_index` (the made class's table
  index, -1), `mK.out_holds` (1 "self" held, else 0), `mK.out_hold_params` ("state", or names joined by ","),
  `mK.out_when` (**the index of the method keyword whose truthy final makes the output exist, -1 always: C55's "when"
  names a method keyword, which no estimator cond can name; A4 says "a cond index": B5**). The out_names / out_dtypes /
  out_ranks / out_blocks lines stay: tensor / int I64 rank 0, tensors I64 rank 1, state I64 rank 1 (its block or -1),
  scalar F64 rank 0, an admit data field its fixed rank or -3, self / none dtype -1. A non-admit method's output 0 may be
  rank 3 (`"output": "F32[n,t,f]"` / an array output's shape of three symbols).
- `"sparse"` (C60, per method or the estimator's default for its F32 / F64 X methods): EVERY method with an X input
  writes `mK.sparse_rule = <0..4>` (0 refuse when no rule applies), and `sparse_form` / `sparse_hook` /
  `sparse_sorted = True` / `sparse_output` when not their defaults; output "csr" is 2 (**SCHEMA_SPARSE_OUTPUT_CSR 2,
  A3.6: B5**). The inputs mask gains SCHEMA_INPUT_SPARSE (4096) when the rule is not refuse.
- `"score": "member_or_accuracy"`: SCHEMA_SCORE_MEMBER_OR_ACCURACY (4).
- NAMES: `mK.names_kind = <kind>` (not prefixed), `mK.names_block = <block>`, `mK.names_word = <k>`,
  `mK.names_unfitted = True`.

### B3. Estimator and attribute lines

- `"admit"`: `e.admit = String(<text>)`; `"constructs"`: `e.constructs = <table index>` (the named constructor's own
  entry keeps its own words; the reader makes the constructed class's state).
- `"ragged_lengths": "<block>"` on a U8 attribute (lm1 G5): `aK.ragged_block = <block number>` (**B5**).

### B4. Manifest (capi/mojolearn_api.json) additions the templates read

value_kinds `"tensors": 10`, `"bytes": 15`. Estimator: `"constructs"` and `"constructor"` (for "<Class>.<method>": the
class's static constructor), `"construct_with"`, `"construct_input"` (any name), `"predict_only"`, `"result_class"`
{name, doc?}, `"receivers"`, `"admit": true`. Param: `"reading": "tensor"` + `"list"` + `"none"`, `"reading":
"named_arrays"` + `"delivered_by"`, an estimator reading's `"family"` / `"kinds"` and `"fitted"` borrow / keep,
`"path"`, `"keyword_only"`, `"bytes"`, `"json_text"`. Method: `"call": "admit"` (positional = the non-variadic arrays,
the params that are not keyword_only, then the variadic array; "params" in Python's order; "outputs" the C55
entries), `"arrays"` [{name, role, dtypes, rank [lo, hi], optional, variadic, same_count_as?, shape?}],
`"arrays_named"`, outputs with `"kind"` tensor / tensors / state / int / self / none / data / scalar / array, a
state's `"family"` / `"kind_name"` / `"holds"`, `"text"` (utf8 / json / bool / uint8), `"rank"` ([lo, hi] / "any" /
int / "call"), `"rank_of"`, `"per_output"`, `"when"`; `"python_required"`, `"python_no_y"`, `"none_positional"`,
`"python_flags"`, `"x_dtype"`, `"ragged"`, `"unused"` (python_unused), `"positional"` = the inputs' order less the
python_positional names, then python_positional (which may name inputs and unused names); lack-b2's
`"dict_keywords"`, `"python_dict_keyword"`, `"python_tuple_keyword"`, `"python_result"`, `"python_returns"`,
`"python_ragged"`, `"python_ragged_output"` as given. Attribute: `"self"`, `"python_method"`, `"text"`,
`"ragged_lengths"` (and a c_pending attribute with "self" or "compose" carries no "c_pending" in the manifest: an
adapter answers it).

### B5. Fields / words B writes that A4 does not list (wire-core: please add them, or tell wire-gen the names)

1. `SCHEMA_NAMED_ARRAYS = 23` (the READS code of nn3's named_arrays) and `SchemaParam.delivered_by: Int` (-1).
2. `SchemaParam.est_family: Int` (-1) and `SchemaParam.est_kinds: List[String]` (C53's family / classes a borrowed
   or kept state must have; the reader refuses another in the param's kind text).
3. `SchemaAttribute.ragged_block: Int` (-1; lm1 G5).
4. `SCHEMA_SPARSE_OUTPUT_CSR = 2` (A3.6's "output": "csr"; no schema file uses it yet).
5. `out_when` holds a METHOD KEYWORD index (not a cond index), as above.
6. FIXTURES: A6's `text` 10, `sequence_d8` 11, `sequence_d32` 12 collide with the existing symbols 10, intervals 11,
   batches 12 (gen_member_schema.py FIXTURES; capi/tests/conformance.h MOJOLEARN_CONFORMANCE_FIXTURES): the generator
   writes **text 14, sequence_d8 15, sequence_d32 16**; core/verify_types.mojo / core_verify.mojo must use these.
7. Removed from the table: `names_rule` lines (B0); core/member_schema_types.mojo's `names_rule` and
   SCHEMA_NAMES_PREFIXED / _MASKED / _VOTING / _TREES_EMBEDDING can go once core/member_names.mojo dispatches on
   names_kind (2 / 9 / 11).
8. The generated table imports `SchemaArray` from core.member_schema_types.
9. core_words_agree: the generator now also requires `SCHEMA_TENSOR = 22`, `SCHEMA_NAMED_ARRAYS = 23` and
   `SCHEMA_SCORE_MEMBER_OR_ACCURACY = 4` in core/member_schema_types.mojo (it stops with a clear line otherwise).

STATUS (wire-gen2, at the merge of lane/wire-core's head of 2026-12-07 afternoon): 1-4, 6, 8, 9 are in core (A9);
5 is in core as a field the core does not read yet (A9); 7 is half done (A8: names_kind is the field, but
core/member_names.mojo still reads names_rule for stacking / keep_indicator: OWED, A8).

A10 answered (wire-gen2): (1) a C54 array's `"extents": ["2*d_inner", "d_model"]` (sums of products of integers and
symbols) -> `mK.arrays[j].shape.append(String(..))`; the SCHEMA VERIFY ENTRIES LIST THE DERIVED WORDS (nn_blocks.json:
Mamba1 d_inner 16 / dt_rank 1, Mamba2 d_inner 64 / nheads 1 / conv_dim 320, Mamba3 d_inner 64 / nheads 1 / d_in_proj
419, TransformerBlock n_heads 2 / n_kv_heads 2 / head_dim 4) and GEN refuses a fill whose words miss a symbol of its
method's extents; (2) BatchSource's hook was already wire-core2's; (3) mojo_api Member publishes the late entries
before a construction by name or by family words (a model load publishes in core/archive_member_entry.mojo); (4) param
`"keep": false` (on an array param) -> `pK.keep_value = False`, manifest `"lent": true`; the Python adapter lends it at
any size (`_LENT_PARAMS`), the other adapters lend construction arrays by their existing rule; (5) GEN lists every
visible output of a compare-outputs estimator case when the case names none.

Pass 2 (wire-gen2, the second-wave lanes' WIRING; each a NEW field or rule the generated tables now write):
10. `SchemaMethod.out_absent_when_empty: Int` (0; a bit mask over the outputs, nn3b WIRING (2)): the reader leaves an
    output's RESULT field out when its export block view is empty (rows * cols == 0 or data 0); a 1 x 1 MEMBER_I64
    block stays int64 in the RESULT (nn3b (3)).
11. `SchemaParam.handle_option: Int` (-1; lack-b3 W-SRC, pack `{"word_bits_option": k}`): the reader writes the given
    state's C handle as int64 bits into option word k of the method (0 for None); the param packs nothing else.
12. `out_when` of a FALSY condition is written `-2 - index` (nn-scvi W7: SCVI.get_elbo's scalar when return_mean, its
    per-cell field otherwise; one output name may then appear twice under opposite conditions).
13. `VerifyLane.calls_first: Bool` (False; nn2a W8 / nn2a2): core/core_verify.mojo `_fixture_fit_digest` runs
    `lane.calls` on the lane's state BEFORE `_fixture_fit` (Sequential's layer methods and compile build the model the
    fit trains) and then digests the fitted state (no call is marked digest).
14. core/core_verify.mojo `_call_digest`: a lane whose estimator is a NAMED CONSTRUCTOR (SchemaEstimator.constructs >=
    0: DistributedIVFIndex.from_index) resolves `lane.call_method` on the constructed class's entry (the state is that
    class's). The generator already checks the call against the class's methods.
15. lack-a2 W9 (capi `mojolearn_member_call_named`): op FIT whose method keeps no RESULT runs the plain fit with
    `result` NULL, and takes an ARRAY BLOCK of the fit's keyword arrays (A3.1 (b)) before `member_state_fit`
    (`member_fit_arrays`); the Python adapter sends GradientBoosting's eval_set / group_id / pairs / pairs_weight /
    subgroup_id there (manifest param "array_block", "tuple_items"). A labels y in that call is coded as
    mojolearn_member_fit codes it (classes MOJOLEARN_CLASSES_LABELS by the method's y spec).
16. A8's names dispatch (stacking 10, keep_indicator 7 for IterativeImputer).
17. Attributes: lack-a3's `SchemaAttribute.none_negative` / `state_blocks` (in core) are written by GEN (W15 / W16),
    `state_fitted` whenever given; manifest-only keys `dict_keys` (lack-b3 W-DICT), `none_sentinel` (lack-b2 W9).
18. Manifest: each method's applying sparse rule `{"rule", "output"}` (it was in the table only); output `"named"`
    (nn-cnn W3: the member names its RESULT fields); method `python_property_setter` / `python_attribute_setters`
    (nn-graph W5), `varargs` (named `python_star` until lane w664), `python_result` iter_values / iter_items, `python_returns` "tuple" (nn2a2);
    estimator `model_file` (a tag the formats table lacks), `constructor` (must equal the name's suffix); functions
    `python_pair` (lack-b2 W7), array `python_tuple` (p1b2 W-TUPLE); conformance `plain_transform` false (nn-scvi W8).

### B6. Function table (fork gen-fn: tools/ops/gen_function_schema.py; core/function_call.mojo and capi/tests/function_smoke.c are wire-core's)

Generated lines of core/function_schema_table.mojo (`layout_lines`) and the field each needs in core:
- A state output (nn2b W9 / D3: `{"kind": "state", "family", "kind_name", "dtype": "I64", "entry": true}`):
  `var oK = FunctionOutputSpec(String(<name>), 3, 3, 1, -1)` (kind `FUNCTION_OUTPUT_STATE = 3`, the next after
  FUNCTION_OUTPUT_DATA 2: core/function_call.mojo defines it; dtype MEMBER_I64, rank 1) then `oK.by_entry = True`,
  `oK.state_family = <number>`, `oK.state_kind = <the class's kind>` (FunctionOutputSpec gains `state_family: Int` and
  `state_kind: Int`, -1 by default). The entry mints the state and writes the RESULT field `<name>` = int64 [family,
  handle]; the C library checks the minted handle's family / kind against these, and the caller owns it.
- An estimator param that also takes a TEXTS pair (lm1 G7: Python's (encoder_json, vocab_bpe), `value` with "tuple"
  and `kind_texts[3] == ""`): `var tK = FunctionTextSpec(String(<param>), <slot>, <length slot>)`,
  `tK.pair = True`, `lay.texts.append(tK^)` (FunctionTextSpec gains `pair: Bool`, False by default): a TEXTS value of
  two items is lent as (slot, length_slot) and (slot + 1, length_slot + 1); a TEXT value as the plain entry (slot + 1
  address 0, length 0). An estimator param whose `kind_texts[3]` is "" and which has a `texts` entry takes a TEXT
  through it (no new line: core/function_call.mojo reads the TEXT value of an ESTIMATOR reading from the lent text
  instead of refusing it); the value may also be an ESTIMATOR handle as before.
- An ARRAY LIST with `"inplace": true` (nn2b W7, clip_grad_norm_'s grads): the existing `aK.list = True` and
  `aK.inplace = True` together; core: the list's items are lent as given (never cast) and written in place.
- A json_text param (misc-b W4): no table line; it is an "ignored" param lent through its `texts` entry (the adapter
  json-encodes the value once).
- A function named "Class.method" (nn1's "BatchSource.seal", path "ops.BatchSource.seal"): its constant suffix is the
  path's (`FUNCTION_INDEX_OPS_BATCHSOURCE_SEAL`); the manifest says `"method_of": "BatchSource"` (a template lays it
  out as the class's static method).

capi/tests/function_conformance.h (`cases_c_text`):
- `mojolearn_function_case` gains ONE LAST field `int64_t column;` (0 every library replays the case, 1 a GPU
  library only: the cases of capi/tests/function_gpu_cases_<lane>.json and any case with `"column": "gpu"`; a CPU
  library skips it and counts it as skipped).
- NEW struct `mojolearn_function_estimator_case` (defined by function_smoke.c before the include), the array
  `MOJOLEARN_FUNCTION_ESTIMATOR_CASES[]` and `#define MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT n`, fields in order:
  `const char *function; const char *source; int64_t column; const char *estimator; const char *estimator_key;
  int64_t compare;` (0: after the call, mojolearn_member_digest of the made state equals the twin's; 1: every listed
  output equals the twin method's output bit for bit) `int64_t n_construct; const char *const *construct_keys;
  const int64_t *construct_kinds; const double *construct_numbers; const int64_t *construct_integers;
  const char *const *construct_texts; const double *const *construct_tuples;` (conformance.h's construct form)
  `int64_t n_prefit;` (-1: no prefit) `const char *const *prefit_keys; const void *const *prefit_arrays;
  const int64_t *prefit_rows; const int64_t *prefit_cols; const int64_t *prefit_dtypes;` `int64_t n_values;` + the six
  value arrays of mojolearn_function_case (keys, kinds, numbers, integers, texts, tuples) `int64_t n_arrays;` + its five
  array arrays (keys, arrays, rows, cols, dtypes) `const char *same_method; int64_t n_same_arrays;` + five
  `int64_t n_same_keywords;` + six `int64_t n_outputs; const char *const *outputs; const char *const *output_methods;`.
  Replay (p1a W3): two states A, B by `mojolearn_estimator_new_named(estimator, construct)`; both
  `mojolearn_member_fit` on the prefit arrays when n_prefit >= 0; the function on A (value `estimator_key` of kind
  MOJOLEARN_VALUE_ESTIMATOR, A's handle) with the values and arrays; B's plain `same_method` (a fit:
  mojolearn_member_fit with the twin arrays and keywords; else mojolearn_member_call_named with a RESULT); compare by
  `compare` (n_outputs 0: every function output against the method's same-named output); a column 1 case is skipped
  on a CPU library.
- capi/tests/function_conformance.json: a function entry may carry `"estimator_cases"` (the resolved cases: arrays as
  data, "estimator_key", "compare") and `"verify"` (its conformance.verify, G4); a case may carry `"column": "gpu"`.

### B7. Verify table (fork gen-fn: tools/ops/gen_verify_table.py; core/verify_types.mojo and core/core_verify.mojo are wire-core's)

New generated lines of core/verify_table.mojo and the Mojo fields core must define (defaults in `__init__`):
- `VerifyMake` gains `fit: Bool` (False; the make is fitted before it is passed on: on `fit_arrays` when given, else
  on the lane's fixture), `fit_arrays: List[VerifyArray]`, `fill_method: String`, `fill_rule: Int` (0 none; 1
  VERIFY_FILL_NN3_RAMP: element k of declared array j of `fill_method` is ((k*37 + j*11) % 17 - 8) / 256, + 1 for array
  0, its shape the method's C54 shape over `fill_keys` / `fill_values`; the method is called right after NEW),
  `fill_keys: List[String]`, `fill_values: List[Int]`, `on_make: Int` (-1; else the make is the STATE OUTPUT of
  calling `on_method` with its keys / values on make `on_make`, not a construction by name), `on_method: String`.
- `VerifyLane` gains the same `fill_*` four (its own state's fill), `calls: List[VerifyCall]`, `digest_make: Int` (-1;
  else the lane's digest is make k's member digest after the lane's call / function call), `digest_call: Int` (-1;
  else the digest is call k's output: a RESULT's digest, a tensor read back, or a state output's member digest), and
  `ref_keys: List[String]` / `ref_calls: List[Int]` (a function lane's value that is call k's output).
- NEW `struct VerifyCall(Copyable, Movable)`: `method: String`, `on: Int` (-1 the lane's state, k make k), `keys:
  List[String]`, `values: List[SchemaValue]`, `refs: List[VerifyRef]` (a value that is a made state), `ref_keys:
  List[String]`, `ref_calls: List[Int]` (a value that is an earlier call's output: a tensor id INT or a state handle),
  `arrays: List[VerifyArray]` (the C54 array block in order), `digest: Bool`; `VerifyCall(var method: String)`.
- Lines: `var make_k = VerifyMake(...)`; `make_k.fit = True`; `make_k.fit_arrays.append(VerifyArray(...))`;
  `make_k.fill_method = String(..)`; `make_k.fill_rule = 1`; `make_k.fill_keys.append(..)`; `make_k.fill_values.append(..)`;
  `make_k.on_make = j`; `make_k.on_method = String(..)`; `var call_k = VerifyCall(String(..))`; `call_k.on = j`;
  `call_k.keys / values / refs / ref_keys / ref_calls / arrays .append(..)`; `call_k.digest = True`;
  `lane.calls.append(call_k^)`; `lane.digest_make = k`; `lane.digest_call = k`; `lane.ref_keys / ref_calls .append(..)`.
  The table imports `VerifyCall` from core.verify_types.
- Function lanes (core `_function_digest`): before the call, make `lane.makes` (`_made_with`, fit / fill / on_make as
  above), run `lane.calls`, give each `lane.refs` param its made state's handle (an ESTIMATOR value) and each
  `ref_keys` param its call's output, call the function, digest the RESULT (or make `digest_make`), free every made
  state. Lane sources, in order: a plain succeeding case, the function's `conformance.verify`, an estimator case
  (p1a W3), then the same three of column "gpu" (the lane is gpu_only: NOT_ON_COLUMN on the CPU column).
- A lane whose call answers a STATE output (lm1 G8: BpeVocabularyTrainer.train): the digest is the new state's
  `member_digest_hex`, the state freed (core rule; no table line).
- `RUNTIME_COMPUTES` gains `digest` (misc-b W6): runtime.digest has a lane; check and recipe are process_state (none).
- Fixture names the table reads from capi/tests/conformance.json (FIXTURES of gen_member_schema.py): "text" 14 (lm1 G8:
  x the 44 UTF-8 bytes of "the cat sat on the mat" + "the dog sat on the log" as values, rows 1, cols 44; y [22, 22]),
  "sequence_d8" 15 (B 2, L 6, d_model 8: x rows 12, cols 8, the ramp), "sequence_d32" 16 (B 1, L 5, d_model 32: rows 5,
  cols 32). The core hands the "text" fixture's x as MEMBER_U8 1 x 44 and y as MEMBER_I64 2 x 1 (lm1 G8), and a
  sequence fixture's x as B x L*d (its B and L from the fixture's name word).
- The keys gen_verify_table.py reads from an estimator's normalized `verify` entry (written by gen_member_schema.py
  `check_conformance_verify`, passed through as given beside today's keys): a make's `"arrays"` (nn3's fill form
  {"method", "fill": "nn3_ramp", "words": {name: int}}), `"call_make"` ({"on": make index, "method", "keywords": {name:
  value}}), `"fit"` (true, p1b V1); the lane's `"arrays"` (fill), `"refs_call"` ({param: {"call_make": {...}}}: lowered
  to one more make and a reference), `"calls"` (W9: [{"on": -1 | make, "method", "values": [function case values or
  {"key", "ref": "$name" | "make:<k>"}], "arrays": [case arrays or {"key", "from": "x" | "y" | "codes"}], "as":
  "$name", "digest": true}]: one call digested), and the call's `"then_digest"` (a param given a made state: its make is
  digested after the call).
