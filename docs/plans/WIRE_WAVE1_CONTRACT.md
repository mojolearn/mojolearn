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
- FIXTURES: `text` = 10 (lm1 G8: X = U8 1 x 44, the two documents back to back; y = I64 [22, 22]); `sequence_d8` = 11
  (B 2, L 6, d_model 8, ramp X as rank 3); `sequence_d32` = 12 (B 1, L 5, d_model 32). A lane whose call's output is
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
(SCHEMA_NAMES_VOTING), trees_embedding 11 (SCHEMA_NAMES_TREES_EMBEDDING), knn_imputer 12, additive_chi2 13.

## A7. Header (capi/mojolearn_core.h)

`MOJOLEARN_CORE_ABI_VERSION 13`; the family defines of A1 and `MOJOLEARN_FAMILY_COUNT 78`; `MOJOLEARN_VALUE_BYTES 15`;
the version note "13 (2026-12-07, wave 1 wiring)" listing A2-A6. Items for `tools/ops/check_capi_header.py`
(wire-gen): ABI 13, FAMILY_COUNT 78, the thirteen family defines of A1 (62-72 incl. the reserved ones, 76, 77),
VALUE_BYTES 15. (A sparse array entry uses the existing MOJOLEARN_LAYOUT_SPARSE 1024: no new flag.) In a C54
"dtypes" list GEN takes "SPARSE" as the bit (1 << 16) of `SchemaArray.dtypes`.

## B. wire-gen's half

(wire-gen writes this part on lane/wire-gen: each new schema key -> the field above or the manifest entry it becomes.)
