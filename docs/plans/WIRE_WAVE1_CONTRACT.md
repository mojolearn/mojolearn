# WIRE WAVE 1 CONTRACT (2026-12-07): the schema keys of wave 1, the table fields they become, the manifest

Two lanes write this file. Lane wire-core writes the core / C half (MemberCall words, ABI 13, value kinds, the reader's
Mojo fields); lane wire-gen writes the generator half below: every schema key a wave-1 lane used, its ONE spelling,
the line `tools/ops/gen_member_schema.py` / `gen_function_schema.py` writes into the generated table (the field core
must define) and the manifest entry (`capi/mojolearn_api.json`) the adapter templates read. Where the two halves
name a field differently, the core half's name wins and wire-gen renames its emitter.

## WIRE-GEN HALF

### G0. One spelling where two lanes wrote two (schema files changed by wire-gen)

| thing | kept | renamed / folded (files) |
|---|---|---|
| a feature-names rule | `"names": {"kind": ...}` with lack-b's numbers (the old package's `bindings/mojolearn/_feature_names.py` kinds): one_to_one 0, prefixed 1 (default), masked 2, onehot 3, polynomial 4, spline 5, kbins 6, keep_indicator 7, target 8, voting 9, trees_embedding 11, knn_imputer 12, additive_chi2 13 | lack-a's `"rule"` (RFE masked, Voting* voting, RandomTreesEmbedding trees_embedding) becomes `"kind"`; table field `names_kind` only (`SchemaMethod.names_rule` and `SCHEMA_NAMES_*` are retired: core/member_names.mojo dispatches MASKED-over-attribute / VOTING / TREES_EMBEDDING on `names_kind`) |
| a Python result class | `"result_class": {"name": <Class>, "python"?, "doc"?, "fields"?, "parts"?, "note"?}` on a FUNCTION (the class of its RESULT) and on an ESTIMATOR (Python's results class whose instance is this fitted estimator: GEEResults ...) | misc-b's string form (`"result_class": "BootstrapResult"`, `"results_class": "GEEResults"`) becomes `{"name": ...}`; `results_class` is gone |
| a state output's class | `"kind_name": "<Class>"` (nn1's) | nn3's `"estimator"` on a `"kind": "state"` output becomes `"kind_name"`; nn3's / lm1's `"block"` on a state output is dropped: the member answers a new state in `call.out_state` / `call.out_state_kind` (C59 delivery, nn1's text) |
| predict's flag that returns a second array | `"python_flags"` on the PRIMARY method (lack-a, gp.json) | lack-b2's `"python_form"` on xlinear.json `predict_std` becomes `"python_flags"` on its `predict` |
| C59 | method `"admit": "<path>.mojo <fn>"`, estimator `"admit"` the same text (nn1's) | lm3's `"op": {"admit": ...}` reading is not used (lm_causal.json already writes `"admit"`) |

### G1. Table lines (generated core/member_schema_table.mojo); the field each needs in core/member_schema_types.mojo

Params (SchemaParam):
- `"type": "tensor"` (C52): `SchemaParam(name, SCHEMA_TENSOR)` (SCHEMA_TENSOR = 22); `pK.tensor_list = True` (`"list": true`); `pK.tensor_none = True` (`"none": true`); the kind texts are GEN's from `"what"` (kind "TypeError: {what} must be an integer" for int..None except a list's TEXTS / str `len()` text); the range `low = 1` inclusive, `low_text` "ValueError: {what} must be >= 1".
- `"type": "named_arrays"` (nn3): `SchemaParam(name, SCHEMA_NAMED_ARRAYS)` (= 23); `pK.delivered_by = <method index of the same estimator>`.
- estimator param `"fitted": "borrow" | "keep"` (C53): `pK.est_fitted = 2 | 3` (SCHEMA_FITTED_BORROW 2, SCHEMA_FITTED_KEEP 3; clone 0 is the default, prefit keeps `est_prefit = True`); `"family": "<FAMILY>"`: `pK.est_family = <number>`; `"kinds": [names]`: `pK.est_kinds.append(String(<name>))` per name.
- `"path": "read" | "write" | "dir"` (C58): `pK.path = 1 | 2 | 3`.
- pack `{"state_words": k}` (nn3): `SCHEMA_PACK_STATE_WORDS` (= 13), index k: words k .. k + 4 = [given 1 / None 0, the state's member word low32, high32, its C handle low32, high32].

Methods (SchemaMethod):
- `"admit"` (C59): `mK.admit = True`.
- `"arrays"` (C54): one `mK.arrays.append(SchemaArray(<name>, <role>, <dtype mask>, <rank_lo>, <rank_hi>, <optional>, <variadic>, <same_count_as>, <shape_rule>, <shape_of>))` per array: role input 0 / output 1 / inout 2; dtype mask bit `1 << MOJOLEARN_DTYPE_*` (BOOL = U8's bit); same_count_as / shape_of the index of the named array (-1 none); shape_rule 0 none / 1 rows_of / 2 like. `"named": true`: `mK.arrays_named = True`; `"unknown_text"`: `mK.unknown_text = <text>`.
- `"outputs"` of the C55 kinds: beside out_names / out_dtypes / out_ranks / out_blocks (unchanged for "array" / "scalar" / "data" with a block), every output also gets `mK.out_kinds.append(<k>)` (SCHEMA_OUT_ARRAY 0, _TENSOR 1, _TENSORS 2, _STATE 3, _DATA 4, _SCALAR 5, _INT 6, _SELF 7, _NONE 8), `mK.out_state_family.append(<family or -1>)`, `mK.out_state_kind.append(<kind or -1>)` (the class's `kind`), `mK.out_when.append(<cond index or -1>)` and `mK.out_holds.append(<mask>)` (bit 0 the calling state, bit j + 1 the method's param j: `"holds": ["self", "state"]`). A "data" output with no block (an admit method's: the member appends it to `call.result_sink`) has block -1 and rank: `[r, r]` r, otherwise -2 (the call says). These lists are written only for a method that has an output of a C55 kind other than array / scalar / data-with-block, so every existing table keeps its lines.
- `"sparse"` (C60, lane sparse): `mK.sparse_rule = <code>` on EVERY method with an X input (0 when no rule applies; the estimator's `"sparse"` is the default of its X methods), and when the rule's key differs from its default `mK.sparse_form`, `mK.sparse_hook`, `mK.sparse_sorted = True`, `mK.sparse_output`; INPUT_BITS sparse (4096) or-ed into the inputs mask when the rule is not refuse. Codes: rule refuse 0 kernel 1 kernel_or_densify 2 densify 3 kernel_or_refuse 4; form descriptor 0 block 1 nb 2 coo 3; when decomp_fit 1 decomp_query 2 nb 3 spectral 4; output dense 0 same 1 (core/member_schema_types.mojo SCHEMA_SPARSE_*, already there).
- `"score": "member_or_accuracy"`: SCHEMA_SCORE_MEMBER_OR_ACCURACY (4, already there).
- `"names"`: `mK.names_kind = <kind>` (not prefixed), `mK.names_block = <block>` (`"block": "FAMILY+1"`), `mK.names_word = <word>` (`"word": k`), `mK.names_unfitted = True` (`"unfitted": true`).

Estimators (SchemaEstimator):
- `"admit"`: `e.admit = String(<text>)`.
- `"constructs": "<Class>"` (C56): `e.constructs = <index of <Class> in the table>`.
- `"construct_with": "<method>"` (nn3): `e.construct_with = <method index>`.

Attributes (SchemaAttribute):
- `"ragged_lengths": "<block>"` (lm1 G5): `aK.ragged_block = <block number>` (a U8 attribute split by that block's I64 lengths).

Families: the generator reads every number from core/member_families.mojo; its own pass-3 list (`PASS3_FAMILIES`) now also fixes NN_SESSION 62, NN_SEQUENTIAL 63, NN_LAYER 64, NN_BLOCK 65, NN_OPTIM 66, NN_SCHEDULE 67, NN_GENERATOR 68, NN_SCVI 69, LM_TOKENIZER 70, LM_BYTE 71, LM_CAUSAL 72, PARALLEL 76, CROSS_VENDOR 77 (C_LIBRARY_NN_SURFACE.md 8, p1b, p1c). CAUSAL is 54 in core/member_families.mojo and capi/mojolearn_core.h since spec 7.0, and core/schema/causal.json names "CAUSAL": the generator keeps 54 (the "76" of the causal lane's RESULT was its guess; nothing in causal/ hard-codes 76). If wire-core moves CAUSAL, change `PASS3_FAMILIES` in the same commit.

### G2. Manifest (capi/mojolearn_api.json) additions the templates read

Estimator entry: `"constructs": "<Class>"` and `"constructor": "<method>"` (an entry named "<Class>.<method>": the class's static constructor; a template emits it on the class); `"construct_with": "<method>"` (the constructor makes the state by name, then calls that method with the named_arrays param as the method's array block; a refusal of the second call frees the state); `"construct_input": "<param>"` (the constructor's data parameter, given to fit as its array block or its X: WaveletPacket "data", BatchFeed "batches"); `"predict_only": true` (no fit: offered); `"result_class": {"name", "doc"?}` (Python's results class name for this fitted estimator: `<name> = <Estimator>` in each of its modules); `"receivers"` (documentation); `"admit": true`.

Param entry (constructor and method keywords, function params): `"reading": "tensor"` with `"list"` and `"none"` (a session-relative tensor id: an INT value; a list a TENSORS value); `"reading": "named_arrays"` with `"delivered_by"`; an estimator reading's `"fitted"` may be "borrow" / "keep", with `"family"` / `"kinds"` when given; `"path": "read" | "write" | "dir"`; `"keyword_only": true` for a method keyword the schema marks so; `"json_text": true` (a function's text param an adapter json-encodes from a dict / list / bool, once).

Method entry: `"call": "admit"` (C59: `mojolearn_member_call_named` with the values in the method's order, the array block, a dst per tensor / state / int output and a RESULT for data / tensors outputs; no X); `"arrays": [{"name", "role", "dtypes", "rank": [lo, hi], "optional", "variadic", "same_count_as", "shape"}]` and `"arrays_named": true`; `"outputs"` entries of kind tensor / tensors / state / int / self / none / data / scalar / array, with `"family"` and `"kind_name"` on a state, `"holds"`, `"when": {"param", "truthy"}`, `"text": "json" | "utf8" | "bool" | "uint8"`, `"rank": int | [lo, hi] | "any" | "call"`, `"rank_of"`, `"per_output"`; `"sparse": {"rule", "form", "output"}` (rule not refuse); `"x_dtype": "U8" | "I64"` and `"ragged": {"X": "y"}` (lm1 G4: X is the items back to back, y their lengths); `"python_flags"` (`{"flags": [{"name", "method", "returns"}], "exclusive"?}`); `"python_required"` (names Python requires that the C form defaults); `"python_no_y": true` (no ignored y inserted); `"none_positional"` (optional inputs Python takes by position with no default); `"positional"` now = the inputs' order less python_positional names, then python_positional (which may name inputs and `python_unused` names); `"unused"` (Python names never read: Python's template renders `name=None` and passes nothing, the others skip them); lack-b2's `"dict_keywords": true`, `"python_dict_keyword"`, `"python_tuple_keyword"`, `"python_result"`, `"python_returns"`, `"python_ragged"`, `"python_ragged_output"` copied as given.

Attribute entry: `"self": true` (the estimator itself: a property returning it); `"python_method": true` (a zero-argument method in Python: CNNClassifier.weights()); `"text": "json"` (a U8 attribute a template decodes); `"ragged_lengths": true` (a list of byte strings split by its lengths block).

Function entry (gen_function_schema.py): `"result_class": {...}` (as above); `"python_required"`; outputs' `"text"` may be "json" / "utf8" / "bool" / "uint8"; an output of kind "state" (`"family"`, `"kind_name"`: a new state the caller owns, D3); array `"inplace": true` on an array LIST whose items are written in place (clip_grad_norm_'s grads); an estimator param taking a TEXT / TEXTS (G7) says `"text_forms": ["text", "texts"]`.

### G3. Function table (fork gen-fn: tools/ops/gen_function_schema.py; core/function_call.mojo and capi/tests/function_smoke.c are wire-core's)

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

### G4. Verify table (fork gen-fn: tools/ops/gen_verify_table.py; core/verify_types.mojo and core/core_verify.mojo are wire-core's)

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
