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
