# Member cases: one member-level case form for every language's conformance runner

Lane cases-m, 2026-12-09. Plan `docs/plans/WAITING_ON_2026-12-09.md`; the three csmoke lanes' "FORMAT NEEDED"
sections (`~/mojolearn-evidence/briefs-20261209/csmoke-{a,b,c}-RESULT.md`) are what this form answers.

The shared cases (`src/capi/tests/conformance.d` since 2026-12-31, one file per library unit; one file before) carried only plain function calls (X records) and the generic
per-estimator records (E). The 87 hand-written C smoke headers check members: an estimator made by name, fitted, its
methods called, its attributes read, its state saved and loaded, each answer compared. A **member case** writes such a
check as data, once, and every language's runner replays it with one small fixed interpreter.

## 1. Where cases live

- Source: `src/capi/tests/member_cases_<lane>.json`, hand-written, one per lane (as `function_conformance_<lane>.json`).
  `{"source": <where the cases come from>, "note": <optional>, "cases": [CASE, ...]}`.
- Line form: one **M** record per case in the generated `conformance.d`, counted in its index's header (`# count M <n>`).
  `tools/ops/conformance_cases.py` (`member_case_files`, `member_records`) reads every source file, checks it against
  the manifest `src/capi/mojolearn_api.json` and writes the record NORMALIZED (every key present, every array's shape and
  destination stated), so a runner applies no default and no per-case code.
- Runner: `src/capi/tests/member_cases_run.h` (C, `capi_smoke member`); the reference for the other eight runners.

## 2. One vocabulary

Every word below already exists in one of the case forms, or widens one of them:

| element | comes from |
|---|---|
| construct values `{param, kind, value, cols}` | conformance.d' E records / estimator cases (`cr_construct_values`) |
| call values `{key, kind, number, integer, text, tuple, texts, integers}` | function cases (gen_function_schema.py CASE_VALUE_KEYS) |
| a state as a value `{key, ref: "$k"}` | verify lanes' `calls` (core/schema/verify_lanes.json) |
| arrays `{key, dtype, rows, cols \| shape, data}` | function cases (CASE_ARRAY_KEYS) |
| an earlier output as an array `{key, ref: "$k.field"}` | verify lanes' `ref`, widened to outputs |
| calls `{on, method, values, arrays, as}` | verify lanes' `calls` |
| expectations `{of, values, tolerance, text, dtype, shape}` | function cases (CASE_EXPECT_KEYS), widened (section 5) |
| refusal | function cases' exact `refusal`, widened to prefix / contains / not_contains / any |
| columns `any gpu gpu_identical gpu_fast gpu_fast_cuda_hip` | CASE_COLUMNS, plus `cpu identical fast` |
| case-owned files `{name, text}`, `{case_dir}` in a text | verify lanes' `files` and `{verify_dir}` |

## 3. A case

```
{"name": "embedding_gather",                       [a-z0-9_]+, unique in its file; the record is <lane>.<name>
 "fixture": "capi/tests/smoke_p3nngraph.h:172",    where the expectations come from (required)
 "estimator": "Embedding",                         made by name as "$self" (omit: the case makes nothing first)
 "construct": [{"param": "num_embeddings", "kind": "int", "value": 4}, ...],
 "column": "any",                                  the case runs on this column only (else skipped, counted)
 "files": [{"name": "<unique>", "text": "..."}],   written under {case_dir} before the first call
 "refusal": {"text": "..."},                       the make of $self is refused (then no calls)
 "calls": [CALL, ...]}
```

`{case_dir}` is `$MOJOLEARN_CASE_DIR`, else `build/capi` (where the smoke binary lives); every text value (construct
`str`, call `str` / `texts`) has it replaced. File names are unique across ALL member cases (one directory).

## 4. Calls

Exactly one form word per call; `on` (default `"$self"`) names the state; `as` names the call's answer for later calls.

| form | does (C reference) | answers |
|---|---|---|
| `{"method": m, "values", "arrays", "classes"}` | `mc_method`: op / fit output / query from `mojolearn_estimator_method`; `fit` (FIT with no fit output and no block array) and `partial_fit` (PARTIAL_FIT) through `mojolearn_member_fit`; every other method `mojolearn_member_call_named` with NO dst and a RESULT asked, `flags` = query + 1 (FIT: its fit output) | the RESULT's fields by name, and `value` (the call's `*value`) |
| `{"attribute": a}` | `mc_attribute_field`: `mojolearn_estimator_attribute` (size, then copy as stored), `_attribute_shape_n` | one field, named `a` |
| `{"save": true}` | `mojolearn_model_save` (two calls) and `mojolearn_model_format` | `format` (text), `length` (number); the bytes for `load` |
| `{"load": "$blob", "estimator"?}` | `mojolearn_model_load` (MOJOLEARN_DEVICE_DEFAULT); class by `mojolearn_estimator_class` | a state |
| `{"make": {"estimator", "construct"}}` | `mojolearn_estimator_new_named` | a state |
| `{"clone": true}` | `mojolearn_estimator_clone` | a state |
| `{"set_params": [values]}` | `mojolearn_estimator_set_params` | nothing |
| `{"digest": true}` | `mojolearn_member_digest` | `digest` (text) |

Arrays: an array the method's manifest entry declares in `"arrays"` goes into the call's ARRAY BLOCK under its key; `X`,
`y` and `sample_weight` of its `"inputs"` go to the x / y / weights descriptors (the normalized record says which:
`"to": "block" | "x" | "y" | "weights"`). X of rank 1 is n x 1, rank 2 rows x cols, rank 3 (n, t, f) n x t*f with
`MOJOLEARN_X_STEPS(t)`; a TEXT array is its n texts back to back, each NUL-ended (rows n, cols 1; a TEXT `y` of shape
[n, k] its n x k texts row by row, rows n, cols k). A fit whose `y`
input is class codes gets `classes` = -1 (MOJOLEARN_CLASSES_LABELS: the core encodes the caller's labels) unless the
call states `classes`. Every input array stays alive until the case ends (the header's BORROWED INPUTS rule).

A value `{key, ref: "$k"}` is `MOJOLEARN_VALUE_ESTIMATOR` with the state's handle as its integer.

## 5. Expectations and refusals

`expect`: a list; each states `of` (an output name; `""` the call's one output: a RESULT's one public field, or
`value` when it kept none) and at least one check. A check fails the case with its lane, name, call index and op.

Names of nested outputs (one rule; audit fix-round2, 2026-12-10). `of` and the field of `$k.field` are the RESULT field
names the core answers (core/member_result.mojo THE LIST-OF-ARRAYS RESULT FORM), dotted when the answer nests:

- A METHOD's or function's answer names each output by its output name. An output that is a list of arrays (a
  multi-output classifier's `predict_proba`, one (n, k_j) array per output) is the items `"<output>.<j>"` (0-based),
  `"@nesting"` declaring `<output>` a LIST: write `"of": "predict_proba.0"`, `"same_as": "$q.predict_proba.1"`, never
  `"0"`. A keyed answer is `"<output>.<key>"`.
- A read of ONE VALUE (an `attribute`, a `result`: e.g. MultiOutputClassifier's `classes_`) answers that value at the
  RESULT's root, so a list value's items are `"<j>"`: write `{"result": "classes_", "expect": [{"of": "0", ...}]}`.
- Runners: the C and Mojo runners read the RESULT's flat field names as written. A runner that holds the adapter's
  nested language value walks the dotted name: the first part names the output (for an answer of one value, its own
  name; a first part that is an item number starts inside the value), each further part indexes a list / tuple /
  cell (0-based) or keys a mapping / struct, never an element of a numeric array.

| check | passes when |
|---|---|
| `values` with `tolerance` (absolute) and `rtol` | same count; each `\|got - want\| <= tolerance + rtol * \|want\|`; both 0 (the default): the same float64 bits; NaN matches NaN; `"inf"` / `"-inf"` / `"nan"` words for what JSON cannot hold |
| `abs: true` | the comparisons above on `\|got\|` and `\|want\|` (an eigenvector's sign) |
| `text` | a TEXT output's first value is exactly this |
| `contains` / `not_contains` | each phrase is / is not in the text (all its values, NULs read as newlines) |
| `dtype`, `shape` | the output's dtype word and its extents |
| `same_as: "$k.field"` / `differs_from` | equal to another output within tolerance / rtol (0: bits) / not bit-equal (or another count) |
| `finite: true` | every element finite |
| `range: [lo, hi]` | every element in the closed range |
| `rows_sum: v` | each row (rank 2; else the whole output) sums to v within tolerance + rtol * \|v\| |
| `monotone: "up" \| "down"` | non-decreasing / non-increasing |
| `in_set: [..]` | every element equals one of these (tolerance / rtol as above) |
| `column: word` | the expectation applies on that column only |

`refusal`: one object or a list (one per column); each `{"text" | "prefix" | "contains" | "not_contains" | "any": true,
"column"}`. The first whose column matches this library's applies: the call must be refused and its words match; no
refusal applies: the call must succeed and its expectations are checked. A call refused on every column expects
nothing.

Columns: `any`, `cpu`, `gpu`, `identical`, `fast`, `gpu_identical`, `gpu_fast`, `gpu_fast_cuda_hip`
(`mojolearn_core_column`'s device, vendor and mode).

## 6. Generator errors (the case is named)

An unknown estimator (not in the manifest), construct parameter, method, call keyword, array key, attribute or output
(`of`, `$k.field`) is an error naming the file, case and call, UNLESS the call (or the case's make) expects a refusal:
a case of an unknown name is a refusal case. Also errors: a `$k` used before it is named or named twice, a load of no
save, data whose count is not the shape's, an expectation with no check, a refusal with two match words, a column word
outside section 5, a file name used twice, more than 4,096 inline elements in one case (the function cases' bound).

## 7. The csmoke FORMAT NEEDED items, each: covered by which element, or not (and why those checks stay in C)

csmoke-c:
- M member case: covered (sections 3, 4).
- P properties: `same_as` (bits or tolerance), `finite`, `range`, `rows_sum`, `monotone`, `differs_from`: covered;
  "twin" (two makes give the same bits / digest): covered by a `make` call, `digest` and `same_as`. NOT covered:
  `count_of` equals another output's extent (`$b.shape[k]`): no arithmetic on shapes; stays C until a check needs it
  often enough to name.
- F fixture file: a file the case owns (`files`, `{case_dir}`): covered; a repository file the CORE reads (a rank
  file, a model archive path) is a text value with its repository path (runners run from the repository root, as the
  C does). NOT covered: expectations READ from an oracle file (`checks/oracle_fixtures/*.oracle`): the runner would need
  each oracle format's reader in nine languages; inline the values (under 4,096 elements) or keep the C.
- T text contains: covered for member outputs (`contains`). The function `verify_recipe`'s report (smoke_recipe.h) is a
  FUNCTION call: NOT covered here; it needs `contains` on the function cases' expectations (gen_function_schema.py,
  FOR thin7-core in the lane RESULT).
- S sparse arrays (CSR / CSC / COO): NOT covered: the sparse descriptor is a C interface form each language builds
  from its own sparse type (an adapter's conversion, tested per language), stays C.
- D device tensor steps (Session tensor ids): NOT covered: a tensor id is an output used as an INT value, and values
  cannot reference outputs (only states); stays C until a `{key, ref: "$k.field", kind: "int"}` value is added.
- G column conditions: covered (case `column`, per-expectation and per-refusal `column`).

csmoke-a:
- FORM M: covered; its `handles` for nested estimators: one nested estimator is a `{key, ref}` value (covered); an
  ESTIMATOR_LIST value is NOT covered (the handles array of `mojolearn_estimator_new_with_handles`); its fit's
  `x_steps`: covered (rank-3 X); `classes`: covered; `digest_twice`: covered (make + digest + same_as).
- FORM A sign-free: covered (`abs`).
- FORM R relations: equal to another output: covered (`same_as`); finite / in_range / rows_sum: covered. NOT covered:
  equal to a SLICE of another output, `less_than` another element (element-wise arithmetic between outputs).
- FORM S substring text or refusal: covered (`contains`, refusal `contains`).
- FORM H / EV (a function value of kind estimator, with values / refusal): NOT covered here (a function call);
  the function-with-estimator cases are gen_function_schema.py's form.
- FORM W walk flags (every method, every attribute): NOT covered: that is the generic E record's job (generated per
  estimator by gen_member_schema.py), not a hand-written case.
- FORM O oracle file: NOT covered (as F above).
- FORM D device list from the environment, files the library writes: NOT covered (environment-driven, multi-device).

csmoke-b:
- M1 member case (makes, on, refs, as): covered; the verify lanes' `fill` rules: NOT covered (data is literal).
- M2 refusals by text / prefix / contains / any / not_contains: covered, all five.
- P properties: finite, in_range, rows_sum, equal_to / not_equal_to (`same_as` / `differs_from`), same_as_call,
  in_set, determinism (two calls, `same_as`): covered. NOT covered: `canonical_labels` (relabel by first appearance).
- F files: text files covered; `bytes_hex` / safetensors files: NOT covered (text only).
- COL: covered.
- ORACLE: NOT covered (as F above).
- X-SUB (a function's text contains): function cases' form, NOT here.

Checks of the C interface itself (two-call sizing, NULL rules, short buffers, handle and lent lifetimes, error and
notice retrieval, ABI entries, export / import walks, sparse descriptors, dst dtype rules, hostile model files) stay in
C by design: they test the C calls, not the member.

## 8. Version 2 (lane cases2, 2026-12-09)

Version 2 is one vocabulary for member AND function checks: a member case may also call a public function (section
8.3), so every function check that needed a word the function-case form lacks (a device value, a dict, an estimator
argument, a shape-only or NaN or absent expectation, two calls compared) is a member case with a `function` call. Each
addition below is ONE token a runner implements in a few lines; there is still no per-case code.

**The words list.** Every normalized M record carries `"words"`: the sorted version-2 tokens the case uses (empty for
a version-1 case). A runner keeps the set of tokens it implements and FAILS a case naming a token it lacks ("a word
this runner does not implement: <t>"), so a partly updated runner never passes a case by ignoring a key. A version-2
key appears in a record only when the case uses it (a version-1 case's record is unchanged but for `"words": []`).

### 8.1 Values and construct values

| token | form (source) | normalized / C (member_cases_run.h) |
|---|---|---|
| `ref` (construct) | `{"param", "ref": "$k"}` | kind `estimator`, `ref`; the state's handle as `integers[i]`; the make goes through `mojolearn_estimator_new_with_handles` [mc_construct, mc_make] |
| `refs` | `{"param" \| "key", "refs": ["$a", "drop", "passthrough", ...], "names": [..]?}` | kind `estimators`, `refs`, `names` ([] a plain list); MOJOLEARN_VALUE_ESTIMATOR_LIST: `integers[i]` n, `handles[i]` the n handles (`drop` MOJOLEARN_HANDLE_DROP, `passthrough` _PASSTHROUGH), `texts[i]` the names joined by "\x1f" or NULL [mc_value_one] |
| `dict` | `{"key" \| "param", "kind": "dict", "dict": {"k": number \| bool \| text, ...}, "numeric_keys": bool?}` | `dict_keys` (texts), `dict_numbers` (a text item: "nan"), `dict_texts` ("" for a number), `numeric_keys`; MOJOLEARN_VALUE_DICT as capi/mojolearn_core.h lays it out: text keys joined by "\x1f" (then "\x1e" and the value texts joined by "\x1f" when any value is a text), `tuples[i]` the values; numeric keys: `texts[i]` NULL, `tuples[i]` the keys then the values |
| `array_value` | `{"key", "kind": "array", "tuple": [..], "cols": c?}` (a call value; classes= / exog= / W= keywords) | MOJOLEARN_VALUE_ARRAY: `integers[i]` the count, `numbers[i]` cols (0 a vector), `tuples[i]` the elements |
| `vector` | construct `{"param", "kind": "array", "value": [x, ...]}` with `cols` 0 or absent | a 1-D construct array (cols 0): already the C `cr_construct_values` form |
| `saved_bytes` (lane w777) | construct `{"param", "saved": "$blob"}` | kind `saved`; the bytes an earlier `save` or `damage` of the case answered, given to a named constructor as MOJOLEARN_VALUE_ARRAY of byte values (`LanguageModelTrainer.from_checkpoint_bytes`'s `encoded`) [mc_construct] |
| `construct_lists` | construct kinds `integers` / `texts` (`value` a list) | MOJOLEARN_VALUE_INTEGERS / _TEXTS as the call values lay them out |
| `from` | `{"key", "from": "$k.field", "kind": "int" \| "float" \| "integers" \| "tensors"}` | a value read from an earlier output (a session's tensor id; a count): int / float its first element; integers its elements (int64); tensors MOJOLEARN_VALUE_TENSORS (`integers[i]` n, `handles[i]` the ids) |

A call value's key may be a method `param` OR one of its `inputs` names (`classes`, `exog`, `lengths`: the method
keywords of ABI 11). A key is given once, but for `tensors` read `from` earlier answers: given again it joins the list the
key already holds, in the order written, and the call is sent ONE list (`{"key": "inputs", "from": "$a.result", "kind":
"tensors"}` twice is a list of two). A function's outputs are named as its schema names them (`linalg.inv`'s is `ainv`),
their parts after a dot; the generator refuses any other name.

### 8.2 Arrays

| token | form | meaning |
|---|---|---|
| `bits` | `{"key", "dtype", "shape", "bits": ["3f800000", ...]}` | each element's stored bytes as one hexadecimal word of 2 x its byte size digits, most significant digit first (F32 8 digits, F64 / I64 16, a complex element two words); exact data no decimal can carry (float32 oracle words, int64 past 2^53) |
| `fill` | `{"key", "dtype", "shape", "fill": {"rule", ...}}` | data GENERATED by a named rule (below), not listed: a case may exceed 4,096 elements this way (at most 1,048,576 generated elements a case) |
| `reshape` | `{"key", "ref": "$k.field", "shape": [..]}` | an earlier output passed with another shape of the same element count |

Fill rules (the closed list; every runner computes them in float64 with each operation rounded on its own: no fused
multiply-add, so the words agree in every language; then each element is converted to the array's dtype as a literal
element is):
- `arange` `{start, step}`: element i is `start + i * step`.
- `linspace` `{start, stop}`: n the element count; `d = (stop - start) / (n - 1)`; element i is `start + i * d`, the last
  is `stop` (n = 1: `start`).
- `lcg` `{seed, lo, hi}`: the MINSTD generator, exact in a float64: `x0 = seed` (1 .. 2147483646), `x(k+1) = 48271 *
  x(k) mod 2147483647`; element i uses `x(i+1)`: a float dtype `lo + (hi - lo) * (x / 2147483647)` (three rounded
  operations: the division, the product, the sum); an integer dtype `lo + x mod (hi - lo + 1)`.
- `tile` `{values}`: element i is `values[i mod len]`.
- `repeat` `{values, times}`: element i is `values[(i div times) mod len]`.
A formula of a transcendental function (sin, exp) is NOT a rule: libraries round it differently, so its words are
given as `bits` (printed once by a program, never typed by hand).

### 8.3 Calls

| token | form | does (C) / answers |
|---|---|---|
| `function` | `{"function": "fft.fft", "values", "arrays", "as", "expect", "refusal", "states"}` | `mojolearn_function_find`, then `mojolearn_function_call` with every array in the block (ranked as given), no dst, a RESULT asked; answers each visible SCALAR output by name (from the values buffer) and every RESULT field [mc_function] |
| `result` | `{"result": "kernel_"}` | `mojolearn_estimator_result`: the RESULT of a handle-valued attribute (its fields by name, `family` among them) |
| `states` | on a method / function / result / get_params call (the last: an estimator parameter's state): `"states": [{"of": "field", "at": i, "as": "$s"}]` | take state outputs as states of the case: a RESULT with a `family` field: handle `field[at]`, family `family[at]`; else the field's int64 pairs: family `field[2 at]`, handle `field[2 at + 1]`; the class by `mojolearn_estimator_class`; freed at the case's end, also when a later call fails. THE ONE FORM of binding a state a call returns (lane w632): a function's state output (kind `state`, one state as its `[family, handle]` words: read_h5ad's `adata`, import_model's `program`) is taken here, never by the call's `as` (which names its answer); the reader refuses `as` on a function that answers only states, `on` naming a call's answer, `states` naming an output that is no state, and (audit w632a) a served function call that leaves one of its new states (kind `state`) untaken, which the replay would never free; a default-settings case taken from such a call keeps its `states` |
| `training_digest` | `{"training_digest": true}` | `mojolearn_member_training_digest`: `digest` (text) |
| `get_param` | `{"get_param": "key"}` | `mojolearn_estimator_get_param`: `kind`, `number`, `integer`, `handle` (numbers) and `text` |
| `framework` | `{"make": {"framework", "model", "mode", "construct"}}` | `mojolearn_estimator_new_framework` |
| `ctor` | `{"make": {"estimator": "SCVI.load", ...}}` (an entry whose manifest names `"constructs"`) | the state's class is the core's answer (`mojolearn_estimator_class`), never the constructor's name; the generator checks later calls against the `constructs` class |
| `damage` | `{"damage": "$blob", "truncate": n, "as": "$bad"}` or `{"damage": "$blob", "flip": k, "mask"?, "after"?, "last"?, "as": "$bad"}` | a copy of the saved bytes `$blob` (a `save`'s or a `state_save`'s) cut to the bytes before offset n, or with the byte at offset k exclusive-ored with `mask` (1 .. 255, default 255; a list of them: the bytes from k on, one mask a byte); the offset counts from the first byte, a negative one from the end, or from the end of the first occurrence of the text `after` (with `"last": true` of its last one: a ZIP member's name in the archive's directory, whose checksum starts 30 bytes before the name); answers `length` and the bytes for a later `load` / `state_load`, whose `refusal` states the words. The library is not called; an offset outside the bytes, or a text they do not hold, fails the case [mc_damage] |
| `import_parts` | `{"import_parts": true, "on"?, "arrays": [{"key", "dtype", "shape", "data"}, ...]}` | the state's saved parts (src/core/saved_parts.mojo) handed over in order, each array one row, through `mojolearn_member_import`, as the load of a state blob hands them: what a state holds only after a run no case can make (a Coordinator's events) is given, then read, saved and loaded; answers nothing, or the state's refusal [mc_import_parts] |

A case's `calls` may be empty when it names an estimator and no refusal: the make alone must succeed (`make_only`).

### 8.4 Expectations

Selection and transformation, applied in this order before every check of the expectation except `dtype`, `shape`,
`bits`' element size and `absent` (which read the output as stored):

| token | meaning |
|---|---|
| `at` | `[i, ...]`: these flat elements (negative counts from the end) |
| `row` | `r`: the r-th slab of the first axis (rank 1: the element r) |
| `col` | `c`: rank 2, the c-th element of every row (with `row`: one element) |
| `apply` | one of `exp log sqrt neg abs sum sum_rows mean count count_nonzero argmax_rows sort_rows transpose` (sum / mean / count / count_nonzero answer one element; sum_rows / argmax_rows one per row of a rank-2 output; sort_rows sorts each row ascending; transpose swaps a rank-2 output's axes) |

Checks added:

| token | passes when |
|---|---|
| `bits` | `["3f800000", ...]`: the selected elements' stored bytes are these words (as section 8.2) |
| `nan` | `true`: every selected element is NaN |
| `absent` | `true`: the call answers no output of that name (alone: no other check) |
| `count` | `n`: the selected element count |
| `partition` | `[labels]`: the elements group the positions exactly as these labels do (equal here iff equal there: labels up to renaming) |
| `distinct` | `true`: no two selected elements are equal |
| `not_in` | `[..]`: no element equals one of these (tolerance / rtol as in_set) |
| `less_than` / `at_most` | `"$k.field"`: each element < / <= (+ tolerance) the other side's |
| `ratio_to` + `ratio` | each element divided by the other side's is `ratio` within tolerance + rtol * \|ratio\| |
| `shape` extent `-1` | any extent on that axis (a partial shape) |

The OTHER side of a relation (`same_as`, `differs_from`, `less_than`, `at_most`, `ratio_to`: at most one of them when
any `ref_*` key is given) is made in ONE ORDER (member_cases_run.h `mc_other_side`; audit w530-t17a): first the
selection `ref_at` / `ref_row` / `ref_col`, then `ref_apply` on what was selected, then `ref_scale` a and `ref_shift` b
(each element `a * g + b`, two rounded operations), then `ref_plus` / `ref_minus`, then `ref_times` / `ref_over`
(each `"$k.field"`, element by element; a field of ONE element is broadcast). The fields that `ref_plus`, `ref_minus`,
`ref_times` and `ref_over` name are read whole: no `ref_*` selection applies to them, so their element count is the
selected side's (or one). Cases that fail if the order were different: t17_rsf_oob_one_draw (`ref_apply` sum before
`ref_scale` / `ref_shift`), t17_garch_resid_zero_mean (`ref_plus` before `ref_over`: (y + y) / v is twice
std_resid_, where y + y / v is not). A side of ONE element is compared with every element of the other (broadcast).
`{case_dir}` is replaced in an
expectation's `text` and `contains` / `not_contains` words. A `values` word "nan" matches any NaN.

### 8.5 Refusals and files

| token | meaning |
|---|---|
| `or_served` | `true` on a refusal: the call may be refused (then its words must match) OR served (then its expectations are checked): what a build may or may not serve (an optimizer, a fast digest) |
| `contains_all` | `contains` given as a list: every phrase is in the words |
| `hex` | a case file `{"name", "hex": "00ff..."}`: its bytes (a safetensors file, a binary model file) |

### 8.6 Generator rules added

An unknown function (not in the manifest's `functions` by path), function keyword or function array is an error unless
the call expects a refusal; an array the method does not declare is admitted in a call that expects a refusal; a fill
rule outside 8.2, a bits word of the wrong length, `bits` beside `apply`, two selections of one side (`at` with
`row` / `col`), a `ref_*` key with no relation or with two, an `apply` word outside 8.4 and `absent` beside another
check are errors. The 4,096-element bound counts inline elements only (data, bits, expectations); generated elements
are bounded by 1,048,576 a case.

## 9. Every FORM NEEDED item of wave 5: covered by which element, or not (and why)

csmoke2-a: FN-REL-FN (log / exp / sqrt between outputs): `ref_apply`. FN-SLICE: `row` / `col` / `at` and `ref_row`.
FN-LESS: `at` + `less_than` + `ref_at`. FN-CONSTRUCT-REF: construct `ref` (and `refs` for lists). FN-FRAMEWORK /
FN-GET-PARAM: `framework`, `get_param`. FN-ENV (MOJOLEARN_SMOKE_DEVICES lists): NOT covered, an environment-driven
multi-device run is not a member check. FN-FILE-WRITTEN: covered by the later call that reads the file at its
`{case_dir}` path (its success is the check). FORM W walk: NOT covered by design (the generic E record's job).
FN-METRIC (score = a metric of the own predict): a `function` call of the metric (metrics.accuracy_score / r2_score)
on `$p.<output>` and the literal y, then `same_as`. FN-ELEMENT: `at`. FN-REL-ARITH: score - offset: `ref_minus`;
A X - B and orthogonality: a `function` call of the public linalg product where one exists, else NOT covered (matrix
arithmetic in nine runners is not one token). FN-COLUMN-OF: the selected columns of a literal X are written as
`values`. FN-FILL: `fill` (arange / linspace / lcg / tile / repeat); a sin()-built series: `bits` once printed (RUN
OWED, not typed). FN-MAKE-ONLY: empty `calls`. FN-RANGE-GROUP: `at` / `row` + `range`. FN-HANDLE-RESULT: `result` +
`states` (handles); TEXT attributes were version 1. FN-EITHER: `or_served`.

csmoke2-b: CREF: construct `ref`. CTOR: `ctor`. FILL: `fill`; aa_series (a float32 recurrence of its own): `bits` once
printed. TENSOR: `from` (a tensor id as an INT / TENSORS value). BINFILE: file `hex`. R2-OF / ACCURACY-OF: `function`
+ `same_as`. ARGMAX: `ref_apply: argmax_rows`. ELEMENT: `at`. TDIGEST: `training_digest`. UNDECL: admitted when the
call expects a refusal; a served undeclared array is a manifest defect (reported, not a form). BROADCAST: `row` +
`same_as` (one expectation a row). SCALED: `ratio_to` + `ratio`. VECTOR: `array_value`. BITS: `bits`. CONCAT /
ARITH: `at` + `same_as` + `ref_plus`. TRANSPOSE: `ref_apply: transpose`. COUNT / COUNT-OF: `apply` / `ref_apply`
`count` / `count_nonzero`. RELATION / CANONICAL: `partition`. ROW-AT-MOST: `apply: sum_rows` + `range`. MAKE-ONLY:
`make_only`. CONSTRUCT-INTEGERS: `construct_lists`. SUM: `apply: sum`. STATE-OUT: `states`. BYTES-VALUE: NOT covered
(one check, smoke_p3lm1: a BYTES value carries per-item lengths through `handles`; stays C). NOT-IN: `not_in`.
PREFIX / SUFFIX: `contains` with `{case_dir}`. DICT: `dict`. FORMULA: `ref_scale` / `ref_shift` (aic = -2 n score +
2 k), `ref_apply: log`. SHAPE-PARTIAL: shape extent -1. INPUT-KEYWORD: a call value keyed by an input name
(`array_value` / integers / texts). SET-PER-ROW: `apply: sort_rows`. REF-RESHAPE: `reshape`. ORACLE: NOT covered by
design (values read at run time from a file by each format's reader); inline when small, `bits` when printed. X-SUB:
`function` + `contains`. POSITIONAL (unnamed block arrays): NOT covered, a C interface form. ESTIMATOR_LIST: `refs`.
UNKNOWN-METHOD: version 1 (a refused call may name an unknown method).

csmoke2-c: 1 `bits`. 2 construct `ref` + `ctor`. 3 `vector`. 4 the pairs fields `"<j>.0"` / `"<j>.1"` are admitted
as `of` of a method whose manifest outputs are train / test. 5 `fill`. 6 `at` / `row` / `col`, `apply`, `partition`,
`distinct`, relations. 7 `bits` (I64). 8 `dict`. 9 `function` + `contains`. 10 `array_value`; the grid entry and a
RESULT attribute: `result`. 11 `contains_all`.

checks-fn: device word: a `function` call with the `device` str value. 37 out= success: NOT covered (the caller's out
buffer is the C interface's dst form; a native check). Shape / dtype only: `function` + `shape` / `dtype`. Dict
values: `dict`. An estimator handle argument: `function` with a `ref` value. NaN expectations: values "nan". Random
fixtures (numpy draws): NOT covered as such (a numpy stream is not reproducible elsewhere); a case uses its own `lcg`
data with property checks. Two calls compared: two `function` calls + `same_as`. Over the element limit: `fill`.
Mode: the case `column` word. Absent output: `absent`. NaN as a value: a value number "nan" (version 1). Properties
over outputs: `apply` (sum) and relations.

mojo-audit: a NUMBERS value is capped at 4,096 doubles by the core entry; a case passes a longer list as an
`array_value` (not capped).
