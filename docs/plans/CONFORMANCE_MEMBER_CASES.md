# Member cases: one member-level case form for every language's conformance runner

Lane cases-m, 2026-12-09. Plan `docs/plans/WAITING_ON_2026-12-09.md`; the three csmoke lanes' "FORMAT NEEDED"
sections (`~/mojolearn-evidence/briefs-20261209/csmoke-{a,b,c}-RESULT.md`) are what this form answers.

The shared case file `src/capi/tests/conformance.cases` carried only plain function calls (X records) and the generic
per-estimator records (E). The 87 hand-written C smoke headers check members: an estimator made by name, fitted, its
methods called, its attributes read, its state saved and loaded, each answer compared. A **member case** writes such a
check as data, once, and every language's runner replays it with one small fixed interpreter.

## 1. Where cases live

- Source: `src/capi/tests/member_cases_<lane>.json`, hand-written, one per lane (as `function_conformance_<lane>.json`).
  `{"source": <where the cases come from>, "note": <optional>, "cases": [CASE, ...]}`.
- Line form: one **M** record per case in the generated `conformance.cases`, counted in its header (`# count M <n>`).
  `tools/ops/conformance_cases.py` (`member_case_files`, `member_records`) reads every source file, checks it against
  the manifest `src/capi/mojolearn_api.json` and writes the record NORMALIZED (every key present, every array's shape and
  destination stated), so a runner applies no default and no per-case code.
- Runner: `src/capi/tests/member_cases_run.h` (C, `capi_smoke member`); the reference for the other eight runners.

## 2. One vocabulary

Every word below already exists in one of the case forms, or widens one of them:

| element | comes from |
|---|---|
| construct values `{param, kind, value, cols}` | conformance.json's E records / estimator cases (`cr_construct_values`) |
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
`MOJOLEARN_X_STEPS(t)`; a TEXT array is its n texts back to back, each NUL-ended (rows n, cols 1). A fit whose `y`
input is class codes gets `classes` = -1 (MOJOLEARN_CLASSES_LABELS: the core encodes the caller's labels) unless the
call states `classes`. Every input array stays alive until the case ends (the header's BORROWED INPUTS rule).

A value `{key, ref: "$k"}` is `MOJOLEARN_VALUE_ESTIMATOR` with the state's handle as its integer.

## 5. Expectations and refusals

`expect`: a list; each states `of` (an output name; `""` the call's one output: a RESULT's one public field, or
`value` when it kept none) and at least one check. A check fails the case with its lane, name, call index and op.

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
