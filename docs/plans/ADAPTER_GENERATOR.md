# The adapter generator: call plans and renderers

`python3 tools/ops/gen_adapters.py` writes every language adapter's generated files from the manifest
`capi/mojolearn_api.json` (and the conformance cases). `--check` reports any committed file that differs from what the
manifest gives.

## The two layers

1. **Plans** (`tools/ops/adapter_templates/plan.py`). `build_plans(manifest, conformance, function_conformance)` reads
   the manifest once and gives plain data, no text of any language:
   - `estimators`: one plan per entry, in manifest order: construction (params with value word, default,
     required, reading, keyword-only, lent, delivered_by), every method and attribute plan, `constructs` (a named
     constructor's class and method), `held` (arrays kept by the construction and the method they are delivered to),
     `dict_delivered`, `reason` (the shared offer reading, used by the conformance files).
   - each method plan: `call_form` (self / rows / scalar / result / names / admit), `positional_all`,
     `positional_order`, `admit_order`, `inputs`, `keyword_inputs`, `arrays` (the C54 block, `block_dtypes`),
     `keyword_arrays` (params sent in the block), `outputs` (`kind`, `kind_word`, `kind_name`, `text`, `dtype`),
     `input_aliases`, `held_names`, `result_object_attributes`, `sparse_output`, `hidden`, `protocol`, `public`.
   - each attribute plan: its marks (list, state, self, text, ragged, dict keys, compose) and `answer`, the presented
     form when it is not a plain read.
   - `functions` (`public_arrays`, `public_params`, `positional`, `signature_positional`, `rank_code` per array,
     `filled`), `constants` (`full` name), `words` (the core's words, versions, list words), `verify` (the verify
     tables, or None), and the conformance data as given.
   Every plan key is always present, so a renderer indexes a plan without defaults of its own. A plan entry is the
   manifest entry's keys as stated with the plan's keys over them (one overlay rule, `plan._over`): facts no rule
   decides (a method's `python_tuple_keyword`, an estimator's `named_ctors`) pass through; where the plan decides a
   key, the plan's normalized value wins (a flag a bool, a list a list, a name "" when absent).
2. **Renderers** (`tools/ops/adapter_templates/<lang>_template.py`). A converted template calls `plan.build_plans`
   once in `render` and reads only plans; it writes its language's syntax and decides only its language's idiom
   (names it may not use, literal forms, file layout).

## Per-language exception tables

What a language offers differently is data, in its own table, handed to the shared rules
`plan.method_left_reason(method_plan, rules)` and `plan.estimator_left_reason(estimator_plan, rules)`.
`plan.OFFER_RULES` is the shared reading (the one offer.py applied). Its keys:

| key | meaning |
|---|---|
| `inputs` | the inputs the runtime passes (others make the method not offered) |
| `input_word` | the reason's words for such an input |
| `x_commas` | the X shapes passed, as the shape's comma count (1: a matrix; 1, 2: a matrix or rank 3) |
| `x_word` | the reason's words for another X shape |
| `check_is_function` | an estimator's `check` is the top-level check function, not a method |
| `admit_kinds` | an admit method is judged by its output kinds (and not by its inputs) |
| `fitless` | which class is offered without a fit: "admit" (a predict-only class, a named constructor's class, a family whose methods include an admit method), "rich" (the same with any method of the rich form), None (none) |

`estimator_left_reason(ep, rules, method_reason)` also takes the language's own reading of the fit when it has one.

Tables today:

| language | data | differs from OFFER_RULES |
|---|---|---|
| MATLAB | `matlab_template.MATLAB_RULES` | `x_commas` (1, 2) and its words; `input_word`; `check_is_function`, `admit_kinds` False; `fitless` None |
| Julia | `julia_template.JULIA_RULES`, `JULIA_BUFFER_RULES`, `KEYWORD_ARRAY_DTYPES`, `julia_method_reason` | `fitless` "rich"; its fit and methods by its own runtime rule (a reading of the method plan; the buffer runtime's words through `plan.buffer_method_reason`); keyword arrays sent as F32/F64/I32/I64 |
| Mojo | `mojo_template` (OFFER_RULES through `plan.offered_plans`) | none in the offer; `Member.call_named` serves some methods the shared rule leaves (its own reason function over method plans) |
| R | `r_template.R_PERSISTENT_RULES` | the persistent runtime's inputs and words, through `plan.buffer_method_reason` |
| Go, C++, Rust | OFFER_RULES through `plan.method_left_reason` / `estimator_left_reason` (Go's selection is `go_offered`) | the same rule, plus each runtime's own reading of the forms it serves (admit, RESULT) over method plans; language idiom only otherwise |
| Python | `python_method_reason`, `python_estimator_reason` (readings of method / estimator plans) | its fit may take no X; every call form served; `python_positional`, flags and ragged forms read from the method plan |

## Differences between adapters (found converting MATLAB and Julia; left as they are, as per-language data)

1. A class with no fit of its own: offer.py's reading offers predict-only classes, named constructors' classes and admit
   families; Julia offers the same with any rich method; MATLAB offers none of them (they are "no fit method" there).
2. The rich block's positional order: MATLAB takes positional + Python's positional keywords without the variadic arrays
   (`positional_order`); Julia takes positional without the unused names, then the non-variadic arrays
   (`block_positional_order`).
3. Input aliases: MATLAB passes every alias of an input (`input_aliases`); Julia only an input's single alias
   (`input_names_items`).
4. A fit's keyword arrays: MATLAB's block states no dtype (read as F32); Julia's states F32/F64/I32/I64.
5. A function's out= value and C-only parts: MATLAB drops both (`public_params`, `public_arrays`, `filled`); Julia
   keeps out= as a keyword written in place and fills from every array and value (`filled_all`).
6. Methods: MATLAB passes a rank-3 X, judges an admit method by its inputs, and offers an estimator's `check` as a
   method; offer.py's reading passes a matrix X only, judges admit methods by output kinds, and leaves `check` to the
   top-level check function.
7. Keyword input value words: MATLAB's `classes` is "array|list", Julia's "integers|array"; MATLAB adds a keyword
   input unless a param has its name, Julia unless a param of a special value type has it.

## Adding a language

1. Write the runtime (hand-written: load the library, check ABI and schema hash, values and arrays in and out,
   errors, finalizers).
2. Write `tools/ops/adapter_templates/<lang>_template.py` with `LANG` and
   `render(manifest, conformance, function_conformance=None)`: call `plan.build_plans`, then render the plans. If the
   language offers a different set, define its rules table (`dict(plan.OFFER_RULES, ...)`) and list the differences
   in its docstring.
3. Register it in `tools/ops/gen_adapters.py` `TEMPLATES` and add `tools/tests/test_gen_template_<lang>.py`.

## Adding a form

1. Add the decision to `plan.py` once: a new key of the method, attribute, estimator or function plan (computed
   from the manifest entry, with a default when the key is absent), and a case for it in `tools/tests/test_gen_plan.py`.
2. In each renderer, add the one function that writes the new key in that language. A renderer that cannot write it
   yet leaves the method out with a reason (a rules table entry), never a crash.

## Status (lane plans, 2026-12-07)

Converted, all nine generated adapters' templates: MATLAB, Julia, Mojo, R, Go, C++, Rust, Python (and the citation
template, which reads no entry). Each `render` calls `plan.build_plans` once and passes plans down; helpers a test hands a
raw manifest or entry build its plan first (`_plans_of`, `_method_of`, ...). offer.py remains a shim only because the
generated header line (`plan.header_lines`) names it and this lane changed no generated byte; the next lane allowed
to change generated text points that line at plan.py and deletes offer.py.

Converting a template: every read of a manifest entry becomes a read of its plan. A plan key that stores None for an
absent manifest key breaks a template's `.get(key, default)` with a non-None default: replace each such read with the
plan's own decided key (for example an output's `kind_word` for `o.get("kind", "array")`), never `.get` on the plan.
