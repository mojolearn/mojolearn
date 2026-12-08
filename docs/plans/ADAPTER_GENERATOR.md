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
   Every key is always present, so a renderer indexes a plan without defaults of its own.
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
| `fitless` | a predict-only class, a named constructor's class and an admit family are offered without a fit |

Tables today:

| language | table | differs from OFFER_RULES |
|---|---|---|
| MATLAB | `matlab_template.MATLAB_RULES` | `x_commas` (1, 2) and its words; `input_word`; `check_is_function`, `admit_kinds`, `fitless` all False |
| others | not yet converted | they still read offer.py (now a shim over plan.py), so they apply OFFER_RULES or their own reading inline |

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

Converted: MATLAB. Not yet converted (still read the manifest themselves, through offer.py): Julia, Mojo, R, Go, C++,
Rust, Python. offer.py is a shim re-exporting plan.py's rules for them; delete it when the last one is converted.
