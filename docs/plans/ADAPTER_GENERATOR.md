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
     `filled_all`, `follows`, adapters4's `by_key_outputs` / `item_list_outputs`), `constants` (`full` name), `words`
     (the core's words, versions, list words), `verify` (the verify tables, or None), and the conformance data as given.
   - adapters4's forms: an output's `fields_by_key` (one RESULT field per key: a map in every language), an array's
     `held_by` (another object's held arrays first in the block), a method's `output_dtype_from_block` (a typed
     language returns its dynamic array), `rich_positional_order` / `rich_unused`, `keyword_input_types`.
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
| MATLAB | `matlab_template.MATLAB_RULES` | `input_word` only (adapters4: its rank-3 X, admit, check and fitless rules are the shared ones now) |
| Julia | `julia_template.JULIA_RULES`, `JULIA_BUFFER_RULES`, `julia_method_reason` | none in the shared keys; its fit and methods by its own runtime rule (a reading of the method plan; the buffer runtime's words through `plan.buffer_method_reason`) |
| Mojo | `mojo_template.MOJO_RULES` (through `plan.offered_plans`) | `x_commas` (1,): its generated methods take X as a rows x cols list (a rank-3 X has no argument there yet); `Member.call_named` serves some methods the shared rule leaves (its own reason function over method plans) |
| R | `r_template.R_PERSISTENT_RULES` | the persistent runtime's inputs and words, through `plan.buffer_method_reason` |
| Go, C++, Rust | OFFER_RULES through `plan.method_left_reason` / `estimator_left_reason` (Go's selection is `go_offered`) | the same rule, plus each runtime's own reading of the forms it serves (admit, RESULT) over method plans; language idiom only otherwise |
| Python | `python_method_reason`, `python_estimator_reason` (readings of method / estimator plans) | its fit may take no X; every call form served; `python_positional`, flags and ragged forms read from the method plan |

## Differences between adapters (found converting MATLAB and Julia; CLOSED by lane adapters4, 2026-12-08)

1. A class with no fit of its own: CLOSED. One rule (`OFFER_RULES["fitless"]` "rich", and offer's `estimator_reason`):
   predict-only, a named constructor's class, or a family with a method of the rich form. (Before: offer.py's reading
   took admit families only, Julia / R / Lean the rich ones, MATLAB none.)
2. The rich block's positional order: CLOSED. `rich_positional_order` (an admit method's `admit_order`, any other's
   `positional_order`: Python's positions) with `rich_unused` (an unused name keeps its slot, a value given there is
   dropped by the runtime) in Julia, R and MATLAB. (Before: Julia / R left unused names out, shifting later slots, and
   added trailing arrays.)
3. Input aliases: CLOSED. Every alias of an input (`input_aliases`) in MATLAB, Julia and R.
4. A fit's keyword arrays: CLOSED. `plan.KEYWORD_ARRAY_DTYPES` (the four core reals, passed as given; the core casts
   once) in MATLAB, Julia and R.
5. A function's out= value and C-only parts: CLOSED. One filled reading (`filled_all`; the public-only `filled` is
   deleted: they never differed). out= stays out of MATLAB as a LANGUAGE LIMIT: a MATLAB array is a value, no function
   writes into the caller's array, so the output is returned.
6. Methods: CLOSED. A rank-3 X is the shared rule (Go, C++, Rust, Julia, R, MATLAB, Python pass MOJOLEARN_X_STEPS);
   MATLAB judges admit methods by output kinds and reaches `check` through the top-level check function as every
   language but Python's runtime method. Mojo keeps a matrix X (`MOJO_RULES`): its generated methods take X as a rows x
   cols list; a rank-3 X goes through `Member.call` with `MemberMatrix.steps` (owed: a `steps` argument).
7. Keyword input value words: CLOSED. `plan.KEYWORD_INPUT_WORDS` / `keyword_input_types` (classes "integers|array"),
   a keyword input added unless a param has its name, in MATLAB, R and Julia.

## Adding a language

1. Write the runtime (hand-written: load the library, check ABI and schema hash, values and arrays in and out,
   errors, finalizers).
2. Write `tools/ops/adapter_templates/<lang>_template.py` with `LANG` and
   `render(manifest, conformance, function_conformance=None)`: call `plan.build_plans`, then render the plans. If the
   language offers a different set, define its rules table (`dict(plan.OFFER_RULES, ...)`) and list the differences
   in its docstring.
3. Register it in `tools/ops/gen_adapters.py` `TEMPLATES` and add `tools/tests/test_gen_template_<lang>.py`.

## What a template writes for one name

A generated wrapper is its signature, its doc and one call with the name's data; whatever has the same shape for every
name is one hand-written helper of that language's runtime. The helpers a template writes calls to:

| language | a function's wrapper | the helpers (hand-written) |
|---|---|---|
| Rust | its doc, `pub fn` with `call_of!`, one `call_builder!` row per optional argument, its cell | `runtime.rs` `call_of!`, `call_builder!`, `held_setters!`, `held_methods!`, `members!`, `setters!`, `estimator_type!`; `objects.rs` `held_object!` |
| C++ | its params struct (a line per field), its doc, one line: its table and `run` | `mojolearn.hpp` `FunctionTable::run`, `run_lists`, `ArrayList`, `with`, `pack_fields` |
| Go | its doc and one `call`; an exported function per option (Go has no default arguments); its data a `var` line | `runtime_admit.go` `errOf`, `admitWord`, `admitState`, `admitValue`, `admitArray`, `admitOutput`; `runtime_objects.go` `answeredCall`; the mixins |
| MATLAB | a file: its signature, its help, its entry (read once) and one call | `Model.m` `call_function`, `apply_method`; `+internal/ml_held.m`, `ml_object.m` |
| Python | its `def` and one `_function_call`; its docstring the names of its rows of the file's doc table | `_runtime.py` `_function_call`, `_doc_reader`, `_doc_writer`, `_set_docs` |

A helper is resolved when the package is compiled or loaded: none adds a lookup to a call. Generated text is STABLE: a
name's lines depend on its own description alone. No row is numbered by its place among all names, no list of all names
is wrapped, no column is aligned across names.

## Adding a form

1. Add the decision to `plan.py` once: a new key of the method, attribute, estimator or function plan (computed
   from the manifest entry, with a default when the key is absent), and a case for it in `tools/tests/test_gen_plan.py`.
2. In each renderer, add the one function that writes the new key in that language. A renderer that cannot write it
   yet leaves the method out with a reason (a rules table entry), never a crash.

## Status (lane plans, 2026-12-07)

Converted, all nine generated adapters' templates: MATLAB, Julia, Mojo, R, Go, C++, Rust, Python (and the citation
template, which reads no entry). Each `render` calls `plan.build_plans` once and passes plans down; helpers a test hands a
raw manifest or entry build its plan first (`plan.plans_of`, `plan.method_of`, ...). offer.py remains a shim only because the
generated header line (`plan.header_lines`) names it and this lane changed no generated byte; the next lane allowed
to change generated text points that line at plan.py and deletes offer.py.

Converting a template: every read of a manifest entry becomes a read of its plan. A plan key that stores None for an
absent manifest key breaks a template's `.get(key, default)` with a non-None default: replace each such read with the
plan's own decided key (for example an output's `kind_word` for `o.get("kind", "array")`), never `.get` on the plan.
