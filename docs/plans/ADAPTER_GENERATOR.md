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

## A number or an array (`or_number`)

An array argument that also takes one number (an orbit's `mu`: the schema's `"or_number": true` beside the number in
`"default_python"`, a literal or a public constant's name) is one argument in every language:

- `plan.build_plans` states the number (`"number"`). In Python, Julia, R and MATLAB the argument takes both under its one
  name; R shows the number as the default and sends nothing for it.
- `plan.language_plans(LANG, ...)` gives a language of `plan.TYPED` (C++, Go, Rust, Lean) the named number at its place in
  the signature, with its default (`numbers_named`); the function's plan lists such names in `"numbers"` and the parameter
  holds the array's entry in `"array_form"`. The array is offered beside it: C++ in the same field (`Value::array_item`),
  Go `<Option>Array`, Rust `<name>_array`, Lean in the same `Arg`. The Mojo adapter's call takes the named value or the array
  under its key (`functions_generated.mojo` `number_arrays`).
- Each runtime sends a number as an array of rank 0, among the arrays, and nothing for a default left as it is.
- A C program names the number (`mojolearn_function_call`'s values) or passes the array. The core lends a named number to
  the function as its array of rank 0 (`core/function_call.mojo` `function_numbers_split`): the row's `or_number` is in the
  call layout, and `FunctionPlan.straight`, decided once per function, keeps every other function's call as it was.

An optional array that a function gains after a release (`pde.heat`'s `coefficient`, `linalg.eigh`'s `b`) is marked
`"by_name": true`. C++ and Go (`plan.POSITIONAL`) give optional arrays their places among the positional arguments, so there it
would change every call already written: by the same form it is a field of the parameters (C++) or its own option (Go).

`tools/tests/test_gen_numbers_named.py` holds the generated forms; the forms tests hold one function of each form.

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

A language is five things. Everything else (what is offered and why not, defaults, call forms, documentation facts, the
forms test's and the cross-language test's cases, the catalog's views) is generated from the plans.

1. **A small native runtime**, hand-written: load the library, check its ABI and schema hash, values and arrays in and
   out, the core's errors as the language's, finalizers. It decides nothing about any operation.
2. **A language description**: data, no code (the table below).
3. **A syntax renderer**, `tools/ops/adapter_templates/<lang>_template.py`: `LANG` (in `plan.TYPED` when its compiler tells a
   number from an array),
   `render(manifest, conformance, function_conformance=None)`, `view_entries(plans)` and `describe_view(entry)`. It
   spells the plans in the language and decides only what is its syntax. Register it in `gen_adapters.py` `TEMPLATES` and
   `check_tiers.py` `TEMPLATE_ADAPTER`.
4. **A package description**: the row of `gen_catalog_languages.py` `LANGUAGES` (name, title, template, package, install
   command, file extension), its words in `descriptions.py` (`INTERFACES`, `GUIDES`, `DEPLOY_TARGETS`), and the
   package's own files (its manifest, README and licence).
5. **The adapter's tests**: `tools/tests/test_gen_template_<lang>.py` for the renderer, the hand-written forms test over
   the stand-in library with its unit in `adapter_forms.sh` (the typed one is generated), and the install check.

The fields of a language description, each a table or a constant of its template, read by the shared piece named:

| field | what it says | read by |
|---|---|---|
| `LANG` | the language's word | everything |
| `<LANG>_RULES` | what it offers otherwise than `plan.OFFER_RULES` (keys above) | `plan.method_left_reason`, `estimator_left_reason`, `offered_without_fit` |
| `names.RESERVED`, `RENAME_SUFFIX`, `ESCAPES`, `LEAD`, `SCOPE_JOIN` rows | its reserved words and how a name that meets one is written | `names.ident`, `renamed_note` |
| `RUNTIME_NAMES` and the like | the names its runtime holds | `names.take`, `NameClash` |
| `COLUMN_DOC` | the sentence beside `device` and beside `numeric_mode`, one `%s` each | `plan.column_doc` |
| `METHOD_NOTES` | a sentence for each thing a method also takes: `x_table`, `x_rank4`, `fit_keywords_of` (one `%s`), `label_sets`; one it lacks is not said | `plan.method_notes` |
| the table sentences | what is said where X may be a table of texts, or of numbers | `plan.table_x` |
| a control character's escape | `\x%02x`, `\u{%x}`; a language with other rules writes its own literal | `plan.quoted` |
| the literal, the head of a function, a parameter's name | patterns that read its emitted text (for a language whose compiler accepts an unread parameter) | `unread.unused` |
| the row of an expected line | how it writes a head with its parts | `forms_expect.expected` |
| `VIEW` | what holds for every operation: import, arrays, settings, answers, errors, lifetimes, statements (`views.WORDS`) | `views.line`, `views.program` |

### What the renderers share

One place each, never a copy in a template. A difference between two languages is a field of the description or a defect.

| module | what it decides |
|---|---|
| `plan.py` | the plans; `plans_of`, `estimator_of`, `method_of`, `param_of`, `function_of` (a plan, or the manifest's entry a test hands over); `offer`, `offer_parts` (what is kept, what is left out and why); `iterated_of` (an answer read a window at a time); `one_state`; `python_text`; the doc's facts above; `frozen_methods`; `objects` (what an object and its methods keep, are given and replace), with `object_operators` (the schema's `spellings` `p[k]`, `p == q`, `p(q)`, `p / q`: a language writes those its syntax can say and keeps the methods for the rest), a row's `ready` (the module holds the object itself) and `object_remembers` (the last answer a method goes on from); `array_masks` (the mask beside an array) |
| `names.py` | the name rule; `take` (a scope's names and the second names); `Refused`, `NameClash` |
| `forms_expect.py` | the typed forms test's cases, notice, comments and expected lines; `Written`, how a template wrote each function and class |
| `cross_language.py` | the cross-language test's cases, X and y as arrays, an attribute's (field, part, dtype) rows, the runner's heading |
| `unread.py` | a generated function's parameter that its body never reads |
| `views.py` | the catalog's views |

A change of one language's syntax touches its template alone. Nothing here is in a product unit's build key.
`tools/tests/test_gen_template_common.py` holds the shared pieces' tests.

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
