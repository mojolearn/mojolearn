# Adapter glue tests

Lane w120-glue-tests, 2026-12-14. Andrew: the adapters must not fit anything; "write GLUE CODE tests that ONLY test
that things move across the adapter to C layer correctly. Should be light."

## What runs where

- **The C runner** (`src/capi/tests/capi_smoke.c`, `function_smoke.c`, `member_cases_run.h`) is the one real
  end-to-end replay of every conformance case, through the real C library. It is unchanged. Whether the library
  computes the right answer is its question and verify's, never an adapter's.
- **The record** is made by running the C runner against the RECORDER (`tools/ops/glue_record.sh`): a library named
  `libmojolearn_core` that canonicalizes every call, forwards it to the real library and writes the call and the
  answer. It is a build product of that run (never committed, never evidence).
- **The stand-in** (`tools/ops/glue_build.sh standin`) is a library named `libmojolearn_core` that exports every C
  function of `src/capi/mojolearn_core.h`. Each call is canonicalized the same way and looked up in the record; a
  found call answers what the real library answered (status, outputs, RESULT, refusal text); a call with no recorded
  twin answers 2 and the first difference in words (`call 7 member.op: argument x is f64[3,2]#..., the record has
  f32[3,2]#...`). It computes nothing and needs no GPU and no Mojo runtime.
- **A glue test** (`tools/ops/glue_tests.sh <adapter>`) replays the conformance cases in the adapter's language over
  the stand-in, checks what comes back in the language's types against the case, frees what it made, and ends with
  the pseudo-function `glue.report` (mismatches, states and RESULTs not freed, double frees).

Both libraries are one source (`src/capi/tests/glue/glue_runtime.c`, `glue.h`) plus wrappers generated from the
header by `tools/ops/gen_glue_lib.py` and its role table (what each parameter is), so a C function added to the header
is never missing and a parameter whose role nobody stated stops the build. The recorder is the same source built with
`-DGLUE_RECORDER`.

## What a glue test proves, and what it does not

It proves that the adapter's calls are the C reference's calls, argument by argument in their canonical form, and that
the adapter turns the answers (arrays of each dtype, scalars, texts, handles, RESULTs, refusals) back into its
language's values as the case states them, and that it frees what it owns exactly once.

It does not prove the library's answers (the C runner and verify do), any call the C runner never made (it is a
mismatch, see below), or anything on a GPU column (the record is the CPU column's, identical).

## The record (format version 1)

UTF-8 lines, fields separated by TAB; the first line `mojolearn-glue-record 1 abi <n> schema <hash> base <b> symbols
<first>`. Then:

- `E <seq> <function> <canonical name> <class> <epoch after> <rc> <key> <kinds> <outputs> <refusal text> <error
  model> <probe>`: one call. `key`, `kinds` and `outputs` are tokens `<name>=<value>` joined by byte 0x1f; every text
  inside a token escapes `%`, `=`, `,`, `:` and bytes outside 0x21..0x7e as `%XX`.
- `R <symbol> <fields> <public> <form words> <listed>` then one `F <symbol> <name> <dtype> <rank> <e0..e7>
  <zero width> <unit> <hex bytes>` per field: a RESULT as the real library answered it, read whole once when minted
  (its notices as the fields `notices` / `notice_categories`). A handle field holds symbols.
- `X S<symbol>` / `X R<symbol>`: the C runner freed that state or RESULT.
- `H <real handle> <symbol>`: the C runner passed back, as a state, a real handle it read out of an I64 field of an
  earlier RESULT (a function's handle output, a state's family / handle words), and this is its symbol. The stand-in
  answers the symbol in that word of the RESULT fields of the same record loaded before the line. Only a word the C
  runner passed back as a state becomes one: the C interface does not say which I64 word is a handle.

Classes: `0` pure (no handle: schema reads, the column), `1` read (names a state or RESULT, changes no fit), `2`
mutation (a fit, set_params, an import: the state's epoch moves), `3` construction (answers a new state).

## The canonical form (what "the same call" means)

- **Handles are symbols.** The record numbers every state the C runner meets (`S<n>`) and every RESULT (`R<n>`); the
  stand-in hands the adapter those numbers as its handles, so later calls carry the same tokens.
- **Epochs.** A state's token is `S<n>@<epoch>`: the count of its distinct mutations so far. A mutation equal to the
  state's previous one (the C runner's repeatability refit) does not move it, so an adapter that fits once and one that
  fits twice reach the same epoch. Reads are found by the epoch they were made at.
- **Twins.** The C runner makes many states with the same construction (each case its own `Ridge()`); they answer
  different symbols with different later calls. An adapter's state of such a construction stays bound to all unbound
  twins until its next call, and is bound to the twin whose record holds that call.
- **The three member entries are one call** (`member.op`): `mojolearn_member_fit`, `_call` and `_call_named` with the
  operation, its query, X's steps, x, y, weights, keywords, the array block and the class count (`classes` of
  `member_fit` and the `__classes__` keyword are one token; MOJOLEARN_CLASSES_LABELS and 0 are the same no-count). The
  notice, destination-check and kept-form bits are left out (they ask for a channel, not another answer). The three
  construction entries are one call too (`estimator.new`).
- **Arrays are compared by value, in C order, in their dtype:** `<dtype>[extents]#<fnv-1a of the bytes>`. The form an
  adapter chooses is read away: column-major, strided, byte-swapped, split complex planes, one-based sparse indices,
  32-bit sparse indices, a TEXT array of rank 1 or 2. The dtype, the extents and the other dtype-word bits (in-out,
  y-matrix) stay in the token: an `f64` where the C runner sent `f32`, a vector where it sent `n x 1`, is a mismatch.
- **Named values** are a set, sorted by name. Numbers are compared by value (an INT 3 and a FLOAT 3.0 have the same
  key); the kind is compared beside it, and an adapter's UNTYPED kind (R, MATLAB) may stand for the C runner's typed
  one (the core decides it). An untyped TEXT is also tried as a TEXTS list of one. BASE1 values are compared less one.
  The reserved `__index_base__` of the record's own base is left out.
- **Outputs are not arguments:** a buffer's capacity, a dst's dtype and layout and whether a pointer is NULL are the
  adapter's choice. The stand-in writes the recorded answer in the dtype and layout the adapter asks (row- or
  column-major, a described dst), refuses a short buffer as the core does (the text buffer protocol), and moves an
  answer between the dst form and the RESULT form when the adapter asks the other one (a method's outputs named as the
  recorder read them from `mojolearn_estimator_method_output`, a function's by `mojolearn_function_output`).

- **X's steps are part of X.** A dense X of rows x (t * f) with `MOJOLEARN_X_STEPS(t)` in the flags and one rank-3
  strided descriptor [n, t, f] are both `x=<dtype>[n,t,f]`; the steps token is gone.
- **A y of more than one column** is the same with or without `MOJOLEARN_LAYOUT_Y_MATRIX`; on a one-column y the bit
  stays in the token (a vector and an n x 1 matrix are different calls).
- **The loads are one call** (`model.load`): `mojolearn_model_load` and `mojolearn_model_load_as` with expected NULL or "".
- **A sizing block's TEXT array** (`mojolearn_function_call_form`, `_outputs`) is `r1[count]` whether given rank 1 or
  rank 2 [count, bytes], as the data path reads it.
- **A plain fit's outputs.** The C runner fits through `mojolearn_member_fit`, which has no `value` and no `result`;
  an adapter fits through `mojolearn_member_call_named` (the header's one call entry). An entry recorded from
  `mojolearn_member_fit` answers an adapter's fit with its value unwritten and RESULT 0. Any other entry whose C
  reference passed NULL for an output the adapter asks is still a mismatch.
- **Several unbound twins in one call** (an estimator list of fresh states) are bound together, each to its own
  symbol. The words of a difference compare an unbound twin as bound to any of its candidates, so they name the
  argument that differs.
- **A construction of unbound twins** (a VotingClassifier of two fresh states, an IterativeImputer of a fresh Ridge)
  matches the recorded constructions of every assignment of them. The new state's candidates are the symbols of all
  of them, and per candidate the stand-in keeps the symbols that construction gave its arguments: when the new state's
  own next call binds it, its arguments are bound to its construction's symbols. (Was: the first matching construction
  alone, so the state took another case's later calls.)
- **A construction made again** after every twin of it was taken (the typed replay of a case) is an alias twin over
  every symbol of its chain, taken or not, bound by its next call; it has a state and an epoch of its own.
- **Value kinds within one key.** Numbers are keyed by value, so LeavePOut(p=2) and LeavePOut(p=2.0) of two cases are
  one chain; the stand-in answers the first entry of the adapter's own kinds from the chain's position on (then from
  its start), and reports a kind difference only when none is.
- **A named block holding only reserved values** (`__classes__`, the record's own `__index_base__`) is no named values:
  `keywords=none`, as the C runner's `mojolearn_member_fit` with no keywords.
- **A member call's outputs the core never writes for its operation**, whichever entry recorded it: `*value` only for
  SCORE ("value may be NULL for every other op"), so a C reference's NULL value of another op answers the adapter's
  value unwritten; no RESULT for a plain or partial fit, nor for `mojolearn_member_call`'s SCORE without a dst
  (answered 0). A SCORE whose C reference did not read its value, or any other call whose C reference passed result
  NULL, is still a mismatch.
- **An attribute read's probes** (present, form, items, shape) are made BEFORE the C runner's read, so a refused read
  (an unfitted state, an attribute the model does not have) records them too.

## What every adapter must pass (lane w120b, from the Go glue test's first execution)

The first real execution (1,815 mismatches) found these. Each is a rule for every adapter's glue test and calls:

- **A function case's arrays** (the X records) are given by `rows` / `cols` (cols 0: a vector), `shape` only above
  rank 2: rank 1 [rows] or rank 2 [rows, cols] as `function_smoke.c` `ranked` passes them. A runner that reads `shape`
  alone sends rank 0 with no extents.
- **The sizing call takes element dtypes.** `mojolearn_function_call_form` has no data, so a described
  (`MOJOLEARN_LAYOUT_STRIDED`) array is given there with its descriptor's element dtype (a bool array
  `MOJOLEARN_DTYPE_BOOL`), never the STRIDED word.
- **A case's `nan`** is the quiet NaN `0x7ff8000000000000` (C's `strtod`), not a language's own NaN bits (Go's
  `math.NaN()` is `...0001`).
- **A case's class count** is sent where the C runner sends it: to a plain fit (no block arrays, no handle value,
  not `named_fit`) or a partial fit, as the reserved INT keyword `__classes__` (one token with `member_fit`'s
  `classes`). The C runner's `member_call_named` path sends none, so neither does the adapter there.
- **A member call's y of shape [n, 1]** is the vector the C runner sends (y_cols 1, no Y_MATRIX); [n, k > 1] a matrix.
- **A value `from` an earlier output** is read from it (an int or float its first element, integers its elements).
- **A dict** is mixed (the `"\x1e"` text part) only when one of its values is a non-empty text; numeric keys are read
  from their texts.

From the second execution (175 mismatches):

- **A function's handle output** (the schema's `handle_family`: lm_corpus.prepare's corpus, compute_propensity_score's
  p_model) is the exact int64 word of its RESULT field, as `member_cases_run.h` `mc_take_states` reads it, never the
  float64 of the values buffer (a handle is its index plus its generation << 32; above 2^53 a double loses it).
- **A framework make** (a make with `framework`: {framework, model, mode}, no class) goes through
  `mojolearn_estimator_new_framework` (Go: NewFramework), never a construction of class "".
- **A refusal is checked by its `match`** (text, prefix, contains, not_contains, any) and every `also` phrase, and
  `or_served` lets the call be served (its expectations then checked), as `mc_check_refusal` / `mc_or_served` do; a
  refusal given as a plain text is exact.

## Typed entries

An adapter whose generated API has typed entries besides its dynamic one (Go: `New<T>(<T>Params)` and the typed methods)
replays every case a second time through them, over the stand-in, so a generated entry that sends another name, order
or type than the C runner is a mismatch. Go: `go_template.py` writes `go/mojolearn/glue_typed_test.go`, one row per
generated estimator type (its New, whether it takes the struct, its required parameters' core names in New's order, its
typed methods by core name, or why a case's values cannot call its New: a constructing fit, an array map, held arrays);
`glue_test.go` fills the struct by its fields' `ml` tags, passes the required parameters in order and the rest by name,
and calls the typed methods by reflection (their Array parameters x, y; the keywords and weights as CallOptions). A
value the typed entry cannot carry (an INT for a float64 field, a FLOAT for an int one, a kind its Go type does not hold),
a method with positional parameters of other types, and a state not made by a typed constructor go through the dynamic
API instead, each counted by reason on the `GLUE go typed:` lines.

## Probes and the prologue (the recorder's own reads)

Adapters ask reads the C runner does not. The recorder asks them too, at the same moment, and records them like any
call: at the first call of a process every schema read (estimators, their parameters, methods, outputs and attributes,
functions, their parameters, arrays and outputs, the handshake, the verify lane names); after each construction and
mutation the state's capabilities, class, column and notices; before each member call `mojolearn_member_call_form`,
`_call_form_named` and `_list_counts` with the same arguments; after each attribute read `mojolearn_estimator_present`,
`_attribute_form`, `_attribute_items`, `_attribute_shape_n`; after each `get_param` its sizes, items and shape; before
each function call `mojolearn_function_call_form` and `_outputs`; after each refusal the refusal as a RESULT. An
adapter's call that none of these covers is a mismatch that names itself: add it to the probes (`glue_runtime.c`
THE PROBES) or have the adapter ask what the C runner asks.

## Index bases

The record is made twice (`glue_record.sh`): base 0 for python, cpp, go, rust, lean, mojo; base 1 for julia, r and
matlab, with the base set on every state the C runner makes and `__index_base__` added to its named function calls
(and to the recorder's own function probes). In the base-1 run the C runner's own expectations fail where positions
are compared; that run's status is not read. The stand-in fails a run whose record is of another schema or another
base than its own (`MOJOLEARN_GLUE_INDEX_BASE`).

## The case directory

A member case's `{case_dir}` (the files and caches it writes) is `build/glue-cases/b<base>` in the record of that
base (`MOJOLEARN_CASE_DIR` of the C runner): the bases' runs and the plain C smoke no longer write the same files at
once. The text is one of the recorded arguments, so a glue test replaces `{case_dir}` in every case text by the same
words (`MOJOLEARN_GLUE_CASE_DIR`, set by `glue_tests.sh`).

## The adapter's own surface

Besides the replays, a glue test checks what its adapter refuses before the core (a nil model, a label or a text value
holding NUL: the stand-in must see no call) and models used on several goroutines or threads at once (construction
replays: each refusal read on its own thread, every model freed once). It runs after the replays and before the
report, so its constructions take no twin a case still needs.

## Limits (stated, not hidden)

- The interchange entries (`mojolearn_dlpack_*`, `mojolearn_arrow_*`, `mojolearn_result_dlpack` / `_arrow`) hand
  pointers and callbacks across: the recorder forwards them unrecorded, the stand-in refuses them in words.
- An Arrow table column is compared by its format, length and null count, not its buffers; a device array by its
  dtype, shape, vendor and ordinal (no host can read it).
- A lent array's address answered back (`get_param`'s `*handle`, a RESULT's `@lent.<key>`) is the C runner's memory:
  the stand-in answers 0 (a copied value).
- Explicit folds given 1-based (a TREE) are compared as given: the base-1 record holds the C runner's 0-based rows.
- A state handed out in a RESULT field is checked for double frees, not for leaks.
- The record is made on Linux (the recorder opens the real library by path beside a library of the same name, which
  glibc keeps apart by file identity).
- When an adapter asks an answer in another dtype or layout than the C runner asked, the stand-in writes the recorded
  answer converted (`write_array`: a cast per element, column-major, split planes). That cast is the stand-in's, not
  the core's: it is the one place this C goes past passing and comparing values (AGENTS.md "No logic is written in
  C"), and a difference between its cast and the core's is not seen here.
- A glue row is keyed by the record's inputs, not by the library: a core change that changes an answer's FORM (a
  RESULT's fields, a dtype) without changing a case reruns no glue row until something it reads changes.

## The evidence rows

`adapter <name>` of an adapter with a glue test (`tools/ops/check_tiers.py GLUE_ADAPTERS`) is its glue test. Its key
(`tools/ops/verdict_table.py adapter_key`) is the adapter's files, its template, what every adapter reads (the header,
the manifest, the schema, the case file), the glue library's sources and generator, and the C runner (the record's
inputs), never the library's build key: a change of the core reruns the C runner's row (`adapter c`, keyed by the
library) and no glue row. An adapter still without a glue test keeps its end-to-end suite and its library-keyed row.

Adapters with a glue test: go. Still on their end-to-end suite: python, cpp, rust, julia, r, lean, matlab, mojo.

## Running

    GLUE_REAL_DIR=build/capi bash tools/ops/glue_record.sh      # the records (Linux, the built CPU library)
    bash tools/ops/glue_tests.sh go                             # the glue tests over the stand-in
