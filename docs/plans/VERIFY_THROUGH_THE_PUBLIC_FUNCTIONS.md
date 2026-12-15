# Verify through the public functions (every lane; written 2026-12-14, not yet compiled or run)

Decided with Andrew on 2026-12-14 ("do it now"; AGENTS.md "All testing is in verify, at the C interface"). Built by
lane w110-verify-c-interface and finished by lane w110f-verify-c-interface. Neither lane compiled or ran anything:
"Done" below says what the code does, "To run first" what shows it works, "Expected values" what is designed and not
built.

## What verify proved before

For each lane (one per estimator, one per public function with a conformance case; a tiny fixed input), on the
device the library was built for, verify constructed the estimator, fitted it and read its digest, all inside the
core, and compared the digest with the lane's one recorded reference. It built each lane's input in the core's own
form and called the core's fit directly (`src/core/verify_run.mojo`). It did not pass through the library's public
functions.

Every caller in every language reaches the core through the library's public functions
(`src/capi/mojolearn_core_capi.mojo`), which unpack the caller's arguments: the X, y and weight views, strided
arrays, class labels, feature names, the keyword values, state handles. A defect in that step on one device would
have left verify matching while callers got other bits. The conformance cases (`src/capi/tests/conformance.cases`)
cover that step for values and refusals, and compare no digest with anything (found by lane w101-verify-c-path).

Verify also fed y to a classifier and a two-column target differently from the conformance replay.

## Not taken: a second pass

Fitting every lane a second time through the public functions and comparing the two digests closes the gap but
runs every lane twice. Andrew, 2026-12-14: no redundant verification. The code for it is on
`lane/w101-verify-c-path` (c646d9e608), not merged.

## Done

Every step of every lane goes through the library's public functions, as a caller makes it. There is one path: the
core-side lane driver is removed.

- Where the calls come from: the C root publishes the addresses of twenty of its own exported functions into a
  per-library slot (`verify_publish_c_entries` in `src/capi/mojolearn_core_capi.mojo`, run by every way into the
  verify), and the lane run calls them through `src/core/verify_c.mojo`, which also writes a lane's values in the C
  named-value form. The core imports nothing of the C layer; in the split library the calls are the front's, as a
  caller's are. A program without the C root gets every lane refused in words.
- What goes through which function (the table is in the module note of `src/core/verify_run.mojo`):

  | Step of a lane | Public function |
  | --- | --- |
  | construction, earlier states handed over as handles | `mojolearn_estimator_new_named`, `_new_with_handles` |
  | a search's grid | `mojolearn_estimator_grid` |
  | fit, partial fit, the fit before the fit | `mojolearn_member_fit` |
  | a fit with keyword arrays, a fit output into the caller's buffer, a fit from a BatchSource | `mojolearn_member_call_named` (operation FIT) |
  | a method call, a fill, a call that makes a state, several calls | `mojolearn_member_call_named` (no output buffer, a RESULT) |
  | `set_params` | `mojolearn_estimator_set_params` |
  | a state's digest and free | `mojolearn_member_digest`, `mojolearn_member_free` |
  | a call's RESULT digested whole, and its free | `mojolearn_result_digest`, `mojolearn_result_free` |
  | a function call | `mojolearn_function_call` |
  | a saved make, a load call, the model round trip | `mojolearn_model_save`, `mojolearn_model_load_as` |
  | the saved state of a class with no model file | `mojolearn_state_save`, `mojolearn_state_load` |
  | a lane's `get_params` reads | `mojolearn_estimator_get_param`, `_get_param_sizes`, `_get_param_items`, `_param_names` |
  | a text attribute a lane's value names | `mojolearn_estimator_attribute` |

- A refusal is the text a caller reads (`mojolearn_core_last_error`).
- The y difference is gone for the generic lanes: a lane that is its conformance case's own fit hands y as the case
  does (codes only where the fit says codes, an unmarked two-column y). The lanes with their own setup keep their
  rule; no case gives their y.
- What stays inside the core, because no public function answers it and none is a step of the product:
  - the measure of the model round trip (the digest of what a model file must carry of a fitted state); the save,
    the load and the second save are public functions;
  - the settings digest of an unfitted state that a function answers (the public digest refuses an unfitted state);
  - the loopback lane's wait for the port its Coordinator bound (the lane takes any free port so two runs never
    collide; a caller gives both sides a port);
  - reads of data that shape a call: the schema's description of a method, the state table's record of a handle, a
    RESULT's stored fields, a function's output list, a family's capability mask.

### Threads and locks

The verify's own thread holds the process lock for the whole run. A lane's public functions take the lock their
kind needs, so:

- A pool lane is of a kind that takes no lock (`MOJOLEARN_GIL_FREE`, not state-locked, makes no other state). A
  lane of a state-locked kind and a resident-scope lane now run in the serial pass.
- A load always takes the process lock, so a pool lane's model round trip runs on the verify's own thread after the
  pool, one lane after another, on the fitted state the lane kept (`verify_run_roundtrip`). This is serial by
  nature: one load at a time per process. The fits still run on the pool.
- The loopback peer runs on its own thread through the public functions. Before the thread starts, verify checks
  that those calls take no lock; a peer of another kind is refused in words.
- The in-process joined form of the multi-GPU evidence (two or more workers as host tasks) is now skipped with its
  reason: each worker's session call holds the process lock while it waits on the other workers. The OS-process
  form covers the claim on every column. Deleting the in-process form and the tool's `processes` unit is owed, with
  a run that shows the OS-process form green.

### Which references change

Nothing is recorded by these lanes. Bits change on every column together (each rule reads the lane and the schema
only), and the affected lanes read DIFFERS or OWED until the release records every unit:

- generic lanes of a classifier whose fit's schema y is not codes (y is now the float column), of a non-classifier
  meta-estimator whose fit says codes (now codes), and of the two-column y form (now unmarked);
- a lane's fit with keyword arrays whose y has no class count (y is routed by the core);
- a `get_params` read lane (the text hashed is the caller's read of each value);
- any lane whose C decoding gives the core other values than the core path did. Each such difference is a defect of
  the unpacking step and is read before a reference is recorded.

A function lane with an absent scalar output, a score call and an admit method are expected to keep their digests;
the first run says.

## To run first

1. `python3 tools/ops/check_hand_numbers.py --record-slots <commit>`: the slot row of `VerifyCEntries`
   (`src/core/verify_c.mojo`) in `tools/ops/hand_numbers_slots.tsv`. The row's layout hash is a SHA-256 the tool
   computes; the lanes ran nothing, so the row is not written.
2. The compile of the C library (the front and one unit), then on the CPU: `mojolearn_verify_run` over the lanes of
   one small unit with no flag (every lane MATCHED, DIFFERS for a reason listed above, or OWED; none REFUSED with
   "the C root published" or "has no form the C entry takes"), then the same lanes with the tamper flag.
3. The whole verify on the CPU, read by refusal text: a refusal that names a C entry is a lane whose values or
   arrays this change hands over wrongly.

## Expected values in the same fit (built 2026-12-14, agent task w310; not yet compiled or run)

The goal (Andrew, 2026-12-14): a verify lane also asserts its conformance case's expected values and refusal texts
in the same single fit, so the C runner's value checks and verify's digest are one run. "Imagine every vendor
returning exactly the same incorrect answer. Your identity verification could pass."

What is built (each lane's report row carries its digest outcome AND its answer):

- Data: `VerifyLane` expect_names / expect_forms / expect_counts / expect_values / expect_tolerances / expect_texts /
  expect_dtypes / expect_ranks / expect_extents (`src/core/verify_types.mojo`; `expect_atol` deleted: the oracle is one
  entry, name "", form VERIFY_EXPECT_LEADING). Written by `tools/ops/gen_verify_table.py` `expectation_lines` from the
  chosen conformance case's `expect` list (one source: `src/capi/tests/conformance.cases`), and `oracle_lines` for the
  verify_lanes.json oracles; refusal lanes keep `expect_refusal`.
- Check: `src/core/verify_run.mojo` THE ANSWER (`_answer_check`), by the C runner's rule (function_smoke.c
  `replay_case`) plus the case's `shape`, in the same fit: a function lane right after its one call, on the visible
  scalars and the RESULT's fields read in place before the RESULT is freed; a multi-call lane on its digested call's
  kept fields; a refusal lane on its refusal's words. It only reads: no digest changes.
- Report: VerifyOutcome.answer / answer_text; `mojolearn_verify_run`'s RESULT fields `answer` (MOJOLEARN_VERIFY_ANSWER_*:
  NONE, CORRECT, WRONG, UNJUDGED) and `answer_text`; the evidence document's cells and counts; the verdict WRONG ANSWER
  (exit 1); the C program's verify part fails on a WRONG answer in every mode.
- It can fail: MOJOLEARN_VERIFY_FLAG_TAMPER_ANSWER moves each lane's first expectation and no input (the C program's
  `verify_tamper_answer` on a values lane, an oracle lane and a refusal lane: WRONG with the digest unchanged; the
  core's `verify_tamper_test` runs it for its lanes).
- The listing: `src/core/verify_expectations.tsv` (generated): per lane what it judges (values, structure, refusal) or
  none (digest only: the work list of the default-settings cases), how many of its expectations come from an outside
  source or the method's definition (independent), state structure only, or come from a source that states neither
  (unknown), and, for an estimator lane, the member cases joined or why none is its call.
- Estimator lanes (2026-12-15): a member case (an M record) that makes the lane's estimator with the lane's
  construction, fits it on the lane's fixture with the lane's fit keywords and calls the lane's method on the same
  inputs IS the lane's call: its expectations of that call are the lane's (`tools/ops/gen_verify_table.py`
  `member_join`, the same single source), judged in `_call_digest` on the RESULT read in place, by the C member
  runner's rule (`mc_expect`) for the checks the core carries (values with a tolerance, text, contains, dtype, shape
  with -1 any, finite, range, rows_sum, in_set, answered; an expectation of "" is the call's one public field). An
  expectation with a selection, an apply, a relation, rtol or abs stays the C runner's alone, counted in the listing.
  A case that differs from the lane only in the data the lane generates (its fixture) is counted apart: its
  expectation has to be re-derived for the fixture independently, never copied from this library's output. A
  default-settings case (lane/w311-default-cases, lane "defaults") of the same estimator, construction and inputs
  joins the same way with no further code. A lane whose digest is its fitted state (no call) judges no output.
- A lane that ran to a digest with its stated expectations unjudged counts WRONG (`answer_counted`: the verdict, the
  printed lines, the release admission); UNJUDGED stays for a tamper run, a lane not on this column and a refused lane.
- The generators, in this order (the verify table reads the function schema the case file was written for:
  `gen_verify_table` before `gen_function_schema` refuses "conformance.cases ... and capi/mojolearn_api.json are of
  different schemas"): `gen_member_schema`, `gen_core_header`, `gen_function_schema`, `gen_verify_table`,
  `gen_adapters`.

What stays as designed below and is not built: refusal entries of the E and X records beyond the lanes' own
expect_refusal (a refused call beside the fit), and the member cases that are no lane's call (a multi-call program).

### Function lanes (the `X` records, 563 functions) (built as below, with the names of the code above)

A function lane already calls its function with the values and arrays of one conformance case (the first case of
its column that is no refusal). The case's `expect` list is `{name, values, tolerance}` per output.

- Table: three parallel lane fields, written by the generator from the chosen case: `expect_names: List[String]`,
  `expect_counts: List[Int]`, `expect_tolerances: List[Float64]`, and the values appended to one
  `expect_values: List[Float64]` in order (the existing field; the existing single-field form becomes one entry with
  name `""`, meaning the first numeric field, and `expect_atol` becomes its tolerance).
- Check: in `_function_digest_with`, after the fields are gathered and before the digest, for each entry find the
  field of that name among the visible scalars and the RESULT's fields, read it as float64 in row-major order, and
  compare by the C runner's rule (`src/capi/tests/function_smoke.c`): the count must be equal; a NaN expectation
  matches any NaN; tolerance 0 means the same float64 bits; an infinite expectation must be equal; otherwise
  `|got - want| <= tolerance`. A text expectation (`contains`) searches the field's text with its NULs read as
  newlines. A failure makes the lane's ANSWER WRONG (not REFUSED: its digest is still reported) in words naming the
  output, the index, both values and the tolerance.
- Tamper runs skip the check (answer UNJUDGED), as `_expect_check` did.
- Cost: one pass over a few values per lane; no second call.

### Refusals (the `refusal`, `unknown_keyword` and `device` entries of `E` and `X` records)

A refusal is a second call by nature (the fit must not be refused). It is still one fit: the refusal call is a
construction or a call that is refused before any work.

- Table: `refusals: List[VerifyRefusal]`, each `{stage, key, value, text}` with `stage` one of construct, fit, call.
- Check: after the lane's digest is taken and before its state is freed, for each entry make the refused call
  through the same public function with the one value replaced (or the unknown keyword added), require a refusal,
  and require `mojolearn_core_last_error` to equal `text` (the C runner compares the whole text). A call that is
  not refused, or is refused in other words, refuses the lane.
- The `device` entries are column-dependent (`on_cpu` text): the generator writes the entry for the column's kind
  and the lane reads the one for its column.

### Member cases (the `M` records, 1,249 cases)

These are not one fit each: a member case is a short program (make, call, read, compare) with its own interpreter
in every language's runner (`src/capi/tests/member_cases_run.h`: values with tolerance and rtol, sign-free
compares, stored bits, shapes, absent outputs, relations between outputs, row sums, column filters). Carrying them
into verify means a Mojo interpreter of that record form in the core, reading `conformance.cases` rows compiled into
the lane tables.

- Order of work: (1) function lanes' `expect` (built); (2) refusals; (3) the member cases that are an estimator lane's
  call (built 2026-12-15, above: no interpreter, the case's expectations of the lane's one call); the rest of the
  member-case program form stays the C runner's.
- The C runner keeps every case, those verify also judges included: it is the "C to Mojo" test of the C functions
  from a C compiler's ABI, it calls each function twice for the same bits, and it checks what verify does not carry
  (selections, relations, rtol, the cases of no lane). A case checked by both is listed by the generator (the
  function lanes whose source case states `expect`; the estimator lanes' `join` column).

### What decides completion

`mojolearn_verify_run` on the CPU with one function lane's expected value changed in the table by one unit in its
last place: that lane REFUSED in the words above, every other lane as before.
