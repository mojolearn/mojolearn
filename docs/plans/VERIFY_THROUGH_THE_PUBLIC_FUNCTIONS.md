# Verify through the public functions (done for most lanes, 2026-12-14; what remains is listed at the end)

Decided with Andrew on 2026-12-14 ("do it now"). Built by lane w110-verify-c-interface, not yet compiled or run:
see "Done" at the end. The sections before it are the record as it was decided.

## What verify proves today

For each lane (one per estimator, one per public function with a conformance case; a tiny fixed input), on the
device the library was built for, verify constructs the estimator, fits it and reads its digest, all inside the
core, and compares the digest with the lane's one recorded reference. The same reference on every device means the
same bits on the CPU, NVIDIA, AMD and Apple columns.

Verify builds each lane's input in the core's own form and calls the core's fit directly
(`src/core/verify_run.mojo`). It does not pass through the library's public functions.

## What it does not prove

Every caller in every language reaches the core through the library's public functions
(`src/capi/mojolearn_core_capi.mojo`), which unpack the caller's arguments: the X, y and weight views, strided
arrays, class labels, feature names, the keyword values, state handles. Verify skips that step. A defect in it on
one device would leave verify matching while callers get other bits.

That step is covered today by the conformance cases (`src/capi/tests/conformance.cases`), which the C runner and
every adapter replay through the public functions. They compare values and refusals. Nothing compares a digest
obtained through the public functions with anything, on any device: the runners check only that a digest is 64 hex
digits and that two fits agree (found by lane w101-verify-c-path, 2026-12-14).

Verify also feeds y to a classifier and a two-column target differently from the conformance replay
(`_fixture_y_codes`, `verify_run.mojo`), although the module note says the two are the same.

## Not taken: a second pass

Fitting every lane a second time through the public functions and comparing the two digests closes the gap but
runs every lane twice. Andrew, 2026-12-14: no redundant verification. The code for it is on
`lane/w101-verify-c-path` (c646d9e608), not merged.

## The plan

Each lane packages its input as a caller does and calls the public functions (make by name, fit, digest; the
function call for function lanes). One fit per lane, as today; the same fit then covers the unpacking step and the
core together, and a matching digest across devices proves what a caller gets.

- Changes: the part of `verify_run.mojo` that prepares a lane's input and makes its calls.
- To settle in the work: the lanes with their own setup (about 170) and the function lanes: each expressed through
  the public functions, or listed with the reason it cannot be.
- References are recorded again at the release that carries the change. A digest that differs from the one the
  core path gave is a defect of the unpacking step, or the y difference above: each is read before any reference is
  recorded.
- Does not change: the library, the kernels, the digest, the lane table, the public functions, the adapters.
- Verify stays protected: the change lands with the verify smoke and the tamper check passing on every column, and
  not in the days before a release.

## Done (lane w110-verify-c-interface, 2026-12-14; not yet compiled or run)

- Where the calls come from: the C root publishes the addresses of its own exported functions into a per-library
  slot (`verify_publish_c_entries` in `src/capi/mojolearn_core_capi.mojo`, run by every way into the verify), and the
  lane run calls them through `src/core/verify_c.mojo`, which also writes a lane's settings in the C named-value form.
  The core imports nothing of the C layer; in the split library the calls are the front's, as a caller's are.
- Through the public functions, one fit per lane: every construction (the lane's and its earlier states, handed over
  as handles), a search's grid, the fixture fit and the fitted makes' fits, the fitted state's digest and free, and
  every function call (`_core_why` in `src/core/verify_run.mojo` is the one rule).
- The y difference: a lane that is its conformance case's own fit hands y as the case does (codes only where the fit
  says codes, an unmarked two-column y). The lanes with their own setup keep the old rule; no case gives their y.
- Remaining on the core's own steps, each saying why in its report row's text: one method call's outputs or several
  calls (needs `mojolearn_member_call_named` with a RESULT), a loopback peer (the peer's thread may call no public
  function), a fit from a BatchSource, a fill by a method call, `set_params`, a fit on the lane's own arrays with a
  fit output, a fit's keyword array block, a make that is a call's or a function's state output, a make saved to a
  model file, a state output digested through later calls, a value with no C form.
- References: nothing recorded. The generic lanes whose y rule changed, and any lane whose C decoding differs from the
  core path, read DIFFERS or OWED until the release records every unit.
