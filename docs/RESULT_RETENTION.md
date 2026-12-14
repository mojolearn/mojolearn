# Automatic compact result retention

Mojolearn is the repository for compact measurement and verification results.
The existing run directories and R2 archives continue to retain bulk evidence.
Collection copies records; it never deletes originals, changes a verdict,
admits a comparison, or records a verify reference.

## What is collected automatically

| Maintainer runner | Repository destination | When |
|---|---|---|
| `tools/bench_board.py` | `docs/measurements/latest/auto/bench-board-<vendor>.json` | After each recorded race and at completion; smokes use a separate `-smoke` stream |
| `tools/run_full_do_measurements.py` | `docs/measurements/latest/auto/campaign-<vendor>.json` | At vendor completion and controller exit, including partial/failed runs |

Latest summary files replace the prior snapshot of the same stream. A snapshot
with an unfinished state or a null exit code is not a completed pass. Historical
snapshots already committed remain in Git history. This does not promise that
every intermediate snapshot was committed. Only the latest evidence is kept in
the tree (Andrew, 2026-12-13): the dated summary directories and run summaries
that sat beside `auto/` were removed on 2026-12-13 and are in git history at
a5e8f19730, in R2 and in `~/mojolearn-evidence/`.

Verify references are not collected here. The core verify's references are recorded once per release from the CPU
column's evidence document (`python3 tools/ops/gen_verify_table.py --record`, which
`tools/record_identity_column.sh` runs for a `cpu` label) into `src/core/verify_references/`, one file per unit, and
committed with the regenerated verify table; a GPU column is compared against them and records nothing. Failed or
partial evidence is never promoted.

## Size and provenance

Each generated summary is capped at 4 MiB. Oversized
output reports `RETENTION FAILED` and leaves the previous summary and original
run files intact. Summary replacement is atomic. Boards retain recorded timings,
quality, comparison decisions, clock boundaries, source/artifact/data identities,
and references to full evidence. Repeated context is stored once by hash inside
each summary. Per-cell worker details remain in the full evidence receipts.
Nonfinite values in older reports are represented explicitly as
`{"$float":"NaN"}`, `{"$float":"Infinity"}` or `{"$float":"-Infinity"}`
so the summaries remain standard JSON; they are never replaced with zero.

No datasets, compiled libraries, source bundles, wheels, raw logs or array/model
archives are copied by this collector. It reads existing JSON, one board at a
time, and performs no computation on datasets or GPU work.

## Collection versus GitHub publication

Automatic collection writes to the checkout containing these tools. Set
`MOJOLEARN_SUMMARY_REPO=/absolute/path/to/mojolearn` to collect into another
checkout. An exported source tree without Git metadata cannot serve as the
destination; its controller must collect returned results into a real checkout.

Collection does not run Git commits or push. The measurement controller's
existing explicit `commit_boards: true` setting now commits its final summaries
alongside the boards and pushes from `main`; it excludes unrelated staged files.
Other runners leave the records for the normal result commit/push. There is no
watcher or automatic publication from an installed PyPI user's verifier.

For another runner's saved JSON output, collect it without rerunning verification:

```sh
python3 tools/retain_run_summary.py verification --producer verify-all-cpu /path/to/report.json
```

The command also takes several JSON reports. Its producer names a
stable latest stream; distinguish devices, normal checks and fault injections.
Raw files remain in their original location. A retention failure is reported
separately from the runner's numerical verdict and must be resolved before
claiming that the results reached the repository. Existing bulk archive and
machine-teardown requirements still apply.
