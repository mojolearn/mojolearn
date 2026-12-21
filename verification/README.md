# verification/: the one home of verification data

Everything a verification reads or records lives here, except the two homes below that stay where they are
for a reason. `bench/results/` holds boards and measurements only.

| What | Where | Who reads or writes it |
|---|---|---|
| What `python -m mojolearn verify` checks against: the core verify's lane references (one JSON per family) | `src/core/verify_references/` (not under verification/; `bindings/mojolearn/verify_reference/` went with the old package) | `tools/ops/gen_verify_table.py` compiles them into the core verify's tables (`src/core/verify_table*.mojo`); every adapter's verify entry hands the request to the core verify (`src/core/core_verify.mojo`) through the C library |
| The evidence of every check, every device column and the release's record (each column's core verify document, the admission, the ledger, the references' summary, the steps, the column records the next release reuses): the latest only, overwritten, git history is the history | `docs/tests/latest/` (the release's record in `docs/tests/latest/release/`; not under verification/) | written only by `tools/ops/verdict_table.py` (the release's record step: its THE RELEASE RECORD; lane w520-c1, 2026-12-20, folded `tools/release_evidence_set.py` into it and deleted `tools/verification_evidence.py`, whose `verification/latest/<column>/` was a second home) |
| The release checks (not public verify): multi-GPU training, real tree-model import, the 128-step byte LM, the six pretrained networks; what each is: `verification/EVIDENCE.md` | Mojo checks in `tests/native/release_*_check.mojo`, their fixtures and recorded references in `tests/native/fixtures/`; their rows in `docs/tests/latest/` like every native check | run at the release tier only (`tools/cpu_central.sh check <sha> release`, the device jobs at the release); the evidence tools and `verification/records/` they wrote went 2026-12-15 |
| Native test fixtures | `src/checks/native_tests/fixtures/` (stays; under src/ since 2026-12-09) | the native tests beside them own them |
| The Mamba reference cases (PyTorch references; not a training corpus) with their generator | `src/checks/native_tests/fixtures/mamba/` (Mamba-1 cases at the top, `mamba2/`, `mamba3/`, README; the generator is `tools/oracle/mamba_gen_corpus.py`) | `mamba/checks/mamba2_check.mojo` / `mamba3_check.mojo` byte gates (every case of their tables), `tools/mamba_corpus_check.py` (pixi `check-mamba*-corpus`), the installed-surface release gates, `neural_fast_quality.py`, the Mamba package tests; export-ignored (their generator is under tools/, which the archive keeps); not in a wheel |

Rules: a record is never edited or moved by hand except with `git mv` of a whole group, together with every reader,
in one commit. A new `*.log` is not added here (`.gitignore`, `tools/hooks/check_tree_additions.sh`); a tracked log moved
in with its record stays.

## Only the latest evidence is in the tree (Andrew, 2026-12-13)

"I want the latest evidence and only the latest evidence in mojolearn." Dated or historical records that nothing
reads were removed from the tree on 2026-12-13 (lane w61-evidence-latest). Their bytes are in git history at
a5e8f19730 (`git show a5e8f19730:<path>`; the commit is on origin). `~/mojolearn-evidence/` holds no complete copy of
these directories (checked 2026-12-13, lane w61a-evidence-audit): git history is where they are read from.

- `verification/records/identity/` (1,241 files, the September to November identity columns and `INDEX.tsv`): its
  readers and writers (the old `_verify_reference`, `identity_columns.py`, `verify_surface_index.py`,
  `part_set_census.py`, `admit_identity_columns.sh`, the wheel packers' `host_surface`) were deleted with the old
  package; the core verify reads its references from `src/core/verify_references/`.
- `verification/records/cells/` (341 files: `verification_faults/2026-10-26-0860`, `small_training/2026-09-18-apple-m4`,
  `verify_external/2026-09-14_nvidia-h100-outsider`) and `verification/records/CELLS_INDEX.tsv`: their readers
  (`verification_matrix.py`, `verify_surface_index.py`, `part_set_census.py`, `test_verify_small.py`) no longer exist.
- `verification/records/classical_host/` (23 packed cases, 73 MB: the September 2026 classical host columns and saved
  models): its readers (`classical_host_gate.py`, `cpu-identity-gate.yml`, `test_host_surface.py`) no longer exist;
  it was a pack root of `tools/fixture_packs.py` only so that its cases were unpacked, and no check opened them.
- `verification/records/forest_host/` (9 files: three 2026-09-13 AMD forest / GBDT host fixtures): its readers
  (`forest_host_gate.py`, `forest-host-gate.yml`, `cpu-identity-gate.yml`, `host_surface.FOREST_RECORDED_ROOT`) no
  longer exist.
- `verification/records/release_verification/` (75 files: `2026-09-25_pypi_0818`, `2026-10-26_pypi_0859`,
  `2026-10-26_pypi_0860`): `tools/ops/verdict_table.py provenance_history` reads them through git only (MOVED_DIR,
  at the parent of the commit that removed them, as it already did for LEGACY_DIR); the current release evidence is
  the one overwritten set at `docs/tests/latest/release/`.
- `verification/training_columns/` (3 files: the old Python verify's training reference columns for amd, apple and
  nvidia): no code, test, workflow or packaging line names the path (the `_quantize_training_columns` hits in
  `src/gbdt/` are a function name); its reader went with the old package.

## Where it was (records and older docs cite the old paths)

A path that is part of a record's content (a JSON that stores its own path, a table citation, a manifest row) is data
and keeps the old spelling. Read it through this map:

| Old path | New path | Moved |
|---|---|---|
| `bench/results/identity_break/` | `verification/records/identity/` (the shipped table cites records by `dir/file` under this root, so it is unchanged) | 2026-11-25, lane verify-home |
| `mamba/corpus/` | `checks/native_tests/fixtures/mamba/` (all 46 cases, moved; `src/checks/native_tests/fixtures/mamba/` since 2026-12-09) | 2026-11-25, lane verify-home |
| `bench/results/forest_host/` | `verification/records/forest_host/` | 2026-11-25, lane verify-home |
| `bench/results/classical_host/` | `verification/records/classical_host/` | 2026-11-25, lane verify-home |
| `bench/results/verification_faults/` | `verification/records/cells/verification_faults/` | 2026-11-25, lane verify-home |
| `bench/results/small_training/` | `verification/records/cells/small_training/` | 2026-11-25, lane verify-home |
| `bench/results/verify_external/` | `verification/records/cells/verify_external/` | 2026-11-25, lane verify-home |
| `bench/results/release_verification/` | `verification/records/release_verification/` | 2026-11-25, lane verify-home |
| `bench/results/CELLS_INDEX.tsv` | `verification/records/CELLS_INDEX.tsv` (every row is under verification/records) | 2026-11-25, lane verify-home |
| the 85 Mojo package directories (`core/`, `checks/`, `capi/`, every family) | `src/<name>/` (the Mojo import root; module names unchanged) | 2026-12-09, lane src-move |

Record sidecars that cite an old path (for example the run scripts `identity_break/2026-09-15_arima-exog/cpu_cmd.sh`
and `2026-09-15_ties-sabotage/leg_*.sh`, which name `bench/results/classical_host/...`) are the record of how that run
was made and are not edited. So are ledgers citing them (`tools/identity_lanes/coverage_sabotage_proven.tsv` cites
`bench/results/verification_faults/...`; no tool opens those citations) and the dated release waivers in `docs/release/`.
(The admission records under `bench/results/reference_admissions/`, whose readers `release_requirements_retained.py`
and `release_identity_reference.py` were deleted with the old package, were removed from the tree on 2026-12-13 with
the identity records they cited; both are in git history at a5e8f19730.)
The Mamba schema name `mojolearn.mamba.corpus.hash.v1`, the `MOJOLEARN_MAMBA_CORPUS_*` variables and `gen_corpus.py`'s own
text are names, not paths, and are unchanged. Experiment records under `experiments/` (catalogs, registrations whose
sha256 is pinned) cite `mamba/corpus/gen_corpus.py` and are not edited. Comments in Mojo and product modules that cite a record path are citations, not readers, and keep the old spelling.
