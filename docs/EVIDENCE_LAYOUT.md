# Evidence layout: small core in the repo, bulk out

Rule (Andrew, 2026-10-28): everything core is versioned in the repo; bulk stays out. Nothing larger than a few MB
enters the repo, and no binaries (`.so`, `.tgz`, `.npz`) or raw logs. Copies into the repo never delete or move the
original in `~/mojolearn-evidence/`.

Retention (Andrew, 2026-10-28): the repo holds only the latest run's small summary (`docs/measurements/latest/`,
`docs/tests/latest/`); it is overwritten on each new run. `docs/tests/latest/` is the test evidence table of the last
commit merged to main or released (`verdicts.tsv`, the log of each row's last real run, `README.md`), written whole
by `tools/cpu_central.sh evidence <id>` (`tools/ops/verdict_table.py write`) only when every row passed. The full history of every run is retained in
`~/mojolearn-evidence/<run dir>` (for example `full-measurement-nvidia-20261027/`, `full-api-verifier-20261027/`) and in
R2 (`measurements/<date>/<job>.tar.gz`, `boards/<box>/<root>.tar.gz`, `measurements/box-archive/<box>/`, indexed in
`bench/results/r2-index.tsv`), and the per-release boards under `bench/results/bench_board/` (old roots in
`bench/results/board-archive/`). Lane briefs (`docs/briefs/<YYYYMMDD>/`) and lane handoffs
(`experiments/handoffs_<YYYYMMDD>/`) stay dated and accumulate.

## Where things live

| Kind | Where | Examples |
|---|---|---|
| Ops scripts the rules name | repo `tools/`, `tools/ops/` | `tools/compile_slot.sh` (evidence path is a shim), `tools/ops/lq`, `tools/ops/archive_all_boxes.sh`; origins in `tools/ops/README.md` |
| Compile and lane receipts | repo `experiments/<scope>/` | `compile.json`, `CHECKPOINT.txt`, `HANDOFF*.txt`; lane handoffs in `experiments/handoffs_<date>/` |
| Lane briefs | repo `docs/briefs/<date>/` (mirror of `~/mojolearn-evidence/briefs-<date>/`) | `docs/briefs/README.md` |
| Board and verifier summaries | repo `bench/results/bench_board/main-<box>/` (canonical board), `docs/measurements/latest/auto/`, `docs/tests/latest/` (overwritten in place; dated copies removed 2026-12-13, in git history at a5e8f19730) | config, manifest, controller state, `races.tsv`, summary JSON |
| Claim files for a merge | `~/mojolearn-evidence/<lane-or-run>/` and R2, never a dated directory in the repo (only the latest evidence is in the tree, Andrew 2026-12-13; the push hook refuses new run directories under `bench/results/`) | SUMMARY.md, races.txt, digest JSON (`docs/MEASUREMENT_STORAGE.md`) |
| A run's results bundle (rows, JSON, log tails; never full logs, binaries, wheels, arrays or source bundles) | `~/mojolearn-evidence/<lane-or-run>/` on the Mac | `box-persist/<tag>/fetched/`, `box-archive/` |
| Retention of results | R2 `measurements/box-jobs/`, `measurements/box-archive/` (both expire after 30 days, `tools/r2_lifecycle.py`); `pinned/` for what a board, the paper or a release needs | uploaded from the box by `tools/box_persist_run.sh` and `tools/box_archive.sh`; pinned by `tools/box_persist.py pin` |
| Datasets | R2 bucket `mojolearn-data` (`docs/REMOTE_DATA_R2.md`) | never in git |

## Size facts (2026-10-28)

- `~/mojolearn-evidence`: about 75 GB (box-archive 20 GB, full-measurement-20261027-r2 19 GB, other run dirs).
- `bench/results` tracked in git: about 1.5 GB in a fresh checkout; the main checkout's `bench/results` directory is
  about 8.5 GB with untracked and ignored local outputs.
- The 2026-10-28 core copy (scripts, briefs, handoffs, measurement and verifier summaries) added under 1 MB.

## Adding something

1. If a rule, tool or brief names a file that exists only in `~/mojolearn-evidence/`, copy it into the repo and record
   its origin (scripts: `tools/ops/README.md`; summaries: the README of the target dir). A new run's summary
   replaces the previous one in `latest/`; update its README to name the new source dir, run tag and date.
2. Keep only what a reader needs to know what ran and what it showed: summaries, manifests, receipts, one-line
   results. Leave the logs and binaries where they are and make sure they reach R2.
3. Never keep the only copy of a script in an evidence folder.

## Source archive sharing (2026-10-28)

`tools/bench_board_evidence.py` already captures source once per board context,
not once per race. Identical source archives across contexts now share local
storage through hard links to `~/.cache/mojolearn/measurement-sources/v1/`.
`MOJOLEARN_SOURCE_ARCHIVE_CACHE` overrides that directory; put it on the same
filesystem as the run outputs for sharing to work. If the cache is unavailable
or hard links are unsupported, each run retains an ordinary full archive.

Every run still has its original, self-contained `evidence/source/source.tar.gz`:
archive contents, hashes, receipt schema, remote keys and restore commands are
unchanged. The snapshot still includes actual working source and external
drivers, so a dirty checkout is not mistaken for its Git commit. Cache entries
are checked by SHA-256 before reuse. Archives are read-only and must not be
edited in place; rebuilding a snapshot atomically replaces its path without
changing previous runs. Removing a cache entry or one run does not remove the
bytes retained by another hard link.

This saves allocated disk space for future identical snapshots on the same
filesystem. It does not prune existing evidence, deduplicate datasets or loaded
binaries inside run archives, reduce source-capture CPU work, or guarantee that
an external backup tool preserves hard links. Logical per-directory sizes may
still count each path. Remote source archives already use content-hash keys.

## Public records in MojoLearn

The `latest/` summaries are not the repository's only evidence. Identity records,
reference tables and model fixtures, historical benchmark boards, experiment
receipts, and dated handoffs also live here. Packaging and verification tools
consume some of those paths directly; do not move them as a storage cleanup.

MojoLearn is the public home for these compact records. Maintainer runners now
collect current measurement and verification summaries under `latest/auto/`,
with separate streams for smoke tests and fault injections. Failed, partial and
source-only results keep their actual status. See [automatic result retention](RESULT_RETENTION.md)
for the covered runners, size limits and publication behavior.

Raw identity columns are retained at immutable repository paths. Reference
generation reads those repository files; records and the updated table can be
committed together. Wheel packaging checks that its verification payload matches
the selected release commit. Collection does not automatically promote results
to references, and ordinary verification does not rewrite its expected answers.

What a record states about its run: every identity column record
(`bench/results/identity_break/retained/<sha256>/<label>....identical.json`) carries a `run` object, and its
`.provenance.txt` the matching `run_*` lines. They name the exact device (GPU or CPU model and how many were
used), the driver and runtime versions (NVIDIA driver and CUDA, ROCm and amdgpu, macOS and Metal, glibc), the
Mojo toolchain and Python versions, the start and end time (UTC), the total seconds and the seconds of each
lane, the wheel files the record ran on (name, sha256 and version) when it ran on an installed wheel, the box
(`runpod:<pod id>`, `digitalocean:<droplet id>`, `github:<run id>/...` or `mac:<hostname hash>`) and the host
kernel with a hash of its hostname. A fact that could not be read is written as null, with its reason under
`run.unavailable`; a record is never refused for one. None of this is hashed or compared: two records of
different machines admit the same way.

Large reusable inputs and artifacts remain in existing local/R2 storage,
referenced by digest. No separate public evidence repository is needed for this
workflow. Repository collection preserves the original evidence copies.
