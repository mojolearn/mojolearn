# Latest measurement summaries

`auto/` holds the compact snapshot of the latest maintainer run of each stream, overwritten in place by the tools
that write it (`tools/retain_run_summary.py`; who writes which file: [automatic result retention](../../RESULT_RETENTION.md)).
Collection and GitHub commit/push are separate steps.

Retention: the repo holds only the latest summary; it is overwritten on each new run, never kept as a dated copy.
The full history of every run is in `~/mojolearn-evidence/<run dir>` (`full-measurement-*` dirs) and in R2
(`measurements/<date>/<job>.tar.gz`, `boards/<box>/<root>.tar.gz`, `measurements/box-archive/<box>/`, indexed in
`bench/results/r2-index.tsv`). The canonical published board stays in `bench/results/bench_board/main-<box>/`
(written by `tools/main_board_ingest.py` and `tools/bench_board.py`); see `docs/EVIDENCE_LAYOUT.md`.

The dated copies of the 2026-10-27 full-measurement runs (`nvidia-20261027/`, `amd-20261027-r3/`) that sat here were
removed on 2026-12-13 (Andrew: only the latest evidence in the repository); they are in git history at a5e8f19730
and in `~/mojolearn-evidence/full-measurement-nvidia-20261027` and `full-measurement-amd-20261027-r3`.
