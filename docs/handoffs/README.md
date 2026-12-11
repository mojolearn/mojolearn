# Handoffs

Handoffs live in `~/mojolearn-evidence/` (and R2) and are not kept in the repo. New files under `docs/handoffs/`
are refused by the pre-push hook (`tools/hooks/check_tree_additions.sh`). The handoffs that used to sit here were
moved out on 2026-11-21: copies in `~/mojolearn-evidence/repo-archive-20261125/docs/handoffs/` (see its
`MANIFEST.tsv`), and every one is in git history at the commit before the move.

The December 11 release integration handoff is at
`~/mojolearn-evidence/takeover-20261211/HANDOFF_2026-12-11_2254Z.md`.
Recover its full text from any integration checkout with
`git show -s --format=%b ':/Record the December 11 Mojolearn integration handoff'`.
