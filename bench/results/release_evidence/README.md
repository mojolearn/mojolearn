# Release evidence

This directory holds the evidence of one Mojolearn release: the release named in `manifest.json`. Each release
replaces the whole directory, so it only ever holds one release's evidence.

It holds the machine records of the release's one verification, the core verify on every device, and no written
verdicts: a check's result is what `python -m mojolearn verify` prints when you run it.

What is here:

- `manifest.json`: the release version, the source commit the libraries and wheels were built from, every wheel's
  file name and sha256, the tools used, and for every file below its sha256 (for a gzipped document, the sha256 of
  the original bytes too), the release step that produced it and the wheels it was checked against. It also lists
  what was not copied here (logs, the wheels, the references file, box job results) by path or storage tag plus
  sha256.
- `core-verify/`: each device column's core verify evidence document (`cpu`, `metal`, `cuda`, `ptx`, `hip`; one cell
  per lane with its outcome, digest, reference and wall time, and the provenance of the library and device it ran
  on), the admission that every lane has one digest across the columns that ran it, the ledger over those records,
  and a summary of the references compiled into every library.
- `steps.json`: every step of the release and its recorded result.
- `audit.json`, `SHA256SUMS`, `publish/`: the wheel audit, the candidate's sums and the byte check of what PyPI
  serves after publishing, when they are here.

To see an earlier release's evidence, read it from that release's tag:

    git show v0.9.2:bench/results/release_evidence/manifest.json
    git ls-tree -r --name-only v0.9.2 -- bench/results/release_evidence/

Releases up to 0.8.65 kept one dated directory each under `bench/results/release_verification/`; those are in git
history.
