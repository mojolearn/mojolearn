# Conformance bundles

A conformance bundle packages the core verify's lanes so another implementation can compare itself with
Mojolearn without running Mojo: each lane's input bytes, its recorded reference digest, the producing run's digest,
the profile an implementation must match and a SHA-256 manifest. The bundle bodies are the core's
(`src/core/verify_conformance.mojo`); every adapter reaches them through the C library.

```sh
python -m mojolearn conformance export BUNDLE_DIR
python -m mojolearn conformance validate BUNDLE_DIR
python -m mojolearn conformance validate BUNDLE_DIR --report REPORT.json
python -m mojolearn conformance diff BUNDLE_DIR --report REPORT.json
python -m mojolearn conformance diff BUNDLE_DIR --self-check
```

`export` runs every lane on the loaded library's column and needs an `identical` library. Maintainers can assemble
a bundle from an evidence document already made (`python -m mojolearn verify --json-out DOC.json`), running nothing:

```sh
python -m mojolearn conformance export BUNDLE_DIR --from-card DOC.json
```

Use `--force` only when intentionally writing into a non-empty bundle directory.

## The bundle

A bundle directory (format `mojolearn.core-conformance-bundle.v1`) holds:

| File | Contents |
|---|---|
| `bundle.json` | the profile (version, schema hash, verify table hash), the producing run's provenance, the digest rule, and one row per lane in lane order: its kind, its input file and that file's SHA-256, its recorded reference, the run's digest and outcome |
| `inputs/` | one file per lane: its input bytes in the core's canonical stream |
| `manifest.json` | every other file of the bundle with its SHA-256 and size |

A lane's digest is the core's: an estimator lane digests its fitted state, a call or function lane its result
(SHA-256 of the canonical digest text, 64 lowercase hex digits).

## Integrity and comparison

`validate` without a report checks that every manifest file is present and of its stated SHA-256, every lane's input
file is listed and of its stated hash, and every lane has a digest. With `--report`, it grades the implementation
lane by lane against the bundle (the lane's reference, else the producing run's digest): CONFORMANT, NOT CONFORMANT
AT a lane, or MISSING LANE. `diff` names the first divergence in lane order between the bundle and a report;
`--all-lanes` lists every one, and `--self-check` compares the bundle's own run digests with its references.

Conformance commands use three outcomes:

| Exit | Meaning |
|---|---|
| 0 | Bundle or report passes the requested check. |
| 1 | A named integrity, structure, or numerical check failed. |
| 2 | The command could not judge, including invalid usage or unparseable input. |

## External implementation report

An implementation answers with a report (format `mojolearn.core-implementation-report.v1`): its profile (the
bundle's), its provenance (a non-empty `implementation` word) and `lanes`, a map from lane name to digest. A profile
that differs from the bundle's, or a report without provenance, is refused before any digest is compared. Do not
reinterpret or normalize floating-point output before hashing it.

## Limits

A bundle certifies only its exact profile, lanes and input bytes. Passing it does not certify other shapes or an
entire implementation. Conversely, a failed bundle reports a concrete divergence; it should not be generalized to
unrelated paths without further measurement.

See [verification](VERIFY.md) for the simpler installed-build check and
[support and certification](../SUPPORT_MATRIX.md) for accepted hardware claims.
