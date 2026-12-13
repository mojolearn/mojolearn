# Evidence

- **Public verify**: what any user runs from the installed package (`python -m mojolearn verify` and every verify
  command and function). It is public, whole, and nothing on this page changes it.
- **Maintained experiments** use special hardware or fixtures. Run `python3 tools/ops/evidence.py status --json`
  for a read-only inventory and `python3 tools/ops/evidence.py list` for commands. The byte-LM record gates
  publication. The three other experiments remain ad hoc. None adds work to the public verifier.

The status command checks the latest **saved** comparison, not unfinished jobs. A missing record is `missing`,
missing coverage is `incomplete`, malformed records or differences are `failed`, changed inputs are `stale`,
and a complete comparison matching its recorded inputs is `current`. The input keys hash committed Git objects
at HEAD, including test tools, fixtures, build settings and the selected source trees. Run from a clean checkout.
The general experiments conservatively cover the full core. Byte-LM uses selected core directories and also checks
the actual compiled unit keys for release. A status without release records is provisional for those keys.

Use `python3 tools/ops/evidence.py run NAME --device DEVICE --out DIR` with a fresh external directory. Keep
complete logs and raw files there. The experiment's comparison writes one repository record in place, with
history in Git. Sparse worktrees must include the latest record directories before reading or committing them
(`git sparse-checkout add '/verification/records/*/latest/'` for a non-cone checkout).

| Test | Claim it backs | Needs | Command | Record | What the record holds |
|---|---|---|---|---|---|
| `byte-lm` | Continuous byte-level Transformer training and checkpoint transfer | CPU, Apple, NVIDIA and AMD | [Run and compare](records/byte_lm/latest/README.md) | `verification/records/byte_lm/latest/record.json` | Per-step tensor digests, checkpoint hashes, peer provenance and comparator control |
| `xlang` | The same bytes from every language adapter (C, C++, Go, Rust, Julia, Python, R, Mojo, MATLAB) on every device column, for eight selected estimators, in `identical` mode | The column's C library (`tools/ops/capi_build.sh --target <t> --mode identical`); each language's toolchain (a missing one is a recorded skip) | `tools/ops/evidence.py run xlang --device <d> --out <dir>` on each machine, then `tools/ops/xlang_identity.py compare <dirs...>` | `verification/records/cross_language_identity/latest/` | `table.md` / `table.json` (one row per case and output, one column per language x device, hash prefixes); per run `<host>-<device>/rows.jsonl` and `box.json` (the stamp, what each language loaded, toolchain versions) |
| `custom-models` | The paper's section 6.2, sentence by sentence: custom models train and predict with the same digests on the three GPU vendors and the Arm CPU; the six pretrained models of Appendix C.4 (MNIST-12, MobileNet V3 Small, ResNet-18, ResNet-50, SmolLM2-135M, SqueezeNet 1.1) give the same output digests on fixed inputs; a program saved on NVIDIA reloads on Apple with the same output digest | The column's C library, the generated `python_capi` adapter, numpy, the committed fixtures (`tests/custom_models/gen_models.py`); tier `pretrained`: the six models fetched from their published sources by the pinned URL and SHA-256 of `tests/custom_models/cases.json` into a cache outside the repository (`tools/ops/custom_model_evidence.py fetch`; preparing them needs onnx, torch, torchvision, transformers; never committed, never uploaded); the saving column's run directory for the moved-model cases (`--peer`) | `tools/ops/custom_model_evidence.py fetch`, then `tools/ops/evidence.py run custom-models --device <d> --out <dir> [-- --peer <dir>]` on each machine, then `tools/ops/custom_model_evidence.py compare <dirs...>` | `verification/records/custom_models/latest/` | `claims.md` and `record.json` (one row per sentence of section 6.2: the claim, its cases, the columns present, MATCH / DIFFER / NOT RUN; one row per Appendix C.4 model: source URL, bytes and SHA-256, the imported file's SHA-256 and operators, the digest per column), `cases.jsonl`; `table.md` / `table.json` (one row per case and output, one column per device column, the CPU's labelled with its architecture, MATCH / DIFFER or the core's verdict); per run `<host>-<device>/rows.jsonl` and `box.json` (the stamp with the CPU architecture, the SHA-256 of every committed input and model, each pretrained model's provenance, the saving column of a reload) |
| `multi-gpu` | Composed models on N devices or P processes give the bits of one device or one process (P separate OS processes joined to a Coordinator, one GPU each where the host has P GPUs); checkpoints move between device counts; `step_all_reduce` on device-resident parameters equals the host step (no paper section yet) | The column's C library with the internal entry `mojolearn_verify_multi_gpu`; a host with two or more GPUs of the column (the CPU or one GPU checks N = 1 only, and its worker processes share that GPU); `--faults` on the CPU column rebuilds once per patch | `tools/ops/evidence.py run multi-gpu --device <d> --out <dir> [-- --faults]` | `verification/records/multi_gpu_composed/latest/<device>/` | `record.json` (the stamp, device and process counts, each unit's rc and time, the worker placement, PASS / FAIL), `cases.jsonl` (part, case, form, digest, verdict, why), `units/*.json` (the core's documents, each process role's included) |

To add an experiment, provide the input paths and completeness checks in `evidence_record.py` and `evidence_status.py`, one entry in `TESTS` of `tools/ops/evidence.py`, one row here, its tool importing
`tools/ops/evidence_record.py`, a README in its record directory. A public verify entry is never moved here without
Andrew's explicit word naming it.
