# Evidence

- **Public verify**: what any user runs from the installed package (`python -m mojolearn verify` and every verify
  command and function). It is public, whole, and nothing on this page changes it.
- **Evidence test**: what we run ad hoc on special hardware or setup (several GPUs, every language toolchain, model
  files); its stored record in this repository is what people inspect. Not in CI, not in the release gate, not in
  the adapters, not in docs-site.

Every evidence test runs through one front door, `python3 tools/ops/evidence.py list` and
`python3 tools/ops/evidence.py run <name> --device cpu|metal|sm_80|sm_89|gfx942 --out <dir>`, and every record
carries the same stamp (`tools/ops/evidence_record.py`: commit, dirty flag, library version, interface version, date,
host, GPU models and count, driver, device column). Each record directory keeps ONE copy: a run replaces the previous
record; git history keeps the older ones. The rule that binds these terms is AGENTS.md "Public verify and evidence
tests".

| Test | Claim it backs | Needs | Command | Record | What the record holds |
|---|---|---|---|---|---|
| `xlang` | The same bytes from every language adapter (C, C++, Go, Rust, Julia, Python, R, Mojo, MATLAB) on every device column, for eight selected estimators, in `identical` mode | The column's C library (`tools/ops/capi_build.sh --target <t> --mode identical`); each language's toolchain (a missing one is a recorded skip) | `tools/ops/evidence.py run xlang --device <d> --out <dir>` on each machine, then `tools/ops/xlang_identity.py compare <dirs...>` | `verification/records/cross_language_identity/latest/` | `table.md` / `table.json` (one row per case and output, one column per language x device, hash prefixes); per run `<host>-<device>/rows.jsonl` and `box.json` (the stamp, what each language loaded, toolchain versions) |
| `custom-models` | The paper's section 6.2, sentence by sentence: custom models train and predict with the same digests on the three GPU vendors and the Arm CPU; the six pretrained models of Appendix C.4 (MNIST-12, MobileNet V3 Small, ResNet-18, ResNet-50, SmolLM2-135M, SqueezeNet 1.1) give the same output digests on fixed inputs; a program saved on NVIDIA reloads on Apple with the same output digest | The column's C library, the generated `python_capi` adapter, numpy, the committed fixtures (`tests/custom_models/gen_models.py`); tier `pretrained`: the six models fetched from their published sources by the pinned URL and SHA-256 of `tests/custom_models/cases.json` into a cache outside the repository (`tools/ops/custom_model_evidence.py fetch`; preparing them needs onnx, torch, torchvision, transformers; never committed, never uploaded); the saving column's run directory for the moved-model cases (`--peer`) | `tools/ops/custom_model_evidence.py fetch`, then `tools/ops/evidence.py run custom-models --device <d> --out <dir> [-- --peer <dir>]` on each machine, then `tools/ops/custom_model_evidence.py compare <dirs...>` | `verification/records/custom_models/latest/` | `claims.md` and `record.json` (one row per sentence of section 6.2: the claim, its cases, the columns present, MATCH / DIFFER / NOT RUN; one row per Appendix C.4 model: source URL, bytes and SHA-256, the imported file's SHA-256 and operators, the digest per column), `cases.jsonl`; `table.md` / `table.json` (one row per case and output, one column per device column, the CPU's labelled with its architecture, MATCH / DIFFER or the core's verdict); per run `<host>-<device>/rows.jsonl` and `box.json` (the stamp with the CPU architecture, the SHA-256 of every committed input and model, each pretrained model's provenance, the saving column of a reload) |
| `multi-gpu` | Composed models on N devices or P processes give the bits of one device or one process; checkpoints move between device counts; `step_all_reduce` on device-resident parameters equals the host step (no paper section yet) | The column's C library with the internal entry `mojolearn_verify_multi_gpu`; a host with two or more GPUs of the column (the CPU or one GPU checks N = 1 only); `--faults` on the CPU column rebuilds once per patch | `tools/ops/evidence.py run multi-gpu --device <d> --out <dir> [-- --faults]` | `verification/records/multi_gpu_composed/latest/<device>/` | `record.json` (the stamp, device and process counts, each unit's rc and time, PASS / FAIL), `cases.jsonl` (part, case, digest, verdict, why), `units/*.json` (the core's documents) |

Adding a test: one entry in `TESTS` of `tools/ops/evidence.py`, one row here, its tool importing
`tools/ops/evidence_record.py`, a README in its record directory. A public verify entry is never moved here without
Andrew's explicit word naming it.
