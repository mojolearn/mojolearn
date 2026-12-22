# The paper's evidence: every experiment and verification claim, its test and where its record is

Andrew, 2026-12-23: "please see the mlsys paper ... I want whatever is mentioned there to be in the commit and in the
zenodo archive"; "the measurements NO they do NOT go [into the archive]. fixtures no they do not go"; the joint AMD +
NVIDIA run and the cross-language run are ad hoc, one time, never in CI or verify; the model imports are cheap and
belong in CI.

The table is [`paper_evidence.tsv`](paper_evidence.tsv): one row per experiment, milestone or verification claim of
the paper (the MLSys / TMLR manuscript, `~/CascadeProjects/mlsys/paper` at `0a85f35`: `paper.tex`,
`appendix_milestones.tex` and the other appendices), with the paper's file:line, the release it cites, the test in this
repository that produces it (file:line), what kind of test it is, where its evidence is in this repository, the state
of that evidence and what is still to be done. `tools/tests/test_evidence_in_archive.py` reads the table and fails when
it disagrees with the tree, so the map cannot go stale silently.

## What the release archive (and so Zenodo) holds

Zenodo archives the GitHub release's source archive, which leaves out every path `.gitattributes` marks
`export-ignore`. The evidence homes are in it whole: `docs/verification/`, `docs/tests/latest/`,
`src/core/verify_references/`, `experiments/removed/`, `experiments/tombstones/`, the packaged models
`python_capi/mojolearn_capi/models/`, `verification/`, `tests/native/fixtures/release_references/` and
`docs/measurements/`. The only exclusions are measurements and fixtures, by Andrew's decision of 2026-12-23: the boards
under `bench/results/`, the Mamba fixtures and one build-coverage listing. The test fails when a tracked file of an
evidence home is git-ignored or export-ignored, and when `.gitattributes` gains any other export-ignore rule.

Measurements: not in the archive, by Andrew's decision of 2026-12-23 (row P35).

## The rows by state (35)

- Test and evidence in the archive (`recorded`, 18): P01 P02 P04 P06 P08 P09 P10 P11 P17 P18 P21 P27 to P31 P33 P34.
- Test, evidence in part (`partly recorded`, 6): P05 and P13 and P16 (the release tier's verdict rows are at `v0.9.1`
  and are written again by the 0.9.2 release run), P19 P20 P22 (five model-import lanes have no recorded reference).
- Test, no recorded evidence yet (`not recorded`): P03 (the Arm CPU column's document: the 0.9.2 release writes it),
  P25 (the joint NVIDIA + AMD run: `tools/ops/cross_vendor_once.sh` exists, never run), P32 (the cross-language
  identity test: lane w620 writes it).
- No test in this repository (`not recorded` / `outside repository`): P07 (`verify --cross-check` on a GPU), P23 (a
  program saved on one device and checked on another), P24 (three vendors with an Apple worker), and the historical
  one-time records kept outside the repository: P12 (the trace-card figure), P14 and P15 (the byte-LM controls and the
  CPU recompute: the review supplement), P26 (Mojolearn 162M: archived separately by design, DOI 10.57967/hf/10832).

## What must be built (no test in this repository today)

- P07: a release GPU-gate step that runs `verification.cross_check` on each GPU column and writes
  `docs/tests/latest/release/core-verify/cross-check-<column>.json`. Owner: the orchestrator's next fix wave.
- P23: at the release, the CUDA gate saves the MNIST-12 program with `verification.model`'s report and the Metal column
  runs `verification.model` on it; record `docs/verification/model-reload-cross-device.json`. Owner: the next fix wave.
- P32: the cross-language identity test (`tools/ops/cross_language_once.sh`, `docs/verification/CROSS_LANGUAGE_ONCE.md`,
  record `docs/verification/cross-language-identity.json`): lane w620, in flight.
- P25: exists (`tools/ops/cross_vendor_once.sh`); never run: owed (run list steps 5 to 7).
- P24: a third, Apple, worker needs Andrew's word (no Apple machine is rented).
- P12, P14, P15, P26: the records exist outside this repository (the paper's repository, its review supplement, the
  162M archive). Andrew decides whether each is copied into `docs/verification/` (no machine needed). Their planned
  paths are in the table, and the test keeps those paths inside the archive.

## The model-import lanes: in the `main` tier, each with a fault arm

The verify smoke of the `affected` and `main` tiers ran the lanes of one unit (`nnscvi` on 2026-12-22). It now also
runs THE MODEL-IMPORT LANES, 49 verify lanes listed once in `src/capi/tests/smoke_verify.h`
(`SMOKE_MODEL_IMPORT_LANES`) and run through `verification.lanes(lanes=...)` beside the smoke's unit:

- the three packaged networks `identity.models-catalog.{mnist-12,mobilenet-v3-small,bert-tiny}-run`;
- ONNX read and run: the 11 `identity.sequence-onnx-import*` lanes and `identity.cover2.onnx-read.import`; ONNX write
  and read back: `identity.onnx-port.sequential-write-read` and `identity.onnx-ext.forest.write-load`;
- Hugging Face causal LMs, checkpoints and safetensors: the `hf-causal-lm*`, `nn-pg-causal-lm.*`, `psd-causal-lm*`,
  `cover2.causal-lm.state-step`, `hf-checkpoint.*`, `hf-model-surface.config-from-json` and
  `safetensors-widen-f16` lanes;
- tokenizers: `hf-tokenizer.{decode-bytes,llama3,qwen2}`, the six `tokenizer-json.*` lanes,
  `cover2.tokenizer.from-pretrained`, `bpe-tokenizer.from-files`, `cover2.bpe-tokenizer.ranks-file`;
- tree model files: `trees-import-model`, `trees-import-catboost{,-onehot,-combination}`.

`tools/ops/verdict_table.py` reads the same list (`smoke_model_lanes`): the units holding these lanes (`linear`,
`lmcausal`, `lmtok`, `nnlayer`, `decomposition`, `trees`) join the smoke row's key (`smoke_model_units`), so a change
to any of them runs the smoke again, and the row passes only with the lanes' counts line, no refusal, no unstable lane
and no wrong answer. The release's full verification is unchanged: it runs every lane. Cost, by the lanes' sizes (not
measured): the largest is MobileNet V3 Small, one 224 x 224 forward pass of about 0.06 G multiply-adds; BERT-Tiny a
few M; the rest are graphs of a few nodes, language models of vocabulary 16 and tokenizer files of a few hundred
tokens. That is seconds on the CPU column; the first `main` run states the real seconds in its row.

Every one of the 49 lanes is named by a fault arm on both columns (`tools/identity_lanes/coverage_sabotage.tsv`, read
by `tools/ops/native_fault_runner.py`; the test checks it). Lane w621 added six patches (CatBoost border:
`src/xtrees/checks/sabotage/catboost_split_border_right.patch`; CatBoost integer categories:
`catboost_hash_int.patch`; tokenizer.json encode: `src/transformer/checks/sabotage/hf_tok_encode_first_id.patch`; the
host decode: `hf_tok_decode_host_byte.patch`; the load-while-generating refusal:
`causal_load_while_generating.patch`; ONNX-ML thresholds: `src/core/sabotage/onnx_ml_nodes_values_shift.patch`) and
named 12 lanes in existing arms whose patched code they run (the ONNX reader, the rank file, the BPE trainer's ties,
the CPU GEMM and the GPU RMS norm of the causal LM). None of them has run yet.

On 2026-12-23 five of the 49 lanes have no recorded reference: `models-catalog.mobilenet-v3-small-run`,
`models-catalog.bert-tiny-run`, `sequence-onnx-import-ops.castlike`, `sequence-onnx-import-ops.gather-elements`,
`hf-causal-lm.generate-scores`. Until step 2 below records them they are OWED in the smoke (said, never a pass, never a
failure).

## The run list, in order (the orchestrator's; each result is committed before the release commit)

Nothing below was run by lane w621. `<sha>` is the integration branch's head with this lane merged.

On the laptop (no box):

1. The tool tests and the patches' apply check:
   `bash tools/run_tool_tests.sh tools/tests/test_evidence_in_archive.py tools/tests/test_fault_runner_arms.py tools/test_verdict_table.py`
   and `python3 tools/prebuild_check.py --only audits` (it runs `tools/sabotage_patches_apply_check.py`: the six new
   patches must apply and their lane names must be tests).

On the CPU box:

2. The CPU column's references of the five owed lanes:
   `tools/cpu_central.sh build <sha> --targets host --modes identical --record-all`, then
   `tools/cpu_central.sh summary <id>` and `python3 tools/box_persist.py fetch --tag <the job's tag>`, then
   `python3 tools/ops/gen_verify_table.py --record <fetched>/core-verify/cpu/core-verify.json` (only the reference
   files of the units the report covers change; a lane that DIFFERS refuses the record: then
   `--new-version --explained FILE`, FILE naming each explained lane) and `python3 tools/ops/gen_verify_table.py`
   (the generated tables). Commit `src/core/verify_references/linear.json`, `lmcausal.json` and the regenerated tables.
3. The `main` tier with the model-import lanes: `tools/cpu_central.sh check <sha> main`, then
   `tools/cpu_central.sh evidence <id>`; commit `docs/tests/latest/` (its `verify-smoke cpu` row names the
   model-import lanes' counts and seconds).
4. The fault arms on the CPU column: `python3 tools/ops/native_fault_runner.py --column cpu --lib-dir <the column's
   built split library>` (every arm; `--rows TEXT` keeps the arms whose name or patch holds TEXT, for example
   `--rows catboost`, `--rows hf_tok`, `--rows causal_load`, `--rows onnx_ml`, `--rows import_reader`); every arm
   that names a model-import lane must be CAUGHT.

The joint NVIDIA + AMD run (ad hoc, once; `docs/verification/CROSS_VENDOR_ONCE.md`):

5. `MOJOLEARN_LIB_DIR=<the Apple build's library directory> tools/ops/cross_vendor_once.sh rehearse` (the laptop's
   Apple GPU; must end with the transformer case a MATCH and the tamper run FAIL).
6. `tools/ops/cross_vendor_once.sh prepare <sha> <worktree>`, then, both builds green,
   `tools/ops/cross_vendor_once.sh train <sha>` (the NVIDIA pod and the AMD droplet at the same time).
7. `tools/ops/cross_vendor_once.sh record <sha> --tag <compare job tag>`; commit
   `docs/verification/cross-vendor-training.json`.

At the release (Andrew says when):

8. The release tier: `MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check <frozen sha> release`, then
   `tools/cpu_central.sh evidence <id>`; commit `docs/tests/latest/` (the release checks' rows: tree import, byte LM,
   pretrained, tokenizer).
9. The release's one verification of every column (CPU x86-64, CPU Arm on GitHub's Apple silicon runner, CUDA, PTX,
   HIP, Metal), which writes `docs/tests/latest/release/core-verify/<column>.json.gz` (the Arm column's
   `cpu-arm64-macos.json.gz` among them, row P03): the GPU columns of the five newly recorded lanes are checked against
   the CPU references here.
10. The fault arms on a GPU column: `python3 tools/ops/native_fault_runner.py --column gpu --lib-dir <the GPU
    column's library>`, on the release's NVIDIA machine.

The cross-language run (ad hoc, once, every language installed; lane w620's test):

11. As `docs/verification/CROSS_LANGUAGE_ONCE.md` (lane w620) says; commit
    `docs/verification/cross-language-identity.json`.

After each step that writes a record, update its row's `state` in `paper_evidence.tsv` in the same commit; the test
fails on a row whose record exists while the map says it does not.
