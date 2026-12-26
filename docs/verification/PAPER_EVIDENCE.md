# The paper's evidence: every experiment and verification claim, its test and where its record is

Andrew, 2026-12-23: "please see the mlsys paper ... I want whatever is mentioned there to be in the commit and in the
zenodo archive"; "the measurements NO they do NOT go [into the archive]. fixtures no they do not go"; "we are going to
add back in the mlsys the mnist mobilenet bert runs: they are commented out for now but will be added back for 0.9.2";
the joint AMD + NVIDIA run and the cross-language run are AD HOC, ONE TIME, never in CI or verify; the model imports
are cheap and belong in CI.

The table is [`paper_evidence.tsv`](paper_evidence.tsv): one row per experiment, milestone or verification claim of
the paper (the MLSys / TMLR manuscript, `~/CascadeProjects/mlsys/paper` at `0a85f35`: `paper.tex`,
`appendix_milestones.tex` and the other appendices), with the paper's file:line, the release it cites, the test in this
repository that produces it (file:line), what kind of test it is, where its evidence is in this repository, the state
of that evidence and what is still to be done. `tools/tests/test_evidence_in_archive.py` reads the table and fails when
it disagrees with the tree, so the map cannot go stale silently.

## What the release archive (and so Zenodo) holds

Zenodo archives the GitHub release's source archive (`git archive`), which leaves out every path whose `export-ignore`
attribute is set and everything below a directory whose attribute is set. The evidence homes are in it whole:
`docs/verification/`, `docs/tests/latest/`, `src/core/verify_references/`, `experiments/removed/`,
`experiments/tombstones/`, the packaged models `python_capi/mojolearn_capi/models/`, `verification/` and
`tests/native/fixtures/release_references/`. The only exclusions are measurements and fixtures, by Andrew's decision of
2026-12-23: the boards under `bench/results/`, the Mamba fixtures and one build-coverage listing. The test fails when a
tracked file of an evidence home is git-ignored or out of the archive (the file or a directory above it
export-ignored), when the root `.gitattributes` gains any other export-ignore rule, and when any other `.gitattributes`
holds one.

`/verification/records/* export-ignore` was removed by lane w621. Nothing can now enter the archive through that path
that could not before: no tool writes under `verification/records/` (tools/ops/verdict_table.py `MOVED_DIR` only reads
it through git history), the `.gitignore` keeps everything under `verification/` out of the index except `README.md`,
`EVIDENCE.md`, `records/*/README.md` and `records/*/latest/**` (and every `*.log`), `tools/hooks/check_tree_additions.sh`
refuses other additions there, and the release legs' bundles exclude `verification/records` by pathspec themselves
(tools/do_extra_leg.sh `ARCHIVE_EXCLUDES`, tools/runpod_cpu_leg.sh), so their size caps do not depend on the attribute.

`docs/measurements/` (the measurement summaries under `docs/measurements/latest/`) is still in the archive; it holds
measurements, so by Andrew's decision it is not an evidence home, and four of its tracked files
(`docs/measurements/latest/auto/*.json`) match the `.gitignore` rule `/docs/measurements/latest/auto/`. Whether it leaves
the archive is in "For Andrew" below.

Measurements: not in the archive, by Andrew's decision of 2026-12-23 (row P35).

## The rows by state (35)

- Test and evidence in the archive (`recorded`, 17): P01 P02 P04 P06 P08 P09 P10 P11 P18 P21 P27 to P31 P33 P34.
- Test, evidence in part (`partly recorded`, 7): P05 P13 P16 (the release tier's verdict rows are at `v0.9.1` and are
  written again by the 0.9.2 release run), P17 (six networks at `v0.9.1`, one at this head), P19 P20 P22 (five
  model-import lanes have no recorded reference yet).
- Test, no recorded evidence yet (`not recorded`): P03 (the Arm CPU column's document: the 0.9.2 release writes it; the
  0.8.55 claim is archived under that release's DOI), P25 (the joint NVIDIA + AMD run: `tools/ops/cross_vendor_once.sh`
  exists, never run; the 0.8.15 claim is archived under its DOIs), P32 (the cross-language identity test: lane w620),
  P23 (a model saved on an NVIDIA GPU and loaded on the Apple Mac: `tools/ops/model_portability_once.sh`, written by
  lane w901, never run).
- No test in this repository (`not recorded`): P07 (`verify --cross-check` on a GPU), P24 (three vendors with an Apple
  worker).
- Historical records outside the repository (`outside repository`, 4): P12, P14, P15, P26 (next section).

## The four historical records outside the repository

| Row | Where the record is | What the paper cites | So |
|---|---|---|---|
| P12 trace card (Figure fig:card) | `~/CascadeProjects/mlsys` `results/card-diff-knn-ad90dfe.json` (tracked at `0a85f35`, 3,489 bytes; not in the review supplement's zip), transcribed from the `.card` files of Mojolearn commit `ad90dfe` | no archive (paper.tex:674) | not archived anywhere Mojolearn's DOIs reach, and not reproducible (the unpinned square root it located was fixed, DEVIATION 550): copying the record to `docs/verification/trace-card-knn.json` needs no machine and is Andrew's decision |
| P14 backward-pass and other controls | the paper's repository: `results/byte-lm-cpu-training-2026-09-12.json` (the transposed backward operand), `results/byte-lm-cpu-inference-2026-09-11.json` (the reversed output-head fold), `results/gpt3-six-segment-2026-09-28.json` (the zeroed moments); the first two also at `supplement-anon/byte-lm/` of `supplement/review-0855/supplement-anon.zip` | the review supplement (paper.tex:806), no Mojolearn release DOI | runs of 0.8.x (September 2026); copying to `docs/verification/byte-lm-controls.json` is Andrew's decision; today's controls of the same kind are the release's fault arms (run list steps 9 and 10) |
| P15 CPU recompute | `results/byte-lm-cpu-training-2026-09-12.json` of the paper's repository (7 CPUs), also in `supplement-anon/byte-lm/` | the review supplement (paper.tex:806, paper.tex:1443), no Mojolearn release DOI | a 0.8.x run; copying to `docs/verification/byte-lm-cpu-recompute.json` is Andrew's decision |
| P26 Mojolearn 162M | DOI 10.57967/hf/10832 (Hugging Face and Zenodo); summaries in the paper's repository (`results/gpt3-archive-2026-12-04.json`, `results/gpt3-six-segment-2026-09-28.json`) | that DOI, as archived separately from the repository (paper.tex:886-889) | ARCHIVED under its own DOI: nothing to reproduce here |

Rows that cite an older release's own archive, where the evidence therefore IS archived under that DOI: P03 (0.8.55, DOI
10.5281/zenodo.23498691; its records in `evidence-0.8.55.zip`, published with the preprint, public version DOI
10.5281/zenodo.23829034; the zip is in neither the paper's repository nor `~/mojolearn-evidence`), P25 (0.8.15, DOI
10.5281/zenodo.22908627, evidence record 10.5281/zenodo.25502376) and the milestone rows P27 to P31 (each release DOI
and evidence DOI of `appendix_milestones.tex`). Claims the paper makes for 0.9.1 are archived under DOI
10.5281/zenodo.25432273 (paper.tex:787), and those it repeats for 0.9.2 are reproduced by the run list below.

## The MNIST, MobileNet and BERT runs (Andrew: "commented out for now ... added back for 0.9.2")

Audit w621a looked harder than lane w621 and confirms the lane's finding: no commented-out MNIST, MobileNet or BERT line
exists anywhere in the paper's sources. Searched: every `.tex` of `~/CascadeProjects/mlsys` at `0a85f35` (`git grep`),
its working tree (no uncommitted change), its branches `codex/paper-wording-20261014`, `codex/restore-paper-evidence`,
`tables/istella-2026-09-11`, its whole history (`git log --all -S` / `-G` on `%` lines), and the checkouts
`~/CascadeProjects/mlsys-api091` (`92a7f75`) and `~/CascadeProjects/mlsys-inference-copy-clean` (`bf7c9c9`). MNIST-12 and
MobileNet V3 Small are named only in the 0.9.1 release-check sentence (paper.tex:1357-1359; paper.tex:1437 and 1440 of
the two other checkouts); BERT-Tiny is named nowhere (only DistilBERT, on `codex/restore-paper-evidence`, paper.tex:874).
The older runs' records are the paper repository's `results/model-portability-2026-10-20/raw/models/{cuda,hip,metal}/`
`mnist-12.json` and `mobilenet_v3_small.json` (0.8.x; no BERT). When Andrew adds the rows back, they map to row P22:

| Run | Test (CI `main` tier and the release's verification) | Reference at this head |
|---|---|---|
| MNIST-12 | `identity.models-catalog.mnist-12-run` (src/core/schema/verify_lanes.d/G10.json:1074); and `release_pretrained_check` | `src/core/verify_references/linear.json` (recorded); `tests/native/fixtures/release_references/pretrained.tsv` |
| MobileNet V3 Small | `identity.models-catalog.mobilenet-v3-small-run` (G10.json:1080) | none yet: run list step 2 records it into `linear.json` |
| BERT-Tiny | `identity.models-catalog.bert-tiny-run` (G10.json:1088) | none yet: run list step 2 records it into `linear.json` |

All three MUST have their reference recorded and committed (in the archive) before the 0.9.2 release commit.

## What must be built (no test in this repository today)

- P07: a release GPU-gate step that runs `verification.cross_check` on each GPU column and writes
  `docs/tests/latest/release/core-verify/cross-check-<column>.json`. Owner: the orchestrator's next fix wave.
- P23: exists (`tools/ops/model_portability_once.sh`, `docs/verification/MODEL_PORTABILITY_ONCE.md`, lane w901; record
  `docs/verification/model-portability.json`); never run: owed, once, on request (run list step 12).
- P32: the cross-language identity test (`tools/ops/cross_language_once.sh`, `docs/verification/CROSS_LANGUAGE_ONCE.md`,
  record `docs/verification/cross-language-identity.json`): lane w620, in flight.
- P25: exists (`tools/ops/cross_vendor_once.sh`); never run: owed (run list steps 4 to 6).
- P24: a third, Apple, worker needs Andrew's word (no Apple machine is rented).
- P12, P14, P15: Andrew decides whether each record is copied into `docs/verification/` (no machine needed). Their
  planned paths are in the table, and the test keeps those paths inside the archive.

## The model-import lanes: in the `main` tier, each with a fault arm

The verify smoke of the `affected` and `main` tiers ran the lanes of one unit (`nnscvi` on 2026-12-22). It now also
runs THE MODEL-IMPORT LANES, 49 verify lanes listed once, as data, in
[`src/capi/tests/verify_smoke_lanes.txt`](../../src/capi/tests/verify_smoke_lanes.txt): the C runner reads the file once
per smoke (`src/capi/tests/smoke_verify.h` `verify_smoke_lanes`; a file that cannot be read or names no lane fails the
smoke) and runs them through `verification.lanes(lanes=...)` beside the smoke's unit. The names are defined once, in the
schema; the file holds no second copy of them in C (audit w621a moved them out of the C source, where lane w621 had put
them). The lanes:

- the three packaged networks `identity.models-catalog.{mnist-12,mobilenet-v3-small,bert-tiny}-run`;
- ONNX read and run: the 11 `identity.sequence-onnx-import*` lanes and `identity.cover2.onnx-read.import`; ONNX write
  and read back: `identity.onnx-port.sequential-write-read` and `identity.onnx-ext.forest.write-load`;
- Hugging Face causal LMs, checkpoints and safetensors: the `hf-causal-lm*`, `nn-pg-causal-lm.*`, `psd-causal-lm*`,
  `cover2.causal-lm.state-step`, `hf-checkpoint.*`, `hf-model-surface.config-from-json` and
  `safetensors-widen-f16` lanes;
- tokenizers: `hf-tokenizer.{decode-bytes,llama3,qwen2}`, the six `tokenizer-json.*` lanes,
  `cover2.tokenizer.from-pretrained`, `bpe-tokenizer.from-files`, `cover2.bpe-tokenizer.ranks-file`;
- tree model files: `trees-import-model`, `trees-import-catboost{,-onehot,-combination}`.

None is `gpu_only`: the smoke is the CPU column's. `tools/ops/verdict_table.py` reads the same file
(`smoke_model_lanes`): the units holding these lanes (`linear`, `lmcausal`, `lmtok`, `nnlayer`, `decomposition`, `trees`)
join the smoke row's key (`smoke_model_units`), so a change to any of them runs the smoke again. That reruns only these
49 lanes and the smoke's unit: no unit is rebuilt for it (the `main` tier builds only units whose build key moved and
takes the rest from the unit store; verify's tables are data read at run time, so the list is no build input), and no
unit's verify rows run (they are the release's). The row passes only with the lanes' counts line, every listed lane run
(a lane the library left out fails it), no refusal, no unstable lane, a differ only with the lanes' own RECORD OWED word,
and their answers line with no wrong answer. The release's full verification is unchanged: it runs every lane. Cost, by
the lanes' sizes (not measured): the largest is MobileNet V3 Small, one 224 x 224 forward pass of about 0.06 G
multiply-adds; BERT-Tiny a few M; the rest are graphs of a few nodes, language models of vocabulary 16 and tokenizer
files of a few hundred tokens. That is seconds on the CPU column; the first `main` run states the real seconds in its row.

A LANE WITH NO RECORDED REFERENCE. On 2026-12-23 five of the 49 have none: `models-catalog.mobilenet-v3-small-run`,
`models-catalog.bert-tiny-run`, `sequence-onnx-import-ops.castlike`, `sequence-onnx-import-ops.gather-elements` (all
`linear`), `hf-causal-lm.generate-scores` (`lmcausal`). The core answers each OWED (verdict exit 5); the C runner says
`verify NOT VERIFIED: N lanes of lanes model-import OWED`; the smoke row PASSES (its answer and refusal checks still
judge them; a round never records a reference, AGENTS.md part 1) and its detail counts them in the words
`N owed (REFERENCE OWED: N lanes have no recorded reference; record the CPU column)`, so the owed lanes are stated and
counted, never silent and never blocking an integration run. The orchestrator records them at once (run list step 2).

Every one of the 49 lanes is named by a fault arm on both columns (`tools/identity_lanes/coverage_sabotage.tsv`, read
by `tools/ops/native_fault_runner.py`; the test checks it). Lane w621 added six patches (CatBoost border:
`src/xtrees/checks/sabotage/catboost_split_border_right.patch`; CatBoost integer categories:
`catboost_hash_int.patch`; tokenizer.json encode: `src/transformer/checks/sabotage/hf_tok_encode_first_id.patch`; the
host decode: `hf_tok_decode_host_byte.patch`; the load-while-generating refusal:
`causal_load_while_generating.patch`; ONNX-ML thresholds: `src/core/sabotage/onnx_ml_nodes_values_shift.patch`) and
named 12 lanes in existing arms whose patched code they run (the ONNX reader, the rank file, the BPE trainer's ties,
the CPU GEMM and the GPU RMS norm of the causal LM). Each applies with no offset (audit w621a also moved the hunk
headers of the five existing patches those lanes joined), and audit w621a re-derived from the code what each moves
(written beside each arm). None of them has run yet: running fault arms is release-only (step 9 and 10).

## The run list, in order (the orchestrator's; each result is committed before the release commit)

Nothing below was run by lane w621 or audit w621a. `<sha>` is the integration branch's head with this lane merged.

On the laptop (no box):

1. The tool tests and the patches' apply check:
   `bash tools/run_tool_tests.sh tools/tests/test_evidence_in_archive.py tools/tests/test_fault_runner_arms.py tools/tests/test_verdict_table.py`
   and `python3 tools/prebuild_check.py --commit <sha> --only audits` (it runs the commit's
   `tools/sabotage_patches_apply_check.py`: every patch must apply and be named by an arm).

On the CPU box, THE CPU COLUMN FIRST (a column may be recorded in advance, as soon as its binaries exist: AGENTS.md
part 4, "Every check runs once per content"; the release takes the record as it is):

2. The CPU column's references of the five owed lanes:
   `tools/cpu_central.sh build <sha> --targets host --modes identical --full-verify --record-all` (`--full-verify` is
   what runs the CPU column, `core-verify/cpu/core-verify.json`, with `--allow-owed`; `--record-all` takes no unit from a
   prior record, so the units holding the owed lanes run; without `--full-verify` the build runs no column), then
   `tools/cpu_central.sh wait <id>` and `python3 tools/box_persist.py fetch --tag <the job's tag>`, then
   `python3 tools/ops/gen_verify_table.py --record <fetched>/core-verify/cpu/core-verify.json` (it writes the tables
   too; only the reference files of the units the report covers change; a lane that DIFFERS refuses the record: then
   `--new-version --explained FILE`, FILE naming each explained lane). Commit `src/core/verify_references/linear.json`,
   `lmcausal.json` (and any other unit file the record moved) with the regenerated tables, and in the same commit add
   the five lanes' `#estimator:` keys to rows P19, P20 and P22 of `paper_evidence.tsv`.
3. The `main` tier with the model-import lanes: `tools/cpu_central.sh check <sha> main`, `tools/cpu_central.sh wait
   <id>`, then `tools/cpu_central.sh evidence <id>`; commit `docs/tests/latest/` (its `verify-smoke cpu` row names the
   model-import lanes' counts and seconds, and no REFERENCE OWED once step 2 is in).

The joint NVIDIA + AMD run: AD HOC, ONE TIME, only on Andrew's word, never in CI, verify or a release
(`docs/verification/CROSS_VENDOR_ONCE.md`):

4. `MOJOLEARN_LIB_DIR=<the Apple build's library directory> tools/ops/cross_vendor_once.sh rehearse` (the laptop's
   Apple GPU; must end with the transformer case a MATCH).
5. `tools/ops/cross_vendor_once.sh prepare <sha> <worktree>`, then, both builds green,
   `tools/ops/cross_vendor_once.sh train <sha>` (the NVIDIA pod and the AMD droplet at the same time).
6. `tools/ops/cross_vendor_once.sh record <sha> --tag <compare job tag>`; commit
   `docs/verification/cross-vendor-training.json`.

At the release (Andrew says when; `pixi run release 0.9.2 --plan` names each step):

7. The release tier, which the release tool submits itself (`MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check
   <frozen sha> release`, then `tools/cpu_central.sh evidence <id>`); commit `docs/tests/latest/` (the release checks'
   rows: tree import, byte LM, pretrained, tokenizer).
8. The release's one verification of every column (`pixi run release 0.9.2`: CPU x86-64, CPU Arm on GitHub's Apple
   silicon runner, one NVIDIA, one AMD, Apple), which writes `docs/tests/latest/release/core-verify/<column>.json.gz`
   (the Arm column's `cpu-arm64-macos.json.gz` among them, row P03): the GPU columns of the five newly recorded lanes
   are checked against the CPU references here.
9. The fault arms on the CPU column (release only, AGENTS.md part 1): `python3 tools/ops/native_fault_runner.py
   --column cpu --lib-dir <the CPU column's built split library>` (every arm; `--rows TEXT` keeps the arms whose name or
   patch holds TEXT, for example `--rows catboost`, `--rows hf_tok`, `--rows causal_load`, `--rows onnx_ml`,
   `--rows import_reader`); every arm that names a model-import lane must be CAUGHT.
10. The fault arms on the GPU column: `python3 tools/ops/native_fault_runner.py --column gpu --lib-dir <the GPU
    column's library>`, on the release's NVIDIA machine.

The cross-language run: AD HOC, ONE TIME, only on Andrew's word, every language installed, never in CI, verify or a
release (lane w620's test):

11. As `docs/verification/CROSS_LANGUAGE_ONCE.md` (lane w620) says; commit
    `docs/verification/cross-language-identity.json`.

The saved-model portability run (row P23): AD HOC, ONE TIME, on request, never in CI, verify or a release; its save job
runs on the NVIDIA rental of steps 5 and 11, its other stages on the laptop:

12. As `docs/verification/MODEL_PORTABILITY_ONCE.md` (lane w901) says; commit
    `docs/verification/model-portability.json`.

After each step that writes a record, update its row's `state` in `paper_evidence.tsv` in the same commit; the test
fails on a row whose record exists while the map says it does not.

## For Andrew: sentences to revisit

The paper is Andrew's text in another repository; nothing there was edited. These sentences no longer match what this
repository can support today:

- paper.tex:637-638, "Version 0.9.1 ships 3,746 references, one per lane, compiled into the core library." Today the
  references, the index and the per-unit tables are data files read at run time
  (`python_capi/mojolearn_capi/models/verify_*.rows`, `src/core/verify_references/<unit>.json`; lane w591, 2026-12-21),
  not compiled into the library.
- paper.tex:803-805, "Five release checks: multi-GPU training, import of XGBoost, LightGBM and CatBoost models, the
  128-step byte-level language model, six pretrained networks, and 13 Hugging Face tokenizers." Today there are four
  release checks (`tests/native/release_*_check.mojo`): tree import, the byte LM, ONE pretrained network (MNIST-12) and
  ONE tokenizer file (Andrew, 2026-12-19); multi-GPU training is the verify's multi-driver check of every release's
  verification; MobileNet V3 Small and BERT-Tiny are verify lanes of the `main` tier and the release's verification.
- paper.tex:830-831, "Six pretrained models imported through PyTorch or ONNX produce matching output digests across the
  three GPU vendors on fixed inputs." Today: three packaged networks (MNIST-12, MobileNet V3 Small, BERT-Tiny) as verify
  lanes, MNIST-12 also as the release check; ResNet-18 is in the one-time portability test only (row P23);
  ResNet-50, SmolLM2-135M and SqueezeNet 1.1 have no test.
- paper.tex:831-832, "A program saved on NVIDIA also reloads on Apple with the same output digest." The test
  that saves on one device and checks on another is written (`tools/ops/model_portability_once.sh`) and has not run
  (row P23).
- paper.tex:1337-1340, "The version 0.9.1 release check trains composed models with several logical shards on one
  device and joins two worker processes to one coordinator". True of 0.9.1; since 2026-12-19 it is the verify's
  multi-driver check, not a release check.
- paper.tex:1357-1361, "The version 0.9.1 release check imports six pretrained networks ... ResNet-18 is also saved and
  checked with verify-model". True of 0.9.1 (its archive holds all six); the 0.9.2 release check imports one network,
  and nothing in it saves ResNet-18 or checks it with verify-model (the portability test of row P23 saves one, once).
- paper.tex:823-827 (the `%` TODO), "commit the records under verification/records/<release>/custom_models/". That path
  is ignored by `.gitignore` (`/verification/**` keeps only `records/*/latest/**` and the READMEs), so a record there
  would not be committed; the repository's home for such records is `docs/verification/`, and the custom models are
  verify lanes whose evidence is the column documents (row P21).
- paper.tex:650-654, "The verify --cross-check command ... runs on any supported GPU". The command exists
  (`src/core/verify_documents.mojo` `verify_cross_check`), but no test runs it on a GPU and keeps its answer (row P07).

Andrew's decisions this map needs: whether `docs/measurements/` leaves the archive (it holds measurements, now in it);
whether the records of P12, P14 and P15 are copied from the paper's repository into `docs/verification/`; whether an
Apple worker is rented for P24.
