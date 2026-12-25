# The saved-model portability test (one time, on request)

**THE SAVED-MODEL PORTABILITY TEST (a model trained and saved on one vendor's GPU, loaded on another vendor's).**
**ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.**
**It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository**
**(docs/verification/model-portability.json), where the release archive (and so Zenodo) holds it.**
**Do NOT add it to CI, to verify, to the release tool or to any tier.**

The claim (the paper): a model trained and saved on an NVIDIA GPU is carried to an Apple Mac, loaded there, and its
inference results are bitwise identical, in `identical` mode. Cross-vendor verification runs the same model
independently on each device; this test shows that the SAVED FILE itself is portable.

## What runs

| Part | Where | What |
|---|---|---|
| The command | `tools/ops/model_portability_once.sh` | `plan`, `rehearse`, `save`, `load`, `compare`, `record`; the package each stage runs; the box job's form |
| The stages, the rules, the record | `tools/ops/model_portability_once.py` | the models through the public Python package, the documents, the compare |
| Its tests | `tools/tests/test_model_portability_once.py` | every rule of the compare over made-up documents, the refusals, that nothing automatic runs it |

| Model | Class | Trained | Saved with | Loaded with |
|---|---|---|---|---|
| ResNet-18, as torchvision's `resnet18(num_classes=10)`: 11,181,642 parameters | `Sequential` | 20 images of 3 x 32 x 32, cross-entropy, SGD with momentum, 4 steps | `save(path, optimizer=False)` | `Sequential.load(path)` |
| ResNet-18 with torchvision's published ImageNet weights (`resnet18_imported`), the network of the 2026-10-20 run | `Program` | not trained: imported from its ONNX file with `import_model` | `save(path)` | `ops.Session().load_program(path)` |
| Logistic regression | `LogisticRegression` | 200 rows of 8 features, at most 20 L-BFGS iterations | `save(path)` | `LogisticRegression.load(path)` |
| Causal transformer, that of the joint AMD + NVIDIA test ([CROSS_VENDOR_ONCE.md](CROSS_VENDOR_ONCE.md)): 5,696 parameters | `LanguageModelTrainer` | AdamW, 4 steps of 2 sequences of 8 tokens | `save(path)` | `LanguageModelTrainer.load(path)` |

The inputs are fixed integers over a power of two, exact in float32, made in the script; the only random numbers are
the library's own, from seed 0. The first ResNet-18 is trained here from scratch, from the library's initial weights.
`Sequential.max_pool2d` has no padding, so its stem pads with `zero_pad2d(1)` and then pools. This gives the values of
torchvision's padded pool only because the padding comes directly after the stem's ReLU: its output is never below zero,
so a padded zero never exceeds the largest value of a window.

The second ResNet-18 is the network of the 2026-10-20 run: the ONNX file
`~/.cache/mojolearn-evidence/custom_models/resnet18.onnx` (46.8 MB; dataset store key
`models/custom_models/resnet18.onnx`; every stage checks its pinned sha256; `--imported` names another place). It is
imported with its weights and saved as a program. For it, "trained from scratch on the target" below means imported again
on the target from that ONNX file.

1. **save**, on the source machine: each model is made, trained and saved; the trained model runs a fixed batch.
   `save.json` holds, per model, the file's sha256 and length, each output's dtype, shape, digest (the library's own)
   and the sha256 of its bytes; and the device, the driver, the library's version and schema hash, and the commit.
2. **load**, on the target machine: each carried file's sha256 is checked, the file is loaded in a process that never
   trained, and the same batch is run. For the two ResNet-18 files the library's own report written at the save
   (`<file>.verify.json`) is judged by `mojolearn.verification.model`. In separate processes that never see the files,
   every model is trained from scratch on the target and runs the same batch.
3. **load --tamper**, on the target machine, the fault arm: one byte of one weight of a copy of each file is flipped
   and the copy is loaded.
4. **compare**, anywhere. It passes only when all of these hold; every difference is named in words:
   - both machines ran the same commit and the same library version and schema hash, in `identical` mode, and the two
     devices are of different vendors, as the library and each model report the device they ran on (a model that ran on
     another device, a GPU request served on the CPU for one, already fails its stage);
   - every model is there, and the file loaded is the file saved, byte for byte;
   - three equal digests for every output: the model on the source, the saved file loaded on the target, and the
     model trained from scratch on the target;
   - the library's own report of each carried ResNet-18 file says MATCH;
   - the same rules over the tampered files FAIL for every model, because the library refuses the file or an output
     differs. A changed sha256 alone does not count.

The devices are parameters: `cpu`, `nvidia`, `amd`, `apple`. AMD to Apple and Apple to NVIDIA are the same commands
with other words. Only NVIDIA to Apple is recorded.

## How to run it (orchestrator)

`C` is the full commit under test, on a pushed branch. `WT` is a clean checkout of `C` on this Mac. `URL` is the
download base of the GitHub release that holds the packages of `C`, and `REL/dist/macos` holds the macOS wheels with
`SHA256SUMS` (both as for the cross-language test, [CROSS_LANGUAGE_ONCE.md](CROSS_LANGUAGE_ONCE.md)). Python is 3.10
or later; `MP_PYTHON` names another than `python3`.

**The rehearsal,** on this Mac, before anything is rented. It proves the stages, the files, the compare and the fault
arm; every document says it is a rehearsal and none can be recorded:

```
cd WT
tools/ops/model_portability_once.sh rehearse --dist REL/dist/macos                   # CPU to CPU
tools/ops/model_portability_once.sh rehearse --target apple --dist REL/dist/macos    # CPU to this Mac's GPU
```

Before wheels exist, a built library serves with this checkout's Python adapter (numpy is needed):
`MOJOLEARN_LIB_DIR=<the library directory> tools/ops/model_portability_once.sh rehearse`.
Green ends with `rehearsal PASS (cpu -> cpu): every model's three digests are equal; the tampered files and the moved digest FAIL`.

The rehearsal and the load stage read the pretrained ResNet-18 from its ONNX file at the place above. When this Mac does
not hold it: `sh tools/dataset_store.sh pull models/custom_models/resnet18.onnx`.

**save, on the NVIDIA pod.** The test rents nothing: it is one short job of the shared pod, best run on the rental of
the other one-time tests (`MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up` when there is none):

```
cd WT
tools/nvidia_central.sh sync mport WT
sh tools/dataset_store.sh stage "$(tools/nvidia_central.sh ssh-target mport)" models/custom_models/resnet18.onnx
tools/nvidia_central.sh submit mport --note "model portability once" --results box-out/mp-save \
    --env MP_STAGE=save --env MP_DEVICE=nvidia --env MP_COMMIT=C --env MP_URL=URL tools/ops/model_portability_once.sh
tools/nvidia_central.sh status <the job id it prints>
```

**The carry.** The job's results, the model files with them, are uploaded to R2 from the pod and fetched to this Mac:

```
EV=~/mojolearn-evidence/model-portability/C
TAG=$(bash -c '. tools/ops/once_driver.sh; once_tag_of_job <the job id>')
python3 tools/box_persist.py fetch --tag "$TAG" --dest $EV/fetched --extract
SAVE=$(dirname "$(find $EV/fetched -name save.json)")
```

**load, on this Mac.** It is the only Apple machine of this test. No other is ever rented or used.

```
tools/ops/model_portability_once.sh load --device apple --commit C --from "$SAVE" --out $EV/load --dist REL/dist/macos
tools/ops/model_portability_once.sh load --tamper --device apple --commit C --from "$SAVE" --out $EV/tamper --dist REL/dist/macos
```

**compare and record.**

```
tools/ops/model_portability_once.sh compare --commit C --source nvidia --target apple --save "$SAVE" \
    --load $EV/load --tampered $EV/tamper --out $EV/verdict.json
tools/ops/model_portability_once.sh record --commit C --verdict $EV/verdict.json
```

`compare` ends with status 0 and `model portability nvidia -> apple: PASS`, and names per model what caught the flipped
byte. Over the tampered files alone (`--load $EV/tamper`, without `--tampered`) it ends with status 1. A red compare is a defect to
fix in code; the stages are not run again on unchanged code.

A pair whose target is a rented machine carries the save directory there first, and its job is submitted with
`MP_STAGE=load` (then `tamper`), `MP_DEVICE` and `MP_FROM=<the directory on the box>`. On the AMD droplet a job is
`tools/do_amd_steward.sh run <tag> <results> "MP_STAGE=save MP_DEVICE=amd MP_COMMIT=C MP_URL=URL bash tools/ops/model_portability_once.sh"`.
Before a job, the ONNX file is staged on the droplet as on the pod, with `tools/do_amd_steward.sh ssh-target`.

Each stage prints one line per model with its seconds and peak memory, then its busy cores of the allocation. A model
is stopped after 1800 seconds (`--timeout`). As many models run side by side as the cores and the memory allow: 4 GB a
model, or the largest peak the save stage measured when that is more (`--workers` sets the number).

## The record

`docs/verification/model-portability.json` is the compare's document, copied unchanged and committed before the
release commit. It holds the commit, the date, per model its training, its file's sha256 and length and its output
digests, the fault arm's result, and the three stage documents whole: both machines' GPU, driver, operating system,
package files and library, and every digest. `record` judges the stages again and writes only a passing NVIDIA to
Apple verdict of the installed wheels, with the fault arm. Public text cites this file and states no result of its
own. Complete results stay in `~/mojolearn-evidence/model-portability/`.

## The run of 2026-10-20

The claim was first shown by hand on 2026-10-20: a ResNet-18 program with imported weights, saved on an NVIDIA RTX 3090
and checked on an Apple M4, output digest `b71faa2876f07f24`. That record stays as it is, dated historical evidence of
an earlier release: `results/model-portability-2026-10-20/` of the paper's repository (`README.md`, `raw/reload/`),
which row P23 of [paper_evidence.tsv](paper_evidence.tsv) names. It is not evidence for a later release.
