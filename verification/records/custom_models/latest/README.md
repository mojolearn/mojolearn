# Custom-model records

A small, ad hoc check, run by hand, that custom and imported models give the same bits on every device column (Arm and
x86 CPU, Apple Metal, NVIDIA, AMD) in `identical` mode, computed by the Mojolearn core through its C interface, held
sentence by sentence against the paper's section 6.2 and Appendix C.4. It is not part of `python -m mojolearn verify`,
of the release gate, of the merge checks or of CI, and it changes none of them.

This directory holds the last comparison only: each `compare` replaces everything here but this file. Git history
keeps the earlier ones.

## What the record is

- `claims.md` (and `record.json`, `cases.jsonl`): one row per sentence of section 6.2 (the claim, the cases that back
  it, the columns present, MATCH / DIFFER / NOT RUN and why), then one row per model as Appendix C.4 lists them (the
  published source's URL, bytes and SHA-256, the imported file's SHA-256 and its operators, the input, the output
  digest per column).
- `table.md` and `table.json`: one row per case and output, one column per device column (the CPU's labelled with its
  architecture: `cpu-aarch64`, `cpu-x86_64`). A cell is MATCH when that output's digest is the row's most common one
  and DIFFER when it is not; a verdict row's cell is the core's own verdict for a saved model checked against the
  sidecar written when it was saved. `table.json` keeps the digests, each skipped or failed cell's text, the commit
  and library version the runs were built from, and the date of the comparison.
- `<host>-<device>/rows.jsonl` and `<host>-<device>/box.json` of each run: one row per (case, output) with its status
  and value (a reloaded model's row names the column that saved it and the column that reloaded it, with both output
  digests); the box file holds the stamp (commit, library file, SHA-256, ABI version and schema hash, host, OS, CPU
  and its architecture, GPU and driver), the SHA-256 of every committed input and model file, each pretrained model's
  provenance, and each case's time.

No model, output array or saved file is committed: only the rows, the box files and the tables.

## The cases

`tests/custom_models/cases.json` lists them in two tiers; every input is a committed file of raw words made by integer
arithmetic (`tests/xlang_identity/gen_cases.py`, `tests/custom_models/gen_models.py`). The runner,
`tests/custom_models/run_cases.py`, drives each case through the C library with the Python package generated over it
(`python_capi/mojolearn_capi`); every value it records is the core's: the C library's `digest` of an array or a
text, or a digest or verdict from the core's `verify_model`.

Tier `pretrained`, the six models of Appendix C.4, at its input shapes (batch one; 1 x 3 x 224 x 224 for the four
ImageNet-shaped networks, 1 x 1 x 28 x 28 for MNIST-12, 32 token ids for SmolLM2-135M):

- MNIST-12 and ResNet-50 v1: the ONNX model zoo's files, converted from opset 12 to 13.
- MobileNet V3 Small, ResNet-18, SqueezeNet 1.1: torchvision's published IMAGENET1K_V1 weights, exported from PyTorch
  to ONNX (`torch.onnx.export`, opset 17).
- SmolLM2-135M: the Hugging Face files at a pinned revision, its logits exported from PyTorch to ONNX the same way.

None is committed or uploaded. `custom_model_evidence.py fetch` downloads each from its own published location by the
URL and SHA-256 pinned in the cases file (a checksum that differs is refused), and `tests/custom_models/export_pretrained.py`
prepares the ONNX file the core imports (import_model takes ONNX, opset 13 or later); that file's SHA-256 is pinned too,
so two machines never compare two different models. The ResNet-18 program is also saved, for the reload case.

Tier `smoke` (seconds; a pre-check):

- A saved program and its sidecar: a program captured in a session, run, saved (the core writes `<file>.verify.json`
  beside it) and checked against its own sidecar.
- Six tiny imported models: MNIST-12 (the committed converted file) and MobileNet V3 Small, ResNet-18, ResNet-50,
  SmolLM2 and SqueezeNet 1.1 as tiny ONNX models with the same operators and block structure (`gen_models.py`).
- Custom models trained and predicted: a `Sequential` written as a recipe by the core, trained three epochs from it,
  predicted, saved and checked against its sidecar; a session program trained with `Program.fit`, predicted, saved and
  checked.

Moved across columns (`run --peer <the saving column's run directory>`, any pair): the saved programs (the smoke
program and the pretrained ResNet-18) and the saved `Sequential` checkpoint of another column's run, reloaded on this
machine and checked by the core's `verify_model` against the sidecars that machine wrote.

## How to regenerate it

Once, where onnx, torch, torchvision and transformers are installed: `python3 tools/ops/custom_model_evidence.py pin`
fills the pins still empty in the cases file (commit it). On each machine, with the column's core library built
(`tools/ops/capi_build.sh --target <host|metal|sm_80|sm_89|gfx942> --mode identical`) and the Python package generated
over it:

    python3 tools/ops/custom_model_evidence.py fetch
    python3 tools/ops/custom_model_evidence.py run --device cpu --out <run_cpu>          (an Arm host and an x86 host)
    python3 tools/ops/custom_model_evidence.py run --device sm_89 --out <run_nvidia>
    python3 tools/ops/custom_model_evidence.py run --device gfx942 --out <run_amd>
    python3 tools/ops/custom_model_evidence.py run --device metal --out <run_apple> --peer <run_nvidia>

The last line reloads, on Apple, the programs and the checkpoint saved on NVIDIA (copy the NVIDIA run directory to the
Apple machine first). `--tier smoke` runs the fast tier alone. Then, anywhere, over the run directories of every
machine:

    python3 tools/ops/custom_model_evidence.py compare <run_cpu_arm> <run_cpu_x86> <run_nvidia> <run_amd> <run_apple>

`compare` exits 1 when an output has two digests among its cells, when fewer than two columns produced a digest, when
a verdict is not MATCH, when an expected cell is missing or failed, and when a run's case failed. A case whose peer is
not given is recorded as skipped.
