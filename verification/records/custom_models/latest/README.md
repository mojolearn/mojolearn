# Custom-model records

A small, ad hoc check, run by hand, that custom and imported models give the same bits on every device column (CPU,
Apple Metal, NVIDIA, AMD) in `identical` mode, computed by the Mojolearn core through its C interface. It is not part
of `python -m mojolearn verify`, of the release gate, of the merge checks or of CI, and it changes none of them.

This directory holds the last comparison only: each `compare` replaces everything here but this file. Git history
keeps the earlier ones.

## What the record is

- `table.md` and `table.json`: one row per case and output, one column per device. A cell is MATCH when that output's
  digest is the row's most common one and DIFFER when it is not; a verdict row's cell is the core's own verdict for
  a saved model checked against the sidecar written when it was saved. `table.json` keeps the digests, each skipped
  or failed cell's text, the commit and library version the runs were built from, and the date of the comparison.
- `<host>-<device>/rows.jsonl` and `<host>-<device>/box.json` of each run: one row per (case, output) with its
  status and value; the box file holds the commit, the core library's file name, SHA-256, ABI version and schema
  hash, the SHA-256 of every committed input and model file, the host, OS, CPU, GPU and driver, and each case's time.

No model, output array or saved file is committed: only the rows, the box files and the tables.

## The cases

`tests/custom_models/cases.json` lists them; every input is a committed file of raw words made by integer arithmetic
(`tests/xlang_identity/gen_cases.py`, `tests/custom_models/gen_models.py`). The runner,
`tests/custom_models/run_cases.py`, drives each case through the C library with the Python package generated over it
(`python_capi/mojolearn_capi`); every value it records is the core's: the C library's `digest` of an array or a
text, or a digest or verdict from the core's `verify_model`.

- A saved program and its sidecar: a program captured in a session, run, saved (the core writes
  `<file>.verify.json` beside it) and checked against its own sidecar.
- Six imported models: MNIST-12 (the original ONNX file, committed with the package), and MobileNet V3 Small,
  ResNet-18, ResNet-50, SmolLM2 and SqueezeNet 1.1 as tiny ONNX models with the same operators and block structure
  (their pretrained files are tens to hundreds of megabytes, so the committed models are small stand-ins written by
  `gen_models.py`).
- Custom models trained and predicted: a `Sequential` written as a recipe by the core, trained three epochs from
  it, predicted, saved and checked against its sidecar; a session program trained with `Program.fit`, predicted,
  saved and checked.
- Moved across machines (with `run --peer`): the saved program and the saved `Sequential` checkpoint of another
  machine's run, checked on this machine by the core's `verify_model` against the sidecars that machine wrote.

## How to regenerate it

On each machine, with the column's core library built (`tools/ops/capi_build.sh --target <host|metal|sm_80|sm_89|gfx942>
--mode identical`, one compiler thread) and the Python package generated over it:

    python3 tools/ops/custom_model_evidence.py run --device cpu --out <run_cpu>
    python3 tools/ops/custom_model_evidence.py run --device sm_89 --out <run_nvidia>
    python3 tools/ops/custom_model_evidence.py run --device metal --out <run_apple> --peer <run_nvidia>

The last line checks, on Apple, the program and the checkpoint saved on NVIDIA. Then, anywhere, over the run
directories of every machine:

    python3 tools/ops/custom_model_evidence.py compare <run_cpu> <run_nvidia> <run_apple> ...

`compare` exits 1 when an output has two digests among its cells, when fewer than two devices produced a digest,
when a verdict is not MATCH, when an expected cell is missing or failed, and when a run's case failed. A case whose
peer is not given is recorded as skipped.
