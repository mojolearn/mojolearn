# Byte-level Transformer evidence

This is the maintained release experiment. The historical MLSys summaries and their deliberate backward-kernel
control remain separate. The new experiment uses the checked-in Tiny Shakespeare corpus and manifest, deterministic
initial parameters, the default two-block 34,944-parameter model, two rows of 32 input bytes and AdamW.
It checks all 128 training steps and the 64 steps after checkpoint transfer. The CPU trains continuously and
also replays a GPU continuation. This does not recreate the historical seven-CPU sample.

## Decide what to run

From the frozen checkout, run the following with the directory containing the release controller's
`cpu.record.json.gz`, `metal.record.json.gz`, `cuda.record.json.gz` and `hip.record.json.gz`.
Use the same release run as the ordinary verifier. No extra public verification is required.

```sh
python3 tools/ops/evidence.py status --records "$RELEASE_DIR/records"
```

Reuse the latest record if current. The runner exports unchanged trajectories from the saved record
without retraining when the experiment inputs, bound unit keys, unit bytes and runtime still qualify.
If a changed peer needs an unchanged sender's step-64 binary, retrieve it from the original external run
and place it beside the reused report. Its hash is checked before loading. On changed experiment inputs collect new trajectories. For a change confined
to a column's build keys reuse other qualifying run files and compare the full set again. Preserve failed runs.
Do not rerun an unchanged mismatch or derive a reference from the failing device.

## Collect and compare

Use the release libraries with their shipped unit-key files and runtime libraries in `MOJOLEARN_LIB_DIR`.
Set `MOJOLEARN_RUNTIME_LIB_DIR` to the runtime directory. Use NumPy and the frozen checkout's Python adapter.
Run the continuous jobs concurrently on the respective hosts with DEVICE set to cpu, metal, sm_89 and gfx942.
Each training step depends on the state of its predecessor. The core owns computation and internal parallelism.

```sh
python3 tools/ops/evidence.py run byte-lm --device "$DEVICE" --out "$RUN/$DEVICE/base"
```

Exchange the GPU directories containing `continuous.json` and `step-64.bin` without changing either file.
Resume on Apple from AMD, NVIDIA from Apple, AMD from NVIDIA and CPU from any GPU. PEER points to the
source's `base/byte-lm` directory. This second command runs only the continuation.

```sh
python3 tools/ops/evidence.py run byte-lm --device "$DEVICE" --out "$RUN/$DEVICE/replay" -- --peer "$PEER"
```

Gather the four base and four replay reports on the release checkout. Preserve the raw files outside Git.
The comparison checks every tensor against the same CPU trajectory, including parameters, gradients,
both AdamW moments, loss, held-out logits and binary checkpoint hashes at steps 64 and 128. It substitutes
one gradient digest to check that the comparator detects a difference when the loss agrees. This tests the
comparator only. A diagnostic run with `-- --diagnostic` cannot qualify.

```sh
python3 tools/ops/byte_lm_evidence.py compare "$RUN"/*/base/byte-lm/continuous.json "$RUN"/*/replay/byte-lm/resume.json
python3 tools/ops/evidence.py status --records "$RELEASE_DIR/records"
```

The comparison writes `record.json` here only after agreement. A failed or interrupted comparison
leaves `failure.json` beside the previous record and blocks publication until a successful comparison. The release controller checks this document
against the frozen column keys, attaches a receipt to the candidate, and commits the document with release
evidence. The publication workflow independently rechecks the receipt against its checkout and wheel manifest.
