# Byte LM inference on the CPU

`mojolearn.LanguageModelInference` runs the byte-level decoder language model's
forward pass on a CPU with no GPU. It loads the parameters of a checkpoint
written by `LanguageModelTrainer.export_checkpoint` and returns logits, the
mean next-byte loss, or greedy next bytes.

```python
import mojolearn
model = mojolearn.LanguageModelInference.from_checkpoint("final.checkpoint.json")
logits = model.logits(ids)          # int32 [batch, length] -> float32 [batch, length, 256]
bits = model.loss_bits(batch_ids)   # int32 [2, 33] -> IEEE-754 bits of the mean loss
logits = model.logits(ids, lengths=[32, 5, 17])  # ragged, right-padded rows; padding reads +0.0
```

## What it computes and why it can match the GPUs

There is no new arithmetic. The CPU forward calls the host FP32 oracles that
the Metal, CUDA and HIP kernels are gated against bit for bit, in the order
`training/byte_lm.mojo::_byte_forward_loss` launches those kernels.

| stage | CPU (this path) | GPU kernel it mirrors |
|---|---|---|
| embedding | `emb_forward_oracle` | `identical_embedding_forward_into` |
| each block | `transformer_block_oracle`, fresh cache, prefill at 0 | `llama_decoder_layer_forward` |
| head | `gemm_oracle(OP_NT)` | `identical_gemm_into(..., OP_NT)` |
| loss | `ce_forward_oracle(causal_lm)` | `identical_ce_forward_into` |

That composition is a prediction until the gate below runs on a CPU.

The threaded path (DEVIATIONS 2616 and 2640) computes the same numbers through
host kernels in `training/byte_lm_host_kernels.mojo`. Each kernel performs the
operations its oracle performs, on the same operands, in the same order for
every output value, and changes only what surrounds that arithmetic. There is no
allocation per GEMM cell. Operands are flushed and packed once per call. The
cells of a GEMM row advance together as SIMD lanes, with the flush deferred
behind an exact fallback. Per-element seams run as lanes, and the maxima whose
fold shape the contracts leave free run as a branch-free total-order fold. That
is an argument and not a qualification; the gate and the two checks below are
the qualification.

## Scope

- One model family, the byte LM profile
  `mojolearn.byte-lm.b2-l32-d32-h4-kv2-ff64-v256-blocks2.fp32.v1`.
- FP32, forward only. No training, no backward pass, no optimizer on the CPU.
- By default (`threaded=True`) calls run the kernels described above and split
  batch rows across at most `threads` threads (`None` is one per physical
  core); `threads=1` is the kernels on one core. `threaded=False` runs the
  reference path, the oracles as written, single-threaded scalar loops, and
  stays available for verification. No float crosses a thread and no fold
  changes order, and the gate and the path sweep require both paths to
  reproduce the capture bytes and each other's outputs.
- Ids must be byte values in `[0, 256)`, and anything else raises `ValueError`
  before any native call. The one exception is the last column of a
  `loss_bits` batch, which is only ever a target: `-100` there is ignored, as
  the loss oracle ignores torch's `ignore_index`.
- Every GPU estimator, block and trainer still requires a GPU. On a CPU-only
  install they raise by name on use (DEVIATION 2615).

## The gate

`tools/byte_lm_host_gate.py` (DEVIATION 2613) loads parameters from the retained
three-vendor capture
`bench/results/resume/2026-09-07-root-byte-lm-three-vendor/`, checks every file
against the SHA-256 its own manifest recorded, and requires the CPU loss to
reproduce the recorded 4 loss bytes for

- 8 held-out batches before training (initial parameters),
- 8 held-out batches after 128 steps (final parameters),
- the training batches of the selected steps (parameters before each step).

The capture is Apple's, and its `comparison.json` records that CUDA and HIP
matched it on every one of these bytes, so a match is a match against all three.
The gate also records SHA-256 of fixed logits probes so CPUs can be compared at
full `[batch, length, vocab]` resolution.

The negative control (DEVIATION 2612) is a build with
`-D MOJOLEARN_BYTE_LM_HOST_SABOTAGE=1`, which folds the head product in reverse
order, inside the GEMM kernel on the threaded path. The gate run on that build
must find a mismatch on both paths.

Two Mojo programs check the kernels where the captures cannot reach.
`training/checks/byte_lm_host_kernels_check.mojo` compares every kernel with
its oracle by bits. It covers GEMM shapes with scalar tails, eight-chain groups
and two or three leaves, rows split across calls, and the reversed fold. It
exercises the deferred flush's fallback both forced and triggered by planted
subnormal accumulators, with a self test that the plants would expose a missing
flush. It checks the free-shape maximum against both scalar folds on 20000
planted rows (signed zeros, subnormals, infinities, quiet and signaling NaNs),
and RMS norm, RoPE, whole blocks at head_dim 8 and 6 and the loss at vocab 256
and 300. `training/checks/byte_lm_host_exp_check.mojo` compares the lane-wise
exponential and SiLU with the scalar seams on all 4294967296 Float32 bit
patterns. The lanes pass NaNs through by an integer select, as the scalar seams return
signaling NaNs unchanged.

`tools/byte_lm_host_path_sweep.py` compares the threaded path with the
reference path through the public surface, byte for byte, at every batch from
1 to 8 and every length from 1 to 32, including `next_bytes`, and compares
`loss_bits` on random batches, for three parameter states and thread counts 1,
2 and 3, with seeded ids that reach all 256 byte values. It records one SHA-256
per state over the reference logits of the whole sweep, so reports from
different CPUs can be compared at every shape. CI runs it on every runner.

## Running it

The default is GitHub's free standard runners. `.github/workflows/byte-lm-cpu-gate.yml`
runs both builds, both gates and the fake-binding plumbing tests on ARM64 Linux
(Azure Cobalt 100), Apple M1 macOS and five x86-64 Linux draws, on every push
to `main` or the lane branches that touches the CPU path, and uploads the
reports. GitHub assigns the x86-64 host, so Intel and AMD rows come only from a
report that names the CPU. The workflow also builds both Mojo checks with the binding's
CPU target and runs them on every runner. Locally, from the repository root,
after `bindings/build_byte_lm_host.sh`:

```sh
pixi run mojo build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . training/checks/byte_lm_host_kernels_check.mojo -o kernels_check && ./kernels_check
pixi run mojo build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . training/checks/byte_lm_host_exp_check.mojo -o exp_check && ./exp_check
python tools/byte_lm_host_gate.py --steps all --threads 3
```

A rented CPU-only droplet (DEVIATION 2614) runs the same body. It is the
fallback, not the default: do not overlap it with another lane's GPU legs.

```sh
MOJOLEARN_GEMM_LEG_EXTRA=tools/byte_lm_host_leg.sh \
MOJOLEARN_DO_EXTRA_UPLOAD=/absolute/path/byte_lm_host_capture_payload.tgz \
bash tools/do_extra_leg.sh cpu-intel --minutes 45
```

`cpu-amd` is the AMD twin. The upload is the capture subset `git archive`
excludes, packed at its repository paths; the body unpacks it.
