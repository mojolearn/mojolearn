# Byte LM inference on the CPU

`mojolearn.SmallByteLanguageModelTrainer.for_inference_from_checkpoint(path, device="cpu")` runs the byte-level
decoder language model's forward pass on a CPU with no GPU (with `device="gpu"` the same calls run on a GPU, with
the same bits; it was `LanguageModelInference`, CPU only, until 2026-12-17). It loads the parameters of a checkpoint
written by `LanguageModelTrainer.export_checkpoint` and returns logits, the
mean next-byte loss, or greedy next bytes.

```python
import mojolearn
model = mojolearn.SmallByteLanguageModelTrainer.for_inference_from_checkpoint("final.checkpoint.json", device="cpu")
logits = model.logits(ids)          # int32 [batch, length] -> float32 [batch, length, 256]
bits = model.loss_bits(batch_ids)   # int32 [2, 33] -> IEEE-754 bits of the mean loss
logits = model.logits(ids, lengths=[32, 5, 17])  # ragged, right-padded rows; padding reads +0.0
```

## What it computes and why it can match the GPUs

There is no new arithmetic. The CPU forward calls the host FP32 oracles that
the Metal, CUDA and HIP kernels are gated against bit for bit, in the order
`src/training/byte_lm.mojo::_byte_forward_loss` launches those kernels.

| stage | CPU (this path) | GPU kernel it mirrors |
|---|---|---|
| embedding | `emb_forward_oracle` | `identical_embedding_forward_into` |
| each block | `transformer_block_oracle`, fresh cache, prefill at 0 | `llama_decoder_layer_forward` |
| head | `gemm_oracle(OP_NT)` | `identical_gemm_into(..., OP_NT)` |
| loss | `ce_forward_oracle(causal_lm)` | `identical_ce_forward_into` |

That composition is a prediction until the gate below runs on a CPU.

The threaded path (DEVIATIONS 2616 and 2640) computes the same numbers through
host kernels in `src/training/byte_lm_host_kernels.mojo`. Each kernel performs the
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

The byte LM's C entries are lanes of the core verify: on the CPU column they run against the references every
column shares (`pixi run -e test core-verify-column --target host OUT_DIR`), so a match on a CPU is a match against
the GPU columns.

The negative control (DEVIATION 2612) is a build with
`-D MOJOLEARN_BYTE_LM_HOST_SABOTAGE=1`, which folds the head product in reverse
order, inside the GEMM kernel on the threaded path. The verify run on that build
must find a mismatch.

Two Mojo programs check the kernels where the verify's lanes cannot reach.
`src/training/checks/byte_lm_host_kernels_check.mojo` compares every kernel with
its oracle by bits. It covers GEMM shapes with scalar tails, eight-chain groups
and two or three leaves, rows split across calls, and the reversed fold. It
exercises the deferred flush's fallback both forced and triggered by planted
subnormal accumulators, with a self test that the plants would expose a missing
flush. It checks the free-shape maximum against both scalar folds on 20000
planted rows (signed zeros, subnormals, infinities, quiet and signaling NaNs),
and RMS norm, RoPE, whole blocks at head_dim 8 and 6 and the loss at vocab 256
and 300. `src/training/checks/byte_lm_host_exp_check.mojo` compares the lane-wise
exponential and SiLU with the scalar seams on all 4294967296 Float32 bit
patterns. The lanes pass NaNs through by an integer select, as the scalar seams return
signaling NaNs unchanged.

## Running it

`.github/workflows/byte-lm-cpu-gate.yml` runs the
seeded-initializer digest and both Mojo kernel checks on ARM64 Linux (Azure Cobalt 100), Apple M1 macOS and x86-64
Linux, and uploads the reports. GitHub assigns the x86-64 host, so Intel and AMD
rows come only from a report that names the CPU. Locally, from the repository
root (the checks build on their own; no library is needed):

```sh
pixi run mojo build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I src src/training/checks/byte_lm_host_kernels_check.mojo -o kernels_check && ./kernels_check
pixi run mojo build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I src src/training/checks/byte_lm_host_exp_check.mojo -o exp_check && ./exp_check
```
