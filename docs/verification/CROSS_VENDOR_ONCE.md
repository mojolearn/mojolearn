# The cross-vendor training test (one time, on request)

One causal transformer language model is trained by two GPUs of different vendors at the same time: a worker on an
NVIDIA GPU and a worker on an AMD GPU, each in its own machine, joined over the network to one Coordinator. The test
passes when, after every step and at the end, both workers' training states and each machine's own one-device,
one-process run of the same logical shards are equal bit for bit, in `identical` mode. It is run once, when asked for.
No release, verify lane, box check tier or CI job runs it, and no release waits for it.

What every release checks instead, on one GPU of each vendor, is the verify's multi-driver check: every multi-device
driver is run with two ranks on one GPU and must give the one-device result (`src/core/verify_run.mojo`).

## What runs

| Part | Where | What |
|---|---|---|
| The roles | the library (`src/core/multi_gpu_evidence.mojo`) | Coordinator, workers, one-process references and the compare, through the library's internal C function `mojolearn_verify_multi_gpu` |
| The verdict | the library (`src/core/multi_gpu_verdict.mojo`) | the compare's rules; its refusals are checked by `src/checks/native_tests/cross_vendor_compare_check.mojo` |
| The program | `tests/native/cross_vendor_once.mojo` | one C call per role |
| One machine's part | `tools/ops/cross_vendor_once_job.sh` | `prepare` (the machine's library and the program), `roles`, `compare` |
| The command | `tools/ops/cross_vendor_once.sh` | `rehearse`, or starts the jobs, holds the ssh tunnel that joins the machines, moves the role documents, writes the record |

The first, required case is the transformer. It is the model `LanguageModelTrainer` trains, made the way the verify's
trainer lanes make it, at a shape with more than one block:

| | |
|---|---|
| Model | token embedding; 2 decoder blocks of RMS-normalized grouped-query multi-head attention (4 heads over 2 key/value heads of width 4, rotary positions) and a gated MLP of width 32, each with its residual; the LM head; mean cross-entropy |
| Sizes | d_model 16, vocabulary 32, sequence length 8, batch 2 per shard, 5,696 parameters |
| Training | AdamW, 4 logical shards (2 per worker), 6 steps with a changing learning rate (0.01, 0.008, 0.006, 0.004, 0.002, 0.001) |
| Checkpoint | after step 3 each worker writes its checkpoint, its trainer is restored from it, and steps 4 to 6 continue in a second Coordinator session |

Each worker runs what a user runs with `mojolearn.cross_vendor`: a `Worker` over its `LanguageModelTrainer`, a
`BatchFeed` of the token batches and a `LearningRateTable`, through the C functions. The reference on each machine is
the same model in one process on one device, with no Coordinator and no checkpoint. Two cheaper cases follow it: the
verify's two DistributedProgram lanes (`distributed.uninterrupted_replay` and `distributed.session_two_output`) joined
the same way.

The compare passes a case only when all of these hold:

- the two workers ran on GPUs of different vendors (never two of one vendor), the Coordinator recorded the same two
  vendors, and each vendor's machine ran its own reference;
- the roles overlapped in time: each role records its start and end, every two workers' spans overlap and each
  overlaps the Coordinator's (a run of one machine after the other fails, in words);
- the Coordinator drove every round with both workers joined;
- both workers and both references hold the same digest after every step and at the end (four equal digests).

## How to run it (orchestrator)

First rehearse it, on one machine, with no GPU. Every role runs as its own process on the CPU library over
127.0.0.1, the compare runs with `cross=rehearsal` (equal vendors accepted), and a second compare with one digest
tampered must fail. No repository record is written:

```
tools/ops/cross_vendor_once.sh rehearse            # this tree, this machine's CPU library (MOJOLEARN_LIB_DIR; built when missing)
tools/ops/cross_vendor_once.sh rehearse --column gpu   # the same on this machine's one GPU, the transformer included
```

On the CPU library the transformer case reads `NOT_ON_COLUMN`: its trainer's cooperative session is GPU code. The
DistributedProgram cases still prove the roles, the sockets, the digests and the time-overlap check.

The real run rents nothing. Bring up the two machines with the box tools first: the shared NVIDIA pod
(`MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up`) and the AMD droplet (`tools/do_amd_steward.sh up`). No Apple
machine is used.

```
tools/ops/cross_vendor_once.sh plan
tools/ops/cross_vendor_once.sh prepare <commit> <clean worktree of the commit>   # both machines build; wait for both jobs
tools/ops/cross_vendor_once.sh train <commit>                                    # the two GPUs train together, then the compare is queued
tools/ops/cross_vendor_once.sh record <commit> --tag <the compare job's tag>     # writes the record below
```

Every run's complete results stay in `~/mojolearn-evidence/cross-vendor/<commit>/` and in R2 (the box jobs persist).

## The record

`docs/verification/cross-vendor-training.json` is the library's own compare document, copied unchanged and committed.
It holds the commit, the date, the placement of the machines, and for each case: the model (layers, heads, width,
vocabulary, sequence length, shards, steps, checkpoint step, optimizer and learning rates), each worker's and
reference's vendor, GPU model, driver, start and end time and per-step and final digests, the Coordinator's rounds,
workers and vendors, the verdict, and the status. Only a passing record of the cross-vendor form with its transformer
case is written. Public text cites this file. Until it exists, the test has not been run.
