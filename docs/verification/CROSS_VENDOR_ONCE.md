# The joint AMD + NVIDIA training test (one time, on request)

**ONE TIME. AD HOC. NEVER PART OF CI / CD, OF VERIFY, OF A RELEASE OR OF ANY TIER.** It is run once, by hand, when
Andrew asks for it; its passing record is committed here (`docs/verification/cross-vendor-training.json`), where the
release archive (and so Zenodo) holds it. (In the code it is called the cross-vendor test: the same thing.)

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

The model takes the path every `LanguageModelTrainer` takes, whatever its size: each shard's gradient is the trainer's
forward (`llama_decoder_layer_forward` per block) and the autograd tape's backward, the shards' gradients are summed
in shard order by one left fold (the one-process reference folds its four shards on its device; the Coordinator folds
the two workers' four shards with the same per-element sum), and AdamW updates on the device. The one size-keyed
route in that path is an Apple-only fused normalization (`residual_next_norm_fusion_enabled`); NVIDIA and AMD take the
general route at these sizes.

The compare passes a case only when all of these hold:

- the two workers ran on an NVIDIA GPU and an AMD GPU, never two of one vendor. The vendor of each is what its
  library reports, the vendor it was compiled for (the worker's install block, and the vendor word its hello gave the
  Coordinator, which must agree); the GPU model and driver words the job probed are recorded and never judged. Each
  vendor's machine ran its own reference;
- the Coordinator drove every round of both sessions with both workers joined, one state of each in every row;
- the workers trained at the same time, judged on the Coordinator's clock alone: in every round it received both
  workers' commits inside that round. The lockstep cannot finish a round without both, so a run of one machine after
  the other fails, in words. The two machines' clocks are never compared with each other: a skew of minutes neither
  passes a sequential run nor fails a simultaneous one. Each role's own start and end are kept for the record;
- both workers and both references hold the same digest after every step and at the end (four equal digests), and
  each worker's per-step digests are the states the Coordinator received from it.

## How to run it (orchestrator)

First rehearse it on one GPU, so the rented run is not the first run of the transformer case. Every role runs as its
own process over 127.0.0.1 (both workers on the one device), the compare runs with `cross=rehearsal` (equal vendors
accepted), and a second compare with one digest tampered must fail. The rehearsal passes only when the transformer
case is a `MATCH`. No repository record is written, and nothing is rented. On the orchestrator's laptop the GPU is the
Apple GPU, through the Metal library of the last Apple build:

```
MOJOLEARN_LIB_DIR=<the Apple build's library directory> tools/ops/cross_vendor_once.sh rehearse
```

The transformer's training session is GPU code (a `LanguageModelTrainer` made with `devices`), so a CPU library cannot
run it. `rehearse --column cpu` rehearses the two DistributedProgram cases only, reports the transformer case as
`NOT_ON_COLUMN` and ends with status 3: it is never sufficient before the rented run.

The real run rents nothing. Bring up the two machines with the box tools first: the shared NVIDIA pod
(`MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up`) and the AMD droplet (`tools/do_amd_steward.sh up`). No Apple
machine is used.

```
tools/ops/cross_vendor_once.sh plan
tools/ops/cross_vendor_once.sh prepare <commit> <clean worktree of the commit> --url <its packages' GitHub release>   # wait for both jobs
tools/ops/cross_vendor_once.sh train <commit>                                    # the two GPUs train together, then the compare is queued
tools/ops/cross_vendor_once.sh record <commit> --tag <the compare job's tag>     # writes the record below
```

`prepare --url` takes each machine's library from the released native archives of the commit (each checked against
`NATIVE-SHA256SUMS`, their C headers against the commit's), so the test runs the files that ship and nothing but the
small program is compiled. Without `--url` each machine builds its library from source, which takes hours. A program
built at another commit, or an earlier attempt's role documents, are never used: the jobs refuse or remove them.

`train` opens the ssh tunnel, submits the pod's roles job, and starts the droplet's roles the moment the pod runs its
job (never while it waits in the pod's queue). Every role waits at most `--timeout` seconds (default 1800) for its
peer: when one machine's role fails or never joins, the other machine's roles stop on that timeout, a machine stops
its own other roles of the case at once and starts no later case, and the compare names the role and its words.
`train` waits at most `--wait-min` minutes (default 90) and closes the tunnel and its local processes on every exit.

Every run's complete results stay in `~/mojolearn-evidence/cross-vendor/<commit>/` and in R2 (the box jobs persist).

## The record

`docs/verification/cross-vendor-training.json` is the library's own compare document, copied unchanged and committed.
It holds the commit, the date, the placement of the machines, and for each case: the model (layers, heads, width,
vocabulary, sequence length, shards, steps, checkpoint step, optimizer and learning rates), each worker's and
reference's vendor, GPU model, driver, start and end time and per-step and final digests, the Coordinator's rounds,
workers, vendors and receipts (the commits it received inside their round), the verdict, and the status. Only a
passing record of the cross-vendor form that holds all three cases, each a `MATCH`, is written. Public text cites this file
and states no result of its own.
