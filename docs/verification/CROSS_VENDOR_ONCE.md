# The cross-vendor training test (one time, on request)

One model is trained by two GPUs of different vendors at the same time: a worker on an NVIDIA GPU and a worker on an
AMD GPU, each in its own machine, joined over the network to one Coordinator. The test passes when every worker's
training state, and each machine's own one-process run, equal the one-device, one-process run bit for bit, in
`identical` mode. It is run once, when asked for. No release runs it and no release waits for it.

What every release checks instead, on one GPU of each vendor, is the verify's multi-driver check: every multi-device
driver is run with two ranks on one GPU and must give the one-device result (`src/core/verify_run.mojo`).

## What runs

| Part | Where | What |
|---|---|---|
| The roles and the verdict | the library (`src/core/multi_gpu_evidence.mojo`) | Coordinator, workers, one-process references and the compare, through the library's C function `mojolearn_verify_multi_gpu` |
| The program | `tests/native/cross_vendor_once.mojo` | one C call per role |
| One machine's part | `tools/ops/cross_vendor_once_job.sh` | a box job: `prepare` (the machine's library and the program), `roles`, `compare` |
| The command | `tools/ops/cross_vendor_once.sh` | starts the jobs, holds the ssh tunnel that joins the machines, moves the role documents, writes the record |

The model is the verify's two DistributedProgram lanes (`distributed.uninterrupted_replay` and
`distributed.session_two_output`), each worker owning half of the logical shards.

## How to run it (orchestrator)

The command rents nothing. Bring up the two machines with the box tools first: the shared NVIDIA pod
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

`docs/verification/cross-vendor-training.json` is the library's own compare document, copied unchanged and committed:
the commit, the date, the placement of the machines, each worker's and reference's vendor, GPU model and driver, the
digests, and the status. Only a passing record of the cross-vendor form is written. Public text cites this file.
