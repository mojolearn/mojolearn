# Multi-GPU evidence for composed models (internal)

An internal evidence test, not a public feature: the checks are the core's (`core/multi_gpu_evidence.mojo`, reached
through the library's internal symbol `mojolearn_verify_multi_gpu`, which has no schema row and no adapter), run by
hand with `tools/ops/multi_gpu_evidence.py`. It is not part of `python -m mojolearn verify`, CI or the release gate.
Each column keeps ONE copy here, `<device>/`, replaced whole by the next run.

## What each case proves

| part | cases | proves |
|---|---|---|
| devices | every `distributed.*` and `partitioned.*` lane of the core verify (the captured-program checkpoint, resume and replay lanes, `Sequential.fit(devices=, logical_shards=, checkpoint_every=)`, a Sequential with batch norm, the custom-models test's Sequential and session program) | N devices give the bits of one device for the same `logical_shards`, for every N the machine has down to 1 (bounded by the lane's logical shards); a checkpoint saved on N devices and restored on 1, and saved on 1 and restored on N, ends where the uninterrupted fit ends (parameters, optimizer state, data position); each lane equals its `same_as` partner and its recorded reference |
| processes (unit `processes_os`, every column) | `distributed.uninterrupted_replay` and `distributed.session_two_output`, each trained by P workers joined to one Coordinator on 127.0.0.1, the Coordinator and every worker a separate OS process loading the library (one GPU per worker when the host shows P GPUs, else every worker on GPU 0: the record's `placement`); a last process runs the one-process lane and compares | P processes give the bits of one process, on GPUs with real processes |
| processes (unit `processes`, CPU column) | the same two lanes, the Coordinator and the workers as host tasks of one process (the loopback form; SKIPPED in words on a GPU column, where in-process workers wait on each other under the device-work lock) | the same protocol and fold in one process |
| optimizer | `distributed.optimizer_resident` against `distributed.optimizer_host`, once per optimizer device count | `step_all_reduce` on device-resident parameters equals the host step, on 1 .. N optimizer devices |
| profiles | `distributed_program`, `partitioned_program` | DistributedProgram and PartitionedProgram pass the checks of their existing lanes (the public verifiers' bodies) |
| faults (CPU column) | the dist lanes' sabotage patches (`tools/identity_lanes/native_faults.checks`, rows `dist_`) | each injected fault is caught |

## Files

- `<device>/record.json`: commit, library version, SHA-256, ABI version and schema hash, date, host, CPU, GPU models
  and driver, GPU count, the device and process counts used, each unit's exit code and time, the status.
- `<device>/cases.jsonl`: one line per case: part, case, digest (one device / one process / host step), verdict
  (MATCH, DIFFER, REFUSED, SKIPPED) and why.
- `<device>/units/*.json`: the core's documents, every digest per device count and per worker; for the OS-process
  form also each role's own document (`processes_os.json.joined<C>.coordinator.json`,
  `processes_os.json.joined<C>.worker-<I>.json`: port, device, digest or refusal).

## How to rerun

After `tools/ops/capi_build.sh --target <t> --mode identical` and the generators:

```
# two-L40S pod (the multi-GPU column): devices 2, two worker processes, one on each GPU
python3 tools/ops/multi_gpu_evidence.py run --device sm_89 --out ~/mgpu_nv --processes 2
# CPU library (devices=(0,); with the fault arms)
python3 tools/ops/multi_gpu_evidence.py run --device cpu --out ~/mgpu_cpu --faults
```

Commit the `<device>/` directories the runs wrote.
