# Test evidence

This directory shows that commit `3f25f35394ed37f8c3ab8f4554d7cf52870c6ac9` passes Mojolearn's tests. Every row of `verdicts.tsv` passed for
the exact code of that commit; the table is written only when every row passes, and it replaces this directory
whole (older tables are not kept here).

- 952 native checks, 1 replays of every conformance case over the built library (the C program and the Mojo adapter; every language adapter's forms test is in verdicts-forms.tsv)
- verification is recorded once, at the release: the release's table holds one verify row per library
  unit, each passed against its recorded reference. Between releases this table holds the verify smoke
  (`verify-smoke cpu`): the verify lanes of one unit (`nnscvi`: the smallest unit with a recorded reference, or with a lane when none has one), the verify command's
  refusals and
  the tamper check (a lane with one input value moved must differ), so the verify command is shown to
  work and to be able to fail (unit nnscvi: 5 lanes: 5 matched, 0 differ, 0 owed, 0 refused, 0 unstable; tamper differs (untampered matched); answers 4 correct, 0 wrong; answer tamper caught on 3 lanes)
- written for: the merge to main of `3f25f35394ed37f8c3ab8f4554d7cf52870c6ac9`
- the rows were proven at 15 commits

## How to read a row

`kind` and `name` say what ran: a native check, an adapter suite, the verify smoke (`verify-smoke cpu`), or
at a release the verify lanes of one library unit (`cpu/<unit>`) and each device column. `verdict` is its
result. `key` is a fingerprint of
everything that decides the answer: the check's sources and data, the compiler and its flags, the library
units it calls. A row's sha is the commit at which that exact code last ran. When a later commit leaves a
row's inputs unchanged, its key is unchanged and the earlier run still holds, so it is not run again.
`ran_date`, `job` and `seconds` say when, in which run and how long; `log` is its full log in `logs/`;
`detail` is the first error, the cases replayed or the lane counts.

## How to reproduce one check

Check out the row's commit (`ran_sha`), then:

- a native check: `tools/cpu_central.sh check <ran_sha> native --filter <name>`
- an adapter: `AT_ADAPTERS=<name> AT_LIB_DIR=<built library> MOJOLEARN_RESULTS_DIR=out bash tools/ops/adapter_tests_job.sh`
- a commit's whole table: `tools/cpu_central.sh check <sha> main`, then `tools/cpu_central.sh evidence <id>`

## Not run on any column

1 checks are marked only for a column no runner plans yet; they are no row of the table (neither passed nor failed):

- `gemm_int8_apple_chunk` (marked `apple`)

## Device column `gfx942`

`verdicts-gfx942.tsv` shows that commit `a0bed0ba0e071268329f6e9687768ed0f4e384eb` passes every native check of the device column:

- GPU: `AMD_Instinct_MI300X_VF`, driver `6.12.12`
- 4 native checks, every one passed for the exact code of that commit, proven at 1 commit; their logs are in `logs/gfx942/`
- a row's key also holds the built device and CPU libraries the check can run in and the GPU model, so a row is carried, not run again, only while all of them are unchanged
- reproduce: check out the commit, `tools/nvidia_central.sh submit <lane> tools/ops/native_checks_gpu_job.sh` (NVIDIA; the same script on AMD and Apple), then `tools/nvidia_central.sh evidence <id>`

## Device column `gfx942_fast`

`verdicts-gfx942_fast.tsv` shows that commit `a0bed0ba0e071268329f6e9687768ed0f4e384eb` passes the native checks that stand for the code only the `fast` mode compiles, built for `fast`:

- GPU: `AMD_Instinct_MI300X_VF`, driver `6.12.12`
- 30 native checks, every one passed for the exact code of that commit, proven at 1 commit; their logs are in `logs/gfx942_fast/`
- a row's key also holds the built device and CPU libraries the check can run in and the GPU model, so a row is carried, not run again, only while all of them are unchanged
- reproduce: check out the commit, `tools/nvidia_central.sh submit <lane> tools/ops/native_checks_gpu_job.sh` (NVIDIA; the same script on AMD and Apple), then `tools/nvidia_central.sh evidence <id>`

## Device column `sm_80_fast`

`verdicts-sm_80_fast.tsv` shows that commit `a0bed0ba0e071268329f6e9687768ed0f4e384eb` passes the native checks that stand for the code only the `fast` mode compiles, built for `fast`:

- GPU: `NVIDIA_L40S`, driver `595.112.07`
- 30 native checks, every one passed for the exact code of that commit, proven at 1 commit; their logs are in `logs/sm_80_fast/`
- a row's key also holds the built device and CPU libraries the check can run in and the GPU model, so a row is carried, not run again, only while all of them are unchanged
- reproduce: check out the commit, `tools/nvidia_central.sh submit <lane> tools/ops/native_checks_gpu_job.sh` (NVIDIA; the same script on AMD and Apple), then `tools/nvidia_central.sh evidence <id>`

## Device column `sm_89`

`verdicts-sm_89.tsv` shows that commit `a0bed0ba0e071268329f6e9687768ed0f4e384eb` passes every native check of the device column:

- GPU: `NVIDIA_L40S`, driver `595.112.07`
- 4 native checks, every one passed for the exact code of that commit, proven at 1 commit; their logs are in `logs/sm_89/`
- a row's key also holds the built device and CPU libraries the check can run in and the GPU model, so a row is carried, not run again, only while all of them are unchanged
- reproduce: check out the commit, `tools/nvidia_central.sh submit <lane> tools/ops/native_checks_gpu_job.sh` (NVIDIA; the same script on AMD and Apple), then `tools/nvidia_central.sh evidence <id>`

## The adapters' forms tests

`verdicts-forms.tsv` shows that commit `a0bed0ba0e071268329f6e9687768ed0f4e384eb` passes the forms test of every language adapter (cpp, go, julia, lean, matlab, mojo, python, r, rust): each adapter over the stub library, no core library; the logs are in `logs/forms/`.

- a row's key holds the adapter's files, its generator template, the headers and the manifest, the stub library and its generator: it is carried only while all of them are unchanged
- reproduce: check out the commit, `bash tools/ops/adapter_forms.sh`, then `python3 tools/ops/verdict_table.py forms --run build/adapter_forms`
