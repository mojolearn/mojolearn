# Test evidence

This directory shows that commit `e2b8e705193e6c514e57997520e3b35f1efb38d1` passes Mojolearn's tests. Every row of `verdicts.tsv` passed for
the exact code of that commit; the table is written only when every row passes, and it replaces this directory
whole (older tables are not kept here).

- 910 native checks, 10 language adapters replaying every conformance case, 25 verify rows (25 with a reference not yet recorded)
- written for: the merge to main of `e2b8e705193e6c514e57997520e3b35f1efb38d1`
- the rows were proven at 7 commits

## How to read a row

`kind` and `name` say what ran: a native check, an adapter suite, or the verify lanes of one library unit
(`cpu/<unit>`; at a release also each device column). `verdict` is its result. `key` is a fingerprint of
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

