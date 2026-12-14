# Cross-language identity records

A small, ad hoc check that a few selected estimators return the same bytes from every language adapter and on every
device column (CPU, Apple Metal, NVIDIA, AMD) in `identical` mode. It is not part of `python -m mojolearn verify`, of
the release gate, of the merge checks or of CI, and it changes none of them.

## What a record is

ONE directory, `latest/`, overwritten by every `compare` (never a dated or sha-named directory: git history, R2 and
`~/mojolearn-evidence/` keep the earlier ones; the commit the runs were built from is in each `box.json`), holding:

- `table.md` and `table.json`: one row per case and output, one column per language x device; a cell is the first 12
  hex digits of the SHA-256 of that output's bytes, and a hash that is not the row's most common one is marked
  `(differs)`. `table.json` also keeps each skipped or failed cell's text.
- `<host>-<device>/rows.jsonl` and `<host>-<device>/box.json` of each run: one row per (case, output, language,
  device, mode) with its dtype, shape, byte count, SHA-256 and status; the box file holds the commit, the core
  library's file name, SHA-256, ABI version and schema hash, what each language loaded (a linked runner is checked
  with `ldd` / `otool -L` to load that very file; the Mojo runner compiles the core in with the flags
  `tools/ops/capi_build.sh --print-flags` gives the same column, and the program's own SHA-256 is recorded), the host,
  OS, CPU, GPU and driver, and each toolchain's version.

No output bytes are committed: only the rows, the box files and the tables.

## The cases

`tests/xlang_identity/cases/cases.json` lists the cases: eight estimators chosen to cover different kernels (a linear
solve, an iterative fit, k-means, a decomposition, a scaler, a seeded tree ensemble, a neighbours vote, a naive
Bayes), each with every work-changing parameter and seed set explicitly, and the outputs read from each (predictions or
transforms, and one or two fitted attributes). The inputs beside it (`*.f32`, `*.i32`: raw little-endian, row-major)
are written by `tests/xlang_identity/gen_cases.py` from integer arithmetic only.

Each language has a runner in `tests/xlang_identity/<lang>/` (`c`, `cpp`, `go`, `rust`, `julia`, `python`, `r`,
`mojo`, `matlab`), invoked as `<runner> <cases_dir> <out_dir>`. It makes each estimator through its language's public
generated wrapper (the C runner alone uses the raw C calls), fits it, and writes each output's own words, little-endian
and row-major, to `<out_dir>/<case>.<output>.bin`, and `<out_dir>/<case>.status` (`ok` or the error text). A runner
converts no value: the element type its adapter returns must be the case's dtype (the core's), else the case fails
(R, which holds numbers as double or integer only, writes a float32 output back to 4-byte words after proving every
value survives it). A column-major language transposes back, and a language that counts from 1 writes the core's
0-based labels, so the bytes compare. Runners never hash or compare.

## The two commands

On a machine with the column's core library built (`tools/ops/capi_build.sh --target <host|metal|sm_80|sm_89|gfx942>
--mode identical`, one compiler thread):

    python3 tools/ops/xlang_identity.py run --device cpu --out <run_dir>
    python3 tools/ops/xlang_identity.py run --device metal --out <run_dir_2>

Then, anywhere, on the run directories of any number of machines and devices:

    python3 tools/ops/xlang_identity.py compare <run_dir> <run_dir_2> ...

(`--write` defaults to `verification/records/cross_language_identity/latest`, which it overwrites.)

`compare` exits 1 when a (case, output) has more than one hash among its ok cells; when fewer than two cells produced it
(nothing compared); when an expected cell is missing, failed or of the wrong size without a recorded skip; when a run's
language failed to build or run (its `box.json`), and for a run that is not `identical`. A language whose toolchain is
not installed is recorded as skipped, with the reason; `run --require <langs>` makes such a skip a failure (the box
job requires `c` and `python`).

## Adding a device

Build that column's library on the box, run `run --device <device>` there (on a rented GPU box:
`tests/xlang_identity/box_job.sh`, which leaves the run directory where the box's results are uploaded), copy the run
directory back, and run `compare` again over all the run directories of the commit into its record directory.

## Adding a case

Add it to `cases.json` (an estimator of the C library with a GPU route in `identical` mode, its parameters with their
kinds, its fit, its outputs with their dtypes as the schema gives them), then regenerate the language case tables and
check the inputs:

    python3 tools/ops/gen_xlang_identity.py
    python3 tests/xlang_identity/gen_cases.py --check

A new input array is added to `gen_cases.py` and to the `arrays` of `cases.json` together.
