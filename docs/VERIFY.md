# Verify the identity claims on your own machine

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs and on the CPU. The verifier is
how you check that on your own hardware. It is part of the core library, so every language package runs the same
lanes and prints the same report; this page uses the Python command, `python -m mojolearn`.

## What the verifier runs

The verifier runs LANES. There is one lane per public estimator and one per public function with a conformance
case, plus lanes for the paths those do not reach (`src/core/schema/verify_lanes.d/`). Each lane runs a small fixed
input on the loaded library's column and takes a digest: an estimator lane digests the fitted state, a call or
function lane the result it returns. The digest is compared with the lane's one recorded reference, which is the
same on every column in `identical` mode. The lanes, their inputs and the references ship in the package as data files
beside its models (`verify_index.rows` and one `verify_table_<unit>.rows` per library unit, generated from
`src/core/schema/` and `src/core/verify_references/`), read by the library when verify is asked; a release compiles
the index's sha256 into the library, so tables changed after it are refused. The verifier needs no download and no
NumPy.

A pass covers the lanes and their inputs; it does not prove every input, parameter combination or GPU generation.
References belong to one version: a version may change `identical` output bits, and then every column changes
together. Use the references in the library you installed.

## Run it

```sh
python -m mojolearn env                        # the library, version, numeric mode, column and vendor; runs nothing
python -m mojolearn verify                     # every lane
python -m mojolearn verify --quick             # one lane per family
python -m mojolearn verify --lanes A,B         # the named lanes
python -m mojolearn verify --json-out doc.json # also write the evidence document
```

More options of `verify`: `--units U` (the lanes of whole units of the library), `--profile P` (one family's lanes,
by lane-name prefix), `--repeats N` (each lane N times: a lane whose digest moves between runs is UNSTABLE),
`--smoke` (each lane twice; a lane with no reference that repeats its bits is SMOKE, never VERIFIED), `--tamper`
(every lane with its input moved), `--json` (print the document instead of the lines).
`--coverage` lists which estimators and functions have a lane, a
fixture and a reference.

The library you load decides the column: on a machine with a supported GPU the package loads the GPU's `identical`
library, else the CPU library (see [NVIDIA PTX](NVIDIA_PTX_IDENTITY.md) for how an NVIDIA library is chosen). A
`fast` library refuses the verifier: `fast` makes no identity promise.

## Reading the result

Each lane prints one line: MATCHED, DIFFERS, UNSTABLE, REFUSED, OWED (no reference yet) or NOT_ON_COLUMN (the
column does not serve that lane, which is no failure). The run ends with one verdict:

| verdict | exit | meaning |
|---|---|---|
| `VERIFIED` | 0 | every lane gave its recorded digest |
| `MISMATCH` | 1 | a lane DIFFERS from its reference or is UNSTABLE: a finding; keep the document |
| (usage) | 2 | the command could not be read |
| (refused) | 3 | the loaded library is a `fast` library |
| `CANNOT RUN` | 4 | a lane was refused on this machine; its line says why |
| `NO REFERENCE` | 5 | a lane has no recorded reference in this library |

## Can you watch it fail?

```sh
python -m mojolearn verify --tamper-test
```

Each lane runs untouched and then with its first input word moved by one unit in the last place (a label-only lane
moves one label to another valid one). An operation that clips, rounds, sorts or selects can drop one unit of one word;
such a lane runs again with its input moved further, inside its own range, and its line names the choice that reached
the answer. The test passes only if the first run matches and a moved run differs, so a verifier that cannot see a
change of its input fails here. A lane whose expected answer is a refusal, or that takes no input, is judged by its
answer: right as it is, wrong when the expected answer is moved.

## Your GPU against your CPU

```sh
python -m mojolearn verify --cross-check quick      # or default, or all
```

On a GPU column, the same lanes run on this GPU and on the CPU library of the same installation, and each lane's two
digests are compared: MATCH or MISMATCH. On the CPU column there is nothing to compare against and it says so.

## The evidence document

`--json-out` writes the run as an evidence document (format `mojolearn.core-verify-evidence.v1`): the provenance
(version, schema, numeric mode, column, vendor, platform), the contract sentence, the selection, one cell per lane
with its outcome, digest and reference, the counts, the verdict and the exit code. Two documents are compared with
`--compare`, which runs nothing; the protocol for two parties who do not trust each other (`--commitment`,
`--challenge`) is in [VERIFY_EXTERNALLY.md](VERIFY_EXTERNALLY.md).

## The other verify commands

| command | what it does |
|---|---|
| `verify --report` | the references the library carries, the lanes they back and the lanes still owed; runs nothing |
| `check-fixture [--expect DOC] [--json]` | every lane's input bytes rebuilt and hashed, no fit and no device call; with another installation's answer, compared, so a comparison of digests across machines is known to hash the same inputs |
| `identity [--lanes L] [--repeats N] [--keep PATH] [--check] [--json]` | the selected lanes run N times against the references; `--check` resolves the table and its references and runs nothing |
| `verify --recipe RECIPE [--against ...] [--record-out PATH] [--tamper-test] [--save PATH]` | a recipe run and its digest, compared or recorded |
| `verify-model PATH [--inputs ...] [--expect ...] [--numeric-mode M] [--device D]` | a saved model loaded and run, its outputs digested |
| `verify-generation [--device D] [--out PATH] [--expect PATH]` | a language model's generation captured and compared |
| `verify-causal-lm (--output PATH \| --compare-left A --compare-right B) [--device D]` | a causal language model's capture, or two captures compared without running anything |
| `verify-graph [--vendor V] [--expect REPORT] [--out PATH] [--json]` | the graph lanes run and reported |
| `verify-distributed-program`, `verify-partitioned-program` | a distributed or partitioned program's outputs written (`--output`) or compared (`--compare`) |
| `conformance export \| validate \| diff` | conformance bundles for another implementation ([CONFORMANCE.md](CONFORMANCE.md)) |

## From any language

The verifier is a set of public functions of the core library (the module `verification`: `verification.lanes`, `verification.model`, `verification.recipe` and
the rest of the table above), so the C, C++, R, Rust, Go, Julia, MATLAB and Mojo packages run the same lanes and
return the same report as the Python command.

## Recording the references (maintainers)

References are recorded once per version, from the CPU column on x86-64 Linux, and every other column is then
checked against them: the GPU columns and the Apple Arm CPU column (`cpu-arm64-macos`: the macOS package's CPU library,
which the release runs on GitHub's free Apple silicon runner and which records no references):

```sh
pixi run capi-build                                          # the CPU library
python3 tools/release_core_columns.py record cpu-<host> OUT     # x86-64 Linux only; references recorded from this run
# commit src/core/verify_references/, src/core/verify_references.json and python_capi/mojolearn_capi/models/verify_*.rows
python3 tools/release_core_columns.py record nvidia-<gpu> OUT   # a GPU column, compared against them
LIB_DIR=<the macOS package's lib> MODELS_DIR=<the macOS package's models> \
    python3 tools/release_core_columns.py record cpu-arm64-macos OUT   # Apple Arm macOS CPU, compared against them
```

`tools/release_core_columns.py record` (the release's column door, by hand) runs `tools/ops/core_verify_column.sh` on the column's library and, for a `cpu`
label, `python3 tools/ops/gen_verify_table.py --record` on its evidence document (`NEW_VERSION=1` when the version's
bits changed on purpose: every column changes together). A CPU label is refused on a machine that is not its column's:
`cpu*` (and `TARGET=host`) on anything but x86-64 Linux, so references are never recorded from an Arm machine, and
`cpu-arm64-macos*` on anything but Apple Arm macOS. `gen_verify_table.py --record` also refuses a document that says it
ran on another machine. A reference is never recorded from a GPU column (but the GPU-only lanes, from two GPU vendors
that agree: `--record-gpu-only`) and never regenerated from a failing one: a lane that differs is a bug to fix in code.
`MODELS_DIR` (the column tool's `--models-dir`) names the package's own `models` directory; without it the checkout's
copy is read, and a missing model file fails the column. The release takes every column's document through
`tools/ops/core_verify_admit.py`.
