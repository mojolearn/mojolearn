# Verify on your hardware

Each wheel ships the reference results recorded for its release and a verifier that checks your
machine against them. No repository, dataset, network or other machine-learning library is needed.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. The verifier checks your machine against the same expected hashes on every vendor.

## Install verification support

```sh
python -m pip install "mojolearn[verify]"
```

The `verify` extra is the same library plus NumPy, which the verifier uses to build its fixtures and
inspect arrays. It does not change any numerical implementation. A plain `pip install mojolearn`
stays NumPy-free.

## Run it

```sh
python -m mojolearn verify --quick     # representative checks, seconds to minutes
python -m mojolearn verify             # the classic lanes, base fixture
python -m mojolearn verify --all       # every classic and neural lane on all nine fixtures
```

The verifier selects the `identical` mode itself when `MOJOLEARN_NUMERIC_MODE` is unset. A mode you
set explicitly is respected. If the loaded kernels use fast arithmetic, the verifier exits with code 3.

## Scopes

| Command | What it runs |
|---|---|
| `verify` | The classic lanes (inference and classical training) on the base fixture. Includes saved-model inference and, on a GPU install, GPU-against-CPU inference comparisons. |
| `verify --quick` | One representative lane per family from the selected profile (classic by default), base fixture. |
| `verify --classic` | Every classic lane on every fixture, the saved models, plus batch-size, ragged-batch, gradient and sampler/replay probes where they apply. |
| `verify --neural` | Every neural training, backward and optimizer lane on every fixture, with the same probes. |
| `verify --all` | `--classic` and `--neural` together, in one run with one report and one verdict. |
| `verify --models-only` | Only the bundled saved models, through the saved-model loader; no training. |
| `verify --coverage` | Lists lanes, CPU availability, batch contracts and reference counts without fitting anything. |
| `verify --cross-check [quick\|default\|all]` | Only the GPU-against-CPU comparisons on your own machine (below). |
| `verify --lanes a,b` | Only the named lanes (within the selected profile; `--all` allows any lane). |

Add `--json-out PATH` to write the run as an evidence document, or `--json` to print it on stdout:

```sh
python -m mojolearn verify --all --json-out verification.json
python -m mojolearn verify --coverage --json-out coverage.json
```

On a GPU install, `--all` holds the GPU for the whole run, and some lanes take minutes each. On a
shared GPU, run it in pieces with `--lanes`, or start with `--quick`.

## Your GPU against your CPU

```sh
python -m mojolearn verify --cross-check
```

Each lane is fitted once on your GPU. The same fitted model then answers the same held-out query
twice: from the GPU estimator, and from the saved model reloaded through the CPU binding. Both sides
are computed on your machine with one digest implementation, so this check does not depend on the
recorded reference table. Where a lane has one, it also checks batch invariance: the same row keeps
its output bits when its batch neighbors change.

| Tier | Lanes | Fixtures |
|---|---|---|
| `quick` | One eligible lane per family | Base |
| `default` | Up to 24 eligible lanes | Base |
| `all` | Every eligible lane | Every fixture |

On a CPU-only install there is no second device, so the cross-check says so and exits 4. That is
neither a pass nor a failure.

## Reading the result

| Exit | Verdict |
|---|---|
| 0 | `VERIFIED`: every judged part matched; nothing divergent, refused or owed |
| 1 | `MISMATCH`: at least one part differs from its reference |
| 2 | Invalid usage |
| 3 | Refused: the process loaded the `fast` binaries |
| 4 | `INCOMPLETE` or cannot run: a part was refused, the import failed, or the fixtures differ |
| 5 | Missing reference or incomplete scope: a part is `OWED` |

A part that did not run is never counted as a pass. A lane with no recorded reference reads `OWED`,
not `IDENTICAL`.

## What a pass proves, and what it does not

A `VERIFIED` result says that this build, on this device, reproduced the recorded bits on every part
it ran. Because the references were recorded on other vendors' hardware, a matching part on your
machine joins those columns: your machine and the recorded NVIDIA, AMD, Apple and CPU results give the
same bits there.

It does not:

- re-measure the other vendors;
- cover inputs, shapes or parameters other than the fixtures;
- say anything about speed;
- on a CPU-only install, check GPU training (it checks the CPU reference lanes and the saved models).

Recorded hashes belong to one release. Verify against the hashes shipped with the wheel you installed.

## Show that the verifier can fail

```sh
python -m mojolearn verify --tamper-test
```

This runs one lane twice through the ordinary comparison: once unchanged, and once with every value of
the input's first column moved up by one ULP. It exits 0 only if the first reads `IDENTICAL` and the
second `DIVERGENT`.

## Compare two machines

Two people on different hardware can check the claim against each other without the project's table:

```sh
# on machine A
python -m mojolearn verify --all --json-out mine.json
# on machine B
python -m mojolearn verify --all --json-out theirs.json
# anywhere: needs no GPU, no bindings and no network
python -m mojolearn verify --compare mine.json theirs.json
```

`--compare` checks every cell hash in the two documents, prints both provenance blocks side by side
and says whether the machines were genuinely different. A cell present in only one document is
`INCOMPARABLE`, never a match. Run the same scope on both machines. To prevent either side from
tailoring its document after seeing the other, use `--commitment` first (see `python -m mojolearn verify --help`).

## Verify your own model

The checks above use the library's own fixtures. To check a model you trained or imported, save it
with `Program.save`, `Sequential.save_checkpoint` or `Sequential.export`, copy the model file and the
`<file>.verify.json` written beside it to the other machine, and run:

```sh
python -m mojolearn verify-model model.ckpt
```

Every output is reported as `MATCH` or `DIFFER`. On a GPU machine, `--device cpu` runs the saved model
on this machine's CPU against the report the GPU wrote. See
[Verify a model on another GPU](autograd.md#verify-a-model-on-another-gpu).

### Compare two independent fits of your model

This example trains a regression network with four hidden units. Six rows are used for training
and two for prediction. Save the recipe once so both machines read the same data bytes.

```python
import mojolearn as ml
import numpy as np

X = np.arange(16, dtype="float32").reshape(8, 2) / 16
y = X[:, 0] - X[:, 1] / 2
net = ml.Sequential(numeric_mode="identical")
net.linear(4).relu().linear(1)
net.compile(loss="mse", optimizer="sgd", lr=0.01)
ml.recipe(net, X[:6], y[:6], X_test=X[6:],
          fit_params={"epochs": 2, "seed": 7},
          parameters=True, path="fit.json")
```

On the first machine, fit the model and save the record:

```sh
python -m mojolearn verify --recipe fit.json --record-out first.json
```

Copy `fit.json`, `fit.data.npz` and `first.json` to a machine running the same Mojolearn release.
From the directory containing the three files, run:

```sh
python -m mojolearn verify --recipe fit.json --against first.json
```

The verifier fits the model from scratch on each available device and compares the fitted digest,
the two weight matrices, the two bias vectors and predictions on the held-out rows. A CPU-only
installation can produce a record to compare with one from another machine.

## Verify from any language

The verifier is also part of the core library, so every language package can check the library it loaded
(see [Language packages](language_packages.md)). The core's verify runs its own lanes: one or more fixed fits per
estimator family and function module, each compared with its recorded reference. The commands are functions
with the same names in every package:

| Function | Command-line equivalent | What it does |
|---|---|---|
| `verify_lanes` | `verify` | Run the lanes (all, `quick=True` for one per family and module, `lanes=` by name, or a `profile=` prefix), each against its reference; `repeats=` runs each lane up to 8 times, `tamper=True` moves each lane's first input word by one ULP |
| `verify_tamper_test` | `verify --tamper-test` | Show that a one-ULP change is caught |
| `verify_cross_check` | `verify --cross-check` | Compare a GPU library's lanes with the CPU library's on this machine |
| `verify_compare`, `verify_commitment`, `verify_challenge` | `verify --compare`, `--commitment`, `--challenge` | Compare two machines' evidence documents, with commitments published first |
| `verify_report`, `verify_env`, `verify_check_fixture` | `verify --report`, `env`, `check-fixture` | Describe the references, the library and the lane inputs without running a fit |
| `verify_model` | `verify-model` | Check a saved model against the report written beside it |
| `verify_recipe` | `verify --recipe` | Fit a recipe from scratch and compare it with another machine's record |
| `verify_generation`, `verify_causal_lm` | `verify-generation`, `verify-causal-lm` | Check native text generation and loaded causal language models |
| `verify_graph`, `verify_distributed_program`, `verify_partitioned_program` | `verify-graph`, `verify-distributed-program`, `verify-partitioned-program` | Check captured programs, and their distributed and partitioned forms |
| `conformance_export`, `conformance_validate`, `conformance_diff` | `conformance export`, `validate`, `diff` | Package the lanes' inputs and references as a bundle another implementation can check itself against |

Each returns the lines the command prints, its exit code (the table above) and its evidence document. In R:

```r
library(mojolearn)
res <- verify_lanes(quick = TRUE)
verify_tamper_test()
```

In Julia:

```julia
using Mojolearn
verify_lanes(quick = true)
```

A library is built for one device and one numeric mode. The verifier refuses to judge a `fast` library (exit 3),
as the command line refuses `fast` binaries.

## Sharing a report

```sh
python -m mojolearn verify --all --json > mojolearn-verify.json
```

The report carries the version and build witness, the numeric mode, the vendor and device, the CPU
model, the platform, Python and NumPy versions, the SHA-256 of every loaded binding and of the
reference table, and every compared part with its reference. Attach it to an issue as is. See
[How do I report a mismatch?](../notes/faq.md).
