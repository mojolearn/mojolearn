# Verify on your hardware

Every Mojolearn package carries the reference results recorded for its release, compiled into its core library,
and a verifier that checks your machine against them. No repository, dataset, network or other library is needed.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs and on the CPU. The verifier
checks your machine against the same expected digests on every vendor.

## Run it

```sh
python -m mojolearn env                # the loaded library, its column, vendor and numeric mode
python -m mojolearn verify --quick     # one lane per family
python -m mojolearn verify             # every lane
```

The verifier runs lanes: one per public estimator and one per public function, plus lanes for paths those do not
reach. Each lane runs a small fixed input on the loaded library and takes a digest of the fitted state or of the
returned result, then compares it with the lane's recorded reference.

A lane hands its input to the library the way your program does: through the library's public C functions, the
same ones the Python package and every other language call. Every step of a lane goes through them: making the
estimator, fitting it, calling its methods, calling a function, saving and loading a model, and reading the digest.
A matching lane therefore covers how the library reads your arrays, labels and settings as well as the computation
itself, and a lane that is refused reports the same message your program would get.

The verifier checks the `identical` mode. If the loaded library is a `fast` one (`MOJOLEARN_LIB_NAME` names it),
the verifier refuses to run, because `fast` promises no identical bits.

## Three pretrained networks

Besides the small fixtures, the verifier imports and runs three real pretrained networks from ONNX files that
ship with the package:

| Network | File | What it exercises |
|---|---|---|
| MNIST-12 (ONNX Model Zoo, MIT) | `mnist-12-opset13.onnx`, 26 KB | Convolutions, max pooling, a matrix product, on one 28 x 28 image |
| MobileNet V3 Small (torchvision `IMAGENET1K_V1` weights, BSD-3-Clause) | `mobilenet_v3_small.onnx`, about 10 MB | 52 convolutions including depthwise (grouped) ones, squeeze-and-excitation (mean, HardSigmoid, scaling), HardSwish, residual additions and the classifier, on one 3 x 224 x 224 image |
| BERT-Tiny (`google/bert_uncased_L-2_H-128_A-2`, Apache-2.0) | `bert_tiny.onnx`, about 18 MB | Token, position and segment embeddings, two encoder layers of masked attention, layer normalization, GELU and the pooler, on 16 fixed token ids with an attention mask |

Each runs on a fixed input. Its outputs are digested and compared with the recorded reference, so the same bits are
required on every vendor, and the leading outputs of MobileNet V3 Small and BERT-Tiny are also checked against the
values ONNX Runtime gives for the same file and input. Before importing a file, the verifier checks its SHA-256
against the model catalog (`models.catalog()`), so a changed file is refused instead of run. `verify --quick` runs
MNIST-12; the full `verify` runs all three.

The files are in the package's `models` directory: `mojolearn/models` in the Python package (installed with
`mojolearn-core` on Linux, so every GPU package has them), `mojolearn-<version>/models` beside `lib` in the native
archive the other language packages install, `lib/models` in the MATLAB toolbox, and the `models` directory of the
Homebrew installation. The Python package points the library at its own `models` directory, also when a GPU library
runs from the cache directory it is unpacked into. Each file has a `NOTICE` file with its source, licence and export.
To read them from another directory, set `MOJOLEARN_MODELS_DIR`. A missing file is reported with the directory the
verifier looked in, and the network's test fails.

## Options

| Command | What it runs |
|---|---|
| `verify` | Every lane. |
| `verify --quick` | One lane per family and function module, and MNIST-12. |
| `verify --lanes a,b` | Only the named lanes. |
| `verify --profile P` | The lanes whose names start with `P` (one family's lanes). |
| `verify --repeats N` | Every selected lane N times; a lane whose digest moves between runs is `UNSTABLE`. |
| `verify --coverage` | Lists which estimators and functions have a lane, an input and a reference, without running anything. |
| `verify --cross-check [quick\|default\|all]` | Only the GPU-against-CPU comparison on your own machine (below). |

Add `--json-out PATH` to write the run as an evidence document, or `--json` to print it on stdout:

```sh
python -m mojolearn verify --json-out verification.json
```

## Your GPU against your CPU

```sh
python -m mojolearn verify --cross-check
```

The lanes run on your GPU and on the CPU library of the same installation, and each lane's two digests are
compared: `MATCH` or `MISMATCH`. Both sides are computed on your machine, so this check does not depend on the
recorded references.

| Tier | Lanes |
|---|---|
| `quick` | One lane per family |
| `default` | Up to 24 lanes |
| `all` | Every lane |

On a CPU-only install there is no second device, so the cross-check says so and exits 4. That is neither a pass
nor a failure.

## Reading the result

Each lane prints its outcome: `MATCHED`, `DIFFERS`, `UNSTABLE`, `REFUSED`, `OWED` (no reference recorded) or
`NOT_ON_COLUMN` (a lane this device does not serve, which is no failure). The run ends with one verdict:

| Exit | Verdict |
|---|---|
| 0 | `VERIFIED`: every lane matched its reference |
| 1 | `MISMATCH`: a lane differs from its reference, or moved between repeats |
| 2 | Invalid usage |
| 3 | Refused: the process loaded a `fast` library |
| 4 | `CANNOT RUN`: a lane was refused on this machine |
| 5 | `NO REFERENCE`: a lane has no recorded reference |

A lane that did not run is never counted as a pass.

## What a pass proves, and what it does not

A `VERIFIED` result says that this library, on this device, reproduced the recorded bits on every lane it ran.
Because the same references hold on every vendor's hardware, a matching lane on your machine joins those columns:
your machine and the NVIDIA, AMD and Apple GPU results and the CPU results on x86-64 Linux and Apple Arm macOS
that every release checks give the same bits there.

It does not:

- re-measure the other vendors;
- cover inputs, shapes or parameters other than the lanes';
- say anything about speed.

Recorded digests belong to one release. Verify against the references in the package you installed.

## Show that the verifier can fail

```sh
python -m mojolearn verify --tamper-test
```

Every lane runs through the ordinary comparison once unchanged and once with its first input word moved by one unit in
the last place. Where the operation clips, rounds, sorts or selects and drops that one unit, the lane runs again with
its input moved further. It passes only if the unchanged run matches and a moved run differs; a lane whose expected
answer is a refusal, or that takes no input, is judged by its answer instead.

## Compare two machines

Two people on different hardware can check the claim against each other without the project's references:

```sh
# on machine A
python -m mojolearn verify --json-out mine.json
# on machine B
python -m mojolearn verify --json-out theirs.json
# anywhere: runs nothing
python -m mojolearn verify --compare mine.json theirs.json
```

`--compare` checks every lane's digest in the two documents (`AGREE`, `DIFFER`, or `INCOMPARABLE` for a lane in only
one document, never a match), prints both provenance blocks side by side and says whether the documents come from
different devices. Run the same selection on both machines. To prevent either side from tailoring its document
after seeing the other, use `--commitment` and `--challenge` first (see `python -m mojolearn verify --help`).

## Verify your own model

The checks above use the library's own fixtures. To check a model you trained or imported, save it
with `Program.save` or `Sequential.save`, copy the model file and the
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
net.configure(ml.nn.MSELoss(), ml.optim.SGD(lr=0.01))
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
estimator family and function module, each compared with its recorded reference. The commands are the functions
of the module `verification` in every package (`mojolearn.verification.lanes` in Python, `verification$lanes` in R,
`Verification.lanes` in Julia); `mojolearn.verify()` stays at the top level:

| Function | Command-line equivalent | What it does |
|---|---|---|
| `verification.lanes` | `verify` | Run the lanes (all, `quick=True` for one per family and module, `lanes=` by name, or a `profile=` prefix), each against its reference; `repeats=` runs each lane up to 8 times, `tamper=True` moves each lane's first input word by one ULP |
| `verification.tamper_test` | `verify --tamper-test` | Show that a moved input is caught |
| `verification.cross_check` | `verify --cross-check` | Compare a GPU library's lanes with the CPU library's on this machine |
| `verification.compare`, `verification.commitment`, `verification.challenge` | `verify --compare`, `--commitment`, `--challenge` | Compare two machines' evidence documents, with commitments published first |
| `verification.report`, `verification.env`, `verification.check_fixture` | `verify --report`, `env`, `check-fixture` | Describe the references, the library and the lane inputs without running a fit |
| `verification.model` | `verify-model` | Check a saved model against the report written beside it |
| `verification.recipe` | `verify --recipe` | Fit a recipe from scratch and compare it with another machine's record |
| `verification.generation`, `verification.causal_lm` | `verify-generation`, `verify-causal-lm` | Check native text generation and loaded causal language models |
| `verification.graph`, `verification.distributed_program`, `verification.partitioned_program` | `verify-graph`, `verify-distributed-program`, `verify-partitioned-program` | Check captured programs, and their distributed and partitioned forms |
| `conformance_export`, `conformance_validate`, `conformance_diff` | `conformance export`, `validate`, `diff` | Package the lanes' inputs and references as a bundle another implementation can check itself against |

Each returns the lines the command prints, its exit code (the table above) and its evidence document. In R:

```r
library(mojolearn)
res <- verification$lanes(quick = TRUE)
verification$tamper_test()
```

In Julia:

```julia
using Mojolearn
Verification.lanes(quick = true)
```

A library is built for one device and one numeric mode. The verifier refuses to judge a `fast` library (exit 3),
as the command line refuses `fast` binaries.

## Sharing a report

```sh
python -m mojolearn verify --json-out mojolearn-verify.json
```

The report carries the version, the schema, the numeric mode, the column, the vendor and the platform, and every
lane with its outcome, digest and reference. Attach it to an issue as is. See
[How do I report a mismatch?](../notes/faq.md).
