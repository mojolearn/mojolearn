# Verify the identity claims on your own machine

This page describes the current verifier API. Each published wheel has its own
release evidence; source coverage alone does not qualify a distributed wheel.

Install verification support with `python -m pip install "mojolearn[verify]"`.
This is the same library wheel with NumPy added for fixture generation and
array inspection; ordinary `pip install mojolearn` remains NumPy-free. If NumPy
is already installed and satisfies the requirement, pip reuses it. Releases
through 0.8.24 do not declare this extra: use `python -m pip install numpy`
with those releases.
Optional ANN filtering and TSNE, CNN and sequence APIs, NumPy-global random-state
adapters, and array-protocol resampling also use NumPy. Install their support with
`python -m pip install "mojolearn[numpy]"`; `[verify]` supplies the same dependency.
Their implementations load when accessed, without making NumPy a prerequisite
for importing the core library. Missing support gives the installation command.
These extras do not change numerical implementations or create a different wheel.

Under the IDENTICAL tier, verification compares fixed fixtures with recorded
hashes and checks applicable local contracts, including batch invariance:
the same row must retain its output bits when its batch neighbors change.
A pass covers the selected fixtures, routes and properties; it does not prove
every input, parameter combination or GPU generation.

Recorded hashes belong to one release. While Mojolearn is alpha, a release may
change `identical` output bits. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
Within a release they agree against the same reference hashes. Use the references
shipped with the installed wheel.

Inspect the installed package's scope before running the checks:

```sh
python -m mojolearn verify --quick  # representative classic checks, base fixture
python -m mojolearn verify  # classic lanes on the base fixture, bounded public API checks and fault controls
python -m mojolearn verify --classic  # every classic lane, all nine fixtures
python -m mojolearn verify --neural  # every neural training lane, all nine fixtures
python -m mojolearn verify --all  # both profiles in one run, one report, one verdict
python -m mojolearn verify --coverage
python -m mojolearn verify --coverage --json-out coverage.json
python -m mojolearn verify --all --json-out verification.json
```

The normal command includes bounded public endpoint fixtures and TAPE checks.
There is no separate light mode. Fixtures use small fixed inputs and bounded
iterations. Explicit optimizer and trainer fixtures use a single update. Numerical outputs are compared as exact bytes, shapes
and dtypes. Metadata, availability and refusal checks are reported separately
from numerical executions. These checks do not measure performance or quality.

The endpoint registry accounts for all 1,275 entries from the gap audit,
including inherited methods the static census assigned to classes that do not
expose them. An availability check is not numerical coverage. A missing fixture,
failed operation or missing current-release reference cannot become a pass.
The JSON report retains endpoint results and loaded native artifact hashes.
`verify`, `verify --classic` and `verify --all` include all additions. `verify --neural`
selects the neural, TAPE, optimizer, training, model and associated metadata
checks, including their fault controls. An explicit `--lanes` selection retains
its requested lane scope; `--models-only` retains its inference-only scope.

All devices compare against one current-release reference. Reference availability
is separate from cross-device validation: the report records how many checks
actually completed on each device, including failures and untested vendors.

Fault controls also run by default. They alter actual public operations, seeds,
optimizer settings or restored parameters and consume the resulting outputs.
Each must change the output and match again after restoration. A crash does
not count as a numerical catch. These controls do not claim to mutate every
native kernel's source. The existing native-kernel negative controls retain
their separate recorded scope.

Verification has two profiles. The classic profile combines inference with
classical training; the neural profile is neural training, backward and
optimizer fixtures. Default and quick verification run the classic profile on
the base fixture (the bounded endpoint fixtures include tiny neural updates;
neither runs a neural training campaign). `--classic` runs the classic profile
on all nine fixtures, `--neural` the neural profile on all nine fixtures, and
`--all` both in one process: one sweep of cell workers over both profiles'
cells, one JSON report (with each profile's lane and part counts under
`profiles`), one verdict and one exit status. Quick selects one eligible
referenced lane per family of the selected profile. Classic runs include
saved-model inference and, when a GPU is present, local GPU/CPU inference
comparisons. Default uses all eligible cross-check lanes on the base fixture;
quick uses family representatives. Coverage and result JSON name the selected
profile and the neural lanes a classic run leaves out.

The inventory maps **all 246 algorithms and variants of the algorithm inventory**
to lanes or named alternative gates. It also lists every additional registered
lane, so newer features cannot disappear behind the historical count. Entries
are not distinct Python classes and mappings are not execution certificates.
For every lane the inventory shows CPU availability, withheld-reference reasons,
batch applicability and reference-fixture counts. It executes no algorithms.
The JSON also includes `lanes.<name>.reference_support`: for each property,
the number of fixtures with a numerical reference and matching CPU, Apple,
NVIDIA and AMD records. Missing/conflicted, stale and inapplicable fixtures
are counted separately. These counts describe the bundled reference table;
they do not certify the installed wheel or promote a pending lane.

`public_endpoints` adds the full source API census, including tape methods,
properties, constructors and configuration/state operations. Each row names
its mapped lanes or supplemental checks, or an explicit numerical exclusion.
Unmapped rows remain visible for review. Source mappings do not prove runtime
execution. Source fingerprints expose a stale census; regenerate it with
`python tools/verification_endpoints.py --write`, and check it with `--check`.
Neural training lanes are marked opt-in, matching the command's actual selector.

The appendix is a historical list, not the total number of today's public
algorithms. `additional_lanes` names registered checks outside that list.

The default CPU selection includes spectral clustering,
Fowlkes–Mallows, and both ARIMA-with-regressors variants. To replay just those
lanes, including applicable batch and saved-model checks:

```sh
python -m mojolearn verify --lanes spectral,metrics-fowlkes-mallows,arima-exog,arima-exog-seasonal --repeats 2
```

`--classic`, `--neural` and `--all` run standard whole/individual/split/prefix batch checks,
step-versus-full sequence checks, and applicable gradient, batch-size,
ragged-batch and sampler/replay properties. `--quick` stays at one configuration
per family on the base fixture without the four extended probes. Add
`--batch-checks` to include them in a quick or selected-lane run:

```sh
python -m mojolearn verify --batch-checks --lanes ols --fixtures base --json-out batches.json
```

The additional probes reuse each fitted model. A cell's `local_check: passed`
means its local equality assertions passed, not that it matched a trusted hash.
Without a usable reference it remains `OWED`, never `IDENTICAL`. Reference
availability varies by property and configuration; a scoped `VERIFIED` verdict
does not turn missing reference comparisons into checked parts.
Per-property results, including batch results, appear in both the human report
and JSON. A global statistic, corpus-wide vocabulary trainer, or fixed fitted
membership table has a stated reason where per-row batch invariance is inapplicable.

Failed/refused parts prevent a successful verdict. Missing references and
withheld lanes remain visible in the scope and accounting. Explicit `--lanes` requests can
exercise pending declared CPU routes; they are not silently promoted into the
default qualified set. A successful explicit subset is only that subset.
Saved-model host APIs have dedicated gates and portable-model checks.

The appendix's “seasonal-difference selection” entry maps to `select_d`, which
chooses ordinary order `d` with seasonal order `D` supplied by the caller.
Automatic selection of seasonal `D` is not implemented.

No repository, no dataset, no network and no other machine-learning library is needed. The
command selects the IDENTICAL tier itself when `MOJOLEARN_NUMERIC_MODE` is
unset; a tier you set explicitly is respected, and a FAST process is refused
(exit 3).

## What `verify --all` runs

### Both sides, one process, through `device=` (2026-11-24)

Every cell runs its lane twice in the same worker process: the CPU side with
`device="cpu"` and the GPU side with `device="gpu"`, through the public
parameter. The lane itself never names a device: it receives a device-bound
view of the package (`mojolearn/_verify_device.py`), which passes the side by
keyword to every public class and computing function the lane reaches as
`mojolearn.<Name>` or `mojolearn.<module>.<Name>`, and to the objects it builds
from them (pipelines, meta-estimators, optimizers, schedules). No child process
is started for the CPU side and `MOJOLEARN_VENDOR` is not read or set by
verify; the variable stays in the product, where it chooses the binding set.

- Each result row carries `side` (`cpu` or `gpu`) and is judged against that
  side's column: the CPU side against the CPU column, the GPU side against
  this installation's vendor column (NVIDIA, AMD or Apple). The columns hold
  one shared reference: identical bits on every vendor and on the host.
- On an installation without a GPU the GPU side reads "not applicable (no GPU
  in this installation)", never a failure.
- A lane whose endpoint has one side only is declared one-sided in its
  fragment (`_one_sided("<lane>", missing="cpu"|"gpu", reason=...)`, registry
  `ONE_SIDED`); its missing side reads "one-sided: no CPU implementation:
  <reason>" and is an owed implementation
  (`docs/plans/verify_through_device/UNMAPPED.md`).
- A public callable the lane reaches that takes no `device` is a cell error
  ("<name> takes no device="), unless the lane is one-sided or the name is
  one of the non-computing names (`_verify_device.NON_COMPUTING`: containers,
  config and file readers, the CPU-inference classes, the process readers).
- The batched worker keeps both sides of a cell in one worker on one fixture
  load. The public endpoint checks and the tape checks run both sides the same
  way; the portable models load through `host_model` on the CPU side and the
  class's own loader on the GPU side.

The report format is `mojolearn.verify-all-report.v2` (one report carries
both sides; v1 carried one). `--compare`, `--commitment` and `--challenge`
read v2 rows side by side (a row's key is `lane@side`) and still read v1
documents. `--tamper-test` writes `mojolearn.verify-tamper-test.v1`.

The lanes of `tools/identity_break.py`, the harness every committed record
was written with. The wheel carries a byte copy of it
(`mojolearn/_identity_break.py`), and the command imports it and calls its
own fixtures, lanes and hash functions, so a hash printed here is the hash
the harness would record on the same machine.
`python/mojolearn/tests/test_verify_all.py` runs both on one machine and
requires equal values.

- **Fixtures** are generated from fixed seeds inside the package: nine kinds
  (base, ties, hashed, wide, denormal, denormal_ftz, dupes, odd, negative),
  20,000 rows by 16 columns (odd: 12,345 by 17), plus held-out rows from a
  second seed. Their hashes are checked against the record before any fit;
  a machine that draws different bytes stops with exit 4 rather than
  reporting divergences that are not arithmetic.
- **On a GPU install** every applicable lane in the selected profile runs (one per public estimator, plus one
  per constructor value that selects a different numeric path, the linalg
  and metrics functions).
- **On a CPU-only install** the public CPU reference lanes run
  (`host_surface.public_reference_lanes()`; use `--coverage` for the current count), fitted inside the
  verifier's reference scope. The list is DERIVED, not hand-written: every
  lane with a CPU training path that a release record covers and the shipped
  table carries a reference for, less the lanes held in `PUBLIC_PENDING_LANES`
  with a stated reason. They cover the
  gradient boosting and random forest and Extra Trees fits, k-means and its
  starts, the k-NN, radius and kernel-density variants, DBSCAN, the linear,
  ridge, logistic and decomposition lanes, SVC, SVR and the isolation forest,
  the Gaussian processes and mixtures, the scalers, ARIMA and Holt-Winters,
  the MLP, Mamba and Transformer blocks and the optimizers, the saved UMAP
  embedding's transform, the pinned GEMM and the Cholesky solve, the KPSS
  test, the bootstrap, the permutation test and Monte Carlo integration, and
  tokenizer, which loads the synthetic vocabulary mojolearn trains itself.
- **Portable models** run on every install: small models trained on a GPU
  and saved, shipped in `mojolearn/verify_reference/models/` (a random
  forest, a symmetric boosting model, a linear regression and a PCA, 179 KB
  together). A GPU install loads them with the class's `load`; a CPU-only
  install with `mojolearn.host_model(path)`. Their file
  bytes must equal the recorded model hash, and the loaded model's answers
  on the held-out rows, whole, row by row and split, must equal the recorded
  GPU answers.

### Every lane is public, and every lane says what this box did with it

The verifier reports every lane the harness defines; nothing is hidden.
`PUBLIC_PENDING_LANES` and the inapplicable-prefix rule no longer remove a
lane from anything; they annotate. A reason decides what a lane REPORTS, and
whether this box can compare it, never whether you can see it.

The reasoning is short: an absence is indistinguishable from a feature we do
not have, and we do have these. A lane with no reference reads OWED, which
names what is missing. That is more than silence gives anyone.

Every run prints a LANE ACCOUNTING block whose denominator is the whole
harness, and gives each lane a state and a sentence:

| state | what it means | gates? |
|---|---|---|
| VERIFIED | it ran and every part read IDENTICAL or N/A | — |
| SMOKE | its full claim is not expressible on this box, but `--smoke` fitted it **twice** and it ran, kept its shape, stayed finite and gave the same bits both times. Never a verification | — |
| SMOKE FAILED | that smoke test found a raise, a NaN or inf, a changed shape, or different bits from two fits on one box. A real defect | **yes** |
| DIVERGENT | its bits differ from the reference | **yes** |
| REFUSED | a part raised, so it did not run | **yes** |
| OWED | no committed record carries a hash for a part of it | no |
| NOT APPLICABLE | no run on this box could ever state its claim: a handful of lanes refuse by name on a CPU-only install | no |
| HELD | its comparison is blocked by a named condition | no |
| NOT RUN | this run did not select it, or its fixture moved past the shipped reference | no |
| UNDECLARED | nothing in the manifest says anything about it. This is a bug, and `tools/lane_accounting.py` fails on it | no |

**Only DIVERGENT, REFUSED and SMOKE FAILED cost the run its pass.** Those are the two that
mean something went WRONG rather than something is missing. A lane whose bits
differ from its reference is the single thing this library exists to detect,
and a lane that raised did not run at all; passing over either would make the
word mean nothing. Everything else is reported and counted, not held against
you. That is the same rule the part level has always followed: a part declared
`n/a:no-backward` has never made a run INCOMPLETE.

**`--smoke` is a looser tier, not a weaker one.** For a lane whose real claim
needs hardware you do not have, it fits the lane **twice, in full**, and reports whether it
ran, kept its shape, stayed finite and produced the same bits both times. Two
full fits, never two probes of one fit: a second probe re-reads the same
arrays and cannot fail, and a cheap check that cannot fail is worse than none.
It is off by default because two full fits is real work, and it skips lanes
the run already executed, so on a GPU install it costs nothing.

**A run that checked nothing is still not a pass.** If a run's whole scope is
NOT APPLICABLE it exits 4 with CANNOT RUN: nothing it ran could state its
claim, so nothing was checked.

**The verdict carries its own scope**, which is what keeps a looser gate
honest. Nobody should have to open the JSON to learn that a quarter of the run
was inapplicable:

```
RESULT: VERIFIED (verified 16 of 20 cell parts (0 divergent, 0 owed, 0 refused,
4 n/a); 2 verified, 2 not applicable, 0 owed, 0 held, of 4 lanes). exit 0
```

Every cell (a lane on a fixture) has five standard parts. `--classic`,
`--neural` and `--all` also include the four extended probes below; `--batch-checks` adds them to
quick or selected-lane runs:

| part | question |
|---|---|
| train | does the fit read back the recorded bits? |
| infer | does the fitted model answer held-out rows with the recorded bits? |
| model | are the saved file's bytes the recorded bytes, and does the reloaded file answer like the model in memory? |
| batch | are the held-out answers the same whole, one row at a time, in an uneven split and by prefix, and equal to the recorded bits? |
| stepfull | for a model that decodes, is a sequence decoded ONE TOKEN AT A TIME with a carried state, at every position, the bits the same model answers when the whole sequence runs as one fresh-state forward pass? |
| batchgrad | do applicable gradient-accumulation checks preserve the bits? |
| batchscale | do applicable changes in batch size preserve the bits? |
| ragged | do applicable ragged-sequence checks preserve the bits? |
| rlpair | does the applicable sampler/replay pair preserve the bits? |

`stepfull` is the decode property, exposed on 2026-09-16. It is the claim an
inference server actually depends on, and the place bitwise determinism
usually breaks, so it is asked of the public classes on the machine you
installed on rather than only recorded by us. Eight lanes have it
(`transformer`, `transformer-window`, `mamba1`, `mamba2`, `mamba2-dtlimit`,
`mamba3`, `samba`, `samba-untied-dropout-accum`); every other lane reads
`n/a:no-decode-state`, which is a declaration rather than a pass. A failure
names the FIRST differing position and prints both values.

Each part reads one state.

| state | meaning |
|---|---|
| IDENTICAL | equal to the reference hash |
| DIVERGENT | different from it, or this machine disagreed with itself between repeats, or batch invariance failed here |
| OWED | no committed record carries this part yet, the record's own columns disagree at one commit, or the part changed after the record (a hash here against an `n/a` there, as when a lane gained a batch declaration); not a pass |
| REFUSED | the lane or probe raised; the sentence is printed (for example a function with no CPU implementation, or a lane whose host binding this install lacks, refused by name). **A refused part did not run, so it is not a pass and it costs the whole run its pass**: any refusal makes the verdict INCOMPLETE and the exit non-zero |
| N/A | the estimator has no such output (a transductive clusterer has no held-out answer) |

The command prints a table per family and a verdict. The verdict line leads
with how much of the run was actually checked, as in `verified 44 of 332 cell
parts (0 divergent, 0 owed, 288 refused, 0 n/a)`, so a run that mostly refused
cannot be misread as a run that passed.

## The PyTorch converter and the data-format front-ends

The adapters are the same API in another format: `mojolearn.import_model(path).run_torch` and the AnnData, MuData and medical image front-ends call the compiled kernels the Python API calls, and compute nothing of their own. `verify` covers their arithmetic through the Python API lanes, so they have no lanes, table rows or fault arms of their own. What is checked for them is what is specific to them: they run from the installed wheel on each vendor, which the release gate runs. (The registered PyTorch operator and the MAX operations were removed on 2026-11-30.)

## Choose the verification cost and scope

Release certification builds native bindings and runs clean and injected-fault
sweeps on several architectures. It is a maintainer workflow, not a requirement
for each user installation. Choose a narrower installed-package command:

```sh
python -m mojolearn verify --coverage                    # inspect scope; no fits
python -m mojolearn verify --models-only                 # bundled saved models; no fits
python -m mojolearn verify --no-models --lanes ols --fixtures base --repeats 2
python -m mojolearn verify --classic --no-models         # every classic fit-based route
python -m mojolearn verify --all --repeats 2              # all applicable properties
```

`--models-only` covers the bundled models, not every possible inference API or
input. `--no-models` excludes that separate bundled-model suite, but still checks
applicable inference/reload/batch properties of the models it fits.
`--models-only` cannot be combined with a profile flag. `--quick` selects
one fit-based route per family; it is smaller, but it still performs training
and is not guaranteed to finish in seconds on every CPU.

Evidence applies to the tested artifact, implementation, inputs, properties and
hardware. Unchanged compatible results can be retained; changing native code,
bindings, numerical behavior or verification protocol requires the affected
checks again. Small targeted checks during development catch bugs before an
expensive final frozen-artifact certification.

The installed CLI defaults to a one-thread setting for supported CPU host and
math libraries. To request up to five threads for an inference check:

```sh
python -m mojolearn verify --models-only --cpu-threads 5
```

The request is clamped to at most the detected available logical CPU count
minus one (minimum one). Process affinity is respected where available. Thread
settings are applied in a fresh interpreter before native imports; numerical
evidence records the selected verifier setting. This setting is not five
parallel algorithm fits and is not an OS CPU/RAM limit. Internally parallel
algorithms can have their own workers; a thread setting cannot guarantee that
a large model fits memory. Start with inference or a named training lane on
machines with limited resources. Read-only coverage/comparison commands do not
launch another numerical process for these settings.

There is no corresponding "five GPU cores" setting. GPU kernels are scheduled
across the selected device by its runtime. Workload size, memory, selected GPU
devices and concurrent jobs are the useful controls. Ordinary users need not
run multi-GPU or large-capacity stress tests to check their installation.

Small boundary fixtures remain valuable: duplicate/tied values, odd row counts,
values near numerical limits, and sizes around kernel or batch boundaries.
These can expose incorrect reductions or indexing that a large easy input
misses. The planned small training profile needs independently recorded hashes;
it is not implemented merely by lowering the old fixture size.

## Different paths, same bits

On a GPU install, `verify --all` prints a short sample of about five lanes, one per family: for each side, the
device, the GPU kernel launches, the bytes copied to and from the device, the host thread splits and the output
hash. The GPU side launches kernels and the CPU side splits host threads, and both give the same hash. The numbers
come from what the runtime counted during the run itself (`what_ran` in the JSON, every lane), so nothing runs
twice. The sample is the last thing the run prints.

## See the two paths

`verify --all` saves what each side did, lane by lane, beside its JSON (`<name>.what-ran.json`) and in your
user cache, and ends its output with the sample above and the line
`See what each side did: python -m mojolearn verify --show-paths [LANE]`. That command reads the saved record and
runs nothing:

```sh
python -m mojolearn verify --show-paths                  # every lane: CPU and GPU counts side by side, both hashes
python -m mojolearn verify --show-paths ols              # one lane: its CPU steps and GPU steps in full, both hashes
python -m mojolearn verify --show-paths --from theirs.json   # a record or a verify --all report from another machine
```

The counts are device launches by site, bytes and calls to and from the device, host routines and host thread
splits and tasks. A DIVERGENT lane shows the two hashes that differ. On a CPU-only install the GPU side was not
run, and it says so.

## The single-device verify commands in `--all`

`verify --all` also runs these commands, in the same process and the same report. Each has its own profile
name, counts and verdict in the JSON (`extended`) and in the text report; each standalone command still works
on its own and is the same code:

| Profile | What it checks | Compared with |
|---|---|---|
| `verify-distributed-program` | captured-program training split over three and four logical shards on device 0: an analytic SGD step, checkpoint and resume of AdamW with dropout and a step schedule, one uninterrupted fit equal to fit, save, load, fit | a shipped reference report, when there is one |
| `verify-partitioned-program` | model, tensor and pipeline execution with logical stages and tensor shards on device 0: an analytic SGD step, a NumPy forward oracle, checkpoint and resume | a shipped reference report, when there is one |
| `verify-graph` | captured graph execution: control flow, derivatives, optimization, checkpoints, saved components | a shipped reference report, when there is one |
| `verify-generation` | native causal generation, sampling, streaming and resume | the CPU and GPU captures of this install (GPU install) |
| `verify-causal-lm` | whole loaded-model capture (logits, prefill and decode, batch, reset, reload, greedy) of eight tiny architectures in float32 (`verify-causal-lm --formats` adds bfloat16 and int8) | the CPU and GPU captures of this install (GPU install) |
| `verify-recipe` | one bundled composed-model recipe (a small transformer `Sequential`), fitted from scratch on every device of the install, its fitted parameters, `digest_` and predictions compared; with the recipe tamper test | the other device of this install (GPU install), or a shipped reference record |
| `verify-model` | one composed program saved with its report in one call (`Program.save`), then `verify-model` in a fresh process on every device of the install, each output against that report | the report the save wrote (saved on the GPU, checked on the CPU and GPU of a GPU install) |

The reference reports of verify-graph, verify-distributed-program and verify-partitioned-program are captured
by every column's identity record from the installed wheel and admitted with the lane tables
(`tools/admit_extended_references.py`: every column must equal the CPU column), so after a release record they
read VERIFIED or DIVERGENT; before the first admission the shipped placeholder reads OWED.

Verdicts: VERIFIED (compared and every value equal), DIVERGENT (a compared value differs), FAILED (the
command's own checks failed), OWED (its own checks passed but there was nothing to compare with: a CPU-only
install and no shipped reference). A capture with nothing to compare against reads OWED, never VERIFIED.
DIVERGENT and FAILED fail `verify --all`; OWED does not. Every capture runs in its own worker process in the
same pool as the identity cells. Shipped references live at `mojolearn/verify_reference/extended/<profile>.json`
when they are admitted.

## Your own composed model and program

A recipe states how a model is made and which results to compare: `outputs` selects any of `digest`
(the fitted `digest_`), `parameters` (every fitted parameter array, or a list of names), `predict` and `score`:

```sh
python -m mojolearn verify --recipe r.json                          # fits on every device here, writes r.record.json
python -m mojolearn verify --recipe r.json --against other.record.json   # a record from another machine
```

`mojolearn.recipe(model, ..., parameters=True)` writes a recipe from a live `Sequential` or estimator. A
difference names the output (for a parameter, `param:<name>`) and its first differing element.

For inference, `Program.save(path)`, `Sequential.save_checkpoint(path)` and `Sequential.export(path)` write the
model and, in the same call, its verification report beside it (`<path>.verify.json`: this install's outputs on
seeded inputs, by digest). On another device:

```sh
python -m mojolearn verify-model model.program                 # each output against model.program.verify.json
python -m mojolearn verify-model model.program --device cpu    # on a GPU install: this machine's CPU against it
```

The same check is `verify_model(model)` in every language's package, through the C library: it runs the saved
model on the library's device and returns the report, with each output judged MATCH or DIFFER against the
report saved beside the model (or the one given as `expect`).

## Verify from any language

The core library carries its own verify: its lanes (one or more fixed fits per estimator family and per
function module), their recorded references, the tamper and the comparisons. Every language package calls it
by the same function names, each returning the lines the command prints, its exit code (the table under
[Exit codes](#exit-codes)) and its evidence document:

| Function | Command-line equivalent |
|---|---|
| `verify_lanes(lanes=, profile=, quick=, repeats=, tamper=, smoke=, out=)` | `verify` |
| `verify_tamper_test(lanes=)` | `verify --tamper-test` |
| `verify_cross_check(scope, lanes=, library=)` | `verify --cross-check` (a GPU library against the CPU library) |
| `verify_compare(a, b, ...)`, `verify_commitment(doc)`, `verify_challenge(doc, a, b)` | `verify --compare`, `--commitment`, `--challenge` |
| `verify_report()`, `verify_env()`, `verify_check_fixture(expect=)` | `verify --report`, `env`, `check-fixture` |
| `verify_identity(lanes=, keep=, repeats=, check=)` | `identity` |
| `verify_model(...)`, `verify_recipe(recipe, against=, record_out=, tamper_test=)` | `verify-model`, `verify --recipe` |
| `verify_generation`, `verify_causal_lm`, `verify_graph`, `verify_distributed_program`, `verify_partitioned_program` | the commands of the same names |
| `conformance_export(out)`, `conformance_validate(bundle, report=)`, `conformance_diff(bundle, ...)` | `conformance export`, `validate`, `diff` |

A library is one device and one numeric mode, so the old `--device` and `--vendor` options name the library
that is loaded; a `fast` library's verify exits 3, as the command line does for `fast` binaries.

## The same bytes from every language

`tools/ops/xlang_identity.py` runs a set of estimators through each language package's generated wrapper (C,
C++, Go, Rust, Julia, Python, R, Mojo, MATLAB) on one device column and writes each output's bytes; `compare`
joins the runs of any number of machines into one table, one column per language and device, and exits 1 when
an output has more than one hash. The cases and how to add a device are in
`verification/records/cross_language_identity/README.md`.

## Custom and imported models across devices

`tools/ops/custom_model_evidence.py` runs a fixed set of custom and imported models through the C library on one
device and records the core's digest of every output: a saved program and its report, six imported ONNX models,
a `Sequential` trained from a recipe, and a session program trained with `Program.fit`. Run it on each device,
then join the runs into one table, one column per device, MATCH or DIFFER:

```sh
python3 tools/ops/custom_model_evidence.py run --device sm_89 --out run_nvidia
python3 tools/ops/custom_model_evidence.py run --device metal --out run_apple --peer run_nvidia   # NVIDIA's saved models, checked here
python3 tools/ops/custom_model_evidence.py compare run_nvidia run_apple
```

The table is written to `verification/records/custom_models/latest/`, with the commit and library version it
ran on; its `README.md` lists the cases.

## Whole loaded-language-model inference

The expanded 0.8.7 source includes a small, separate composition check for
loaded Llama, Mistral, Qwen2, Qwen3, Phi3, Mamba and Mamba2 models. The v2 profile
has 24 cases, including tied/untied Llama heads, windowed attention, nonzero
QKV biases, QK normalization, fused checkpoint mapping, and FP32/BF16/int8 weights:

```sh
python -m mojolearn verify-causal-lm --device cpu --output cpu-models.json
python -m mojolearn verify-causal-lm --device gpu --output gpu-models.json
python -m mojolearn verify-causal-lm --compare cpu-models.json gpu-models.json
```

This checks complete logits, prefill versus carried-state decoding, batch
invariance, cache reset, reload and greedy outputs. Output paths must be new.
CPU threads default to one. The comparison requires matching fixture/profile
bytes; a successful capture reports `CAPTURED_UNQUALIFIED`, and matching
captures report `NUMERICAL_MATCH_UNQUALIFIED`. These are numerical evidence,
not automatic reference admission or a release certificate. Composition faults
are distinct from faults injected into native arithmetic. Refused architectures
(such as Gemma) are not covered by this profile. It runs on one GPU.

## What the CPU training bindings are for

Every wheel since 2026-09-16 carries all thirty-two host (CPU) bindings, the
sixteen training ones included, so that the lanes above can be re-run on the
machine you installed on. **They exist to check the claim, not to train your
models.**

- **Verification.** `verify --all` fits each lane on your CPU and compares the
  bits against what Apple, NVIDIA and AMD recorded. That is the whole reason a
  fit is in the wheel at all.
- **Small data, and reproducibility.** The fixtures are 20,000 rows by 16
  columns. A fit at that size is a check you can read the result of in seconds,
  and it gives the same bits on every machine, this year and next.
- **Air-gapped checking.** No network, no dataset, no second machine and no
  GPU. A box that can never reach one of our GPUs can still hold us to the
  claim.

**They are not a CPU training engine and they are not tuned for speed.** A host
binding is a device kernel restated as a serial host loop so that it produces
the device's bits exactly; it is single-threaded by construction, because a
reduction whose order depends on a thread count does not give one answer.
Timing one against a GPU fit, or against another library's threaded CPU fit,
measures that choice and nothing else, so please do not file it as a
performance bug. To train a model, train it on a supported GPU and load it
anywhere; `verify --all` checks that path too, with the portable models.

This is also why ordinary CPU `fit` still refuses. The bindings ship, but
`mojolearn.LinearRegression().fit(...)` on a CPU-only install raises by name
and tells you to train on a GPU and load the saved model. The verifier reaches
them through a private scope of its own
(`python/mojolearn/_cpu_reference.py`), so shipping the binaries widened what
you can CHECK and changed nothing about what the library will train for you.

## Flags

| flag | effect |
|---|---|
| `--classic` | every classic lane this install runs (classical training and inference, saved models), on all nine fixture variants |
| `--neural` | every neural training, backward and optimizer lane this install runs, on all nine fixture variants |
| `--all` | `--classic` and `--neural` in one run, one report and one exit status |
| `--models-only` | only the bundled saved models, without training |
| `--quick` | one lane per family of the selected profile (classic by default) on the base fixture |
| `--lanes a,b` | only these lanes (within the selected profile) |
| `--fixtures a,b` | only these fixtures |
| `--repeats N` | fits per cell (default 1); two or more also catch a cell that moves on this machine |
| `--no-models` | skip the portable models |
| `--json` | one JSON report on stdout, progress on stderr |
| `--reference-table PATH` | compare against another table |
| `--tamper-test` | tamper with one input and show verify catches it (below) |
| `--cross-check [quick\|default\|all]` | compare your GPU against your CPU (below) |
| `--json-out PATH` | also write the evidence document to PATH |

The default sweep does not run performance benchmarks. It uses one fixed
fixture per applicable algorithm, one fit per cell, and isolated workers with
a 120-second per-cell limit. A profile flag adds the numerical edge-case fixtures;
`--quick` samples families and does not replace full algorithm coverage. The
reference fixture inputs retain their historical sizes, so this change reduces
fixture multiplicity without changing any expected hashes.

The three checks answer different questions, and are worth more together than
separately:

1. **`--cross-check`**, your GPU against your CPU. Trusts nobody: you generated
   both sides on your own machine.
2. **`--all`**, your machine against our recorded columns. Trusts our table,
   which is auditable because the raw columns are committed under
   `bench/results/identity_break/` and the document names the exact file and
   commit each reference came from.
3. **`--tamper-test`**, which shows the comparison can fail at all. Without it
   the first two are checks nobody has watched fail.

## Can you watch it fail?

A verifier that only ever passes proves nothing. `verify --tamper-test` lets you
see the comparison catch a wrong answer, on your machine, in your installation:

    python -m mojolearn verify --tamper-test

It runs one lane twice per side through the ordinary comparison, the same code
path that judges every other lane: on the CPU side (`device="cpu"`) and on the
GPU side (`device="gpu"`), each nudged on its own. Once on the untouched
fixture, which must read IDENTICAL, and once with every value of the input's
first column moved up by one ULP, which must read DIVERGENT; both sides must
catch their own nudge. The perturbation is real arithmetic at run
time, not a printed verdict, so it needs no special build; the lane computes
correctly over an input whose last bits differ, and the comparison is what
notices. Exit 0 only if **both** arms behave, so a comparison stuck on either
answer fails it.

Two commands, then, and the passing one means something because the other one
can fail.

### Owed parts the host sabotage cannot move (maintainers)

The CPU identity gate (`.github/workflows/cpu-identity-gate.yml`) has a
negative control of its own. It builds every host binding again with
`-D MOJOLEARN_HOST_SABOTAGE=1`, reruns the covered lanes on that set, and
`tools/cpu_identity_gate_check.py owed` requires every OWED cell part (one no
committed GPU record hashes yet) to move between the production and the
sabotage CPU columns. A part that does not move rests on nothing.

A few parts cannot move, because the sabotage faults never reach the bytes
they hash. They are listed, one entry per lane and part with its fixtures and
its reason, in `SABOTAGE_EXEMPT_ENTRIES` in `tools/cpu_identity_gate_check.py`.

| Lane | Part | Fixtures | Why the sabotage does not reach it |
|---|---|---|---|
| `radius`, `radius-manhattan`, `radius-chebyshev`, `radius-minkowski-p3` | model | all 9 | the saved file is the training rows and the knobs; fit computes nothing and the ball cover is built per query |
| `iforest` | model | all 9 | the saved file is the training matrix, the knobs and a constant `offset_`; the forest is rebuilt on every scoring call and never saved |
| `rbf-sampler` | model | all 9 | the saved Philox weights and offsets depend only on `n_features` and the seed; the sabotaged GEMM is in `transform`, which is not saved |
| `kernel-ridge-poly` | model | 8 (all but `negative`) | reached but inert, since the one ulp flip in the kernel matrix does not survive the `alpha=64` solve into the float32 dual |
| `standard-scaler-no-std` | model | `ties` | reached but inert, since the saved mean is a sum of small integers, exact in float32 in any order |
| `optim-sgd` | batch | all 9 | the batch arms step SGD without a clip, which is elementwise; only the clip norm is a reduction the sabotage moves |
| `select-d` | train, batch | all 9 | the result is an integer differencing order, and a one ulp change in the KPSS statistic crosses no threshold |
| `agglomerative` | batch | `denormal`, `denormal_ftz` | reached but inert, since the 64 held out rows get the same labels with and without the fault |

**These parts are not covered by the sabotage control.** The owed check admits
them on the production CPU hash and the agreement of the other columns alone.
Every other part of these lanes still moves, with one exception. `select-d`
moves in no part at all, so that lane has no negative control in the CPU gate.

The check prints each exempted part as `EXEMPT` and counts them in its verdict
line, in the form `owed verdict OK (M of N owed cell part(s) moved, E
exempt part(s) did not move as listed, F failure(s))`. An exempted part that
does move fails the check. That is deliberate, not strict. The fixtures are
seeded and the three runners agree, so a move means a code change now lets the
fault reach the part, and the entry is stale.

To remove an entry, add a fault the sabotage build reaches that part with (for
example a value flip in the code that writes the saved file, or a
`MOJOLEARN_HOST_SABOTAGE` arm on the KPSS decision), rerun the gate, and delete
the entry once the part moves. A failing `EXEMPT but MOVED` line asks for the
same deletion.

## Your GPU against your CPU

The strongest of the three checks, because it requires trusting **nobody**:

    python -m mojolearn verify --cross-check

Comparing your machine against our recorded columns asks you to believe we
recorded honestly. This asks you to believe nothing. Each lane is fitted once
on your GPU, then the same fitted model is asked for the same held-out answer
twice: from the GPU estimator, and from the saved model reloaded through the
CPU host binding. You generated both sides, on two genuinely different pieces
of hardware in your own box, and what it demonstrates is exactly the claim the
library makes. It also works on any GPU mojolearn supports, not only the three
vendors we happened to record.

There is **one digest implementation**, the harness's own, used for both sides,
so there is no second comparison path that could drift from the first. The only
difference between the two arms is which binding answers.

It compares two different things, where the lane has both:

- **`infer`** is cross-vendor identity: same input, different hardware, same
  bits.
- **`batch`** is batch invariance: same row, different batch neighbours, same
  bits. That is a different axis, and the one that bites a serving system
  batching dynamically: a prediction that changes with traffic is a real
  problem. A lane that declares `n/a` for batch keeps its `n/a`.

**Scope.** The intersection is every registered lane with both a shipped GPU
path and a reachable host inference route. Its size is derived from the
installed wheel, not a fixed historical count.

| Tier | Lanes | Fixtures |
| --- | --- | --- |
| `quick` | One eligible lane per family | Base |
| `default` (also bare `--cross-check`) | Up to 24 eligible lanes | Base |
| `all` | Every eligible lane | Every fixture |

`all` works on Apple Metal as well as CUDA and HIP. It runs sequential batches
in fresh processes to bound accumulated resources without truncating coverage.
The 24-lane default is a routine runtime budget, not a hardware restriction.

```sh
python -m mojolearn verify --cross-check all --cpu-threads 1 --json
```

Explicit `--lanes` or `--fixtures` selections override the tier and are labeled
`custom` in the report. Reports include the requested lanes, requested fixtures,
missing cell parts and completeness. A skipped lane, missing fixture or failed
batch prevents a successful exit even if every completed comparison agrees.
These checks cover GPU-fitted models' inference and batch behavior;
Default `verify`, `verify --classic` and `verify --all` combine bundled reference hashes with these
local GPU/CPU comparisons. Explicit `--cross-check` runs only the latter.

**On a CPU-only install it says so and exits 4.** There is no second piece of
hardware to compare against, so the cross-check did not run: that is neither a
pass nor a failure, and it is never silently skipped.

## Two strangers, with us out of the loop

The honest gap in everything above is that **we** published the reference
table. Nobody outside has rerun these lanes on their own hardware, and we
cannot manufacture that.

But once the evidence document exists, you can do it without us:

    # on a 4090
    python -m mojolearn verify --all --json-out mine.json
    # on an M2, someone else
    python -m mojolearn verify --all --json-out theirs.json
    # either of you, anywhere
    python -m mojolearn verify --compare mine.json theirs.json

It compares every cell hash in the two documents, prints the two provenance
blocks side by side, and says whether the machines were genuinely different.
If the hashes match, two people have demonstrated the claim **to each other**,
with us entirely absent. That is stronger than anything we can publish about
ourselves, and it needs no GPU, no bindings and no network to run.

### Matching quick, default, full and neural scopes

Choose verification scope on each machine and add `--json-out`:

```sh
python -m mojolearn verify --quick --json-out quick.json
python -m mojolearn verify --json-out default.json
python -m mojolearn verify --all --json-out all.json
python -m mojolearn verify --compare mac.json nvidia.json --json-out comparison.json
```

Comparison reads the scope recorded in the files; it does not execute algorithms
or select a new quick, classic, neural or all run. One comparison command handles all scopes:
it compares shared cells with matching input and protocol fingerprints, lists
cells present only in either file, and flags incompatible cells individually.
Compatible matches remain visible even when other cells cannot be compared.
Matching scope gives complete coverage; different scope can give useful partial
coverage. A `--all` report holds both profiles' cells, so it compares against
a `--classic`, a `--neural` or another `--all` report over the shared cells.

`AGREE` (exit 0) means complete agreement. `INCOMPLETE` (exit 4) retains matches
but identifies coverage gaps. `INCOMPARABLE` (exit 4) means no shared cells have
compatible inputs. An actual mismatch takes precedence over gaps and returns
`MISMATCH` (exit 1). Malformed documents and broken commitments still fail.

Starting with 0.8.27, comparison includes both GPU and CPU values in the bundled
local cross-check, derives disagreement from those values, and refuses to hide
missing rows or failed workers. Saved-model fixture fingerprints are recorded
even when the routine training selection uses only the base fixture, so quick
and default reports have the metadata required for comparison. `--json-out`
also saves the comparison result itself.

Reports made by 0.8.26 quick/default verification can lack fingerprints for
non-base saved-model fixtures; comparison refuses those missing inputs rather
than inventing evidence, while still comparing other compatible cells. New
reports from the corrected verifier include those fingerprints.
Commitments now also bind the nested cross-check values, requested scope and
execution status. Existing documents without that section retain their original
commitment bytes; commitments for older documents containing that section must
be regenerated and exchanged again because the old commitment did not cover it.

### If you have nobody to swap with

`bench/results/verify_reports/` carries OUR OWN evidence documents, one per
device class, each taken at the commit named inside it, so
`verify --compare mine.json ours.json` works on the day you install the wheel.

**It is weaker than two strangers comparing and it does not replace it.**
Comparing against our document puts us back in the loop: the answer then
depends on our having run what we say we ran, on the hardware we say we ran
it on. The paragraph above is the protocol that removes us; this is the
fallback for someone who has not yet found a second party, and a way to check
that your install produces a comparable document at all. The comparison is
also `INCOMPARABLE` rather than an agreement whenever the harness digest, the
fixture fingerprints or a property protocol differ, so a document of ours from
another commit will refuse to agree with yours rather than appear to.

### A comparer's one failure mode is agreeing too easily

This command is meant to be pointed at us, so the interesting question is not
whether it says `AGREE` when two honest documents match. It is every way of
getting `AGREE` **without** two machines having computed the same bits. Each
one below is its own outcome with its own exit code, and each was built and
watched before the code that catches it existed:

| result | exit | meaning |
|---|---|---|
| `AGREE` | 0 | every shared cell part carries the same hash, both sides computed it, and none is present in only one document |
| `MISMATCH` | 1 | at least one cell part differs; every differing cell is named with **both** values |
| `SELF-CONTRADICTED` | 1 | a cell part reads `MOVED`, `BATCH_MOVED` or `RELOAD-MOVED`, meaning that box gave two different answers for one fit. Two documents carrying the same such string hold the same text and agree only that the claim is false |
| `AGREED ON A DIVERGENT ANSWER` | 1 | both sides hold the same hash for a cell that one of them judged DIVERGENT against its own reference table. Two machines reaching the same wrong answer is a finding, not a pass |
| `INCOMPLETE` | 4 | nothing differs, but the runs did not cover the same ground: a cell in only one document, a cell **neither** side computed (`value` null, where the probe raised), or two different `n/a` reasons |
| `SAME DOCUMENT` | 4 | the two files are byte-identical. That is one document handed over twice, and it can only agree with itself |
| `MALFORMED` | 2 | a file is not an evidence document, or names one cell part twice. A duplicated row would otherwise let a party paste the other's answer over their own and hide the loss |
| `COMMITMENT BROKEN` | 1 | a document is not the one its party committed to before the exchange. Only `MALFORMED` outranks it: until you know a document is the one that was committed to, no headline about its cells is honest |
| `CHALLENGE BROKEN` | 1 | a challenge is answered and the answer does not hold up: only one document carries one, the two answer different challenges, the challenge is not what its own pair of commitments hashes to, that pair is not the one in hand or the one published, a response does not match the challenge commitment published for it, the two carry the same challenge nonce, or the two answered over different input. It sits directly under `COMMITMENT BROKEN`, and above every cell outcome, because until it is settled the reader does not know these cells were computed rather than written out of the shipped table. Absence of a challenge never lands here |
| `SAME FILE` / `CANNOT READ` | 2 | both arguments are one path, or a file is missing or not JSON |

A cell recorded with the **same** `n/a` reason by both sides is an absence they
agreed on, counted separately from agreement. If both documents describe the
same device the output says so: that shows repeatability, not cross-hardware
identity. Nothing is ever summarized as a bare count; every differing,
self-contradicted, uncomputed and one-sided cell is printed by name, and a
truncated listing says how many it hid.

`AGREE` is the **last** outcome tried, and the exit-1 outcomes are read before
the exit-4 ones. That ordering is the same one `verify --all`'s own verdict
carries: a wrong answer outranks an absent one, and no number of parts that did
run makes up for one that did not. Each document's own verdict and detail line
are printed beside the comparison, because two parties can agree while one of
them checked a fraction of what a reader assumes.

Every path out of the command prints exactly one `RESULT:` line and returns a
code from that table, including a crash, so an empty output or a failed
invocation can never be read as a pass. It dispatches **before** the import and
numeric-tier checks: under `MOJOLEARN_NUMERIC_MODE=fast` every other check
refuses with exit 3 and `--compare` still runs, because a third party has none
of our bindings.

### Commit first, then exchange

Every outcome in that table is about a document that is malformed or that
contradicts itself. None of them is about a **well formed** document whose
numbers were never computed by the machine it names, because the party wrote
them down after reading the other party's file. Whichever side receives the
other's document first can paste its cell values under their own provenance,
and `--compare` reads a clean `AGREE` across two "independent" vendors.

Commit-reveal closes that, and it is the cheap standard fix: before either
party can see the other's file, each publishes a hash of their own document
under a random nonce they hold back.

    # each party, on their own machine, before anything is exchanged
    python -m mojolearn verify --all --json-out mine.json
    python -m mojolearn verify --commitment mine.json     # prints one line

Publish that 64-character line however you like -- a message, a mailing list
post, a gist, a git tag. There is no transport here and there must not be.
Then exchange the documents, which carry the nonces, and either party runs:

    python -m mojolearn verify --compare mine.json theirs.json \
        --commitment-a <the line you published> \
        --commitment-b <the line they published>

Each argument takes the line itself or a path to the `.commitment` file
written beside the document. A party who published a commitment cannot copy,
because what they are bound to was fixed before there was anything to copy.

**What the commitment covers** is the whole design, and the reason lives in
`commitment_preimage` in `python/mojolearn/_verify_all.py`, next to the code,
not here. In short: exactly the fields `compare_documents` reads -- the
format, every cell row, the whole device block, the verification contract,
the binding digests and the document's own verdict and detail line -- and
nothing else. Cells alone would leave a forger free to swap the provenance,
which is the half they never needed to change. The file's bytes would break
on re-indenting, and a check that fires on honest handling is a check people
learn to click past, so it hashes parsed values re-serialized canonically and
excludes the wall-clock fields by name.

**A comparison without commitments is not an error.** Two strangers with two
files and no prior arrangement still get the full comparison and exit 0. What
changes is that the output says what it does not show, in the same place and
the same voice `same_device` is called weaker than `independent`:

    COMMITMENTS: none were exchanged. Nothing here shows that either document's
    numbers were COMPUTED by the machine it names. Whichever party received the
    other's file first could have pasted its cell values into a document
    carrying their own provenance, and this command cannot tell that apart from
    two honest runs. This result is WEAKER for the same reason two documents
    from one device are weaker than two vendors.

and the `RESULT: AGREE` line itself carries `WEAKER THAN IT LOOKS`, so a
reader who greps for `RESULT:` cannot get the strong sentence without the
reason. A commitment carried **inside** a document is reported as
self-declared and never as a check that passed: the nonce ships with it, so
anyone holding the document can recompute it. One commitment presented for
both documents, and two documents carrying the same nonce, are refused.

### The challenge: commit, exchange the lines, then run

**What commit-reveal does not close.** It stops a party copying after seeing.
It does not stop a party synthesizing a document from the reference table
shipped in this wheel, which pins the expected hash of every cell on every
pinned fixture, and committing to that without running anything. A commitment
is evidence about ORDER, never about execution.

The challenge closes that, and the protocol grows one round for it:

    challenge = sha256("mojolearn.verify-challenge.v1\n" || min(c_a, c_b) || max(c_a, c_b))

Both parties publish their commitments, exchange those two lines, and only
then run

    python -m mojolearn verify --challenge mine.json \
        --challenge-from <your line> <their line>

which reseeds `identity_break.fixture('hashed', seed=...)` from the challenge,
reruns the document's own lane set on it, appends a `challenge` block and
prints a SECOND line to publish before the documents are exchanged. Those
hashes are in no table we ship, so they cannot be written in advance; and
because `--compare` reads no table -- it compares two documents to each other
-- unreferenced cells are exactly what it can check. The block is kept out of
`cells` so `verify --all`'s own verdict, which does judge against the table,
never sees a cell it has no reference for.

The second line is not ceremony: two honest responses are IDENTICAL, so a
response nobody was bound to can be copied out of the other party's file after
it arrives. Its digest has its own domain separator and covers the document's
round-one commitment, so it cannot be presented for a different document. The
challenge block is deliberately EXCLUDED from the round-one commitment: it is
derived from that commitment and so arrives after it, and a check that fired
on the protocol working would be worse than no check.

**What it does not prove**, in the same breath as what it does: it does not
prove two PEOPLE (one party with one machine can answer once and write both
documents around it, and the device blocks are self-reported); whoever
publishes their commitment LAST can grind nonces to steer the challenge, so
the fixture is not an unbiased draw, though every candidate still has to be
run to be answered; and it proves execution of what it covers, on one fixture
of one kind, so a party who answers honestly and writes the rest of the
document out of the table still passes.
`docs/VERIFY_EXTERNALLY.md` carries the adversary model as a table.

The comparer takes its lanes from the two documents and never enumerates,
greps or imports a lane list of its own, so it cannot grow a second idea of
what the lane set is. Where a lane list **is** needed, as in `--cross-check`,
it is read from the registry by import, the same way `tools/lane_select.py`
and `tools/verification_matrix.py` read it.

The lane map `tools/lane_select.py` selects from is derived from code alone:
each lane's Python entry points, closed over the package's own imports symbol
by symbol, the bindings those doors load (by syntax, plus the tables
`_backend` and `host_model` route a CPU-only install through), and each
binding's Mojo sources resolved the way the build resolves them
(`tools/bincache.py`, the walk `tools/binding_stamps.py` digests after every
build). No list in `host_surface.py` places a file. `tools/lane_map_import_graph.py
--compare` prints every file the selector attributes to a lane that no import
path from that lane reaches (there must be none) and, for the record, how much
wider the pure import graph is than the per-export narrowing; a file only the
graph reaches is attributed to the lanes declared for the bindings that compile
it, by name, never widened to every lane. An unattributed changed path still
stops every caller with `UNATTRIBUTED PATH: <path>`.

## The evidence in the repository

Every identity record run, and the proving and GPU smoke runs of the same commit, leave one evidence set per
column in the repository at `verification/latest/<column>/` (cpu, nvidia, amd, apple), always overwritten:
git history is the history. A column holds `MANIFEST.json` (version, commit, the wheels and their sha256, the
device and driver, start and end, wall time and busy cores per step, the R2 location of every full log) and
one directory per part:

| Part | Holds |
|---|---|
| `record/` | the recorder's summary, every column record JSON it wrote (the tables admission builds from), the single-device verify reference captures (`extended-references/`), the chunk logs |
| `verify/` | the whole `verify --all` JSON report, each single-device command's block under `extended/`, what each side did per lane (`what-ran.json`), the tamper-test summary |
| `proving/` | pass, fail and error counts and the failed test names of each proving pytest step |
| `smoke/` | the GPU smoke's `SUMMARY.txt` and the failed lanes and tests of each pool |

Logs are capped at their last 64 KiB and saved as `*.log.txt`; the full logs stay in R2. A part of a new commit
replaces the column's directory whole; parts of the same commit sit side by side, and one column never touches
another. The jobs stage their part on the box (`tools/verification_evidence.py stage`); on the Mac,
`python3 tools/box_persist.py fetch --tag <tag> --extract --evidence` (or
`python3 tools/verification_evidence.py install --from <fetched dir> --commit`) writes and commits them, and the
release commits every column's evidence on `ref/<commit12>` beside the admission. Read it with
`git log -- verification/latest` or `git show ref/<commit12>:verification/latest/nvidia/MANIFEST.json`.

## The evidence document

`--json` (and `--json-out PATH`) emits the run as data rather than a verdict,
for a reader who did not run it and should not have to take a word on trust:

- **every cell**, with the hash computed here, the hash expected, the verdict
  and the wall time, so a run can be audited or two runs diffed;
- **what produced the numbers**: the version and commit, and the sha256 and
  size of every binding actually loaded, host bindings included;
- **where each reference came from**: the committed column, its vendor and the
  commit it was recorded at, as a path under `bench/results/identity_break/`
  that you can open in this repository and re-run;
- **the tamper-test result**, in the same document, so one artifact shows both
  that the comparison caught a deliberately wrong answer and that the real
  lanes matched;
- **counts that cannot be misread**: lanes checked and skipped with the reason
  for each, portable models counted separately, and cell parts compared and
  refused.

The human report and the JSON are rendered from the same object, so they cannot
drift into describing different runs.

## How long it takes

The fixtures are the harness's own sizes (20,000 rows), which the records
were written at; they are not reduced for this command, because a smaller
fixture would hash different bytes.

| install | `--quick` | `--classic` |
|---|---|---|
| CPU-only, Apple M4, one core | 2 s | about 25 min, measured (122 lanes, 9 fixtures, 4 models; 1,488 s summed over 17 chunked processes at one core) |
| CPU-only, x86 Linux (AMD EPYC, 8 vCPU) | 2 s | 6 to 12 s |
| Metal, Apple M4 | 12 s (26 lanes, base fixture) | more than an hour (about 180 lanes x 9 fixtures) |

On a GPU install `--classic` (and `--all`) holds the GPU for the whole run: spectral
clustering, HDBSCAN, the byte-level language model and the multi-class
boosting lanes take 40 to 140 s each on the M4. On a shared GPU run it in
pieces, `--lanes a,b,...` a group at a time, or check one area with
`--lanes` and `--fixtures base`. `--quick` is the few-seconds check.

**Maintainers: do not run a full Apple column routinely or for every alpha
release.** Use the exact-wheel light smoke and target numerical checks at changed
arithmetic, missing references, or a specific observed failure. A full Apple
column takes more than seven hours; it is not a publication requirement. Full-column diagnostic guards remain in place.

Routine checks can use an implemented CPU route. A CPU result does not establish
Metal correctness, and a GPU-only route has no CPU evidence merely because the
corresponding serial algorithm exists. Preserve successful compatible records;
repeat only the affected work and the final new wheel's small installed smoke.

## Exit codes

| exit | meaning |
|---|---|
| 0 | `VERIFIED`: at least one part IDENTICAL; no DIVERGENT, REFUSED or OWED parts, and no withheld lanes in the requested full scope. N/A is inapplicable, not a passed test |
| 1 | `MISMATCH`: at least one part DIVERGENT. A wrong answer outranks an absent one, so this is read before INCOMPLETE |
| 2 | invalid usage |
| 3 | refused: the process loaded a tier other than IDENTICAL |
| 4 | `INCOMPLETE`, or cannot run: **any** judged part REFUSED, or the import raised, or the fixtures differ. A part that did not run is not a part that passed, and there is no number of parts that did run which makes up for one that did not |
| 5 | missing reference or incomplete scope: no table, any OWED part, or withheld/stale lanes in the requested full scope |

A run in which an install lacks most of its host bindings reads
`RESULT: INCOMPLETE (verified M of N cell parts ...)` and exits 4.

## What a local run proves, and what it does not

A VERIFIED result says that this build, on this device, reproduced the
committed records' bits on every IDENTICAL part it ran. Because each
reference hash was recorded on other vendors' hardware (the report names
which), an IDENTICAL part on your machine joins those columns: your machine
and the recorded Apple, NVIDIA, AMD and CPU columns give the same bits there.

It does not re-measure the other vendors, cover inputs other than the
fixtures, cover lanes added after the table was generated (they read OWED),
or say anything about speed. OWED parts are claims no record backs yet. A
CPU-only install checks the CPU reference lanes and the portable models,
not GPU training.

## Sharing a report

```sh
python -m mojolearn verify --all --json > mojolearn-verify.json
```

The report carries the mojolearn version, the commit witness of the build,
the numeric mode, the vendor and device, the CPU model, the platform, Python
and numpy versions, the sha256 of every loaded binding, the table's sha256,
and for every cell part its value, its state and the reference columns it
was compared with (record directory, vendor label and commit). Attach it to
an issue as is.

## Regenerating the reference table (maintainers)

### Recording both columns from one run (2026-11-24)

The recorder takes the side through the public `device=` parameter, in one
process: `--side cpu` writes the CPU column (label `cpu-<cpu model>`, the
`host` object), `--side gpu` the installation's GPU vendor column, and
`--side both` the GPU column to `--json` and then the CPU column to
`--cpu-json` in the same process. With no `--side` the run records the
installation's own side. `--jobs N` shards the CPU side only (every child is
`--side cpu`). On an NVIDIA box, both columns of one release record:

```sh
MOJOLEARN_NUMERIC_MODE=identical python tools/identity_break.py --side both \
  --json nvidia-<gpu>.json --cpu-json cpu-<cpu model>.json
```

Each record carries `side`; `--merge` refuses parts of different sides, and
the reference admission classes a `--side cpu` record as the CPU column
whatever backend the installation loaded. Older records (no `side`) are
read as before. A release records the lanes of the families that changed and
keeps every other family's columns (`tools/release_families.py`;
`tools/release.py --rebuild-all` records every lane).

The table is `python/mojolearn/verify_reference/table.json`, generated from
the committed columns under `bench/results/identity_break/`; no hash in it is
typed. After a release record lands:

```sh
MOJOLEARN_NUMERIC_MODE=identical python -m mojolearn verify --all \
  --emit-reference python/mojolearn/verify_reference/table.json
```

It admits a column only when it is identical mode, names a commit, ran the
default fixture size on one device, is not a sabotage, partial, probe or
smoke run, and its fixture hashes equal the current harness's. Per cell part
and device class the newest commit wins; a class that differs at an older
commit is kept with its own value, so the release admission sees it and
refuses the cell, and classes that differ at the same commit leave the part
without a reference. `--records DIR` names other record
directories.

New tables require at least two identical, valid digest samples per part,
matching input witnesses on each cell, held-out witnesses on non-training
parts, and matching protocols for batch and other numerical properties.
A probe error refuses the part even if it also returned a matching hash.
Historical tables remain readable; `--coverage` explicitly labels a table
without the new admission policy as legacy. Regenerate and replay references
from the release artifacts before treating them as release qualification.

The portable models are saved on a GPU install and kept only when their file
bytes equal the table's model reference, so a shipped file is byte for byte
the file every recorded vendor wrote. Without `--lanes` it saves every model
the shipped bundle carries, on its own fixture, plus the four default lanes on
`base`; `--lanes` with `--fixtures` (default `base`) names others:

```sh
MOJOLEARN_NUMERIC_MODE=identical python -m mojolearn verify \
  --emit-models python/mojolearn/verify_reference/models
```

### The scripted regeneration

Three scripts carry the whole procedure from one pushed commit:

| step | where | command |
|---|---|---|
| column records | each box, every binding built: NVIDIA, AMD, Apple, and `cpu` for the host column | `tools/record_identity_column.sh <vendor-label> <absolute outdir>` |
| admission | the Mac, this checkout | `tools/admit_identity_columns.sh --build-host <outdir>...` |
| portable models | one GPU box, after the new table is pushed | `tools/record_identity_column.sh <gpu-label> <outdir> --models`, then `tools/admit_identity_columns.sh --models <outdir>/models` |

`record_identity_column.sh` runs `tools/identity_break.py --json` with the
identical tier, the backend the label names (`--require-backend`), the default
fixture size on one device, every part and every fixture, `--repeats 1` (Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun; the second witness is the other GPU vendor), and
CPU pools at 3 threads, over the classic profile's lanes (`SCOPE=routine`, the default; `SCOPE=all` adds
the neural profile; `SHARD=i/N` splits the lanes into records that are each
admissible alone). It refuses harness overrides, sabotage switches and a tree
whose sources differ from its commit, and ends with the
`tools/identity_columns.py check` verdict, which is `admit()` itself.

Reuse is the default (Andrew 2026-10-31: reuse good old runs, automatically).
Without `LANES`, `SHARD`, `ONLY_CHANGED` or `FULL`, the recorder records only
the lanes whose source closure (`tools/lane_select.py`, the column's backend)
changed since the newest good evidence of the column's own device class. It
reads that evidence from the admitted table's rows, every admissible record
under `bench/results/identity_break/` (including `retained/`), the output
directory and `MOJOLEARN_IDENTITY_REUSE_RECORDS=dir1:dir2`. Every other lane is
reused, not re-run. It prints `REUSED n / RECORD m` and writes the per-lane
decision to `<outdir>/<label>.reuse.json`. When no lane is owed, it prints
`NOTHING-CHANGED` and exits 0. A lane whose newest result is not good and
whose closure has not changed is listed as `KNOWN-BAD`: rerunning unchanged code
cannot fix it. `FULL=1` is the only way to re-record unchanged lanes.
`ONLY_CHANGED=table|<sha>` keeps its older meaning, measured from the table's
oldest row of any class or from one commit.
`admit_identity_columns.sh` refuses any record `admit()` refuses or records of
incompatible source commits. Records at several commits are compatible when the
code is equal or when every lane of an older record is superseded by a newer
record of its class or has an unchanged closure (`identity_columns.py
reuse-check`). This is how reused older records are admitted beside new
records of the changed lanes. It retains byte-identical incoming columns under
`bench/results/identity_break/` (reusing existing copies), regenerates the table from
repository columns for the selected lanes, reports which routine reference parts still rest on an older
commit (`reference-report.json`), and runs `verify --tamper-test` and
`verify --coverage` against the new table on the host column. `--check-only`
does the same on a scratch table and changes nothing.
The recorder retains columns in the repository automatically; admission also
imports missing returned columns. Commit the raw records and updated table
together after the checks pass. Admission receipts live under
`bench/results/reference_admissions/<date>-<tag>/`, outside the raw-input tree.
No prerequisite record commit is required. Check-only imports use temporary
repository copies that are removed on exit; the shipped table stays unchanged.

Four columns decide every admitted cell: Apple, NVIDIA, AMD and the cpu
(host) column must all carry the same hash. Agreeing columns already in the
table count, so a record of one vendor does not force the others to be taken
again. A cpu value that differs from the GPU reference, or a missing cpu
column, refuses the admission and the table stays as it was. The cpu column
may be N/A only where the harness declares it: a lane declared
`_one_sided(lane, missing="cpu")` or matched by `RECORD_EXCLUDED_PREFIXES` in
`tools/identity_break.py` and its fragments, and the `model` part of a lane whose cpu column
loads the GPU column's saved model (`n/a:gpu-saved-file`).

## The pinned k-means card

`verify` with a card flag (below) runs one pinned k-means fixture, captures its
ordered identity-trace card, and compares it with a reference card shipped
in the installation.

```sh
MOJOLEARN_NUMERIC_MODE=identical python -m mojolearn verify
```

Bare `verify` runs the classic profile on the base fixture regardless of whether a card
is installed. A request that names the legacy card path (`--all-stages`, `--keep`, `--reference-name`, `--emit-reference`,
`--confirm-reference`) still exits 5 when no card is installed.

Use `--json` for automation, `--all-stages` to list every divergent stage,
and `--keep` to retain a matching generated card. `python -m mojolearn env`
shows which binaries and mode the process selected without running the GPU.

| Exit | Meaning |
|---|---|
| 0 | `VERIFIED`: this build reproduced the selected reference card. |
| 1 | `MISMATCH`: the run completed and at least one recorded stage differs. |
| 2 | Invalid command usage. |
| 3 | Refused because the loaded FAST build makes no identity claim. |
| 4 | Could not run or judge: for example no GPU, missing binary, failed fit, or missing comparator. |
| 5 | No usable reference card is installed. |

A green card result proves only that this build and device reproduced this
reference fixture at its recorded checkpoints. Cross-vendor certification
additionally requires completed hardware legs and provenance; see
[the support matrix](../SUPPORT_MATRIX.md).

The fixture uses exactly representable FP32 inputs and exercises the pinned
k-means accumulation path. Check its input hashes without a GPU:

```sh
python -m mojolearn check-fixture
```

The repository uses `tools/identity_trace_diff.py` as its one card comparator.
It aligns stage tags before comparing dtype, element count, and raw-bit hash,
so structural and numerical divergences remain distinguishable.

### Maintainer card workflow

Never replace a reference card from one machine alone.

On the producing device:

```sh
MOJOLEARN_NUMERIC_MODE=identical python -m mojolearn verify \
  --emit-reference /tmp/producer.card
```

On a second vendor, from the same source state:

```sh
MOJOLEARN_NUMERIC_MODE=identical python -m mojolearn verify \
  --emit-reference /tmp/confirmer.card \
  --confirm-reference /tmp/producer.card
```

After transferring both cards to one checkout:

```sh
python -m mojolearn install-reference producer.card confirmer.card
```

The installer refuses missing provenance, source/profile disagreement,
placeholder fields, and divergent cards. Reference changes require the same
sabotage-sensitive review as any other numerical contract change.

For portable external-implementation artifacts, use
[conformance bundles](CONFORMANCE.md).

### Recording references for the optional batch checks

Maintainers can include the extra recorded parts with
`verify --all --batch-checks --emit-reference candidate-table.json`, using
the existing record-selection arguments. The source columns must actually
carry `batchgrad`, `batchscale`, `ragged` and `rlpair` results. The builder
uses the same admission, fixture, revision and conflict rules as the five
standard parts; missing observations remain missing. Generating a table is
not final-wheel qualification or permission to publish it.

### Historical evidence and verification inputs

The 0.8.7 candidate's `verify --coverage --json` includes source paths and
SHA-256 digests for historical backend records, build versus harness negative
controls, and matched one-device/multiple-device records. It retains all 246
appendix entries. These are recorded observations on named fixtures and parts,
not qualification of the installed wheel. Missing evidence stays visible.
A parallel lane is not a multi-GPU pass merely because it exists or ran on
one device. The report names requested device indices; it does not independently
attest physical device use.

New execution reports include `verification_contract`: input and held-out
fingerprints, the harness digest, and the actual batch/decode protocols.
`verify --compare A.json B.json` refuses missing or differing contracts with
`INCOMPARABLE` (exit 4), even when output hashes happen to match. Older reports
without these fields must be regenerated before this comparison can pass.

The CPU verifier bundles the 18 GPU-trained CTR fixtures used by
`gbdt-categorical-ctr-tables` and `gbdt-tensor-ctr-tables`. Both builders validate
their SHA-256 digests. CPU replay finds and validates them automatically; an
external model directory is no longer needed. These lanes test CPU inference
of GPU-trained models, not CPU training of CTR tables. Both lanes are in the
default CPU set.

### Admitting one verified group without rewriting other references

The release update sequence is: rerun the changed or invalidated lanes, retain
their original columns in MojoLearn, admit that selected group, commit the records,
updated table and any changed model fixtures together, then build the wheel from that commit.
Unchanged valid references remain in the table. A normal `verify` execution
compares with its existing references; it does not teach the table its own answers.
Collection alone does not update the table, and an already published wheel
keeps its bundled snapshot until a new wheel is built and released.

The guarded update command is:

```sh
bash tools/admit_identity_columns.sh --lanes lane-a,lane-b /path/to/returned-columns
```

This retains or reuses the returned files inside MojoLearn, checks
the candidate and replaces only the selected lanes after admission succeeds.
Missing or conflicting required witnesses leave the existing table unchanged.
Commit/push the records, resulting table and receipts together before building
the release wheel. The recorded source revision still names the code actually
tested; committing its evidence does not require rerunning unchanged code.

To generate a scoped candidate while preserving every other lane, combine
`--lanes`, `--reference-table` (the base) and `--emit-reference` (the output):

```sh
python -m mojolearn verify --all --lanes lane-a,lane-b \
  --reference-table python/mojolearn/verify_reference/table.json \
  --emit-reference /tmp/candidate-table.json
```

This requires strict generated evidence for every fixture and core part, refuses
conflicts, and refuses to drop an existing part. Unselected cells and record
indices remain unchanged. Coverage reports the admission policy per updated
lane; the whole table keeps its prior policy because adding a few strict lanes
does not qualify legacy references. Replay the candidate from installed wheels
and review native controls before promoting a lane's default availability.


## Broader execution before qualification

`python -m mojolearn verify --include-pending --batch-checks --json` also
executes declared CPU routes whose references are not yet qualified, including
CPU-supported parallel drivers. Pending lanes remain INCOMPLETE; stale
reference bytes are never compared to changed fixtures. Actual hashes and
local invariance outcomes are retained as OWED when no usable reference
exists. A local mismatch still reads DIVERGENT and a missing operation still
reads REFUSED. Use `--lanes`, `--fixtures base` and `--repeats 2` to bound a
particular run. This option does not promote references or certify a release.

CPU parallel execution exercises logical shard splitting, original native
operations and ordered result assembly. It does not simulate or qualify GPU
communication. Coverage names CPU-supported drivers and drivers that still
require GPUs; a broad full request retains the missing drivers as scope gaps.

`python -m mojolearn verify --models-only --json` executes the four bundled
GPU-trained saved models without training: HostForest, HostGBDT, OLS and PCA.
It checks serialized model bytes and batch invariance of loaded-model outputs
against independent reference-table entries. The default, `--classic` and `--all` runs also
includes these probes unless `--no-models` is specified. The two HostForest /
HostGBDT appendix entries now name this installed command and asset availability
in `--coverage`. These representative models do not replace all configurations
in the separate host gates. `--models-only` does not run the training-based
self-test; run `verify --tamper-test` separately.

Normal lane verification checks repeated training outputs, held-out inference,
save/reload, row-batch invariance and step-versus-full decoding where declared.
`--classic`, `--neural` and `--all` include gradient accumulation, batch-size, ragged sequence and
sampler/replay properties; quick and selected-lane runs add them with
`--batch-checks`. Non-applicable properties retain their named reason;
a missing reference is OWED, never a successful check. `--cross-check` compares
GPU inference with CPU saved-model inference on the same machine. `--compare`
compares independently produced evidence documents. The ordinary verifier
self-test is not a substitute for the native fault controls. Everything `verify` ships runs
on one GPU.

## Repository provenance for reference generation (2026-10-28)

The table lives at `python/mojolearn/verify_reference/table.json` in Git and at
`mojolearn/verify_reference/table.json` inside the wheel. Installed verification
reads that packaged table; it does not fetch local evidence folders or GitHub.

The maintainer `verify --all --emit-reference` path requires a MojoLearn checkout
and regular files under `bench/results/identity_break/`. New records need not be
committed before generation: retain the records, generate the candidate, then
commit records and table together. Direct external and symlink record inputs
are refused. Generated citations include the exact input file's SHA-256.
Existing fixture/revision, vendor, partial-run
and sabotage admission rules are unchanged; evidence may still be reused when
those rules admit it. This adds no work to ordinary installed verification.

Wheel packaging requires verification inputs from the selected MojoLearn Git
commit. The macOS wheel builder, Linux core/combined packer and Python overlay
packer check the table, cards, portable and CTR models, training columns,
verification modules, harness copies and historical inventory. Missing, modified
or untracked payload inputs are refused. Exported macOS staging trees are checked
against the original repository and frozen commit. Overlays replace verification
resources from the source tree and discard stale resources inherited from their
base wheel. No evidence-folder path is read to obtain the packaged references.

`python3 tools/verification_repository.py --commit HEAD --payload-only` runs
this payload check independently. Without `--payload-only`, it additionally
audits the table's historical raw-record citations. That deeper retention audit
is separate: citations are metadata, not packaging inputs. Passing either check
does not establish numerical correctness or release qualification. Native
libraries and vendor runtimes are separately built or retained artifacts with
their own build proofs.

A table citation whose raw record is not in the repository is reported by the
retention audit. Do not reconstruct raw records from the table, delete their
cells, or substitute a new run as though it were the original. The wheel
compares against exactly the values recorded in the table, without reading the
original records, contacting storage, or adding checks to normal verification
runs.
