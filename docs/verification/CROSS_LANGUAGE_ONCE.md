# The cross-language identity test (one time, on request)

**THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).**
**ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.**
**It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository**
**(docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.**
**Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)**

The paper's row "Bitwise identical results across programming languages and GPU and CPU vendors". The same cases
are run from the installed package of every one of the ten languages (C, C++, Go, Rust, Julia, Python, R, MATLAB,
Lean, Mojo) on every device column (the CPU, an NVIDIA GPU, an AMD GPU, and Apple's GPU on the orchestrator's Mac).
Each language prints, for every case, the core's digest of each answer; the test passes when every digest of a case
is the same in all ten languages and on all four devices, in `identical` mode.

## What runs

| Part | Where | What |
|---|---|---|
| The cases | `tools/ops/cross_language_cases.txt` | one line per case with its reason; every member family is a case's or named with why it has none |
| The cases made plain | `tools/ops/adapter_templates/cross_language.py` | every value, array and shape decided once for every language, from the schema's conformance entries and the manifest; the C runner's template |
| The ten runners | `<language>/cross_language/` (generated) | each language's template's `cross_language_<lang>` writes it: `src/capi/tests/cross_language/cross_language.c`, `cpp/cross_language/cross_language.cpp`, `go/cross_language/main.go`, `rust/cross_language/main.rs`, `julia/cross_language/cross_language.jl`, `python_capi/cross_language/cross_language.py`, `r/cross_language/cross_language.R`, `matlab/cross_language/cross_language.m`, `lean/cross_language/Main.lean`, `src/mojo_api/cross_language/cross_language.mojo` |
| The install | `tools/ops/install_checks.sh` with `INSTALL_PROGRAM=cross_language` | the release's install of every language, as a user installs it, then that language's runner instead of its install check (a C unit for C) |
| One machine's part | `tools/ops/cross_language_once_job.sh` | its columns one after another: the install and runners, the toolchains, the machine, the column's file |
| The verdict and the record | `tools/ops/cross_language_verdict.py` | `collect`, `verdict` (the rules below), `record` (a passing real run only) |
| The command | `tools/ops/cross_language_once.sh` | `plan`, `rehearse`, `prepare`, `run`, `apple`, `record` |
| Its tests | `tools/tests/test_cross_language_once.py` | the rules, the refusals, the notice, that nothing automatic runs it (`tools/tests/once_tests.py`, shared with the joint AMD + NVIDIA test) |

### The cases

Estimators of every kind of answer: K-means, a random forest, gradient boosting, a decision tree, extra trees, DART, an
isolation forest, a neural network trained end to end (MLPClassifier: gradients, adam, seeded minibatches), a
variational autoencoder (SCVI), linear, robust, greedy and quasi-Newton regressions, kernel ridge, a Gaussian process,
a kernel feature map, naive Bayes, a Gaussian mixture, mini-batch K-means, a kernel density, PCA, factor analysis,
kernel PCA, UMAP, scaling, PLS, ComBat, an SGD classifier (as its verify lane makes it: the SGD family's schema
entries are warm-start chains of calls), a shrunk covariance, a Cholesky factorization, PageRank,
and MODEL IMPORT (an XGBoost model's JSON text, a LightGBM model's text and a CatBoost model's JSON, each imported
and predicted; the last two as their verify lanes make them, `ImportedTreeModel@<lane>`). Functions: the language model's step as its
layers (token embedding, RMS normalization, the linear head), layer normalization, a graph convolution, a spectral
convolution, a running sum, hierarchical linkage, a matrix inverse, float64 integration, a time-stepped heat equation
and seeded Monte Carlo paths. Each estimator is made with its schema conformance entry's values and fitted on that
entry's small fixture (X float32; y the fixture's labels as int32 handed as given, or its float32 targets; every
fixture value exact in float32, so every language's float32 of it is the same bits); a rank-3 X (SPoC's epochs x
channels x times) is the fixture as rows x 1 x cols, handed as each language's own rank-3 array (MATLAB drops a
trailing axis of one, so the inner axis is the one of size one). Each function is called with its first succeeding
conformance case that is plain, every value (a required one too) passed by its name in the language's generated form;
the seeded Monte Carlo case draws from the core's random stream (sigma 0.5). The families with no case, and why, are
the case file's `family` lines. States a function returns: the h5ad round trip, and the three ONNX models every
language's package holds (the native archive's `models/`), each imported by its file name (`import_model`), its program
run once on its list of inputs and one output digested: MNIST-12, MobileNet V3 Small (one 1 x 3 x 224 x 224 input) and
BERT-Tiny, a Hugging Face checkpoint exported to ONNX (token ids and an attention mask in, two outputs, the pooled one
digested). These are the neural network imports the paper's "Portable inference across vendors" names.

### What each language prints

```
INSTALL_CHECK report <runtime_report's JSON: the library's version, vendor and schema hash>
XLANG	<case>	state	<the core's fitted digest>
XLANG	<case>	<part>	<the digest>	<dtype>	<rows>x<cols>[	held=<dtype>]
XLANG	<case>	<part>	REFUSED	<the error, one line>
XLANG	<case>	<part>	NOT_APPLICABLE	<why>
XLANG_END	<the number of cases run>
```

`NOT_APPLICABLE` is printed only for a case the case list declares that language omits (a `<case> not_applicable
<language> - <why>` line): the CPU DLPack element, `cumulative_trapezoid_dlpack`, is such a case for MATLAB (no DLPack
owner) only; Python lends its NumPy arrays with `mojolearn.dlpack_lend`. That element is the `cumulative_trapezoid`
call with both arrays lent by the core as CPU DLPack tensors (each language's lend) and given in the direct form; its
answer must be the host arrays' answer.

A part is `state` (the core's fitted digest, `mojolearn_member_digest`, of the model the language built: it proves the
language handed the core the same values, X and y) or the method or output name: the core's public function `digest`
of the answer AS THE LANGUAGE RECEIVED AND HOLDS IT, handed back from the language's own array, so ten languages agree
only when each received the same bytes. Every language hands `digest` each answer as a rank-2 rows x cols array (a
vector n x 1): the one form every language can hold (MATLAB has no rank-1 array; its runner calls digest's array
branch itself, since `mojolearn.digest` hands a 1 x 1 numeric value to the core as a number). Only the shape words are set: a
column-major matrix (R, Julia, MATLAB) goes with its layout word or strides and the core reads the same logical
row-major elements. The line also names the dtype word and rows x cols of that array, read in the language. R cannot
hold float32 and hands a float32 answer as `as_float32` of its doubles, and the Mojo API holds a function's outputs as
float64: those lines say `held=F64` (an exact retype). Every other language hands the core's own dtype, so a retype
never hides an answer of the wrong dtype. The adapters compute nothing; the digest is one core call per answer.

## The verdict

`tools/ops/cross_language_verdict.py verdict`, every finding named:

1. every column the run claims is there, and no other;
1b. every column's programs were the commit's (each machine writes the commit it ran), and the Linux columns ran the
   same packages;
2. every one of the ten languages is there in every column, its runner exited 0 and ran every case; a language that
   could not run makes the record INCOMPLETE, naming the language, the column and why, and it is not written;
3. every language of a column ran on that column's library (its vendor word: cpu, cuda, hip, metal), and the whole run
   on one library release (version and schema hash);
4. every case is there in every language and column with the same parts, none refused (a case the generator could
   not make plain, its `CROSS_LANGUAGE GAP` note, prints nothing and fails here), and among the parts the method or
   attribute the case list names; a list of no case fails;
5. every digest of a case and part is the same in every language and column;
5b. every answer names the dtype and rows x cols the language handed to `digest`, the same in every language and
   column (a language that saw another dtype or shape fails, named; so does an answer of no elements);
5c. every `NOT_APPLICABLE` line is listed in the record and never counts as agreement; a language that prints one for a
   case the case list does not declare it omits fails, named, and so does a case no language answers;
5d. a case of kind `dlpack` answers its target case's digests, part by part;
6. the record names the commit, the date, the case list's sha256, and per language and column its toolchain version,
   what ran it (`ran_as`: the MATLAB row run by GNU Octave, where no MATLAB licence is on the machine, is recorded as
   GNU Octave, never as MATLAB), the library version, the machine (GPU model, driver, OS, CPU), every digest and what
   each language saw of each answer;
7. the comparison rows (`comparison`): one row per language, column and case group (`estimator`, `function`,
   `attribute`, `state`, `dlpack`) with how many answers were compared with the C program's on the CPU column and how
   many were equal, different, refused, not applicable or without a counterpart. The C program on the CPU column is
   the reference and is never compared with itself. A language that did not run has its rows too, `not exercised` with
   why. An exercised row that compared nothing, or holds a different or unmatched answer, fails.

PASS: no finding and every language ran on every column. INCOMPLETE: no finding, and a language could not run on a
column (named, with why): never written. FAIL: any finding. `--tamper` moves one digest by one hex digit: the verdict
must then FAIL, and the command stops if it does not.

## The record

`docs/verification/cross-language-identity.json`: the verdict of the real run, unchanged, written only when it
passes (`format` `mojolearn-cross-language-identity/1`, `form` `cross-language`, `status` `PASS`, `commit`, `date`,
`cases_sha256`, `cases`, `digests`: the one digest of every case and part, `answers`: the one dtype and rows x cols of
every answer, `ran_as`: what ran each language, and `columns`: per column its machine and per language its toolchain,
`ran_as`, library version, schema hash, vendor, digests and `forms`; `comparison`: the rows of rule 7;
`columns_not_claimed`: a device column the run left out, Apple's for one). `record` refuses a verdict that is not PASS, is
a rehearsal or tampered, is of another commit or case list, has no date, or lacks the CPU, NVIDIA or AMD column; it
judges the verdict's own columns again and refuses a document that does not state what they give. `docs/verification/` is tracked and in
the release archive: it is neither git-ignored nor export-ignored (`.gitignore` ignores `/verification/**` at the root
only; `.gitattributes` export-ignores `bench/results` and `verification/records`, not `docs/`), so the release archive,
and so Zenodo, holds the record.

## How to run it

It runs only when Andrew asks for it. The commit's packages must exist first: the release build's Linux packages
(`tools/ops/capi_release_build_job.sh` with the native archives, `CAPI_NATIVE=1`, published as a GitHub release of a
candidate, whose download base `run --url` takes) and the Apple build's `dist/macos` and `native/macos` (the laptop's).
The runners are generated files: `python3 tools/ops/gen_adapters.py` writes them; a case it cannot make plain is a
`CROSS_LANGUAGE GAP` note (never a failure of the generator, whose `--check` the merge check runs: this test never
holds a merge), left out of the runners and failed by the verdict: read the notes before the rehearsal.

1. The rehearsal, on one machine, before anything is rented (the laptop: its Apple column; a Linux box: its CPU
   column), every language that machine has:

   ```
   tools/ops/cross_language_once.sh rehearse --dist <dist> --native <native>
   ```

   It ends 0 when all ten ran and agree, 3 when every language that ran agrees and the verdict names the ones that
   could not run there and why; the tampered verdict must FAIL either way.
2. The machines: the orchestrator brings up the NVIDIA pod (`MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up`)
   and the AMD droplet (`tools/do_amd_steward.sh up`); this command rents nothing.
3. `tools/ops/cross_language_once.sh prepare <commit> <a clean checkout of it>`
4. `tools/ops/cross_language_once.sh run <commit> --url <the GitHub release download base of its packages>`: the
   pod's job runs the CPU and NVIDIA columns, the droplet's the AMD column, at the same time.
5. `tools/ops/cross_language_once.sh apple <commit> --dist <dist/macos> --native <native/macos>` on the Mac.
6. `tools/ops/cross_language_once.sh record <commit> --nv-tag <the pod job's tag> --amd-tag <xl-<commit>'s tag>
   --apple ~/mojolearn-evidence/cross-language/<commit>/apple`, then commit the record.

### Which library each language runs on

On a GPU column every language installs and chooses as a user of that machine does: the GPU's archive beside the core
one (R: `install_mojolearn(gpu = "nvidia")` or `"amd"`; Lean, Go, Rust, C, C++, MATLAB and Mojo: the archives unpacked
into one directory; Python and Julia: their packages bring the GPU's files), no library named. The CPU column runs on
the NVIDIA machine with its GPU hidden (`CUDA_VISIBLE_DEVICES=-1`), as on a machine that has none; a machine with an AMD
GPU and a Mac cannot hide theirs, and the job refuses the CPU column there. The NVIDIA pod's tree is a patch over
another commit: the job moves its `HEAD` to the commit under test and refuses a tree that differs from it, because the
Go, Rust and Lean packages are taken from `HEAD`.

### What each language needs on a box

The install checks' own setup (`tools/ops/adapter_toolchains.sh`, kept in `AT_TOOLCHAINS`, the one the box tiers'
adapter suites use): C and C++ need `cc`, `c++` and CMake (apt); Go and Julia are downloaded at their pinned versions
on Linux; Rust through rustup (the install check packs the crates with cargo 1.90); Lean through elan, at
`lean/lean-toolchain`'s version; R from apt (`r-base`, with `R CMD check`); MATLAB runs where `matlab` is on the PATH
with its licence (a MATLAB licence on the box is needed for a MATLAB row: without it the row runs under GNU Octave
from apt, its toolchain line says so and the record names that row GNU Octave, never MATLAB); Mojo is the checkout's
pixi environment; Python is the box's `python3`
(3.10 or later) with numpy from PyPI. A language whose toolchain is missing is a row that says so, and the record is
then incomplete, never passing.
