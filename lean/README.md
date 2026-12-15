# Mojolearn for Lean 4

Mojolearn's estimators, functions and constants from Lean 4, over the same compiled core every other Mojolearn
language uses (`libmojolearn_core`). In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

This package is an interface for calling Mojolearn from Lean 4. It is not a formal verification of Mojolearn: nothing
about Mojolearn's numerical results is proved by calling it from Lean 4.

The package is a thin layer: it loads the core library, lays your arguments out, calls the core and hands back what the
core answers. Defaults, checks, error messages, labels and saved files are the core's, so a Lean 4 program gets the
same answers, refusals and model files as Python, R, Julia or C.

## Install

You need Lean 4 **v4.29.1**, the version this package is built and tested with (its `lean-toolchain`; set your
project's `lean-toolchain` to `leanprover/lean4:v4.29.1`), a C compiler (`cc`), and the Mojolearn library, which is
installed apart from the package.

### 1. The Mojolearn library

One of:

| how | command |
|---|---|
| Homebrew | `brew install mojolearn/tap/mojolearn` |
| the release's native archive in `/opt/mojolearn` | `sudo mkdir -p /opt/mojolearn && sudo tar -xzf mojolearn-<version>-<platform>.tar.gz -C /opt/mojolearn --strip-components=1` |
| the same archive in a directory of your own (no root) | unpack it anywhere and set `MOJOLEARN_LIB_DIR=<that directory>/lib` when you build |

The archives are files of each GitHub release (<https://github.com/mojolearn/mojolearn/releases>). They are built for
macOS on Apple silicon (the CPU library and the Metal GPU library) and Linux on x86-64 (the CPU library; the NVIDIA and
AMD GPU libraries are the `mojolearn-nvidia-...` and `mojolearn-amd-...` archives, unpacked over the core archive into
the same directory). Other platforms (Windows, Linux on Arm, Intel macOS) have no Mojolearn library.

### 2. The package

In your `lakefile.lean`:

```lean
require mojolearn from git "https://github.com/mojolearn/mojolearn" @ "v<version>" / "lean"
```

or in a `lakefile.toml`:

```toml
[[require]]
name = "mojolearn"
git = "https://github.com/mojolearn/mojolearn"
rev = "v<version>"
subDir = "lean"
```

`<version>` is the Mojolearn release (the library's version: the package checks that the two agree when the library
loads). The package is the `lean` directory of the Mojolearn repository. Lake checks out that one release of the
repository, about 540 MB on disk (less over the network), not its history.

On Linux, add to your own package (Lake gives a program its own package's link arguments, not a dependency's):

```lean
package «my-package» where
  moreLinkArgs := #["-ldl", "-lpthread"]
```

Then `lake update mojolearn` and `lake build`.

### Where the library is found

When your program is built, the package looks for the library in this order and compiles the directory it found into
the program: `MOJOLEARN_LIB_DIR`; the Homebrew formula (`$HOMEBREW_PREFIX/opt/mojolearn/lib`, else
`/opt/homebrew/opt/mojolearn/lib` on macOS and `/home/linuxbrew/.linuxbrew/opt/mojolearn/lib` on Linux);
`/opt/mojolearn/lib`. When none holds the library the build stops and says how to install it. The program then runs
with no variable and no library path; nothing is downloaded at build time. Building the Lean 4 modules alone (`lake build`
of the package itself) needs no library.

The library is opened when your program first calls Mojolearn. These variables, all optional, change what is opened
when the program runs:

| variable | meaning |
|---|---|
| `MOJOLEARN_LIB_DIR` | another directory holding `libmojolearn_core` (it comes before the directory found at build time) |
| `MOJOLEARN_RUNTIME_LIB_DIR` | the directory of the Mojo runtime libraries (`libKGENCompilerRTShared`, `libAsyncRTMojoBindings`) when they are not beside the library |
| `MOJOLEARN_LIB_NAME` | another column or mode: `mojolearn_core_<target>_identical` or `_fast` |

With no `MOJOLEARN_LIB_NAME`, the `identical` GPU library whose device is present is opened when it is installed, else
the CPU library. The choice is made each time the program starts, on the machine it runs on (by `libmojolearn_select`
beside the libraries), not when it is built: for a GPU on Linux, unpack the release's NVIDIA archive
(`mojolearn-nvidia-<version>-<platform>.tar.gz`) or AMD archive into the same directory as the core one, with the same
`--strip-components=1`, and nothing else is set; on a Mac the archive and the formula hold the Metal libraries. The library is checked when it loads: its C interface version and its schema must be the ones the
package was built for, or every call answers an error saying so. Call `Mojolearn.load` first to load it at once and
also check it against the generated files' schema.

## Example

```lean
import Mojolearn
open Mojolearn

def main : IO Unit := do
  let X := NDArray.ofFloatArray ⟨#[1, 2, 3, 4, 5, 6, 7, 8]⟩ #[4, 2]
  let y := NDArray.vector #[1.0, 2.0, 3.0, 4.0]
  let model ← Ridge.new { alpha := 0.5, solver := "eig" }
  model.fit X y
  IO.println (← model.predict X)
  IO.println (← model.coef_)
```

## Naming

| Python | Lean 4 |
|---|---|
| class `Ridge` | structure `Mojolearn.Ridge`, made with `Ridge.new` |
| parameter `fit_intercept=False` | field `fitIntercept := false` of `Ridge.Params` |
| method `predict_proba(X)` | `model.predictProba X` |
| attribute `n_features_in_` | `model.nFeaturesIn_` |
| function `mojolearn.metrics.r2_score` | `Mojolearn.Metrics.r2Score` |
| module `models.config` | namespace `Mojolearn.Models.Config` |
| constant `mojolearn.astro.GM_EARTH` | `Mojolearn.Astro.GM_EARTH` |

Names take Lean 4's lowerCamelCase (leading and trailing underscores kept); types and namespaces UpperCamelCase;
constants keep their Python names. A Lean 4 keyword is written in guillemets (`«from»`). A module whose namespace would
meet another name takes the suffix `Module` (`mojolearn.runtime` is `Mojolearn.RuntimeModule`). The few names Lean 4
cannot give are listed, with the reason, at the top of `Mojolearn/Generated.lean`.

## Values and arrays

- A parameter you leave out (`.unset`) takes the default its documentation shows. Literals coerce: `0.5`, `3`,
  `"eig"`, `true`; `.none` is Python's None. Any keyword can also be passed by its Python name in `kwargs`:
  `Ridge.new (kwargs := #[("alpha", 0.5)])`.
- An `NDArray` is a dense, row-major array: a `ByteArray` of little-endian elements with a `DType` and a shape, or a
  `FloatArray` for float64 (`NDArray.ofFloatArray`, `NDArray.vector`, `NDArray.ofRows`). The core reads it in place
  and converts any dtype it does not take as given once. Outputs come back in the core's dtype (a float32 prediction
  is a float32 `NDArray`); read elements with `getFloat` / `getInt`, or the raw bytes with `bytes`.
- Text class labels are an `NDArray.ofStrings` array; the classes and predictions come back as texts.
- Cluster numbers and indices are the core's, 0-based, as in every Mojolearn language.
- Methods answer a `Value`: an array, a number, texts, a model, or `Value.fields` for several named outputs
  (`toNDArray`, `toFloat`, `field?`).
- A sparse matrix is an `NDArray` too: `NDArray.csr rows cols data indices indptr` (and `.csc`, `.coo`), its parts
  int32 / int64 index arrays read in place. Pass it wherever an array goes; a method that takes dense X only has the
  core make it dense.
- A `Table` is an X too (and a `GradientBoosting` fit's `eval_set` X): `{ rows := n, columns := #[.numbers a,
  .texts #[some "red", none, ...], .codes codes #["a", "b"]] }`, its columns in feature order. Numbers and codes are
  `NDArray`s read in place; texts (`none` missing) are laid out once for the call; codes count from 0 with a negative
  code missing (`.codes c cats (oneBased := true)`: from 1, 0 missing). Pass it where X goes (it converts to an
  `NDArray`). Text and categorical columns are read only by `GradientBoosting` (its `cat_features`); any other estimator
  refuses them with an error. The table is borrowed for the call; the library copies what a fitted model keeps.
- A nested value (a param grid, a list of dicts) is a `Value.list` / `Value.map`; an array inside one given to a
  constructor goes to the core with it.
- A function's `out=` is not an argument: a Lean 4 array is a value, so the function returns its output.
- `Mojolearn.digest v` takes any value (`Value.record "Class" fields` for an object) and answers its digest.
- Where Python answers a tuple, a list, a dict or a sparse matrix, Lean 4 answers `Value.tuple` / `Value.list` (items in
  their Python types: `fit_loop_` is `(.int epochs, .float ms)`), a `Value.fields` by key (a dict of models such as
  `fitters_` keyed by `causes_`: each key as text, `"1"`), or a sparse `NDArray.csr`; a function output Python cuts into
  a list of arrays is a `Value.list` of them.
- `ParameterGrid` / `ParameterSampler`: `x.get i` and `x.items` answer each candidate as its values, a `Value.fields`
  of parameter name to value (Python's `ParameterGrid[i]` dict; a model in the grid is the `Value.estimator` you gave).
- Explicit cross-validation folds are `Value.ofFolds #[(train, test), ...]` (row indices from 0), passed as `cv`.
- A function argument Python also takes as a record (`read_smiles`' result) has a `<name>Parts` argument: the record's
  arrays by name.
- A Mamba or Transformer state's float32 pieces (`h`, `conv_window`) are copied once into an array the model keeps and
  the core updates in place (a Lean 4 value may be shared, so yours is never written); read them back as attributes.
- A date-time parameter reads back as an `NDArray` of `datetimeNs`.

## Neural networks, sessions and tokenizers

Their methods take arrays by name (`model.step (grads := gs)`), lists of arrays as `Array NDArray`, and answer
tensors (`Value.tensor`: the session and the core's id, passed back to the session's other methods), models
(`Value.estimator`) or arrays. An optimizer keeps the parameter arrays it was made with (`SGD.new { params := ps }`;
`model.model.held` reads them) and the core updates them in place at each step: do not share them with other code
meanwhile. Byte-level models take their text as `NDArray.ofUTF8 "..."`, and a batch of texts as an `Array NDArray`.

## Named constructors and Python's protocols

- `BpeTokenizer.fromRanksFile { ... }` is Python's `BpeTokenizer.from_ranks_file(...)`: a static constructor with its
  own `FromRanksFileParams`.
- `len(x)` is `x.size`, `x[i]` is `x.get i`, `iter(x)` is `x.items`, `k in x` is `x.contains k`, `x(...)` is
  `x.call ...`; `for item in x do` works where Python's class has both `__len__` and `__getitem__`.
- A method's scalar argument (a forecaster's `steps`) is a named argument like any keyword.

## Models, files and errors

- `fit` returns when the model is fitted (a fit Python answers with a result object, `STL.fit`'s DecomposeResult,
  answers it: a `Value.fields` of its fields by name and `"@result_class"`); `setParams`, `getParam`, `getParams`,
  `clone` are scikit-learn's
  (`getParams` reads every value at once; a dict value is a `Value.fields` by key, a model you gave is that model).
- `saveState` / `Ridge.loadState`: the model's whole state as bytes (`Estimator.stateClass bytes` names the class they
  hold). `saveModel` / `Ridge.loadModel`: the model file format Python's `save` writes (write the bytes with
  `IO.FS.writeBinFile`).
- `digest` is the fitted digest, the same on every device in identical mode.
- A refusal is an `IO` error whose text is the core's, beginning with Python's exception class
  (`ValueError: ...`). Warnings are written to standard error as `mojolearn: UserWarning: ...` (with Python's class:
  `DataConversionWarning`, `DeprecationWarning`, ... ), including a fit's and a loaded model file's.
- A model is freed when its Lean 4 value is dropped. Models may be used from several tasks; one model is used by one task
  at a time.
- `Mojolearn.Estimator.make "Ridge" #[("alpha", 0.5)]` and `model.call "predict" X` reach any estimator by name.

## Verify

`Mojolearn.verify` runs the core's own verification of this library's bits and answers one row per lane (`matched` is
a pass); `Mojolearn.verify (tamper := true)` shows that it can fail; `Mojolearn.verify (test := some "KMeans")` runs
one verify test by name (an estimator's class name or a function's path); `Mojolearn.verifyCoverage` lists what it
covers.

## Tests

The adapter's test is its forms test over a stub library (what it sends to and reads from the core, no estimator
math). It is run in the Mojolearn repository (<https://github.com/mojolearn/mojolearn>), from its top directory:

```
bash tools/ops/adapter_forms.sh lean
```

## Citing

<!-- generated citation (tools/ops/gen_adapters.py --lang citation, from capi/citation.json; do not edit) -->
Homepage: <https://mojolearn.org>. To cite Mojolearn, cite the paper: Andrew Hendel, *Bitwise-Identical Machine Learning Across GPUs and CPUs*, 2026, [doi:10.5281/zenodo.23829034](https://doi.org/10.5281/zenodo.23829034). `CITATION.cff` at the top of the repository has the same in machine-readable form.
<!-- end generated citation -->
