# Mojolearn for Lean 4

Mojolearn's estimators, functions and constants from Lean 4, over the same compiled core every other Mojolearn
language uses (`libmojolearn_core`). In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

The package is a thin layer: it loads the core library, lays your arguments out, calls the core and hands back what the
core answers. Defaults, checks, error messages, labels and saved files are the core's, so a Lean program gets the same
answers, refusals and model files as Python, R, Julia or C.

## Install

You need Lean 4 (Lake) **v4.29.1** (pinned in `lean-toolchain`; it is the version this package is built and tested
with), a C compiler, and a built Mojolearn C library (`libmojolearn_core`, see `src/capi/README.md`). The package uses
`Int64` and `FloatArray` as plain machine values across the foreign-function boundary, `@[extern]` functions with
borrowed (`@&`) arguments, and Lake's custom `target` with `moreLinkObjs` (the replacement of the deprecated
`extern_lib`); we believe it builds from v4.25 on, but only v4.29.1 is tested.

Add it to your Lake package from a Mojolearn checkout:

```lean
require mojolearn from "<checkout>/lean"
```

Then `lake build`. Nothing links against the core at
build time: the library is opened when your program first calls Mojolearn, from these environment variables:

| variable | meaning |
|---|---|
| `MOJOLEARN_LIB_DIR` | the directory holding `libmojolearn_core` |
| `MOJOLEARN_RUNTIME_LIB_DIR` | the directory of the Mojo runtime libraries (`libKGENCompilerRTShared`, `libAsyncRTMojoBindings`) |
| `MOJOLEARN_LIB_NAME` | another column or mode: `mojolearn_core_<target>_identical` or `_fast` (default `mojolearn_core`, the CPU) |

The library is checked when it loads: its C interface version and its schema must be the ones the package was built
for, or every call answers an error saying so. Call `Mojolearn.load` first to load it at once and also check it against
the generated files' schema.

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

| Python | Lean |
|---|---|
| class `Ridge` | structure `Mojolearn.Ridge`, made with `Ridge.new` |
| parameter `fit_intercept=False` | field `fitIntercept := false` of `Ridge.Params` |
| method `predict_proba(X)` | `model.predictProba X` |
| attribute `n_features_in_` | `model.nFeaturesIn_` |
| function `mojolearn.metrics.r2_score` | `Mojolearn.Metrics.r2Score` |
| module `models.config` | namespace `Mojolearn.Models.Config` |
| constant `mojolearn.astro.GM_EARTH` | `Mojolearn.Astro.GM_EARTH` |

Names take Lean's lowerCamelCase (leading and trailing underscores kept); types and namespaces UpperCamelCase;
constants keep their Python names. A Lean keyword is written in guillemets (`«from»`). A module whose namespace would
meet another name takes the suffix `Module` (`mojolearn.runtime` is `Mojolearn.RuntimeModule`). The few names Lean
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
- A function's `out=` is not an argument: a Lean array is a value, so the function returns its output.
- `Mojolearn.digest v` takes any value (`Value.record "Class" fields` for an object) and answers its digest.
- Where Python answers a tuple, a list, a dict or a sparse matrix, Lean answers `Value.tuple` / `Value.list` (items in
  their Python types: `fit_loop_` is `(.int epochs, .float ms)`), a `Value.fields` by key (a dict of models such as
  `fitters_` keyed by `causes_`: each key as text, `"1"`), or a sparse `NDArray.csr`; a function output Python cuts into
  a list of arrays is a `Value.list` of them.
- `ParameterGrid` / `ParameterSampler`: `x.get i` and `x.items` answer each candidate as its values, a `Value.fields`
  of parameter name to value (Python's `ParameterGrid[i]` dict; a model in the grid is the `Value.estimator` you gave).
- Explicit cross-validation folds are `Value.ofFolds #[(train, test), ...]` (row indices from 0), passed as `cv`.
- A function argument Python also takes as a record (`read_smiles`' result) has a `<name>Parts` argument: the record's
  arrays by name.
- A Mamba or Transformer state's float32 pieces (`h`, `conv_window`) are copied once into an array the model keeps and
  the core updates in place (a Lean value may be shared, so yours is never written); read them back as attributes.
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
- A model is freed when its Lean value is dropped. Models may be used from several tasks; one model is used by one task
  at a time.
- `Mojolearn.Estimator.make "Ridge" #[("alpha", 0.5)]` and `model.call "predict" X` reach any estimator by name.

## Verify

`Mojolearn.verify` runs the core's own verification of this library's bits and answers one row per lane (`matched` is
a pass); `Mojolearn.verify (tamper := true)` shows that it can fail; `Mojolearn.verify (test := some "KMeans")` runs
one verify test by name (an estimator's class name or a function's path); `Mojolearn.verifyCoverage` lists what it
covers.

## Tests

The adapter's test is its forms test over a stub library (what it sends to and reads from the core, no estimator
math), from the repository's top directory:

```
bash tools/ops/adapter_forms.sh lean
```

## Citing

<!-- generated citation (tools/ops/gen_adapters.py --lang citation, from capi/citation.json; do not edit) -->
Homepage: <https://mojolearn.org>. To cite Mojolearn, cite the paper: Andrew Hendel, *Bitwise-Identical Machine Learning Across GPUs and CPUs*, 2026, [doi:10.5281/zenodo.23829034](https://doi.org/10.5281/zenodo.23829034). `CITATION.cff` at the top of the repository has the same in machine-readable form.
<!-- end generated citation -->
