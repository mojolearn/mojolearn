# Mojolearn for Lean 4

Mojolearn's estimators, functions and constants from Lean 4, over the same compiled core every other Mojolearn
language uses (`libmojolearn_core`). In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

The package is a thin layer: it loads the core library, lays your arguments out, calls the core and hands back what the
core answers. Defaults, checks, error messages, labels and saved files are the core's, so a Lean program gets the same
answers, refusals and model files as Python, R, Julia or C.

## Install

You need Lean 4 (Lake) **v4.16.0 or later** (the package pins `leanprover/lean4:v4.22.0` in `lean-toolchain`), a C
compiler, and a built Mojolearn C library (`libmojolearn_core`, see `capi/README.md`). The package uses `Int64` and
`FloatArray` as plain machine values across the foreign-function boundary, `@[extern]` functions with borrowed
(`@&`) arguments, `String.fromUTF8!` and Lake's `extern_lib` / `lake test` forms, all present from v4.16.0.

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
for, or every call answers an error saying so.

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

## Models, files and errors

- `fit` returns when the model is fitted; `setParams`, `getParam`, `getParams`, `clone` are scikit-learn's.
- `saveState` / `Ridge.loadState`: the model's whole state as bytes. `saveModel` / `Ridge.loadModel`: the model file
  format Python's `save` writes (write the bytes with `IO.FS.writeBinFile`).
- `digest` is the fitted digest, the same on every device in identical mode.
- A refusal is an `IO` error whose text is the core's, beginning with Python's exception class
  (`ValueError: ...`). Warnings are written to standard error as `mojolearn: UserWarning: ...`.
- A model is freed when its Lean value is dropped. Models may be used from several tasks; one model is used by one task
  at a time.
- `Mojolearn.Estimator.make "Ridge" #[("alpha", 0.5)]` and `model.call "predict" X` reach any estimator by name.

## Verify

`Mojolearn.verify` runs the core's own verification of this library's bits and answers one row per lane (`matched` is
a pass); `Mojolearn.verify (tamper := true)` shows that it can fail; `Mojolearn.verifyCoverage` lists what it covers.

## Not served from Lean

Sparse matrices; the neural-network surface's typed calls (sessions, layers, optimizers, tokenizers: array blocks,
tensor ids and state outputs); named constructors (`Class.from_...`); Python's protocol methods (`len`, iteration);
function `out=` arguments; callables. Each name left out is listed with its reason in `Mojolearn/Generated.lean`.

## Tests

```
MOJOLEARN_LIB_DIR=<dir> MOJOLEARN_RUNTIME_LIB_DIR=<dir> lake test
lake test -- --shard 2/4
```

## Citing

<!-- generated citation (tools/ops/gen_adapters.py --lang citation, from capi/citation.json; do not edit) -->
Homepage: <https://mojolearn.org>. To cite Mojolearn, cite the paper: Andrew Hendel, *Bitwise-Identical Machine Learning Across GPUs and CPUs*, 2026, [doi:10.5281/zenodo.23829034](https://doi.org/10.5281/zenodo.23829034). `CITATION.cff` at the top of the repository has the same in machine-readable form.
<!-- end generated citation -->
