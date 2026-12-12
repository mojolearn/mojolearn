# Mojolearn for MATLAB and GNU Octave

Mojolearn's estimators and functions from MATLAB (and GNU Octave), over the Mojolearn core's C library
(`libmojolearn_core`). The MATLAB classes are generated from the core's manifest (`src/capi/mojolearn_api.json`), so
every estimator and every public function the library serves is reachable, with the core's defaults, checks and error
texts. Nothing is computed in MATLAB: the core fits, predicts and transforms, on the CPU or on the GPU column it was
built for. Mojolearn is beta.

## Install and build

You need the core library of the column you want (built with `tools/ops/capi_build.sh`), its two Mojo runtime
libraries, and a C compiler that MATLAB's `mex` (or Octave's `mkoctfile`) can use. Linux and macOS.

```sh
export MOJOLEARN_CAPI_DIR=$PWD/src/capi                          # mojolearn_core.h
export MOJOLEARN_LIB_DIR=$PWD/build/capi                     # libmojolearn_core.so / .dylib
export MOJOLEARN_RUNTIME_LIB_DIR=$PWD/.pixi/envs/default/lib # libKGENCompilerRTShared, libAsyncRTMojoBindings
```

Then, in MATLAB or Octave:

```matlab
addpath('matlab/mojolearn');
build_mojolearn          % mex (MATLAB) or mkoctfile --mex (Octave)
```

`build_mojolearn` compiles one C MEX file, `+mojolearn/+internal/mojolearn_mex.<mexext>`, from
`matlab/mojolearn/private/mojolearn_mex.c`, and records the two library directories in it (the environment variables
above, set when MATLAB starts, win over them). The MEX and the generated data the classes read
(`+mojolearn/+internal/ml_generated.m`, `ml_schema_<Estimator>.m`) live in the subpackage `mojolearn.internal`, which
MATLAB and Octave both resolve from the package's classes; it is not a public interface. Without the variables it uses the repository's `src/capi/`, `build/capi/`
and `.pixi/envs/default/lib/`. The MEX opens the core library itself when the first model is made, checks its C API
version and its schema against the header and against the generated classes, and refuses a mismatch in words.

The generated classes are already in the repository; after a change of the core's schema regenerate them:

```sh
python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_function_schema.py && python3 tools/ops/gen_adapters.py --lang matlab
```

## A short example

```matlab
X = [0 0; 0 1; 10 10; 10 11];
m = mojolearn.KMeans('n_clusters', 2, 'random_state', 0);   % name-value parameters (MATLAB R2021a+: n_clusters=2)
m.fit(X);                                                   % fits in place, returns the model
labels = m.predict(X)                                       % int32, clusters numbered from 0
centers = m.cluster_centers_                                % fitted attributes are properties (single: float32)

clf = mojolearn.RandomForestClassifier('n_estimators', 10, 'random_state', 1);
clf.fit(X, {'low'; 'low'; 'high'; 'high'});                 % text labels (cell, string or categorical)
clf.predict(X)                                              % a cell of the labels
clf.classes_                                                % {'high'; 'low'}: sorted as Python sorts text

s = mojolearn.metrics.r2_score([1 2 3], [1 2 2.5]);         % a public function: mojolearn.<module>.<name>
```

- **Parameters** are name-value pairs. `[]` is Python's `None`. A number goes by its parameter's type: a float where
  the parameter takes no int (`'tol', 10` is `10.0`), an int where it takes an int and no float (`'n_clusters', 3`);
  where it takes both (`max_features`), a whole number above 1 in magnitude is an int and `0`, `1`, `-1` a float (`1`
  is `1.0`, a fraction at most 1). `mojolearn.Model.as_float(2)` sends the float `2.0`; an integer class (`int64(1)`)
  is always an int. A one-element value is a list of one where the parameter takes only lists or arrays; where
  MATLAB's size does not say the rank you mean (a 1 x n matrix, a list of one where a number is also taken), give it
  with `mojolearn.Model.shaped(data, shape)`. A nested estimator is a model (`mojolearn.BaggingRegressor('estimator', mojolearn.Ridge())`); a list of
  them a cell (`{m1, m2}`, `{'a', m1; 'b', m2}` or a struct of models); a function handle is refused by the core in
  the parameter's words (the core calls no MATLAB function).
- **Methods.** Every model has `fit`, `partial_fit`, `predict`, `transform`, `inverse_transform`, `predict_proba`,
  `score`, `fit_predict`, `fit_transform`; each class adds its estimator's other methods (`m.kneighbors(X,
  'n_neighbors', 3)`), and `m.apply_method('name', ...)` reaches any method by its Python name. Leading arguments
  that are not text are positional, in Python's order (X, y, ...); the rest are name-value pairs (`'sample_weight', w`,
  the method's keywords). Several outputs come back in Python's order: `[d, i] = m.kneighbors(X)`.
- **Names.** A method or attribute keeps the library's name. One that is also a name MATLAB gives every object
  (`size`, `length`, `reshape`, `sort`, `transpose`, `copy`, `get`, ...) takes a trailing underscore (`m.size_`,
  `m.reshape_(...)`), and its help says the library's name. Python's one name for two methods (Conv2d's `forward` on
  arrays and on a tape tensor) is two MATLAB methods by their library names (`forward`, `forward_tensor`).
- **Arrays.** X is a numeric or logical matrix (rows are samples), a sparse matrix (passed in place), or a
  rows x steps x features array; `double`, `single`, `int32` and `int64` go to the core as they are (it converts them
  once), other classes are widened to double once. MATLAB is column-major: the gateway passes MATLAB's layout to the
  core, which reads it in one pass; nothing is transposed in MATLAB code. Outputs come back in the core's dtype
  (`single` for float32, `int32`, `int64`, `logical` for a boolean, a cell for text). Where MATLAB's own size does not
  say an array's rank (a rows x steps x 1 X, a vector of rank 1 vs a one-column matrix of a function), give it with
  `mojolearn.Model.shaped(data, shape)`.
- **Tables.** X may also be a `table` (and so may a `GradientBoosting` fit's `eval_set` X). Numeric and logical
  variables are lent to the library as they are; `cellstr` and `string` variables are passed as text cells (a
  `<missing>` string or an empty `[]` cell is the missing category); a `categorical` variable is passed as its codes and
  its categories. Text and categorical variables are read only by `GradientBoosting` (its `cat_features`); any other
  estimator refuses them with an error. The table and its variables must stay unchanged until the call returns (MATLAB
  holds them for the call); the library copies what a fitted model keeps (its category map). Octave has no `table`.
- **Positions count from 1, as MATLAB does.** Neighbour indices, row positions, support vectors, a splitter's folds,
  the indices a function answers and every position parameter count from 1, as in Julia and R: index a MATLAB array
  with them directly. The library itself applies the base (each model is made with index base 1 and each function
  call asks for it); nothing here adds or subtracts 1. "No position" is `-1`, as in every language. Cluster labels and class codes are labels, not positions: they
  are the values the library answers in every language.
- **Containers.** Where Python answers a tuple, a list, a dict or a sparse matrix, MATLAB answers a cell row (each item
  in its Python type: `m.fit_loop_` is `{n_epochs, ms}`), a column cell of cell rows (one record per row), a
  `containers.Map` (keyed by the values of the attribute Python's dict is keyed by) or a sparse matrix; a function
  output Python cuts into a list of arrays is a column cell of them. Explicit cross-validation folds are a cell of
  `{train, test}` index pairs, from 1 (`'cv', {{1:50, 51:100}, {51:100, 1:50}}`). A function argument that Python also
  takes as a record (`read_smiles`' result) may be a struct of its parts. A date-time parameter reads back as a
  `datetime`. An int item of a container read from an integer attribute keeps that integer class; read from any other
  attribute it is a `double` (an `int64` only where its value is beyond 2^53, which no double holds exactly).
- **Values you pass.** A number, a vector or a matrix of any numeric class, a logical array, a char row, a struct or a
  `{key, value; ...}` cell of rows goes to the core as MATLAB holds it, and the core reads it by the parameter's type: a
  tuple or list, an array, exact integers (an integer class), a boolean mask (a logical array), positions from 1, a
  mapping (a struct, or rows of keys); one char row is a list of one where the parameter takes a list of texts.
- **Parameters and answers.** `m.get_params()` is the core's whole answer, one call: a struct of every parameter (a
  nested model is the model you gave). `m.attribute(name)` answers what Python's attribute answers, assembled by the
  core where Python builds it (a composed object such as `monitor_` a struct of its fields, keyed models a
  `containers.Map`, a byte text a char row). A `ParameterGrid` or `ParameterSampler` candidate (`grid.get_item(i)`, and
  the list of all of them) is the candidate's VALUES, a struct of parameter to value, as Python's `ParameterGrid[i]`.
  (Changed in this version: before, a candidate answered the position of each value in its parameter's list of
  candidates.)
- **In-place state.** A Mamba or Transformer state (`h`, `conv_window`) is copied once into the core's state, which
  updates it in place; read it back as the attribute (`s.h`). A MATLAB array is never lent: it is copy-on-write and may
  be shared with other variables.
- **Errors** are the core's text; the identifier is `mojolearn:<Python class word>` (`mojolearn:ValueError`,
  `mojolearn:TypeError`, `mojolearn:AttributeError`, ...); the core's warnings are MATLAB warnings
  with the Python warning class as the identifier (`mojolearn:UserWarning`, `mojolearn:RuntimeWarning`,
  `mojolearn:UndefinedMetricWarning`, `mojolearn:DataConversionWarning`, `mojolearn:DeprecationWarning`,
  `mojolearn:ComplexWarning`, `mojolearn:NumericProfileSpeedWarning`, `mojolearn:FitFailedWarning`).
- **Lifetime.** A model is a handle object that owns the core's state and frees it once (`delete(m)`, or when its
  last reference goes). A model with no native state (deleted, or loaded from a MAT file) is refused in the core's
  words for a closed model (`mojolearn:RuntimeError`). A model saved to a MAT file loads without its native state; save a fitted model with
  `bytes = m.save_model()` (or `m.save_model(file)`), the same file the Python package writes, and load it with
  `mojolearn.Model.load_model(bytes_or_file, 'KMeans')`. `m.to_saved_state()` / `mojolearn.Model.restore_state(s)`
  carry the fitted blocks as plain MATLAB data. `m.clone()`, `m.get_params()`, `m.set_params(name, value)`,
  `m.fitted_digest()`, `m.training_digest()` as in Python; `m.runtime_numeric_mode()` and `m.runtime_vendor()` the
  mode and vendor of the library the model runs on.

## Device and numeric mode

One core library per column and mode, as the other Mojolearn languages load them:

| library | column |
|---|---|
| `libmojolearn_core` | the CPU, `identical` (it answers `fast` with its identical kernels) |
| `libmojolearn_core_<target>_identical` | a GPU column (`metal`, `sm_80`, `sm_89`, `gfx942`), `identical` |
| `libmojolearn_core_<target>_fast` | the same GPU column, `fast` |

Choose it before the first model of the session, with `mojolearn.Model.use('sm_89', 'identical')` (or
`mojolearn.Model.use('cpu')`), or with `MOJOLEARN_LIB_NAME=mojolearn_core_sm_89_identical` in the environment. A
session loads one library; `mojolearn.Model.column()` says which (device, vendor, numeric mode). An estimator's
`device` / `numeric_mode` parameter is checked by the core against the loaded column (`[]`: the column's own).

## Octave

The gateway uses the C Matrix API only and builds with `mkoctfile --mex` (GNU Octave 7 or later: classdef). A JSON
document the core answers (a state, a checkpoint, an identity) is returned as its text in both, as in every other
language. Differences from MATLAB: Octave has no `string`, `categorical` or `datetime` types (use char
and cell arrays), cannot save classdef objects to MAT files, and has no `name=value` call syntax (use
`'name', value`). Text is UTF-8 in both. Octave has no `MException` class to extend, so a refusal that carries named
values (an import refusal's `source`) is not a `mojolearn.Error` there: its message keeps them as `@<name>: <value>`
lines after the library's words, with the same identifier.

## Tests

From the repository root, with the library built (`tools/ops/capi_build.sh`; `build/capi/libmojolearn_core.so`):

```sh
export MOJOLEARN_CAPI_DIR=$PWD/src/capi                       # mojolearn_core.h (the build's -I)
export MOJOLEARN_LIB_DIR=$PWD/build/capi                      # libmojolearn_core (the MEX's rpath and dlopen)
export MOJOLEARN_RUNTIME_LIB_DIR=$PWD/.pixi/envs/default/lib  # the two Mojo runtime libraries
octave --no-gui --eval "warning('off', 'Octave:shadowed-function'); addpath('matlab/mojolearn'); build_mojolearn('-v'); addpath('matlab/mojolearn/tests'); exit(run_tests())"
matlab -batch "addpath('matlab/mojolearn'); build_mojolearn('-v'); addpath('matlab/mojolearn/tests'); exit(run_tests())"
```

The entry is `matlab/mojolearn/tests/run_tests.m`: the `tests` folder must be on the path (running `run_tests` from
`matlab/mojolearn` without it is "'run_tests' undefined"); `run_tests` adds `matlab/mojolearn` itself. Build the MEX
explicitly in every fresh checkout or after any change of the header or the generated files: `run_tests` builds it
only when none exists, and a MEX left from another checkout is refused at load (its schema against the library's).
Under Octave `build_mojolearn` runs

```sh
mkoctfile --mex -o matlab/mojolearn/+mojolearn/+internal/mojolearn_mex -I$MOJOLEARN_CAPI_DIR -DML_HAVE_PATHS -DML_OCTAVE \
  -Wl,--disable-new-dtags -Wl,-rpath,$MOJOLEARN_LIB_DIR -Wl,-rpath,$MOJOLEARN_RUNTIME_LIB_DIR -ldl \
  matlab/mojolearn/private/mojolearn_mex.c
```

(on macOS without `--disable-new-dtags` and `-ldl`), after writing `private/mojolearn_mex_paths.h` with the two library
directories. Nothing links against the core library: the MEX opens it with dlopen when the first model is made.

Octave prints "function .../+mojolearn/+linalg/qr.m shadows a built-in function" (and the same for `+fft/fft`,
`+linalg/svd`, `+mcrisk/gamma`, `+image/resize`, ...) when the package folder is added to the path. It is harmless: a
package function is reached only by its full name (`mojolearn.linalg.qr`), in Octave as in MATLAB, so Octave's own `qr`
is unchanged; Octave's path scan compares bare file names with its built-ins. `run_tests` turns that one warning
(`Octave:shadowed-function`) off for its run; `warning('off', 'Octave:shadowed-function')` before `addpath` does the
same in a session.

`run_tests` runs the runtime tests and replays the conformance cases of every estimator and function from the one case
file every language reads (`src/capi/tests/conformance.cases`; `MOJOLEARN_CASES` names another), and prints
`MATLAB tests: passed N failed M skipped K`. The cases are independent: `run_tests('--shard', 'i/n')` runs shard `i` of
`n`, so the cases split across processes. The cross-language identity runner is `tests/xlang_identity/matlab/run_cases.m`
(`tools/ops/xlang_identity.py run --langs matlab`).

## Citing

<!-- generated citation (tools/ops/gen_adapters.py --lang citation, from capi/citation.json; do not edit) -->
Homepage: <https://mojolearn.org>. To cite Mojolearn, cite the paper: Andrew Hendel, *Bitwise-Identical Machine Learning Across GPUs and CPUs*, 2026, [doi:10.5281/zenodo.23829034](https://doi.org/10.5281/zenodo.23829034). `CITATION.cff` at the top of the repository has the same in machine-readable form.
<!-- end generated citation -->
