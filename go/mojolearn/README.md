# Mojolearn for Go

**Bitwise-Identical Machine Learning Across GPU and CPU Vendors**

Mojolearn natively supports Go. The Go package calls the shared library through cgo.
The estimators follow the scikit-learn API style. In `identical` mode, training and inference produce
the same bits on Apple M-series, NVIDIA and AMD GPUs and on Arm and x86-64 CPUs.

## Example

```go
x := mojolearn.NewMatrix[float32](100, 3) // fill x.Data, row after row
km, err := mojolearn.NewKMeans(mojolearn.KMeansParams{NClusters: mojolearn.Some(3), RandomState: mojolearn.Some(0)})
if err != nil {
	log.Fatal(err)
}
defer km.Release()
if err := km.Fit(x); err != nil {
	log.Fatal(err)
}
labels, _ := km.Predict(x)       // *mojolearn.Matrix[int32]: the cluster of each row
digest, _ := km.IdentityDigest() // 64 hex digits identifying the fitted model
fmt.Println(labels.Data[:5], digest)
```

## Parameters

Each estimator's parameters are the typed struct `<Name>Params`: one field per parameter of the Python class (its
Python name in Pascal case: `n_clusters` is `NClusters`), each an `Opt` of the parameter's Go type, its comment the
parameter's doc and default (`go doc mojolearn.KMeansParams`). `Some(v)` gives a parameter, `NoneOf[T]()` gives
Python's `None`, and a field you leave out is not sent, so the core's default applies. A misspelled field or a value
of the wrong type does not compile; the core checks the values, in Python's words. A required parameter (`Pipeline`'s
steps) is a typed argument of `New<Name>` before the struct. A method's keywords are the struct
`<Name><Method>Args`, given with `mojolearn.Args(...)`. `mojolearn.Set(name, v)` (a constructor or `SetParams`) and
`mojolearn.Arg(name, v)` (a method) give one by its Python name instead.

| Python | Go |
|---|---|
| `KMeans(n_clusters=3, random_state=0)` | `NewKMeans(KMeansParams{NClusters: Some(3), RandomState: Some(0)})` |
| `KMeans(random_state=None)` | `NewKMeans(KMeansParams{RandomState: NoneOf[int]()})` |
| `KMeans()` | `NewKMeans(KMeansParams{})` |
| `km.set_params(n_clusters=4)` | `km.SetParams(Set("n_clusters", 4))` |
| `PCA(n_components=2)` (a parameter of several kinds) | `NewPCA(PCAParams{NComponents: Some(Int(2))})` |
| `ParameterGrid({"a": [1, 2]})` | `NewParameterGrid(ParameterGridParams{ParamGrid: Some([]Grid{{0, "a", []Value{Int(1), Int(2)}}})})` |
| `rf.fit(X, y, sample_weight=w)` | `rf.Fit(x, y, SampleWeight(w))` |
| `pca.get_feature_names_out(input_features=["a", "b"])` | `pca.GetFeatureNamesOut(Args(PCAGetFeatureNamesOutArgs{InputFeatures: Some([]string{"a", "b"})}))` |

An int parameter is an `Opt[int]`, a float an `Opt[float64]` (`Some(1.0)`), an estimator an `Opt[Estimator]`, a list
of numbers an `Opt[[]float64]`, a parameter of several kinds an `Opt[Value]` (`Some(Int(2))`, `Some(Str("auto"))`). An
alias a `**kwargs` class takes is given with `Set` (it is sent by its Go type).

A method that answers the model itself in Python (`Sequential`'s layer builders and `compile`, a block's `to`) returns
the model; a fitted attribute Python holds as a result object (`GridSearchCV.cv_results_`, `best_params_`) returns
its fields by name (`Outputs`); a text attribute is a `string`, a flag a `bool`.

Values inside a parameter or `Digest(value)`: `Int`, `Float`, `Bool`, `Str`, `None()`, `Numbers(...)` (a tuple of
numbers), `ValueList(...)` (a list), `ValueTuple(...)` (a tuple of values of any kind), `ValueDict(keys, values)` (a
dict), and a `[]byte` given to `Digest` is Python's bytes.

A splitter's `Split` answers its (train, test) splits, `[][2]Array` (a lazy one, `LeavePOut`, a `*Windows` walked with
`Next`). A tokenizer's batch methods (`EncodeBatch`, `DecodeBatch`, `Train`) take the items themselves
(`[][]byte`, `[][]int64`), one per document.

The package documentation (`go doc mojolearn.org/go/mojolearn`, from `doc.go`) describes estimators, class labels
(numbers or text), saving a model, arrays, errors, `Release` and goroutines, and the names rule (a generated method keeps the core's name).

## Installing

Go 1.21 or later (generics, `runtime.Pinner`), cgo and a C compiler, on macOS on Apple silicon or Linux on x86-64
(the platforms the library is built for). `go get` fetches the Go source only; the package compiles against the
library's header and links the library itself, so install the library first. With Homebrew (no root):

```
brew install mojolearn/tap/mojolearn          # macOS (Apple silicon) and Linux (x86-64)
```

then, in your module:

```
go get mojolearn.org/go/mojolearn
go build ./...
```

Nothing needs setting. With no variable set the package looks for `mojolearn_core.h` and `libmojolearn_core` in
the Homebrew formula at Homebrew's default prefix (`/opt/homebrew/opt/mojolearn` on macOS,
`/home/linuxbrew/.linuxbrew/opt/mojolearn` on Linux), then in `/opt/mojolearn`, and links the CPU library. Both
directories are written into your program as rpaths, so it runs with no `DYLD_LIBRARY_PATH` or `LD_LIBRARY_PATH`.
When neither has the library, the build stops at `#error "mojolearn: mojolearn_core.h was not found ..."`, naming
the places it looked. On macOS the linker warns about whichever of the two library directories is absent; the
build is not affected.

Without Homebrew, take the release's native archive for your platform (`mojolearn-<version>-<platform>.tar.gz`, a
file of the GitHub release) and unpack it into a directory of your own; one variable names it, and
`mojolearn_env.sh` (below) sets the flags from it:

```
mkdir -p "$HOME/mojolearn"
tar -xzf mojolearn-<version>-<platform>.tar.gz -C "$HOME/mojolearn" --strip-components=1
go get mojolearn.org/go/mojolearn
export MOJOLEARN_LIB_DIR="$HOME/mojolearn/lib"     # the header is found beside it, in ../include
. "$(go env GOMODCACHE)/mojolearn.org/go/mojolearn@$(go list -m -f '{{.Version}}' mojolearn.org/go/mojolearn)/mojolearn_env.sh"
go build ./...
```

Or unpack it into `/opt/mojolearn` (root), a place the package looks in with nothing set:

```
sudo mkdir -p /opt/mojolearn
sudo tar -xzf mojolearn-<version>-<platform>.tar.gz -C /opt/mojolearn --strip-components=1
```

## Another place, a development build, or a GPU library

`mojolearn_env.sh` (in the package directory: `$(go env GOMODCACHE)/mojolearn.org/go/mojolearn@<version>/`, or
`go/mojolearn/` in a checkout) builds `CGO_CFLAGS` and `CGO_LDFLAGS` from, in order, the `MOJOLEARN_*` variables
(the same ones the R package reads; for an archive `MOJOLEARN_LIB_DIR` alone, the header being in `../include`), the
Homebrew formula at any prefix (`brew --prefix mojolearn`), or `/opt/mojolearn`. It also adds the build tag
`mojolearn_env` to `GOFLAGS`, which leaves the default places out, so the library it names is the only one linked.
A command line that gives `-tags` itself must name `mojolearn_env` too.

```
export MOJOLEARN_CAPI_DIR="$REPO/src/capi"                            # mojolearn_core.h (an archive's include/)
export MOJOLEARN_LIB_DIR="$REPO/build/capi"                       # libmojolearn_core.so / .dylib (an archive's lib/)
export MOJOLEARN_RUNTIME_LIB_DIR="$REPO/.pixi/envs/default/lib"   # libKGENCompilerRTShared, libAsyncRTMojoBindings
                                                                  # (default: MOJOLEARN_LIB_DIR, as in the archive)
. go/mojolearn/mojolearn_env.sh                                   # checks the directories, then exports:
#   CGO_ENABLED=1
#   CGO_CFLAGS="-I$MOJOLEARN_CAPI_DIR"
#   CGO_LDFLAGS="-L$MOJOLEARN_LIB_DIR -lmojolearn_core -Wl,-rpath,$MOJOLEARN_LIB_DIR -Wl,-rpath,$MOJOLEARN_RUNTIME_LIB_DIR"
#   (on Linux with -Wl,--disable-new-dtags before the rpaths)
#   GOFLAGS="... -tags=mojolearn_env"
cd go/mojolearn && go vet ./... && go test ./...
```

`mojolearn_env.sh` names a missing directory and exports nothing. The two rpaths let the program find the core
library and the Mojo runtime libraries it links (`@rpath`) with no `DYLD_LIBRARY_PATH` / `LD_LIBRARY_PATH`. On Linux
they are written as `DT_RPATH` (`--disable-new-dtags`), which also serves a build tree's library's own dependencies;
the default `DT_RUNPATH` serves only the program's (the archive's and the formula's libraries find theirs beside
them). No header is copied into the package: `#include "mojolearn_core.h"` is found through the flags.

A GPU library. The program links ONE core library, chosen when it is built, on the machine that builds it, and runs
every model on that library's column wherever it is copied (`mojolearn.Column()` says which). `mojolearn_env.sh`
chooses it by running the library choice program the archive and the formula keep beside the libraries
(`lib/mojolearn_select`, the rule every adapter uses): the `identical` library of the GPU present on the building
machine when that library is installed, else the CPU library. On Linux, unpack the release's NVIDIA archive
(`mojolearn-nvidia-<version>-<platform>.tar.gz`: `mojolearn_core_sm_89_<mode>` for compute capability 8.9,
`mojolearn_core_sm_80_<mode>` for 8.0 and newer) or AMD archive (`mojolearn_core_gfx942_<mode>`) into the same
directory as the core one, with the same `--strip-components=1`; nothing else is set for NVIDIA. AMD is linked only
when you name it: a program that links the core must be started with
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824` on AMD (the languages that open the core at run time set it
for you), so with no name `mojolearn_env.sh` links the CPU library there and says so; set
`MOJOLEARN_LIB_NAME=mojolearn_core_gfx942_identical` before sourcing it and run the program with that variable set.
For example, with both in
`$HOME/mojolearn`:

```
export MOJOLEARN_LIB_DIR="$HOME/mojolearn/lib"
. "$(go env GOMODCACHE)/mojolearn.org/go/mojolearn@<version>/mojolearn_env.sh"   # picks the GPU's library
go build ./...
```

A program built on a machine with no GPU links the CPU library. `MOJOLEARN_LIB_NAME` names another library and wins
(`mojolearn_core_sm_89_fast`, `mojolearn_core` for the CPU), and `MOJOLEARN_NUMERIC_MODE=fast` asks for the present
GPU's `fast` library. The macOS archive and the Homebrew formula hold the Metal libraries beside the CPU one, so on a
Mac the environment script picks `mojolearn_core_metal_identical`. A plain `go build` with nothing sourced (the
Homebrew formula or `/opt/mojolearn` found by the package itself) always links the CPU library: cgo cannot run a
program at build time. From a checkout, build the library first (`pixi run capi-build --target sm_89 --mode
identical`, or `--target metal` on macOS).

The estimator types, options, methods, accessors, functions and constants are generated
(`estimators_generated.go`, `functions_generated.go`, `constants_generated.go`) from the core's description of
itself by `python3 tools/ops/gen_adapters.py --lang go`; never edit them. The adapter's test is its forms test over a
stub library (`stub_forms_test.go` and the generated `stub_forms_typed_test.go`; from the repository root,
`bash tools/ops/adapter_forms.sh go`). The
hand-written part is `runtime.go`. When the core library and the generated files come from different schemas, the
first call returns an `ImportError` naming both.

## What is copied, and when

- An input array (X, y, sample weights, a method's array keyword, a function's arrays) is passed where it is,
  for the one call that reads it: the library keeps no pointer to it after the call returns. A float64 array
  value of at least 64 elements given to a constructor or `SetParams` is LENT instead (a smaller one, and an
  integers value, is copied once by the library): kept, not copied, for the model's life (the model
  pins it until `Release` or until `SetParams` replaces it), so it is not changed meanwhile. A model made from such a
  model (its clone, a meta-estimator holding it as an estimator value, a fitted estimator one hands out) keeps the
  same array pinned for its own life too. A float32 X is read as
  it is; float64, int32 or int64 data is converted once inside the library, for that call. Nothing is copied on
  the Go side; the per-call allocations are the C copies of the names (strings), a few small argument lists (one
  word per named value given) and the output arrays.
- Each output (a prediction, a transform, a fit's training output, an attribute, a function's array) is allocated
  once on the Go side in its element type and written by the library. A function output whose size is known only
  after the call is copied once out of the library's result.
- `NumberDict` copies its keys and values once into one list (the form the library reads).
- Text class labels (`Labels`) are copied once per call into one buffer of NUL-ended UTF-8 values, the form the
  library reads; the library sorts and encodes them. A model fitted on text reads its classes once after the fit,
  and `Predict` maps the class index of each row to its label (`Labels`).
- Each output's size comes from the library (it is asked before the call, with the call's own arguments); a fit's
  training output (`FitTransform`, `FitPredict`) is sized from the new X before the fit, so a refit on wider data is
  sized right.
- A method whose outputs are known only after the call (a splitter's folds, `GetFeatureNamesOut`, a container's
  `Items` and `At`) returns `Outputs`, each field copied once out of the library's result; a method Python answers
  with a tuple (`Kneighbors`) returns its parts, each copied once out of the result.
- A function's `out=` option (`Dst`) has the library write that output into the caller's array: nothing allocated.
- `NewTimes` converts datetimes once into int64 nanoseconds.
- `Save` copies each fitted block (and a classifier's classes) once into Go bytes; `Restore<Estimator>` hands them
  back where they are. `MarshalBinary` / `WriteFile` give the model file the Python package's `save` writes, built
  by the library; `Load<Estimator>` / `Load<Estimator>File` read it back (one copy: the file's bytes).
- A `CSR` sparse matrix is passed as one descriptor over its three slices (with their lengths, so the library
  refuses a short slice in words): nothing is copied.
- A table X (text and categorical columns) is a `*Table` of `TableColumn`s, given wherever X goes (and as a fit's
  `eval_set` X): `NumbersColumn(data)` lends its slice by pointer, `TextsColumn(values, missing)` is laid out once
  per call (a tag and a word per row, the texts' bytes back to back, their offsets), and `Categorical(codes,
  categories)` (codes from 0, negative missing; `CategoricalOneBased` for codes from 1) lends its codes by pointer
  with its categories as one `TextsColumn` or `NumbersColumn`. Only GradientBoosting reads text and categorical
  columns (its `cat_features`); any other estimator refuses them in words. Lifetime: every column is lent for the one
  call, pinned until it returns; the library copies what a fitted model keeps (its category map), so the table may
  be changed or dropped once the call has returned.
- A y made by `Vector` is a vector; any other `Matrix` of one column is an (n, 1) matrix, which a fit whose y is a
  vector ravels with a `DataConversionWarning` in `Warnings()`, as scikit-learn does. `Warnings()` also holds a
  construction's or a load's warnings until the first fit.
- `Texts` (and `Labels`) are copied once per call into one buffer of NUL-ended values; `Integers` is passed where
  it is.

## Threads

The package follows the library's thread rules. A model may be used from several goroutines: its calls run one at
a time, since the library uses a model's state from one thread at a time. Models of an estimator the library marks
as free of a global lock run at the same time on different goroutines; every other model runs one call at a time in
the process, under one lock, whatever its family (the library's state such a model touches is shared by the whole
process). Making and closing models take no lock; loading a model file and cloning a model take that one lock. A
function runs one call at a time in the process, under the same lock, unless the library marks it free of a global
lock. A model given as another estimator's parameter
(`Nested`) is read during that one call, so it is not fitted or closed by another goroutine meanwhile. The
library's error text is kept per thread, so each call that may fail runs with its goroutine locked to one OS
thread until its text is read.

A resident scope (`resident_open` / `resident_close`: the large inputs of a block's GPU calls stay on the device)
belongs to the OS thread that opened it. Use `WithResident(minWords, func() error { ... })`, which locks the
goroutine to its OS thread for the whole block and closes the scope on every path; if you call `ResidentOpen` and
`ResidentClose` yourself, call `runtime.LockOSThread()` first and keep every call of the block on that goroutine.
Do not write into an array passed inside the block until it ends.

## Module path and versions

`mojolearn.org/go/mojolearn`, the directory `go/mojolearn` of `github.com/mojolearn/mojolearn`. Each Mojolearn
release `X.Y.Z` is the module version `vX.Y.Z` (the repository tag `go/mojolearn/vX.Y.Z`), with the library of the
same release. To use a checkout instead, add `replace mojolearn.org/go/mojolearn => <checkout>/go/mojolearn` to
your `go.mod`.
