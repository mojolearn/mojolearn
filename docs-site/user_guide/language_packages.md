# Language packages

Mojolearn's estimators and functions live in one core library written in Mojo, `libmojolearn_core`, behind a
plain C interface (`src/capi/mojolearn_core.h`). The library serves {{estimator_count}} estimators and {{function_count}} functions to ten
languages, and describes them itself (`src/capi/mojolearn_api.json`): names, parameters, defaults, methods, fitted
attributes and error messages. The Python, C++, R, Rust, Go, Julia, Mojo, MATLAB and Lean 4 packages are generated from that
description, so a name means the same thing in each of them. The core does every computation; a package only
passes your arrays to it and hands back its results. Each generated package lists, at the top of its generated
files, any name it does not offer and why.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. Each package reports the
device, vendor and numeric mode of the library it loaded, and every fitted model has a digest you can compare
between languages and machines.

| Language | Package | Requires |
|---|---|---|
| Python | `pip install mojolearn` | Python 3.10 or later |
| C | `src/capi/mojolearn_core.h` and `libmojolearn_core` | a C compiler |
| C++ | `cpp/` (header-only, `mojolearn::cpp` CMake target) | C++17 |
| R | `r/mojolearn` (`R CMD INSTALL`) | R 4.0 or later |
| Rust | `rust/` (`mojolearn` and `mojolearn-sys` crates) | Rust 1.77 or later |
| Go | `go get github.com/mojolearn/mojolearn/go/mojolearn` (cgo; source `go/mojolearn`) | Go 1.21 or later, a C compiler, and the library (`brew install mojolearn/tap/mojolearn` or the native archive) |
| Julia | `julia/Mojolearn.jl` | Julia 1.9 or later |
| Mojo | `src/mojo_api/` | the Mojo toolchain |
| MATLAB and GNU Octave | `matlab/mojolearn` (one C MEX file) | MATLAB, or Octave 7 or later, and a C compiler |
| Lean 4 | `lean/` (a Lake package: `require mojolearn from git ... / "lean"`) | Lean 4 v4.29.1, a C compiler, and the library |

## Choosing the device and the mode

Each library file serves one device and one numeric mode:

| Library | Runs on | Mode |
|---|---|---|
| `libmojolearn_core` | the CPU | `identical` |
| `libmojolearn_core_<target>_identical` | the GPU of `<target>`: `metal`, `sm_80`, `sm_89` or `gfx942` | `identical` |
| `libmojolearn_core_<target>_fast` | the same GPU | `fast` |

The Python, C++, R, Rust, Go, Julia, Mojo, MATLAB and Lean 4 packages find the library through three environment
variables:

| Variable | What it names |
|---|---|
| `MOJOLEARN_LIB_DIR` | the directory holding `libmojolearn_core.so` (Linux) or `.dylib` (macOS) |
| `MOJOLEARN_RUNTIME_LIB_DIR` | the directory holding the Mojo runtime libraries the core links (`libKGENCompilerRTShared`, `libAsyncRTMojoBindings`) |
| `MOJOLEARN_LIB_NAME` | optional: `mojolearn_core` (the CPU) or `mojolearn_core_<target>_<identical or fast>`; it wins over the default below |

With no `MOJOLEARN_LIB_NAME`, every package takes the same default: the `identical` library of the GPU present when
that library is installed, else the CPU library. For a GPU, unpack the release's NVIDIA or AMD archive
(`mojolearn-nvidia-<version>-<platform>.tar.gz`, `mojolearn-amd-...`) into the same directory as the core one; the
macOS archive and the Homebrew formula hold the Metal libraries. The Python, R, Julia, MATLAB and Lean 4 packages
choose each time a program starts, on the machine it runs on. The C++, Rust, Go and Mojo packages link one library
when the program is built, so they choose then, on the machine that builds it (`lib/mojolearn_select <lib dir>`
prints the choice): a program built on a machine with no GPU links the CPU library.

On a Mac, the Metal library needs macOS {{macos_minimum}} or later. On an older macOS, or when Metal cannot run a
kernel, every package takes the CPU library and says why in one message; a Metal library named in `MOJOLEARN_LIB_NAME`
that cannot run is an error instead. See [Apple GPUs and the macOS version](../install.md#metal-on-macos). A C++,
Rust, Go or Mojo program linked with the Metal library asks again where it runs: on a Mac that cannot run it, the
program uses the CPU library installed beside it and prints one message on standard error.

A package refuses, with a message naming both versions, a library built from a different description than the one
it was generated from.

## The command line

Every package comes with the same command line, `mojolearn`, a native program that needs no Python. It is in the
library directory beside the libraries (`lib/mojolearn`); the Python package and the Homebrew formula also put it in
their `bin` directory.

```sh
mojolearn --help                 # every command
mojolearn --version              # the version, the library in use and its schema hash
mojolearn search "sparse solve"  # the operations those words find
mojolearn describe linear_model.Ridge --language rust   # one operation, and how Rust calls it
mojolearn verify --quick         # check this machine against the recorded references
mojolearn verify --help          # the options of one command
```

It uses the library the packages choose (above) and reads the same variables. When no library is beside the program
or on the loader's path, `MOJOLEARN_LIB` names a library file. With `--json`, a refused command also prints the refusal
as a JSON object on standard output, and `mojolearn --help` lists the exit statuses. A value that begins with a dash is
written after `--` or as `--option=value`. `python -m mojolearn` prints the same answers. `mojolearn doctor`,
`mojolearn bug-report` and `mojolearn unpack` inspect a Python installation and come with the Python package only.

## The same model in every language

Each example fits k-means with two clusters and a fixed seed, predicts the clusters and prints the fitted
digest. The examples follow each package's own tests.

**Python**

```python
import numpy as np
import mojolearn as ml

X = np.random.default_rng(0).random((200, 3), dtype=np.float32)
model = ml.KMeans(n_clusters=2, random_state=7).fit(X)
print(model.predict(X)[:5], model.digest_)
```

**C**

```c
const char *keys[] = {"n_clusters", "random_state"};
int64_t kinds[] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ints[] = {2, 7};
double nums[] = {0, 0};
int64_t family, km;
mojolearn_estimator_new_named("KMeans", 2, keys, kinds, nums, ints, NULL, NULL, &family, &km);
/* fit, predict and read attributes with mojolearn_member_fit, mojolearn_member_call and
   mojolearn_estimator_attribute; a nonzero return's text is mojolearn_core_last_error's */
mojolearn_member_free(family, km);
```

**C++**

```cpp
mojolearn::KMeans::Params params;
params.n_clusters = 2;
params.random_state = 7;
mojolearn::KMeans km(params);
km.fit(mojolearn::MatrixView<const double>(X, rows, 3));
std::cout << km.fitted_digest() << "\n";
```

The C++ package is header-only and comes with the library as a CMake package: `find_package(mojolearn REQUIRED)` and
`target_link_libraries(my_program PRIVATE mojolearn::cpp)`, configured with `-DCMAKE_PREFIX_PATH` at the unpacked
native archive or `$(brew --prefix mojolearn)`.

**R**

```r
library(mojolearn)
m <- kmeans_fit(X, n_clusters = 2, random_state = 7)
predict(m, X)
centers(m)
fitted_digest(m)
```

**Rust**

```rust
use mojolearn::{KMeans, MatrixView};

let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
km.fit(MatrixView::new(&x, 12, 3)?)?;
let labels = km.predict(MatrixView::new(&x, 12, 3)?)?;
println!("{} {}", labels.rows(), km.digest()?);
```

**Go**

```go
km, err := mojolearn.NewKMeans(mojolearn.KMeansParams{NClusters: mojolearn.Some(2), RandomState: mojolearn.Some(mojolearn.Int(7))})
if err != nil { log.Fatal(err) }
defer km.Release()
if err := km.Fit(x); err != nil { log.Fatal(err) }
digest, _ := km.IdentityDigest()
```

**Julia**

```julia
using Mojolearn
model = KMeans(n_clusters = 2, random_state = 7)
fit!(model, X)
labels = predict(model, X)
fitted_digest(model)
```

**Mojo**

```mojo
from mojo_api.estimators_generated import KMeans

var model = KMeans(n_clusters=2, random_state=7)
var labels = model.fit_predict(x, rows, 3)
var centers = model.cluster_centers_()
```

A Mojo program links the library like any other C library, so building it compiles only your program. The native
archive and the Homebrew formula carry the Mojo package precompiled (`lib/mojo/mojo_api.mojoc`), for the Mojo version
the library is built with:

```sh
prefix=$HOME/mojolearn     # the native archive unpacked here, or $(brew --prefix mojolearn)
lib=$(MOJOLEARN_LIB_NAME= $prefix/lib/mojolearn_select $prefix/lib)    # the library to link (above)
mojo build -I $prefix/lib/mojo -o kmeans_example \
    -Xlinker -L$prefix/lib -Xlinker -l${MOJOLEARN_LIB_NAME:-$lib} \
    -Xlinker -rpath -Xlinker $prefix/lib \
    kmeans_example.mojo
```

From a checkout of the repository, `-I src` takes the place of `-I $prefix/lib/mojo`.

**MATLAB and Octave**

```matlab
addpath('matlab/mojolearn');
m = mojolearn.KMeans('n_clusters', 2, 'random_state', 7);
m.fit(X);
labels = m.predict(X)
m.fitted_digest()
```

**Lean 4**

The Lean 4 package's own example fits a ridge regression; every estimator is made and called the same way.

```lean
import Mojolearn
open Mojolearn

def main : IO Unit := do
  let X := NDArray.ofFloatArray ⟨#[1, 2, 3, 4, 5, 6, 7, 8]⟩ #[4, 2]
  let y := NDArray.vector #[1.0, 2.0, 3.0, 4.0]
  let model ← Ridge.new { alpha := 0.5, solver := "eig" }
  model.fit X y
  IO.println (← model.predict X)
```

## What carries over between languages

- **Names and defaults.** Estimators, parameters, methods and fitted attributes have the names of the Python
  package. A parameter you leave out takes the same default everywhere.
- **Errors.** An invalid value is refused with the same message in every language, at the same point
  (construction or `fit`), as the language's own error type.
- **Arrays.** Each package passes arrays as the language holds them: float32, float64, int32 or int64, row-major
  or column-major. The core reads a float32 row-major array where it is and converts anything else once. Sparse
  matrices are passed as CSR, CSC or COO (see [Sparse input](sparse_input.md)).
- **Integers.** An integer setting or answer keeps its exact value, and each integer attribute or parameter has
  one type on every dataset. A count bounded by its definition (`n_features_in_`, `n_iter_`, `n_clusters`) is
  R's integer; any other integer (a row count, a seed, a step counter) is the language's 64-bit integer (MATLAB
  `int64`; R a `bit64::integer64` where bit64 is installed, else its exact decimal text, never a rounded
  double). An integer outside the 64-bit range is passed as it is: a seed takes its low 64 bits, and any other
  parameter refuses it with the same message in every language.
- **Optimizers.** Computation is float32: parameters are float32 arrays updated in place; a float64 gradient is
  converted once by the library, except where the step clips the gradients in place (`max_norm`), which takes
  float32 gradients.
- **Missing values.** R's `NA` in an integer, logical or `bit64::integer64` input is a missing value: NaN where the
  argument takes real numbers, refused where it takes whole numbers. An `NA` setting is refused with the same
  message as any other value the parameter does not take.
- **Text.** Text answers are valid UTF-8 in every language; bytes that are not (a byte-string label, a name read
  from a file) come back with each invalid sequence replaced by U+FFFD.
- **Labels.** A classifier takes numeric or text labels; the core encodes them, keeps `classes_` and predicts
  the labels back.
- **Model files.** For an estimator the core saves a model file for, a model saved from one language loads in any
  other, and in the Python package. A release whose estimator has other parameters, defaults or fitted attributes than
  the one that saved the file refuses it and names the estimator; fit it again there.
- **Positions.** R and Julia count rows, clusters and neighbor indices from 1, as those languages do; every other
  package counts from 0.

Each package's README in the repository covers its build, its conventions and its tests.
