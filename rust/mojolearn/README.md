# Mojolearn for Rust

**Bitwise-Identical Machine Learning Across GPU and CPU Vendors**

Mojolearn natively supports Rust. The crate links directly to the shared library.
The estimators follow the scikit-learn API style. In `identical` mode, training and inference produce
the same bits on Apple M-series, NVIDIA and AMD GPUs and on Arm and x86-64 CPUs.

```rust,no_run
use mojolearn::{KMeans, MatrixView};

fn main() -> mojolearn::Result<()> {
    let x: Vec<f32> = vec![0.0, 0.1, 0.0, 0.2, 9.9, 10.0, 10.1, 9.8];
    let x = MatrixView::new(&x, 4, 2)?; // 4 rows, 2 columns, row-major, borrowed
    let mut model = KMeans::builder().n_clusters(2).random_state(7).build()?;
    model.fit(x)?;
    let clusters = model.predict(x)?; // one cluster number per row, from 0
    println!("{:?} {}", clusters.as_slice(), model.digest()?);
    Ok(())
}
```

## Building

The crate links the core library, `libmojolearn_core`, which is installed apart from it (it is per platform). Install
it first, one of:

```sh
brew install mojolearn/tap/mojolearn                      # macOS (Apple silicon) and Linux (x86-64)
```

or the release's native archive for your platform (`mojolearn-<version>-<platform>.tar.gz`, a file of the GitHub
release) unpacked into `/opt/mojolearn`:

```sh
sudo mkdir -p /opt/mojolearn
sudo tar -xzf mojolearn-<version>-<platform>.tar.gz -C /opt/mojolearn --strip-components=1
```

Then add the crate (`mojolearn = "<version>"`, the library's version). The build looks in `MOJOLEARN_LIB_DIR` (the
directory of `libmojolearn_core`: an archive unpacked anywhere else, its `lib/`), then in the Homebrew formula, then in
`/opt/mojolearn/lib`, and stops with one message naming these three ways when none has the library. Optional:
`MOJOLEARN_RUNTIME_LIB_DIR` (the Mojo runtime libraries the core library loads, `libKGENCompilerRTShared` and
`libAsyncRTMojoBindings`; default: the library's directory, where the archive and the formula keep them) and
`MOJOLEARN_LIB_NAME`: `mojolearn_core` (the CPU) or `mojolearn_core_<target>_<mode>` for a GPU (`<target>` is
`metal`, `sm_80`, `sm_89` or `gfx942`; `<mode>` is `identical` or `fast`), which wins over the choice below.

The program links ONE core library, chosen when the crate is built, on the machine that builds it, and runs every
model on that library's column wherever it is copied (`mojolearn::column()` says which). With no `MOJOLEARN_LIB_NAME`
the build runs the library choice program the archive and the formula keep beside the libraries
(`lib/mojolearn_select`, the rule every adapter uses): the `identical` library of the GPU present on the building
machine when that library is installed, else the CPU library. So for a GPU on Linux, unpack the release's NVIDIA
archive (`mojolearn-nvidia-<version>-<platform>.tar.gz`: `mojolearn_core_sm_89_<mode>` for compute capability 8.9,
`mojolearn_core_sm_80_<mode>` for 8.0 and newer) or AMD archive (`mojolearn_core_gfx942_<mode>`) into the same
directory as the core one, with the same `--strip-components=1`, and build: nothing else is set for NVIDIA. AMD is
linked only when you name it: a program that links the core must be started with
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824` on AMD (the languages that open the core at run time set it
for you), so with no name the build links the CPU library and says so in a cargo warning; build with
`MOJOLEARN_LIB_NAME=mojolearn_core_gfx942_identical` and run the program with that variable set. On a Mac the archive
and the formula hold the Metal libraries, so the build links `mojolearn_core_metal_identical`. A crate built on a
machine with no GPU links the CPU library. After unpacking a GPU archive into a directory an earlier build used, run
`cargo clean -p mojolearn-sys` so that the choice is made again.

At run time your program finds the library through rpaths. Cargo lets a crate's build script set them for its own
package only, so add this `build.rs` beside your program's `Cargo.toml`; it writes the directories the build found:

```rust,ignore
fn main() {
    for key in ["DEP_MOJOLEARN_LIB_DIR", "DEP_MOJOLEARN_RUNTIME_LIB_DIR"] {
        if let Ok(dir) = std::env::var(key) {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        }
    }
}
```

Without it, set `LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS) to the library's directory when you run the
program. This crate's own tests and examples have the rpaths.

## Estimators

Each estimator is a struct named as the Python class (`KMeans`, `RandomForestClassifier`, `StandardScaler`, ...).
`builder()` has one setter per parameter of the Python class, named as the parameter in lower case; only the
parameters you set are sent, and every other one takes the Python default. `build()` runs the constructor's checks;
every other check runs at `fit`, as in Python. Any parameter can also be given by name with `set("name", value)`.

Methods are the Python methods: `fit`, `predict`, `transform`, `predict_proba`, `score`, ... A method that takes
sample weights or keywords also has `<method>_with(.., &Options)`:

```rust,no_run
# use mojolearn::{MatrixView, Options, RandomForestClassifier};
# fn main() -> mojolearn::Result<()> {
# let data = vec![0f32; 12]; let x = MatrixView::new(&data, 4, 3)?; let w = vec![1.0f64; 4];
let y: Vec<i64> = vec![10, 10, 20, 20]; // numeric labels: predictions come back as these labels
let mut forest = RandomForestClassifier::builder().n_estimators(50).random_state(Some(1)).build()?;
forest.fit_with(x, &y, &Options::new().sample_weight(&w).keyword("feature_importances", true))?;
let importances = forest.feature_importances_()?;
# Ok(()) }
```

Fitted attributes are methods named as the Python attribute (`coef_()`, `cluster_centers_()`, `classes_()`).
`digest()` gives the fitted digest: 64 hex digits, the same string as Python's `digest_` for the same fit, and the same
on every device in `identical` mode. `warnings()` gives the warnings the last fit left, in Python's words.

On the generic `Estimator` (`as_estimator()`), `present("name")` reads any attribute in the form the library gives it
(a value, a composed object's fields by name, states), `get_params(deep)` gives scikit-learn's `get_params` whole (an
estimator a parameter holds is the one you gave), `attribute_in(name, Layout::ColumnMajor)` reads an attribute as
float64 at its full rank in column-major order, and `attribute_items(name)` counts a list attribute's items. A
composed attribute (a `monitor_`) gives its fields and its parameter values as `Option<FunctionOutput>`, a state map
keyed by another attribute gives `(key, Estimator)` pairs with the keys as text, a dict attribute gives the library's
mapping (`FunctionOutput::Map`), and a fit that returns a result object (STL's `DecomposeResult`) fills it from the fit
itself.

## Data

Inputs are borrowed, never copied by this crate. `MatrixView::new(&data, rows, cols)` is a row-major matrix and
`MatrixView::column_major(..)` a column-major one; a slice or `&Vec` is a vector. X may be `f32`, `f64`, `i32` or
`i64`: a row-major `f32` matrix is read where it lies, and any other type or layout is converted once by the core
library. With the `ndarray` feature, contiguous `ArrayView1` / `ArrayView2` convert with `try_from` (C or Fortran
order, no copy).

A table X (text and categorical columns) is a `Table` of `TableColumn`s, built once with `Table::new(rows,
columns)` and given as `&table` wherever X goes (and as a fit's `eval_set` X through `Options::keyword_array`):
`TableColumn::numbers(&slice)` lends the slice by pointer, `TableColumn::texts(&[Some("a"), None, ..])` lays the
texts out once (a tag and a word per row, the bytes back to back, their offsets; `None` is missing), and
`TableColumn::categorical(&codes, categories)` (codes from 0, negative missing; `.one_based()` for codes from 1) lends
its codes by pointer with its categories as one texts or numbers column. Only GradientBoosting reads text and
categorical columns (its `cat_features`); any other estimator refuses them in words. Lifetime: the table borrows the
caller's slices for as long as it lives, every column is lent for the one call, and the core copies what a fitted
model keeps (its category map).

A one-column `MatrixView::new(&y, n, 1)` is an (n, 1) matrix: a fit whose y is a vector ravels it and leaves a
`DataConversionWarning` in `warnings()`, as scikit-learn does; give a slice for a vector y. `warnings()` also holds a
construction's or a load's warnings until the first fit.

Outputs are a `Matrix<T>` (one `Vec`, row-major), or written into your own buffer by `<method>_into(x,
MatrixViewMut)`, in its element type and layout, with no allocation.

Labels: a regressor takes numbers; a classifier takes numeric labels (`f32`, `f64`, `i32` or `i64`: the core keeps
`classes_` and predicts the labels back), text labels, or class codes 0 .. classes-1 with `Target::codes`. Text labels
are packed once into a `PackedText` and passed by reference; `classes_` is in Python's order (by code point) and a
prediction gives `TextLabels`, which read each row's label from `classes_` without copying it:

```rust,no_run
# use mojolearn::{Labels, MatrixView, PackedText, RandomForestClassifier};
# fn main() -> mojolearn::Result<()> {
# let data = vec![0f32; 12]; let x = MatrixView::new(&data, 4, 3)?;
let y = PackedText::new(&["cat", "cat", "dog", "dog"])?;
let mut forest = RandomForestClassifier::builder().random_state(Some(1)).build()?;
forest.fit(x, &y)?;
if let Labels::Text(predicted) = forest.predict(x)? {
    let first: Option<&str> = predicted.get(0);
    println!("{first:?} {:?}", predicted.to_vec());
}
let accuracy = forest.score(x, &y)?;
# Ok(()) }
```

## Saving a model

`to_saved_state()` gives the fitted state as plain data (its blocks, the parameters it was made with and, for a
classifier, its `classes_`); `restore_state(&saved)` makes the fitted model again. `to_bytes()` gives the library's
state bytes themselves, which name their class: `from_bytes()` reads that class from them, so any process restores them
without being told the class, on a machine of the same byte order, with a library of the same version. A type's own
`restore_state` refuses the state of another class.

```rust,no_run
# use mojolearn::{KMeans, MatrixView, SavedState};
# fn main() -> mojolearn::Result<()> {
# let data = vec![0f32; 12]; let x = MatrixView::new(&data, 4, 3)?;
let mut model = KMeans::builder().n_clusters(2).build()?;
model.fit(x)?;
let bytes = model.to_saved_state()?.to_bytes()?;
let again = KMeans::restore_state(&SavedState::from_bytes(&bytes)?)?;
# Ok(()) }
```

## Errors

Every call returns `mojolearn::Result`. An error carries the core's whole text (`"ValueError: ..."`) and its class
word as `ErrorKind` (`ValueError`, `TypeError`, `AttributeError`, ...; `Other("Error")` for a text that names no
class), its named fields (`field("source")`) and, for a model import, the constructs it refused (`problems()`), each
as the library parts the refusal. Nothing panics on a refused value.

## Threads

An estimator may move to another thread (`Send`) and is used from one thread at a time (never `Sync`). Families the
core marks as free-threaded run on several threads at once; the calls of any other family are serialized by the crate,
one family at a time (two families run at once). Constructions, drops, attribute and method lookups and reading a
function's description run on any thread at once; calls of the public functions are serialized. An estimator given to
another as a nested value may be fitted, called or dropped on another thread meanwhile: the crate makes the two wait
for each other.

## Devices and modes

The linked library serves one device and numeric mode; `mojolearn::column()` says which. An estimator's `device`
and `numeric_mode` parameters take that column's values; another device is refused in words naming the library that
serves it.

## Functions and constants

The public functions are in `mojolearn::functions`, one module per Python module: a function takes its required
arrays and parameters and returns a call builder for the optional ones; `call()` runs it and gives its outputs by
name. The public constants are in `mojolearn::constants`, one module per Python module
(`mojolearn::constants::astro::GM_EARTH`).
