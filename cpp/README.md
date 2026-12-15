# Mojolearn for C++

Mojolearn is in beta. A header-only C++17 library (it also builds as C++20 and C++23) over Mojolearn's C library, `libmojolearn_core`.
Every estimator is a class with the scikit-learn names you know: its parameters, methods and fitted attributes. It
depends on nothing but the standard library and the core library.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. `fitted_digest()` is the identity
digest of a fitted model, the same string on every column.

## Example

```cpp
#include <mojolearn/estimators.hpp>
#include <iostream>
#include <vector>

int main() {
    std::vector<double> X = {0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10};  // 6 rows x 2 features, row-major
    mojolearn::KMeans::Params params;
    params.n_clusters = 2;
    params.random_state = 0;
    mojolearn::KMeans km(params);
    km.fit(mojolearn::MatrixView<const double>(X, 6, 2));
    mojolearn::Matrix<std::int32_t> labels = km.predict(mojolearn::MatrixView<const double>(X, 6, 2));
    std::cout << labels(0, 0) << " " << labels(5, 0) << " " << km.fitted_digest() << "\n";
}
```

## Installing

The adapter is header-only and comes with the library, as a CMake package: install the library with Homebrew
(`brew install mojolearn/tap/mojolearn`, macOS on Apple silicon and Linux on x86-64) or unpack the release's native
archive (`mojolearn-<version>-<platform>.tar.gz`, a file of the GitHub release) into a directory of your own:

```sh
mkdir -p "$HOME/mojolearn"
tar -xzf mojolearn-<version>-<platform>.tar.gz -C "$HOME/mojolearn" --strip-components=1
```

Then, in your project:

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_program LANGUAGES CXX)
find_package(mojolearn REQUIRED)    # or find_package(mojolearn X.Y.Z REQUIRED): that major and minor, not older
add_executable(my_program main.cpp)
target_link_libraries(my_program PRIVATE mojolearn::cpp)
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/mojolearn"     # or "$(brew --prefix mojolearn)"
cmake --build build
```

`mojolearn::cpp` carries the include directories (`include/` with `mojolearn_core.h` and `include/mojolearn/`), the
core library, the threads library and the library's directory as the program's run-time search path, so the program
runs with no `DYLD_LIBRARY_PATH` or `LD_LIBRARY_PATH`. No checkout is needed.

**Which library.** A program runs every model on the column of the ONE core library it links (`mojolearn::column()`
says which device, vendor and numeric mode). It is chosen when the project is configured, on the machine that
configures it, by the library choice program the package keeps beside the libraries (`lib/mojolearn_select`, the rule
every adapter uses): the `identical` library of the GPU present there when that library is installed, else the CPU
library. For a GPU on Linux, unpack the release's NVIDIA archive (`mojolearn-nvidia-<version>-<platform>.tar.gz`) or
AMD archive into the same directory as the core one, with the same `--strip-components=1`; nothing else is set for
NVIDIA. AMD is linked only when named: a program that links the core must be started with
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824` on AMD (the languages that open the core at run time set it
for you), so with no name the configure links the CPU library there and says so in a warning; configure with
`MOJOLEARN_LIB_NAME=mojolearn_core_gfx942_identical` and run the program with that variable set. On a
Mac the archive and the formula hold the Metal libraries. A project configured on a machine with no GPU links the CPU
library; after adding a GPU archive, configure a new build directory. `MOJOLEARN_LIB_NAME` (in the environment)
names another library and wins: `mojolearn_core` for the CPU, `mojolearn_core_<target>_identical` or `_fast` for a
GPU. `MOJOLEARN_CAPI_DIR`, `MOJOLEARN_LIB_DIR` and `MOJOLEARN_RUNTIME_LIB_DIR`, when set, take the place of the
package's own directories.

## Building from a checkout

Point CMake at the core's C API and library (the same variables the R package uses), then add the directory:

```sh
export MOJOLEARN_CAPI_DIR=<repo>/src/capi
export MOJOLEARN_LIB_DIR=<repo>/build/capi
export MOJOLEARN_RUNTIME_LIB_DIR=<repo>/.pixi/envs/default/lib   # libKGENCompilerRTShared, libAsyncRTMojoBindings
cores=$(getconf _NPROCESSORS_ONLN)   # macOS and Linux alike
cmake -S cpp -B build/cpp && cmake --build build/cpp -j "$cores" && ctest --test-dir build/cpp -j "$cores"
```

```cmake
add_subdirectory(path/to/cpp)
target_link_libraries(my_program PRIVATE mojolearn::cpp)
```

The library is chosen as above (`<repo>/build/capi/mojolearn_select`, which `tools/ops/capi_build.sh` builds beside the
libraries). `cpp/cmake/` holds the installed package's files; `cpp/CMakeLists.txt` and the package share one target
body (`cpp/cmake/mojolearn_target.cmake`).

## Using it

- **Parameters.** `Estimator::Params` has one field per Python parameter, in Python's order. A field you leave unset is
  not sent, so the default is the library's. The C++ type of a value is its Python type: `3` is an int, `3.0` a float,
  `"auto"` a str, `mojolearn::none` is None, `mojolearn::Value::numbers({0.0, 1.0})` a tuple of numbers,
  `Value::tuple({"localhost", 8080})` a tuple of values of any kind, `Value::list({...})` a list and
  `Value::map({{"k", 1}})` a dict (`digest(value)` takes any of them). An invalid value is
  refused with the same message Python gives, at the same point (the constructor or `fit`). With C++20 you can write
  `KMeans km({.n_clusters = 2})`.
- **Estimators as values.** A model is passed as a value as it is (`Value(km)`); a list of steps is
  `Value::estimators({{"scale", scaler}, {"skip", mojolearn::drop_step}})`, where `mojolearn::drop_step` and
  `mojolearn::passthrough_step` are Python's `'drop'` and `'passthrough'` (named so that a parameter called `drop`,
  as OneHotEncoder's, keeps its own name).
- **Data in.** Any `const Input&` takes a `std::vector`, a `std::array`, a `std::span`, a `mojolearn::Matrix` or a
  `MatrixView` (a pointer with its rows, columns and layout), of `float`, `double`, `int32_t` or `int64_t`, row-major
  or column-major. Nothing is copied: a float32 row-major matrix is read as it is, and any other element type or
  layout is converted once inside the library.
- **Results out.** `predict`, `transform` and the other methods return a `mojolearn::Matrix<T>`, one allocation, in
  the element type you ask for (`km.transform<double>(X)`); by default the model's own. Its size is the library's
  answer for the call. Or pass your own writable view of that size as the second argument (`scaler.transform(X, out)`):
  it is written in place, in its element type and layout, and it may be `X`'s own buffer.
- **Arguments in Python's order.** `km.fit(X)`, `km.fit(X, {}, weights)`: the positional arguments are Python's, so
  KMeans' `y` (ignored, as in Python) comes before `sample_weight`.
- **Labels.** A classifier takes numeric labels (`std::vector<double>`, `std::vector<int64_t>`, ...), predicts them
  back and lists them in `classes_()`. It takes text labels too (`std::vector<std::string>`, or a
  `mojolearn::TextLabels` you pack once and reuse): `classes_text()` lists the classes in Python's order (sorted by
  code point), `predict_text(X)` returns the predicted texts, `score(X, texts)` scores against texts, and `predict(X)`
  returns each row's class index into `classes_text()`.
- **Saving.** `model.save_model("model.bin")` writes the same model file Python's `save` writes (Python loads it, and a file
  Python saved loads here): `auto km = mojolearn::load<mojolearn::KMeans>("model.bin")`, or
  `mojolearn::load("model.bin")` for an `Estimator` of the file's own class; `save_bytes()` / `load_bytes` keep it in
  memory, and
  `mojolearn::model_format(bytes)` names its format. `mojolearn::SavedModel saved = model.save_blob();` holds that same
  model file where the estimator has one, and otherwise (an estimator Python's `save` does not cover) every fitted
  block and the classes; `restore(saved)` on a model of the same estimator brings either back.
- **Parameters after construction.** `model.set_params({{"alpha", 0.5}})` (a fitted model keeps its fit),
  `model.get_param("alpha")` (a `Value`; a list's elements in `elements()`, `exact()` or `items()`),
  `model.get_params()` (every parameter in one `Outputs`, by name; `get_params(true)` for deep=True), and
  `model.clone()` (a new unfitted model with the same parameters; `clone<mojolearn::KMeans>()` for the typed class).
  A `SavedModel`'s `estimator` is the class its blob holds.
  `Value::integers({...})` passes exact 64-bit integers and `Value::texts({...})` a list of texts. An array given to a
  constructor or to `set_params` is lent to the library, not copied: the model shares its buffer until it is freed.
- **Several outputs.** A method with several or data-sized outputs (`nn.kneighbors(X)`, `pls.transform(X, Y)`,
  `gmm.sample()`, `kfold.get_n_splits()`) returns `mojolearn::Outputs`, read by name in Python's order:
  `out.array("distances")`, `out.scalar("n_splits")`, `out.texts("names")`, `out[0]`. A splitter's `split(X)` returns
  its (train, test) splits as `std::vector<mojolearn::Split>` (`s.train()`, `s.test()`: int64 row indices); a lazy
  split (`LeavePOut`) returns a `Windows` walked with `next(std::vector<Split> &)`. Methods without `X` take none
  (`tree.get_depth()`); Python's `len(grid)`, `iter`, `grid[i]` and `obj(...)` are `size()`, `items()`, `at(i)` and
  `operator()`. `get_feature_names_out()` returns a `std::vector<std::string>`.
- **Array keywords.** `exog`, `lengths` and a partial fit's `classes` are arguments of the method (`Value::array`,
  `Value::integers`, `Value::texts`); a function's `out=` is a pointer to your own `Output`.
- **More of a fitted model.** `training_digest()` beside `fitted_digest()`; `runtime_numeric_mode()` and `runtime_vendor()` (Python's
  `numeric_mode_used()` and `vendor_used()`);
  an attribute whose shape a setting decides (`covariances_`) as a `mojolearn::AnyArray` of its run-time shape; an
  estimator held by a model (`best_estimator_`) as new models you own, each of its own class.
- **Element types of functions.** A function's arrays also take `std::uint8_t`, `std::uint32_t`, `std::int8_t`,
  `std::complex<float>` and `std::complex<double>`, and a datetime X is `Input::datetimes(time_points)`.
- **Sparse X.** `mojolearn::SparseMatrix::csr(rows, cols, data, indices, indptr, nnz)` (or `csc`, `coo`) passes your
  arrays as they are, where the method takes a sparse X (UMAP with `metric='precomputed'`).
- **Table X.** An X with text or categorical columns is a `mojolearn::Table(rows, columns)` of
  `mojolearn::TableColumn`s, given wherever X goes (and as a fit's `eval_set` X keyword array):
  `TableColumn::numbers(vector)` lends the vector by pointer, `TableColumn::texts(strings, missing)` (or a vector of
  `std::optional<std::string>`) is laid out once (a tag and a word per row, the bytes back to back, their offsets), and
  `TableColumn::categorical(codes, categories, one_based)` (codes from 0, negative missing; `one_based` for codes
  from 1) lends its codes by pointer with its categories as one texts or numbers column. Only GradientBoosting reads
  text and categorical columns (its `cat_features`); any other estimator refuses them in words. Lifetime: the table
  and the vectors it borrows outlive the call (a temporary table lives until the call returns); every column is lent
  for that one call, and the library copies what a fitted model keeps (its category map).
- **A matrix y.** A one-column `MatrixView` y is an (n, 1) matrix: a fit whose y is a vector ravels it with a
  `DataConversionWarning` (to the warning handler and `warnings()`), as scikit-learn does; pass a `std::vector` for a
  vector y. A construction's or a model file's warnings reach the handler too.
- **Sparse answers.** A method's answer for a sparse X is a `mojolearn::SparseResult` whose `data`, `indptr` and
  `indices` are `mojolearn::AnyArray` in the library's own element types (`data` float32 or float64, `indptr` /
  `indices` int32 or int64): check `dtype()` and read them with `data<T>()` of that type. They are not widened to
  `double` / `std::int64_t` (one copy from the library, nothing converted element by element). When
  `same_structure` is true the answer keeps X's structure: `indptr` and `indices` are empty and `data` is in X's
  stored order.
- **Keywords of a method** go by name: `forest.fit(X, y, {}, {{"feature_importances", true}})`.
- **Fitted attributes** are methods of the same name (`km.cluster_centers_()`), `attribute<T>("name")` reads any
  of them by name, and `present("name")` gives any attribute's whole answer as Python presents it, in one `Outputs`.
- **Errors** are `mojolearn::Error` (a `std::runtime_error`): `what()` is the library's message and `kind()` its
  Python class (`"ValueError"`, `"TypeError"`, ...; `"Error"` when the message names none); `fields()` holds the named
  values a refusal carries (an import refusal's `"source"`) and `problems()` the constructs an import refused.
- **Warnings** a fit raises are kept in `warnings()` and printed to stderr as Python prints them; change that with
  `mojolearn::set_warning_handler`. A function's (or a method's) warnings are on its `Outputs::warnings()` and go to
  the same handler.
- **Datetimes and callables as parameters.** `mojolearn::Value::datetimes(time_points)` where Python takes datetimes
  (ProphetForecaster's `changepoints`); `mojolearn::Value::callable("name")` where Python takes a callable: the library
  never calls back into your program and refuses it with the native alternative in its message.
- **Estimators a function returns** (`pharmacometrics.from_nmtran`, ...) are new models you own:
  `outputs.take_models("name")`.
- **Lifetime.** A model owns its native state: it frees it when destroyed, it can be moved but not copied, and a
  moved-from model is empty. `release()` frees it early. The runtime's own helpers (`release`, `member_family`,
  `estimator_name`, `runtime_vendor`, `runtime_numeric_mode`, `save_model`, `save_blob`) take names no Python method
  takes, so a class's own `reset`, `save`, `vendor_used` or `family` is always Python's.
- **Threads.** Use a model from one thread at a time. Different models may run on different threads at once: the
  estimators that allow it run in parallel, and the library makes the others take turns (one call at a time per
  process, whatever their family), as it does for functions. Do not fit, reset or destroy a model on one thread
  while another thread is constructing a model that holds it as a parameter.
- **Any estimator by name:** `mojolearn::Estimator m("Ridge", {{"alpha", 0.5}}); m.fit(X, y);
  m.call<double>("predict", X)`.
- **Functions and constants** of a module are in its namespace: `mojolearn::astro::GM_EARTH`.
