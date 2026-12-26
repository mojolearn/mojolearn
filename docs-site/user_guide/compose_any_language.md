# Compose models in any language

Everything in [Compose your own models](custom_models.md) is part of the core library, so a model built from
Mojolearn's parts is built the same way from every language package (see [Language packages](language_packages.md))
and keeps the same bits: pipelines and meta-estimators, sessions and captured programs, `Sequential` models with
their layers, optimizers and learning-rate schedules, and the transformer and Mamba blocks.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Estimators inside estimators

A parameter that takes an estimator takes a model of your language: a meta-estimator holds it and clones it
where scikit-learn does.

```matlab
m = mojolearn.BaggingRegressor('estimator', mojolearn.Ridge(), 'n_estimators', 10, 'random_state', 0);
m.fit(X, y);
```

`GridSearchCV`, `RandomizedSearchCV`, `VotingClassifier`, `StackingClassifier`, `BaggingClassifier`,
`OneVsRestClassifier`, `CalibratedClassifierCV` and the other meta-estimators take their estimators the same
way; a list of named steps is a list of (name, model) pairs in the language's own form.

## Sessions, programs and layers

`Session` holds device tensors and the operations that combine them, with gradients; `Program` is a captured
sequence of a session's operations that can be fitted, saved and loaded; `Sequential` builds a model layer by
layer; the optimizers (`SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adamax`, `NAdam`, `Lion`, `Adafactor`,
`LAMB`) and schedules (`StepLR`, `ExponentialLR`, `OneCycleLR`, `ConstantWithWarmupLR`, `WarmupLinearLR`,
`WarmupCosineLR`; and for `Sequential.configure` PyTorch's `ConstantLR`, `MultiStepLR`, `CosineAnnealingLR`,
`CosineAnnealingWarmRestarts`, `LinearLR`, `PolynomialLR`, `CyclicLR` and `ReduceLROnPlateau`) train them; `TransformerBlock` and `Mamba1Block`, `Mamba2Block` and `Mamba3Block` are the
sequence blocks with their decode sessions and states. Each is a class with the same methods in every package.

User code enters a model only as data or as a captured program: the core never calls back into your language.
A loss, an objective or a recurrent cell of your own is written as session operations and captured, and then runs
in the core on every device.

## Scientific functions in a session

Every function of the library runs on a session's tensors under the name its reference library gives it, with its
arguments in the reference's order or by its names and a tensor wherever it takes an array. The core reads the name and
places the arguments, so the call means the same in every package. Below, `s` is a session and `x` one of its tensors.

Python, Julia, R, MATLAB and C++ name the function on the session:

```python
spec = s.fft.rfft(x)
peaks, heights = s.signal.find_peaks(power, height=0.5)
```

```julia
spec = s.fft.rfft(x)
peaks, heights = s.signal.find_peaks(power; height = 0.5)
```

```r
spec <- s$fft$rfft(x)
found <- s$signal$find_peaks(power, height = 0.5)   # found$peaks, found$peak_heights
```

```matlab
spec = s.fft.rfft(x);
[peaks, heights] = s.signal.find_peaks(power, 'height', 0.5);
```

```cpp
#include <mojolearn/session_functions.hpp>

std::int64_t spec = s.fft().rfft(x);
auto found = s.signal().find_peaks(power, {}, {{"height", 0.5}});
std::int64_t heights = found.at("peak_heights");
```

In Rust, Go and Lean the function is the package's own, given a tensor in an array's place:

```rust
use mojolearn::{functions::{fft, signal}, SessionTensor};

let spec = fft::rfft(SessionTensor(x)).call_in(&s)?;
let found = signal::find_peaks(SessionTensor(power)).keyword("height", 0.5).call_in(&s)?;
let heights = found.get("peak_heights");
```

```go
spec, err := mojolearn.FftRfft(s.TensorOf(x), nil)
found, err := mojolearn.SignalFindPeaks(s.TensorOf(power), mojolearn.With("height", mojolearn.Float(0.5)))
heights, ok := found.Get("peak_heights")
```

```lean
let spec ← Fft.rfft x
let found ← Signal.findPeaks power (height := 0.5)
let heights := found.field? "peak_heights"
```

A function that is given no tensor, such as `signal.butter`, is told its session with `InSession(s)` in Go and
`(kwargs := s.here)` in Lean.

In Mojo a function is called by the constant of its path, in a session as anywhere else:

```mojo
var args = TreeValue()
args.dict(1)
args.text_value("x")
args.tensor(x)
var words = List[Int64]()
var spec = s.function(words, List[MemberMatrix](), function=String(FN_FFT_RFFT), arguments=Value(args.value()))
```

One output is the tensor itself in Python, Julia, R, MATLAB, C++ and Lean; several come back with their names. A sparse
matrix of a session's tensors is `ops.SparseTensor` in Python, `sparse_tensor` in Julia, R and MATLAB,
`Value::sparse_tensor` in C++ and Rust, `SparseTensor` in Go and `Value.sparseTensor` in Lean. From C, the method
`function` takes the arguments as JSON text in which `{"@input": i}` is tensor `i` of `inputs`.

An array of your own goes where a tensor goes, in the form the package takes arrays in, and keeps its type:
`s.fft.rfft(np.array([1.0, 2.0, 3.0]))`. Make a large one, or one that several calls read, a tensor of the session.

## Estimators in a session

An estimator is made in a session by its class's name with its own arguments. Its methods take the session's tensors and
answer tensors, and its fitted attributes are tensors:

```python
pca = s.PCA(n_components=3)
pca.fit(x)
z = pca.transform(x)
axes = pca.components_
```

```julia
pca = s.PCA(; n_components = 3)
pca.fit(x)
z = pca.transform(x)
axes = pca.components_
```

```r
pca <- s$PCA(n_components = 3)
pca$fit(x)
z <- pca$transform(x)
axes <- pca$components_
```

```matlab
pca = s.PCA('n_components', 3);
pca.fit(x);
z = pca.transform(x);
axes = pca.components_;
```

```cpp
mojolearn::PCA::Params params;
params.n_components = 3;
auto pca = s.make<mojolearn::PCA>(params);
pca.fit(x);
std::int64_t z = pca.transform(x);
std::int64_t axes = pca.attribute("components_");
```

```rust
let mut pca = s.make(PCA::builder().n_components(3))?;
pca.fit([SessionTensor(x)])?;
let z = pca.transform([SessionTensor(x)])?;
let axes = pca.attribute("components_")?;
```

```go
pca, err := mojolearn.PCAIn(s, mojolearn.PCAParams{NComponents: mojolearn.Some(mojolearn.Int(3))})
_, err = pca.Fit(s.TensorOf(x))
z, err := pca.Transform(s.TensorOf(x))
axes, err := pca.Attribute("components_")
```

```lean
let pca ← PCA.newIn s { nComponents := 3 }
let _ ← pca.fit #[x]
let z ← pca.transform #[x]
let axes ← pca.attribute "components_"
```

```mojo
var settings = TreeValue()
settings.dict(1)
settings.text_value("n_components")
settings.integer(3)
var pca = SessionEstimator(s, "PCA", Value(settings.value()))
_ = pca.call(s, "fit", [x])
var z = pca.call(s, "transform", [x])
var axes = pca.attribute(s, "components_")
```

Arguments go by position in the reference's order or by name: `s.KMeans(4)`, `model.fit(x, y, weights)`. An estimator of
the session may be a setting of another, `s.GridSearchCV(s.Ridge(), {"alpha": [0.1, 1.0]})`; it goes there as it is, a
fitted one with its fit. A data frame keeps its columns' names: `model.feature_names_in_` and
`model.get_feature_names_out()` answer them.

[Build your own model](autograd.md#scientific-functions-in-a-session) describes what the functions answer, which have
gradients, and how a captured program holds them.

## Recipes

A recipe is a JSON file that says what to build, on which data, and what to compare. Every language runs the
same recipe through the core's `verification.recipe`:

```json
{
  "format": "mojolearn.recipe.v1",
  "model": {"sequential": {"numeric_mode": "identical", "input_shape": [4, 3],
                           "layers": [["linear", 6], ["tanh"], ["flatten"], ["linear", 1]],
                           "configure": {"loss": ["MSELoss"], "optimizer": ["SGD", {"lr": 0.01}]}}},
  "seed": 0,
  "fit": {"epochs": 2, "batch_size": 8, "shuffle": false},
  "data": {"generator": "sequence", "args": {"rows": 16, "test_rows": 4, "shape": [4, 3], "seed": 7}},
  "outputs": {"digest": true, "parameters": true, "predict": {"method": "predict", "on": "test"}}
}
```

```r
verification$recipe("fit.json", record_out = "first.json")  # on the first machine
verification$recipe("fit.json", against = "first.json")     # on the second, in any language
```

```python
import mojolearn as ml
ml.verification.recipe("fit.json", against="first.json")
```

The core builds the model, fits it from scratch on the recipe's data (a built-in generator, or an `.npz` file
named by its SHA-256), and compares the fitted digest, the parameters and the predictions with the record. A
recipe names either a `Sequential` (its layers and its `configure` loss, optimizer and schedule) or any estimator and its parameters. See
[Verify on your hardware](verify.md#verify-your-own-model).
