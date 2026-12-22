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
