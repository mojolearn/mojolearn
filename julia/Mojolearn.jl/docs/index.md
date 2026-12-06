# Mojolearn for Julia

Mojolearn for Julia gives you the estimators and functions of the Mojolearn core with Julia's conventions. In
`identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Models

Every estimator is a type named as its Python class, made with keywords:

```julia
using Mojolearn
model = RandomForestClassifier(n_estimators = 50, random_state = 1)
```

A keyword you do not pass keeps the estimator's default; `nothing` is Python's `None` (`max_depth = nothing`). Each
estimator's docstring (`?KMeans`) lists its keywords, defaults, methods and fitted
attributes. An invalid value is refused with a `MojolearnError` whose text is the reference API's message, at the
point the reference API refuses it: when the model is made, or at `fit!`.

## Fit, predict, transform

```julia
fit!(model, X, y)                    # returns the model
predict(model, Xnew)
predict_proba(model, Xnew)           # one column per class, in the order of model.classes_
score(model, Xtest, ytest)
labels = fit_predict!(KMeans(n_clusters = 4), X)
```

`X` is a matrix with one row per sample and one column per feature. The positional arguments are the reference
API's, in its order: `X`, then `y` (`fit!(KMeans(), X)` and `fit!(KMeans(), X, y)` both work, as `KMeans.fit(X, y=None)`
does; a model that needs `y` and is given none is refused with the reference API's message). `sample_weight = w` is a
keyword of `fit!` (and of `score` where the estimator takes weights). Further keywords of `fit!` are the fit method's
(`fit!(forest, X, y; feature_importances = true)`).

## Labels

A classifier takes numeric or text class labels.

- Numbers: `Float32`, `Float64`, `Int32` and `Int64` labels are read where they are and come back from `predict` in
  the same type; labels of another numeric type are read as `Int64` (integers, `Bool`) or `Float64`.
- Text: a vector of strings, `Symbol`s or `Char`s. `predict` returns a `Vector{String}`, and `score` takes the same
  kind of labels. The classes are sorted as Python sorts strings (by code point: `"B" < "a" < "b"`), so
  `model.classes_` and the fitted model are those of the reference API for the same labels. A label cannot contain the
  NUL character. For other label types (a categorical vector, say) pass `string.(y)`.

`model.classes_` lists the classes in sorted order; `predict_proba` has one column per class in that order.

## Data in and out

A `Matrix{Float32}`, `Matrix{Float64}`, `Matrix{Int32}` or `Matrix{Int64}` is read where it is, without a copy: a
plain matrix, a view of whole columns, or the transpose of a matrix (`PermutedDimsArray(M, (2, 1))`). Any other
matrix (another element type, a view with gaps between rows) is copied once into a `Matrix` first. Outputs are new
Julia arrays: a vector for one value per row, a matrix otherwise.

## Fitted attributes

```julia
model.coef_                          # the same as attribute(model, :coef_)
model.n_features_in_
```

## Parameters, saving

```julia
set_params!(model; n_clusters = 5)   # before fit!
get_params(model, :n_clusters)
saved = save_state(model)            # plain Julia data
model2 = restore_state(saved)
```

## The device and mode

`mojolearn_column()` says which device and numeric mode the loaded library runs: `device` (`:cpu` or `:gpu`),
`vendor` and `numeric_mode` (`:identical` or `:fast`). Every model runs there. `fitted_digest(model)` is the identity
digest of a fitted model, the same string the Python package gives for the same fit.

## Resources and threads

A model's native state is freed when the model is garbage collected, or at once with `close(model)`; a closed model
refuses every call. Calls of one model from several tasks run one after the other, and `close(model)` waits for a
call in flight. Different models may be used from different threads at once: models are made and freed concurrently,
and the package itself runs one call at a time for the estimators (and the functions) whose native code is not safe to
run concurrently. While a model is being made from a nested model, do not close or fit that nested model from another
task; once it is made, the nested model may be closed (its settings were copied).
