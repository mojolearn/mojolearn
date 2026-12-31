# What each operation can do

Written by `python3 tools/ops/capability_coverage.py` from the catalog; every run writes it whole. The names behind the
counts of `owed` and `rule_unnamed` are in `capability_coverage.tsv`.

|  | operations | composable | program_capturable | differentiable | rule_unnamed | none_defined | owed | optimizer_declared | fits_on_device | verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 4950 | 4794 (97%) | 4747 (96%) | 3262 (66%) | 478 (10%) | 928 (19%) | 282 (6%) | 0 (0%) | 374 (8%) | 4936 (100%) |
| estimators | 601 | 590 (98%) | 462 (77%) | 338 (56%) | 0 (0%) | 231 (38%) | 32 (5%) | 0 (0%) | 174 (29%) | 601 (100%) |
| functions | 4349 | 4204 (97%) | 4285 (99%) | 2924 (67%) | 478 (11%) | 697 (16%) | 250 (6%) | 0 (0%) | 200 (5%) | 4335 (100%) |

- `operations`: every public function and estimator
- `composable`: a call of a Session, or a member of another estimator
- `program_capturable`: a saved Program can hold a call of it
- `differentiable`: a gradient passes in arguments that are named
- `rule_unnamed`: it has a derivative rule, and nothing names the arguments it serves
- `none_defined`: it has no derivative, and why is said
- `owed`: its derivative is defined and its rule is not written
- `optimizer_declared`: the planner of a Program is told what a call of it reads and keeps
- `fits_on_device`: a verify test counts no copy to or from the device
- `verified`: at least one verify test runs it

`operations` is the sum of `differentiable`, `rule_unnamed`, `none_defined` and `owed`.

## Why no derivative is defined

| reason | operations | what it says |
| --- | ---: | ---: |
| `integer` | 179 | what it answers, or all it could be differentiated in, is whole numbers, categories or places |
| `decision` | 160 | it answers a decision or a verdict: constant between the values at which it changes |
| `order` | 93 | it answers through a sort order or a nearest-first search: constant between two orders |
| `draw` | 187 | it answers a random draw |
| `text` | 178 | it answers text, an object or a container, or it declares what another operation runs |
| `undefined` | 131 | no derivative is defined: it takes no real number, or its answer is no function of what it takes |

## By domain, the most owed first

| domain | operations | composable | program_capturable | differentiable | rule_unnamed | none_defined | owed | optimizer_declared | fits_on_device | verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `signal` | 201 | 193 | 201 | 71 | 2 | 35 | 93 | 0 | 13 | 201 |
| `stats` | 2721 | 2709 | 2721 | 2114 | 334 | 237 | 36 | 0 | 5 | 2721 |
| `special` | 323 | 323 | 323 | 231 | 23 | 40 | 29 | 0 | 3 | 323 |
| `integrate` | 32 | 20 | 32 | 7 | 0 | 2 | 23 | 0 | 11 | 32 |
| `linalg` | 118 | 117 | 117 | 72 | 2 | 27 | 17 | 0 | 29 | 118 |
| `mojolearn` | 143 | 128 | 129 | 56 | 1 | 77 | 9 | 0 | 52 | 142 |
| `interpolate` | 60 | 29 | 60 | 50 | 1 | 1 | 8 | 0 | 7 | 60 |
| `spatial` | 45 | 38 | 45 | 8 | 18 | 11 | 8 | 0 | 5 | 45 |
| `cluster` | 60 | 60 | 60 | 25 | 0 | 29 | 6 | 0 | 21 | 60 |
| `model_selection` | 34 | 34 | 34 | 7 | 0 | 21 | 6 | 0 | 11 | 34 |
| `ndimage` | 74 | 74 | 74 | 48 | 1 | 19 | 6 | 0 | 7 | 74 |
| `geostat` | 5 | 5 | 5 | 1 | 0 | 0 | 4 | 0 | 2 | 5 |
| `neuralops` | 16 | 16 | 16 | 12 | 0 | 0 | 4 | 0 | 1 | 16 |
| `conformal` | 14 | 13 | 14 | 4 | 1 | 6 | 3 | 0 | 3 | 14 |
| `fft` | 39 | 39 | 39 | 34 | 0 | 2 | 3 | 0 | 4 | 39 |
| `sparse` | 88 | 80 | 86 | 35 | 31 | 19 | 3 | 0 | 16 | 88 |
| `statespace` | 4 | 4 | 4 | 1 | 0 | 0 | 3 | 0 | 0 | 4 |
| `compose` | 4 | 3 | 4 | 1 | 0 | 1 | 2 | 0 | 1 | 4 |
| `dae` | 4 | 4 | 4 | 1 | 1 | 0 | 2 | 0 | 2 | 4 |
| `multioutput` | 4 | 4 | 4 | 2 | 0 | 0 | 2 | 0 | 4 | 4 |
| `seqmc` | 8 | 8 | 2 | 0 | 0 | 6 | 2 | 0 | 2 | 8 |
| `calibration` | 2 | 2 | 2 | 1 | 0 | 0 | 1 | 0 | 1 | 2 |
| `causal` | 16 | 16 | 16 | 8 | 0 | 7 | 1 | 0 | 8 | 16 |
| `dde` | 2 | 2 | 2 | 1 | 0 | 0 | 1 | 0 | 2 | 2 |
| `feature_extraction` | 14 | 14 | 14 | 4 | 0 | 9 | 1 | 0 | 0 | 14 |
| `frozen` | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| `gaussian_process` | 16 | 16 | 16 | 15 | 0 | 0 | 1 | 0 | 2 | 16 |
| `impute` | 4 | 4 | 4 | 1 | 0 | 2 | 1 | 0 | 1 | 4 |
| `inspection` | 2 | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 1 | 2 |
| `isotonic` | 3 | 3 | 3 | 0 | 1 | 1 | 1 | 0 | 0 | 3 |
| `lowbit` | 9 | 9 | 9 | 0 | 0 | 8 | 1 | 0 | 0 | 9 |
| `preprocessing` | 29 | 29 | 29 | 18 | 0 | 10 | 1 | 0 | 11 | 29 |
| `sde` | 3 | 3 | 3 | 1 | 0 | 1 | 1 | 0 | 2 | 3 |
| `survx` | 8 | 8 | 8 | 5 | 0 | 2 | 1 | 0 | 4 | 8 |
| `adapters` | 16 | 8 | 8 | 0 | 0 | 16 | 0 | 0 | 0 | 16 |
| `astro` | 28 | 28 | 28 | 28 | 0 | 0 | 0 | 0 | 0 | 28 |
| `base` | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| `bayes` | 13 | 13 | 5 | 4 | 0 | 9 | 0 | 0 | 1 | 13 |
| `catalog` | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 5 |
| `chem` | 6 | 6 | 6 | 0 | 0 | 6 | 0 | 0 | 1 | 6 |
| `covariance` | 16 | 16 | 16 | 15 | 0 | 1 | 0 | 0 | 4 | 16 |
| `cross_decomposition` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 3 | 4 |
| `cross_vendor` | 6 | 6 | 6 | 1 | 0 | 5 | 0 | 0 | 1 | 6 |
| `datasets` | 23 | 20 | 20 | 0 | 0 | 23 | 0 | 0 | 1 | 23 |
| `decomposition` | 20 | 20 | 20 | 18 | 0 | 2 | 0 | 0 | 6 | 20 |
| `density` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 |
| `diagnostics` | 3 | 1 | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 3 |
| `discriminant_analysis` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 2 |
| `dummy` | 2 | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 2 | 2 |
| `ecg` | 6 | 6 | 6 | 2 | 0 | 4 | 0 | 0 | 1 | 6 |
| `embedding` | 2 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| `ensemble` | 24 | 24 | 24 | 6 | 0 | 18 | 0 | 0 | 18 | 24 |
| `exporters` | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| `feature_selection` | 17 | 17 | 17 | 15 | 0 | 2 | 0 | 0 | 6 | 17 |
| `image` | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 1 | 3 |
| `importers` | 2 | 1 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| `kernel_approximation` | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 1 | 5 |
| `kernel_methods` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 |
| `language_model` | 7 | 7 | 7 | 0 | 0 | 7 | 0 | 0 | 0 | 7 |
| `linear_model` | 45 | 45 | 45 | 45 | 0 | 0 | 0 | 0 | 18 | 45 |
| `lm_corpus` | 5 | 5 | 4 | 0 | 0 | 5 | 0 | 0 | 0 | 5 |
| `mamba` | 9 | 9 | 6 | 6 | 0 | 3 | 0 | 0 | 0 | 9 |
| `manifold` | 13 | 13 | 13 | 5 | 1 | 7 | 0 | 0 | 4 | 13 |
| `mcrisk` | 25 | 25 | 25 | 14 | 11 | 0 | 0 | 0 | 3 | 25 |
| `medimg` | 15 | 15 | 15 | 2 | 0 | 13 | 0 | 0 | 4 | 15 |
| `metrics` | 100 | 99 | 99 | 44 | 9 | 47 | 0 | 0 | 8 | 100 |
| `mixedmodels` | 10 | 10 | 3 | 3 | 0 | 7 | 0 | 0 | 0 | 10 |
| `mixture` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 2 | 2 |
| `models` | 19 | 19 | 16 | 0 | 0 | 19 | 0 | 0 | 0 | 19 |
| `multiclass` | 3 | 3 | 3 | 1 | 0 | 2 | 0 | 0 | 3 | 3 |
| `naive_bayes` | 5 | 5 | 5 | 4 | 0 | 1 | 0 | 0 | 1 | 5 |
| `neighbors` | 15 | 15 | 15 | 1 | 1 | 13 | 0 | 0 | 9 | 15 |
| `neural_network` | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 1 | 3 |
| `nn` | 121 | 106 | 18 | 105 | 0 | 16 | 0 | 0 | 1 | 121 |
| `ops` | 5 | 5 | 4 | 1 | 0 | 4 | 0 | 0 | 0 | 5 |
| `optim` | 30 | 30 | 28 | 0 | 0 | 30 | 0 | 0 | 0 | 30 |
| `optimize` | 71 | 68 | 61 | 16 | 30 | 25 | 0 | 0 | 7 | 71 |
| `parallel_training` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 |
| `pde` | 10 | 10 | 10 | 7 | 3 | 0 | 0 | 0 | 2 | 10 |
| `pharmacometrics` | 6 | 6 | 6 | 4 | 0 | 2 | 0 | 0 | 3 | 6 |
| `pharmadev` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 2 | 4 |
| `pipeline` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 2 | 4 |
| `portfolio` | 8 | 8 | 8 | 8 | 0 | 0 | 0 | 0 | 2 | 8 |
| `random_projection` | 3 | 3 | 3 | 2 | 0 | 1 | 0 | 0 | 0 | 3 |
| `randstreams` | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| `resample` | 3 | 3 | 3 | 0 | 1 | 2 | 0 | 0 | 1 | 3 |
| `semi_supervised` | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 2 | 3 |
| `survival` | 7 | 7 | 7 | 4 | 1 | 2 | 0 | 0 | 2 | 7 |
| `svm` | 8 | 8 | 8 | 8 | 0 | 0 | 0 | 0 | 7 | 8 |
| `tokenizer` | 5 | 5 | 3 | 0 | 0 | 5 | 0 | 0 | 0 | 5 |
| `training` | 13 | 13 | 13 | 9 | 2 | 2 | 0 | 0 | 3 | 13 |
| `transformer` | 3 | 3 | 3 | 2 | 0 | 1 | 0 | 0 | 0 | 3 |
| `tree` | 6 | 6 | 6 | 0 | 0 | 6 | 0 | 0 | 2 | 6 |
| `utils` | 29 | 29 | 29 | 15 | 3 | 11 | 0 | 0 | 4 | 29 |
| `verification` | 20 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 7 |
