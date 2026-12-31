# What each operation can do

Written by `python3 tools/ops/capability_coverage.py` from the catalog; every run writes it whole. The names behind the
counts of `owed`, `rule_unnamed`, `host_stated` (with what is stated) and `missing` are in `capability_coverage.tsv`.

|  | operations | composable | program_capturable | differentiable | rule_unnamed | none_defined | second_order | owed | optimizer_declared | repeatable | elementwise | twice_differentiable | resident | backward_on_device | host_stated | inapplicable | missing | verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 5142 | 4934 (96%) | 4919 (96%) | 4302 (84%) | 0 (0%) | 823 (16%) | 17 (0%) | 0 (0%) | 4457 (87%) | 3938 (77%) | 2190 (43%) | 125 (2%) | 3064 (60%) | 1926 (37%) | 63 (1%) | 211 (4%) | 1804 (35%) | 5128 (100%) |
| estimators | 601 | 590 (98%) | 462 (77%) | 445 (74%) | 0 (0%) | 156 (26%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 303 (50%) | 105 (17%) | 0 (0%) | 132 (22%) | 166 (28%) | 601 (100%) |
| functions | 4541 | 4344 (96%) | 4457 (98%) | 3857 (85%) | 0 (0%) | 667 (15%) | 17 (0%) | 0 (0%) | 4457 (98%) | 3938 (87%) | 2190 (48%) | 125 (3%) | 2761 (61%) | 1821 (40%) | 63 (1%) | 79 (2%) | 1638 (36%) | 4527 (100%) |

- `operations`: every public function and estimator
- `composable`: a call of a Session, or a member of another estimator
- `program_capturable`: a saved Program can hold a call of it
- `differentiable`: a gradient passes in arguments that are named
- `rule_unnamed`: it has a derivative rule, and nothing names the arguments it serves
- `none_defined`: it has no derivative, and why is said
- `second_order`: it is itself the derivative of another operation and has no rule: its own is a second derivative
- `owed`: its derivative is defined and its rule is not written
- `optimizer_declared`: the planner of a Program is told what a call of it does to its operands' storage
- `repeatable`: a function that declares that two equal calls are one
- `elementwise`: a function that declares that it is elementwise in its arrays
- `twice_differentiable`: the derivative rule can itself be differentiated: a second derivative, or a Jacobian's product, of a program that calls it (`differentiable` speaks of the first derivative)
- `resident`: its arrays lie on the GPU and a verify test counts no copy between host and device in it
- `backward_on_device`: a verify test counts no copy in its backward either
- `host_stated`: its schema row or its doc states what it does on the host
- `inapplicable`: no array crosses: it takes none and answers none
- `missing`: none of these: no verify test counts its copies, and nothing states one
- `verified`: at least one verify test runs it

`operations` is the sum of `differentiable`, `rule_unnamed`, `none_defined`, `second_order` and `owed`, and again of
`resident`, `host_stated`, `inapplicable` and `missing`. `missing` is a lack of evidence, not a copy that was seen.

## Why no derivative is defined

| reason | operations | what it says |
| --- | ---: | ---: |
| `integer` | 182 | what it answers, or all it could be differentiated in, is whole numbers, categories or places |
| `decision` | 91 | it answers a decision or a verdict: constant between the values at which it changes |
| `order` | 57 | it answers through a sort order or a nearest-first search: constant between two orders |
| `draw` | 179 | it answers a random draw |
| `text` | 192 | it answers text, an object or a container, or it declares what another operation runs |
| `undefined` | 122 | no derivative is defined: it takes no real number, or its answer is no function of what it takes |

## By domain, the most owed first

| domain | operations | composable | program_capturable | differentiable | rule_unnamed | none_defined | second_order | owed | optimizer_declared | repeatable | elementwise | twice_differentiable | resident | backward_on_device | host_stated | inapplicable | missing | verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adapters` | 16 | 8 | 8 | 0 | 0 | 16 | 0 | 0 | 7 | 5 | 0 | 0 | 1 | 0 | 6 | 4 | 5 | 16 |
| `astro` | 28 | 28 | 28 | 28 | 0 | 0 | 0 | 0 | 28 | 28 | 0 | 0 | 26 | 26 | 0 | 0 | 2 | 28 |
| `base` | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| `bayes` | 13 | 13 | 5 | 4 | 0 | 9 | 0 | 0 | 4 | 4 | 0 | 0 | 4 | 4 | 0 | 8 | 1 | 13 |
| `calibration` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 2 | 1 | 0 | 0 | 0 | 2 |
| `catalog` | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 5 |
| `causal` | 16 | 16 | 16 | 12 | 0 | 4 | 0 | 0 | 9 | 8 | 0 | 0 | 14 | 7 | 0 | 0 | 2 | 16 |
| `chem` | 6 | 6 | 6 | 0 | 0 | 6 | 0 | 0 | 6 | 5 | 0 | 0 | 2 | 0 | 0 | 0 | 4 | 6 |
| `cluster` | 60 | 60 | 60 | 38 | 0 | 22 | 0 | 0 | 46 | 36 | 0 | 0 | 36 | 18 | 5 | 0 | 19 | 60 |
| `compose` | 4 | 3 | 4 | 3 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 2 | 4 |
| `conformal` | 14 | 13 | 14 | 9 | 0 | 5 | 0 | 0 | 10 | 8 | 0 | 0 | 4 | 0 | 0 | 0 | 10 | 14 |
| `constants` | 7 | 7 | 7 | 3 | 0 | 4 | 0 | 0 | 7 | 7 | 3 | 0 | 0 | 0 | 0 | 2 | 5 | 7 |
| `covariance` | 16 | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 8 | 7 | 0 | 0 | 14 | 5 | 0 | 0 | 2 | 16 |
| `cross_decomposition` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 | 0 | 4 |
| `cross_vendor` | 6 | 6 | 6 | 1 | 0 | 5 | 0 | 0 | 2 | 1 | 0 | 0 | 1 | 0 | 1 | 0 | 4 | 6 |
| `dae` | 4 | 4 | 4 | 2 | 0 | 0 | 2 | 0 | 4 | 0 | 0 | 0 | 4 | 1 | 0 | 0 | 0 | 4 |
| `datasets` | 23 | 20 | 20 | 0 | 0 | 23 | 0 | 0 | 20 | 0 | 0 | 0 | 1 | 0 | 3 | 0 | 19 | 23 |
| `dde` | 2 | 2 | 2 | 1 | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| `decomposition` | 20 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 6 | 1 | 0 | 0 | 16 | 15 | 0 | 0 | 4 | 20 |
| `density` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| `diagnostics` | 3 | 1 | 1 | 0 | 0 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 3 |
| `differentiate` | 5 | 5 | 5 | 4 | 0 | 1 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | 1 | 0 | 0 | 0 | 5 |
| `discriminant_analysis` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 0 | 0 | 0 | 2 |
| `dummy` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| `ecg` | 6 | 6 | 6 | 3 | 0 | 3 | 0 | 0 | 6 | 6 | 0 | 0 | 5 | 0 | 0 | 0 | 1 | 6 |
| `embedding` | 2 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| `ensemble` | 24 | 24 | 24 | 21 | 0 | 3 | 0 | 0 | 1 | 1 | 0 | 0 | 23 | 0 | 0 | 1 | 0 | 24 |
| `exporters` | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| `feature_extraction` | 14 | 14 | 14 | 5 | 0 | 9 | 0 | 0 | 7 | 6 | 0 | 0 | 0 | 0 | 0 | 3 | 11 | 14 |
| `feature_selection` | 17 | 17 | 17 | 15 | 0 | 2 | 0 | 0 | 6 | 4 | 0 | 0 | 12 | 9 | 0 | 0 | 5 | 17 |
| `fem` | 14 | 14 | 14 | 10 | 0 | 3 | 1 | 0 | 14 | 10 | 0 | 0 | 9 | 4 | 0 | 0 | 5 | 14 |
| `fft` | 39 | 39 | 39 | 37 | 0 | 2 | 0 | 0 | 35 | 35 | 0 | 0 | 32 | 18 | 0 | 0 | 7 | 39 |
| `frozen` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| `gaussian_process` | 16 | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 0 | 0 | 14 | 16 |
| `geostat` | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 5 |
| `image` | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 0 | 0 | 3 |
| `importers` | 2 | 1 | 1 | 0 | 0 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 2 |
| `impute` | 4 | 4 | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 2 | 0 | 0 | 0 | 4 |
| `inspection` | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 3 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 2 | 3 |
| `integrate` | 32 | 20 | 32 | 30 | 0 | 2 | 0 | 0 | 32 | 7 | 0 | 0 | 11 | 0 | 2 | 0 | 19 | 32 |
| `interpolate` | 60 | 29 | 60 | 59 | 0 | 1 | 0 | 0 | 60 | 26 | 0 | 0 | 7 | 0 | 0 | 0 | 53 | 60 |
| `io` | 14 | 0 | 0 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 0 | 14 |
| `isotonic` | 3 | 3 | 3 | 2 | 0 | 1 | 0 | 0 | 2 | 2 | 0 | 0 | 3 | 2 | 0 | 0 | 0 | 3 |
| `kernel_approximation` | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 0 | 0 | 0 | 5 |
| `kernel_methods` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 1 |
| `language_model` | 7 | 7 | 7 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 7 |
| `linalg` | 127 | 126 | 126 | 101 | 0 | 26 | 0 | 0 | 125 | 116 | 0 | 0 | 110 | 42 | 0 | 1 | 16 | 127 |
| `linear_model` | 45 | 45 | 45 | 45 | 0 | 0 | 0 | 0 | 7 | 4 | 0 | 0 | 42 | 34 | 0 | 0 | 3 | 45 |
| `lm_corpus` | 5 | 3 | 2 | 0 | 0 | 5 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 1 | 5 |
| `lowbit` | 9 | 9 | 9 | 0 | 0 | 9 | 0 | 0 | 9 | 9 | 0 | 0 | 3 | 0 | 1 | 0 | 5 | 9 |
| `mamba` | 9 | 9 | 6 | 6 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 7 | 9 |
| `manifold` | 13 | 13 | 13 | 10 | 0 | 3 | 0 | 0 | 5 | 1 | 0 | 0 | 10 | 4 | 0 | 0 | 3 | 13 |
| `mcrisk` | 25 | 25 | 25 | 25 | 0 | 0 | 0 | 0 | 20 | 12 | 0 | 0 | 13 | 12 | 0 | 0 | 12 | 25 |
| `medimg` | 15 | 15 | 15 | 7 | 0 | 8 | 0 | 0 | 15 | 15 | 0 | 0 | 15 | 5 | 0 | 0 | 0 | 15 |
| `metrics` | 100 | 99 | 99 | 80 | 0 | 20 | 0 | 0 | 99 | 95 | 0 | 0 | 95 | 31 | 0 | 4 | 1 | 100 |
| `mixedmodels` | 10 | 10 | 3 | 3 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 3 | 10 |
| `mixture` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| `model_selection` | 34 | 34 | 34 | 14 | 0 | 20 | 0 | 0 | 11 | 1 | 0 | 0 | 13 | 0 | 0 | 0 | 21 | 34 |
| `models` | 19 | 18 | 15 | 0 | 0 | 19 | 0 | 0 | 5 | 3 | 0 | 0 | 0 | 0 | 1 | 5 | 13 | 19 |
| `mojolearn` | 143 | 128 | 129 | 89 | 0 | 54 | 0 | 0 | 62 | 41 | 0 | 0 | 85 | 17 | 3 | 23 | 32 | 142 |
| `multiclass` | 3 | 3 | 3 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 3 |
| `multioutput` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 4 |
| `naive_bayes` | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 5 |
| `ndimage` | 74 | 74 | 74 | 57 | 0 | 17 | 0 | 0 | 74 | 68 | 0 | 0 | 44 | 9 | 1 | 1 | 28 | 74 |
| `neighbors` | 15 | 15 | 15 | 15 | 0 | 0 | 0 | 0 | 3 | 3 | 0 | 0 | 12 | 5 | 0 | 0 | 3 | 15 |
| `neural_network` | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 2 | 0 | 0 | 0 | 3 |
| `neuralops` | 16 | 16 | 16 | 12 | 0 | 0 | 4 | 0 | 16 | 16 | 0 | 0 | 16 | 11 | 0 | 0 | 0 | 16 |
| `nn` | 121 | 106 | 18 | 107 | 0 | 14 | 0 | 0 | 1 | 1 | 0 | 0 | 4 | 0 | 0 | 89 | 28 | 121 |
| `odr` | 11 | 2 | 11 | 10 | 0 | 0 | 1 | 0 | 11 | 0 | 0 | 0 | 2 | 1 | 0 | 0 | 9 | 11 |
| `ops` | 5 | 4 | 3 | 1 | 0 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 5 |
| `optim` | 30 | 30 | 28 | 12 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 28 | 30 |
| `optimize` | 77 | 74 | 67 | 53 | 0 | 24 | 0 | 0 | 67 | 11 | 0 | 0 | 19 | 8 | 11 | 10 | 37 | 77 |
| `parallel_training` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| `pde` | 10 | 10 | 10 | 7 | 0 | 0 | 3 | 0 | 10 | 10 | 0 | 0 | 10 | 7 | 0 | 0 | 0 | 10 |
| `pharmacometrics` | 6 | 5 | 5 | 4 | 0 | 2 | 0 | 0 | 3 | 2 | 0 | 0 | 4 | 1 | 0 | 1 | 1 | 6 |
| `pharmadev` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 | 3 | 3 | 0 | 0 | 1 | 4 |
| `pipeline` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 4 |
| `portfolio` | 8 | 8 | 8 | 8 | 0 | 0 | 0 | 0 | 8 | 8 | 0 | 0 | 8 | 8 | 0 | 0 | 0 | 8 |
| `preprocessing` | 29 | 29 | 29 | 21 | 0 | 8 | 0 | 0 | 10 | 9 | 0 | 0 | 27 | 19 | 0 | 0 | 2 | 29 |
| `random_projection` | 3 | 3 | 3 | 2 | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 2 | 2 | 0 | 1 | 0 | 3 |
| `randstreams` | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| `resample` | 3 | 3 | 3 | 2 | 0 | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 3 |
| `sde` | 3 | 3 | 3 | 1 | 0 | 1 | 1 | 0 | 3 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 1 | 3 |
| `semi_supervised` | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 3 |
| `seqmc` | 8 | 8 | 2 | 1 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 5 | 0 | 8 |
| `signal` | 201 | 193 | 201 | 172 | 0 | 29 | 0 | 0 | 199 | 190 | 6 | 0 | 69 | 31 | 4 | 0 | 128 | 201 |
| `sparse` | 106 | 84 | 104 | 87 | 0 | 18 | 1 | 0 | 104 | 60 | 0 | 0 | 74 | 26 | 6 | 0 | 26 | 106 |
| `spatial` | 48 | 41 | 48 | 42 | 0 | 6 | 0 | 0 | 48 | 37 | 0 | 0 | 27 | 18 | 5 | 0 | 16 | 48 |
| `special` | 342 | 341 | 342 | 288 | 0 | 51 | 3 | 0 | 342 | 341 | 252 | 125 | 264 | 18 | 0 | 0 | 78 | 342 |
| `statespace` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 3 | 4 |
| `stats` | 2806 | 2786 | 2806 | 2557 | 0 | 249 | 0 | 0 | 2800 | 2628 | 1928 | 0 | 1747 | 1460 | 0 | 0 | 1059 | 2806 |
| `survival` | 7 | 7 | 7 | 6 | 0 | 1 | 0 | 0 | 7 | 7 | 0 | 0 | 2 | 0 | 0 | 0 | 5 | 7 |
| `survx` | 8 | 8 | 8 | 7 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 1 | 8 |
| `svm` | 8 | 8 | 8 | 8 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 7 | 3 | 0 | 0 | 1 | 8 |
| `tokenizer` | 5 | 5 | 3 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 5 |
| `training` | 13 | 13 | 13 | 11 | 0 | 2 | 0 | 0 | 12 | 10 | 0 | 0 | 11 | 10 | 0 | 1 | 1 | 13 |
| `transformer` | 3 | 3 | 3 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| `tree` | 6 | 6 | 6 | 4 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 4 | 0 | 0 | 2 | 0 | 6 |
| `utils` | 29 | 29 | 29 | 22 | 0 | 7 | 0 | 0 | 29 | 21 | 1 | 0 | 18 | 11 | 0 | 1 | 10 | 29 |
| `verification` | 20 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 | 7 |
