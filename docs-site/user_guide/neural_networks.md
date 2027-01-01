# Neural networks

Mojolearn ships neural building blocks, forward-only inference classes, small trainers, and the optimizer
and loss primitives they are built from. In `identical` mode (the default) all of them compute in FP32.
The full list of names is in the [neural API reference](../api/neural.rst).

Each class documents the settings it supports, and refuses any other setting by name.

## What is available

| Group | Names |
|---|---|
| Decoder blocks | `TransformerBlock`, `Mamba1Block`, `Mamba2Block`, `Mamba3Block`, `MoEBlock` |
| Decode state | `TransformerState`, `Mamba1State`, `Mamba2State`, `Mamba3State` |
| Layers | `Embedding`, `LayerNorm` |
| Convolution, pooling and graph layers | `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose2d`, `ConvTranspose3d`, `Upsample`, `MaxPool1d`, `MaxPool2d`, `AvgPool1d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `BatchNorm1d`, `BatchNorm2d`, `Dropout2d`, `BasicBlock`, `GCNConv`, `SAGEConv`, `AFNO2D` |
| Models | `Sequential`, `UNet`, `CNNClassifier`, `SCVI` |
| Estimators | `MLPClassifier`, `MLPRegressor`, `RNNClassifier`, `RNNRegressor`, `LSTMClassifier`, `LSTMRegressor`, `GRUClassifier`, `GRURegressor` |
| Features learned without labels | `BernoulliRBM` |
| Optimizers | `SGD`, `Adam`, `AdamW`, `Adagrad`, `Adamax`, `NAdam`, `RMSprop`, `Lion`, `Adafactor`, `LAMB` |
| Schedules | `StepLR`, `ExponentialLR`, `OneCycleLR` |
| Functions | `cross_entropy`, `clip_grad_norm_`, `layer_norm_forward`, `layer_norm_backward` |

The GPU classes run on the GPU and have no CPU fallback. The `*Inference` classes run the same forward
pass on the CPU, from the same weights. The sequence estimators take NumPy arrays and need
the `mojolearn[numpy]` extra (see [Install](../install.md)).

### Train an MLP one batch at a time

`MLPClassifier.partial_fit(X, y, classes=...)` and `MLPRegressor.partial_fit(X, y)`
each train for one epoch on the rows supplied. Both retain the weights, Adam
moments or SGD velocity, learning rate and shuffle position between calls.
They also continue a model trained by `fit` with `solver='adam'` or `'sgd'`. Calling `fit` starts a new model, unless
the model was built with `warm_start=True`: then `fit` starts from the fitted weights with a new optimizer.
For an unfitted classifier, supply all possible labels on the first incremental call.
Individual batches may contain any subset of those labels and may have different row counts. (A classifier built with
`warm_start=True` takes only batches that contain every label, as in scikit-learn.)
The input width, hidden layers, output width and solver must stay the same.
An older fitted MLP saved without its optimizer state can still predict. To use
`partial_fit` with it, start a fresh `fit`.

```python
from mojolearn import MLPClassifier

model = MLPClassifier(hidden_layer_sizes=(16,), random_state=7)
model.partial_fit(X_first, y_first, classes=[0, 1, 2])
model.partial_fit(X_next, y_next)
```

### Fit a small dataset with L-BFGS, weights or a Poisson loss

`solver='lbfgs'` minimizes the loss of all rows at once and has no batches or learning rate. It often suits a small
dataset. `fit` takes `sample_weight`, and `MLPRegressor(loss='poisson')` fits counts and rates: its predictions are
always positive.

```python
from mojolearn import MLPRegressor

model = MLPRegressor(loss='poisson', solver='lbfgs', hidden_layer_sizes=(16,), random_state=0)
model.fit(X, counts, sample_weight=exposure)
```

### Train an MLP with 8-bit operands

`MLPClassifier` and `MLPRegressor` take `operand_format='fp8'`. The matrix products of every layer then multiply
8-bit floating-point values in place of float32 ones:

- Going forward, a layer's inputs and its weights are each rounded to `'e4m3'` codes.
- Going backward, the gradient that reaches a layer is rounded to `'e5m2'` codes, which hold a wider range. It is
  multiplied by the same rounded inputs (for the weights' gradient) and the same rounded weights (for the gradient
  passed to the layer below). The rounding itself is treated as the identity when differentiating.
- Each array is rounded as a whole with one power-of-two scale, taken from its largest magnitude, to the nearest code
  (ties to even); these are the codes [`linalg.to_fp8`](linear_algebra.md) gives.

Everything else stays float32: the sums of each product, the stored weights the optimizer updates, the intercepts and
their gradients, the activations, the softmax, the loss, and Adam's or SGD's state. `predict`, `predict_proba` and
`score` of such a model use the same rounded products.

Two things follow from rounding whole arrays. A row's prediction can depend on the other rows of the same `predict`
call: up to 4096 rows are rounded together, with the scale of the largest value among them. And an `'fp8'` fit is a
fit of its own, not a `'float32'` fit with smaller numbers: its sums are added in the order `linalg.matmul` adds them,
which is not always the order of a `'float32'` fit, so the two can differ in the last bits even where no value was
changed by the rounding.

The rounding is integer arithmetic and the sums run in one fixed order, so in `identical` mode an `'fp8'` fit follows
the same path on every device: the weights after every step, and so the fitted model, have the same bits on Apple,
NVIDIA and AMD GPUs and on the CPU. This is float32 arithmetic on 8-bit operands, meant for studying how a model trains
when its operands are held in 8 bits; it is not the hardware's FP8 arithmetic.

```python
from mojolearn import MLPRegressor

model = MLPRegressor(hidden_layer_sizes=(64, 64), operand_format='fp8', random_state=0)
model.fit(X, y)
model.predict(X_new)
```

`operand_format='float32'`, the default, is the float32 fit. `partial_fit`, `early_stopping`, the solvers `'adam'` and
`'sgd'` and every activation work with either value.

### Train an MLP with 4-bit integers

`operand_format='int4'` rounds the same three arrays of a layer, its inputs, its weights and the gradient that reaches it,
to integers from -7 to 7 times one power of two for each array, and adds their products exactly. The float32 weights are
kept and updated by the optimizer, and are rounded again after every step:

```python
from mojolearn import MLPClassifier

model = MLPClassifier(hidden_layer_sizes=(64,), operand_format='int4', random_state=0)
model.fit(X, y)
model.predict_proba(X_new)
```

* The power of two follows each array's largest magnitude, so that the largest value becomes 4, 5, 6 or 7. A value that would
  round to 8 becomes 7; its weight still receives its gradient and goes on moving.
* A value much smaller than the largest one of its array is rounded to 0. Scaling the columns of `X` to a similar size
  keeps small columns from vanishing.
* `solver='lbfgs'` raises ValueError with `'int4'`, as with `'fp8'` and `'fp4'`: the rounded gradients are too coarse for it.

`'int8'` and `'int15'` are the same fit with integers from -127 to 127 and from -16383 to 16383.

### Train an MLP in block-scaled MXFP8 or MXFP4

`operand_format='mxfp8'` and `'mxfp4'` use the elements of `'fp8'` and `'fp4'`, with a power-of-two scale of their own for every
32 of them instead of one for the whole array. A small number is then rounded against the largest of its 32 neighbours, not of
the array, which matters most for the 4-bit elements:

```python
from mojolearn import MLPClassifier

model = MLPClassifier(hidden_layer_sizes=(64,), operand_format='mxfp4', random_state=0)
model.fit(X, y)
model.predict_proba(X_new)
```

* The 32 elements lie along the sum of the product they enter: along a row of the inputs and down the weights of one unit in the
  forward pass, the other way in the backward pass. An array read both ways is rounded from its float32 numbers once for each,
  and the two roundings can differ.
* Each row of `X` is rounded by itself, so a row's prediction does not depend on the other rows of the call.
* `'mxfp4'` has no NaN: one in `X` makes its block of 32 NaN, and so that row's prediction.
* `solver='lbfgs'` raises ValueError with both, as with `'fp8'` and `'fp4'`.

[Choosing a format](linear_algebra.md#choosing-a-format) has the scores and the memory of every `operand_format`, side by side.

## Weights come from you

The decoder blocks have no initializer. You pass a dict of float32 arrays keyed by the reference
parameter names (Hugging Face's names for Llama and Mamba). The block reads its shapes from the arrays and
from a few shape arguments. A `TransformerBlock` takes nine weights:

| Name | Shape |
|---|---|
| `input_layernorm.weight`, `post_attention_layernorm.weight` | `(d_model,)` |
| `q_proj.weight` | `(n_heads * head_dim, d_model)` |
| `k_proj.weight`, `v_proj.weight` | `(n_kv_heads * head_dim, d_model)` |
| `o_proj.weight` | `(d_model, n_heads * head_dim)` |
| `gate_proj.weight`, `up_proj.weight` | `(intermediate, d_model)` |
| `down_proj.weight` | `(d_model, intermediate)` |

Linear weights are `[out_features, in_features]`, as in PyTorch. `head_dim` must be even, `d_model` must
equal `n_heads * head_dim`, and `n_heads` must be a multiple of `n_kv_heads`.

## A block forward pass

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
d_model, n_heads, n_kv_heads, head_dim, inter = 64, 4, 2, 16, 128

def w(*shape):
    return (0.02 * rng.standard_normal(shape)).astype(np.float32)

weights = {
    "input_layernorm.weight": np.ones(d_model, np.float32),
    "post_attention_layernorm.weight": np.ones(d_model, np.float32),
    "q_proj.weight": w(n_heads * head_dim, d_model),
    "k_proj.weight": w(n_kv_heads * head_dim, d_model),
    "v_proj.weight": w(n_kv_heads * head_dim, d_model),
    "o_proj.weight": w(d_model, n_heads * head_dim),
    "gate_proj.weight": w(inter, d_model),
    "up_proj.weight": w(inter, d_model),
    "down_proj.weight": w(d_model, inter),
}

block = mojolearn.TransformerBlock(weights, n_heads=n_heads, n_kv_heads=n_kv_heads)
x = rng.standard_normal((2, 16, d_model)).astype(np.float32)   # (B, L, d_model)
y = block.forward(x)                                           # (B, L, d_model)
```

With no state, `forward` runs a self-contained prefill and discards the cache. To decode, allocate a state
and carry it:

```python
state = block.allocate_state(2, 64)        # batch_size, max_tokens
y = block.forward(x, state)                # prefill 16 positions
x_next = rng.standard_normal((2, 1, d_model)).astype(np.float32)
y_next = block.step(x_next, state)         # one more position per row
```

In `identical` mode, a prefill followed by `step` calls gives the same bits as one prefill over the whole
sequence. `forward(x, lengths=[...])` runs a ragged batch: each row's real positions match that row run
alone, and padding positions return `+0.0`. The Mamba blocks follow the same pattern, except that
`allocate_state` takes only `batch_size`.

`TransformerBlock` also takes options for common decoder families: `rope_theta`, `rope_scaling`,
`window` (sliding window), `qkv_bias`, `o_bias`, `norm`, `mlp`, `qk_norm` and `attn_softcap`. `rope_scaling` is
Hugging Face's dict: `linear`, `llama3`, `dynamic`, `yarn` or `longrope`. `backward` serves
every one of them and returns a gradient for each weight and bias the block has.

## Inference on the CPU

Every block runs on the CPU with `device="cpu"`, so a model trained on a GPU can serve on a machine with
no GPU:

```python
cpu_block = mojolearn.TransformerBlock(weights, n_heads=n_heads, n_kv_heads=n_kv_heads, device="cpu")
y_cpu = cpu_block.forward(x)
```

## Low-bit weight storage

`mojolearn.lowbit.pack(weights, fmt)` converts every 2-D float32 tensor in a weight dict to `"bfloat16"`
or `"int8"` (one power-of-two scale per output row). Each block and inference class accepts the packed dict and
widens it back to float32 before computing, so the arithmetic is the FP32 path:

```python
from mojolearn import lowbit

packed = lowbit.pack(weights, "bfloat16")
small = mojolearn.TransformerBlock(packed, n_heads=n_heads, n_kv_heads=n_kv_heads, device="cpu")
```

The result is the same bits as the FP32 block run on the widened weights. It is not the same as the
original FP32 model, because a bf16 or int8 weight is a rounded weight. This saves memory and disk; it is
not a lower-precision matrix unit.

## A language model from blocks

`Sequential` composes a language model from block layers: a token embedding, Mamba-3 and transformer
blocks in any order, a final RMSNorm and an output head tied to the embedding:

```python
ids = rng.integers(0, 256, size=(16, 33)).astype(np.int32)
x = ids[:, :32].astype(np.float32)
targets = ids[:, 1:]
model = (mojolearn.Sequential(input_shape=(32,))
         .embedding(256, 64).mamba3_block().transformer_block(4, 128).rms_norm().lm_head(tie=0)
         .configure(mojolearn.nn.TokenCrossEntropyLoss(), mojolearn.optim.AdamW(lr=1e-3)))
model.fit(x, targets, epochs=1, batch_size=16)
```

## Training primitives

The optimizers update caller-owned float32 arrays in place. Pass gradients in the same order as the
parameters; that order is part of the result.

```python
w1 = (0.1 * rng.standard_normal((16, 8))).astype(np.float32)
b1 = np.zeros(16, np.float32)
opt = mojolearn.AdamW([w1, b1], lr=1e-3, weight_decay=0.01)

logits = rng.standard_normal((32, 10)).astype(np.float32)
targets = rng.integers(0, 10, size=32).astype(np.int32)
loss, dlogits = mojolearn.cross_entropy(logits, targets, return_grad=True)

# ... compute g_w1 and g_b1 from dlogits ...
total_norm = mojolearn.clip_grad_norm_([g_w1, g_b1], max_norm=1.0)   # scales in place
opt.step([g_w1, g_b1])
```

`clip_grad_norm_` returns the norm before clipping, as PyTorch does. `opt.step(grads, max_norm=...)` clips
and updates in one call. `cross_entropy` takes `(N, V)` float32 logits and `(N,)` integer class indices.

## Volumes, upsampling and Fourier layers

`Conv3d`, `ConvTranspose2d`, `ConvTranspose3d`, `Upsample` and `AFNO2D` are layers for a `Sequential`
model, given in its layers or with `model.append(...)`. The convolutions follow PyTorch's `nn.Conv3d` and
`nn.ConvTranspose2d`/`3d`, `Upsample` follows `nn.Upsample`, and `AFNO2D` is FourCastNet's adaptive
Fourier neural operator block over `(height, width, hidden_size)` samples.

```python
import mojolearn.nn as nn

model = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.LazyLinear(1),
                      input_shape=(1, 4, 4, 4))

afno = nn.Sequential(nn.AFNO2D(16, num_blocks=4), nn.Flatten(), nn.LazyLinear(1), input_shape=(8, 8, 16))
```

`UNet` builds a 2-D or 3-D U-Net segmentation model as a `Sequential`, trained with the Dice losses
(`configure(nn.DiceLoss(), ...)` or `nn.DiceCELoss()`); see [Medical images](medical_images.md). `SCVI` is the
scVI model of single-cell counts; see [Single-cell analysis](single_cell.md).

## Neural operators and physics-informed networks

`nn.FNO(n_modes, in_channels, out_channels, hidden_channels)` builds a Fourier neural operator as a `Sequential`, in one,
two or three dimensions by the number of `n_modes`. Its input is `(batch, channels, *grid)`, and it trains as any
`Sequential` does. The names and defaults are neuraloperator's, with a channel MLP in every block; the model of the paper
is `use_channel_mlp=False`. Give the coordinates of the grid as channels of the input where the answer depends on the place.

`neuralops.PINN` fits a network `u(x)` to a differential equation and to values at given points. The equation is a saved
program of the points, the values and the derivatives you name, and answers what is zero where the equation holds:

```python
with mojolearn.ops.Session(record=False) as s:                 # u'' + u = 0, of x, u and u''
    x, u, uxx = (s.full([2, 1], 0.0) for _ in range(3))
    s.capture(inputs=[x, u, uxx], outputs=[s.add(uxx, u)]).save("equation.program")

model = mojolearn.neuralops.PINN([1, 32, 32, 1], mojolearn.optimize.UserObjective("equation.program"),
                                 lower=[0.0], upper=[3.0], derivatives=[[0, 0]], epochs=3000, refine_every=1000)
model.fit([[0.0], [1.5]], [0.0, 1.0])                          # u(0) = 0 and u(1.5) = 1
```

Each row of `x` and `y` is a condition: a value, or with `y_derivative` the derivative whose row it names, with its own
`sample_weight`. Collocation points are drawn between `lower` and `upper` (`sampler='uniform'`, `'latin_hypercube'` or
`'sobol'`), and `refine_every` adds points where the equation holds worst. `coefficients` is a first guess of unknown numbers of
the equation, which are fitted with the network; `coefficients_` holds them. `pde_residual(x)` shows how well the equation
holds.

`neuralops.DeepONet(layer_sizes_branch, layer_sizes_trunk)` learns an operator from functions given at sensors:
`fit(functions, x, y)`, with `y` of shape `(functions, points)`. With an equation it is physics-informed, and needs no
solutions to learn from.

`neuralops.PINO` is the same for a Fourier neural operator: `nn.FNO`'s model on a grid, fitted so that an equation holds of
its answers. The equation is a saved program of the functions and the answers, both `(functions, channels, *grid)`, and
writes its derivatives itself, by differences of neighbours or by the Fourier transform. `fit(x)` needs no solutions,
`fit(x, y)` uses those there are.

## Sequence estimators

These follow the scikit-learn interface:

```python
X_seq = rng.random((256, 20, 4), dtype=np.float32)   # (n_samples, n_timesteps, n_features)
y_seq = rng.integers(0, 2, size=256)
lstm = mojolearn.LSTMClassifier(hidden_size=16, max_epochs=5).fit(X_seq, y_seq)
print(lstm.predict(X_seq[:5]))
```

## Related pages

- [Language models](language_models.md): decoder language models, tokenizers and checkpoints.
- [Numeric modes](numeric_modes.md): what `identical` and `fast` promise.
