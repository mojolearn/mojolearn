# Build your own model

Mojolearn trains its neural models with a native autograd engine: every forward operation is recorded,
and the backward pass runs the matching gradient kernels on the device, with each sum taken in a fixed
order. Two public entry points give you the same engine. `Sequential` assembles a feed-forward model
layer by layer and trains it with one call. `mojolearn.ops.Session` hands you the operations
themselves, so you can compose your own inference or training algorithm without writing a kernel.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. Anything you build
from these operations inherits that: for the same inputs and seeds, your model's parameters and
predictions are the same on every vendor.

The full list of names is in the [API reference](../api/autograd.rst). Both entry points take NumPy
arrays and need the `mojolearn[numpy]` extra (see [Install](../install.md)).

## Sequential quickstart

<!-- block: seq-quickstart -->
```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.standard_normal((200, 4), dtype=np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)

clf = (mojolearn.Sequential()
       .linear(16).relu()
       .linear(2)
       .configure(mojolearn.nn.CrossEntropyLoss(), mojolearn.optim.Adam(lr=0.01)))
clf.fit(X, y, epochs=20, batch_size=32, seed=0)

proba = clf.predict_proba(X)   # (200, 2), columns in clf.classes_ order
labels = clf.predict(X)        # (200,)
print(clf.loss_curve_[-1])
```

The parameters are initialized from `seed`, the rows are shuffled from `seed` every epoch, and
`clf.params_` holds every trained parameter as one flat float32 vector. For regression, use
`mojolearn.nn.MSELoss()` or `mojolearn.nn.HuberLoss()` with one output per target column.

Add `.dropout(0.2)` between layers to drop activations during training. Prediction and validation
use every activation. Its seeded masks continue across resumed training calls.

To monitor held-out data, pass `validation_data=(X_valid, y_valid)` to `fit`. Configure
`n_iter_no_change` and `tol` in `configure` to stop when validation loss stops improving:

```python
clf.configure(mojolearn.nn.CrossEntropyLoss(), mojolearn.optim.Adam(lr=0.01),
              n_iter_no_change=5, tol=1e-4)
clf.fit(X_train, y_train, epochs=100, validation_data=(X_valid, y_valid),
        restore_best_weights=True)
```

`validation_loss_curve_` records this call's validation losses. `best_epoch_` is the best epoch,
and `epochs_run_` is how many epochs the call executed. Restoring the best weights also restores
the matching optimizer, shuffle and schedule state, so `resume=True` continues from that epoch.
Validation monitoring starts afresh on each call.

## Operation session quickstart

A session keeps tensors on the device and runs one native operation per call. Each call returns an
integer handle; values come back to Python only when you ask for them.

<!-- block: sess-setup -->
```python
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
X = rng.standard_normal((64, 4), dtype=np.float32)
W = rng.standard_normal((4, 3), dtype=np.float32)

with ops.Session() as s:
    x = s.tensor(X)
    h = s.linear(x, s.tensor(W.T.copy()), activation="relu")   # relu(X @ W): torch's (out, in) weight
    p = s.softmax(h)
    total = s.scalar(s.sum(h))      # one value back, for a branch in your code
    probs = s.numpy(p)              # (64, 3) float32
```

Use `scalar` when your Python code has to branch on a computed value; keep everything else on the
device.

With `Session(record=True)` the same composition is differentiable. Mark the trainable inputs with
`requires_grad=True`, compute a `(1, 1)` loss, call `backward`, and read each gradient with `grad`:

<!-- block: sess-loss -->
```python
Y = rng.standard_normal((64, 3), dtype=np.float32)

with ops.Session(record=True) as s:
    w = s.tensor(W, requires_grad=True)
    loss = s.mse_loss(s.matmul(s.tensor(X), w), s.tensor(Y))
    s.backward(loss)
    grad_w = s.grad(w)               # (4, 3), the gradient of the loss with respect to W
```

To train, make an optimizer with `optimizer` and call `step` after each `backward`. The parameters are
updated in place on the device, and the optimizer's state (momentum, moment estimates, step count) stays
there too, so the loop reads nothing back:

<!-- block: sess-train -->
```python
with ops.Session(record=True) as s:
    x, y = s.tensor(X), s.tensor(Y)
    w = s.tensor(W, requires_grad=True)
    opt = s.optimizer("adam", lr=0.01, schedule="step", step_size=10, gamma=0.5)
    for epoch in range(30):
        s.backward(s.mse_loss(s.matmul(x, w), y))
        s.step(opt, [w])             # w updated on the device
        s.scheduler_step(opt)        # one epoch of the learning-rate schedule
        s.reset()                    # drop this pass's graph; w and its optimizer state stay
    trained = s.numpy(w)
```

The optimizers and schedules are the ones `Sequential` uses: the same model, data, starting weights and
options give the same weights, bit for bit. `optimizer_state` returns a parameter's state for a
checkpoint and `load_optimizer_state` restores it. As in PyTorch, `backward` adds the new gradients to
the stored ones: `zero_grad` (or `reset`, which also drops the graph) clears them before a step's
backward, and calling `backward` for several losses before one step sums their gradients. After
`zero_grad()` reading a gradient raises until the next `backward` (PyTorch's `.grad` is `None`);
`zero_grad(set_to_none=False)` sets the gradients to zeros instead.

## What is available

| Group | `Sequential` | `ops.Session` |
|---|---|---|
| Layers and operations | `linear`, `relu`, `sigmoid`, `tanh`, `softmax`, `layer_norm`, `dropout`, `residual` | `matmul`, `add`, `sub`, `mul`, `div` (with row, column and scalar broadcasting), `relu`, `sigmoid`, `tanh`, `exp`, `log`, `sqrt`, `scale`, `transpose`, `reshape`, `sum`, `mean`, `softmax`, `log_softmax`, `linear`, `layer_norm`, `dropout`, `full`, `copy`, `detach` |
| Losses | `mse`, `huber`, `cross_entropy`, `bce_with_logits` | `mse`, `mae`, `huber`, `bce_with_logits`, `cross_entropy` (mean or sum) |
| Metrics | `loss_curve_` | `accuracy`, `log_loss`, `roc_auc` |
| Optimizers | `sgd`, `momentum` (optionally Nesterov), `adam`, `adamw`, with weight decay | `optimizer` (`sgd` with optional momentum and Nesterov, `adam`, `adamw`, with weight decay) and `step`, in place on the device; `zero_grad`; `optimizer_state` and `load_optimizer_state` for checkpoints |
| Schedules and stopping | `constant`, `step`, `exponential`; stop after `n_iter_no_change` epochs without improvement | `constant`, `step`, `exponential`, advanced by `scheduler_step`; your own stopping rule |
| Shapes | `Sequential(input_shape=...)`, `conv2d`, `max_pool2d`, `avg_pool2d`, `reshape`, `permute`, `flatten` | tensors of up to 8 dimensions; `shape`; batched `matmul`; `reshape`, `flatten`, `squeeze`, `unsqueeze`, `permute`, `transpose` of any two axes; `sum`, `mean`, `max` over axes; `softmax`, `log_softmax` along an axis; `concat`, `stack`, `split`, `take`, `index_select`, `slice`, `roll`, `tile`, `repeat_interleave`, `tril`, `triu`; `einsum`; `conv2d`, `max_pool2d`, `avg_pool2d` |
| Data | shuffling and batching from `seed` | `randperm` (a row order, integer ids), `index_select` (a batch of rows), `dropout` (a random mask); with no seed each call draws afresh, the same on every run |
| Import weights | `load_state_dict` (a PyTorch `state_dict` or a safetensors checkpoint) | `load_weights` |

## Example: a two-expert mixture classifier

This example builds a model Mojolearn does not ship: two linear experts and a softmax gate that weights
them per row. It is trained with a recording session, then used two ways: the soft mixture, and a hard
route that sends the whole batch to the expert the gate prefers on average.

<!-- block: mixture -->
```python
import hashlib
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
X = rng.standard_normal((128, 4), dtype=np.float32)
y = ((X[:, 0] > 0) == (X[:, 1] > 0)).astype(np.float32).reshape(-1, 1)   # class codes 0 and 1

params = {
    # linear weights in PyTorch's (out_features, in_features) layout, as torch.nn.functional.linear takes them
    "W0": 0.1 * rng.standard_normal((2, 4), dtype=np.float32), "b0": np.zeros((1, 2), np.float32),
    "W1": 0.1 * rng.standard_normal((2, 4), dtype=np.float32), "b1": np.zeros((1, 2), np.float32),
    "Wg": 0.1 * rng.standard_normal((2, 4), dtype=np.float32), "bg": np.zeros((1, 2), np.float32),
}
FIRST = np.array([[1.0], [0.0]], np.float32)    # picks gate column 0
SECOND = np.array([[0.0], [1.0]], np.float32)   # picks gate column 1


def mixture(s, x, p, first, second):
    """Per-row gate-weighted sum of the two experts' logits, and the gate."""
    z0 = s.linear(x, p["W0"], p["b0"])
    z1 = s.linear(x, p["W1"], p["b1"])
    gate = s.linear(x, p["Wg"], p["bg"], activation="softmax")
    logits = s.add(s.mul(s.matmul(gate, first), z0), s.mul(s.matmul(gate, second), z1))
    return logits, gate


# Train: full-batch gradient descent, every step on the device.
with ops.Session(record=True) as s:
    x, codes = s.tensor(X), s.tensor(y)
    first, second = s.tensor(FIRST), s.tensor(SECOND)
    h = {k: s.tensor(v, requires_grad=True) for k, v in params.items()}
    opt = s.optimizer("sgd", lr=0.5)
    for step in range(60):
        logits, _ = mixture(s, x, h, first, second)
        s.backward(s.cross_entropy(logits, codes))
        s.step(opt, list(h.values()))   # p - lr * grad, in place on the device
        s.reset()
    params = {k: s.numpy(hk) for k, hk in h.items()}

# Predict: the soft mixture, and a hard route chosen from one value read back.
with ops.Session() as s:
    x = s.tensor(X)
    p = {k: s.tensor(v) for k, v in params.items()}
    logits, gate = mixture(s, x, p, s.tensor(FIRST), s.tensor(SECOND))
    proba = s.numpy(s.softmax(logits))
    accuracy = s.accuracy(s.tensor(y), logits)

    margin = s.matmul(s.mean(gate, dim=0, keepdim=True), s.tensor(np.array([[1.0], [-1.0]], np.float32)))
    expert = "0" if s.scalar(margin) > 0 else "1"
    hard = s.numpy(s.softmax(s.linear(x, p["W" + expert], p["b" + expert])))

print("accuracy", accuracy)
print("digest", hashlib.sha256(proba.tobytes()).hexdigest()[:16])
```

The last line prints a digest of the predicted probabilities. Run the script on an Apple, an NVIDIA and
an AMD GPU: in `identical` mode the three digests are the same.

## Shapes

Tensors are not limited to matrices. `tensor` keeps the shape of an array of up to 8 dimensions (an
array of 3 or more dimensions must be C-contiguous: pass `numpy.ascontiguousarray(x)`), `shape`
returns every dimension, and `numpy` returns an array of that shape. The operations follow NumPy's
conventions:

- `matmul` multiplies the last two axes; the leading axes are batch axes and broadcast, so a
  `(batch, heads, m, k)` tensor times a `(batch, heads, k, n)` or a `(k, n)` tensor gives
  `(batch, heads, m, n)`.
- `sum`, `mean`, `max`, `min`, `any`, `all`, `var`, `std`, `logsumexp`, `argmax` and `argmin` take
  `dim` (an integer or a tuple, negative dims counting from the end) and `keepdim`, as torch: the
  reduced dims are dropped unless `keepdim=True`, so `s.sum(x)` of every element is a 0-dim tensor and
  `s.mean(x, dim=1)` of an `(m, n)` tensor is `(m,)`. NumPy's `axis` and `keepdims` are accepted for
  `dim` and `keepdim`. `softmax` and `log_softmax` take `dim`, the last axis by default.
- `reshape` (one dimension may be -1), `flatten`, `squeeze`, `unsqueeze`, `permute` and `transpose`
  (any two axes; the last two by default) rearrange a tensor; `flatten` merges every axis by default, as
  `torch.flatten`. `cat` joins tensors along an axis, `split` cuts one into pieces, `index_select` picks slices
  at integer indices along an axis and `take` picks elements of the flattened tensor, as `torch.take`. A 1-D array
  given to `tensor` keeps its shape `(n,)` and broadcasts as a row, as in PyTorch.
- `linear` acts on the last axis, and `cross_entropy` takes `(..., classes)` logits with one class
  code per position of the leading axes.
- `conv2d`, `max_pool2d` and `avg_pool2d` work on `(N, C, H, W)` images.
- `einsum` takes NumPy's equations (`"bij,bjk->bik"`, `"...ij,jk->...ik"`, `"ii"`); `stack`, `slice`
  (start, stop and a step), `index_select`, `roll`, `tile`, `repeat_interleave`, `tril` and `triu` rearrange
  and pick; `sort`, `argsort`, `cumprod`, `cummax`, `cummin`, `min`, `argmin`, `var` and `std` take an axis.
  [Compose your own models](custom_models.md#tensor-operations) lists every tensor operation.

Every one of these records its gradient in a recording session. A small image classifier and an
attention-style product, each with one backward pass:

<!-- block: shapes -->
```python
import hashlib
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
images = rng.standard_normal((8, 1, 8, 8), dtype=np.float32)        # (batch, channels, height, width)
left, right = images[:, 0, :4].mean(axis=(1, 2)), images[:, 0, 4:].mean(axis=(1, 2))
codes = (left > right).astype(np.float32).reshape(-1, 1)             # one class code per image
K = 0.3 * rng.standard_normal((4, 1, 3, 3), dtype=np.float32)        # 4 filters of 3 x 3
W = 0.1 * rng.standard_normal((2, 64), dtype=np.float32)             # 4 x 4 x 4 features -> 2 classes, (out, in)

with ops.Session(record=True) as s:
    k = s.tensor(K, requires_grad=True)
    kb = s.tensor(np.zeros((1, 4), np.float32), requires_grad=True)
    w = s.tensor(W, requires_grad=True)
    h = s.relu(s.conv2d(s.tensor(images), k, kb, padding=1))        # (8, 4, 8, 8)
    h = s.max_pool2d(h, 2)                                           # (8, 4, 4, 4)
    logits = s.linear(s.flatten(h, 1), w)                            # (8, 64) -> (8, 2), torch's flatten(1)
    s.backward(s.cross_entropy(logits, s.tensor(codes)))
    grad_k, grad_kb, grad_w = s.grad(k), s.grad(kb), s.grad(w)       # (4, 1, 3, 3), (1, 4), (2, 64)

Q = rng.standard_normal((2, 4, 6, 4), dtype=np.float32)              # (batch, heads, queries, features)
Kv = rng.standard_normal((2, 4, 6, 4), dtype=np.float32)             # keys, also used as values

with ops.Session(record=True) as s:
    q, kv = s.tensor(Q, requires_grad=True), s.tensor(Kv)
    scores = s.scale(s.matmul(q, s.transpose(kv)), 0.5)              # (2, 4, 6, 6), 1 / sqrt(4)
    out = s.matmul(s.softmax(scores), kv)                            # (2, 4, 6, 4)
    merged = s.reshape(s.permute(out, (0, 2, 1, 3)), (2, 6, 16))     # the heads side by side
    s.backward(s.mean(merged))
    attention = s.numpy(merged)
    grad_q = s.grad(q)                                               # (2, 4, 6, 4)

digest = hashlib.sha256()
for a in (grad_k, grad_kb, grad_w, attention, grad_q):
    digest.update(a.tobytes())
print("digest", digest.hexdigest()[:16])
```

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs: run this script on
each and the printed digests are the same.

`Sequential` takes the same shapes. Give it the shape of one sample with `input_shape`, or let `fit`
take it from `X`, and build with `conv2d`, `max_pool2d`, `avg_pool2d`, `reshape`, `permute` and
`flatten`. A `linear` layer acts on the last axis of each sample; the model must end with one vector
per sample, so a model on images ends with `flatten` and a `linear` layer:

<!-- block: shapes-seq -->
```python
import hashlib
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
images = rng.standard_normal((64, 1, 8, 8), dtype=np.float32)
labels = (images[:, 0, :4].mean(axis=(1, 2)) > images[:, 0, 4:].mean(axis=(1, 2))).astype(np.int64)

cnn = (mojolearn.Sequential(input_shape=(1, 8, 8))
       .conv2d(4, 3, padding=1).relu()      # 4 filters of 3 x 3: (4, 8, 8) per image
       .max_pool2d(2)                       # (4, 4, 4)
       .flatten()                           # 64 values
       .linear(2)
       .configure(mojolearn.nn.CrossEntropyLoss(), mojolearn.optim.Adam(lr=0.01)))
cnn.fit(images, labels, epochs=10, batch_size=16, seed=0)

proba = cnn.predict_proba(images)                   # (64, 2)
proba_flat = cnn.predict_proba(images.reshape(64, -1))   # rows of 64 values, read as (1, 8, 8)
print("digest", hashlib.sha256(cnn.params_.tobytes() + proba.tobytes()).hexdigest()[:16])
```

With an `input_shape`, `fit` and `predict` also take a 2-D `X` whose rows hold each sample's values
in row-major order, and give the same results. `params_` holds a conv2d layer's weight
`(out_channels, in_channels, kernel_size, kernel_size)` row-major, then its bias.

## Scientific functions in a session

Every function of the library runs on a session's tensors, under the name its reference library gives it. The
arguments go in the reference's order or by its names, with a tensor wherever it takes an array:

```python
import mojolearn as ml
import numpy as np

t = np.arange(256, dtype=np.float32) / 256
signal = np.sin(2 * np.pi * 20 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)

with ml.ops.Session() as s:
    x = s.tensor(signal)
    sos = s.signal.butter(4, 0.6, output="sos")
    spec = s.fft.rfft(s.signal.sosfilt(sos, x))      # complex values: a last axis of 2, real and imaginary
    power = s.sum(s.square(spec), dim=-1)            # the session's own operations
    peaks, heights = s.signal.find_peaks(power, height=100.0)
    print(s.function_value(peaks))
```

- `s.signal`, `s.fft`, `s.stats`, `s.linalg` and the library's other modules hold their functions
  (`s.stats.norm.logpdf`, `s.sparse.linalg.spsolve`), and a top-level function is the session's own name
  (`s.median(x)`). `ml.fft.rfft(x)` given a tensor makes the same call.
- One output is a tensor; several are a tuple that also has their names:
  `result = s.stats.ttest_1samp(power, 0.0)` gives `result.statistic`, `result.pvalue` and `result.df`, and unpacks
  into the first two, as SciPy's does.
- Numbers given where a function takes an array are that array: `s.stats.norm.logpdf(x, 0.0, 2.0)`. A NumPy array goes
  as it is, in its own type: `s.fft.rfft(np.array([1.0, 2.0, 3.0]))`. Give a large one, or one that several calls read,
  as `s.tensor(array)`.
- A function that takes a sparse matrix takes `ml.ops.SparseTensor(data, indices, indptr, shape)`, whose parts are
  tensors; one that answers a sparse matrix answers it.
- An argument that is a function of your own is a program you captured:
  `s.optimize.curve_fit(ml.optimize.UserObjective("model.program"), xdata, ydata)`.

A function answers in its own width. The next function reads that answer with no copy; a session operation reads it as
float32. `s.function_value(h)` gives the values as the function answered them, and `s.function_report()` says where each
function ran and what was copied. The call is the function's own: the same bits as calling it on the same arrays.

Functions are captured, saved and replayed with the session's operations, so a `Program` holds a whole computation. In
a recording session, `backward` goes through the functions that have a derivative rule:

```python
with ml.ops.Session(record=True) as s:
    x = s.tensor(np.array([2.0, 5.0], dtype=np.float32), requires_grad=True)
    loss = s.sum(s.stats.norm.logpdf(x, 1.0, 2.0))
    s.backward(loss)
    print(s.grad(x))                                 # -(x - 1) / 4: [-0.25, -1.0]
```

The rules cover the elementwise functions of `special`, the `logpdf`, `pdf`, `cdf`, `logcdf`, `sf` and `logsf` of the
continuous distributions, the matrix functions and forms of `linalg`, the transforms of `fft`, the linear filters of
`signal`, the summary statistics of `stats`, the integrals, sums and differential equations of `integrate` (in their
limits, their starts and the numbers of your own integrand), the splines of `interpolate`, the filters of `ndimage`, those
of your own program included, and the hulls, diagrams and distances of `spatial`. A `backward` that needs any other derivative raises, naming the function, before a
gradient changes; `s.detach(x)` uses a result as a constant.

### Estimators in a session

An estimator made on the session, by its class's name and with its own arguments, takes the session's tensors and answers
tensors. Its methods and its fitted attributes keep their names:

```python
import mojolearn as ml
import numpy as np

with ml.ops.Session() as s:
    x = s.tensor(np.random.default_rng(0).normal(size=(64, 8)).astype(np.float32))
    pca = s.PCA(n_components=3)
    pca.fit(x)
    z = pca.transform(x)                             # a tensor of shape (64, 3)
    print(s.numpy(pca.components_).shape)            # (3, 8)
```

What a fit learns stays in the session, so a function, an operation or another estimator reads `z` and `pca.components_`
like any other tensor.

[Compose models in any language](compose_any_language.md#scientific-functions-in-a-session) shows the same calls in the
other language packages.

## Second derivatives

`backward(loss, create_graph=True)` records the gradient computation itself. Each gradient is then a
tensor: `grad_tensor(h)` returns its handle, you can keep computing with it, and a second `backward` from
a scalar built on it gives second derivatives. `grad(h)` still returns the last backward's gradient as an
array. A backward with `create_graph=True` replaces the stored gradients instead of adding to them, so
several of them in a row need no `zero_grad` between; the ordinary `backward` after them adds, so clear the
gradients before it.

A Hessian-vector product by hand, then the same in one call:

<!-- block: ho-setup -->
```python
rng = np.random.default_rng(0)
X = rng.standard_normal((64, 4), dtype=np.float32)
Y = rng.standard_normal((64, 1), dtype=np.float32)
W0 = rng.standard_normal((1, 4), dtype=np.float32)   # linear's (out, in) weight, as torch's
V = rng.standard_normal((1, 4), dtype=np.float32)

with ops.Session(record=True) as s:
    x, y = s.tensor(X), s.tensor(Y)
    w = s.tensor(W0, requires_grad=True)
    loss = s.mse_loss(s.linear(x, w, activation="tanh"), y)

    s.backward(loss, create_graph=True)   # the gradients are tensors now
    g = s.grad_tensor(w)                  # dL/dw, differentiable
    v = s.tensor(V)                       # the direction
    s.zero_grad()                         # backward adds to stored gradients, as torch's
    s.backward(s.sum(s.mul(g, v)))        # a second backward
    hv = s.grad(w)                        # H v, (1, 4)

    (hv_handle,) = s.hvp(loss, [w], [v])  # the same product in one call
    hv2 = s.numpy(hv_handle)
```

`hvp(loss, params, v)` takes one direction per parameter and returns one handle per parameter: the
Hessian of the loss with respect to all the parameters together, times the stacked directions. Where
the loss has no curvature (a parameter it depends on linearly) the result is zeros.

`vjp(output, inputs, v)` gives `J^T v` for an output of any shape and a seed `v` of its shape, one handle
per input; `create_graph=True` makes the results differentiable. `jvp(output, inputs, u)` gives `J u`,
the derivative of `output` along one direction per input, as a handle of `output`'s shape.

<!-- block: ho-hvp -->
```python
with ops.Session(record=True) as s:
    x = s.tensor(X, requires_grad=True)
    w = s.tensor(W0.T.copy())                          # (4, 1) for matmul
    out = s.tanh(s.matmul(x, w))                       # (64, 1)
    (jt_v,) = s.vjp(out, [x], s.full((64, 1), 1.0))   # (64, 4)
    j_u = s.jvp(out, [x], [s.tensor(np.ones((64, 4), dtype=np.float32))])  # (64, 1)
```

### A physics-informed loss

Derivatives of a network's output with respect to its input, differentiated again, train a network to
satisfy a differential equation. Here `u(x)` is a small network of one input, fitted so that
`u''(x) = -sin(x)`. (`neuralops.PINN` does this for a saved equation; see
[Neural networks](neural_networks.md).) The rows are independent, so the gradient of `sum(u)` with respect to `x` holds
`du/dx` row by row, and the gradient of `sum(du/dx)` holds `d2u/dx2`:

<!-- block: ho-physics -->
```python
Xc = np.linspace(-3, 3, 128, dtype=np.float32).reshape(-1, 1)   # collocation points
F = np.sin(Xc)

with ops.Session(record=True) as s:
    w1 = s.tensor(0.5 * rng.standard_normal((16, 1), dtype=np.float32), requires_grad=True)   # (out, in)
    b1 = s.tensor(np.zeros((1, 16), dtype=np.float32), requires_grad=True)
    w2 = s.tensor(0.5 * rng.standard_normal((16, 1), dtype=np.float32), requires_grad=True)
    x, f = s.tensor(Xc, requires_grad=True), s.tensor(F)
    opt = s.optimizer("adam", lr=0.01)
    for epoch in range(200):
        u = s.matmul(s.linear(x, w1, b1, activation="tanh"), w2)   # (128, 1)
        s.backward(s.sum(u), create_graph=True)
        du = s.grad_tensor(x)                                        # du/dx per row
        s.backward(s.sum(du), create_graph=True)                     # replaces the stored du/dx
        d2u = s.grad_tensor(x)                                       # d2u/dx2 per row
        r = s.add(d2u, f)                                            # the residual u'' + sin(x)
        s.zero_grad()                                                # only the loss's gradients below
        s.backward(s.mean(s.mul(r, r)))                              # a third backward
        s.step(opt, [w1, b1, w2])
        s.reset()
```

Each recorded backward keeps its intermediate tensors until `reset`, and takes a few operations per
recorded operation, so use `create_graph=True` only where you differentiate again. `layer_norm`
supports recorded gradients through its input, scale and bias.

## Save a trained model for inference

`model.save("model.ckpt", optimizer=False)` writes the layers and the trained parameters (and a
classifier's classes), without the optimizer state. `mojolearn.Sequential.load("model.ckpt")` reads it back
on any install, a GPU install or the CPU-only install, and `predict` and `predict_proba` return the same
values there as on the machine that trained it. To keep training later, save with `model.save(path)` (its
default `optimizer=True` keeps the optimizer state) and see [Moving training between vendors](cross_vendor_training.md).

<!-- block: export -->
```python
clf.save("model.ckpt", optimizer=False)
served = mojolearn.Sequential.load("model.ckpt")
labels_served = served.predict(X)
```

## Run a captured model

Each operation of a session is one call from Python. Once a composition works, `capture` turns it into a
`Program` that runs the whole model in one call: `run` uploads new input arrays, runs every captured
operation on the device and returns the outputs, the same values to the bit as calling the operations
one by one. Capture from an inference session (`Session()`, without `record=True`). The tensors the
outputs read that are not inputs, such as the weights, are the program's parameters: `run` reads them
where they are, so they are not copied per call. `save` writes the program and its parameters, and
`load_program` reads the file back on any install, a GPU install or the CPU-only install. The fitted
estimators and the other programs a program calls are written into the file as they are when it is
saved, so it runs where the originals do not exist, and fitting an original again does not change it.
A file that carries estimators loads with the Mojolearn release that wrote it, and with any release
that describes those estimators the same way; another release refuses it and names the estimator.

<!-- block: program -->
```python
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
K = 0.3 * rng.standard_normal((4, 1, 3, 3), dtype=np.float32)       # 4 filters of 3 x 3
W = 0.1 * rng.standard_normal((2, 64), dtype=np.float32)            # 4 x 4 x 4 features -> 2 classes, (out, in)
batch1 = rng.standard_normal((8, 1, 8, 8), dtype=np.float32)
batch2 = rng.standard_normal((8, 1, 8, 8), dtype=np.float32)

with ops.Session() as s:
    images = s.tensor(batch1)
    h = s.max_pool2d(s.relu(s.conv2d(images, s.tensor(K), padding=1)), 2)
    proba = s.softmax(s.linear(s.flatten(h, 1), s.tensor(W)))      # (8, 64) -> (8, 2), torch's flatten(1)
    eager = s.numpy(proba)
    model = s.capture(inputs=[images], outputs=[proba])
    s.reset()                         # the program keeps what it needs
    first = model.run(batch1)         # equal to eager, bit for bit
    second = model.run(batch2)        # one call per batch
    model.save("cnn.program")

with ops.Session() as s:
    served = s.load_program("cnn.program")
    served_second = served.run(batch2)   # equal to second
```

By default each input array keeps its captured shape. Pass `dynamic_shapes=True` to `run` to vary
dimensions while keeping the rank, for example batch size or sequence length. Parameter shapes
and the operations must accept those dimensions; use `-1` in a captured reshape for an inferred
dimension. Tensor handles containing integer indices let `embedding` and `take` participate in capture.

## Train a captured model

`Program.fit` runs shuffling, minibatches, forward and backward passes, optimizer updates and epoch
loops in one native call. Capture one prediction output and choose a loss:

```python
with ops.Session() as s:
    x = s.tensor(X)
    w = s.tensor(np.zeros((X.shape[1], 1), dtype=np.float32))
    model = s.capture([x], [s.matmul(x, w)])
    opt = s.optimizer("adam", lr=0.01)
    model.fit(X, targets=y.reshape(-1, 1), optimizer=opt,
              loss="mse", epochs=20, batch_size=32)
    predictions = model.run(X[:5], dynamic_shapes=True)
```

`loss_curve_` contains the epoch losses. Calling `fit` again with the same optimizer continues its
state and schedule. Every captured parameter is trainable by default; pass `parameters=[w]` to
train a subset and keep other captured constants fixed.

For a custom objective, capture a scalar loss as the one output, include target tensors among the
program inputs, and call `fit(X, y, optimizer=opt, loss="output")`. Inputs must have equal sample
counts on their first axis; minibatches preserve the remaining dimensions.

Two parameters of `fit` have similar names and different purposes:

- `checkpoint_every` saves training progress to a file for recovery: every that many batches `fit` writes
  `checkpoint_path`, and `Session.load_training` with another `fit` continues at the next batch.
- `recompute_every` trades more computation for less activation memory: the step keeps about every that many-th activation
  and computes the ones between again in the backward pass. With `recompute_every=0`, `fit` chooses: a run of nine or
  more consecutive operations keeps about every k-th activation, k being the square root of the run's length rounded up
  (every 4th of 16), and a shorter run keeps them all.

```python
# in the session above, while it is open
model.fit(X, targets=y.reshape(-1, 1), optimizer=opt, loss="mse", epochs=20, batch_size=32,
          checkpoint_every=100, checkpoint_path="train.ckpt",    # recovery: a file every 100 batches
          recompute_every=0)                                     # memory: recompute activations, the stride chosen by fit
```

The trained parameters are the same numbers with and without `recompute_every`. It has no effect on a step with a random
operation such as dropout, which keeps every activation.

## Import weights

`load_state_dict` loads weights trained in PyTorch or published as a Hugging Face safetensors
checkpoint into a `Sequential` model. Pass a PyTorch `state_dict()` (tensors on the CPU, or NumPy
arrays), or the path of a `.safetensors` file or of a checkpoint directory. The keys are the ones
`state_dict()` gives and a `torch.nn.Sequential` of the same modules uses: `<index>.weight` and
`<index>.bias` (activations count as modules), a batch norm's `running_mean`, `running_var` and
`num_batches_tracked`, an LSTM's `weight_ih_l0` ... `bias_hh_l1_reverse`, a `MultiheadAttention`'s
`in_proj_weight`, `in_proj_bias`, `out_proj.weight` and `out_proj.bias`. Use `names={0: "fc1", 2: "fc2"}` and
`prefix="model."` for tensors named another way. Weights keep PyTorch's layouts: a `linear` weight is
`(out_features, in_features)`, a `conv2d` weight `(out_channels, in_channels, kernel_size, kernel_size)`.
float16, bfloat16, float32 and float64 tensors are converted to float32. With `strict=True` (the default) a
missing key, an unexpected key or a tensor of the wrong shape raises `RuntimeError` in PyTorch's words, and
nothing is loaded; with `strict=False` the keys the mapping does not give keep the model's values. As in
PyTorch, `load_state_dict` returns `(missing_keys, unexpected_keys)`. After loading, `predict` uses the
weights, and the next `fit` starts from them.

In a session, `load_weights` writes named tensors into tensors you made with `tensor`. `linear` takes
PyTorch's `(out_features, in_features)` weight, as `torch.nn.functional.linear` does, so a PyTorch linear
weight loads as it is; add `"transpose"` to load one into the `(inputs, outputs)` weight a `matmul` takes.

<!-- block: import-weights -->
```python
import numpy as np
import mojolearn
from mojolearn import ops

# the state_dict of torch.nn.Sequential(Linear(4, 16), ReLU(), Linear(16, 2))
rng = np.random.default_rng(0)
state = {"0.weight": rng.standard_normal((16, 4), dtype=np.float32),
         "0.bias": np.zeros(16, dtype=np.float32),
         "2.weight": rng.standard_normal((2, 16), dtype=np.float32),
         "2.bias": np.zeros(2, dtype=np.float32)}
X_new = rng.standard_normal((32, 4), dtype=np.float32)

imported = mojolearn.Sequential().linear(16).relu().linear(2)
missing, unexpected = imported.load_state_dict(state)  # both empty: every key matched
logits = imported.predict(X_new)

# the same weights in a session
with ops.Session() as s:
    w1 = s.tensor(np.zeros((16, 4), dtype=np.float32))
    b1 = s.tensor(np.zeros((1, 16), dtype=np.float32))
    w2 = s.tensor(np.zeros((2, 16), dtype=np.float32))
    b2 = s.tensor(np.zeros((1, 2), dtype=np.float32))
    s.load_weights(state, [(w1, "0.weight"), (b1, "0.bias"), (w2, "2.weight"), (b2, "2.bias")])
    hidden = s.linear(s.tensor(X_new), w1, b1, activation="relu")
    logits_session = s.numpy(s.linear(hidden, w2, b2))
```

## Import a model

`mojolearn.import_model` loads a whole trained model for inference: its operations and its weights.
Pass the path of an exported ONNX file (opset 13 or later), or a graph returned by
`mojolearn.importers.onnx.read`. Export a PyTorch model before importing its artifact. The
import returns a `Program`: `run` takes new input arrays, runs every
operation of the model on the device in one call and returns the outputs, with the same results on
Apple, NVIDIA and AMD GPUs and on the CPU. The weights are copied to the device once, when the model is
imported. `save` writes the program and its weights, and `load_program` reads the file back on any
install, a GPU install or the CPU-only install.

A program runs arrays of one fixed shape. `shapes` sets every input axis the model leaves open, such as
the batch, by input name; `inputs` and `outputs` list each input and output as its name, shape and
dtype. float16, bfloat16 and float32 weights are used exactly; float64 weights are rounded to float32
once.

<!-- block: import -->
```python
import numpy as np
import mojolearn
from mojolearn import ops

# cnn.onnx: Conv(3 -> 4, 3 x 3, padding 1), Relu, MaxPool(2), Flatten, Gemm(64 -> 10),
# with the input named "x" and an open batch axis
model = mojolearn.import_model("cnn.onnx", shapes={"x": (8, 3, 8, 8)})
print(model.inputs)    # [('x', (8, 3, 8, 8), 'float32')]
print(model.outputs)   # [('y', (8, 10), 'float32')]

rng = np.random.default_rng(0)
images = rng.standard_normal((8, 3, 8, 8), dtype=np.float32)
logits = model.run(images)            # (8, 10)
model.save("cnn.program")

with ops.Session() as s:
    served = s.load_program("cnn.program")
    logits_served = served.run(images)  # equal to logits, bit for bit
```

An import supports the operations `mojolearn.importers.supported_ops()` lists, each with the attribute
values it accepts ([What Mojolearn imports](import_formats.md) shows the table). A model that uses anything else raises `mojolearn.importers.UnsupportedModel`, which
names every node the import cannot run, so one attempt shows every change the model needs.
Imported models run inference only; to train, build the model with `Sequential` or a session and load
its weights as in [Import weights](#import-weights).

## Import a pretrained model

Export a pretrained PyTorch model to ONNX, then import the artifact. The example
below uses torchvision's ResNet-18 with its published ImageNet weights and
classifies a batch of four images. PyTorch prepares the artifact; the imported
program owns its graph and weights and runs without it.

<!-- block: import-pretrained -->
```python
import numpy as np
import torch
import torchvision
import mojolearn

weights = torchvision.models.ResNet18_Weights.DEFAULT
net = torchvision.models.resnet18(weights=weights)

torch.onnx.export(net.eval(), (torch.zeros(4, 3, 224, 224),), "resnet18.onnx",
                  input_names=["input"], opset_version=17, dynamo=False)
model = mojolearn.import_model("resnet18.onnx")
print(model.inputs)    # [('input', (4, 3, 224, 224), 'float32')]

# four normalized 224 x 224 RGB images, as weights.transforms() prepares them
rng = np.random.default_rng(0)
images = rng.standard_normal((4, 3, 224, 224), dtype=np.float32)
logits = model.run(images)            # (4, 1000)
classes = logits.argmax(axis=1)
labels = [weights.meta["categories"][c] for c in classes]
model.save("resnet18.program")
```

The program takes inputs of the exported shape. For multiple model inputs, pass
an example tuple to the exporter; integer token IDs need integer example tensors.
To support different batch sizes, export an open batch axis using
`dynamic_axes={"input": {0: "batch"}}`, then supply a fixed shape at import, such as
`shapes={"input": (16, 3, 224, 224)}`. Changed source weights take effect only after
exporting and importing a new artifact.

## Verify a model on another GPU

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. You can check this
for your own model. `Program.save` and `Sequential.save` write a report
beside the model file, `<file>.verify.json`. The report holds the model's outputs on a fixed set of
seeded inputs, by digest. Copy both files to the other machine and run `python -m mojolearn verify-model`
there. It loads the model, runs it on the same inputs and compares every output with the report.

<!-- block: verify-model -->
```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((256, 4), dtype=np.float32)
labels = (X[:, 0] > X[:, 1]).astype(np.int64)
clf = mojolearn.Sequential().linear(16).relu().linear(2)
clf = clf.configure(mojolearn.nn.CrossEntropyLoss(), mojolearn.optim.Adam(lr=0.01))
clf = clf.fit(X, labels, epochs=5, batch_size=32, seed=0)
clf.save("classifier.ckpt", optimizer=False)   # also writes classifier.ckpt.verify.json
```

On the other machine, with `classifier.ckpt` and `classifier.ckpt.verify.json` in the current directory:

```bash
python -m mojolearn verify-model classifier.ckpt
```

```text
model    classifier.ckpt  kind=sequential-export  sha256=3f1c...
         description=9a0e...  bytes=1204
install  mojolearn <version>  numeric_mode=identical  vendor=cuda  device=NVIDIA L40S, <driver>
input    X  shape=16x4  dtype=float32  digest=5b2d...  (seeded, seed 0)
output   output  shape=16x2  digest=c47a...  MATCH
expected classifier.ckpt.verify.json: mojolearn <version>  vendor=metal  device=Apple M4 Max
verdict  MATCH
```

The report lists:

- the install: the Mojolearn version, numeric mode, vendor and device;
- the model file: its SHA-256 and its description hash, which covers the layers or operations but not
  the weights. A checkpoint and an export of the same model have the same description hash;
- every input: its shape, dtype and digest;
- every output: its shape and digest, and with an expected report, `MATCH` or `DIFFER`.

The verdict is `MATCH` only when the model file, every input and every output equal the expected
report's. Options:

- `--expect REPORT.json` compares with a report written elsewhere, instead of the one beside the model.
- `--inputs FILE.npz` runs the model on your own arrays, one per model input. A report written this way
  is checked with the same `--inputs` file.
- `--out REPORT.json` saves this machine's report. `--json` prints it as JSON.

The exit status is 0 when every output matches, or when there is no report to compare with. It is 1 when
anything differs, 2 for a usage error and 4 when the model cannot run. The same check works for a
captured or imported program saved with `save`, and for a model saved on the CPU-only install.

## Numeric modes

Both entry points take `numeric_mode`: `Sequential(numeric_mode=...)` and
`ops.Session(numeric_mode=...)`. The default is `identical`.
See [Numeric modes](numeric_modes.md).
