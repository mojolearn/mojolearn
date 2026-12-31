# Compose your own models

Mojolearn's estimators are built from a set of native operations, and the same operations are yours
to build with. A model you assemble from them, whether a new layer stack, a training loop of your own,
a recurrent cell or an operation with its own gradient, runs on the same kernels as the library's own
models and keeps the same guarantee: in `identical` mode, it returns the same bits on Apple M-series,
NVIDIA and AMD GPUs, and on the CPU (x86-64 Linux and Apple silicon). For the same release, inputs,
seeds and settings, its trained parameters and its predictions are the same on every one of them.

There are four levels, from the most assembled to the most open:

| You want | Use |
|---|---|
| A network of standard layers, trained with one call | `mojolearn.nn.Sequential`: its layers, `configure`, `fit` |
| Your own training loop around such a network | `Sequential.train_step`, `loss_and_grads`, `apply_gradients` |
| Your own forward computation, loss and update | `mojolearn.ops.Session`: operations, `backward`, `optimizer`, `step` |
| A recurrence or a gradient Mojolearn does not ship | `Session.scan` for a cell of your own, `Session.custom_op` for a backward rule of your own |

The examples take NumPy arrays and need the `mojolearn[numpy]` extra (see [Install](../install.md)).

## Stack layers

`Sequential` takes its layers as PyTorch's `nn.Sequential` does, from `mojolearn.nn`:

```python
import mojolearn.nn as nn

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
```

A layer object declares a layer; the model owns the parameters. `nn.Linear(784, 128)` checks that its
input has 784 features; `nn.LazyLinear(128)` takes the width from the previous layer. The other way to
write the same model is the builder: every layer method appends a layer and returns the model, so
calls chain (`nn.Sequential().linear(128).relu().linear(10)`), and `append` takes a layer object or a
layer by name (`model.append("linear", 8)`). Both build the same model. Besides a straight stack, a
model can branch: `branch` and `concat` join the outputs of earlier layers, `residual_block` adds a
shortcut around a body, and `parallel` runs several branches on the same input and joins them along
the channels.

This model runs three convolutions of different widths side by side on 32-step sequences of 4
channels, then classifies them:

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.standard_normal((256, 4, 32), dtype=np.float32)       # (samples, channels, steps)
y = (X[:, 0].mean(axis=1) > X[:, 1].mean(axis=1)).astype(np.int64)

S = mojolearn.Sequential
wide = S().conv1d(8, 9, padding=4)
narrow = S().conv1d(8, 5, padding=2)
pooled = S().max_pool1d(3, stride=1, padding=1).conv1d(8, 1)

model = (S(input_shape=(4, 32))
         .parallel(wide, narrow, pooled).relu()     # 24 channels of 32 steps
         .flatten()
         .linear(2)
         .configure(mojolearn.nn.CrossEntropyLoss(), mojolearn.optim.Adam(lr=0.01)))
model.fit(X, y, epochs=10, batch_size=32, seed=0)
proba = model.predict_proba(X)
```

The branch models are copied into `model`; they are not trained themselves. The same builder takes
recurrent layers (`lstm`, `gru`, `rnn`), attention (`attention`, `multihead_attention`,
`transformer_block`), state-space blocks (`mamba1_block`, `mamba2_block`, `mamba3_block`),
convolutions, pooling and normalization in one, two and three dimensions, and a wide set of
activations. The full list is in the reference of `Sequential` and of `mojolearn.nn`. `configure` chooses the loss, the
optimizer and the learning-rate schedule; the parameters are initialized and the rows shuffled from
`seed`.

## Write your own training loop

`fit` runs whole epochs. To decide each step yourself, call `train_step` on one batch: it runs the
forward pass, the loss, the backward pass and one optimizer step, exactly as one batch of `fit` does,
and returns the batch's loss.

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((32, 4), dtype=np.float32)
y = X @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)

model = (mojolearn.Sequential().linear(16).relu().linear(1)
         .configure(mojolearn.nn.MSELoss(), mojolearn.optim.Adam(lr=0.01)))
for start in range(0, 32, 8):
    loss = model.train_step(X[start:start + 8], y[start:start + 8])
```

To change the gradient before the step, split it in two: `loss_and_grads` returns the loss and the
gradient of every parameter without stepping, and `apply_gradients` takes one optimizer step from the
gradient you pass. The pair gives the same parameters as one `train_step` when the gradient is
passed through unchanged.

```python
loss, grads = model.loss_and_grads(X[:8], y[:8])   # grads is laid out as model.params_
model.apply_gradients(grads * 0.5)
```

The parameters, the optimizer state and the step counter carry over between these calls and `fit`,
so `save` and `fit(..., resume=True)` see every step.

## Compose operations

`mojolearn.ops.Session` hands you the operations themselves: matrix products, elementwise and
reduction operations, activations, convolutions and pooling, losses, metrics, seeded data steps and
optimizers. Tensors stay on the device, each call returns an integer handle, and values come back to
Python only when you ask with `numpy` or `scalar`. In a recording session (`Session(record=True)`),
`backward` computes the gradients and `step` updates the parameters in place, with the optimizer state
kept on the device:

```python
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
X = rng.standard_normal((64, 4), dtype=np.float32)
Y = rng.standard_normal((64, 3), dtype=np.float32)
W = rng.standard_normal((4, 3), dtype=np.float32)

with ops.Session(record=True) as s:
    x, y = s.tensor(X), s.tensor(Y)
    w = s.tensor(W, requires_grad=True)
    opt = s.optimizer("adam", lr=0.01)
    for epoch in range(30):
        s.backward(s.mse_loss(s.matmul(x, w), y))
        s.step(opt, [w])             # w updated on the device
        s.reset()                    # drop this pass's graph; w and its optimizer state stay
    trained = s.numpy(w)
```

The optimizers and schedules are the ones `Sequential` uses. Second derivatives (`hvp`, `vjp`,
`jvp`), a model captured as a `Program` and trained in one call with `Program.fit`, and imported
weights are covered in [Build your own model](autograd.md), with a complete mixture-of-experts example.

## Tensor operations

Most research ideas are a graph of tensor operations. `ops.Session` has the ones PyTorch and NumPy users
reach for, under the same names and with the same broadcasting rules as NumPy. Every one of them records
its gradient in a recording session, is captured into a `Program` like any other operation, and keeps the
guarantee: in `identical` mode, it returns the same bits on Apple, NVIDIA and AMD GPUs and on the CPU.

| Group | Operations |
|---|---|
| Arithmetic | `add`, `sub`, `mul`, `div`, `neg`, `square`, `sqrt`, `rsqrt`, `pow`, `exp`, `log`, `abs`, `sign`, `reciprocal`, `minimum`, `maximum`, `clamp`, `matmul`, `outer`, `einsum` |
| Comparison and logic | `eq`, `equal` (one truth value), `not_equal`, `greater`, `greater_equal`, `less`, `less_equal`, `logical_not`, `logical_and`, `logical_or`, `logical_xor`, `any`, `all` |
| Selection | `where` (a tensor `select`), `masked_fill`, `index`, `index_select`, `take`, `gather`, `scatter`, `scatter_add`, `scatter_reduce`, `scatter_nd`, `slice`, `topk` |
| Layout | `reshape`, `flatten`, `squeeze`, `unsqueeze`, `permute`, `transpose`, `expand`, `cat`, `stack`, `split`, `pad`, `flip`, `roll`, `tile` (`repeat`), `repeat_interleave`, `tril`, `triu` |
| Reductions and scans | `sum`, `mean`, `max`, `min`, `argmax`, `argmin`, `var`, `std`, `logsumexp`, `cumsum`, `cumprod`, `cummax`, `cummin`, `sort`, `argsort` |
| Constructors | `full`, `arange`, `eye`, `one_hot` |

`einsum` contracts its operands from left to right, one matrix product per pair, and `cumprod` multiplies in
one fixed tree order (pairs, then pairs of pairs); both orders are the same on every device, so their results
are within rounding of PyTorch's and identical across GPUs. `sort` is stable. `scatter` writes the last of
several values that name one position (in row-major order of the index), where PyTorch leaves that choice
open. Shapes are fixed when an operation is recorded, so operations whose result size depends on the values,
such as `masked_select`, `nonzero` and `unique`, are not offered: keep the shape with `where` or
`masked_fill` and a mask. For a branch on a value, `where` selects between two tensors elementwise, and a
captured `Program` takes a condition with `run_if` and `while_loop`.

A causal attention score with `einsum`, a mask from `tril`, and the gradient of the queries:

```python
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
Q = rng.standard_normal((2, 5, 4), dtype=np.float32)    # (batch, steps, features)
K = rng.standard_normal((2, 5, 4), dtype=np.float32)

with ops.Session(record=True) as s:
    q, k = s.tensor(Q, requires_grad=True), s.tensor(K)
    scores = s.scale(s.einsum("bqd,bkd->bqk", q, k), 0.5)
    causal = s.tril(s.full((5, 5), 1.0))                 # 1.0 on and below the diagonal
    scores = s.masked_fill(scores, s.eq(causal, s.full((1, 1), 0.0)), -1e9)
    out = s.einsum("bqk,bkd->bqd", s.softmax(scores), k)
    s.backward(s.mean(s.square(out)))
    grad_q = s.grad(q)                                   # (2, 5, 4)
```

## A recurrent cell of your own

`scan` runs a cell you capture once at every step of a sequence, on the device, carrying its state
from step to step. Capture the cell from an inference session with
`inputs=[state_1, ..., state_k, x_t]` and `outputs=[next_state_1, ..., next_state_k, y_t]`. In a
recording session the scan is differentiable through every step, so `backward` and `step` train the
cell's weights. This is a tanh RNN cell, trained through a scan:

```python
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
W = (0.3 * rng.standard_normal((3, 4))).astype(np.float32)
U = (0.3 * rng.standard_normal((4, 4))).astype(np.float32)

with ops.Session() as c:
    h, x = c.tensor(np.zeros((2, 4), np.float32)), c.tensor(np.zeros((2, 3), np.float32))
    h2 = c.tanh(c.add(c.matmul(x, c.tensor(W)), c.matmul(h, c.tensor(U))))
    cell = c.capture(inputs=[h, x], outputs=[h2, h2])          # the next state, and the step's output

    with ops.Session(record=True) as s:
        w, u = s.tensor(W, requires_grad=True), s.tensor(U, requires_grad=True)
        xs = s.tensor(rng.standard_normal((5, 2, 3), dtype=np.float32))   # (steps, batch, features)
        ys, h_n = s.scan(cell, xs, s.tensor(np.zeros((2, 4), np.float32)), params=[w, u])
        s.backward(s.mean(s.mul(ys, ys)))
        s.step(s.optimizer("adam", lr=0.01), [w, u])
```

`params` hands the cell the training session's own trainable weights in place of the ones it was
captured with. `scan` also takes `reverse=True`, one `lengths` value per sequence for batches of
different lengths, and `checkpoint_every` to recompute steps in the backward pass instead of keeping
them all, with the same gradients to the bit.

## A backward rule of your own

`custom_op` gives an operation your own gradient, like `torch.autograd.Function`: a straight-through
estimator, gradient reversal, a clipped gradient, or a numerically stable gradient of a custom
activation. The forward and the backward are each a `Program` captured from an inference session.
The backward takes the tensors the forward saved and the incoming gradient of each output, and
returns one gradient per input. Call the operation with `custom`; `backward` then runs your rule on the
device and adds its gradients to the inputs' other contributions.

```python
import numpy as np
from mojolearn import ops

zeros = np.zeros((4, 3), np.float32)
with ops.Session() as cap:
    # forward: y = tanh(x), with y saved for the backward
    x = cap.tensor(zeros)
    forward = cap.capture(inputs=[x], outputs=[cap.tanh(x)])
    # backward: grad_x = grad_y * (1 - y * y)
    y, grad_y = cap.tensor(zeros), cap.tensor(zeros)
    dx = cap.mul(grad_y, cap.sub(cap.full((1, 1), 1.0), cap.mul(y, y)))
    backward = cap.capture(inputs=[y, grad_y], outputs=[dx])

    # check the rule against finite differences of the forward
    x0 = np.random.default_rng(0).standard_normal((4, 3)).astype(np.float32)
    ops.gradcheck(forward, backward, [x0], saved=[0])

    with ops.Session(record=True) as s:
        my_tanh = s.custom_op(forward, backward, saved=[0])
        w = s.tensor(np.ones((4, 3), np.float32), requires_grad=True)
        (y_w,) = s.custom(my_tanh, w)      # one tensor per output of the operation
        loss = s.scale(s.sum(y_w), 3.0)
        s.backward(loss)
        grad_w = s.grad(w)
```

`custom_op` checks the two programs against each other once: the counts, shapes and kinds of the
inputs, outputs, saved tensors and gradients must agree, and a mismatch raises `ValueError` naming it.
`gradcheck` compares the rule's gradients with finite differences of the forward, on the device and
from a seed. For a surrogate gradient that is deliberately not the forward's derivative, pass the rule
you intend as `expected`. A custom operation is first order: differentiating through it a second time
is refused. A captured program can call it, so `Program.fit` and a saved program keep both graphs.

## What keeps the bits

- Build from Mojolearn's operations. Every layer, operation, loss and optimizer step above runs on
  native kernels whose sums are taken in a fixed order, so a model composed from them inherits their
  identity.
- Your forward rules, backward rules, recurrent cells and checkpointed segments are captured
  programs, not Python functions. Mojolearn does not call back into Python while a model trains or
  runs: pass a captured `Program` wherever an operation takes one.
- `identical` is the default numeric mode. `Sequential(numeric_mode="fast")` and
  `ops.Session(numeric_mode="fast")` trade the identity for speed; see
  [Numeric modes](numeric_modes.md).
- Keep the computation inside the model. What your own code computes between calls, such as a change
  to the gradient before `apply_gradients`, is your code's arithmetic, and its bits are your code's.

## Check it on another machine

`Sequential.save` and `Program.save` write a report beside the model
file, `<file>.verify.json`, with the model's outputs on seeded inputs. Copy both files to another
machine running the same release and check them there:

```sh
python -m mojolearn verify-model model.ckpt
```

Every output is reported as `MATCH` or `DIFFER`. See
[Verify a model on another GPU](autograd.md#verify-a-model-on-another-gpu) and
[Verify on your hardware](verify.md).
