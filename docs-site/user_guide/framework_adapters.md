# PyTorch and MAX

Mojolearn runs a whole exported PyTorch model (exported to ONNX, then imported) as one Mojolearn
program and trains Mojolearn models on PyTorch and MAX data. It does not import a `torch.nn.Module`
object directly. The framework holds the tensors and moves them; every operation on the data is Mojolearn's.
Mojolearn runs whole models only: there is no entry point for running Mojolearn operations inside a
PyTorch or MAX graph.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Run an exported PyTorch model

Export the model once, then import its graph and weights into Mojolearn:

```python
import torch
import mojolearn

model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2)).eval()
example = torch.ones(8, 3)
torch.onnx.export(model, (example,), "model.onnx", input_names=["input"],
                  opset_version=17, dynamo=False)
program = mojolearn.import_model("model.onnx", numeric_mode="identical")
x = torch.randn(8, 3, device="cuda")  # or a CPU tensor
y = program.run_torch(x)
```

The export is explicit preparation in PyTorch. Import creates a native model with
its own graph and weight snapshot. Each `run_torch` call captures the input tensor
metadata once and executes the whole model. Outputs are inference tensors on the
first input's device; an `argmax` output uses `int32`.

- Input shapes are fixed by the artifact or the `shapes` argument at import.
- To use changed weights, export and import an updated artifact. Existing programs
  retain their original weights.
- Unsupported graph operations produce an `UnsupportedModel` error naming the
  unsupported nodes.
- Imported models default to `identical`. See [Numeric modes](numeric_modes.md).

CUDA and ROCm tensors on GPU zero stay on the GPU: nothing crosses host memory. Each
input is copied once on the device into the program's input buffer, and each output is
made once on the input's device and returned as a PyTorch tensor over that memory, without
a copy. Tensors
on another GPU are refused with a message naming `.to('cuda:0')` or `.cpu()`. An Apple MPS
tensor is not read: Mojolearn reads host memory and CUDA or ROCm device memory, and refuses an
Apple GPU tensor with a message naming `.cpu()`. CPU tensors are read where they lie and the
outputs are CPU tensors.

A tensor a call writes is written on the GPU too: the tensor of the `mojolearn.nn.init` functions, `out=` of the
`mojolearn.special`, `mojolearn.fft` and `spatial.distance.cdist` / `pdist` functions, the gradients of
`clip_grad_norm_`, and an optimizer's parameters and gradients:

```python
from mojolearn import AdamW

w = torch.randn(8, 3, device="cuda")
optimizer = AdamW([w], lr=1e-3)
optimizer.step([torch.ones_like(w)])  # w changes on the GPU
```

The parameters and gradients of one step are all on the GPU or all in host memory.

## Run with array inputs

The same imported program accepts array inputs and can be saved:

```python
import numpy as np

y = program.run(np.ones((8, 3), dtype=np.float32))
program.save("model.mlprog")
```

For an artifact with an open input dimension, supply its fixed shape at import:
`mojolearn.import_model("model.onnx", shapes={"input": (8, 3)})`.

## Train on PyTorch data

Train a Mojolearn `Sequential` model on PyTorch tensors with the ordinary API: the forward pass, backward
pass, optimizer, batches and epochs all run in Mojolearn. Pass the data as arrays and read the fitted
state back as arrays:

```python
import numpy as np
import torch
import mojolearn

x = torch.randn(8, 1, device="cuda")
y = 2 * x + 1

model = mojolearn.Sequential(numeric_mode="identical").linear(1)
model.configure(mojolearn.nn.MSELoss(), mojolearn.optim.SGD(lr=0.125))
model.fit(x.cpu().numpy(), y.cpu().numpy(), epochs=1, batch_size=2)

parameters = torch.from_numpy(np.asarray(model.params_)).to("cuda")
curve = torch.from_numpy(np.asarray(model.loss_curve_))
```

To continue a fit, call `fit` again with `resume=True`; it keeps the parameters, both optimizer moments
and the training state. Across processes, save the model and load it back before resuming.

## Arrays from PyTorch, JAX, TensorFlow and MAX

Every estimator method and every function takes PyTorch tensors, JAX arrays and TensorFlow tensors as
they are, and MAX buffers once `mojolearn.adapters.max` is imported. An array in host memory is read
where it lies, through DLPack, without a copy.

A PyTorch, CuPy, JAX or MAX array on a CUDA or ROCm GPU is read on the GPU, and the arrays the call
returns are on that GPU:

```python
import torch
import mojolearn as ml

X = torch.randn(1000, 8, device="cuda")
y = X @ torch.arange(8.0, device="cuda")

search = ml.model_selection.GridSearchCV(ml.linear_model.Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=5)
search.fit(X, y)              # the folds, the fits and the scores are made on the GPU
predicted = search.predict(X)  # a tensor on the GPU
```

- The array is on GPU zero of the installation's vendor. An array on another GPU, and any GPU array given to a CPU
  installation, is refused before anything is copied; move it with the library's own call (`x.to("cuda:0")`, `x.cpu()`).
- `X` is a float32 array for most estimators; float64 and int32 rows are rounded to float32 on the GPU where the estimator
  computes in float32. `y` is float32, or int32 for class labels. `sample_weight` is float32.
- An array the operation reads in host memory is copied there once, in its own element type: int64 or float64 `y` beside
  such an `X`, and every array of an operation whose algorithm runs on the CPU. With `device="cpu"` every array is.
- A transposed or stepped PyTorch or CuPy view is laid out row by row on the GPU first.
- A TensorFlow tensor on a GPU, and a PyTorch tensor on an Apple GPU, are copied to host memory once by their library.

When the first array argument of a call is a PyTorch, CuPy, JAX, TensorFlow or MAX array, the arrays
the call returns are arrays of that library, over Mojolearn's output memory without a copy:

- the methods that return arrays: `predict`, `predict_proba`, `predict_log_proba`,
  `decision_function`, `transform`, `fit_transform`, `inverse_transform`, `score_samples`,
  `kneighbors` and every other method that returns arrays computed from its input;
- every function (`mojolearn.fft`, `mojolearn.linalg`, `mojolearn.signal`, `mojolearn.stats`,
  `mojolearn.metrics` and the others) that returns arrays.

The first array argument decides: X, else y, for a method; the first array for a function. Fitted
attributes such as `coef_` and `classes_`, scalars and the estimator returned by `fit` are unchanged.
An array of strings, objects or date-times, such as the string classes a classifier predicts, stays a
NumPy array. NumPy arrays, lists, pandas, Polars and PyArrow inputs return what they returned before.
The functions of `mojolearn.nn.init` fill the tensor they are given, as PyTorch's do: a CPU tensor in host memory, and a
contiguous float32 PyTorch, CuPy or MAX tensor on the GPU in GPU memory, without a copy through the host
(`mojolearn.nn.init.kaiming_uniform_(layer.weight.data)`). They return the tensor. JAX and TensorFlow arrays cannot be
changed and are refused.

Mojolearn's own `Array` hands its memory to any library through DLPack (`torch.from_dlpack(a)`) and
the Arrow PyCapsule interface (`pyarrow.array(a)`).

## Train on MAX data

With `mojolearn.adapters.max` imported, MAX buffers go to Mojolearn as they are, and a call whose
first array is a MAX buffer returns MAX buffers:

```python
import mojolearn
from mojolearn.adapters import max as ml_max

model = mojolearn.LinearRegression().fit(x_buffer, y_buffer)   # max.driver.Buffer or MAX Tensor
predictions = model.predict(x_buffer)                          # a max.driver.Buffer on x_buffer's device
```

`ml_max.to_array(buffer)` returns a NumPy array over a buffer's memory (a buffer on a GPU is first
copied to host memory by MAX), and `ml_max.to_buffer(result)` returns a host MAX buffer over a
result's memory, without a copy. The module needs MAX:

```sh
pip install max
```

## Install

`run_torch` needs PyTorch; the `torch` extra installs it:

```sh
pip install "mojolearn[torch]"
```

On AMD GPUs, install PyTorch's ROCm build before Mojolearn:

```sh
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
pip install mojolearn-amd
```

On AMD, PyTorch and Mojolearn share one ROCm runtime in a process. Import Mojolearn before PyTorch, and
PyTorch uses the runtime Mojolearn loaded:

```python
import mojolearn
import torch
```

To import PyTorch first, start Python with PyTorch's bundled ROCm libraries first on the library path,
so Mojolearn uses the runtime PyTorch loaded:

```sh
export LD_LIBRARY_PATH="$(python -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))'):$LD_LIBRARY_PATH"
```

In the other order without that setting, `import mojolearn` raises an `ImportError` that names both
setups.

`import mojolearn` never imports PyTorch or MAX.
