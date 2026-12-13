# PyTorch and MAX

Mojolearn runs a whole PyTorch model as one Mojolearn program and trains Mojolearn models on PyTorch
and MAX data. The framework holds the tensors and moves them; every operation on the data is Mojolearn's.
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
x = torch.randn(8, 3, device="cuda")  # "mps" on a Mac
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

CUDA and ROCm tensors on GPU zero use device buffers. Other tensors, including
Apple MPS tensors, use host staging and return outputs to the input's device.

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
model.compile(loss="mse", optimizer="sgd", lr=0.125)
model.fit(x.cpu().numpy(), y.cpu().numpy(), epochs=1, batch_size=2)

parameters = torch.from_numpy(np.asarray(model.params_)).to("cuda")
curve = torch.from_numpy(np.asarray(model.loss_curve_))
```

To continue a fit, call `fit` again with `resume=True`; it keeps the parameters, both optimizer moments
and the training state. Across processes, save the model and load it back before resuming.

## Train on MAX data

`mojolearn.adapters.max` converts MAX buffers to the arrays Mojolearn takes and hands results back as
MAX buffers:

```python
import mojolearn
from mojolearn.adapters import max as ml_max

x = ml_max.to_array(x_buffer)       # a max.driver.Buffer or a MAX Tensor
y = ml_max.to_array(y_buffer)

model = mojolearn.LinearRegression().fit(x, y)

predictions = ml_max.to_buffer(model.predict(x))   # a max.driver.Buffer in host memory
```

`to_array` does not copy a buffer in host memory; a buffer on a GPU is first copied to host memory by
MAX (`Buffer.to(CPU())`). `to_buffer` returns a host buffer over the result's memory, without a copy;
move it to a GPU with `Buffer.to(device)`. Both take contiguous float32, float64, float16, int8, int32,
int64, uint8, uint16 and uint32 data and refuse other element types and strided layouts instead of
converting them; `to_buffer` also refuses a read-only array, which MAX would copy. A read-only
view from `to_array` is accepted by Mojolearn's calls, which only read their inputs. The module needs MAX:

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
