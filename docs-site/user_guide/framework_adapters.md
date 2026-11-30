# PyTorch and MAX

mojolearn runs a whole PyTorch model as one mojolearn program and trains mojolearn models on PyTorch
and MAX data. The framework holds the tensors and moves them; every operation on the data is mojolearn's.
mojolearn runs whole models only: there is no entry point for running mojolearn operations inside a
PyTorch or MAX graph.

In `identical` mode, mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Run an exported PyTorch model

Export the model once, then import its graph and weights into mojolearn:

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

Train a mojolearn `Sequential` model on PyTorch tensors with the ordinary API: the forward pass, backward
pass, optimizer, batches and epochs all run in mojolearn. Pass the data as arrays and read the fitted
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

Pass MAX buffers to mojolearn as arrays and hand the results back to MAX the same way:

```python
import numpy as np
import mojolearn
from max.driver import CPU, Buffer

x = x_buffer.to(CPU()).to_numpy()   # a device buffer moves to the host first
y = y_buffer.to(CPU()).to_numpy()

model = mojolearn.Sequential(numeric_mode="identical").linear(1)
model.compile(loss="mse", optimizer="sgd", lr=0.125)
model.fit(x, y, epochs=1, batch_size=2)

parameters = Buffer.from_dlpack(np.asarray(model.params_))
```

## Install

`run_torch` needs PyTorch; the `torch` extra installs it:

```sh
pip install "mojolearn[torch]"
```

On AMD GPUs, install PyTorch's ROCm build before mojolearn:

```sh
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
pip install mojolearn-amd
```

On AMD, PyTorch and mojolearn share one ROCm runtime in a process. Import mojolearn before PyTorch, and
PyTorch uses the runtime mojolearn loaded:

```python
import mojolearn
import torch
```

To import PyTorch first, start Python with PyTorch's bundled ROCm libraries first on the library path,
so mojolearn uses the runtime PyTorch loaded:

```sh
export LD_LIBRARY_PATH="$(python -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))'):$LD_LIBRARY_PATH"
```

In the other order without that setting, `import mojolearn` raises an `ImportError` that names both
setups.

`import mojolearn` never imports PyTorch or MAX.
