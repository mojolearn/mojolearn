# Mojolearn backend for Triton Inference Server

`libtriton_mojolearn.so` serves Mojolearn models from [Triton Inference Server](https://github.com/triton-inference-server/server).
It is a thin adapter over the core's C library (`src/capi/mojolearn_core.h`, `libmojolearn_core`): it loads a saved
model into one state per model instance, hands each batch's tensors to the core as borrowed descriptors, makes one
core call, and writes the answer into Triton's response. Every check of the data, every size and form of an answer and
every refusal is the core's.

Written against the Triton backend API of release tag **r24.12** (backend API 1.19; the `core`, `common` and `backend`
repositories at that tag) and the core's C interface ABI 15.

To serve Mojolearn over another protocol, use Triton or your own service around one of the language packages; the
project ships no server of its own (an Arrow Flight server is a server, not an adapter, and is not part of it).

## Build

Inside the Triton container of the same release (`nvcr.io/nvidia/tritonserver:24.12-py3`), with the core library
built (`tools/ops/capi_build.sh`):

```
apt-get install -y cmake g++ git rapidjson-dev
cmake -S triton -B build -DMOJOLEARN_CAPI_DIR=$PWD/src/capi -DMOJOLEARN_LIB_DIR=<dir of libmojolearn_core.so> \
      -DMOJOLEARN_RUNTIME_LIB_DIR=<dir of libKGENCompilerRTShared.so and libAsyncRTMojoBindings.so>
cmake --build build -j"$(nproc)"
cmake --install build --prefix /opt/tritonserver      # -> /opt/tritonserver/backends/mojolearn/
```

CMake fetches Triton's three repositories at `TRITON_REPO_TAG` (default `r24.12`); nothing of Triton is vendored.
`MOJOLEARN_LIB_NAME` picks the core library (`mojolearn_core` for the CPU column, `mojolearn_core_<target>_<mode>`
for a GPU one); unset, `mojolearn_select` in `MOJOLEARN_LIB_DIR` chooses as for every other adapter. Every model the
server loads with this backend runs on that library's column. The AMD GPU library bounds MAX's device memory manager
to 1 GiB per process at its first use; `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE` in the server's environment sets
another size.

## Model repository

```
models/
  kmeans/
    config.pbtxt
    1/
      model.mojolearn          # the bytes of mojolearn_model_save (or a Python model's save, or a state blob)
```

```
name: "kmeans"
backend: "mojolearn"
max_batch_size: 64
input  [ { name: "X" data_type: TYPE_FP32 dims: [ -1 ] } ]
output [ { name: "predict" data_type: TYPE_INT32 dims: [ 1 ] reshape: { shape: [ ] } } ]
parameters: { key: "method"     value: { string_value: "predict" } }
parameters: { key: "model_file" value: { string_value: "model.mojolearn" } }
dynamic_batching { }
instance_group [ { kind: KIND_CPU count: 1 } ]
```

### Parameters

| key | value |
|---|---|
| `method` | the method to serve: `predict`, `predict_proba`, `transform`, `decision_function`, `score_samples`, `fit_transform`, a Program's `run`, ... (any method of the model's class) |
| `function` | instead of `method`: a function of the core by its path (`metrics.r2_score`); no model file |
| `model_file` | the file in the version directory (default `model.mojolearn`) |
| `model_format` | `model` (default: a model file, `mojolearn_model_load`) or `state` (a state blob, `mojolearn_state_load`) |
| `class` | optional: the class the file must hold; another class is refused when the model loads |
| `device` | optional: `gpu` or `cpu`, passed to the load as given (unset: the library's column) |
| `numeric_mode` | optional: `identical` or `fast`, set on the loaded model as given |
| `keyword.<name>` | a keyword of every call (`keyword.n_neighbors` = `5`): passed as text, read by the core as the parameter's type |

A function model passes `device` and `numeric_mode` as the function's own named values. Any other key is refused when
the model loads, never ignored.

### Inputs and outputs

- An input named `X` is the call's X, `y` its y, `sample_weight` its sample weights: each of any rank and number type
  (`TYPE_FP32`, `TYPE_FP64`, the integer types, `TYPE_BOOL`, `TYPE_FP16`, `TYPE_BF16`); the core reads it in place
  where it can and converts it once otherwise. Every other input is passed to the method by its own name (a Program's
  `run` reads its inputs this way). A function's inputs are its arrays by name.
- One output of a one-output method is that method's answer, whatever its name. Otherwise each output is named as
  the core names the method's outputs (`kneighbors`: `distances`, `indices`; a multi-output classifier's
  `predict_proba`: `predict_proba.0`, `predict_proba.1`, ...). A function's outputs are named as the function's.
- Declare an output's `data_type` as the type you want: the core writes it in that type. A classifier fitted on text
  labels answers its labels: declare that output `TYPE_STRING`. A score or a function's scalar output is one
  `TYPE_FP64` value.
- `TYPE_STRING` inputs are not taken.

### Batching

The core states for each method whether every answer row depends on its own input row alone
(`MOJOLEARN_INPUT_ROWS_INDEPENDENT`; today the tree, forest and extra-trees `predict` / `predict_proba` and the
StandardScaler / MinMaxScaler `transform` / `inverse_transform`). For such a method, the requests of a batch the
dynamic batcher formed are answered by ONE core call: their X (host memory, the same dtype and width) copied once
into one X and the answer cut once into the responses. If the core refuses that call, each request is served again
on its own, so each gets its own answer or its own refusal. Every other method answers each request by one core call
(a signal filter or a forecast answers rows that depend on their neighbours, so joining requests would change them):
the request's input is passed without a copy, and an answer the core can size is written straight into the response.
`max_batch_size` > 0 still lets a client send many rows in one request, which is one core call.

### Errors

A request the core refuses is answered with the core's text, which begins with the Python exception class
(`ValueError: ...` for X of the wrong width, a NaN where the model takes none, ...); `ValueError`, `TypeError`,
`KeyError`, `IndexError` and `AttributeError` answer Triton's `INVALID_ARG` (HTTP 400), `NotImplementedError`
`UNSUPPORTED`, anything else `INTERNAL`. The backend adds no check of the data. Its own words, beginning
`mojolearn backend:`, are for the configuration and for where Triton placed a buffer or an instance. Warnings the
core raises are written to the server log.

### Threads and instances

Each instance loads its own copy of the model; an instance runs one call at a time. Several instances (and several
models) run at once: the core takes its own locks where a model kind needs them, and shares its thread pool between
concurrent callers. The backend keeps no state shared between instances.

### GPU

Build against a GPU library of the core and use `KIND_GPU` instances on `gpus: [ 0 ]` (the core runs on the first
visible GPU; run one server per GPU under `CUDA_VISIBLE_DEVICES` to use several). Host inputs are uploaded by the core
inside the call. An input a client sends in CUDA shared memory is handed to the core as a device array, with no copy:
a Program's `run` reads it on the device; every other method refuses it in the core's words. A `KIND_GPU` instance on
the CPU library, and a GPU input to a `KIND_CPU` instance, are refused when they happen.

## Test plan

`triton/tests/run_in_container.sh` runs in the official Triton container on a CPU host: it builds the backend, fits
and saves a small KMeans with the core (`triton/tests/make_model.c`), serves it, and checks one request, one batched
request, a refused request and concurrent requests against the core's own answers. The host command is at the top of
the script; the results go to `summary.txt` in the mounted output directory. It first compares the glibc the core
library needs with the container's and stops in words when the library was built on a newer one (build the core
inside the container then).
