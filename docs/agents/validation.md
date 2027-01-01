# Validation: know before running

Two questions, and neither runs anything: does a plan fit together (`catalog.validate`, before you write the program), and what
would a program meet (`Program.validate`, once it is captured or loaded).

## A plan: `catalog.validate`

Give the operations you intend to call, by their paths, and the shapes of the inputs. You need no data and no session.

```python
import json
import mojolearn as ml

plan = {
    "inputs": {"X": {"shape": [200, 8]}, "y": {"shape": [150]}},
    "steps": [
        {"name": "scaled", "operation": "preprocessing.StandardScaler.fit_transform", "arrays": {"X": "X"}},
        {"name": "model", "operation": "linear_model.Ridge.fit", "settings": {"alpha": 0.1},
         "arrays": {"X": "scaled", "y": "y"}},
    ],
}
report = json.loads(ml.catalog.validate(json.dumps(plan)))
for problem in report["problems"]:
    print(problem["step"], problem["argument"], problem["message"], problem["alternatives"])
```

| Member of the plan | Content |
|---|---|
| `inputs` | `{name: {"shape": [...], "dtype": "F32"}}` |
| `steps` | in order: `operation`, a path or `Class.method`; `arrays`, `{argument: the name of an input or of an earlier step}`; `values`, the other arguments; `settings`, the parameters a method's class is made with; `object`, for a method: the step that made or fitted the object; `name`, by which later steps use its answer (`qr` its first answer, `qr.R` its answer `R`) |
| `gradient` | the inputs whose gradient you will ask |

| Member of the report | Content |
|---|---|
| `valid` | true when there is no problem |
| `steps` | for each its `devices`, how a mapped program calls it (`vmap`), and the `name`, `shape` and `dtype` of its answers |
| `problems` | `error`, `step`, `operation`, `argument`, `message`, and `alternatives`: what would be taken, such as the nearest operations, the types, the devices, or the arguments that have a derivative |
| `unknown` | what only the call decides, such as a shape that depends on the data |

Pass `device="gpu"` to ask that every step runs there.

Name an operation as you will write it: `linalg.solve`, `linear_model.Ridge.fit`, a session's own `matmul`, or the path by which a
session makes an object and calls its methods (`bayesopt.single_task_gp`, `bayesopt.posterior`):

```python
plan = {
    "inputs": {"X": {"shape": [64, 8]}, "W": {"shape": [8, 3]}, "labels": {"shape": [64], "dtype": "I32"}},
    "steps": [
        {"name": "scores", "operation": "matmul", "arrays": {"input": "X", "other": "W"}},
        {"name": "loss", "operation": "cross_entropy", "arrays": {"input": "scores", "target": "labels"}},
    ],
    "gradient": ["W"],
}
```

A method's `object` ties it to its fit: `Ridge.predict` with `"object": "model"` is refused when its `X` has another count of
columns than the `X` that `model` was fitted on, and its answer has as many columns as the fitted `y`. A method the class does not
have, such as `Ridge.transform`, is refused with those it has.

A gradient that ends at a step function (`argmax`) or at `detach` is listed under `unknown`, not under `problems`: a backward
passes nothing back there and raises nothing.

## A program: `Program.validate`

`Program.validate` answers what a run of a captured program, or a gradient through it, would meet. It runs nothing.

```python
import numpy as np
import mojolearn as ml

with ml.ops.Session() as s:
    x = s.tensor(np.ones((8, 3), np.float32))
    w = s.tensor(np.zeros((3, 1), np.float32))
    program = s.capture(inputs=[x], outputs=[s.matmul(x, w)])
    report = program.validate(training=True)

if not report["valid"]:
    for problem in report["problems"]:
        print(problem["error"], problem["node"], problem["op"], problem["message"])
```

| Argument | Meaning |
|---|---|
| `device` | the device the answers are for, `gpu` or `cpu`; the session's own without it |
| `mode` | the numeric mode the guarantees are for, `identical` or `fast` |
| `training` | ask as `fit` does: the gradient of every parameter that can be trained |
| `wrt` | the names whose gradient is asked: `input0`, `input1`, ..., `parameter0`, `parameter1`, ... |

## The report

| Member | Content |
|---|---|
| `valid` | true when nothing asked for is refused |
| `problems` | each refusal: `error` (an identifier of [Errors](errors.md)), `node`, `op`, `message`, and `alternatives`: the arguments that have a derivative, or the device that runs the operation |
| `gradients` | a row for each name asked: `of`, `shape`, `status`, and where it ends `node`, `op`, `argument`, `arguments_with_rules`, `why` |
| `host_crossings` | the operations that read values back or run on the CPU: `node`, `op`, `kind`, `why` |
| `fusion` | for each optimization pass, the operations it would rewrite and when it is on |
| `guarantees` | `identical`: whether the answer has the same bits on every device; `broken_by`: what prevents it |
| `unverified` | the operations that no verify test covers, or `unknown` where the package's catalog is not there |
| `peak_memory` | the most the program holds at one time: `bytes`, the sum of `value_bytes`, `gradient_bytes` (with `training=True`) and `parameter_bytes`; `node`, the operation where that is; `largest_node` and `largest_bytes`, its largest value (-1: an input); `device_bytes`, the device's memory (0 where it is not known). A training step holds at most these bytes, and may hold fewer. A program that needs more than the device has is a problem, `OUT_OF_MEMORY`; on an Apple GPU, which shares the machine's memory, the bytes are stated and nothing is refused. An operation's own working memory and an optimizer's state are not counted; `Program.profile` measures a run. `unknown` where a shape depends on the data |
| `unknown` | what only a run can decide: `check`, `node`, `op`, `why` |

A gradient's `status` is `yes`; `no`, a backward is refused; `zero`, the operation passes nothing back; `unused`, no output
depends on it; or `unknown`.

Nodes are numbered as in `Program.inspect()`, which lists the program's operations, inputs, outputs and parameters.

## What each operation costs: `inspect(explain=True)`

```python
import json

with ml.ops.Session() as s:
    x = s.tensor(np.ones((8, 3), np.float32))
    program = s.capture(inputs=[x], outputs=[s.add(s.relu(x), s.relu(x))])
    report = program.inspect(explain=True)

for node in report["nodes"]:
    print(node["node"], node["op"], node["runs"], node["shape"], node["bytes"], node["rewritten_by"])
print(report["totals"]["peak_value_bytes"])
```

| Member | Content |
|---|---|
| `nodes` | for each operation: `op`; its `inputs` by name; `runs`, `gpu` or `cpu`; the `shape`, `dtype` and `bytes` of its value; `crossing`, what it reads back to the host and why; `rewritten_by`, the optimization passes that change it in an ordinary run; `last_run`, what its function's call copied |
| `totals` | the operations on each device, the host crossings, the bytes of the inputs, outputs and parameters, and `peak_value_bytes`, the most bytes the values hold at one time |
| `passes`, `unknown` | as the validation's `fusion` and `unknown` |

A value is null where only the call says it. `optimize=True` explains the program after its passes, and a program made by `vmap`
is explained like any other.

## What to do with it

1. Repair every problem. For `UNSUPPORTED_GRADIENT`, `arguments_with_rules` says which arguments can be learned.
2. Remove a host crossing that lies inside a loop. One at the end costs one copy.
3. Say in your answer what is `unverified` and what is `unknown`.
