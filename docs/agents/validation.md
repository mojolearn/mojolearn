# Validation: know before running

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
| `problems` | each refusal: `error` (an identifier of [Errors](errors.md)), `node`, `op`, `message` |
| `gradients` | a row for each name asked: `of`, `shape`, `status`, and where it ends `node`, `op`, `argument`, `arguments_with_rules`, `why` |
| `host_crossings` | the operations that read values back or run on the CPU: `node`, `op`, `kind`, `why` |
| `fusion` | for each optimization pass, the operations it would rewrite and when it is on |
| `guarantees` | `identical`: whether the answer has the same bits on every device; `broken_by`: what prevents it |
| `unverified` | the operations that no verify test covers, or `unknown` where the package's catalog is not there |
| `peak_memory` | `unknown`: only a run says it |
| `unknown` | what only a run can decide: `check`, `node`, `op`, `why` |

A gradient's `status` is `yes`; `no`, a backward is refused; `zero`, the operation passes nothing back; `unused`, no output
depends on it; or `unknown`.

Nodes are numbered as in `Program.inspect()`, which lists the program's operations, inputs, outputs and parameters.

## What to do with it

1. Repair every problem. For `UNSUPPORTED_GRADIENT`, `arguments_with_rules` says which arguments can be learned.
2. Remove a host crossing that lies inside a loop. One at the end costs one copy.
3. Say in your answer what is `unverified` and what is `unknown`.
