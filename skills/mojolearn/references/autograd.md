# Gradients

Record the session, mark what is learned, call `backward` on one number:

```python
import numpy as np
import mojolearn as ml

field = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
target = np.array([0.25, 0.5, 0.25, 0.0], dtype=np.float32)

with ml.ops.Session(record=True) as s:
    u0, wanted = s.tensor(field), s.tensor(target)
    rate = s.tensor(np.array([0.1], np.float32), requires_grad=True)
    adam = s.optimizer("adam", lr=0.02)
    for step in range(100):
        u = s.pde.heat(u0, diffusivity=rate, dt=1.0, steps=1)
        s.backward(s.mse_loss(u, wanted))
        s.step(adam, [rate])
        s.reset()                     # drops this pass's graph; tensors you made stay
    learned = s.numpy(rate)
```

1. Check `differentiable_in` with `mojolearn describe` before you ask a gradient in an argument. Not every argument of a
   differentiable function has a rule.
2. A number that is learned is a tensor of one element, given where the function takes the number.
3. `backward` adds to the stored gradients. Call `zero_grad` or `reset` before the next one. With `create_graph=True` it
   replaces them; clear them before the ordinary `backward` that follows.
4. Solvers (`integrate.solve_ivp`, `sde.sdeint`, `dae.solve_dae`, `dde.solve_dde`, `pde.*`, `sparse.linalg.*`) differentiate
   the steps they took, or by the implicit rule. Do not differentiate a solver by finite differences.

| You need | Call |
|---|---|
| The gradient of a number, stored | `backward(loss)`, then `grad(h)` |
| Gradients without touching the stored ones | `vjp(output, inputs, v)` |
| A directional derivative | `jvp(output, inputs, u)` |
| A Hessian times a vector | `hvp(loss, params, v)` |
| To differentiate again | `vjp(..., create_graph=True)` or `backward(loss, create_graph=True)` |
| To hold a value constant | `detach(h)` |
| A rule of your own | `custom_op(forward, backward, saved=...)`, checked with `ops.gradcheck`; `custom(op, x)` answers a list, a tensor an output |

An `UNSUPPORTED_GRADIENT` error carries in `supported` the arguments that have a rule. Change which argument you learn,
`detach` the value if it is a constant, or write the rule with `custom_op`. Never replace the gradient silently.
