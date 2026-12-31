# Numerical differentiation

`mojolearn.differentiate` finds derivatives of a function of your own by finite differences, with an estimate of their error. The names, the
arguments and the result follow `scipy.differentiate`.

| You want | Function |
|---|---|
| The derivative of a function of one variable, at many points | `differentiate.derivative` |
| The gradient or the Jacobian of a function of several variables | `differentiate.jacobian` |
| The Hessian | `differentiate.hessian` |
| To know whether automatic differentiation gives the right gradient | `differentiate.check_gradient` |

The function is a saved program of `mojolearn.ops`, held by a `mojolearn.optimize.UserObjective`, as for `optimize.minimize`. Such a program has exact
derivatives of its own, which every optimizer uses. Finite differences are for checking them, and for a program whose gradient is not
the derivative of what it computes, such as one with `detach`. They are computed in 64-bit arithmetic on every device.

## A derivative at many points

```python
import numpy as np
from mojolearn import differentiate, ops, optimize

s = ops.Session(record=False)
x, k = s.full([1], 0.0), s.full([1], 0.0)
s.capture(inputs=[x, k], outputs=[s.exp(s.mul(k, x))]).save("grow.prog")
grow = optimize.UserObjective("grow.prog")

res = differentiate.derivative(grow, np.array([0.0, 1.0]), args=(2.0,))
print(res.df)        # [2.  14.7781122]: 2 exp(2 x)
print(res.success)   # [ True  True]
```

`x` and the arrays of `args` broadcast together, and each element stops by itself: `status` is 0 where the error met `tolerances`, -1 where it
began to grow, -2 after `maxiter` iterations and -3 where the function was not finite. `error` is the estimate of the error. For a function that ends at `x`,
`step_direction=1` keeps every point at or above it, and `-1` at or below. `initial_step` should be about the length over which
the function changes.

## Several variables

The first axis of `x` holds the variables, the others the points:

```python
s = ops.Session(record=False)
x = s.full([2, 1], 0.0)
w = s.tensor(np.array([[1.0, 2.0], [3.0, -1.0]], np.float32))
y = s.matmul(w, x)
s.capture(inputs=[x], outputs=[s.mul(y, y)]).save("squares.prog")
squares = optimize.UserObjective("squares.prog")

print(differentiate.jacobian(squares, np.array([1.0, 1.0])).df)   # [[ 6. 12.] [12. -4.]]
```

`hessian` takes a program that answers one value, and answers `ddf`.

## Checking a gradient

```python
check = differentiate.check_gradient(squares, np.array([1.0, 1.0]))
print(check.agrees.all())    # True
print(check.difference)      # autodiff - df, number by number
```

`autodiff` is what the optimizers see, in 32-bit arithmetic; `df` is the numerical derivative in the variables of `x`, in 64-bit. `agrees` is
`|difference| <= atol + rtol * |df|` for each number, with the defaults of `torch.autograd.gradcheck` (1e-5 and 1e-3). Read `error` first: where the
numerical derivative is itself uncertain, a difference of that size says nothing.

## Gradients of a derivative

In a recording session `df` and `ddf` carry gradients with respect to `x` and `args`, so a loss may hold a derivative: a slope to match, or
an equation to satisfy.

```python
s = ops.Session(record=True)
points = s.tensor(np.linspace(0, 1, 32, dtype=np.float32))
rate = s.tensor(np.array([0.5], np.float32), requires_grad=True)
slope = s.differentiate.derivative(grow, points, args=rate).df
s.backward(s.mean(s.square(slope)))
print(s.grad(rate))
```

`differentiate.difference_vjp` answers the same gradient without a session.
