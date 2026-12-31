# Mojolearn for coding agents: getting started

Mojolearn is one core library for machine learning, neural networks and scientific computing, used from Python, C, C++, Rust,
Go, Julia, R, MATLAB, Lean and Mojo. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

You do not need to read its API reference. The command `mojolearn` ships with every language's package, needs no Python, and
answers what the installed library has:

```sh
mojolearn installed                                       # the version, the counts, the library in use
mojolearn example "ridge regression"                      # a whole program to start from
mojolearn search "sparse solve" --differentiable          # the operations that match
mojolearn describe linear_model.Ridge --language rust     # one operation, and how Rust calls it
mojolearn verify --quick                                  # this machine against the recorded references
```

## The order of work

1. Read what is installed, and compare its version with the documentation you use.
2. Find a recipe or an operation: [Discovery](discovery.md).
3. Describe every operation before you call it. Use the names, shapes and types it gives.
4. Compose one program from the parts: [Composition](composition.md).
5. Validate it before it runs: [Validation](validation.md).
6. Run it. On a failure act on the error's identifier: [Errors](errors.md).
7. Verify the result on another device: [Verification](verification.md).

## A first program

```python
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((500, 3)).astype(np.float32)
y = X @ np.array([2.0, -1.0, 0.5], dtype=np.float32) + 3.0

model = ml.linear_model.Ridge(alpha=0.1).fit(X, y)
print(model.coef_, model.intercept_, model.fitted_digest())
```

`fitted_digest()` is 64 hexadecimal digits over the fitted model. The same fit gives the same digits on every device and in
every language.

## Conventions

| Subject | Rule |
|---|---|
| Names | those of the library an operation's users know: scikit-learn, SciPy, NumPy, PyTorch, statsmodels, lifelines |
| Defaults | the same on every run. A fit without a seed uses a fixed one; a splitter that shuffles without a seed draws a new one |
| Functions of your own | captured programs, never callbacks: a loss, a right-hand side, a constraint, a density |
| Arrays | read where they are. A float32 row-major array needs no conversion |
| Numeric mode | `identical` by default; `fast` gives up equal bits for speed |

## The agent skill

The repository has a skill in the Agent Skills layout, `skills/mojolearn/`, with a page for each language. Install that
directory where your agent reads its skills.
