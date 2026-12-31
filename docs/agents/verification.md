# Verification: show that the bits are the same

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. The package carries the reference results
of its release, and one command checks a machine against them. It needs no network and no other library.

```sh
mojolearn env                          # the loaded library, its device, vendor and numeric mode
mojolearn verify --quick               # one test for each family
mojolearn verify                       # every test
mojolearn verify --lanes NAME,NAME     # the named tests: `mojolearn describe PATH` gives an operation's
mojolearn verify --cross-check         # this machine's GPU against its CPU
mojolearn verify --tamper-test         # shows that a changed input is caught
```

| Exit status | Meaning |
|---|---|
| 0 | every test matched its reference |
| 1 | a test differs from its reference |
| 2 | wrong usage |
| 3 | the loaded library is a `fast` one, which promises no equal bits |
| 4 | a test could not run on this machine |
| 5 | a test has no recorded reference |

Only 0 is a pass.

## Your own model

Saving a model or a program writes a report beside it, with its outputs on fixed inputs. Copy both files to the other machine:

```python
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.random((256, 4), dtype=np.float32)
y = X @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)

model = (ml.nn.Sequential().linear(16).relu().linear(1)
         .configure(ml.nn.MSELoss(), ml.optim.Adam(lr=0.01)))
model.fit(X, y, epochs=5, batch_size=32, seed=0)
model.save("model.ckpt")                       # and model.ckpt.verify.json
```

```sh
mojolearn verify-model model.ckpt              # on the other machine: MATCH or DIFFER for every output
```

## Two machines without the references

```sh
mojolearn verify --json-out mine.json          # on each machine
mojolearn verify --compare mine.json theirs.json
```

## In a program

A fitted model's digest covers what decides its answers, so equal digests mean equal models; `digest(value)` does the same for
an array. Compare arrays with exact equality. The recipes `same_bits` and `resume_training` do both:
`mojolearn example same_bits`.

Equal bits need the same release, inputs, settings and seeds, and arithmetic done by the library. References belong to one
release: verify against those of the package you installed.
