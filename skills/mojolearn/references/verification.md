# Verify

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. Check it; do not state it for a
program you did not check.

| To check | Run |
|---|---|
| This machine and this installation | `mojolearn verify --quick`, or `mojolearn verify` for every test |
| The operations you used | the `command` under `verify` in `mojolearn describe PATH` |
| This GPU against this machine's CPU | `mojolearn verify --cross-check` |
| That the verifier can fail | `mojolearn verify --tamper-test` |
| A saved model or program on another machine | copy the file and its `<file>.verify.json`, then `mojolearn verify-model FILE` |
| Two machines against each other | `mojolearn verify --json-out mine.json` on each, then `mojolearn verify --compare mine.json theirs.json` |

Exit statuses of `verify`: 0 every test matched, 1 a difference, 2 wrong usage, 3 a `fast` library (it promises no equal
bits), 4 a test could not run here, 5 no recorded reference. Only 0 is a pass. Report any other as what it is.

## In a program

- A fitted model has a digest, 64 hexadecimal digits over what decides its answers: `fitted_digest()` in Python. The same
  fit gives the same digest on every device and in every language.
- `digest(value)` hashes an array or a structure of arrays.
- Compare arrays for equality, not within a tolerance, when the claim is equal bits.

## What keeps the bits

- The same release, the same input bytes, the same settings and seeds.
- `identical` mode, the default.
- Arithmetic inside the library. What the host program computes between two calls is the host program's arithmetic.

Digests of two releases are not comparable.
