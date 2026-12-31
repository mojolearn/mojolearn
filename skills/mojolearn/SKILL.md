---
name: mojolearn
description: Write, compose, differentiate and verify programs that use the Mojolearn library (machine learning, neural networks, statistics, differential equations, optimization, linear algebra, signal processing, finance, pharmacometrics) from Python, C, C++, Rust, Go, Julia, R, MATLAB, Lean or Mojo. Use when code imports or links mojolearn, when the user asks for bitwise-identical results across CPUs and GPUs, or when a Mojolearn call fails.
---

# Mojolearn

One core library serves every language. The command `mojolearn` ships with every language's package and needs no Python;
it answers what the installed library has. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD
GPUs.

**Never write a call you have not seen in `mojolearn describe`.** A name remembered from scikit-learn, SciPy or PyTorch is
usually right and its options may not be. Describe it, then write it.

Load `languages/<language>.md` for the language of the repository you are in (`python`, `c`, `cpp`, `rust`, `go`, `julia`,
`r`, `matlab`, `lean`, `mojo`). It has the import, the spelling of calls, types, errors and lifetimes.

## The seven steps

1. **See what is installed.**

   ```sh
   mojolearn installed
   ```

   Read `package_version` against the version of any documentation you use. Stop when `catalog_matches_library` is false: the
   package and its library are of two builds, and what `describe` says may not hold. Reinstall first.

2. **Find the operation.** Start from a working program when there is one:

   ```sh
   mojolearn example "fit an sde" --language rust
   mojolearn search "sparse solve" --differentiable --device gpu
   ```

   Filters and more: [references/discovery.md](references/discovery.md).

3. **Get its exact signature.**

   ```sh
   mojolearn describe linear_model.Ridge --language rust --json
   ```

   Use the names, order, shapes and types it gives. Read `restrictions`, `differentiable_in` and `composable` before you
   build on it.

4. **Build one composed program**, not a loop of calls in the host language: a `Pipeline` or a search for estimators, an
   `ops.Session` captured as a `Program` for everything else. See [references/composition.md](references/composition.md);
   for gradients, [references/autograd.md](references/autograd.md).

5. **Validate before running.** `Program.validate(training=True)` runs nothing. It names the first operation without a
   gradient, the operations that go back to the host and whether the bits are the same on every device. Fix every entry of
   `problems`; report every entry of `unknown`.

6. **Run it**, small first. Give every random draw a seed. On an error read its identifier, not its sentence:
   [references/troubleshooting.md](references/troubleshooting.md).

7. **Verify.** `mojolearn verify --quick` checks this machine against the recorded references. Compare a model's fitted
   digest between two machines, or check a saved model with `mojolearn verify-model`:
   [references/verification.md](references/verification.md).

## Rules

- A function of the host language is never called back. A loss, a right-hand side, a constraint or a density goes in as a
  captured `Program` that you save, wrapped in `optimize.UserObjective` where a solver asks for one.
- Leave `numeric_mode` alone: `identical` is the default. Choose `fast` only when the user gives up equal bits for speed.
- Do not catch a refusal and compute the answer some other way. Say what was refused and what `supported` offers.
- Say what ran and what did not. A program that was not run is not a working program.
