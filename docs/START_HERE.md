# Start here

This is the short path from a clone to a merged change. You do not need to
read the rest of the documentation before your first contribution.

If you only want to use the library, run `pip install mojolearn` and see the
[README](../README.md).

## 1. What you need

Before using Modular code with an AI tool, check [Modular MAX licensing](../AGENTS.md#modular-max-licensing).
Check any source files included automatically by your editor or agent.

- [pixi](https://pixi.sh). Everything else, including the Mojo toolchain, is
  pinned in `pixi.toml`.
- Optionally, a GPU supported by the Mojo toolchain (Apple, NVIDIA or AMD) to
  build and check GPU paths. Routine checks run on the CPU. Released wheels
  support a narrower, explicitly packaged set of architectures, listed in the
  [support matrix](../SUPPORT_MATRIX.md).

You do not need to rent hardware or own a second vendor. Cross-vendor
certification is run by maintainers.

## 2. Set up the environment

```sh
git clone https://github.com/mojolearn/mojolearn && cd mojolearn
pixi install
sh tools/hooks/install.sh   # commit and push size checks, once per clone
```

The test tools live in a separate pixi environment, used as
`pixi run -e test <task>`.

## 3. Build

Everything is one C library, `libmojolearn_core`, built by
`pixi run capi-build` (`tools/ops/capi_build.sh`) into `build/capi/`. Every
language package, Python included (`python_capi/`), is an adapter over that
library and needs no build of its own.

## 4. Run a check

```sh
pixi run probe
```

`probe` builds and runs the correctness suite end to end on your GPU and is
the quickest answer to "does this still work". Individual checks are pixi
tasks named `check-*`, for example `pixi run check-device-zero`. One native check
file runs with `pixi run check-native-cpu <name>` (or `check-native-gpu`), where
`<name>` is a file of `src/checks/native_tests/` without its `.mojo`.

The verification runs in the core. One column of it, on the CPU:

```sh
pixi run -e test core-verify-column --target host OUT
```

The Python adapter's tests run with `pixi run -e test test-python`. The installed-wheel
verifier is described in [VERIFY.md](VERIFY.md).

## 5. Good first contributions

- **A hardware report.** Run `pixi run probe` on a GPU nobody here has used
  and report the result. Failures are as useful as passes.
- **A bug reproduction.** The smallest input that produces the wrong answer,
  with the numeric mode and the device named.
- **A documentation fix.** Delete or correct a sentence that is wrong.
- **A separating fixture.** A test that tells two numerical spellings apart.
- **A new estimator.** It enters in the `identical` mode with ordinary tests.

## 6. The rule that is different here

A passing test is not evidence for a numerical change on its own. A test
counts only if it has been shown to fail when the change is removed or
spelled the other way. A numerical contribution therefore has two halves,
the change and the demonstration that its check can tell the difference. If
you can send only the first half, say so and a maintainer will help with the
second. The full rules are in
[CONTRIBUTING.md](../CONTRIBUTING.md#engineering-rules).

## 7. What to put in the pull request

State what you ran, on which device and in which numeric mode. Mark every
vendor column you did not run `cross-vendor-pending`. An honestly incomplete
contribution merges. An inferred column does not.

## 8. Further reading

| file | what it covers |
|---|---|
| [CONTRIBUTING.md](../CONTRIBUTING.md) | contribution and engineering rules, licensing |
| [SUPPORT_MATRIX.md](../SUPPORT_MATRIX.md) | supported devices and what each numeric mode promises |
| [IDENTITY_PATHS.md](../IDENTITY_PATHS.md) | which code paths carry a bitwise identity claim |
| [VERIFY.md](VERIFY.md) | the verifier and how to read its output |
| [TEST_RUNTIME.md](TEST_RUNTIME.md) | bounded test iteration |
| [ROADMAP.md](../ROADMAP.md) | current direction |
| [GOVERNANCE.md](../GOVERNANCE.md) | how decisions are made |
