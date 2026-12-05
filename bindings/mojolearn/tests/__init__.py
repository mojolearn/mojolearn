# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Python-side gates for the `mojolearn` package.

NOT SHIPPED IN THE WHEEL, AND THAT IS A CONSEQUENCE RATHER THAN A CHOICE.
`bindings/pyproject.toml` lists `packages = ["mojolearn"]` explicitly, with the
stated reason that a new subpackage should be a deliberate edit and not a
silent addition to a published artifact. So this package exists in the
checkout and not in the wheel, and everything under it is run from the source
tree with `bindings/` on the path.

There is no test runner in this repository. `pixi.toml` installs no pytest and
nothing under `tools/` invokes one, so every module here is a plain program
with a `main()` that returns an exit status, runnable either way:

    cd bindings && python3 -m mojolearn.tests.test_linalg_identity
    python3 bindings/mojolearn/tests/test_linalg_identity.py

Adding a dependency to run one gate would make the gate harder to run than the
thing it gates, which is how gates stop being run.
"""
