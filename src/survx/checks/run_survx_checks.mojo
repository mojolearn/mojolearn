# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The standalone runner of the survx native checks (lane nf-survx, 2026-12-01): survx/checks/survx_checks.mojo
`run_checks()` (the suite module; a module with `main()` cannot be imported as a package, AGENTS.md part 6).
Run from the repository root with the tree on the import path: `mojo run -I . survx/checks/run_survx_checks.mojo`."""
from survx.checks.survx_checks import run_checks


def main() raises:
    run_checks()
    print("survx native checks: PASS")
