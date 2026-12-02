# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The random survival forest's native checks (survx/checks/rsf_suite.mojo, lane nf-portfolio-rsf; the CPU build
needs survx/registration/rf_oracle_logrank.patch, applied)."""
from survx.checks.rsf_suite import run_checks


def main() raises:
    run_checks()
