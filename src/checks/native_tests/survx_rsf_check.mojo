# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The random survival forest's native checks (survx/checks/rsf_suite.mojo, lane nf-portfolio-rsf; the CPU build
uses the RF_LOGRANK branch of ensemble/host/rf_oracle.mojo)."""
from survx.checks.rsf_suite import run_checks


def main() raises:
    run_checks()
