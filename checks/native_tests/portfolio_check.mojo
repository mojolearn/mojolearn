# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The portfolio family's native checks (portfolio/checks/portfolio_suite.mojo, lane nf-portfolio-rsf)."""
from portfolio.checks.portfolio_suite import run_checks


def main() raises:
    run_checks()
