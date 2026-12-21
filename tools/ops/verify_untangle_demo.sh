#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# THE MEASURED DEMONSTRATION (audit w591a; AGENTS.md part 5 "Compilation and verification are untangled"): one verify
# test edited in a scratch copy; prints the product libraries whose build key moved (must be none) and the verify rows
# whose key moved (must be that test's unit only). Arguments: tools/ops/verify_untangle_demo.py's. Orchestrator only.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python3 tools/ops/verify_untangle_demo.py "$@"
