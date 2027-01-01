#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# THE MEASURED DEMONSTRATION (lane w622-untangle-hubs; AGENTS.md part 5 "Compilation and verification are untangled"):
# one routine edit per scenario (a parameter, an estimator, a family number, a family given to a unit, a notice code,
# an operation of the resident store) in scratch copies; prints, per scenario, the libraries whose build key moved against its pinned ceiling. With --health
# check | write: the example edits of docs/ARCHITECTURE.md, what each rebuilds and reverifies, against
# docs/ARCHITECTURE_HEALTH.tsv or into it. Arguments: tools/ops/untangle_demo.py's. Orchestrator only.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python3 tools/ops/untangle_demo.py "$@"
