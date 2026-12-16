# SPDX-License-Identifier: Apache-2.0
"""AMD qualification of real degree-bounded independent graph tasks.

Uses the canonical row scheduler's skew/dense/tail/extreme-value fixtures.
Each task writes independent CSR slots; canonical order and reach are gated.
The primitive qualification does not substitute for a complete forest fit.
"""
# TOMBSTONE: A07 node histogram tasks (histogram_check.mojo, histogram_tasks.mojo: the N07 streamed histogram replica,
# whose code e5ad4d891b deleted) deleted 2026-12-16 by lane w406-merge-checks; code recoverable at fcacba8b86.
# Restore: git checkout fcacba8b86 -- experiments/performance_ideas/A07 (docs/TOMBSTONES.md, A07 node histogram tasks).
from max.gpu.host import DeviceContext
from experiments.performance_ideas.A07.production_check import run_checks as check_production
from neighbors.checks.rbc_canonical_merge_check import check


def main() raises:
    check_production()
    var ctx=DeviceContext()
    check(ctx,[0,1,2,7,31,257,3,513,2,1025,0],False,False)
    check(ctx,[0,1,2,7,31,257,3,513,2,1025,0],True,False)
    check(ctx,[0,1,2,7,31,257,3,513,2,1025,0],False,True)
    var skew=List[Int](length=4099,fill=3)
    skew[2037]=16385
    check(ctx,skew,True,False)
    check(ctx,[0,0],False,False)
    print("A07_GRAPH_TASKS_PASS")
