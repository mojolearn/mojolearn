# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Session-owned bounded scratch. Stream ownership is the caller's contract.

Calls above the declared retained budget use a temporary allocation and wait
for its last consumer before release. This intentionally charges the wait to
the call instead of disguising it as asynchronous lifetime management.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from gemm.checks.gemm_identical import GemmWorkspace, identical_gemm_workspace_max_floats, NI01_GEOMETRIC_WORKSPACE

# I02 2026-10-06 L40S retained-scratch GEMM component WIN: 0.265 vs
# 0.287 ms and 0.246 vs 0.267 ms (~1.084x), one same-process warmup/score.
# Full caller qualification remains pending; incumbent defaults retained.
# Evidence: overnight-ab-20261006/nvidia/default-repair-normalized-measurements.json.
# I02 AMD MI325X component WINNER, source cbcc8dcd3303 (2026-10-06):
# retained / temporary 0.358 (0.181 / 0.504 ms), m1024/n1024/k2048;
# neighboring m1023/n1025/k2049 also wins at 0.399.
# One same-process warmup and score; existing identity evidence reused, not rerun.
# Scope is a GEMM component, not a full application. No default admission.
# Evidence: overnight-ab-20261006/amd/normalized-measurements.json, I02.
# Explicit caller-owned experiment workspace; no default dispatcher admission.
struct BoundedGemmWorkspace(Movable):
    var workspace: GemmWorkspace
    var max_retained_floats: Int
    var oversized_calls: Int

    def __init__(out self, ctx: DeviceContext, max_retained_floats: Int) raises:
        if max_retained_floats < 1:
            raise Error("retained scratch budget must be positive")
        self.workspace = GemmWorkspace(ctx)
        self.max_retained_floats = max_retained_floats
        self.oversized_calls = 0

    def run[allow_vendor: Bool = True](mut self, ctx: DeviceContext,
        mut c: DeviceBuffer[DType.float32], mut a: DeviceBuffer[DType.float32],
        mut b: DeviceBuffer[DType.float32], m: Int,n: Int,k: Int,op: Int) raises:
        var retained = identical_gemm_workspace_max_floats(m,n,k)
        comptime if NI01_GEOMETRIC_WORKSPACE:
            # Enforce the owner budget on capacity, not just live words:
            # power-of-two growth must not quietly retain more than allowed.
            var capacity = max(1, len(self.workspace.buffer))
            while capacity < retained:
                capacity *= 2
            retained = capacity
        if retained > self.max_retained_floats:
            self.oversized_calls += 1
            var temporary = GemmWorkspace(ctx)
            temporary.run[allow_vendor](ctx,c,a,b,m,n,k,op)
            ctx.synchronize()
            _ = temporary^
            return
        self.workspace.run[allow_vendor](ctx,c,a,b,m,n,k,op)

    def close(mut self, ctx: DeviceContext) raises:
        # Explicit completion protects outstanding folds before releasing the
        # session's high-water buffer. Safe even after a failed caller operation.
        ctx.synchronize()
        self.workspace = GemmWorkspace(ctx)
