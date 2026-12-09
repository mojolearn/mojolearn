#!/usr/bin/env python3
# F02: qualification pending. Build every independent variant; device quality,
# complete-call speed, peak scratch and opponent admission remain separate gates.
# New experiment mechanisms remain opt-in; existing promoted defaults are retained.
"""Shared strided subtract qualified at actual LU factor and solve entrances.

Through the shipped adapter (2026-12-08, lane old-python-core r3 E). Dropped, with their reach gates: the
`shared_products` / `active_batched_products` / `split_products` columns, read from the old doors' counters
x_decomp_shared_sub_count, gp_shared_sub_count, mcd_g1_gram_count and scoped_gemm_count. Each left with the
mechanism it counted (MOJOLEARN_LU_FAST_SHARED_SUB, MOJOLEARN_MCD_FAST_G1_GRAM, MOJOLEARN_SCOPED_GEMM_*: removed,
docs/TOMBSTONES.md); the core keeps none of these counts. The `sdk` variant called a probe door
(_mojolearn_scoped_gemm_probe.gemm / route_count) that existed only for the scoped GEMM adapters; it has no public
or C entry, so that variant refuses.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'apple_fast'))
from support import capture_main, binding_check, consumed

def exercise(args):
    import numpy as np
    if args.variant == "sdk":
        return sdk(args)
    if args.variant == "mcd":
        return mcd(args)
    if args.variant == "pca":
        return pca(args)
    if args.variant == "cholesky":
        return cholesky(args)
    from mojolearn_capi import lu_factor, lu_solve
    cases = {}
    for n in (257, 319, 513):
        rng = np.random.default_rng(772)
        a = rng.normal(size=(n,n)).astype('float32')
        a += np.eye(n,dtype='float32') * np.float32(n)
        b = rng.normal(size=(n,3)).astype('float32')
        factor, factor_ms = consumed(lambda: lu_factor(a, numeric_mode='fast'))
        solution, solve_ms = consumed(lambda: lu_solve(factor, b, numeric_mode='fast'))
        residual = float(np.linalg.norm(a.astype(float) @ np.asarray(solution, float) - b) / np.linalg.norm(b))
        cases[str(n)] = dict(contract=dict(n=n, rhs=3, seed=772),
            metrics=dict(residual=dict(value=residual, rtol=.1, atol=2e-7)), factor_ms=factor_ms, solve_ms=solve_ms)
    return dict(binding=binding_check(), cases=cases)
def cholesky(args):
    import numpy as np
    import time
    from mojolearn_capi import Cholesky
    cases = {}
    # The promoted FAST panel is 256 wide and the lower-blocked subtract
    # entrance requires n_trail > 2048. Keep two fallback controls and a
    # genuine admitted shape (2309 - 256 = 2053), rather than testing only
    # full-square product launches that never call that entrance.
    for n in (301, 1027, 2309):
        rng = np.random.default_rng(772)
        m = rng.normal(size=(n,n)).astype('float32')
        a = np.ascontiguousarray((m + m.T)*np.float32(.5))
        a[np.arange(n), np.arange(n)] += np.float32(2*np.sqrt(n))
        rhs = rng.normal(size=(n,3)).astype('float32')
        start = time.perf_counter_ns()
        model = Cholesky(jitter=0).fit(a)
        lower = np.asarray(model.L_)
        lower.tobytes()
        fit_ms = (time.perf_counter_ns()-start)/1e6
        assert model.info_ == 0 and np.isfinite(lower).all()
        assert not np.triu(lower,1).any()
        solved, solve_ms = consumed(lambda: model.solve(rhs))
        ld = lower.astype(float)
        factor_error = float(np.linalg.norm(ld @ ld.T-a)/np.linalg.norm(a))
        solve_error = float(np.linalg.norm(a.astype(float) @ solved-rhs)/np.linalg.norm(rhs))
        cases[str(n)] = dict(contract=dict(n=n,rhs=3,seed=772,operation='triangular-subtract',panel_width=int(model.nb_)),
            metrics=dict(factor_error=dict(value=factor_error,rtol=.1,atol=5e-8),
                         solve_error=dict(value=solve_error,rtol=.1,atol=5e-8)),
            fit_ms=fit_ms,solve_ms=solve_ms,logdet=float(model.logdet_))
    return dict(binding=binding_check(),cases=cases)
def mcd(args):
    import importlib.util
    from types import SimpleNamespace
    spec=importlib.util.spec_from_file_location('mcd_caller',Path(__file__).resolve().parent/'F06_caller.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # This independent arm measures shared active batching, not F06 bounded
    # launch scheduling. Keep F06's exact seeds/task.
    return module.exercise(SimpleNamespace(arm='A',variant='default'))

def pca(args):
    import importlib.util
    from types import SimpleNamespace
    spec=importlib.util.spec_from_file_location('pca_caller',Path(__file__).resolve().parent/'F11_caller.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Reuse fixed PCA quality fixtures.
    return module.pca(SimpleNamespace(arm='A',variant='pca'))

def sdk(args):
    raise RuntimeError('F02 sdk: the scoped GEMM probe door (_mojolearn_scoped_gemm_probe) and the scoped GEMM '
                       'adapters it probed are removed (MOJOLEARN_SCOPED_GEMM_*, docs/TOMBSTONES.md); no public or C '
                       'entry runs a bare scoped GEMM')

if __name__ == '__main__': capture_main(exercise)
