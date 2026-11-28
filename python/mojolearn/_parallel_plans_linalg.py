# SPDX-License-Identifier: Apache-2.0
"""Cholesky's plans of the public multi-GPU drivers (`parallel_classical`:
fit_cholesky, solve_cholesky). Connected by `_native_parallel_public` once
`_cholesky_impl` is imported; nothing here runs on a call."""
from ._native_parallel_public import arg, bind

a, y = arg(0), arg(1)


def _cholesky(add, meta):
    # glue: import-time plan rows of Cholesky, on the binding of this install.
    from . import _backend, _cholesky_impl as chol, _native_family_bridge
    # The direct route passes `family_chol_par_*` through the family entry: its
    # door (named here as well as by `_cholesky_impl`, lane family-door-1).
    _native_family_bridge.connect("linalg")
    chol_binding = chol._CPU_BINDING if _backend._CPU_ONLY is not None else chol._GPU_BINDING
    for name,op in (('fit_cholesky','family_chol_par_fit'),('solve_cholesky','family_chol_par_solve')):  # glue: fixed Cholesky operations
        add(name,chol.Cholesky,None,op,(bind(chol_binding),a,arg(1)),(),mode=None,route='direct')


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('_cholesky_impl',), _cholesky),
)
