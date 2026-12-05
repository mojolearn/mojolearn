# SPDX-License-Identifier: Apache-2.0
"""The resampling functions' plans of the public multi-GPU drivers
(`parallel_classical`: bootstrap, permutation_test, monte_carlo_integrate).
They take no estimator, so `_native_parallel_public` connects them with the
driver module; nothing here runs on a call."""
from ._native_parallel_public import arg, const, bind


def _resample(add, meta):
    # glue: import-time plan rows of the resampling functions.
    # Resampling argument tuples include devices last and numeric_mode before it.
    add('bootstrap',None,'resample','family_rs_bootstrap',
        (bind('_mojolearn_resample','identical'),)+tuple(arg(i) for i in range(9))+(const('identical'),arg(10)),  # glue: fixed bootstrap ABI
        ('_mojolearn_resample',),check='resample', numeric_mode_arg=9)
    add('permutation_test',None,'resample','family_rs_permutation_test',
        (bind('_mojolearn_resample','identical'),)+tuple(arg(i) for i in range(7))+(const('identical'),arg(8)),  # glue: fixed permutation ABI
        ('_mojolearn_resample',),check='resample', numeric_mode_arg=7)
    add('monte_carlo_integrate',None,'resample','family_rs_monte_carlo_integrate',
        (bind('_mojolearn_resample','identical'),)+tuple(arg(i) for i in range(6))+(const('identical'),),  # glue: fixed Monte Carlo ABI
        ('_mojolearn_resample',),check='resample', numeric_mode_arg=6)


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    ((), _resample),
)
