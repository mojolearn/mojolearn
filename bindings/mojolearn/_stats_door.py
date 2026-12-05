# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Import-time connection of the statistics family's compiled entry (lane stats-kit-2, 2026-11-29).

`CALL(op, args, CONTEXT)` is the one native call of every public statistics operation
(bindings/stats_family_door.mojo `x_stats_c`, registered as `x_stats_call` by the family's host binding
`_mojolearn_x_stats_host`). The operation words below are the STATS_OP_* constants of that file. CONTEXT is the
preprocessing glue's encode context, whose x_prep bindings run the tests' programs (the kernels are shared with
`rank_genes_groups`). Python here retains the entry and the context once, at the first import of `_stats`; nothing
runs per call. An installation without the binary keeps the package importable: the entry then raises the reason
when called.
"""
from . import _backend

MANNWHITNEYU = 0
RANKSUMS = 1
WILCOXON = 2
TTEST_IND = 3
TTEST_REL = 4
TTEST_1SAMP = 5
FDR = 6
MULTIPLETESTS = 7
T_CI = 8


def _connect():
    # glue: once, at the first import of the statistics module
    from types import BuiltinFunctionType
    # The encode owner's context, read through the prep door (shared, `_EXPORTS` names `_prep_encode` by string;
    # its `__getattr__` imports that module once, as `from ._prep_encode import` did): a static import of the prep
    # family's glue from this stats file is refused by tools/release_families.py. The stats lanes load the x_prep
    # bindings through this context, so their derived family sets hold prep and record on a prep change.
    from ._expansion_prep import _ENCODE_CONTEXT
    try:
        module = _backend.load_host_module("_mojolearn_x_stats_host")  # import-time: the family's host binding
        entry = module.x_stats_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_stats_host requires the compiled x_stats_call entry")
    except ImportError as error:
        message = f"mojolearn: the statistics functions need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return entry, _ENCODE_CONTEXT


CALL, CONTEXT = _connect()
