# SPDX-License-Identifier: Apache-2.0
"""ABI connection for the native parallel neural owner and the ordered gradient sum."""
from . import _backend
from . import _native_process as _process_connection
from ._samba_impl import SambaStack
from ._native_samba_bridge import CONTEXT
from .parallel_training import ParallelNeuralTrainer
from ._native_host_owner import _binding
from ._parallel_neural_admission import connect as _connect_admission

# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`_parallel_mlp.py`, the parallel MLP owner's connection with SmallMLPTrainer and AdamW; the ordered gradient
# sum's connection below is what it also carried.)

# The parallel owner (parallel_neural_call, parallel_mlp_call) and the neural
# owner (samba_native_call), at this module's import (lane host-owner-load-1).
from ._host_import_aliases import connect_owners as _connect_owners
_connect_owners("_mojolearn_runtime_parallel_host", "_mojolearn_runtime_neural_host")
_module = _binding()._module
try:
    _training_binding = _backend.binding('_mojolearn_training', _backend.default_mode())
except (ImportError, ValueError):
    # glue: an install without the selected tier (a CPU-only install under
    # MOJOLEARN_NUMERIC_MODE=fast) still imports; the ordered sum then
    # refuses at use (bindings/parallel_mlp_native_door.mojo `_mlp_mode`).
    _training_binding = None
if _training_binding is not None:
    # The ordered gradient sum's connection (bindings/parallel_mlp_native_door.mojo
    # `ordered_sum_initialize`): the training image's mode, vendor and primitive entry.
    _module.parallel_mlp_call('initialize', (_training_binding, _backend.default_mode(), _backend.vendor()))
_native_parallel_neural = _module.parallel_neural_call
_native_parallel_neural('initialize', (ParallelNeuralTrainer, SambaStack,
                                     _module.samba_native_call, CONTEXT,
                                     _connect_admission(CONTEXT, ParallelNeuralTrainer,
                                                        _module._ProcessPoolOwner)))
