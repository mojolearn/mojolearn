# SPDX-License-Identifier: Apache-2.0
"""ABI connection for the native legacy parallel neural owner."""
from . import _native_process as _process_connection
from . import _parallel_mlp as _mlp_connection
from ._mlp_impl import SmallMLPTrainer
from ._samba_impl import SambaStack
from ._native_samba_bridge import CONTEXT
from .parallel_training import ParallelNeuralTrainer
from ._native_host_owner import _binding
from ._parallel_neural_admission import connect as _connect_admission

# The parallel owner (parallel_neural_call) and the neural owner
# (samba_native_call), at this module's import (lane host-owner-load-1).
from ._host_import_aliases import connect_owners as _connect_owners
_connect_owners("_mojolearn_runtime_parallel_host", "_mojolearn_runtime_neural_host")
_module = _binding()._module
_native_parallel_neural = _module.parallel_neural_call
_native_parallel_neural('initialize', (ParallelNeuralTrainer, SmallMLPTrainer, SambaStack,
                                     _module.samba_native_call, CONTEXT,
                                     _connect_admission(CONTEXT, ParallelNeuralTrainer, SmallMLPTrainer,
                                                        _module._ProcessPoolOwner)))
