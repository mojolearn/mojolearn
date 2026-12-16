# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE'S PROCESS DEVICE-CONTEXT SLOT NAME (lane untangle3, 2026-12-09: MOVED unchanged out of
parallel/parallel_base_entry_device.mojo, which imports it back). One word several families name (the Parallel base
entry, the series family's auto-ARIMA search, the old run module): a process slot each library resolves by name
(core/neural_context.mojo `process_ctx`). Shared words: no family import, no state."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

#: The GPU base binding's ONE process-lifetime DeviceContext
#: (core/neural_context.mojo, lane/devctx-lifetime): a context per call
#: exhausts Metal command queues. `bindings/_mojolearn.mojo` names it
#: `_DEVCTX_SLOT`; it is defined here once so this entry shares it.
comptime CORE_DEVCTX_SLOT = "MojolearnCoreContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnCoreContextFastV3"
