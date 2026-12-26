# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCIENTIFIC FAMILIES' DEVICE CONTEXTS THAT ARE THE SESSION'S ONE (lane w913, 2026-12-25), a leaf: the slot names
(core/neural_context.mojo `process_ctx`) of the families whose functions read a session's tensor where it lies.
core/session_queue.mojo `on_session_queue`, the one list of such slots, takes `on_science_queue` from here; a family's
context function asserts at compile time that its slot is on that list, so a name missing there does not compile. No
state; every compare is made at compile time."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

#: the closed forms, paths and risk measures (mcrisk/device_run.mojo)
comptime MCRISK_CTX_SLOT: StaticString = ("MojolearnMcriskContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnMcriskContextFastV3")
#: the portfolios (portfolio/device.mojo)
comptime PORTFOLIO_CTX_SLOT: StaticString = ("MojolearnPortfolioContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPortfolioContextFastV1")
#: the batched solvers of scipy.optimize (optimize/device.mojo)
comptime OPTIMIZE_CTX_SLOT: StaticString = ("MojolearnOptimizeContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnOptimizeContextFastV1")

#: the graph convolutions, the spectral convolutions and DeepONet (neuralops/device/no_device.mojo)
comptime NEURALOPS_CTX_SLOT: StaticString = ("MojolearnXNeuralopsContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXNeuralopsContextFastV1")


def on_science_queue(name: StaticString) -> Bool:
    """Whether the process context `name` is one of this file's (module note). Evaluated at compile time."""
    return (name == MCRISK_CTX_SLOT or name == PORTFOLIO_CTX_SLOT or name == OPTIMIZE_CTX_SLOT
            or name == NEURALOPS_CTX_SLOT)
