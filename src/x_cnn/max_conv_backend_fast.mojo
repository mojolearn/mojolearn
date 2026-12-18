# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Whether this process can run MAX's convolution on NVIDIA: is cuDNN loadable (lane w491, 2026-12-18).

WHY. `nn.conv.conv.conv_gpu` (the route of `CNN_FAST_MAX_CONV`, x_cnn/max_conv_arm.mojo) runs a float32 2-D
convolution on an sm_80 / sm_89 part through cuDNN: its SM100 and im2col branches are for SM10x (and Apple), so on
the A100 and the L40S every call is `conv_cudnn`. MAX loads cuDNN at run time and ABORTS the process when the
library is not there ("ABORT std/ffi: symbol not found: cudnnCreate": the `fast` gate of 0.9.1 on the L40S,
vdf_scope_neural2_rows, rc 132). The mojolearn-nvidia package does not declare cuDNN (tools/ops/capi_wheel.py, its
Requires-Dist), and a pip-installed cuDNN is not on the loader's path anyway, so a user's machine may not have it.

WHAT. One probe per process, before the first MAX convolution: dlopen of cuDNN by the names MAX's run-time load
tries (`_cudnn_loadable`) and a lookup of `cudnnCreate`. Loadable: MAX's convolution
as decided on 2026-12-08. Not loadable: the convolution stays on our own kernels (`_conv_relu_on_device`, compiled
in every fast build and already the route of every training forward), the same answer without cuDNN. The verdict
is kept in one process slot: every later call pays one acquire load.
"""
from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle, _Global


struct _CudnnProbe(Defaultable, Movable):
    """`state[0]`: 0 not probed yet, 1 cuDNN loadable, 2 not loadable."""

    var state: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (a std `_Global`'s first creation may run it twice)
        self.state = List[Int64](length=1, fill=Int64(0))


comptime _CUDNN_PROBE = _Global[StorageType=_CudnnProbe, name="MojolearnCnnCudnnProbeV1", init_fn=_CudnnProbe.__init__]


def _cudnn_loadable() -> Bool:
    """dlopen of cuDNN (RTLD_NOW | RTLD_LOCAL) and its `cudnnCreate`. The names are those MAX's run-time load tries
    (its `_cudnn` module's library list as recalled by lane w491a, not read from source: the package ships compiled):
    the unversioned and versioned sonames through the loader's search, then the Debian/Ubuntu multiarch paths. A
    superset of MAX's list can only say "loadable" where MAX also loads the same file; a name missing here costs
    MAX's speed on that machine, never an abort. `OwnedDLHandle` raises on a failed dlopen and `get_symbol` returns
    an empty Optional (core/column_forward.mojo `_symbol` reads it the same way), so nothing here can abort."""
    var names: List[String] = [
        "libcudnn.so",
        "libcudnn.so.9",
        "libcudnn.so.8",
        "/usr/lib/x86_64-linux-gnu/libcudnn.so.9",
        "/usr/lib/x86_64-linux-gnu/libcudnn.so.8",
    ]
    for name in names:  # driver-loop: over five library names, once per process
        try:
            var library = OwnedDLHandle(name, flags=2)
            if library.get_symbol[UInt8]("cudnnCreate"):
                return True
        except:
            pass
    return False


def max_conv_backend_available() raises -> Bool:
    """True when MAX's convolution can run in this process (cuDNN loadable); probed once, then one load."""
    var slot = _CUDNN_PROBE.get_or_create_ptr()
    # the slot's one word (allocated once with the slot, never moved), as the atomics take it
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].state.unsafe_ptr()))
    var state = Atomic.load[ordering=Ordering.ACQUIRE](word)
    if state == Int64(0):
        # two threads may both probe on first use: the probe is idempotent and they store the same word
        state = Int64(1) if _cudnn_loadable() else Int64(2)
        Atomic.store[ordering=Ordering.RELEASE](word, state)
    return state == Int64(1)
