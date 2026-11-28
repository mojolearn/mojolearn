# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CNN family's common glue: the connection of the compiled layer owner (bindings/xcnn_native_pack.mojo),
the layer base (`_Layer`), the device buffer (`_Dev`), `DeviceTensor` and `to_device`.

The CNN classes live one module per algorithm over this one native owner (lane py-algo-b3, 2026-11-28):
`_cnn_layers` (the convolution, pooling, normalization, dropout and residual layers), `_cnn_classifier`
(CNNClassifier), `_cnn_graph` (GCNConv, SAGEConv). `_expansion_cnn` is the door that names them all.
"""
from . import _digest_fields, _native_xcnn_bridge

# Package-import connection: the migrated layer methods are ONE call each
# into the compiled owner (bindings/xcnn_native_pack.mojo).
_XCNN, _XCNN_CONTEXT = _native_xcnn_bridge.connect()

_BINDING = "_mojolearn_x_cnn"


class _Layer:
    """A layer on `_mojolearn_x_cnn`. `device` is None (this installation's
    device), "gpu" or "cpu"; a layer built by another layer runs on that
    layer's device."""
    numeric_mode = None
    device = None
    #: Every layer takes `device=None | "gpu" | "cpu"`: read once into the
    #: layer's native route owner (bindings/xcnn_common_door.mojo), checked
    #: where it is given; the host image runs every layer of the family.
    _mojolearn_device = True



# lane fam-neural (2026-10-04): the binding's `x_cnn_idn_flags` names the
# lane's IDENTICAL switches this build has on (x_cnn/device.mojo "lane
# fam-neural: `_m` forms"; each is off in FAST and on the CPU twin, which
# has no such entry). The glue takes a new path only when its bit is set; otherwise
# every layer runs exactly the calls it ran before.
# TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: _F_BN_FUSE = 64, the fused BatchNorm flag bit.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.


# lane fam2-neural (2026-10-04): `x_cnn_idn2_flags` (BOTH bindings export it:
# these switches move bits, so the host column moves with the devices).
# Bit 0: the softmax mean loss is the blocked device fold (inside the
# binding; nothing for the glue to choose). Bit 1: reserved (0; the
# classifier's device epoch was deleted, lane x8-cnn-on-executor).
# Bit 2 (lane fix-n1-lm-neural): GCNConv's remaining self loops come from
# `x_cnn_gcn_loops` (a stable device sort and two gathers; the host twin on a
# CPU-only install), not host NumPy. Copies only: no bit moves.
# Bits 3 and 4 (the fold-block-256 candidate and the IDN_ALL_OFF build) are
# always 0: their defines were deleted 2026-11-15 (docs/TOMBSTONES.md).
# Both flag words are read natively (python/mojolearn/_native_xcnn_bridge.py connects them;
# bindings/xcnn_common_door.mojo decides each route).
# TOMBSTONE: the Python layer glue `_mixed`, `_idn`, `_idn2`, `_dev_of`, `_device_io_off`, `_size`,
# `_pin_weights`, `_pinned`, `_resident`, `_out_new`, `_auto_pin`, `_is_t`, `_on_dev`, `_host`,
# `Conv2d._res_w/_backward_res/_padded_shape/_out_shape/_group/_res_ok`, `CNNClassifier._build`,
# `BatchNorm2d._res_bn/_backward_res/_backward_dev` and `BasicBlock._conv_back_dev/_backward_chain`
# (dead copies of bindings/xcnn_conv_native_door.mojo, xcnn_bn_native.mojo and xcnn_classifier_native.mojo;
# lane pyout-metrics-cnn) deleted 2026-11-11; code recoverable at 6f82d0255d.

# `digest_` of a layered model enters its layer objects (python/mojolearn/_digest_fields.py).
_digest_fields.layer(_Layer)


class _Dev:
    """A layer's resident device arrays (`x_cnn_res_alloc` handles) kept
    between calls: one named array per intermediate, reallocated only when
    its size changes, so a forward or backward allocates nothing (lane
    gap-neural-overhead2, 2026-10-02). Freed with the layer."""

    def __init__(self, binding):
        self.b = binding
        self.h = {}

    def get(self, name, n):
        n = max(int(n), 1)
        cur = self.h.get(name)
        if cur is not None and cur[1] == n:
            return cur[0]
        if cur is not None:
            self.b.x_cnn_res_free(cur[0])
            del self.h[name]
        h = int(self.b.x_cnn_res_alloc(n))
        self.h[name] = (h, n)
        return h

    def upload(self, name, a):
        """Handle `name` holding the 4-byte words of host array `a`."""
        h = self.get(name, a.size)
        self.b.x_cnn_res_upload(h, a.ctypes.data, a.size)
        return h

    def download(self, h, out):
        self.b.x_cnn_res_download(h, out.ctypes.data, out.size)
        return out

    def adopt(self, name, h, n):
        """Keep a handle made elsewhere (`x_cnn_csr_upload`) under `name`."""
        cur = self.h.pop(name, None)
        if cur is not None:
            self.b.x_cnn_res_free(cur[0])
        self.h[name] = (int(h), max(int(n), 1))
        return int(h)

    def free(self):
        h, self.h = self.h, {}
        for k, (a, _) in h.items():  # glue: frees the device handle table
            try:
                self.b.x_cnn_res_free(a)
            except Exception:  # noqa: BLE001  (interpreter shutdown)
                pass

    def __del__(self):
        self.free()


# lane idn-cnn-resident (2026-10-04): DEVICE-RESIDENT TENSORS IN AND OUT.
# A layer handed host arrays uploads its input and downloads its output on
# every call, so a full activation crosses the bus both ways per forward and
# again per backward. `to_device(x)` uploads once and returns a
# `DeviceTensor`; Conv2d/Conv1d, the Max/Avg pools, BasicBlock, GCNConv and
# SAGEConv given one run the same `_m` entries with the resident bit set for
# the input and the output and return a `DeviceTensor` (so does `backward`
# for a device grad_out); `.numpy()` downloads. The same kernels, launches
# and operands on the same words: only where the bytes live changes, so no
# bit moves on any column. A CPU-only install (no `_m` entries) keeps the
# words in a host array behind the same object, and a layer or option with
# no resident form (groups, an explicit pad, any other layer through
# `__array__`) takes the host entry on the downloaded words.
# MOJOLEARN_XCNN_DEVICE_IO_OFF=1 is the A/B before arm (the same device
# kernels either way): `to_device` returns the array it was given and the
# graph layers upload their ones vector per call again. (The identical wave's
# all-off arm, which also turned it off, was deleted 2026-11-15.)
_DEVICE_IO_OFF = __import__("os").environ.get("MOJOLEARN_XCNN_DEVICE_IO_OFF", "") == "1"


# lane fam2-neural (2026-10-04): PINNED LAYER WEIGHTS. A layer given a
# `DeviceTensor` still uploaded its `weight_` (and `bias_`) on every forward
# and every backward. `layer.pin_weights()` uploads them once into the
# layer's resident arrays; the `_m` entries then read them there (their
# residency bit set) until `unpin_weights()`. The host arrays stay the
# layer's weights: after changing them (in place, or `set_weights`) call
# `pin_weights()` again. The same entry on the same words: no bit moves.
# p3-cnn-sequence-tsa (2026-11-06): a pinned layer's `weight_` / `bias_` are
# read-only arrays (bindings/xcnn_conv_native_door.mojo `_pin_values`), so an
# in-place edit raises instead of running on the stale device copy.
# `x_cnn_idn_flags` bit 5; on FAST or on the CPU twin `pin_weights()` does
# nothing.


# lane cnn-resident-glue (2026-10-11, G3): CNN resident grads,
# `x_cnn_idn_flags` bit 7, default ON since 2026-10-11 (lane/w2-decide-neural,
# avg 0.754 over 9 layer lanes, same bits; x_cnn/device.mojo
# IDN_CNN_RESIDENT_GRADS has the structural reason and the expected gain).
# With it on, a resident call keeps everything on the device: Conv2d (and
# the BasicBlock's convs) pin their weights on first use (`_auto_pin`; a
# reassigned `weight_` / `bias_` is uploaded again), dW / db and BatchNorm's
# running statistics and aux block stay in resident arrays and download on
# the first host read of `grad_weight_`, `grad_bias_`, `running_mean_`,
# `running_var_`, the adaptive pools take resident tensors, and outputs whose
# every word the entry stores skip the +0.0 fill (`_out_new`). Buffer
# ownership only: the same entries and operands, so no bit moves. In-place
# edits of a weight array (not a reassignment) need `pin_weights()` again,
# as they always did for a pinned layer.


class DeviceTensor:
    """A float32 tensor resident on the device (an `x_cnn_res_alloc` array
    and its shape). Make one with `to_device(array)`; read it back with
    `.numpy()`. Freed with the object."""
    __slots__ = ("b", "shape", "h", "_host", "_base", "__weakref__")
    _device_tensor = True

    def __init__(self, binding, shape, h=None, host=None, base=None):
        return _XCNN(self, "tensor_init", (binding, shape, h, host, base), _XCNN_CONTEXT)

    @classmethod
    def _new(cls, b, shape):
        """An unwritten resident tensor of `shape` on mixed binding `b`."""
        return _XCNN(cls, "tensor_new", (b, shape), _XCNN_CONTEXT)

    @classmethod
    def _new_out(cls, b, shape):
        """`_new` for an output whose every word the entry stores (lane
        neural-io-2, XCNN_RES_NEW_NOZERO): no +0.0 fill on the device, on a
        binding that has `x_cnn_res_alloc_nofill`."""
        return _XCNN(cls, "tensor_new_out", (b, shape), _XCNN_CONTEXT)

    @classmethod
    def _wrap(cls, b, a):
        """Host float32 array `a` as a tensor on binding `b` (one upload)."""
        return _XCNN(cls, "tensor_wrap", (b, a), _XCNN_CONTEXT)

    @property
    def size(self):
        return _XCNN(self, "tensor_size", (), _XCNN_CONTEXT)

    @property
    def ndim(self):
        return _XCNN(self, "tensor_ndim", (), _XCNN_CONTEXT)

    dtype = "float32"

    def numpy(self):
        return _XCNN(self, "tensor_numpy", (), _XCNN_CONTEXT)

    def __array__(self, dtype=None, copy=None):
        return _XCNN(self, "tensor_array", (dtype, copy), _XCNN_CONTEXT)

    def reshape(self, *shape):
        """The same resident words under another shape (no copy; the view
        keeps this tensor alive)."""
        return _XCNN(self, "tensor_reshape", (shape,), _XCNN_CONTEXT)

    def __del__(self):
        return _XCNN(self, "tensor_finalize", (), _XCNN_CONTEXT)


def to_device(x, numeric_mode=None):
    """float32 array `x` as a `DeviceTensor` (uploaded once, here). The
    layers that take one keep their output on the device too."""
    return _XCNN(None, "tensor_to", (x, numeric_mode), _XCNN_CONTEXT)


# glue: the owner's tensor and device-buffer classes and the device-I/O switch,
# once at import (the single hub module passed them in its one `register` call;
# each layer module now enters its own classes, lane py-algo-b3). Then what
# every layer's seeded draw and CNNClassifier's labels read beside the layers
# (`connect_classifier`: `xseq_base`, `os_urandom`, the label bindings;
# bindings/xcnn_conv_native_door.mojo `XseqStream(seed, context)`).
# The device="cpu" table exists from here on (empty until a layer module enters its rows).
_native_xcnn_bridge.register(xcnn_tensor_class=DeviceTensor, xcnn_dev_class=_Dev, xcnn_device_io_off=_DEVICE_IO_OFF,
                             xcnn_device_cpu={})
_native_xcnn_bridge.connect_classifier()


