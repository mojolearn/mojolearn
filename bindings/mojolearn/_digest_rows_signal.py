# SPDX-License-Identifier: Apache-2.0
"""The signal family's rows of the digest field tables (`_digest_fields`, which holds the mechanism and says what
each table means). Entered once, at the import of bindings/mojolearn/_signal_api.py, before its classes (lane
cov-nf-a, 2026-12-01).

The family's functions return arrays (their results are compared directly); its two objects with state are below.
Neither holds a public field ending in "_", so each sets the fitted flag where its state is made (the constructor of
`WaveletPacket`, `Pelt.fit`) and names its state here.
"""
from . import _digest_fields

#: the private state the answers are read from: a packet tree's nodes (path -> coefficients, the dictionary the
#: native call returned) and the length of each level (the inverse transforms crop to them); a fitted Pelt's
#: signal, admitted as float64 by `fit`.
EXTRA_BY_NAME = {
    "WaveletPacket": ("_node_data", "_lengths"),
    "Pelt": ("_signal",),
}

#: the settings the answers read at the call: the packet's wavelet, extension mode, axis and depth
#: (`reconstruct`, `get_level`); Pelt's `min_size` and `jump` (`predict`; `model` has the one value "l2").
PARAMS_BY_NAME = {
    "WaveletPacket": ("wavelet", "mode", "axis", "maxlevel"),
    "Pelt": ("min_size", "jump"),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, PARAMS_BY_NAME=PARAMS_BY_NAME)
