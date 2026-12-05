# SPDX-License-Identifier: Apache-2.0
"""`digest_` of the signal family's wavelet packet and PELT at the Python API boundary (lane cov-nf-a, 2026-12-01): it
exists, it is 64 lowercase hex digits, a read-only answer call does not move it, and an unfitted Pelt refuses it in
words. The hash itself is native (bindings/fitted_digest_door.mojo); its values are compared across devices by the
verify lanes (tools/identity_lanes/signal.py), not here."""
import re

import numpy as np
import pytest

from mojolearn import signal

HEX = re.compile(r"[0-9a-f]{64}")


def test_wavelet_packet_and_pelt_digest():
    x = np.sin(np.arange(64, dtype=np.float32) * np.float32(0.3))
    wp = signal.WaveletPacket(x, "db2", maxlevel=2)
    first = wp.digest_
    assert HEX.fullmatch(first)
    wp.get_level(2, "freq")
    wp.reconstruct(update=False)
    assert wp.digest_ == first
    p = signal.Pelt(jump=2)
    with pytest.raises(AttributeError, match="not fitted"):
        p.digest_
    p.fit(np.r_[np.zeros(20), np.ones(20) * 3.0])
    before = p.digest_
    p.predict(pen=1.0)
    assert HEX.fullmatch(before) and p.digest_ == before
