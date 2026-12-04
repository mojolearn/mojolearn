#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixture of `mojolearn.cross_vendor.state_hash` (lane oracle-G1, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_cross_vendor.py [--write]

Without --write it reports whether checks/oracle_fixtures/cross_vendor/ differs from what it would write (exit 1 when
it does); with --write it rewrites it. Nothing here is imported by a test or by the product.

Reference: Python's hashlib.sha256 over the little-endian bytes of parameters, m, v (float32[n]) and flags
(int32[nt]), in that order (the docstring's definition). The fixture's words (the check
checks/native_tests/oracle_cross_vendor.mojo runs bindings/cross_vendor_native_run.mojo `cross_state_hash`, the RUN of
the public call): N, NT; four input slots params, m, v (float32 words) and flags (the int32 values as float32 words,
exact below 2^24); one output slot, the 32 digest bytes.
"""
import hashlib
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "cross_vendor"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_cross_vendor.py --write"


def build():
    f = Fixture(FAMILY, "mojolearn.cross_vendor.state_hash", f"Python {sys.version.split()[0]} hashlib.sha256 of the "
                "concatenated little-endian bytes", "cross_vendor.state_hash(state)", REGEN)
    r = np.random.default_rng(SEED)
    for name, n, nt in [("small", 3, 2), ("one_each", 1, 1), ("block_boundary_16_words", 16, 0), ("larger", 257, 5)]:
        p, m, v = (r.normal(size=n).astype(np.float32) for _ in range(3))
        if name == "small":
            p[0], m[1] = np.float32(-0.0), np.float32(np.inf)
        flags = r.integers(0, 3, size=max(nt, 1)).astype(np.int32)[:nt]
        digest = hashlib.sha256(p.tobytes() + m.tobytes() + v.tobytes() + flags.tobytes()).digest()
        c = f.case(name).items(n).word("N", n).word("NT", nt)
        c.input(p, 1).input(m, 1).input(v, 1).input(flags.astype(np.float32) if nt else np.zeros(1, np.float32), 1)
        c.output(np.frombuffer(digest, dtype=np.uint8).astype(np.float64), 1, 0.0, 0.0)
        c.why("a digest: every byte exact (-0.0 and inf hashed as their words); NT 0 hashes no flag byte")
    return f


def main():
    write = main_args(sys.argv[1:])
    sys.exit(1 if write_family(FAMILY, [build()], write) and not write else 0)


if __name__ == "__main__":
    main()
