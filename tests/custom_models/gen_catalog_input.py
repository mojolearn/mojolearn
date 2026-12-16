# SPDX-License-Identifier: Apache-2.0
"""The check input of the model catalog's MNIST-12 entry, pinned once as a committed fixture (an offline tool calls the
reference library once and pins its output: AGENTS.md "Correctness nets"). The catalog
(src/transformer/model_catalog_data.mojo, entry "mnist-12") names its input as
numpy.random.default_rng(0).standard_normal((1, 1, 28, 28), dtype=numpy.float32) and records the first 16 hex digits of
its bytes' SHA-256, 8014bf117b718b39; tests/native/catalog_entry_check.mojo feeds these bytes to verify_catalog_entry.
NumPy's generator is the definition of that input, so it is needed here (and only here: gen_models.py stays free of
any language's generator).

    python3 tests/custom_models/gen_catalog_input.py           writes inputs/catalog_mnist_12.f32 (3,136 bytes)
    python3 tests/custom_models/gen_catalog_input.py --check   rc 1 when it is missing or differs

One draw of 784 numbers: nothing to split.
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "inputs" / "catalog_mnist_12.f32"
RECORDED = "8014bf117b718b39"  # the catalog's check input digest


def catalog_input():
    import numpy
    data = numpy.random.default_rng(0).standard_normal((1, 1, 28, 28), dtype=numpy.float32)
    return data.astype("<f4").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = catalog_input()
    digest = hashlib.sha256(data).hexdigest()[:16]
    if digest != RECORDED:
        print("the draw's digest %s is not the catalog's %s" % (digest, RECORDED), file=sys.stderr)
        return 1
    if args.check:
        if not TARGET.exists() or TARGET.read_bytes() != data:
            print("%s is missing or differs" % TARGET, file=sys.stderr)
            return 1
        return 0
    TARGET.write_bytes(data)
    print("wrote %s (%d bytes, digest %s)" % (TARGET, len(data), digest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
