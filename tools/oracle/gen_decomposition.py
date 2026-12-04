#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the decomposition family's closed forms (`mojolearn.johnson_lindenstrauss_min_dim`; lane
oracle-G3, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_decomposition.py [--write]

Without --write it reports which files under checks/oracle_fixtures/decomposition/ differ from what it would write
(exit 1 when any does); with --write it rewrites them. scikit-learn (the version on the file's `reference` line) is
called here, offline, ONCE per regeneration; nothing here is imported by a test or the product.

Words: floats N (n_samples) and EPS. The output is the truncated integer bound, compared exactly: the native bound is
scikit-learn's binary64 expression with eps^3 correctly rounded and a pinned log (x_decomp/jl_run.mojo `jl_bound`),
which can differ from the platform's pow / log in the last bit; the cases avoid integers near the bound
(1e-12 relative) so that last bit never moves the truncation (the generator asserts it).
"""
import math
import sys
import pathlib

import numpy as np
import sklearn
from sklearn.random_projection import johnson_lindenstrauss_min_dim

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "decomposition"
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_decomposition.py --write"


def gen_jl():
    f = Fixture(FAMILY, "mojolearn.johnson_lindenstrauss_min_dim",
                f"scikit-learn {sklearn.__version__} sklearn.random_projection.johnson_lindenstrauss_min_dim",
                "mojolearn.johnson_lindenstrauss_min_dim(n_samples, eps=eps)", REGEN)
    for n, eps in ((1, 0.1), (2, 0.1), (1000, 0.5), (1000, 0.1), (10 ** 6, 0.1), (10 ** 9, 0.01), (17, 0.999),
                   (5, 1e-3), (123456, 0.3), (2 ** 40, 0.25)):
        want = int(johnson_lindenstrauss_min_dim(n, eps=eps))
        exact = 4 * math.log(n) / (eps ** 2 / 2 - eps ** 3 / 3)
        assert abs(exact - round(exact)) > 1e-12 * max(1.0, exact) or exact == 0, (n, eps)
        c = f.case(f"n{n}_eps{eps}".replace(".", "p").replace("-", "m"))
        c.op("JL_MIN_DIM").items(1).float("N", n).float("EPS", eps)
        c.input([0.0], 0)
        c.output([want], 1, 0.0, 0.0)
        c.why("an integer: 4 log(n) / (eps^2 / 2 - eps^3 / 3) truncated, no integer within 1e-12 relative of the bound.")
    return f


def main():
    write = main_args(sys.argv[1:])
    differ = write_family(FAMILY, [gen_jl()], write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
