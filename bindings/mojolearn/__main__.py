# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`python -m mojolearn <subcommand>`: the verify commands, run by THE CORE VERIFY.

    python -m mojolearn verify [--lanes L] [--quick] [--repeats N] [--smoke] [--json] [--json-out PATH]
                               [--all | --classic | --neural] [--coverage]
    python -m mojolearn verify --tamper-test | --cross-check SCOPE | --compare A B | --commitment DOC
                               | --challenge DOC --challenge-from A B | --report | --recipe RECIPE
    python -m mojolearn env | check-fixture | install-reference PRODUCED CONFIRMED OUT | identity
    python -m mojolearn verify-model | verify-generation | verify-causal-lm | verify-graph
                       | verify-distributed-program | verify-partitioned-program
    python -m mojolearn conformance export | validate | diff

Every lane, fixture, digest, comparison and verdict is the core's (core/core_verify.mojo, core/verify_documents.mojo,
reached through the C library by the Python adapter `mojolearn_capi`): this file hands the command line over and
returns its exit code (lane verify-in-core, 2026-12-08; Andrew: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT
USE OLD PYTHON ONLY CODE"). The old Python verify that ran here (the _verify*.py modules, the identity harness and its
lane modules) is deleted; its last commit is named in lane verify-in-core's RESULT.
"""

import sys


def main(argv=None):
    try:
        from mojolearn_capi.__main__ import main as core_main
    except ImportError as exc:
        print("mojolearn: the verify commands run in the core through the Python adapter over the C library "
              "(mojolearn_capi with libmojolearn_core): %s" % exc, file=sys.stderr)
        return 4
    return core_main(argv)


if __name__ == "__main__":
    sys.exit(main())
