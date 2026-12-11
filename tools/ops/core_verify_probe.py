#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE VERSION PROBE'S RUN OF ONE UNIT (lane reuse-probe, 2026-12-11; tools/release_changed.py THE VERSION PROBE).

    env PYTHONPATH=<repo>/python_capi MOJOLEARN_LIB_DIR=D MOJOLEARN_LIB_NAME=N \\
        python3 tools/ops/core_verify_probe.py --word W --units U --json-out FILE

The same run as tools/ops/core_verify_column.sh's `python -m mojolearn_capi verify --units U --json-out FILE`, in one
process, with ONE difference: right after the adapter loaded the library (its handshake published the library's
version) and before any lane runs, the C root's INTERNAL entry mojolearn_core_version_probe replaces the version every
reader of this process answers with W (core/package_version_read.mojo `package_version_probe`). Nothing else changes:
the same library bytes, the same runner, the same lanes, the same threads. tools/release_changed.py `probe-fact` then
compares each lane's digest with the column's own run of the same bytes: a digest that moved covers the version.

WHY THIS FORM (the brief offered a probe BUILD with the generated literal core/package_version.mojo overridden, or the
run-time read overridden by a verify-only word): the run-time word changes nothing but the word. A probe build would
compile the front again (other bytes, another compile, another place for a difference to come from), and what it
proved would be about that build, not about the bytes the release records.

Exit: the verify's own exit (core/verify_documents.mojo: 0, 1, 4, 5 ...), or 2 when the probe word was refused or the
library has no probe entry (a library built before it): then no document is written and every lane of the unit is
`unknown` in the fact (CHANGED on a version bump). Serial by nature: one unit, one process; the column runs the units
side by side (tools/ops/core_verify_column.sh --version-probe)."""
import argparse
import ctypes
import os
import sys

ENTRY = "mojolearn_core_version_probe"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--word", required=True, help="the probe's version word (never the library's own version)")
    ap.add_argument("--units", required=True, help="the unit whose lanes run")
    ap.add_argument("--json-out", required=True, help="the unit's evidence document")
    a = ap.parse_args(argv)
    # the entry refuses unless the environment holds the same word (audit reuse-probe, 2026-12-11: a user cannot call
    # it to any effect by accident); set here, in this probe process only, before the library is loaded
    os.environ["MOJOLEARN_VERSION_PROBE"] = a.word
    from mojolearn_capi import _runtime as rt   # loads the library; its handshake publishes the library's version
    try:
        fn = getattr(rt._LIB, ENTRY)
    except AttributeError:
        print("core_verify_probe: lib%s has no %s (built before the version probe): no probe" % (rt.LIBRARY_NAME, ENTRY))
        return 2
    fn.argtypes = (ctypes.c_char_p,)
    fn.restype = ctypes.c_int64
    rc = fn(a.word.encode())
    if rc != 0:
        print("core_verify_probe: %s refused the word %r: %s" % (ENTRY, a.word, rt._text_of_error(ENTRY, rc)))
        return 2
    from mojolearn_capi import __main__ as runner   # the column's own runner (python -m mojolearn_capi verify)
    return runner.main(["verify", "--units", a.units, "--json-out", a.json_out])


if __name__ == "__main__":
    sys.exit(main())
