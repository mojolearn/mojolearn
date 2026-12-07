# SPDX-License-Identifier: Apache-2.0
"""THE MOJO RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane xlang-identity; contract:
verification/records/cross_language_identity/README.md). Every case is made through the generated Mojo structs
(mojo_api/estimators_generated.mojo: `Ridge(alpha=...)`, `fit`, `predict`, `coef_`, ...; classifiers fitted on
their class codes with the class count); each output is written in the case's dtype, row-major, to
<out_dir>/<case>.<output>.bin; <out_dir>/<case>.status is "ok" or the error's text.

The Mojo adapter compiles the core into the program, so the column is chosen at BUILD time by the defines
tools/ops/capi_build.sh gives the C library of that column (tools/ops/xlang_identity.py passes them, one compiler
thread):

    pixi run mojo build -j 1 <column defines> -I . -I tests/xlang_identity/mojo -o <bin> \
        tests/xlang_identity/mojo/run_cases.mojo
    <bin> <cases_dir> <out_dir>

The cases are cases_generated.mojo (tools/ops/gen_xlang_identity.py). Serial by nature: eight small fits.
"""
from std.sys import argv

from xl_io import write_status
from cases_generated import XL_CASE_COUNT, xl_case_id, xl_run_case


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("usage: xlang_mojo <cases_dir> <out_dir>")
    var cases_dir = String(args[1])
    var outdir = String(args[2])
    var failures = 0
    for i in range(XL_CASE_COUNT):  # small-loop(cases)
        var cid = xl_case_id(i)
        var status = String("ok")
        try:
            xl_run_case(i, cases_dir, outdir)
        except error:
            status = String(error)
            failures += 1
        write_status(outdir, cid, status)
        print("xlang_mojo:", cid, "ok" if status == "ok" else "FAILED")
    if failures > 0:
        raise Error("xlang_mojo: " + String(failures) + " case(s) failed")
