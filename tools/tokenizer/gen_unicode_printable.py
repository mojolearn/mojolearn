# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Generate the NON-PRINTABLE code point ranges of Python's `repr(str)` AT BUILD TIME into
`src/core/unicode_printable_generated.mojo` (not tracked; .gitignore), from the running interpreter's
`str.isprintable()` at the Unicode version the tokenizer pins (`UNICODE_VERSION_PINNED` in
src/tokenizer/impl/unicode_class.mojo), as tools/tokenizer/gen_unicode_categories.py writes the class table and
tools/tokenizer/gen_unicode_nfc.py the NFC tables. (Moved from src/tokenizer/tools/ by lane src-no-python,
2026-12-09: no Python under src/.)

WHY (lane lm1b, 2026-12-07). Every refusal and repr text the core writes quotes a str as Python's `repr` does
(Objects/unicodeobject.c `unicode_repr`): a non-ASCII character is written as it is when `Py_UNICODE_ISPRINTABLE`
says so, else as \\xHH / \\uHHHH / \\UHHHHHHHH. That predicate is false for the general categories Cc, Cf, Cs, Co, Cn,
Zl, Zp and Zs (U+0020 excepted), which no other table in the tree carries. The core's ONE repr helper
(core/py_str_repr.mojo `py_str_repr`) binary-searches the ranges written here; nothing is written by hand.

THE CONSTANT: `UNICODE_NONPRINT_RANGES`, every maximal range [first, last] of code points >= U+0080 with
`not chr(cp).isprintable()`, ascending, each as twelve uppercase hex digits (first then last, six digits each, no
separator), so the core searches it in place (fixed-width records: no parse, no allocation).

Run from the repository root (tools/tokenizer/gen_unicode_table.sh runs it after the class and NFC tables, under the
pinned Python):

    python3 tools/tokenizer/gen_unicode_printable.py
    python3 tools/tokenizer/gen_unicode_printable.py --print-sha

Parallel plan: none. One pass over the 0x110000 code points of one interpreter, about a second, once per build; it
writes one file (serial by nature: one ordered range walk).
"""

import hashlib
import os
import re
import sys
import unicodedata

PIN_SOURCE = "src/tokenizer/impl/unicode_class.mojo"
# core/, read by core/py_str_repr.mojo (lane split-build round 3: shared code never imports a family directory)
OUT = "src/core/unicode_printable_generated.mojo"


def ranges():
    """The maximal ranges of code points >= U+0080 that `str.isprintable()` refuses, ascending."""
    out = []
    start = None
    for cp in range(0x80, 0x110000):
        hit = not chr(cp).isprintable()
        if hit and start is None:
            start = cp
        elif not hit and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, 0x10FFFF))
    return out


def table_text():
    return "".join("%06X%06X" % (first, last) for first, last in ranges())


def pinned_version():
    with open(PIN_SOURCE, "r", encoding="utf-8") as fh:
        src = fh.read()
    version = re.search(r'^comptime UNICODE_VERSION_PINNED = "([^"]+)"', src, re.M)
    if not version:
        raise SystemExit(f"gen_unicode_printable: {PIN_SOURCE} carries no UNICODE_VERSION_PINNED")
    return version.group(1)


def main(argv):
    text = table_text()
    sha = hashlib.sha256(text.encode("ascii")).hexdigest()
    if "--print-sha" in argv:
        print("unicodedata %s nonprintable sha256 %s (%d ranges)" % (unicodedata.unidata_version, sha, len(text) // 12))
        return 0
    want = pinned_version()
    if unicodedata.unidata_version != want:
        sys.stderr.write(
            "gen_unicode_printable: this Python (%s) has unicodedata %s; the tokenizer pins %s. Run through "
            "tools/tokenizer/gen_unicode_table.sh, which finds a matching Python.\n"
            % (sys.version.split()[0], unicodedata.unidata_version, want))
        return 3
    body = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632\n"
        "# GENERATED at build time by tools/tokenizer/gen_unicode_printable.py from\n"
        "# Python's str.isprintable(). Not tracked, do not edit.\n"
        "\n"
        'comptime UNICODE_PRINTABLE_VERSION = "%s"\n'
        'comptime UNICODE_PRINTABLE_SHA256 = "%s"\n'
        'comptime UNICODE_NONPRINT_RANGES = "%s"\n' % (unicodedata.unidata_version, sha, text)
    )
    if "--check" in argv:
        # write nothing (lane src-no-python, 2026-12-09): the generated file, when present, must be what this writes;
        # standalone like gen_unicode_categories.py `check_only`
        try:
            with open(OUT, "r", encoding="utf-8") as fh:
                current = fh.read()
        except OSError:
            print("%s: absent, nothing to compare (unicodedata %s)" % (OUT, want))
            return 0
        if current != body:
            print("%s: DIFFERS from what this generator writes; rerun sh tools/tokenizer/gen_unicode_table.sh" % OUT)
            return 1
        print("%s: up to date (unicodedata %s, sha256 %s)" % (OUT, want, sha[:16]))
        return 0
    try:
        with open(OUT, "r", encoding="utf-8") as fh:
            if fh.read() == body:
                print("%s: up to date (unicodedata %s, sha256 %s)" % (OUT, want, sha[:16]))
                return 0
    except OSError:
        pass
    tmp = "%s.%d.tmp" % (OUT, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(body)
    os.replace(tmp, OUT)
    print("%s: written (unicodedata %s, sha256 %s)" % (OUT, want, sha[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
