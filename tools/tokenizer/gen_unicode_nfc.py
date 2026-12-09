# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Generate the NFC tables of `models.Tokenizer` AT BUILD TIME into
`src/tokenizer/impl/unicode_nfc_generated.mojo` (not tracked; .gitignore), from the
running interpreter's standard `unicodedata` at the version the tokenizer pins
(`UNICODE_VERSION_PINNED` in src/tokenizer/impl/unicode_class.mojo), exactly as
tools/tokenizer/gen_unicode_categories.py writes the class table.
(Moved from src/tokenizer/tools/ by lane src-no-python, 2026-12-09: no Python under src/.)

WHY. `models.Tokenizer.encode` normalizes text with Python's
`unicodedata.normalize("NFC", text)` when its tokenizer.json names an NFC
normalizer (bindings/mojolearn/models/tokenizer.py, the door's `_vocab_encode`).
The C library has no Python, so the core runs NFC itself
(tokenizer/impl/unicode_nfc.mojo) over these tables. NO DATA FILE IS TRACKED and
nothing is written by hand: the tables come from the same `unicodedata` Python
uses, at the pinned version, so the core's NFC and Python's agree code point for
code point.

THE TABLE (text, compiled in as one string constant and parsed once per
tokenizer load):

  # unicodedata <version>
  C<TAB>first_hex<TAB>last_hex<TAB>ccc     canonical combining class (nonzero
                                           only), ascending disjoint ranges
  D<TAB>cp_hex<TAB>a_hex[ b_hex]<TAB>flag  the canonical decomposition of cp
                                           (one step: Python's
                                           `unicodedata.decomposition`, no
                                           `<compat>` tag), flag 1 when cp is a
                                           primary composite (NFC composes a b
                                           back into cp), 0 otherwise

Hangul syllables are algorithmic (UAX #15) and are not listed.

Run from the repository root (tools/tokenizer/gen_unicode_table.sh runs it
after the class table, under the pinned Python):

    python3 tools/tokenizer/gen_unicode_nfc.py
    python3 tools/tokenizer/gen_unicode_nfc.py --print-sha

Parallel plan: none. One pass over the 0x110000 code points of one interpreter's
database, a few seconds, once per build; it writes one file.
"""

import hashlib
import os
import re
import sys
import unicodedata

PIN_SOURCE = "src/tokenizer/impl/unicode_class.mojo"
OUT = "src/tokenizer/impl/unicode_nfc_generated.mojo"
_HANGUL_FIRST = 0xAC00
_HANGUL_LAST = 0xD7A3


def _ccc_ranges():
    out = []
    start = None
    value = 0
    for cp in range(0x110000):
        c = unicodedata.combining(chr(cp))
        if start is not None and c != value:
            out.append((start, cp - 1, value))
            start = None
        if c != 0 and start is None:
            start = cp
            value = c
    if start is not None:
        out.append((start, 0x10FFFF, value))
    return out


def _decompositions():
    out = []
    for cp in range(0x110000):
        if _HANGUL_FIRST <= cp <= _HANGUL_LAST:
            continue
        text = unicodedata.decomposition(chr(cp))
        if not text or text.startswith("<"):
            continue
        parts = [int(p, 16) for p in text.split()]
        # a primary composite: NFC of its full decomposition is itself again
        composes = (len(parts) == 2
                    and unicodedata.normalize("NFC", unicodedata.normalize("NFD", chr(cp))) == chr(cp))
        out.append((cp, parts, 1 if composes else 0))
    return out


def table_text():
    lines = ["# unicodedata %s" % unicodedata.unidata_version]
    for first, last, ccc in _ccc_ranges():
        lines.append("C\t%04X\t%04X\t%d" % (first, last, ccc))
    for cp, parts, flag in _decompositions():
        lines.append("D\t%04X\t%s\t%d" % (cp, " ".join("%04X" % p for p in parts), flag))
    return "\n".join(lines) + "\n"


def pinned_version():
    with open(PIN_SOURCE, "r", encoding="utf-8") as fh:
        src = fh.read()
    version = re.search(r'^comptime UNICODE_VERSION_PINNED = "([^"]+)"', src, re.M)
    if not version:
        raise SystemExit(f"gen_unicode_nfc: {PIN_SOURCE} carries no UNICODE_VERSION_PINNED")
    return version.group(1)


def mojo_literal(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\t", "\\t").replace("\n", "\\n") + '"'


def main(argv):
    text = table_text()
    sha = hashlib.sha256(text.encode("ascii")).hexdigest()
    if "--print-sha" in argv:
        print("unicodedata %s nfc sha256 %s (%d lines)" % (unicodedata.unidata_version, sha, text.count("\n")))
        return 0
    want = pinned_version()
    if unicodedata.unidata_version != want:
        sys.stderr.write(
            "gen_unicode_nfc: this Python (%s) has unicodedata %s; the tokenizer pins %s. Run through "
            "tools/tokenizer/gen_unicode_table.sh, which finds a matching Python.\n"
            % (sys.version.split()[0], unicodedata.unidata_version, want))
        return 3
    body = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632\n"
        "# GENERATED at build time by tools/tokenizer/gen_unicode_nfc.py from\n"
        "# Python's unicodedata. Not tracked, do not edit.\n"
        "\n"
        'comptime UNICODE_NFC_VERSION = "%s"\n'
        'comptime UNICODE_NFC_SHA256 = "%s"\n'
        "comptime UNICODE_NFC_TEXT = %s\n" % (unicodedata.unidata_version, sha, mojo_literal(text))
    )
    if "--check" in argv:
        # write nothing (lane src-no-python, 2026-12-09): the generated file, when present, must be what this writes;
        # standalone like gen_unicode_categories.py `check_only` (tools/generated_sources.py execs each file alone)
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
