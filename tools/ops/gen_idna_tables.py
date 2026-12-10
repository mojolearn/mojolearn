#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE IDNA 2003 TABLES OF THE CORE (lane caps-behind-c, 2026-12-10).

The old package's host-name encoding (e8b04101e1^ bindings/native_idna_door.mojo, CPython socket's IDNA 2003 query
semantics: RFC 3490 ToASCII, RFC 3491 nameprep, RFC 3492 Punycode) read Unicode 3.2's normalization, categories and
bidirectional classes from Python's compiled `unicodedata.ucd_3_2_0` at run time. The core has no Python, so its
nameprep (core/native_idna_impl.mojo `idna_encode_host`) reads the same database as data this tool writes once:

    python3 tools/ops/gen_idna_tables.py            writes src/core/idna_tables_generated.mojo
    python3 tools/ops/gen_idna_tables.py --check    rc 1 when the file differs from what it would write

Tables (hexadecimal, ':' ',' ';' '-' separated, one string each; the Mojo side parses them once per encoded host):
    IDNA_DECOMP    cp:seq          NFKD of one code point in ucd_3_2_0 (full, canonically ordered; Hangul syllables
                                   are left to the algorithm), where it differs from the code point
    IDNA_CCC       cp:class        the nonzero canonical combining classes of ucd_3_2_0
    IDNA_COMPOSE   a,b:c           the primary composites of ucd_3_2_0 (a two-code-point canonical decomposition whose
                                   NFC is the composite: composition exclusions are left out by that test)
    IDNA_LOWER     cp:seq          str.lower() where it differs (the old door called the running Python's lower(),
                                   as CPython's stringprep.map_table_b3 does; IDNA_LOWER_UNICODE names its version)
    IDNA_B3        cp:seq          stringprep.b3_exceptions (RFC 3454 table B.3's entries that are not lower())
    IDNA_CATEGORY  lo-hi:k         ranges of ucd_3_2_0 categories the prohibition test reads: 1 Zs, 2 Cc, 3 Co, 4 Cs
    IDNA_BIDI      lo-hi:k         ranges of ucd_3_2_0 bidirectional classes: 1 R or AL, 2 L

PARALLEL PLAN: none; serial by nature and small: one pass over the 1,114,112 code points (about a second), one file
written. Never rented cores for it; it runs on the orchestrator's machine with the other generators.

A generator, never product execution: the product reads the written file, not Python.
"""
import argparse
import stringprep
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "core" / "idna_tables_generated.mojo"
UCD = unicodedata.ucd_3_2_0
LIMIT = 0x110000
HANGUL_FIRST, HANGUL_COUNT = 0xAC00, 11172
CATEGORY_CODES = {"Zs": 1, "Cc": 2, "Co": 3, "Cs": 4}


def _hexes(text):
    return ",".join("%x" % ord(c) for c in text)


def _decomp():
    rows = []
    for cp in range(LIMIT):
        if HANGUL_FIRST <= cp < HANGUL_FIRST + HANGUL_COUNT:
            continue
        ch = chr(cp)
        d = UCD.normalize("NFKD", ch)
        if d != ch:
            if len(d) >= 32:
                raise SystemExit("gen_idna_tables: U+%04X decomposes into %d code points (the Mojo side packs < 32)"
                                 % (cp, len(d)))
            rows.append("%x:%s" % (cp, _hexes(d)))
    return ";".join(rows)


def _ccc():
    return ";".join("%x:%x" % (cp, UCD.combining(chr(cp))) for cp in range(LIMIT) if UCD.combining(chr(cp)))


def _compose():
    rows = []
    for cp in range(LIMIT):
        dec = UCD.decomposition(chr(cp))
        if not dec or dec.startswith("<"):
            continue
        parts = dec.split()
        if len(parts) != 2:
            continue
        a, b = int(parts[0], 16), int(parts[1], 16)
        if UCD.normalize("NFC", chr(a) + chr(b)) == chr(cp):
            rows.append("%x,%x:%x" % (a, b, cp))
    return ";".join(rows)


def _lower():
    rows = []
    for cp in range(LIMIT):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        low = ch.lower()
        if low != ch:
            rows.append("%x:%s" % (cp, _hexes(low)))
    return ";".join(rows)


def _b3():
    return ";".join("%x:%s" % (cp, _hexes(stringprep.b3_exceptions[cp])) for cp in sorted(stringprep.b3_exceptions))


def _ranges(code_of):
    rows = []
    start, current = -1, 0
    for cp in range(LIMIT + 1):
        code = code_of(cp) if cp < LIMIT else 0
        if code != current:
            if current:
                rows.append("%x-%x:%x" % (start, cp - 1, current))
            start, current = cp, code
    return ";".join(rows)


def _category(cp):
    return CATEGORY_CODES.get(UCD.category(chr(cp)), 0)


def _bidi(cp):
    kind = UCD.bidirectional(chr(cp))
    return 1 if kind in ("R", "AL") else (2 if kind == "L" else 0)


def render():
    tables = [
        ("IDNA_DECOMP", _decomp()),
        ("IDNA_CCC", _ccc()),
        ("IDNA_COMPOSE", _compose()),
        ("IDNA_LOWER", _lower()),
        ("IDNA_B3", _b3()),
        ("IDNA_CATEGORY", _ranges(_category)),
        ("IDNA_BIDI", _ranges(_bidi)),
    ]
    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# GENERATED by tools/ops/gen_idna_tables.py from Python's unicodedata.ucd_3_2_0 (Unicode %s), str.lower() "
        "(Unicode %s) and stringprep.b3_exceptions; do not edit (rerun the tool)." % (UCD.unidata_version,
                                                                                      unicodedata.unidata_version),
        '"""The IDNA 2003 tables core/native_idna_impl.mojo reads (the formats: tools/ops/gen_idna_tables.py)."""',
        "",
        'comptime IDNA_LOWER_UNICODE: StaticString = "%s"' % unicodedata.unidata_version,
    ]
    for name, text in tables:
        lines.append('comptime %s: StaticString = "%s"' % (name, text))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="rc 1 when the written file differs")
    args = parser.parse_args()
    text = render()
    if args.check:
        same = OUT.is_file() and OUT.read_text() == text
        print("gen_idna_tables: %s %s" % (OUT.relative_to(ROOT), "up to date" if same else "DIFFERS"))
        return 0 if same else 1
    OUT.write_text(text)
    print("gen_idna_tables: wrote %s (%d bytes)" % (OUT.relative_to(ROOT), len(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
