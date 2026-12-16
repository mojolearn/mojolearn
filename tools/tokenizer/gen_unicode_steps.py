# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Generate the character tables of the tokenizer pipeline's steps AT BUILD TIME into
`src/tokenizer/impl/unicode_steps_generated.mojo` (not tracked; .gitignore), from the running interpreter's standard
`unicodedata` and `str` methods at the version the tokenizer pins (`UNICODE_VERSION_PINNED` in
src/tokenizer/impl/unicode_class.mojo), as tools/tokenizer/gen_unicode_nfc.py writes the NFC tables.

THE TABLE (text, compiled in as one string constant, parsed once per load of a tokenizer whose steps need it):

  # unicodedata <version>
  G<TAB>first_hex<TAB>last_hex<TAB>Xx   general category (every one but Cn), ascending disjoint ranges
  W<TAB>cp_hex<TAB>a_hex[ b_hex ..]     the lowercase of one character (`str.lower` of it alone)
  F<TAB>cp_hex<TAB>a_hex                its simple case folding, when that is another character
  M<TAB>cp_hex<TAB>a_hex b_hex[ c_hex]  its full case folding, when that is more than one character
  K<TAB>cp_hex<TAB>a_hex[ b_hex ..]     its compatibility decomposition (one step, the `<...>` tag left out)

F for a character whose full folding is longer: its lowercase when that is one other character (the Unicode simple
folding of U+1E9E and of the Greek titlecase letters is their lowercase).

    python3 tools/tokenizer/gen_unicode_steps.py
    python3 tools/tokenizer/gen_unicode_steps.py --check       writes nothing, compares
    python3 tools/tokenizer/gen_unicode_steps.py --print-sha

Parallel plan: none. One pass over the 0x110000 code points of one interpreter, about two seconds, once per build;
it writes one file (serial by nature: one ordered range walk).
"""

import hashlib
import os
import re
import sys
import unicodedata

PIN_SOURCE = "src/tokenizer/impl/unicode_class.mojo"
OUT = "src/tokenizer/impl/unicode_steps_generated.mojo"


def _hexes(text):
    return " ".join("%04X" % ord(c) for c in text)


def table_text():
    lines = ["# unicodedata %s" % unicodedata.unidata_version]
    start, kind = 0, unicodedata.category(chr(0))
    for cp in range(1, 0x110001):
        now = unicodedata.category(chr(cp)) if cp < 0x110000 else None
        if now != kind:
            if kind != "Cn":
                lines.append("G\t%04X\t%04X\t%s" % (start, cp - 1, kind))
            start, kind = cp, now
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        lower = c.lower()
        if lower != c:
            lines.append("W\t%04X\t%s" % (cp, _hexes(lower)))
        fold = c.casefold()
        if len(fold) == 1:
            if fold != c:
                lines.append("F\t%04X\t%s" % (cp, _hexes(fold)))
        else:
            lines.append("M\t%04X\t%s" % (cp, _hexes(fold)))
            if len(lower) == 1 and lower != c:
                lines.append("F\t%04X\t%s" % (cp, _hexes(lower)))
        made = unicodedata.decomposition(c)
        if made.startswith("<"):
            lines.append("K\t%04X\t%s" % (cp, made.split("> ", 1)[1]))
    return "\n".join(lines) + "\n"


def pinned_version():
    with open(PIN_SOURCE, "r", encoding="utf-8") as fh:
        src = fh.read()
    version = re.search(r'^comptime UNICODE_VERSION_PINNED = "([^"]+)"', src, re.M)
    if not version:
        raise SystemExit(f"gen_unicode_steps: {PIN_SOURCE} carries no UNICODE_VERSION_PINNED")
    return version.group(1)


def mojo_literal(text):
    return '"' + text.replace("\t", "\\t").replace("\n", "\\n") + '"'


def main(argv):
    text = table_text()
    sha = hashlib.sha256(text.encode("ascii")).hexdigest()
    if "--print-sha" in argv:
        print("unicodedata %s steps sha256 %s (%d lines)" % (unicodedata.unidata_version, sha, text.count("\n")))
        return 0
    want = pinned_version()
    if unicodedata.unidata_version != want:
        sys.stderr.write(
            "gen_unicode_steps: this Python (%s) has unicodedata %s; the tokenizer pins %s. Run through "
            "tools/tokenizer/gen_unicode_table.sh, which finds a matching Python.\n"
            % (sys.version.split()[0], unicodedata.unidata_version, want))
        return 3
    body = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors\n"
        "# GENERATED at build time by tools/tokenizer/gen_unicode_steps.py from\n"
        "# Python's unicodedata. Not tracked, do not edit.\n"
        "\n"
        'comptime UNICODE_STEPS_VERSION = "%s"\n'
        'comptime UNICODE_STEPS_SHA256 = "%s"\n'
        "comptime UNICODE_STEPS_TEXT = %s\n" % (unicodedata.unidata_version, sha, mojo_literal(text))
    )
    current = None
    try:
        with open(OUT, "r", encoding="utf-8") as fh:
            current = fh.read()
    except OSError:
        pass
    if "--check" in argv and current is None:
        print("%s: absent, nothing to compare (unicodedata %s)" % (OUT, want))
        return 0
    if current == body:
        print("%s: up to date (unicodedata %s, sha256 %s)" % (OUT, want, sha[:16]))
        return 0
    if "--check" in argv:
        print("%s: DIFFERS from what this generator writes; rerun sh tools/tokenizer/gen_unicode_table.sh" % OUT)
        return 1
    tmp = "%s.%d.tmp" % (OUT, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(body)
    os.replace(tmp, OUT)
    print("%s: written (unicodedata %s, sha256 %s)" % (OUT, want, sha[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
