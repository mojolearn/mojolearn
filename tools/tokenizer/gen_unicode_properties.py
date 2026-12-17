# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Write the Unicode script and binary-property ranges Python's `unicodedata` does not carry into the TRACKED module
`src/tokenizer/impl/unicode_properties_table.mojo`: the UnicodeScripts step and a Regex's `\\p{Han}`, `\\p{Alphabetic}`,
`\\p{Emoji}` read them (tokenizer/impl/unicode_steps.mojo); and the Age of every character, which the normalization
forms read (tokenizer/impl/unicode_nfc.mojo).

The source is the Unicode Character Database at the version the tokenizer pins (`UNICODE_VERSION_PINNED`), five files
fetched from www.unicode.org (or read from `--ucd DIR`, the same file names). It is run by hand when the pin moves,
never by a build: the output is committed, so a build needs no network.

  S<TAB>first_hex<TAB>last_hex<TAB>Name   Scripts.txt, ascending
  A<TAB>alias<TAB>Name                    a script's other names (PropertyValueAliases.txt, `sc`)
  P<TAB>first_hex<TAB>last_hex<TAB>Name   the properties of PROPERTIES, ascending within a name
  V<TAB>first_hex<TAB>last_hex<TAB>X.Y    the Unicode version that assigned each character (DerivedAge.txt, the Age
                                          property), ascending, a run of one age merged; the normalization forms
                                          stop at the version the reference library's tables have
                                          (tokenizer/impl/unicode_nfc.mojo `NORMALIZATION_UNICODE_LIMIT`)

    python3 tools/tokenizer/gen_unicode_properties.py [--ucd DIR]
    python3 tools/tokenizer/gen_unicode_properties.py --check    offline: the committed table's version is the pin and
                                                                 its sha256 is its text's

Parallel plan: none. Five small files read once; serial by nature (one ordered write).
"""

import hashlib
import os
import re
import sys
import urllib.request

PIN_SOURCE = "src/tokenizer/impl/unicode_class.mojo"
OUT = "src/tokenizer/impl/unicode_properties_table.mojo"
BASE = "https://www.unicode.org/Public/%s/ucd/"
FILES = ("Scripts.txt", "DerivedCoreProperties.txt", "emoji/emoji-data.txt", "PropertyValueAliases.txt",
         "DerivedAge.txt")
PROPERTIES = ("Alphabetic", "Lowercase", "Uppercase", "Emoji", "Emoji_Presentation", "Emoji_Modifier",
              "Emoji_Modifier_Base", "Emoji_Component", "Extended_Pictographic")


def pinned_version():
    with open(PIN_SOURCE, "r", encoding="utf-8") as fh:
        version = re.search(r'^comptime UNICODE_VERSION_PINNED = "([^"]+)"', fh.read(), re.M)
    if not version:
        raise SystemExit(f"gen_unicode_properties: {PIN_SOURCE} carries no UNICODE_VERSION_PINNED")
    return version.group(1)


def read(name, version, ucd):
    if ucd:
        with open(os.path.join(ucd, os.path.basename(name)), "r", encoding="utf-8") as fh:
            return fh.read()
    with urllib.request.urlopen(BASE % version + name, timeout=120) as answer:
        return answer.read().decode("utf-8")


def ranges(text, wanted=None):
    """{name: merged ascending ranges} of a UCD file of `first[..last] ; Name` lines."""
    found = {}
    for line in text.splitlines():
        fields = [f.strip() for f in line.split("#", 1)[0].split(";")]
        if len(fields) != 2 or not fields[0] or (wanted is not None and fields[1] not in wanted):
            continue
        ends = [int(p, 16) for p in fields[0].split("..")]
        found.setdefault(fields[1], []).append((ends[0], ends[-1]))
    out = {}
    for name, items in found.items():
        merged = []
        for first, last in sorted(items):
            if merged and first == merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], last)
            else:
                merged.append((first, last))
        out[name] = merged
    return out


def table_text(version, ucd):
    texts = {name: read(name, version, ucd) for name in FILES}
    for name in ("Scripts.txt", "DerivedCoreProperties.txt", "DerivedAge.txt"):
        if "-%s.txt" % version not in texts[name].splitlines()[0]:
            raise SystemExit("gen_unicode_properties: %s is not Unicode %s: %s" % (name, version, texts[name][:80]))
    lines = ["# ucd %s" % version]
    rows = [(a, b, name) for name, items in ranges(texts["Scripts.txt"]).items() for a, b in items]
    lines += ["S\t%04X\t%04X\t%s" % row for row in sorted(rows)]
    for line in texts["PropertyValueAliases.txt"].splitlines():
        fields = [f.strip() for f in line.split("#", 1)[0].split(";")]
        if len(fields) >= 3 and fields[0] == "sc":
            lines += ["A\t%s\t%s" % (alias, fields[2]) for alias in [fields[1]] + fields[3:] if alias != fields[2]]
    properties = ranges(texts["DerivedCoreProperties.txt"], PROPERTIES)
    properties.update(ranges(texts["emoji/emoji-data.txt"], PROPERTIES))
    missing = [p for p in PROPERTIES if p not in properties]
    if missing:
        raise SystemExit("gen_unicode_properties: no ranges of %s" % ", ".join(missing))
    for name in PROPERTIES:
        lines += ["P\t%04X\t%04X\t%s" % (a, b, name) for a, b in properties[name]]
    ages = []
    for first, last, age in sorted((a, b, age) for age, items in ranges(texts["DerivedAge.txt"]).items()
                                   for a, b in items):
        if not re.fullmatch(r"\d+\.\d+", age):
            raise SystemExit("gen_unicode_properties: DerivedAge.txt names the age %r" % age)
        if ages and ages[-1][2] == age and ages[-1][1] + 1 == first:
            ages[-1] = (ages[-1][0], last, age)
        else:
            ages.append((first, last, age))
    lines += ["V\t%04X\t%04X\t%s" % row for row in ages]
    return "\n".join(lines) + "\n"


def check(version):
    with open(OUT, "r", encoding="utf-8") as fh:
        body = fh.read()
    got = re.search(r'^comptime UNICODE_PROPERTIES_VERSION = "([^"]+)"', body, re.M)
    sha = re.search(r'^comptime UNICODE_PROPERTIES_SHA256 = "([0-9a-f]{64})"', body, re.M)
    text = re.search(r'^comptime UNICODE_PROPERTIES_TEXT = "([^"]*)"', body, re.M)
    if not (got and sha and text) or got.group(1) != version:
        print("%s: not the pinned Unicode %s; rerun tools/tokenizer/gen_unicode_properties.py" % (OUT, version))
        return 1
    raw = text.group(1).replace("\\t", "\t").replace("\\n", "\n")
    if hashlib.sha256(raw.encode("ascii")).hexdigest() != sha.group(1):
        print("%s: its text is not its sha256" % OUT)
        return 1
    print("%s: up to date (ucd %s, sha256 %s)" % (OUT, version, sha.group(1)[:16]))
    return 0


def main(argv):
    version = pinned_version()
    if "--check" in argv:
        return check(version)
    text = table_text(version, argv[argv.index("--ucd") + 1] if "--ucd" in argv else None)
    sha = hashlib.sha256(text.encode("ascii")).hexdigest()
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(
            "# SPDX-License-Identifier: Apache-2.0\n"
            "# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors\n"
            "# GENERATED by tools/tokenizer/gen_unicode_properties.py from the Unicode Character\n"
            "# Database (www.unicode.org/license.txt). Tracked: run it when the pin moves.\n"
            "\n"
            'comptime UNICODE_PROPERTIES_VERSION = "%s"\n'
            'comptime UNICODE_PROPERTIES_SHA256 = "%s"\n'
            'comptime UNICODE_PROPERTIES_TEXT = "%s"\n'
            % (version, sha, text.replace("\t", "\\t").replace("\n", "\\n")))
    print("%s: written (ucd %s, sha256 %s, %d lines)" % (OUT, version, sha[:16], text.count("\n")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
