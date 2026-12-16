# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Generate the character properties the tokenizer.json normalizer and pre-tokenizer steps read AT BUILD TIME into
`src/tokenizer/impl/unicode_props_generated.mojo` (not tracked; .gitignore), from the running interpreter's
`unicodedata` and `str.lower()` at the Unicode version the tokenizer pins (`UNICODE_VERSION_PINNED` in
src/tokenizer/impl/unicode_class.mojo), as tools/tokenizer/gen_unicode_categories.py writes the class table and
tools/tokenizer/gen_unicode_nfc.py the NFC tables. Nothing is written by hand.

WHAT THE STEPS NEED (Hugging Face tokenizers 0.22.2, src/normalizers/bert.rs, src/pre_tokenizers/{bert,punctuation,
whitespace}.rs, the Lowercase normalizer):

  O   "other": general category Cc, Cf, Cn, Co, Cs (`is_other`, the BertNormalizer's control test besides
      \\t \\n \\r)
  M   general category Mn (`is_mark_nonspacing`: what strip_accents removes after NFD)
  P   general category Pc, Pd, Pe, Pf, Pi, Po, Ps (`is_punctuation`; the Punctuation and BertPreTokenizer steps add
      the ASCII punctuation, which the reader adds by rule)
  S   the White_Space property (`char::is_whitespace`), written out as gen_unicode_categories.py writes it
  W   the regex word class `\\w` of the Whitespace pre-tokenizer (Rust regex, Unicode): Alphabetic, every mark (M),
      Nd, Pc and Join_Control. unicodedata has no Alphabetic property: it is the letters (L), Nl and Other_Alphabetic,
      whose code points outside M are the four circled / squared Latin letter blocks written below (PropList.txt)
  L   the full lowercase mapping of one character (`char::to_lowercase`, which is Python's `chr(cp).lower()` for a
      single character: the unconditional SpecialCasing entries, U+0130 to "i" + U+0307, and no final-sigma context)

THE TEXT (one string constant, parsed once per tokenizer load by src/tokenizer/impl/unicode_props.mojo):

  # unicodedata <version>
  <tag><TAB>first_hex<TAB>last_hex          tags O M P S W: ascending disjoint ranges per tag
  L<TAB>cp_hex<TAB>a_hex[ b_hex ...]        the lowercase of cp when it differs from cp

Run from the repository root (tools/tokenizer/gen_unicode_table.sh runs it after the other tables, under the pinned
Python):

    python3 tools/tokenizer/gen_unicode_props.py
    python3 tools/tokenizer/gen_unicode_props.py --print-sha

Parallel plan: none. One pass over the 0x110000 code points of one interpreter's database, a few seconds, once per
build; it writes one file (serial by nature: one ordered range walk).
"""

import hashlib
import os
import re
import sys
import unicodedata

PIN_SOURCE = "src/tokenizer/impl/unicode_class.mojo"
OUT = "src/tokenizer/impl/unicode_props_generated.mojo"

# The White_Space property (unchanged since Unicode 4.1), as gen_unicode_categories.py writes it.
WHITE_SPACE = [(0x0009, 0x000D), (0x0020, 0x0020), (0x0085, 0x0085), (0x00A0, 0x00A0), (0x1680, 0x1680),
               (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000)]
# Other_Alphabetic code points that are not marks (PropList.txt, category So): circled, squared, negative circled and
# negative squared Latin letters.
OTHER_ALPHABETIC_NOT_MARK = [(0x24B6, 0x24E9), (0x1F130, 0x1F149), (0x1F150, 0x1F169), (0x1F170, 0x1F189)]
JOIN_CONTROL = [(0x200C, 0x200D)]


def _in(ranges, cp):
    for first, last in ranges:
        if first <= cp <= last:
            return True
    return False


def _tests():
    def other(cp):
        return unicodedata.category(chr(cp))[0] == "C"

    def mark_nonspacing(cp):
        return unicodedata.category(chr(cp)) == "Mn"

    def punctuation(cp):
        return unicodedata.category(chr(cp))[0] == "P"

    def white(cp):
        return _in(WHITE_SPACE, cp)

    def word(cp):
        cat = unicodedata.category(chr(cp))
        return (cat[0] in ("L", "M") or cat in ("Nd", "Nl", "Pc") or _in(OTHER_ALPHABETIC_NOT_MARK, cp)
                or _in(JOIN_CONTROL, cp))

    return [("O", other), ("M", mark_nonspacing), ("P", punctuation), ("S", white), ("W", word)]


def _ranges(test):
    out = []
    start = None
    for cp in range(0x110000):
        hit = test(cp)
        if hit and start is None:
            start = cp
        elif not hit and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, 0x10FFFF))
    return out


def _lowercase():
    out = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        low = chr(cp).lower()
        if low != chr(cp):
            out.append((cp, [ord(c) for c in low]))
    return out


def table_text():
    lines = ["# unicodedata %s" % unicodedata.unidata_version]
    for tag, test in _tests():
        for first, last in _ranges(test):
            lines.append("%s\t%04X\t%04X" % (tag, first, last))
    for cp, parts in _lowercase():
        lines.append("L\t%04X\t%s" % (cp, " ".join("%04X" % p for p in parts)))
    return "\n".join(lines) + "\n"


def pinned_version():
    with open(PIN_SOURCE, "r", encoding="utf-8") as fh:
        src = fh.read()
    version = re.search(r'^comptime UNICODE_VERSION_PINNED = "([^"]+)"', src, re.M)
    if not version:
        raise SystemExit(f"gen_unicode_props: {PIN_SOURCE} carries no UNICODE_VERSION_PINNED")
    return version.group(1)


def mojo_literal(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\t", "\\t").replace("\n", "\\n") + '"'


def main(argv):
    text = table_text()
    sha = hashlib.sha256(text.encode("ascii")).hexdigest()
    if "--print-sha" in argv:
        print("unicodedata %s props sha256 %s (%d lines)" % (unicodedata.unidata_version, sha, text.count("\n")))
        return 0
    want = pinned_version()
    if unicodedata.unidata_version != want:
        sys.stderr.write(
            "gen_unicode_props: this Python (%s) has unicodedata %s; the tokenizer pins %s. Run through "
            "tools/tokenizer/gen_unicode_table.sh, which finds a matching Python.\n"
            % (sys.version.split()[0], unicodedata.unidata_version, want))
        return 3
    body = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632\n"
        "# GENERATED at build time by tools/tokenizer/gen_unicode_props.py from\n"
        "# Python's unicodedata. Not tracked, do not edit.\n"
        "\n"
        'comptime UNICODE_PROPS_VERSION = "%s"\n'
        'comptime UNICODE_PROPS_SHA256 = "%s"\n'
        "comptime UNICODE_PROPS_TEXT = %s\n" % (unicodedata.unidata_version, sha, mojo_literal(text))
    )
    if "--check" in argv:
        # write nothing: the generated file, when present, must be what this writes (as gen_unicode_nfc.py --check)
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
