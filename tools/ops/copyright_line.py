# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COPYRIGHT LINE of a source file: `SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors`, right after its
`SPDX-License-Identifier` line and in that line's comment form (Andrew, 2026-12-17: the language packages name their
author as the Mojo core's files do). The generators pass every file they write through `with_copyright`, so a generated
file carries it too; a file with no license line, or that has the line already, is returned as it is.

    python3 tools/ops/copyright_line.py FILE...     add the line to hand-written files, in place

Serial: one short pass over each file's first lines."""
import sys

TEXT = "SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors"
_KEY = "SPDX-License-Identifier:"


def with_copyright(text: str) -> str:
    """`text` with the copyright line after its license line (looked for in the first twenty lines)."""
    if "SPDX-FileCopyrightText:" in text[:4000]:
        return text
    lines = text.split("\n")
    for k, line in enumerate(lines[:20]):
        at = line.find(_KEY)
        if at < 0:
            continue
        prefix = line[:at]
        closed = line.rstrip().endswith("*/") and prefix.lstrip().startswith("/*")
        if prefix.lstrip().startswith("/*"):
            prefix = prefix[:len(prefix) - len(prefix.lstrip())] + " * "
        lines.insert(k + 1, prefix + TEXT)
        if closed:  # a one-line block comment: the license line stays whole, the copyright is its own
            lines[k + 1] = line[:line.find("/*")] + "/* " + TEXT + " */"
        return "\n".join(lines)
    return text


def main(paths):
    changed = 0
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            old = fh.read()
        new = with_copyright(old)
        if new != old:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(new)
            changed += 1
    print("copyright_line: %d of %d files changed" % (changed, len(paths)))


if __name__ == "__main__":
    main(sys.argv[1:])
