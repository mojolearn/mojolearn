# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""tools/ops/copyright_line.py: the line goes after the license line in its comment form, once."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
from copyright_line import TEXT, with_copyright  # noqa: E402


def test_each_comment_form():
    assert with_copyright("# SPDX-License-Identifier: Apache-2.0\nx\n") == "# SPDX-License-Identifier: Apache-2.0\n# %s\nx\n" % TEXT
    assert with_copyright("// SPDX-License-Identifier: Apache-2.0\n") == "// SPDX-License-Identifier: Apache-2.0\n// %s\n" % TEXT
    assert with_copyright("/* SPDX-License-Identifier: Apache-2.0\n * x */\n").split("\n")[1] == " * " + TEXT
    assert with_copyright("/-\nSPDX-License-Identifier: Apache-2.0\n-/\n").split("\n")[2] == TEXT
    one = with_copyright("/* SPDX-License-Identifier: Apache-2.0 */\nint x;\n").split("\n")
    assert one[0].endswith("*/") and one[1] == "/* %s */" % TEXT


def test_once_and_only_with_a_license_line():
    text = with_copyright("# SPDX-License-Identifier: Apache-2.0\n")
    assert with_copyright(text) == text and with_copyright("no license here\n") == "no license here\n"


def test_every_package_source_file_names_its_author():
    listed = subprocess.run(["git", "ls-files", "python_capi", "go", "rust", "julia", "cpp", "r", "lean"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.split()
    missing = []
    for rel in listed:
        if not rel.endswith((".py", ".go", ".rs", ".jl", ".hpp", ".cpp", ".c", ".R", ".lean")):
            continue
        head = (ROOT / rel).read_text(encoding="utf-8", errors="replace")[:4000]
        if "SPDX-License-Identifier" in head and "SPDX-FileCopyrightText: 2026 Andrew Hendel" not in head:
            missing.append(rel)
    assert missing == []
