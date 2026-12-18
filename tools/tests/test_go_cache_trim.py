# SPDX-License-Identifier: Apache-2.0
"""tools/ops/go_cache_trim.py: only this repository's old Go archives go."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
import go_cache_trim as t  # noqa: E402


def test_only_old_copies_of_this_package_go(tmp_path):
    def put(name, body, age):
        p = tmp_path / name
        p.write_bytes(body)
        os.utime(p, (1000 - age, 1000 - age))
        return p
    arch = b"!<arch>\n" + b"x" * 50
    copies = [put("c%d" % i, arch + t.NAME, i) for i in range(4)]
    other = put("other", arch + b"example.org/pkg", 9)
    text = put("text", b"plain " + t.NAME + b"x" * 60, 9)
    small = put("small", b"!<arch>\n" + t.NAME, 9)
    # the size floor sits above `small` whatever the length of the module path in t.NAME
    assert t.trim(str(tmp_path), keep=2, min_bytes=len(b"!<arch>\n" + t.NAME) + 1)[0] == 2
    assert [p.exists() for p in copies] == [True, True, False, False]
    assert other.exists() and text.exists() and small.exists()
