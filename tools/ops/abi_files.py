# SPDX-License-Identifier: Apache-2.0
"""THE FILES OF THE MEMBER INTERFACE, for every tool that reads its numbers (lane w1185): core/member_abi.mojo and the topic
files of core/abi/. A number is defined in exactly one of them, whether tools/ops/abi_split_apply.py has been run or not:
before it a topic file only hands names on, after it core/member_abi.mojo does. One reader, so that no tool names one file and
misses a bit that lives in another."""
from __future__ import annotations

from pathlib import Path

ABI = "core/member_abi.mojo"
TOPICS = "core/abi"


def abi_rels(src) -> list[str]:
    """The files under the Mojo import root SRC, import-root-relative: the old file first (when it is there), then the topic
    files in name order."""
    src = Path(src)
    old = [ABI] if (src / ABI).is_file() else []
    return old + sorted("%s/%s" % (TOPICS, p.name) for p in (src / TOPICS).glob("abi_*.mojo"))


def is_abi(rel) -> bool:
    """Whether the import-root-relative path REL is one of them."""
    rel = str(rel).replace("\\", "/")
    return rel == ABI or rel.startswith(TOPICS + "/abi_")


def abi_text(src) -> str:
    """Their texts, one after another. OSError when there is none, as reading the one file raised."""
    rels = abi_rels(src)
    if not rels:
        raise FileNotFoundError("%s and %s/abi_*.mojo under %s" % (ABI, TOPICS, src))
    return "\n".join((Path(src) / rel).read_text(encoding="utf-8") for rel in rels)
