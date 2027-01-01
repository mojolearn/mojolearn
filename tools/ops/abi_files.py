# SPDX-License-Identifier: Apache-2.0
"""THE FILES OF THE MEMBER INTERFACE, for every tool that reads its numbers (lane w1185): the topic files of core/abi/. A
number is defined in exactly one of them. One reader, so that no tool names one file and misses a bit that lives in another.
(core/member_abi.mojo, which defined them all before tools/ops/abi_split_apply.py ran and only handed them on after, is gone
since lane w1434, 2027-01-01; a tree that has it, as a tool's test makes one, is read with it.)"""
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


#: THE HOST DOOR'S LAYOUT WORDS (audit w1185a): MEMBER_LAYOUT_* are core/member_host_door.mojo's until
#: tools/ops/abi_split_apply.py cuts the input cast out of it into core/member_host_cast.mojo, and that file's after.
#: A word is defined in exactly one of the two at any time (before the switch the second only hands names on).
DOOR = "core/member_host_door.mojo"
DOOR_PARTS = ("core/member_host_cast.mojo",)


def door_text(src) -> str:
    """The texts of the host door and of the parts cut out of it that hold numbers a tool reads, one after another.
    OSError when the door is not there, as reading the one file raised."""
    src = Path(src)
    texts = [(src / DOOR).read_text(encoding="utf-8")]
    return "\n".join(texts + [(src / rel).read_text(encoding="utf-8") for rel in DOOR_PARTS if (src / rel).is_file()])


def abi_text(src) -> str:
    """Their texts, one after another. OSError when there is none, as reading the one file raised."""
    rels = abi_rels(src)
    if not rels:
        raise FileNotFoundError("%s and %s/abi_*.mojo under %s" % (ABI, TOPICS, src))
    return "\n".join((Path(src) / rel).read_text(encoding="utf-8") for rel in rels)
