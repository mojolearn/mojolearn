# SPDX-License-Identifier: Apache-2.0
"""THE ONE READER OF THE MEMBER FAMILY AND NOTICE LEAVES (audit w622a, 2026-12-21; AGENTS.md "No duplicates").

Lane w622-untangle-hubs closed two records so that a new number rebuilds few libraries:
  core/member_families.mojo   families 0 .. 79; a family added since is its own module core/member_family_<name>.mojo
                              (`comptime MEMBER_FAMILY_<NAME> = <n>`), with core/member_family_count.mojo the count
  core/member_notices.mojo    notice codes 1 .. 31; a code added since is core/member_notice_code_<name>.mojo
Every tool that reads the family numbers (tools/ops/capi_split.py, gen_member_schema.py, check_split_seams.py,
api_coverage_audit.py, check_capi_header.py) or the notice codes (gen_member_schema.py `notice_lines`) finds the
leaves HERE, in one order (the record first, then the leaves by file name), and the family numbers are refused here
when one number has two names or one name two numbers. tools/ops/check_hand_numbers.py reads the same leaves through
its own scans (its "leaf_prefix", FAMILY_LEAF_PREFIX below) and refuses a reused code as for every table.

Pure functions over paths: no state, no import of another tool.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

FAMILY_RECORD = "core/member_families.mojo"
FAMILY_LEAF_GLOB = "member_family_*.mojo"
#: the import-root-relative prefix of a family leaf (check_hand_numbers' "leaf_prefix")
FAMILY_LEAF_PREFIX = "core/member_family_"
FAMILY_RE = re.compile(r"^comptime MEMBER_FAMILY_(\w+)\s*=\s*(\d+)", re.M)
NOTICE_LEAF_GLOB = "member_notice_code_*.mojo"


class LeafError(ValueError):
    """A family number given twice (two names for one number, or two numbers for one name)."""


def family_leaf_paths(record) -> list[Path]:
    """The family leaves beside the record `record` (core/member_families.mojo's path), in file-name order."""
    core = Path(record).parent
    return sorted(core.glob(FAMILY_LEAF_GLOB)) if core.is_dir() else []


def family_texts(record) -> list[str]:
    """The texts of the family record `record` and its leaves, the record first."""
    record = Path(record)
    return [record.read_text()] + [p.read_text() for p in family_leaf_paths(record)]


def family_leaf_rels(core_dir) -> list[str]:
    """The import-root-relative paths of the family leaves of `core_dir` (an import root's core/), in name order:
    for a reader that loads files through its own index."""
    core_dir = str(core_dir)
    names = sorted(os.listdir(core_dir)) if os.path.isdir(core_dir) else []
    return ["core/" + n for n in names if n.startswith("member_family_") and n.endswith(".mojo")]


def family_numbers_of(texts) -> dict[str, int]:
    """{MEMBER_FAMILY_ suffix: number} of the record and leaf texts `texts` (COUNT left out); a number given two names
    or a name given two numbers is refused (LeafError)."""
    numbers, names = {}, {}
    for text in texts:
        for name, n in FAMILY_RE.findall(text):
            if name == "COUNT":
                continue
            number = int(n)
            if name in numbers and numbers[name] != number:
                raise LeafError("member family MEMBER_FAMILY_%s is given %d and %d" % (name, numbers[name], number))
            if number in names and names[number] != name:
                raise LeafError("member family number %d is MEMBER_FAMILY_%s and MEMBER_FAMILY_%s: a number is never "
                                "reused" % (number, names[number], name))
            numbers[name] = number
            names[number] = name
    return numbers


def family_numbers(record) -> dict[str, int]:
    """`family_numbers_of` the record `record` and its leaves."""
    return family_numbers_of(family_texts(record))


def notice_leaf_paths(core_dir) -> list[Path]:
    """The notice-code leaves of `core_dir` (core/member_notice_code_*.mojo), in name order."""
    core_dir = Path(core_dir)
    return sorted(core_dir.glob(NOTICE_LEAF_GLOB)) if core_dir.is_dir() else []
