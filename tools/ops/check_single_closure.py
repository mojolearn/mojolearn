#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The single C library's import closure reaches no split-build module.

The single library (tools/ops/capi_build.sh without --split) stages the closure of capi/mojolearn_core_capi.mojo. A
module of that closure that imports the split runtime (core/split_unit.mojo, which imports the generated
core/split_unit_map) or anything under capi/split/ stops the single build at staging (2026-12-09: a unit's seam
answer was written inside ensemble/ensemble_member.mojo). A unit's answer lives in its own `*_answer.mojo`, imported
only by the unit root. A file walk: serial by nature (one closure), a few seconds.

    check_single_closure.py      exit 1 and one line per offending import chain end
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"  # the Mojo import root (2026-12-09): ROOT_MODULE and the closure are relative to it
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "ops"))
import stage  # noqa: E402

ROOT_MODULE = "capi/mojolearn_core_capi.mojo"
#: written into the stage by the build itself (never committed)
BUILD_GENERATED = ("core.unicode_printable_generated", "core.archive_unicode_names_generated",
                   "tokenizer.impl.unicode_table_generated", "tokenizer.impl.unicode_nfc_generated",
                   "tokenizer.impl.unicode_steps_generated",
                   "randstreams.numpy_ziggurat_tables", "transformer.model_catalog_data",
                   "formats.framework_tables_data")


def main():
    generated = list(BUILD_GENERATED)
    for _ in range(64):
        try:
            paths = stage.sources(SRC, [ROOT_MODULE], adapter_tops=set(stage.ADAPTER_TOPS) - {"capi"},
                                  generated=tuple(generated), also=(REPO,))
            break
        except ValueError as problem:
            found = re.search(r"unresolved import in (\S+): (\S+)", str(problem))
            if found and found.group(2).startswith("core.split_"):
                print("SINGLE CLOSURE %s imports %s (a split-build module): move the unit answer to its own "
                      "*_answer.mojo imported only by the unit root" % (found.group(1), found.group(2)))
                return 1
            if not found:
                print("SINGLE CLOSURE %s" % problem)
                return 1
            generated.append(found.group(2))  # another build-time file missing in this checkout
    bad = [str(stage.rel_of(p, (SRC, REPO))) for p in paths
           if "/capi/split/" in "/" + str(stage.rel_of(p, (SRC, REPO))) or p.name.startswith("split_unit")]
    for rel in bad:
        print("SINGLE CLOSURE reaches %s" % rel)
    print("check_single_closure: %d modules, %d split modules" % (len(paths), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
