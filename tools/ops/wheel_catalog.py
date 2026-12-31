# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CATALOG IN THE PACKAGE'S WHEEL (what every public operation is, as data a program reads): which tools write it, which files it
must have, and what is wrong with one. tools/ops/capi_wheel.py writes it at the package step from the schemas of the tree that is
packed, and places it beside the package's models: the core looks for it there (src/catalog/place.mojo). The native archive
repackages the wheel's for every other language.

A file of its own because capi_wheel.py is an input of every library's build key and of every verify key (tools/ops/capi_split.py
KEY_BUILD), while no library's byte comes from here (as tools/ops/wheel_sources.py for the source files): a tool or a file of the
catalog added here rebuilds and reverifies nothing.

Serial: the tools run one after another, since a later one reads what an earlier one wrote; each splits its own work over the cores."""
import json
import subprocess
import sys
from pathlib import Path

#: the catalog's directory, below the package's
DIRECTORY = "catalog"
#: what writes it, in this order, each called with `--out <the catalog's directory>`
TOOLS = ("tools/ops/gen_catalog.py",)
#: the files a catalog without which is none
NEEDS = ("index.tsv", "facets.tsv", "installed.json")


def written(root, stage):
    """{a file's path in the catalog: its bytes} of the catalog of the checkout `root`, written into `stage`."""
    out = Path(stage) / DIRECTORY
    for tool in TOOLS:
        if subprocess.run([sys.executable, str(Path(root) / tool), "--out", str(out)]).returncode:
            raise SystemExit("capi_wheel: the catalog was not written (%s --out %s)" % (tool, out))
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def problems(catalog, version):
    """What is wrong with the catalog ({a file's path in it: its bytes}) of the package's wheel of `version`."""
    absent = [n for n in NEEDS if n not in catalog]
    if absent:
        return ["the catalog has no %s (tools/ops/gen_catalog.py)" % ", ".join(absent)]
    says = json.loads(catalog["installed.json"]).get("package_version")
    return [] if says == version else ["the catalog is of version %s" % says]
