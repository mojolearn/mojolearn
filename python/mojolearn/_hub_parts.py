# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HUB PART LOAD: one family door that holds the public names of classes
defined one module per algorithm (lane py-algo-a2, 2026-11-28).

A door (`_expansion_linear.py`, `_expansion_trees.py`, `_expansion_cluster.py`,
`_expansion_neighbors.py`, `_expansion_ann.py`) calls, once, at its import:

    from . import _hub_parts
    _hub_parts.load(__name__, {"Name": "_module", ...})

with the dict written as a LITERAL of string constants: each name the door
holds, mapped to the package module that defines it, in the order the names
were defined when the classes were in the door's own file. `load` imports
every listed module once, in that order, and binds each name in the door's
namespace (the same object: `door.Name is module.Name`).

The selector reads that literal (tools/lane_select.py `_hub_part_loads`,
"hub part load"): a name a lane asks of the door is charged to the module that
defines it, and a part none of whose names the lane uses is not charged to
it. The premise is enforced by `tools/release_families.py check`
(`hub_part_problems`): a part's top level holds only imports, definitions,
assignments of literal values and the allow-listed import-time registrations
of its own classes, so loading a part the lane never uses runs nothing that
lane computes with. Every import here runs once per process, at the door's
import; no public call reaches this module.
"""


def load(door, parts):
    """Import the modules of `parts` (name -> package module, a literal in the
    door's source) in their order and bind each name in the module `door`."""
    # glue: once at the door's import, over its fixed literal part table
    import importlib
    import sys
    namespace = vars(sys.modules[door])
    package = door.rpartition(".")[0]
    modules = {}
    for part in dict.fromkeys(parts.values()):  # glue: the door's algorithm modules, once at import
        modules[part] = vars(importlib.import_module(package + "." + part))
    for name, part in parts.items():  # glue: the names the door holds, once at import
        namespace[name] = modules[part][name]
