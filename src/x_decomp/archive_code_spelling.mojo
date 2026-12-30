# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A parameter's text from its code, as the decomposition and the kernel model files write and read it
(x_decomp/archive_member_decomp.mojo, kernel_methods/archive_member_kernel.mojo). A leaf: it imports the floor alone. Once
per save or load."""
from core.archive_member_common import archive_enum_table


def archive_code_spelling(record_index: Int, name: String, code: Int) raises -> String:
    """The first spelling of parameter `name` whose code is `code` (the schema's table, Python's door's)."""
    var names = List[String]()
    var codes = List[Int]()
    archive_enum_table(record_index, name, names, codes)
    for k in range(len(names)):  # small-loop(a fixed name table)
        if codes[k] == code:
            return names[k].copy()
    raise Error("ValueError: mojolearn: the model bytes hold " + name + " code " + String(code)
        + ", which this library's table does not name")
