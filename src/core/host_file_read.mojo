# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A WHOLE FILE'S BYTES for the core (lane misc-a, 2026-12-07): the host model functions read a saved model at the path
the caller names (core/host_fn_entry.mojo), as the captured programs' paths are read (usermodel/lower.mojo,
training/checkpoint.mojo `_read_all_bytes`: `open(path, "r")` then `read_bytes()`, the repository's pattern with
evidence behind it), without its per-byte copy. A file that cannot be opened or read is refused in Python's open()
words. Pure: no state; once per call; serial by nature (one stream)."""


def host_file_bytes(path: String) raises -> List[UInt8]:
    """The whole file at `path` (one read), refused in Python's open() words when it cannot be opened or read."""
    var bytes = List[UInt8]()
    try:
        var fh = open(path, "r")
        bytes = fh.read_bytes()
        fh.close()
    except:
        raise Error("FileNotFoundError: [Errno 2] No such file or directory: '" + path + "'")
    return bytes^
