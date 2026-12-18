#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Old compiled copies of THIS repository's Go package removed from Go's build cache, the newest two kept.

Each change of the generated package leaves one archive of about 430 MB in `go env GOCACHE`, which Go keeps for five days
after its last use: 238 of them held 102 GB of the laptop's disk on 2026-12-17. An archive is taken only when it is a Go
archive over 100 MB that names github.com/mojolearn/mojolearn/go/mojolearn; every other entry, of this or any other project, stays. Run by
tools/ops/adapter_forms.sh after the Go unit. Serial: a directory walk and a few file reads."""
import mmap
import os
import subprocess
import sys

KEEP = 2
MIN_BYTES = 100_000_000
NAME = b"github.com/mojolearn/mojolearn/go/mojolearn"


def ours(path):
    with open(path, "rb") as h, mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ) as m:
        return m[:8] == b"!<arch>\n" and m.find(NAME) >= 0


def trim(cache, keep=KEEP, min_bytes=MIN_BYTES):
    """(files removed, bytes removed) of the cache directory `cache`."""
    found = []
    for base, _dirs, names in os.walk(cache):
        for n in names:
            p = os.path.join(base, n)
            try:
                s = os.stat(p)
                if s.st_size >= min_bytes and ours(p):
                    found.append((s.st_mtime, s.st_size, p))
            except OSError:
                continue  # (another go process took it)
    found.sort(reverse=True)
    gone = found[keep:]
    for _t, _z, p in gone:
        os.remove(p)
    return len(gone), sum(z for _t, z, _p in gone)


if __name__ == "__main__":
    where = sys.argv[1] if len(sys.argv) > 1 else subprocess.run(["go", "env", "GOCACHE"], capture_output=True,
                                                                  text=True, check=True).stdout.strip()
    n, z = trim(where)
    print("go_cache_trim: %d old copies of the Go package removed (%.1f GB), the newest %d kept" % (n, z / 1e9, KEEP))
