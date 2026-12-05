# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What a verification process loaded: the native bindings, hashed, and the package's Python modules.

`binding_artifacts` and `_sha256` moved here from `_verify.py` unchanged (lane post090-verify-split-1,
2026-12-01); `_verify` re-exports both, so every caller reads the same functions. WHY A MODULE OF ITS OWN:
importing `_verify` runs `_families.load_all()` (every family and every unit), so the identity harness, which
imported `_verify` to hash the loaded bindings, put every binding of every family in every lane record's
`package.bindings` and, with `--record-per-lane`, ran every later lane of the process on that whole set. A
record could not say which families a lane loads. This module imports nothing of the package, so the record
lists what the lane's own process loaded (tools/release_families.py `record_problems` reads it).
"""
import hashlib
import os
import sys
import time

# A batched verify worker reports provenance after every cell; the loaded
# binding files do not change between cells, so each is hashed once per
# process. The key carries size and mtime, so a replaced file is rehashed.
_SHA256_MEMO = {}


def _sha256(path):
    try:
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
        if key in _SHA256_MEMO:
            return _SHA256_MEMO[key]
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        _SHA256_MEMO[key] = h.hexdigest()
        return _SHA256_MEMO[key]
    except OSError:
        return None


def binding_artifacts(*, require_loaded=True):
    """Every loaded mojolearn binding extension, hashed. DEVIATION 929.

    Include private host/tier aliases and resolve ExtensionFileLoader modules
    through their spec origin when they omit __file__. An unresolved loaded
    extension is an error. A controller that delegates all native work may
    pass require_loaded=False; the merged worker inventory must still exist.

    The compiled `.so` artifacts carry NO freshness signal: nothing ties one
    to the commit that built it, and a stale binary raises only when a
    signature happens to have drifted. So provenance records what CAN be
    established honestly -- the file's SHA-256, size and mtime at run time --
    and states `artifact_source_commit: "unverified"` outright rather than
    implying the repo commit covers the binaries. The closing mechanism (a
    compile-time commit+mode stamp read back at import, the way the vendor
    read-back already works) belongs to the bindings lane; see
    docs/CONFORMANCE.md, 'Artifact provenance'.
    """
    pkg = __name__.rsplit(".", 1)[0]
    backend = sys.modules.get(pkg + "._backend")
    # Routing placeholders are Python modules, never executed native bytes.
    # The corresponding loaded host extension is inventoried independently.
    placeholders = tuple(value for key in ("_HostBinding", "_NoGpuBinding", "_MissingUpperTier", "_IdenticalOnlyTier")
                         if isinstance(value := vars(backend).get(key) if backend else None, type))
    out = []
    for name, mod in sorted(list(sys.modules.items())):
        if not name.startswith(pkg + ".") or not name.rsplit(".", 1)[-1].startswith("_mojolearn"):
            continue
        if type(mod) in placeholders:
            continue
        fields = vars(mod) if mod is not None else {}
        spec = fields.get("__spec__")
        file_path, origin = fields.get("__file__"), getattr(spec, "origin", None)
        paths = {os.path.realpath(os.fspath(value)) for value in (file_path, origin)
                 if value and value not in ("built-in", "frozen")}
        if len(paths) != 1:
            raise RuntimeError(f"native binding provenance unresolved for {name}: missing or conflicting loaded paths")
        path = paths.pop()
        if not path.endswith((".so", ".dylib", ".pyd")):
            raise RuntimeError(f"native binding provenance unresolved for {name}: {path} is not an extension")
        try:
            st = os.stat(path)
            digest = _sha256(path)
        except OSError as exc:
            raise RuntimeError(f"native binding provenance unresolved for {name}: {path}: {exc}") from exc
        if st.st_size < 1 or not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError(f"native binding provenance unresolved for {name}: empty artifact {path}")
        out.append({
            "module": name,
            "file": path,
            "path_source": "__file__" if file_path else "__spec__.origin",
            "sha256": digest,
            "size": st.st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                   time.gmtime(st.st_mtime)),
            "artifact_source_commit": "unverified",
        })
    if require_loaded and not out:
        raise RuntimeError("no loaded native binding provenance")
    return out


def loaded_python_modules():
    """The package's Python modules this process has imported (`mojolearn` and `mojolearn.<name>`, binding
    extensions excluded), as sorted module names. Read from `sys.modules` only: nothing is imported or hashed.
    tools/release_families.py maps each to its family by the map's `python.rules`."""
    pkg = __name__.rsplit(".", 1)[0]
    out = []
    for name, mod in list(sys.modules.items()):
        if mod is None or not (name == pkg or name.startswith(pkg + ".")):
            continue
        if name.rsplit(".", 1)[-1].startswith("_mojolearn"):
            continue
        path = str(getattr(mod, "__file__", "") or "")
        if path.endswith(".py"):
            out.append(name)
    return sorted(out)
