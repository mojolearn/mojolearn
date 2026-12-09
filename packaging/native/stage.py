#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build-time distribution tooling only; nothing here is installed or executed by Mojo callers."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
#: The Mojo import root (2026-12-09, the move under src/): every source path below, the entry points of
#: entrypoints.txt and the staged package's layout are relative to it, as the imports are.
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools"))
from bincache import EXTERNAL_TOP, parse_imports, resolve  # noqa: E402

#: The adapter trees a native closure must not reach, as module prefixes: the C library root (capi/, lane CAPI: its
#: @export functions are the C adapter's, not the Mojo package's). The Mojo adapter (mojo_api/, lane MOJOAPI) is
#: core-side and may be packaged. (lane old-python-core r4, 2026-12-08: "bindings" and "providers" left this list:
#: the old Python adapter tree is deleted, so an import of it is already refused below as an unresolved import.)
ADAPTER_TOPS = ("capi",)


def rel_of(path, roots):
    """`path` relative to the first of `roots` that holds it (a staged tree keeps that layout: `core/...` from the
    import root src/, `bench/...` from the repository root beside it, as the one flat tree had them)."""
    for base in roots:
        try:
            return path.relative_to(base)
        except ValueError:
            continue
    raise ValueError(f"{path} is outside the source roots {[str(r) for r in roots]}")


def sources(root, entries, adapter_tops=None, generated=(), also=()):
    """Resolve every local import, including parent initializers and conditional imports.

    `root` is the Mojo import root (the checkout's src/ since 2026-12-09); `entries` are relative to it.
    `also`: further import roots searched after `root`, as a compile's later `-I` (the repository root, for the few
    checks under src/ that import bench/, which stays at the repository root). Place a returned path in a stage with
    `rel_of(path, (root,) + tuple(also))`.
    `generated`: dotted module prefixes the caller writes into its stage itself, after this walk (the split build's
    core/split_unit_map and core/split_hooks_<unit>: never committed). An import of one is not followed and is not
    an unresolved import; every other missing module is still refused."""
    generated = tuple(generated)
    roots = tuple(Path(r).resolve() for r in (root,) + tuple(also))
    # `adapter_tops`: the top-level trees this closure may not reach (default ADAPTER_TOPS). The C API library's own
    # build passes the set without "capi": capi/ is the root being built there, and may import core but no adapter.
    if adapter_tops is None:
        adapter_tops = ADAPTER_TOPS
    pending = [root / entry for entry in entries]
    seen = set()
    while pending:
        path = pending.pop().resolve()
        rel = rel_of(path, roots)  # refuse a dependency outside the source roots
        if path in seen:
            continue
        seen.add(path)
        for module, names in parse_imports(path.read_text()):
            if generated and module.startswith(generated):
                continue
            if module == "python" or module.startswith(("python.", "std.python")):
                raise ValueError(f"Python runtime dependency in {rel}: {module}")
            if module == "std" and "python" in names:
                raise ValueError(f"Python runtime dependency in {rel}: std.python")
            # A native closure never reaches an adapter tree (lane SPLIT, 2026-12-05): a native distribution that
            # reached it would carry adapter code.
            if module.split(".")[0] in adapter_tops:
                raise ValueError(f"adapter dependency in {rel}: {module}")
            # bincache's conservative resolver can return a parent initializer
            # even when the final module is absent. A distributor must refuse
            # that case rather than emit a package with a broken import.
            if module.startswith("."):
                dots = len(module) - len(module.lstrip("."))
                base = path.parent
                for _ in range(dots - 1):
                    base = base.parent
                candidates = [base.joinpath(*module.lstrip(".").split("."))]
            else:
                candidates = [base.joinpath(*module.split(".")) for base in roots + (path.parent,)]
            if module.split(".")[0] not in EXTERNAL_TOP and not any(
                candidate.is_dir() or candidate.with_suffix(".mojo").is_file() for candidate in candidates
            ):
                raise ValueError(f"unresolved import in {rel}: {module}")
            found = resolve(module, names, path, list(roots))
            if found is None:
                raise ValueError(f"unresolved import in {rel}: {module}")
            pending.extend(found - seen)
        # An entry point can have parent packages even if nothing imports it.
        home = next(base for base in roots if path.is_relative_to(base))
        for parent in rel.parents:
            if parent == Path("."):
                continue
            init = home / parent / "__init__.mojo"
            if init.is_file() and init not in seen:
                pending.append(init)
    return sorted(seen)


def namespace(text, path, local_roots):
    """Relocate repository imports under mojolearn, leaving code and docstrings intact."""
    prefix = "." * len(path.parts)
    result = []
    in_doc = False
    for line in text.splitlines(keepends=True):
        quotes = line.count('"""')
        if in_doc:
            if quotes % 2:
                in_doc = False
            result.append(line)
            continue
        if quotes % 2:
            in_doc = True
            result.append(line)
            continue
        # Some shared numerical modules also contain a standalone check.
        # Mojo allows importing them from source but precompiled packages may
        # not contain a program entry point. Preserve its body under a private
        # name; no algorithm or caller-facing function is changed.
        if line.startswith("def main("):
            line = line.replace("def main(", "def _standalone_main(", 1)
        match = re.match(r"(\s*from\s+)([\w.]+)(\s+import\s+)", line)
        if match and match[2].split(".")[0] in local_roots:
            line = line[:match.start(2)] + prefix + line[match.start(2):]
        elif re.match(r"\s*import\s+", line):
            # Keep the binding of `import root` and `import root.child as alias`.
            match = re.fullmatch(r"(\s*)import\s+([\w.]+)(?:\s+as\s+(\w+))?(\s*(?:#.*)?\n?)", line)
            if match and match[2].split(".")[0] in local_roots:
                module, _, leaf = match[2].rpartition(".")
                if module and not match[3]:
                    raise ValueError(f"dotted local import needs an alias: {path}: {line.strip()}")
                alias = " as " + match[3] if match[3] else ""
                line = f"{match[1]}from {prefix}{module} import {leaf}{alias}{match[4]}"
            elif any(module.split(".")[0] in local_roots for module, _ in parse_imports(line)):
                raise ValueError(f"unsupported local import: {path}: {line.strip()}")
        result.append(line)
    return "".join(result)


def stage(root, destination):
    # `root` is the repository; the sources are read from its import root, root/src (entrypoints.txt lists
    # import-root-relative modules).
    src = root / "src"
    # Refuse an existing directory: stale sources must never enter a new artifact.
    destination.mkdir(parents=True, exist_ok=False)
    entries = [line.strip() for line in (root / "packaging/native/entrypoints.txt").read_text().splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    roots = (src, root)  # bench/ (imported by a few checks) stays at the repository root
    paths = sources(src, entries, also=(root,))
    local_roots = {rel_of(path, roots).parts[0] for path in paths}
    records = []
    package = destination / "mojolearn"
    package.mkdir()
    (package / "__init__.mojo").write_text(
        '# SPDX-License-Identifier: Apache-2.0\n'
        '"""Native machine learning for Mojo.\n\n'
        'In `identical` mode, mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.\n'
        '"""\n'
        'from .checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, NUMERIC_FAST\n'
    )
    for path in paths:
        rel = rel_of(path, roots)
        original = path.read_text()
        relocated = namespace(original, rel, local_roots)
        if rel == Path("core/package_profile.mojo"):
            marker = "comptime NATIVE_PACKAGE = False"
            if relocated.count(marker) != 1:
                raise ValueError("native package profile marker missing or ambiguous")
            relocated = relocated.replace(marker, "comptime NATIVE_PACKAGE = True")
        target = package / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(relocated)
        records.append(dict(path=rel.as_posix(), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            packaged_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        for parent in target.parents:
            if parent == package:
                break
            init = parent / "__init__.mojo"
            if not init.exists():
                init.write_text("# SPDX-License-Identifier: Apache-2.0\n")
    manifest = dict(schema=1, default_mode="identical", fast="Apple only", entrypoints=entries,
                    mojo="1.2.0", max_core="26.7.0", sources=records)
    (destination / "native-sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Staged {len(entries)} entry points and {len(paths)} source modules")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(ROOT, args.destination.resolve())
