#!/usr/bin/env python3
"""Compare source public names with wheel contents without importing either.

An export is packaging evidence, not numerical qualification or a distinct
algorithm. Release builders use --require-complete to reject a candidate that
omits or carries stale Python implementation/verifier bytes or bundled reference
assets from this source.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bindings'))
import pypi_limits  # noqa: E402  per-project PyPI upload limits (bindings/pypi_limits.json)


# ------------------------------------------------------------------ the public surface, read without importing
# The surface walk below was tools/verify_surface_index.py's public_surface (deleted with the old Python verify, at
# 838ad63a2e); it is kept here, unchanged in what it reads, because this audit compares that surface with a wheel.
# `matrix.ROOT` is the tree it reads (inspect_wheel points it at an unpacked wheel).

def _module_all(path):
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError):
        return []
    names = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in ("__all__", "_DEPRECATED_ALIASES") for t in node.targets):
            try:
                names.extend(ast.literal_eval(node.value))
            except (ValueError, TypeError):
                continue
    return list(dict.fromkeys(names))


def _package_index(root):
    """(kinds, aliases) over the package's top level; an alias (`A = B`, or a `_DEPRECATED_ALIASES` literal)
    resolves to the class it names."""
    kinds, aliases = {}, {}
    for path in sorted(Path(root, "bindings/mojolearn").glob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError):
            continue
        rel = os.path.relpath(path, root)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                kinds.setdefault(node.name, ("class", rel))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kinds.setdefault(node.name, ("function", rel))
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                  and isinstance(node.value, ast.Name)):
                aliases.setdefault(node.targets[0].id, node.value.id)
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == "_DEPRECATED_ALIASES"):
                for old, new in ast.literal_eval(node.value).items():
                    aliases.setdefault(old, new)
    return kinds, aliases


#: public import paths not re-exported by mojolearn.__all__
_EXTRA_PUBLIC_MODULES = (
    "parallel_preprocessing", "parallel_classical", "parallel_ensemble", "parallel_graph", "parallel_neighbors",
    "parallel_neighbors_reference", "parallel_training", "parallel_forecasting", "parallel_gaussian_process",
    "parallel_ivf", "parallel_model_selection",
)


def _package_export(root, path, export, seen=None):
    """Resolve a nested package export without importing it; resolution stays in its defining module."""
    path = Path(path)
    seen = set() if seen is None else seen
    key = (path, export)
    fallback = ("name", os.path.relpath(path, root), export)
    if key in seen or not path.is_file():
        return fallback
    seen.add(key)
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == export:
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            return kind, os.path.relpath(path, root), export
        if isinstance(node, ast.ImportFrom) and node.level and node.module:
            for alias in node.names:
                if (alias.asname or alias.name) == export:
                    parent = path.parent
                    for _ in range(node.level - 1):
                        parent = parent.parent
                    target = parent.joinpath(*node.module.split("."))
                    target = target / "__init__.py" if target.is_dir() else target.with_suffix(".py")
                    return _package_export(root, target, alias.name, seen)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == export for t in node.targets):
            if isinstance(node.value, ast.Name):
                return _package_export(root, path, node.value.id, seen)
    return fallback


def _public_surface(root):
    """({name: (kind, where, target)}, [module]): every top-level export or `<submodule>.<export>` of the tree at
    ROOT, and `target` the real class or function it names."""
    index, aliases = _package_index(root)
    top = _module_all(os.path.join(root, "bindings/mojolearn/__init__.py"))
    surface, modules = {}, []

    def resolve(export, fallback):
        target = aliases.get(export, export)
        kind, where = index.get(target, ("name", fallback))
        return kind, where, target

    for name in top:
        package = Path(root) / "bindings/mojolearn" / name
        if (package / "__init__.py").is_file():
            for path in sorted(package.rglob("*.py")):
                relative = path.relative_to(package)
                if any(p.startswith("_") for p in relative.parts[:-1]):
                    continue
                if path.name.startswith("_") and path.name != "__init__.py":
                    continue
                parts = relative.parts[:-1] if path.name == "__init__.py" else (*relative.parts[:-1], path.stem)
                module = ".".join((name, *parts))
                modules.append(module)
                for export in _module_all(path):
                    surface[f"{module}.{export}"] = _package_export(root, path, export)
            continue
        sub = os.path.join(root, f"bindings/mojolearn/{name}.py")
        if os.path.exists(sub) and name not in index:
            modules.append(name)
            for export in _module_all(sub):
                surface[f"{name}.{export}"] = resolve(export, f"bindings/mojolearn/{name}.py")
            continue
        surface[name] = resolve(name, "bindings/mojolearn/__init__.py")
    impl = os.path.join(root, "bindings/mojolearn/_metrics_impl.py")
    if "metrics" in top and os.path.exists(impl):
        modules.append("metrics")
        surface.pop("metrics", None)
        for node in ast.parse(Path(impl).read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                surface[f"metrics.{node.name}"] = ("function", "bindings/mojolearn/_metrics_impl.py", node.name)
    for module in _EXTRA_PUBLIC_MODULES:
        path = os.path.join(root, f"bindings/mojolearn/{module}.py")
        if not Path(path).is_file():
            continue
        tree = ast.parse(Path(path).read_text())
        declared = _module_all(path)
        modules.append(module)
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") or (declared and node.name not in declared):
                    continue
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                surface[f"{module}.{node.name}"] = (kind, f"bindings/mojolearn/{module}.py", node.name)
    for m in modules:
        surface.pop(m, None)
    return surface, sorted(set(modules))


class matrix:  # noqa: N801  the name the audit below always used for the surface index
    ROOT = str(Path(__file__).resolve().parents[1])

    @classmethod
    def public_surface(cls):
        return _public_surface(cls.ROOT)


def source_payload(root):
    """All package implementations, including a newly added subpackage.

    Do not restrict this to the packer's allow-list: that would miss a package
    accidentally omitted from both setuptools and the Linux packing loop.
    Tests and bytecode are development inputs, not installed algorithms.
    """
    root = Path(root)
    package = root / 'bindings' / 'mojolearn'
    result = {}
    for path in package.rglob('*.py'):
        relative = path.relative_to(package)
        if any(part in ('tests', '__pycache__') for part in relative.parts):
            continue
        result['mojolearn/' + relative.as_posix()] = path
    # Both builders embed tools/identity_trace_diff.py as mojolearn/_identity_trace_diff.py. (The old harness copies,
    # _identity_break.py and _identity_lane_*.py, are deleted with the old Python verify; at 838ad63a2e.)
    result['mojolearn/_identity_trace_diff.py'] = root / 'tools' / 'identity_trace_diff.py'
    return result


def reference_payload(root):
    """Committed reference table and portable models used by installed checks."""
    package = Path(root) / 'bindings' / 'mojolearn'
    base = package / 'verify_reference'
    paths = (list(base.glob('*.json')) + list((base / 'models').glob('*'))
             + list((base / 'ctr_models').glob('*.npz')))
    return {'mojolearn/' + path.relative_to(package).as_posix(): path
            for path in paths if path.is_file()}


def payload_gaps(wheel, root):
    result = {}
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        for kind, sources in (('python', source_payload(root)),
                              ('reference', reference_payload(root))):
            missing, changed = [], []
            for member, source in sources.items():
                if member not in names:
                    missing.append(member)
                elif archive.read(member) != source.read_bytes():
                    changed.append(member)
            result['missing_' + kind + '_payload'] = sorted(missing)
            result['changed_' + kind + '_payload'] = sorted(changed)
    return result


def inspect_wheel(wheel):
    wheel = Path(wheel)
    original_root = matrix.ROOT
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for name in names:
            path = PurePosixPath(name)
            if not name.startswith('mojolearn/') or not name.endswith('.py'):
                continue
            if '..' in path.parts or path.is_absolute():
                raise ValueError(f'unsafe wheel member: {name}')
            target = Path(tmp) / 'bindings' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
        if not (Path(tmp) / 'bindings/mojolearn/__init__.py').is_file():
            raise ValueError('wheel has no mojolearn package')
        try:
            matrix.ROOT = tmp
            surface, modules = matrix.public_surface()
        finally:
            matrix.ROOT = original_root
    host_binaries = sorted(n for n in names if n.startswith('mojolearn/host/') and n.endswith('.so'))
    return dict(wheel=wheel.name, sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                public_names=sorted(surface), public_modules=modules,
                host_binaries=host_binaries, host_bindings=host_bindings(wheel, host_binaries))


#: The index a merged build writes beside its files (bindings/merged_build.sh).
MERGED_INDEX = '_mojolearn_merged.json'


def host_bindings(wheel, host_binaries):
    """{binding: wheel member that serves it} for host/: a binding's own
    `<name>.so`, else the merged file host/'s index names for it (the merged
    layout ships one file for every host binding)."""
    served = {}
    with zipfile.ZipFile(wheel) as archive:
        if 'mojolearn/host/' + MERGED_INDEX in archive.namelist():
            index = json.loads(archive.read('mojolearn/host/' + MERGED_INDEX))
            for fname, members in index.get('files', {}).items():
                if 'mojolearn/host/' + fname in host_binaries:
                    served.update({m: 'mojolearn/host/' + fname for m in members})
    for member in host_binaries:
        name = PurePosixPath(member).stem
        if member.endswith('.so') and not any(member == f for f in served.values()):
            served[name] = member
    return dict(sorted(served.items()))


def audit(wheels, source_root=None):
    """Audit against explicit package sources, independently of newer tooling."""
    original_root = matrix.ROOT
    if source_root is not None:
        matrix.ROOT = str(Path(source_root).resolve())
    try:
        return _audit(wheels)
    finally:
        matrix.ROOT = original_root


def _audit(wheels):
    surface, modules = matrix.public_surface()
    results = []
    for wheel in wheels:
        row = inspect_wheel(wheel)
        row['source_names_absent_from_wheel'] = sorted(set(surface) - set(row['public_names']))
        row['wheel_names_absent_from_source'] = sorted(set(row['public_names']) - set(surface))
        row.update(payload_gaps(wheel, matrix.ROOT))
        row['source_payload_complete'] = not any(row[key] for key in (
            'source_names_absent_from_wheel', 'missing_python_payload', 'changed_python_payload',
            'missing_reference_payload', 'changed_reference_payload'))
        results.append(row)
    return dict(scope='Public export inventory; includes aliases, helpers and constants. '
                      'Neither an algorithm count nor numerical qualification.',
                source_public_names=sorted(surface), source_public_modules=modules, wheels=results)


def _wheel_facts(wheel):
    """(dist-info dir, METADATA message, WHEEL tags, payload names, the small
    .dist-info files read) of one wheel, without extracting it; None when the
    wheel does not hold exactly one .dist-info directory."""
    from email import policy
    from email.parser import BytesParser
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if not n.endswith('/')]
        dists = sorted({n.split('/')[0] for n in names if n.split('/')[0].endswith('.dist-info')})
        if len(dists) != 1:
            return None
        dist = dists[0]
        read = {n: archive.read(n) for n in names if n.startswith(dist + '/')
                and n.rsplit('/', 1)[-1] in ('METADATA', 'WHEEL', 'gpu_plugins.json', 'gpu_plugin.json', 'gpu_payload.json')}
    metadata = BytesParser(policy=policy.compat32).parsebytes(read.get(dist + '/METADATA', b''))
    tags = BytesParser(policy=policy.compat32).parsebytes(read.get(dist + '/WHEEL', b'')).get_all('Tag', [])
    payload = sorted(n for n in names if not n.startswith(dist + '/'))
    return dist, metadata, tags, payload, read


def split_audit(wheels, allow_over_limit=False):
    """Check core, vendor bundles and experimental payload ownership.

    This is file inspection, not numerical qualification. Experimental payloads
    may be inspected here; the publisher independently refuses them.

    A wheel over its PyPI file limit (bindings/pypi_limits.json) is a problem,
    unless `allow_over_limit` (a MEASUREMENT BUILD, `tools/release.py candidate`,
    the packer's --local-version) AND the wheel's version is a PEP 440 local
    version, which PyPI refuses to upload: then it is listed under `over_limit`
    and packs (Andrew, 2026-11-28: the core may cross 100 MiB; a release refuses
    it until pypi_limits.json records a grant). Every other caller (the release,
    the publish check, the qualification) passes nothing and refuses as before.
    """
    from verify_linux_surface_qualification import load_gpu_plugins
    plugins = load_gpu_plugins()
    packages = {r['distribution']: r for r in plugins.distribution_rows(include_experimental=True)}
    problems, rows, owner, versions, tagsets = [], [], {}, set(), set()
    over_limit = []
    for wheel in map(Path, wheels):
        facts = _wheel_facts(wheel)
        if facts is None:
            problems.append(f'{wheel.name}: not exactly one dist-info directory')
            continue
        dist, metadata, tags, payload, read = facts
        name, version = metadata.get('Name', ''), metadata.get('Version', '')
        versions.add(version)
        tagsets.add(tuple(sorted(tags)))
        requires = metadata.get_all('Requires-Dist', [])
        for member in payload:
            if member in owner:
                problems.append(f'{member} is in both {owner[member]} and {wheel.name}')
            owner[member] = wheel.name
        row = dict(wheel=wheel.name, path=str(wheel), distribution=name, version=version,
                   tags=sorted(tags), members=len(payload),
                   binaries=sum(m.endswith('.so') for m in payload))
        if wheel.stat().st_size > pypi_limits.file_limit(name) and allow_over_limit and '+' in version:
            over_limit.append(dict(wheel=wheel.name, distribution=name, compressed_bytes=wheel.stat().st_size,
                                   pypi_limit_bytes=pypi_limits.file_limit(name)))
        elif wheel.stat().st_size > pypi_limits.file_limit(name):
            problems.append(f'{wheel.name}: exceeds the configured project upload budget '
                            f'({pypi_limits.file_limit(name) // 2**20} MiB, bindings/pypi_limits.json)')
        if name == plugins.CORE_DISTRIBUTION:
            row['role'] = plugins.CORE_PROFILE
            stray = [m for m in payload if plugins.member_vendor(m)]
            if stray:
                problems.append(f'{wheel.name}: the core carries GPU members, e.g. {stray[0]}')
            if 'mojolearn/__init__.py' not in payload:
                problems.append(f'{wheel.name}: the core carries no mojolearn/__init__.py')
            extras = sorted(metadata.get_all('Provides-Extra', []))
            # numpy/verify, and the framework adapters' torch/max (their pins,
            # packaging/adapters/pins.json) and the AnnData front-end's anndata and the medical image front-end's
            # medimage; never a GPU vendor
            if set(extras) - {'verify', 'numpy', 'torch', 'max', 'anndata', 'medimage'}:
                problems.append(f'{wheel.name}: the core declares Provides-Extra {extras}; only numpy and verify '
                                '(and the adapter extras torch, max, anndata and medimage) are allowed')
            pins = [r for r in requires if re.split(r'[\s;=<>!~\[(]', r, maxsplit=1)[0]
                    .strip().lower().replace('_', '-') in packages]
            if sorted(pins) != sorted(plugins.core_requirements(version)):
                problems.append(f'{wheel.name}: core GPU dependency pins disagree with the package registry')
            marker_name, expected = plugins.CORE_MARKER, plugins.core_marker(version)
        elif name == plugins.META_DISTRIBUTION:
            # THE LINUX `mojolearn` WHEEL (2026-10-20): metadata only, requiring
            # exactly the core and both vendors at its version.
            row['role'] = plugins.META_PROFILE
            if not wheel.name.startswith(f"{plugins.META_WHEEL_NAME}-{version}-"):
                problems.append(f'{wheel.name}: filename differs from package metadata')
            if payload:
                problems.append(f'{wheel.name}: the mojolearn meta wheel carries files, e.g. {payload[0]}')
            base = [r for r in requires if 'extra ==' not in r]
            if base != plugins.meta_requirements(version):
                problems.append(f'{wheel.name}: Requires-Dist differs from the core and both vendors at {version}')
            # Extras only forward to the core: `mojolearn[x]` == `mojolearn-core[x]` at this version.
            extras = sorted(metadata.get_all('Provides-Extra', []))
            forwarded = sorted(r for r in requires if 'extra ==' in r)
            if (set(extras) - {'verify', 'numpy', 'torch', 'max', 'anndata', 'medimage'}
                    or forwarded != sorted(f'{plugins.CORE_DISTRIBUTION}[{x}]=={version}; extra == "{x}"' for x in extras)):
                problems.append(f'{wheel.name}: meta extras must each forward exactly to {plugins.CORE_DISTRIBUTION}[extra]=={version}')
            marker_name, expected = plugins.PLUGIN_MARKER, plugins.meta_marker(version)
        elif name in packages:
            package = packages[name]
            profile = package['profile']
            row['role'] = profile
            if not wheel.name.startswith(f"{package['wheel_name']}-{version}-"):
                problems.append(f'{wheel.name}: filename differs from package metadata')
            if requires != plugins.package_requirements(profile, version):
                problems.append(f'{wheel.name}: Requires-Dist differs from exact package dependencies')
            if metadata.get_all('Provides-Extra', []):
                problems.append(f'{wheel.name}: GPU package must not declare extras')
            marker_name = plugins.PLUGIN_MARKER
            try:
                actual_marker = json.loads(read[dist + '/' + marker_name])
                bundle = actual_marker.get('bundled_ptx')
            except (KeyError, ValueError, AttributeError):
                bundle = None
            if package.get('ptx') and package.get('ptx_shipped', True):
                # THE PTX SLOT (Andrew 2026-10-10: PTX is a normal target; no flag),
                # in the NVIDIA wheel itself since 2026-11-05: its manifest bound by
                # the vendor marker and its bytes by the release inventory.
                try:
                    if bundle is None:
                        raise ValueError('the vendor marker binds no PTX set')
                    prefix = plugins.BUNDLED_PTX_ROOT + '/'
                    manifest_member = prefix + plugins.BASELINE_MANIFEST
                    plugins.validate_bundle_descriptor(bundle)
                    with zipfile.ZipFile(wheel) as archive:
                        files = {m[len(prefix):]: hashlib.sha256(archive.read(m)).hexdigest()
                                 for m in payload if m.startswith(prefix) and m.endswith('.so')}
                        manifest_bytes = archive.read(manifest_member)
                        # the merged-file indexes (bindings/merged_build.sh) are bound too
                        indexes = {m[len(prefix):]: hashlib.sha256(archive.read(m)).hexdigest()
                                   for m in payload if m.startswith(prefix)
                                   and m.rsplit('/', 1)[-1] == plugins.MERGED_INDEX}
                        plugins.validate_bundled_ptx(bundle, manifest_bytes, files, indexes)
                        ptx_source = json.loads(manifest_bytes)['source_commit']
                        inventory_member = dist + '/LINUX_PAYLOAD.json'
                        if inventory_member in archive.namelist():
                            inventory = json.loads(archive.read(inventory_member))
                            if inventory.get('source_commit') != ptx_source:
                                raise ValueError('the PTX set and the release inventory name different commits')
                            for name, digest in files.items():
                                if inventory.get('extensions', {}).get(prefix + name) != digest:
                                    raise ValueError('PTX set bytes differ from the release inventory')
                    # the set's .so files, its merged indexes and its manifest; nothing else
                    allowed = {prefix + name for name in files} | {prefix + name for name in indexes} | {manifest_member}
                    if {m for m in payload if m.startswith(prefix)} != allowed:
                        raise ValueError('undeclared PTX set files')
                    row['ptx'] = dict(bundle, source_commit=ptx_source, arch=plugins.PTX_ARCH)
                except (ValueError, KeyError, TypeError) as exc:
                    problems.append(f'{wheel.name}: invalid PTX slot: {exc}')
            elif package.get('ptx'):
                if bundle is not None:
                    try:
                        plugins.validate_bundle_descriptor(bundle)
                    except ValueError as exc:
                        problems.append(f'{wheel.name}: invalid PTX slot digest: {exc}')
            elif bundle is not None:
                problems.append(f'{wheel.name}: only the NVIDIA wheel carries a PTX slot')
            arches = []
            stray = []
            for member in payload:
                try:
                    valid = plugins.owns_member(profile, member) and member == plugins.installed_member(member)
                except ValueError:
                    valid = False
                if not valid:
                    stray.append(member)
            if stray:
                problems.append(f'{wheel.name}: members outside its architecture payload: {stray[0]}')
            if not row['binaries'] or any(m.endswith('.py') for m in payload):
                problems.append(f'{wheel.name}: payload must contain binaries and no Python')
            arches = sorted({m.split('/')[2] for m in payload if m.endswith('.so')
                             and m.split('/')[1] == package['directory']})
            if not plugins.valid_arches(profile, arches):
                problems.append(f'{wheel.name}: GPU wheel must contain one set per registered architecture slot')
            row['arches'] = arches
            try:
                expected = plugins.package_marker(profile, version, arches, bundled_ptx=bundle)
            except ValueError as exc:
                problems.append(f'{wheel.name}: invalid vendor marker ownership: {exc}')
                expected = None
        else:
            problems.append(f'{wheel.name}: unknown distribution {name!r}')
            rows.append(row)
            continue
        try:
            marker = json.loads(read[dist + '/' + marker_name])
        except (KeyError, ValueError):
            marker = None
        if marker != expected:
            problems.append(f'{wheel.name}: {marker_name} is missing or disagrees with package ownership')
        rows.append(row)
    if len(versions) > 1:
        problems.append(f'the split wheels carry different versions: {sorted(versions)}')
    if len(tagsets) > 1:
        problems.append(f'the split wheels carry different tags: {sorted(tagsets)}')
    # mojolearn-nvidia-ptx (0.8.39 to 0.8.65) is no longer a release project: the
    # NVIDIA wheel carries its PTX set (2026-11-05). A staged one is refused.
    for row in rows:
        if row.get('distribution') == plugins.LEGACY_PTX_DISTRIBUTION:
            problems.append(f"{row['wheel']}: {plugins.LEGACY_PTX_DISTRIBUTION} is no longer released; "
                            'the PTX set ships in mojolearn-nvidia')
    report = dict(scope='Split wheel ownership, dependencies, size and metadata; no numerical qualification.',
                  wheels=rows, problems=problems)
    if allow_over_limit:
        # a measurement build's record of the wheels it packed over their PyPI limit ([] when none)
        report['over_limit'] = over_limit
    return report


#: The JSON API root of each index a release publishes to.
INDEX_JSON = {'pypi': 'https://pypi.org/pypi', 'testpypi': 'https://test.pypi.org/pypi'}


def _index_files(index, project, version, timeout=20):
    """The file names `index` serves for project==version ([] when none)."""
    import urllib.request
    url = f'{INDEX_JSON[index]}/{project}/{version}/json'
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return [f.get('filename', '') for f in json.load(response).get('urls', [])]
    except Exception:
        return []


def plugins_on_index(wheels, index, files=None, attempts=6, sleep=None):
    """DEPENDENCIES PUBLISH FIRST (2026-10-20). mojolearn-core requires no
    vendor; each vendor requires mojolearn-core; the Linux `mojolearn` wheel requires the core and both vendors.
    For each such wheel among `wheels`, every one of its mojolearn
    requirements at its version must already be on `index` ('pypi' or
    'testpypi'), so the index never serves an unresolvable requirement.
    Returns the problems; empty is the pass.
    `files(index, project, version)` stands in for the index in tests; the
    lookup is retried `attempts` times, the index may still be propagating an
    upload made minutes earlier."""
    from verify_linux_surface_qualification import load_gpu_plugins
    plugins = load_gpu_plugins()
    files = files or _index_files
    if sleep is None:
        import time
        sleep = time.sleep
    problems = []
    for wheel in map(Path, wheels):
        facts = _wheel_facts(wheel)
        if facts is None:
            continue
        dist, metadata, _, _, read = facts
        name = metadata.get('Name', '')
        version = metadata.get('Version', '')
        packages = {r['distribution']: r for r in plugins.distribution_rows()}
        if name == plugins.CORE_DISTRIBUTION and dist + '/' + plugins.CORE_MARKER in read:
            required = plugins.core_requirements(version)
        elif name == plugins.META_DISTRIBUTION and dist + '/' + plugins.PLUGIN_MARKER in read:
            required = plugins.meta_requirements(version)
        elif name in packages:
            required = plugins.package_requirements(packages[name]['profile'], version)
        else:
            continue
        wheel_names = {r['distribution']: r['wheel_name'] for r in packages.values()}
        wheel_names[plugins.CORE_DISTRIBUTION] = plugins.CORE_WHEEL_NAME
        for requirement in required:
            dependency = requirement.split('==', 1)[0]
            row = dict(distribution=dependency, wheel_name=wheel_names[dependency])
            prefix = f'{row["wheel_name"]}-{version}-'
            for attempt in range(attempts):
                if any(n.startswith(prefix) and n.endswith('.whl') for n in files(index, row['distribution'], version)):
                    break
                if attempt + 1 < attempts:
                    sleep(30)
            else:
                problems.append(f'{wheel.name}: {row["distribution"]}=={version} is not on {index}; the package '
                                f'requires it and publishes only after its dependencies')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheels', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--source-root', type=Path,
                        help='frozen package sources to audit instead of the tooling checkout')
    parser.add_argument('--require-complete', action='store_true',
                        help='fail for missing public exports or missing/stale source Python or reference payload')
    parser.add_argument('--split', action='store_true',
                        help='the wheels are split Linux core, vendor bundles, or experimental payloads: '
                             'run split_audit over all and the API audit over the core alone')
    parser.add_argument('--plugins-on-index', choices=sorted(INDEX_JSON),
                        help="require each wheel's exact mojolearn dependencies on the selected index")
    args = parser.parse_args()
    if args.plugins_on_index:
        problems = plugins_on_index(args.wheels, args.plugins_on_index)
        for problem in problems:
            print('::error::' + problem)
        if not problems:
            print(f'the mojolearn dependencies of every wheel are available on {args.plugins_on_index}')
        return int(bool(problems))
    if args.split:
        split = split_audit(args.wheels)
        cores = [Path(row['path']) for row in split['wheels'] if row.get('role') == 'core-linux']
        report = audit(cores, source_root=args.source_root) if cores else dict(wheels=[])
        report['split'] = split
        result = json.dumps(report, indent=2) + '\n'
        if args.output:
            args.output.write_text(result)
        else:
            print(result, end='')
        return int(bool(split['problems']) or (args.require_complete and any(
            not row['source_payload_complete'] for row in report['wheels'])))
    report = audit(args.wheels, source_root=args.source_root)
    result = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end='')
    return int(args.require_complete and any(not row['source_payload_complete']
                                            for row in report['wheels']))


if __name__ == '__main__':
    raise SystemExit(main())
