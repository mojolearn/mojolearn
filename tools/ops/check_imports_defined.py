"""Light source check: every `from <repo module> import a, b` in a .mojo file names something that module
defines (def/struct/trait/comptime/var/alias at top level) or itself imports. Reads source only.
The imports checked are those at ANY indentation (tools/bincache.py parse_imports), so one inside a function is
checked like one at module level; what a module passes on is read from its module-level lines only.

A module a build WRITES before it compiles (never committed: tools/generated_sources.py GENERATED and BUILD_WRITTEN,
and the split stage's per-unit hooks core.split_hooks_<unit>, tools/ops/capi_split.py STAGE_GENERATED) is resolved
from its GENERATOR, never from a file on disk and never by a skip (lane w406-merge-checks, 2026-12-16; before it the
check reported every import of the split build's modules as "module not found" and a base list carried them, so an
import of a name no generator writes passed unseen). What each generator writes (`generated_names`):
  * the split build's core.split_unit_names, core.split_unit_map_families, core.split_unit_map_tables and
    core.split_hooks_<unit>: the texts capi_split.py writes (gen_names, gen_families, gen_tables, hook_forms) from the
    unit map tools/ops/capi_units.json; a hooks module of a unit the map does not list is not written;
  * the Unicode and archive tables: the `comptime NAME =` lines the generator's own text spells (their names are fixed,
    only their values come from data);
  * formats.framework_tables_data: tools/ops/embed_framework_tables.py `render` of the checked tree.
A generated module whose generator is not known here, or whose generator fails, is reported (one line per import).
Second, every LINKED check's import closure resolves in the linked checks' include root (`linked_closures`, below).
Usage: python3 check_imports_defined.py <repo root> [only-files-changed-since <sha>]"""
import os, re, sys, subprocess
TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(TOOLS)
sys.path.append(os.path.join(TOOLS, 'ops'))
import bincache  # noqa: E402  (tools/: parse_imports, the one reader of imports)
import generated_sources as gs  # noqa: E402  (tools/: the modules a build writes)

# the Mojo import root (2026-12-09, the move under src/): a module resolves under src/ first, then at the repository
# root (experiments/ and tests/ import their own trees); a file under src/ is printed import-root-relative
SRC = 'src'
HOOKS_PREFIX = 'core.split_hooks_'
#: generated tables whose names are fixed in the generator's text: module -> generator (repository-relative)
STATIC_GENERATORS = dict({mod: gs.GENERATED[rel][0] for mod, rel in gs.GENERATED_MODULES.items()},
                         **{'core.unicode_printable_generated': 'tools/tokenizer/gen_unicode_printable.py',
                            'tokenizer.impl.unicode_steps_generated': 'tools/tokenizer/gen_unicode_steps.py'})
#: the split build's three map modules (capi_split.py SPLIT_NAMES, SPLIT_FAMILIES, SPLIT_TABLES)
SPLIT_MODULES = ('core.split_unit_names', 'core.split_unit_map_families', 'core.split_unit_map_tables')
FRAMEWORK_TABLES = 'formats.framework_tables_data'
#: a `comptime NAME =` the generator writes: inside one of its string literals (a quote right before it); a regex of
#: the generator that READS a pin (`r'^comptime UNICODE_VERSION_PINNED = ...'`) has `^` there and is not a written name
WRITTEN = re.compile(r'''(?<=['"])comptime\s+([A-Za-z_][A-Za-z0-9_]*)\s*=''')

DEF = re.compile(r'^(?:@\S+\s+)*(?:def|fn|struct|trait|comptime|var|alias|let)\s+([A-Za-z_][A-Za-z0-9_]*)', re.M)
IMP = re.compile(r'^from\s+([\w\.]+)\s+import\s+(\([^)]*\)|[^\n]+)', re.M)


def shown(f):
    return f[len(SRC) + 1:] if f.startswith(SRC + '/') else f


def names_of(text):
    s = set(DEF.findall(text))
    for mod, body in IMP.findall(text):
        for part in body.strip('()').replace('\n', ' ').split(','):
            part = part.split('#')[0].strip()
            if not part: continue
            s.add(part.split()[-1])
    return s


def is_generated(mod):
    return mod in STATIC_GENERATORS or mod in gs.BUILD_WRITTEN or mod.startswith(HOOKS_PREFIX)


_split = None


def split_texts(root):
    """{module: text} of every module the split stage writes (capi_split.py `stage`), from the checked tree's unit map
    and member_schema_hooks.mojo (absent: the units' hook modules answer no hook, as `stage` writes them)."""
    global _split
    if _split is None:
        import capi_split  # tools/ops: the generator itself, never a copy of its names
        units_json = os.path.join(root, 'tools', 'ops', 'capi_units.json')
        m = capi_split.load_map(units_json) if os.path.exists(units_json) else capi_split.load_map()
        _split = {SPLIT_MODULES[0]: capi_split.gen_names(m)}
        _split[SPLIT_MODULES[1]] = capi_split.gen_families(m)
        _split[SPLIT_MODULES[2]] = capi_split.gen_tables(m)
        hooks = os.path.join(root, SRC, capi_split.HOOKS)
        _front, units = capi_split.hook_forms(m, open(hooks, errors='replace').read() if os.path.exists(hooks) else '')
        for unit, text in units.items():
            _split[HOOKS_PREFIX + unit] = text
    return _split


def generated_names(mod, root):
    """The names generated module `mod` will define (its generator's output), or raises ValueError saying why none:
    no generator known, the generator does not write this module, or the generator fails."""
    if mod in STATIC_GENERATORS:
        gen = STATIC_GENERATORS[mod]
        try:
            names = set(WRITTEN.findall(open(os.path.join(root, gen), errors='replace').read()))
        except OSError as e:
            raise ValueError('generator %s unreadable (%s)' % (gen, e))
        if not names:
            raise ValueError('generator %s writes no comptime name' % gen)
        return names
    if mod in SPLIT_MODULES or mod.startswith(HOOKS_PREFIX):
        try:
            texts = split_texts(root)
        except (Exception, SystemExit) as e:  # the generator's own refusal (SystemExit) included
            raise ValueError('generator tools/ops/capi_split.py fails: %s' % e)
        if mod not in texts:
            raise ValueError('tools/ops/capi_split.py writes no %s (no unit %r in tools/ops/capi_units.json)'
                             % (mod, mod[len(HOOKS_PREFIX):]))
        return names_of(texts[mod])
    if mod == FRAMEWORK_TABLES:
        try:
            import embed_framework_tables  # tools/ops
            from pathlib import Path
            return names_of(embed_framework_tables.render(Path(root)))
        except (Exception, SystemExit) as e:
            raise ValueError('generator tools/ops/embed_framework_tables.py fails: %s' % e)
    raise ValueError('a module the build writes (tools/generated_sources.py) with no generator known to '
                     'tools/ops/check_imports_defined.py')


def main(argv):
    root = os.path.abspath(argv[1])
    os.chdir(root)
    since = argv[2] if len(argv) > 2 else None
    files = subprocess.run(['git', 'ls-files', '*.mojo'], capture_output=True, text=True).stdout.split()
    changed = set(subprocess.run(['git', 'diff', '--name-only', since, 'HEAD'], capture_output=True,
                                 text=True).stdout.split()) if since else None
    defs = {}

    def load(mod):
        """(names, why): the names module `mod` defines; None and the reason when it cannot be read."""
        if mod in defs: return defs[mod]
        if is_generated(mod):
            try:
                defs[mod] = (generated_names(mod, root), None)
            except ValueError as e:
                defs[mod] = (None, str(e))
            return defs[mod]
        p = mod.replace('.', '/') + '.mojo'
        pk = mod.replace('.', '/') + '/__init__.mojo'
        for q in (os.path.join(SRC, p), os.path.join(SRC, pk), p, pk):
            if os.path.exists(q):
                defs[mod] = (names_of(open(q, errors='replace').read()), None); return defs[mod]
        defs[mod] = (None, None); return defs[mod]

    bad = 0
    for f in files:
        if changed is not None and f not in changed: continue
        text = open(f, errors='replace').read()
        for mod, names in bincache.parse_imports(text):
            if mod.startswith('std') or mod.startswith('.'): continue
            d, why = load(mod)
            if d is None:
                top = mod.split('.')[0]
                if why is not None:
                    print(f'{shown(f)}: generated module {mod}: {why}'); bad += 1
                elif os.path.isdir(os.path.join(SRC, top)) or os.path.isdir(top):
                    print(f'{shown(f)}: module not found: {mod}'); bad += 1
                continue
            for name in names:
                if name == '*': continue
                # `from pkg import mod` names a module of the package
                if name not in d and load(f'{mod}.{name}')[0] is None:
                    print(f'{shown(f)}: {mod} has no {name}'); bad += 1
    bad += linked_closures(root, files)
    print(f'check_imports_defined: {bad} unresolved')
    return 1 if bad else 0


#: THE LINKED CHECKS' INCLUDE ROOT (tools/ops/native_testsuite.sh link_prepare): a check that imports mojo_api or the
#: package `native` is compiled with only these packages on its path and links the core library. Job cpc1-0011
#: (2026-12-16): tests/native/release_hf_tokenizers.mojo, imported by a linked check, imported core.native_json_value;
#: the compiler said "unable to locate module 'core'" on the box, after the merge. Every module in a linked check's
#: import closure must resolve in that root: checks -> src/checks, mojo_api -> src/mojo_api, native -> tests/native,
#: and of core only the stateless leaves link_prepare lists (TS_LINK_CORE, read from the script: one list).
LINKED = re.compile(r'^[ \t]*(from|import)[ \t]+(mojo_api|native)([.\s]|$)', re.M)  # native_testsuite.sh is_linked
LINK_PACKAGES = {'checks': 'src/checks', 'mojo_api': 'src/mojo_api', 'native': 'tests/native'}
LINK_CORE_LINE = re.compile(r'^[ \t]*TS_LINK_CORE="([^"]*)"', re.M)
#: process state in a module: a module-level var, or a process-lifetime slot (std.ffi _Global, the KGEN global store)
STATE_RE = re.compile(r'^var[ \t]|\b_Global\b|GetGlobalOrCreate', re.M)


def link_core_leaves(root):
    try:
        m = LINK_CORE_LINE.search(open(os.path.join(root, 'tools', 'ops', 'native_testsuite.sh'), errors='replace').read())
    except OSError:
        return set()
    return set(m.group(1).split()) if m else set()


def link_path(mod, leaves):
    """The file module `mod` is in the linked checks' include root, '' when that root has no such module, None when
    `mod` is outside the repository's packages (std and the like: not this check's business)."""
    parts = mod.split('.')
    if parts[0] == 'core':
        return 'src/core/%s.mojo' % parts[1] if len(parts) == 2 and parts[1] in leaves else ''
    if parts[0] == 'capi':
        return ''
    base = LINK_PACKAGES.get(parts[0])
    if base is None:
        # another src package (tokenizer, training, ...) is not on a linked check's path
        return '' if os.path.isdir(os.path.join(SRC, parts[0])) else None
    rest = '/'.join(parts[1:])
    for q in ((base + '/' + rest + '.mojo') if rest else None, base + ('/' + rest if rest else '') + '/__init__.mojo'):
        if q and os.path.exists(q):
            return q
    return ''


def linked_closures(root, files):
    """The count of modules a linked check's import closure reaches that its include root does not hold (one line each,
    with the chain that reaches it)."""
    leaves = link_core_leaves(root)
    seen = {}
    bad = 0
    # A LEAF HOLDS NO PROCESS STATE (audit w425a): a linked program compiles its own copy of every leaf, so a leaf with
    # a module-level var or a process-lifetime slot (std.ffi _Global, KGEN global) would be a second copy of library
    # state beside the library's; each leaf's own imports are walked below with the checks' (only other leaves pass)
    for leaf in sorted(leaves):
        path = 'src/core/%s.mojo' % leaf
        try:
            text = open(path, errors='replace').read()
        except OSError:
            print(f'{path}: a core leaf of the linked checks (TS_LINK_CORE) that does not exist'); bad += 1
            continue
        state = STATE_RE.search(text)
        if state:
            line = text.count('\n', 0, state.start()) + 1
            print(f'{path}:{line}: a core leaf of the linked checks (TS_LINK_CORE) holds process state '
                  f'({state.group(0).strip()}): a linked program would hold a second copy of it'); bad += 1
    for f in files:
        try:
            text = open(f, errors='replace').read()
        except OSError:
            continue
        if not LINKED.search(text):
            continue
        stack = [(f, f)]
        visited = {f}
        while stack:
            path, chain = stack.pop()
            if path not in seen:
                seen[path] = bincache.parse_imports(open(path, errors='replace').read())
            for mod, _names in seen[path]:
                if mod.startswith('std') or mod.startswith('.'):
                    continue
                q = link_path(mod, leaves)
                if q is None:
                    continue
                if q == '':
                    print(f'{shown(f)}: linked check reaches {mod} ({chain}), which its include root does not hold '
                          f'(checks, mojo_api, native and the core leaves {" ".join(sorted(leaves)) or "none"}: '
                          f'tools/ops/native_testsuite.sh link_prepare)')
                    bad += 1
                    continue
                if q not in visited:
                    visited.add(q)
                    stack.append((q, chain + ' -> ' + shown(q)))
    return bad


if __name__ == '__main__':
    sys.exit(main(sys.argv))
