"""Light source check: every `from <repo module> import a, b` in a .mojo file names something that module
defines (def/struct/trait/comptime/var/alias at top level) or itself imports. Reads source only.
The imports checked are those at ANY indentation (tools/bincache.py parse_imports), so one inside a function is
checked like one at module level; what a module passes on is read from its module-level lines only.
Usage: python3 check_imports_defined.py <repo root> [only-files-changed-since <sha>]"""
import os, re, sys, subprocess
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bincache  # noqa: E402  (tools/: parse_imports, the one reader of imports)
root = sys.argv[1]; os.chdir(root)
# the Mojo import root (2026-12-09, the move under src/): a module resolves under src/ first, then at the repository
# root (experiments/ and tests/ import their own trees); a file under src/ is printed import-root-relative, as the base
# file lists it
SRC = 'src'
def shown(f):
    return f[len(SRC) + 1:] if f.startswith(SRC + '/') else f
since = sys.argv[2] if len(sys.argv) > 2 else None
files = subprocess.run(['git', 'ls-files', '*.mojo'], capture_output=True, text=True).stdout.split()
changed = set(subprocess.run(['git', 'diff', '--name-only', since, 'HEAD'], capture_output=True, text=True).stdout.split()) if since else None
defs = {}
DEF = re.compile(r'^(?:@\S+\s+)*(?:def|fn|struct|trait|comptime|var|alias|let)\s+([A-Za-z_][A-Za-z0-9_]*)', re.M)
IMP = re.compile(r'^from\s+([\w\.]+)\s+import\s+(\([^)]*\)|[^\n]+)', re.M)
def names_of(text):
    s = set(DEF.findall(text))
    for mod, body in IMP.findall(text):
        for part in body.strip('()').replace('\n', ' ').split(','):
            part = part.split('#')[0].strip()
            if not part: continue
            toks = part.split()
            s.add(toks[-1]);
    return s
def load(mod):
    if mod in defs: return defs[mod]
    p = mod.replace('.', '/') + '.mojo'
    pk = mod.replace('.', '/') + '/__init__.mojo'
    for q in (os.path.join(SRC, p), os.path.join(SRC, pk), p, pk):
        if os.path.exists(q):
            defs[mod] = names_of(open(q, errors='replace').read()); return defs[mod]
    defs[mod] = None; return None
bad = 0
for f in files:
    if changed is not None and f not in changed: continue
    text = open(f, errors='replace').read()
    for mod, names in bincache.parse_imports(text):
        if mod.startswith('std') or mod.startswith('.'): continue
        d = load(mod)
        if d is None:
            top = mod.split('.')[0]
            if os.path.isdir(os.path.join(SRC, top)) or os.path.isdir(top): print(f'{shown(f)}: module not found: {mod}'); bad += 1
            continue
        for name in names:
            if name == '*': continue
            # `from pkg import mod` names a module of the package
            if name not in d and load(f'{mod}.{name}') is None: print(f'{shown(f)}: {mod} has no {name}'); bad += 1
print(f'check_imports_defined: {bad} unresolved')
sys.exit(1 if bad else 0)
