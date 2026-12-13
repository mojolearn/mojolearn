"""Pre-screen (orchestrator, 2026-11-28): textual check of Mojo imports and duplicate top-level names.
Reports (1) `from a.b import x` where a/b.mojo (or a/b/__init__.mojo) exists and defines no top-level `x`,
(2) a package directory shadowing a module file of the same name, (3) a top-level name defined twice in one file.
Run on two trees and diff to see only what a change introduced. Parallel over files."""
import os, re, sys, json
from concurrent.futures import ProcessPoolExecutor
ROOT = sys.argv[1]
DEF = re.compile(r'^(?:@[\w.\[\]() ,="]+\s*\n)*(?:def|struct|trait|comptime|var|alias|let|fn|class)\s+([A-Za-z_]\w*)', re.M)
IMP = re.compile(r'^from\s+([\w.]+)\s+import\s+(\([^)]*\)|[^\n]+)', re.M)
def files():
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if not x.startswith('.') and x not in ('node_modules', 'build', 'dist', 'experiments', 'docs', 'docs-site')]
        for f in fs:
            if f.endswith('.mojo'): yield os.path.relpath(os.path.join(d, f), ROOT)
def names(spec):
    spec = spec.strip().strip('()')
    out = []
    for part in spec.split(','):
        part = part.split('#')[0].strip()
        if not part: continue
        out.append(part.split(' as ')[0].strip())
    return out
def scan(rel):
    try: src = open(os.path.join(ROOT, rel), encoding='utf-8', errors='replace').read()
    except OSError: return rel, [], [], []
    defs = [m.group(1) for m in DEF.finditer(src)]
    # only column-0 definitions count as top level
    top = [m.group(1) for m in re.finditer(r'^(?:def|struct|trait|comptime|var|alias|let|fn|class)\s+([A-Za-z_]\w*)', src, re.M)]
    imps = [(m.group(1), names(m.group(2)), src.count('\n', 0, m.start()) + 1) for m in IMP.finditer(src)]
    reexp = [n.split(' as ')[-1] for _, ns, _ in imps for n in ns]
    dup = sorted({n for n in top if top.count(n) > 1 and re.search(r'^comptime\s+%s\b' % re.escape(n), src, re.M)})
    return rel, top + reexp + [a.strip() for m in IMP.finditer(src) for a in re.findall(r'\bas\s+(\w+)', m.group(2))], imps, dup
if __name__ == '__main__':
    fl = list(files())
    with ProcessPoolExecutor(os.cpu_count()) as ex: res = list(ex.map(scan, fl, chunksize=64))
    defined = {r[0]: set(r[1]) for r in res}
    out = []
    for rel, _, imps, dup in res:
        for n in dup: out.append("DUP %s %s" % (rel, n))
        for mod, ns, line in imps:
            p = mod.replace('.', '/')
            f, pk = p + '.mojo', p + '/__init__.mojo'
            if f in defined and os.path.isdir(os.path.join(ROOT, p)): out.append("SHADOW %s dir and file" % p)
            tgt = pk if pk in defined and os.path.isdir(os.path.join(ROOT, p)) else (f if f in defined else None)
            if tgt is None:
                if mod.split('.')[0] in ('std', 'max', 'python', 'builtin', 'memory', 'sys', 'os', 'math', 'collections', 'gpu', 'layout', 'compile', 'utils', 'testing', 'bit', 'algorithm', 'random', 'time', 'pathlib', 'tempfile', 'buffer', 'hashlib', 'atomic', 'runtime', 'ffi', 'io', 'iter', 'reflection', 'base64', 'stat', 'pwd', 'prelude', 'complex', 'benchmark', 'logger', 'subprocess', 'format', 'kv_cache', 'tensor', 'nn', 'graph', 'driver', 'engine', 'serve', 'mojo'): continue
                if not os.path.isdir(os.path.join(ROOT, p)): out.append("NOMODULE %s:%d %s" % (rel, line, mod))
                continue
            for n in ns:
                if n == '*' or n in defined[tgt]: continue
                # a submodule imported from a package
                if os.path.exists(os.path.join(ROOT, p, n + '.mojo')) or os.path.isdir(os.path.join(ROOT, p, n)): continue
                out.append("MISSING %s:%d %s.%s" % (rel, line, mod, n))
    for l in sorted(set(out)): print(l)
