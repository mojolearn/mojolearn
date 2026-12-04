#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""typed-core-L5 (2026-12-04): B1 codemod. A `var <v> = native_loaded_module("builtins")` whose every use is
`<v>.int/float/bool/str/list` (or a `<v>.type(...)` call) becomes `builtin_types()` reads (bindings/py_scalars.mojo);
inline `native_loaded_module("builtins").<int|float|bool|str|list>` call arguments likewise.

    python3 tools/ops/typed_core_b1_builtins.py PATHS_FILE            survey (OK / SKIP / INL per site)
    python3 tools/ops/typed_core_b1_builtins.py PATHS_FILE --apply    rewrite the OK and INL sites

Serial by nature: a few dozen small files, milliseconds; no worker pool is worth its start-up."""
# typed-core-L5 B1 codemod survey/apply: builtins module reads whose every use is int/float/bool/str/list.
import re, sys
APPLY = '--apply' in sys.argv
OK = {'int','float','bool','str','list'}
paths=[l.strip() for l in open(sys.argv[1])]
total=conv=0
needs_type=set()
for p in paths:
    s=open(p).read()
    lines=s.split('\n')
    # split into top-level defs
    starts=[i for i,l in enumerate(lines) if re.match(r'(def|struct|@|comptime|from|#|\S)',l) and not l.startswith(' ')]
    starts.append(len(lines))
    changed=False
    for a,bnd in zip(starts,starts[1:]):
        block=lines[a:bnd]
        txt='\n'.join(block)
        for m in re.finditer(r'var (\w+) = native_loaded_module\("builtins"\)\s*$', txt, re.M):
            v=m.group(1); total+=1
            uses=re.findall(r'(?<![\w.])'+v+r'\b(\.\w+)?', txt)
            attrs=[u for u in uses]
            # first use is the declaration itself (no attr)
            bare=[u for u in attrs if u=='']
            names={u[1:] for u in attrs if u}
            typecalls=len(re.findall(r'(?<![\w.])'+v+r'\.type\(', txt))
            typeuses=len(re.findall(r'(?<![\w.])'+v+r'\.type\b', txt))
            names2=set(names)
            if 'type' in names2 and typecalls==typeuses:
                names2.discard('type')
            if len(bare)==1 and names and names2<=OK and (names2 or 'type' in names):
                conv+=1
                print('OK  ',p,a+1,v,sorted(names))
                if APPLY:
                    new=txt.replace(m.group(0),'var '+v+' = builtin_types()',1) if names2 else re.sub(r'\n[ \t]*'+re.escape(m.group(0))+r'(?=\n)','',txt,count=1)
                    if 'type' in names:
                        new=re.sub(r'(?<![\w.])'+v+r'\.type\(', 'py_type(', new); needs_type.add(p)
                    names=names2
                    for n in names:
                        new=re.sub(r'(?<![\w.])'+v+r'\.'+n+r'\b', v+'[].t_'+n, new)
                    lines[a:bnd]=new.split('\n')
                    txt=new
                    changed=True
            else:
                print('SKIP',p,a+1,v,sorted(names),'bare',len(bare))
        # inline forms
    s2='\n'.join(lines)
    for n in OK:
        k=s2.count('native_loaded_module("builtins").'+n+')')+s2.count('native_loaded_module("builtins").'+n+',')
        if k:
            total+=k; conv+=k
            print('INL ',p,n,k)
            if APPLY:
                s2=re.sub(r'native_loaded_module\("builtins"\)\.'+n+r'\b(?=[,)])','builtin_types()[].t_'+n,s2); changed=True
    if APPLY and p in needs_type and not re.search(r'^from bindings\.py_balanced import[^\n]*\bpy_type\b',s2,re.M) and not re.search(r'^from bindings\.py_balanced import \((?:[^)]*)\bpy_type\b',s2,re.M):
        m=re.search(r'^from [^\n]*\n',s2,re.M); s2=s2[:m.end()]+'from bindings.py_balanced import py_type\n'+s2[m.end():]
    if APPLY and changed and s2!=s and 'builtin_types()' in s2:
        if 'from bindings.py_scalars import' not in s2:
            # add import after the native_loaded_module import line or first from-import
            m=re.search(r'^from bindings\.native_loaded_module_door import [^\n]*\n',s2,re.M)
            if m:
                s2=s2[:m.end()]+'from bindings.py_scalars import builtin_types\n'+s2[m.end():]
            else:
                m=re.search(r'^from [^\n]*\n',s2,re.M); s2=s2[:m.end()]+'from bindings.py_scalars import builtin_types\n'+s2[m.end():]
        elif 'builtin_types' not in s2.split('from bindings.py_scalars import',1)[1].split('\n',1)[0]:
            print('NEEDS-IMPORT-EDIT',p)
    if APPLY and changed and s2!=s:
        open(p,'w').write(s2)
print('total',total,'convertible',conv)
