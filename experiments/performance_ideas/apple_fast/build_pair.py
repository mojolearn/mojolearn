#!/usr/bin/env python3
"""Frozen Apple compilation of one attested FAST card's two arms.

Run under the existing lq Apple build queue. Never launches kernels or imports the adapter. Each arm is ONE core
library, the Metal column in the fast mode, built by tools/ops/capi_arms.sh (which calls tools/ops/capi_build.sh
with the arm's -D defines) into <output>/<arm>/ (tools/capi_ab_arm.py) through the compile slot. The manifest attests exact source, mode, defines
and library hashes.

Rewritten 2026-12-08 (lane old-python-core r3 E) over the core C library: the old text built the card's old
Python binding per arm with bindings/build_<binding>.sh, plus prerequisite bindings and an identical-mode
"input transport" core binding copied into each arm's package. One core library holds every family and the
adapter owns input transport, so the prerequisites and the transport helper have no counterpart; the card's
`binding` names the family it exercises, for provenance only. capi_arms.sh's parallel plan holds: on macOS the
two arms build one at a time (one compile holds the machine's memory); compile_campaign.py spreads many cards'
arms over separate worktrees.
"""
import argparse
import json
from pathlib import Path
import subprocess
from support import ROOT, LIBRARY_MODE, LIBRARY_TARGET, card as load_card, source_path
import capi_ab_arm


def flags(defines):
    return ' '.join('-D ' + token for token in defines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--idea',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',default='default');p.add_argument('--source-sha',required=True);a=p.parse_args()
    chip=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True)
    if 'Apple M3 Ultra' not in chip and 'Apple M2 Pro' not in chip:
        raise RuntimeError('build on existing Apple M3 Ultra queue (M2 permitted only while retained)')
    subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=ROOT,check=True)
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if source!=a.source_sha:raise RuntimeError('source drift: expected '+a.source_sha+' got '+source)
    card=load_card(a.idea)
    if card['status'].startswith('blocked_'):raise RuntimeError(card['blocker'])
    a.output.mkdir(parents=True,exist_ok=False)
    binding=card.get('variant_bindings',{}).get(a.variant,card['binding']);candidate=card.get('variants',{}).get(a.variant,card['candidate_defines'])
    if not capi_ab_arm.SLOT.is_file():raise RuntimeError('existing Apple compile-slot script missing: '+str(capi_ab_arm.SLOT))
    name=capi_ab_arm.library_name(LIBRARY_TARGET,LIBRARY_MODE)
    hashes={};libraries={}
    baseline=card.get('variant_baseline_defines',{}).get(a.variant,card['baseline_defines'])
    builds=capi_ab_arm.build_arms({'A':baseline,'B':candidate},a.output,a.output/'arms.build.log',
                                  target=LIBRARY_TARGET,mode=LIBRARY_MODE)
    for arm,item in builds.items():
        if item['status']!='built':raise RuntimeError('build '+arm+' failed rc='+str(item['arm_rc'])+' log='+item['build_log'])
        hashes[arm]=item['sha256'];libraries[arm]=str(Path(item['path']).relative_to(a.output))
    native_checks={}
    for check in card.get('variant_native_checks',{}).get(a.variant,card.get('native_checks',[])):
        destination=a.output/check['name']
        # the C library's own column flags with the candidate's defines (capi_build.sh --print-flags)
        command=['pixi','run','mojo','build','-j','1',*capi_ab_arm.column_flags(candidate,target=LIBRARY_TARGET,mode=LIBRARY_MODE),'-I','.','-I','src']
        command.extend([source_path(check['source']),'-o',str(destination)])
        with destination.with_suffix('.build.log').open('x') as stream:
            rc=subprocess.run(['bash',str(capi_ab_arm.SLOT)]+command,cwd=ROOT,env=capi_ab_arm.build_env(LIBRARY_MODE),stdout=stream,stderr=subprocess.STDOUT).returncode
        if rc or not destination.is_file():raise RuntimeError('native prerequisite build failed rc='+str(rc)+' log='+str(destination.with_suffix('.build.log')))
        native_checks[check['name']]=dict(source_sha=source,numeric_mode=LIBRARY_MODE,vendor='apple',defines=candidate,
            sha256=capi_ab_arm.sha256(destination),source=check['source'])
    manifest=dict(source_sha=source,binding=binding,library=name,numeric_mode=LIBRARY_MODE,vendor='apple',
        defines_A=flags(baseline),defines_B=flags(candidate),hashes=hashes,libraries=libraries,builds=builds,
        native_checks=native_checks,target_column=LIBRARY_TARGET,builder=chip.strip(),status='OK')
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('APPLE_FAST_BUILD status=OK source='+source+' library='+name+' artifacts='+str(a.output))
if __name__=='__main__':main()
