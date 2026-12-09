#!/usr/bin/env python3
"""Plan/compile every independent Apple FAST card arm; never execute GPU code.

The existing M3 Ultra queue is the supported build host. Four pristine source
worktrees install the exact locked SDK independently and share only the normal
package cache/compiler semaphore; each worker builds sequentially. Jobs deduplicate exact
(tier, defines), retain all caller consumers, and attest frozen source
and artifact hashes. Compilation is not numerical/performance qualification.

Rewritten 2026-12-08 (lane old-python-core r3 E) over the core C library: a job is ONE core library, the
Metal column in the given mode with the arm's -D defines, built by tools/ops/capi_arms.sh into <job>/lib
(tools/capi_ab_arm.py; it calls tools/ops/capi_build.sh), or one native check program compiled with that library's column flags. The old jobs
built one old Python binding per card family plus prerequisite bindings and an identical "input transport" core
binding; one library holds every family and the adapter owns transport, so those jobs and the binding in the
dedup key are gone (two cards with the same defines now share one library).
"""
import argparse
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from support import ROOT, LIBRARY_MODE, LIBRARY_TARGET, card as load_card, source_path
import capi_ab_arm


def matrix():
    jobs={};variants=[]
    def add(mode, defines, consumer, source=None, name=None):
        defines=tuple(sorted(defines))
        key=(mode,defines,source)
        if key not in jobs:
            jobs[key]=dict(id=f'job{len(jobs)+1:03d}',library=capi_ab_arm.library_name(LIBRARY_TARGET,mode),
                numeric_mode=mode,defines=list(defines),source=source,native_check=name,consumers=[])
        jobs[key]['consumers'].append(consumer)
        return jobs[key]['id']
    for n in range(1,21):
        idea=f'F{n:02d}';card=load_card(idea)
        for variant in sorted({'default'}|card.get('variants',{}).keys()):
            consumer=f'{idea}/{variant}';binding=card.get('variant_bindings',{}).get(variant,card['binding'])
            candidate=card.get('variants',{}).get(variant,card['candidate_defines'])
            baseline=card.get('variant_baseline_defines',{}).get(variant,card['baseline_defines'])
            arms={arm:add(LIBRARY_MODE,defines,consumer+'/'+arm) for arm,defines in [('A',baseline),('B',candidate)]}
            checks=[]
            for check in card.get('variant_native_checks',{}).get(variant,card.get('native_checks',[])):
                compile_arms=check.get('compile_arms',['A','B'])
                if not compile_arms or set(compile_arms)-{'A','B'}:
                    raise ValueError('invalid native compile arms: '+consumer+'/'+check['name'])
                for arm,defines in [('A',baseline),('B',candidate)]:
                    if arm in compile_arms:
                        checks.append(add(LIBRARY_MODE,defines,consumer+'/native/'+arm,check['source'],check['name']))
            variants.append(dict(idea=idea,variant=variant,binding=binding,arms=arms,native_checks=checks))
    return dict(schema=2,vendor='apple',target_column=LIBRARY_TARGET,status='compiler_pending',qualification='none',
        jobs=list(jobs.values()),variants=variants)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-sha',required=True)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--jobs',type=int,default=4,choices=range(1,5),help='Independent source/SDK workers, maximum existing semaphore capacity')
    parser.add_argument('--worker-root',type=Path,help='Pristine worktrees on retained M3 internal build volume')
    parser.add_argument('--job',action='append',help='Execute selected job IDs; full plan remains exhaustive')
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.worker_root:args.worker_root=args.worker_root.resolve()
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if source!=args.source_sha:raise RuntimeError('frozen source SHA mismatch')
    if subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=ROOT).returncode:raise RuntimeError('tracked source is dirty')
    plan=matrix();plan['source_sha']=source
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    selected=[job for job in plan['jobs'] if not args.job or job['id'] in args.job]
    if args.job and set(args.job)-{job['id'] for job in plan['jobs']}:raise RuntimeError('unknown job IDs')
    if not args.execute:
        print(f'APPLE_FAST_COMPILE_PLAN variants={len(plan["variants"])} jobs={len(plan["jobs"])} source={source} evidence={args.output}')
        return
    chip=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    if 'Apple M3 Ultra' not in chip:raise RuntimeError('compile campaign requires existing M3 Ultra queue')
    if not capi_ab_arm.SLOT.is_file():raise RuntimeError('existing compiler semaphore missing')
    workers=args.worker_root or (args.output/'workers')
    workers.mkdir(parents=True,exist_ok=False)
    worker_count=min(args.jobs,len(selected))
    locations=[]
    for number in range(worker_count):
        worker=workers/f'worker{number+1}'
        with (args.output/f'worker{number+1}-setup.log').open('x') as stream:
            added=subprocess.run(['git','worktree','add','--detach',str(worker),source],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            if added.returncode:raise RuntimeError('isolated source setup failed: '+str(stream.name))
            installed=subprocess.run(['pixi','install','--locked','-e','default'],cwd=worker,stdout=stream,stderr=subprocess.STDOUT)
            if installed.returncode:raise RuntimeError('locked SDK install failed: '+str(stream.name))
        locations.append(worker)
    results=[]
    lock=threading.Lock()
    def compile_job(worker,job,first):
        directory=args.output/job['id'];directory.mkdir()
        slot=worker/'tools/compile_slot.sh'
        log=directory/'build.log'
        if job['source']:
            binary=directory/'native-check'
            command=['pixi','run','mojo','build','-j','1',
                     *capi_ab_arm.column_flags(job['defines'],target=LIBRARY_TARGET,mode=job['numeric_mode'],cwd=worker),
                     '-I','.','-I','src',source_path(job['source'],worker),'-o',str(binary)]
            with log.open('x') as stream:
                rc=subprocess.run(['bash',str(slot)]+command,cwd=worker,env=capi_ab_arm.build_env(job['numeric_mode']),
                                  stdout=stream,stderr=subprocess.STDOUT).returncode
            artifact=binary if rc==0 and binary.is_file() else None
            argv=command
        else:
            # the worker's first library build writes its tree's generated sources; later ones reuse them
            item=capi_ab_arm.build_arms({'lib':job['defines']},directory,log,target=LIBRARY_TARGET,mode=job['numeric_mode'],
                                        cwd=worker,generate=first,slot=slot)['lib']
            rc=item['exit_code'];artifact=Path(item['path']) if item['path'] else None;argv=item['argv']
        digest=capi_ab_arm.sha256(artifact) if artifact else None
        result=dict(**job,source_sha=source,vendor='apple',builder=chip,exit_code=rc,argv=argv,
            status='compile_pass' if rc==0 and artifact else 'compile_failed',log=str(log),
            artifact=str(artifact) if artifact else None,sha256=digest,device_quality='pending',performance='pending')
        return result
    def run_worker(number):
        worker=locations[number]
        first=True
        for job in selected[number::worker_count]:
            try:
                result=compile_job(worker,job,first)
                if not job['source'] and result['status']=='compile_pass':first=False
            except Exception as error:
                result=dict(**job,source_sha=source,vendor='apple',builder=chip,status='compile_failed',exit_code=None,
                    error=repr(error),device_quality='pending',performance='pending')
            with lock:
                results.append(result)
                (args.output/job['id']/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
                (args.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(f'APPLE_FAST_COMPILE job={job["id"]} status={result["status"]} rc={result["exit_code"]} evidence={args.output/job["id"]}',flush=True)
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures=[pool.submit(run_worker,number) for number in range(worker_count)]
        for future in as_completed(futures):future.result()
    failed=sum(result['status']!='compile_pass' for result in results)
    summary=dict(source_sha=source,total_jobs=len(plan['jobs']),selected_jobs=len(selected),compiled=len(results),failed=failed,
        complete_matrix=len(results)==len(plan['jobs']),device_quality='pending',performance='pending')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    raise SystemExit(1 if failed else 0)

if __name__=='__main__':main()
