#!/usr/bin/env python3
"""Pure source catalog adapter for the six-lane integration; imports no estimators."""
from __future__ import annotations
import ast
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apple_fast_cards  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'experiments/six_lane_integration'
QUALIFICATION = dict(timing='unmeasured', quality='not_assessed', identity='not_assessed', acceptance='pending', promoted=False, runtime_reach='unverified')


def read(path):
    # Apple fast card paths resolve through their family table (tools/apple_fast_cards.py).
    return apple_fast_cards.read_json(str(path), ROOT)


def unique(items):
    return list(dict.fromkeys(x for x in items if isinstance(x, str) and x))


def seq(value):
    return value if isinstance(value, list) else [] if value is None else [value]


def metadata_module(name):
    # These adapters contain only source metadata/discovery functions. Never load
    # workload runners here: some import runtime libraries at module scope.
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def config(defines=(), env=None, runtime=None):
    return dict(defines=unique(d if '=' in d else d+'=1' for d in defines), environment=env or {}, runtime=runtime or {})


def config_from(e, arm):
    name = 'candidate' if arm == 'A' else 'baseline'
    nested = e.get(name)
    if isinstance(nested, dict):
        return config(nested.get('compile_defines', []), nested.get('environment', {}), nested.get('runtime', nested.get('runtime_settings', {})))
    return config(e.get(name+'_defines', e.get(arm, [])), e.get(name+'_env', {}), e.get(name+'_settings', {}))


def reference(path, pointer):
    if apple_fast_cards.is_card_path(path, ROOT):
        return dict(path=path, pointer=pointer, table=apple_fast_cards.TABLES[apple_fast_cards.family_of(path, ROOT)],
                    sha256=apple_fast_cards.digest(path, ROOT))
    return dict(path=path, pointer=pointer, sha256=hashlib.sha256((ROOT/path).read_bytes()).hexdigest())


def normalize(lane, source, e, path, *, original=None, workloads=None, bindings=None, callers=None, variants=None):
    ident=original or e['id']; key=lane+'.'+ident
    paths=unique(seq(e.get('implementation_paths'))+seq(e.get('source_paths'))+seq(e.get('production_paths'))+seq(e.get('primary_source_paths'))+seq(e.get('shared_source_paths')))
    calls=unique(seq(callers)+seq(e.get('production_callers'))+seq(e.get('caller_paths')))
    gaps=seq(e.get('source_gaps'))+seq(e.get('remaining_gaps'))+seq(e.get('remaining_work'))+seq(e.get('limitations'))+seq(e.get('remaining_integration_limitations'))+seq(e.get('remaining_source_gaps'))
    variant_rows=variants
    if variant_rows is None:
        variant_rows=[('default', e)]
        v=e.get('variants', {})
        for name, value in (v.items() if isinstance(v,dict) else ((x['name'],x) for x in v)):
            merged={**e,**value}
            for arm in ('baseline','candidate'):
                if isinstance(e.get(arm),dict) and isinstance(value.get(arm),dict): merged[arm]={**e[arm],**value[arm]}
            variant_rows.append((name,merged))
    arms=[]
    descriptive_keys={'caller_workload','api','allocation_query','saved_cols','model_options','baseline_profile_id','candidate_profile_id','contract','state_arrays','state_metadata','after_parameter_update','export','install','metadata','release','numeric_mode'}
    for name,v in variant_rows:
        A=config_from(v,'A'); B=config_from(v,'B')
        declared_runtime=dict(A['runtime'])
        A['runtime']={k:v for k,v in A['runtime'].items() if k not in descriptive_keys and not (k=='operation' and v=='model_default')}
        # B is the frozen shipped incumbent. Lane-authored comparison controls
        # are retained for attribution, never silently treated as the incumbent.
        incumbent=config([],{}, {})
        changed_reference=bool(B['defines'] or B['environment'] or B['runtime'])
        arms.append(dict(id=key+':'+name,name=name,A=A,B=incumbent,authored_B=B,declared_runtime=declared_runtime,
                         reference_policy='frozen incumbent defaults; authored reference retained separately',
                         authored_reference_differs=changed_reference,
                         prerequisites=seq(v.get('dependencies'))+seq(v.get('prerequisites')),
                         conflicts=seq(v.get('mutually_exclusive_with'))+seq(v.get('incompatible_defines'))+seq(v.get('conflicting_defines'))+seq(v.get('excluded_defines'))+seq(v.get('defines_absent_in_both_arms')),
                         source_selectable=v.get('selectable',True),
                         source_gaps=seq(v.get('source_gaps'))+seq(v.get('blocker')),
                         parameters=v.get('parameters',e.get('required_compile_parameters',{})),
                         workloads=workloads if workloads is not None else v.get('required_workload_keys',e.get('workloads',[]))))
    # a card names a Mojo source import-root-relative (gemm/...): it lives under src/ since 2026-12-09 (audit of lane
    # src-no-python; the same rule as tools/performance_ideas.py `inside`)
    paths=unique(p.split(':')[0] for p in paths+calls
                 if apple_fast_cards.exists(p.split(':')[0], ROOT) or (ROOT/'src'/p.split(':')[0]).is_file())
    status=e.get('source_integration',e.get('source_status',e.get('implementation_status',e.get('status','idea'))))
    scope=e.get('implemented_scope',e.get('caller_integration',e.get('source_integration','retained source paths; callable scope must be checked per arm')))
    partial=bool(gaps) or 'partial' in status.lower()
    wiring_claim=bool(calls or e.get('caller_integration') or 'wired' in status or 'integrated' in status or status=='production_source_draft')
    role='incumbent_dependency' if status in ('reused_existing','existing_candidate_unverified') else 'source_rejected' if status=='rejected_source' else 'new_candidate'
    return dict(id=key,lane=lane,source_id=source,original_id=ident,title=e.get('title',ident),campaign_role=role,
                source_record=reference(path,ident),implementation_paths=paths,production_callers=calls,
                bindings=bindings or e.get('required_bindings',[]),affected_workloads=workloads if workloads is not None else e.get('workloads',[]),
                affected_estimators=e.get('estimators',e.get('affected_estimators',e.get('intended_models',[]))),
                prerequisites=seq(e.get('dependencies'))+seq(e.get('prerequisites')),
                conflicts=seq(e.get('mutually_exclusive_with'))+seq(e.get('incompatible_defines')),
                gaps=gaps,implementation=dict(idea=True,programmed='source_present_partial_or_unverified' if paths else 'idea_only',source_files_present=bool(paths),production_wired='source_claim_present' if wiring_claim else 'source_mapping_requires_review',implemented_scope=scope,coverage='partial_or_unverified' if partial else 'source_scope_only',harness_wired='master_planner; execution adapter requires concrete saved recipe',compiled=[],runtime_reach='unverified'),
                source_status=status,
                qualification=dict(QUALIFICATION),mode='fast' if lane.startswith('AF.') else 'identical',
                vendors=['apple'] if lane.startswith('AF.') else ['nvidia','amd','apple','host'],
                new_defaults_enabled=False,arms=arms)


# Apple fast interaction groups and cross-lane proposals; discover() and fast_slice() share them.
FAST_GROUPS=[
            ('AF.T.X.histogram',['AF.T.F01','AF.T.F02','AF.T.F04','AF.T.F05'],'Histogram workspace and scoring pipeline'),
            ('AF.T.X.quantization',['AF.T.G05','AF.T.G06','AF.T.G09','AF.T.G10'],'Quantization and categorical preprocessing'),
            ('AF.T.X.prediction',['AF.T.P02','AF.T.P04','AF.T.P05','AF.T.P06'],'Prediction traversal and link stages'),
            ('AF.T.X.shap',['AF.T.P07','AF.T.P08','AF.T.P09','AF.T.P10'],'SHAP scratch and row/fold work distribution'),
            ('AF.T.X.dart',['AF.T.P11','AF.T.P12'],'DART residual and score-add stages'),
            ('AF.C.X.prep-linear',['AF.C.AFCL-P01','AF.C.AFCL-L01'],'Preparation and Gram shared full linear callers'),
]
COMPLETE_RATIONALE='Stable catalog order chooses one compatible new implementation at each competing seam. Historical reuse and equivalent aliases remain dependencies; every excluded alternative is listed and remains independently selectable. Runtime-specific APIs retain missing-coverage cells. This is a proposal, never a default.'


def fast_cross_interactions(entries):
    return [
        dict(id='AF.X.tree-preparation',members=['AF.C.AFCL-T01','AF.C.AFCL-T02','AF.T.G06','AF.T.G09'],kind='interaction',selection_only=True,rationale='Histogram row/feature grouping shares the quantization and categorical preparation boundary.'),
        dict(id='AF.X.tree-shap',members=['AF.C.AFCL-T11','AF.T.P08','AF.T.P09','AF.T.P10'],kind='interaction',selection_only=True,rationale='Query geometry, contribution scratch budget, and fold scheduling share one SHAP operation.'),
        dict(id='AF.X.complete-proposed',members=[e['id'] for e in entries if e['mode']=='fast'],kind='complete_proposed',selection_only=True,rationale='Complete Apple FAST proposal across all three lanes; explicit alternative exclusions and unchanged benchmark coverage remain visible.'),
    ]


def discover_fast_cards():
    """AF.C, AF.T and AF.N entries and the AF.N interaction cards, from the Apple fast card tables."""
    entries=[]; interactions=[]
    afc='experiments/apple_fast_classical_20261006/'
    afcw=read(afc+'full_workloads.json');afcb=read(afc+'build_bindings.json')['cards']
    for name in ('geometry','linear','preprocessing','trees'):
        p=afc+'lanes/'+name+'.json'
        for e in read(p)['entries']:
            w=next(w for w in afcw['entries'] if w['id']==e['id'])
            entries.append(normalize('AF.C','apple_fast.classical',e,p,workloads=w['recipes'],bindings=afcb[e['id']]['affected_bindings'],callers=e.get('affected_callers',[])))
    aft=metadata_module('apple_fast_tree_integration')
    for name in 'FGNP':
        p='experiments/apple_fast_trees/'+name+'.json'
        for e in read(p)['cards']:
            route=aft.route(e['id'])
            item=normalize('AF.T','apple_fast.trees',e,p,workloads=route['saved_workloads'],bindings=route['candidate_bindings'])
            item['route']=route;entries.append(item)
    afn=metadata_module('apple_fast_neural_ideas')
    for name in ['attention','training','mamba','cnn_embedding','interactions']:
        p='experiments/apple_fast_neural_20261006/'+name+'.json'
        for e in read(p)['cards']:
            vs=[(v['name'],{**e,**v}) for v in e['variants']]
            routes=[]
            for name2,v in vs: routes+=afn.target_routes(e['id'],name2,v.get('candidate_defines',[]))
            item=normalize('AF.N','apple_fast.neural',e,p,variants=vs,bindings=unique([r['binding'] for r in routes]),workloads=routes)
            item['implementation']['production_wired']='authored_call_site_map';item['implementation']['implemented_scope']=routes
            item['production_route_source']='tools/apple_fast_neural_ideas.py:target_routes'
            if name=='interactions':item['kind']='interaction';interactions.append(item)
            else:entries.append(item)
    return entries,interactions


def discover():
    entries=[]; interactions=[]; aliases=[]
    ci='experiments/classical_identical_ideas/'
    ledger={e['id']:e for e in read(ci+'implementation_ledger.json')['entries']}
    catalog=read(ci+'catalog.json')
    for e in catalog['experiments']:
        n=int(e['id'][1:])
        if 45<=n<=51:continue
        p=ci+e['id']+'/manifest.json';m=read(p);v=[]
        for name,c in m['configurations'].items():
            if name.startswith(('interaction','complete')):continue
            v.append((name,{**m,**c}))
        item=normalize('I.C','identical.classical',{**e,**ledger[e['id']],**m},p,workloads=m.get('required_workload_keys',[]),variants=v or [('pending',m)])
        for arm in item['arms']:arm['workloads']=m['configurations'].get(arm['name'],{}).get('required_workload_keys',item['affected_workloads'])
        entries.append(item)
    t='experiments/trees_identical_20261006/'
    inv=read(t+'NEW_TREE_AB_INVENTORY.json')
    for e in inv['records']:
        path=next((str(p.relative_to(ROOT)) for p in (ROOT/t).glob('*/'+e['id']+'.json') if p.parent.name!='overlaps'),t+'NEW_TREE_AB_INVENTORY.json')
        raw=read(path) if path!=t+'NEW_TREE_AB_INVENTORY.json' else e
        controls=e.get('controls',[])
        workloads=unique([w for c in controls for w in c.get('full_dataset_recipes',[])])
        item=normalize('I.T','identical.trees',{**raw,**e},path,workloads=workloads,
            callers=[p for c in controls for p in c.get('production_callers',[])],variants=[(c['name'],c) for c in controls] or [('pending',{})])
        for arm,c in zip(item['arms'],controls):arm['workloads']=c.get('full_dataset_recipes',workloads)
        entries.append(item)
    for e in inv['classical_overlap_cards']:
        aliases.append(dict(id='I.C.'+e['id'],kind='cross_link',members=['I.T.'+x for x in e['shared_implementations']],reason=e['overlap_explanation']))
    nn='experiments/neural_identical_ab/arms.json'
    for e in read(nn)['experiments']:
        item=normalize('I.N','identical.neural.r3',e,nn)
        # Enumerate the finite, explicitly authored numerical subarms.
        parameter_options={'NN03':('MOJOLEARN_IDN_NEURAL_LEAF',[64,128,256]),'NN04':('MOJOLEARN_IDN_NEURAL_CHAINS',[2,4]),'NN09':('MOJOLEARN_IDN_NEURAL_STAGE_DEPTH',[1,2])}
        if e['id'] in parameter_options:
            key,values=parameter_options[e['id']]
            for value in values:
                arm=json.loads(json.dumps(item['arms'][0]));arm['name']=key.lower()+'-'+str(value);arm['id']=item['id']+':'+arm['name'];arm['A']['defines']=[d for d in arm['A']['defines'] if d.split('=')[0]!=key]+[key+'='+str(value)];item['arms'].append(arm)
        if e['id']=='NN09':
            for name,extra in [('padding1',['MOJOLEARN_IDN_NEURAL_STAGE_PAD=1']),('xor',['MOJOLEARN_IDN_NEURAL_STAGE_SWIZZLE=1']),('padding1-xor',['MOJOLEARN_IDN_NEURAL_STAGE_PAD=1','MOJOLEARN_IDN_NEURAL_STAGE_SWIZZLE=1'])]:
                arm=json.loads(json.dumps(item['arms'][0]));arm['name']=name;arm['id']=item['id']+':'+name;keys={d.split('=')[0] for d in extra};arm['A']['defines']=[d for d in arm['A']['defines'] if d.split('=')[0] not in keys]+extra;item['arms'].append(arm)
        entries.append(item)
    niroot='experiments/neural_identical_20261006/'
    nimap=read(niroot+'integration.json')
    for name in ['gemm_cnn','transformer_training','sequence','neural_aux']:
        p=niroot+name+'.json'
        for e in read(p)['experiments']:
            mapping=nimap['ideas'][e['id']]
            entries.append(normalize('I.N','identical.neural.v2',e,p,workloads=[dict(id=w,**nimap['workloads'][w]) for w in mapping['workloads']],bindings=mapping['binding_families']))
    fast_entries,fast_interactions=discover_fast_cards();entries+=fast_entries;interactions+=fast_interactions
    # Explicit equivalence after source reconciliation; narrower subarms keep IDs.
    for ni,nn,scope in [('NI24','NN28','owned ByteLM prefill cache omission'),('NI32','NN51','owned validated token admission'),('NI33','NN52','CE weights and logits gradient same cell'),('NI43','NN38','descending suffix seed cache'),('NI53','NN44','stable expert scatter')]:
        aliases.append(dict(id='I.N.'+ni+':default',kind='equivalent_implementation',canonical='I.N.'+nn+':default',scope=scope,legacy_controls_preserved=True))
    # Retained source-specified configurations, not the powerset of switches.
    for e in read(ci+'interactions.json')['interactions']+[dict(read(ci+'C01/manifest.json')['configurations']['complete_classical'], id='complete_classical')]:
        members=e.get('candidate_ids',[]);ident=e.get('id',e.get('configuration','complete'))
        item=normalize('I.C.X','identical.classical',dict(e,id=ident,title=ident),ci+'interactions.json',variants=[(e.get('configuration','combined'),e)],workloads=e.get('required_workload_keys',[]));item.update(kind='interaction',members=['I.C.'+x for x in members],rationale='Authored classical dataflow interaction; individual arms precede combined configuration');interactions.append(item)
    tree_records={e['original_id']:e for e in entries if e['lane']=='I.T'}
    overlaps={a['id'].rsplit('.',1)[-1]:a['members'] for a in aliases if a['kind']=='cross_link'}
    for e in read(t+'interactions.json')['interactions']:
        interactions.append(dict(id='I.T.X.'+e['id'],members=unique(x for m in e['members'] for x in overlaps.get(m,['I.T.'+m])),kind='interaction',rationale=e.get('scope','Authored tree stage interaction'),source_record=reference(t+'interactions.json',e['id']),selection_only=True))
    # Concrete complete-configuration proposals choose one schedule/graph per
    # seam. Alternatives remain individually selectable and visibly incompatible.
    groups=[('I.N.X.gemm-memory',['I.N.NN02','I.N.NN11','I.N.NN12'],'Streaming planes, fold and retained owner share workspace'),
            ('I.N.X.attention-training',['I.N.NN25','I.N.NN26','I.N.NN27','I.N.NN28'],'Norm, activation, rotary and training-cache passes in one block'),
            ('I.N.X.embedding-loss',['I.N.NN49','I.N.NN50','I.N.NN51','I.N.NN52'],'Embedding ownership and CE share token admission'),
            ('I.N.X.optimizer-arena',['I.N.NN55','I.N.NN56','I.N.NN60','I.N.NN62'],'Clipping, optimizer transaction and views share lifetimes'),
            ('I.N.X.cnn-memory',['I.N.NN14','I.N.NN45','I.N.NI10','I.N.NI14'],'Convolution tiles, ReLU and backward tape lifetimes'),
            ]+FAST_GROUPS
    for ident,members,why in groups:interactions.append(dict(id=ident,members=members,kind='interaction',rationale=why,selection_only=True))
    for lane in ('I.C','I.T','I.N','AF.C','AF.T','AF.N'):
        members=[e['id'] for e in entries if e['lane']==lane]
        interactions.append(dict(id=lane+'.X.complete-proposed',members=members,kind='complete_proposed',selection_only=True,
            rationale=COMPLETE_RATIONALE))
    # Full-dataset campaign decisions, 2026-10-06: these are COMPLETE proposed
    # configurations, not isolated tests of their constituent switches. Keep
    # selection_only=True and existing defaults unchanged. A=candidate,
    # B=incumbent; ratios below are scored whole-operation A/B (lower=faster),
    # one excluded warmup + one scored sample per arm. No significance claim.
    # Canonical evidence: experiments/six_lane_integration/measurements/20261006/
    # retained-pairs.json and controller-qualified receipts/; source freezes
    # below identify measured harness snapshots. Binary provenance remains
    # in the receipts; these are not measurements of current main.
    #
    # I.X.complete-proposed: full Taxi CV quality FAILED on BOTH vendors:
    #   LassoCV       NVIDIA 1.914155; AMD 1.544933.
    #   ElasticNetCV  NVIDIA 1.941959; AMD 1.351685.
    # Sources NVIDIA 1c773404b / AMD cf442daed; receipt IDs respectively
    # 96ac4d3d170baa9b8709, 6e33969bb9b101021356 (LassoCV) and
    # 3392ecb27af9675963d9, f3260b9ad432706adba9 (ElasticNetCV).
    # I.X classification quality FAILED on BOTH vendors:
    #   GaussianNB Taxi: NVIDIA 2.905433; AMD 5.365299.
    #   LDA Istella:     NVIDIA 1.248757; AMD 1.589235.
    # Sources NVIDIA db59bb955 / AMD 137caf270; receipts respectively
    # 3643733e60c05588ed87, 659b9236920edb90c199 (NB) and
    # da04cf28502e3d16dc99, 896a91284fe76be2f130 (LDA).
    # Do not promote this combined configuration or declare an individual
    # constituent rejected from these measurements. Source-only diagnoses:
    # cv-taxi-source-diagnosis.json and nvidia-nb-lda-source-diagnosis.json
    # beside the retained pairs; supported numerical repair remains pending.
    #
    # AF.X.complete-proposed: QR quality FAILED relative to baseline on both
    # full datasets: Istella A/B=4.191708, Taxi=1.646934 (db59bb955;
    # receipts 2268b1fe4abee7294d5e / 6df9e7692fcc24a89c0c).
    # Huber Istella also fails the saved task-quality gate: A=2.409183s,
    # B=2.404323s (47301d12b; receipt 4fa48ab7783acc171486). No promotion;
    # proposed numerical repairs require their own future frozen evidence.
    # Resample (55a815e13) Istella A/B=0.999712 has an INHERITED opponent
    # deficit: both arms have equal output hashes and mean-shift metric
    # 0.001946923534707672. This is not a new candidate quality regression.
    # Taxi A/B=1.020928 passes the retained matched-opponent task gate.
    # Receipts 047898b203cef197f8fa / 661a766183dd2fb07d65; diagnosis:
    # apple-qr-resample-source-diagnosis.json beside retained-pairs.json.
    # These combined outcomes do not reverse the separate F04/F19 promotion
    # recorded at resample/estimator.mojo (0f779ed5d, earlier six full pairs).
    #
    # I.X MLP full-v1, NVIDIA only, fa6009933: classification Taxi/Istella
    # A/B=0.997709/0.997946; regression Taxi=0.999468 (near-neutral timings),
    # regression Istella=1.028224 (observed 2.82% slower, retained loser).
    # Receipts 1ba37c58e15aeeb3e578 / 5db8117591bd18566130 /
    # e47dbe9078881fe5518f / b4c0c2f107efa97a3834, respectively.
    # Independent task-quality admission is pending; no matched AMD MLP pair.
    # Saved same-arm cross-vendor output agreement elsewhere does not supply
    # missing complete fitted-model state or qualify full identity. No new
    # default promotion is justified by these combined measurements.
    interactions.extend([
        *fast_cross_interactions(entries),
        dict(id='I.X.complete-proposed',members=[e['id'] for e in entries if e['mode']=='identical'],kind='complete_proposed',selection_only=True,rationale='Complete IDENTICAL proposal across classical, trees and reconciled neural source. All numerical columns share this configuration; Apple timing does not vote.'),
    ])
    for spec in read('experiments/six_lane_integration/interaction_specs.json')['interactions']:
        interactions.append(dict(spec,kind='interaction',selection_only=True,source_record=reference(spec['source'],spec['id'])))
    for e in entries+interactions:
        e.setdefault('qualification',dict(QUALIFICATION));e.setdefault('new_defaults_enabled',False)
    return entries,interactions,aliases


FAST_PREFIXES=('AF.',)


def is_fast(ident):
    return ident.startswith(FAST_PREFIXES)


def fast_slice():
    """The Apple fast part of catalog.json, generated from the card tables (the one source).

    Same discovery, normalization and reach augmentation as catalog_document(), restricted to the
    AF.* entries and interactions. catalog.json's AF.* rows are never edited by hand: run
    `python3 tools/six_lane_catalog.py --write-fast` after a card table changes; `--check-fast`
    fails when the card-derived fields of the committed rows differ from the tables.
    """
    entries=[]; interactions=[]
    fast_entries,fast_interactions=discover_fast_cards();entries+=fast_entries;interactions+=fast_interactions
    for ident,members,why in FAST_GROUPS:interactions.append(dict(id=ident,members=members,kind='interaction',rationale=why,selection_only=True))
    for lane in ('AF.C','AF.T','AF.N'):
        members=[e['id'] for e in entries if e['lane']==lane]
        interactions.append(dict(id=lane+'.X.complete-proposed',members=members,kind='complete_proposed',selection_only=True,rationale=COMPLETE_RATIONALE))
    interactions.extend(fast_cross_interactions(entries))
    for spec in read('experiments/six_lane_integration/interaction_specs.json')['interactions']:
        if is_fast(spec['id']):
            interactions.append(dict(spec,kind='interaction',selection_only=True,source_record=reference(spec['source'],spec['id'])))
    for e in entries+interactions:
        e.setdefault('qualification',dict(QUALIFICATION));e.setdefault('new_defaults_enabled',False)
    augment(entries,[])
    return entries,interactions


AUGMENTED_GAP='Define not referenced in retained Mojo source: '


def card_fields(item):
    """An entry without the fields augment() derives from the Mojo source graph."""
    out={k:v for k,v in item.items() if k not in ('source_binding_reach','source_binding_reach_policy')}
    if 'arms' in out:
        out['arms']=[{**{k:v for k,v in arm.items() if k not in ('define_sources','equivalence')},
                      'source_gaps':[g for g in arm.get('source_gaps',[]) if not g.startswith(AUGMENTED_GAP)]} for arm in out['arms']]
    return out


def _splice(old,new):
    keep=[x for x in old if not is_fast(x['id'])]
    at=next((i for i,x in enumerate(old) if is_fast(x['id'])),len(old))
    at=len([x for x in old[:at] if not is_fast(x['id'])])
    return keep[:at]+new+keep[at:]


def write_fast(path=None):
    path=Path(path or STORE/'catalog.json')
    doc=json.loads(path.read_text())
    entries,interactions=fast_slice()
    doc['entries']=_splice(doc['entries'],entries);doc['interactions']=_splice(doc['interactions'],interactions)
    path.write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
    return len(entries),len(interactions)


def check_fast(path=None):
    """Problems where catalog.json's AF.* rows differ from the card tables (empty when fresh)."""
    doc=json.loads(Path(path or STORE/'catalog.json').read_text())
    entries,interactions=fast_slice()
    problems=[]
    for key,new in (('entries',entries),('interactions',interactions)):
        old={x['id']:x for x in doc[key] if is_fast(x['id'])}
        fresh={x['id']:x for x in new}
        problems+=[f'{key}: {i} not generated from the tables' for i in sorted(set(old)-set(fresh))]
        problems+=[f'{key}: {i} missing from catalog.json' for i in sorted(set(fresh)-set(old))]
        problems+=[f'{key}: {i} differs from the tables' for i in sorted(set(old)&set(fresh)) if card_fields(old[i])!=card_fields(fresh[i])]
    return problems


def source_graph():
    # a file under src/ (the Mojo import root, 2026-12-09) is named import-root-relative, as its imports resolve; a
    # file outside it keeps its repository path
    files={}
    for p in ROOT.rglob('*.mojo'):
        if '.git' in p.parts or '.pixi' in p.parts:continue
        rel=str(p.relative_to(ROOT))
        files[rel[4:] if rel.startswith('src/') else rel]=p
    paths=set(files)
    graph={};texts={}
    for path in paths:
        text=files[path].read_text();texts[path]=text;imports=[]
        for name in re.findall(r'^\s*from\s+([\w.]+)\s+import',text,re.M):
            rel=name.replace('.','/')
            if rel+'.mojo' in paths:imports.append(rel+'.mojo')
            elif rel+'/__init__.mojo' in paths:imports.append(rel+'/__init__.mojo')
        graph[path]=set(imports)
    closures={}
    # the root is the C library's entry (the old package's image entries bindings/_mojolearn*.mojo were the roots until
    # lane old-python-core deleted bindings/, 2026-12-08)
    for binding in sorted(p for p in paths if p=='capi/mojolearn_core_capi.mojo'):
        seen=set();todo=[binding]
        while todo:
            p=todo.pop()
            if p in seen:continue
            seen.add(p);todo.extend(graph.get(p,()))
        closures[binding]=seen
    return closures,texts


def catalog_document():
    entries,interactions,aliases=discover();augment(entries,aliases)
    return dict(schema='mojolearn.six-lane-catalog/1',base_main=read('experiments/six_lane_integration/inputs.json')['base_main'],entries=entries,interactions=interactions,aliases=aliases,qualification=dict(QUALIFICATION))


def augment(entries,aliases):
    """Source-graph reach and define sources for each entry (not card fields)."""
    closures,texts=source_graph()
    alias_map={a['id']:a for a in aliases if a['kind']=='equivalent_implementation'}
    for e in entries:
        paths={p.split(':')[0] for p in e['implementation_paths']+e['production_callers']}
        e['source_binding_reach']=[b for b,reach in closures.items() if paths & reach]
        e['source_binding_reach_policy']='Conservative import closure, not observed runtime reach or template instantiation proof.'
        for arm in e['arms']:
            if arm['id'] in alias_map:arm['equivalence']=alias_map[arm['id']]
            arm['define_sources']={d.split('=')[0]:[p for p,t in texts.items() if d.split('=')[0] in t and not (p=='core/six_lane_experiment_guards.mojo' or (p.startswith('core/experiment_guards_') and p.count('/')==1))] for d in arm['A']['defines']}
            missing=[d for d,ps in arm['define_sources'].items() if not ps]
            arm['source_gaps'] += [AUGMENTED_GAP+d for d in missing]


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write-fast',action='store_true',help="regenerate catalog.json's AF.* rows from the Apple fast card tables")
    mode.add_argument('--check-fast',action='store_true',help="fail when catalog.json's AF.* rows differ from the card tables")
    args=parser.parse_args(argv)
    if args.write_fast:
        n,m=write_fast();print(json.dumps(dict(fast_entries=n,fast_interactions=m)));return 0
    problems=check_fast();print(json.dumps(dict(stale=problems[:20],count=len(problems))));return int(bool(problems))


if __name__=='__main__':
    raise SystemExit(main())
