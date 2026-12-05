#!/usr/bin/env python3
"""Read-only admission of installed Linux surface evidence; never invokes a GPU."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
# The release rehearsal (bindings/check_ext_lists.py) executes this file by path to compare
# CLASSICAL_FAST; tools/ is then not on sys.path, so the sibling import needs it (2026-10-24).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_modes import record_modes  # noqa: E402

MODES = {'fast': 0, 'identical': 1}
# Every binding of _backend._MODULES except the byte LM, which expected_bindings
# adds when packaged. bindings/check_ext_lists.py holds this set to _MODULES.
BINDINGS = {'_mojolearn' + suffix for suffix in ('', '_pkpd', '_gbdt', '_estimators', '_decomp', '_density','_rf', '_trees',
            '_svm', '_iforest', '_dart', '_solver', '_linkage', '_metrics', '_spectral', '_umap', '_score', '_preprocessing', '_tsa', '_linalg', '_arima', '_training', '_gp',
            '_mamba', '_transformer', '_kernel_methods', '_mixture', '_hdbscan', '_resample', '_ivf',
            '_embedding', '_nlme', '_nlme_ext',
            # nf-integrate-1 (2026-12-01): the manifest nf families
            '_pharmadev', '_mcrisk', '_geostat', '_chem')}
CORPUS_CASES = ('base_b2_l4_d8', 'mamba2/m2_base_b2_l4_d32',
                'mamba3/m3_base_b2_l4_d32')
SURFACES = ('smoke', 'umap', 'umap-transform', 'umap-quality', 'ordered-rmse', 'mamba', 'transformer', 'arima')
FIXTURES = {
    'cubic128_interleaved64_64': (64, 64, 2),
    'saddle_grid64_cellcenters49': (64, 49, 3),
    'cubic256_interleaved128_128_seed3': (128, 128, 2),
    'cubic256_interleaved128_128_seed41': (128, 128, 2),
    'saddle_grid128_cellcenters105_seed11': (128, 105, 3),
    'saddle_grid128_cellcenters105_seed29': (128, 105, 3),
}


BYTE_LM_PROFILE = 'mojolearn.byte-lm.b2-l32-d32-h4-kv2-ff64-v256-blocks2.fp32.v1'

# THE HOST (CPU) BINDINGS A WHEEL CARRIES, read from the one declaration of
# the CPU surface (bindings/mojolearn/host_surface.py, the packaging lane
# 2026-09-14) BY PATH: that file imports nothing from the package, so this
# module stays the read-only admission side and never imports mojolearn. It
# is read from THIS checkout, beside the BINDINGS constant above, never from
# a fixture root. Until 0.8.5 the byte LM's was the only host binding and it
# was spelled by name in seven files.
_HOST_SURFACE = Path(__file__).resolve().parent.parent / 'bindings/mojolearn/host_surface.py'


def wheel_host_bindings():
    """The basenames of every host binding the wheels carry, in manifest
    order (`_mojolearn_byte_lm_host`, `_mojolearn_forest_host`, ...)."""
    spec = importlib.util.spec_from_file_location('mojolearn_host_surface_admission', _HOST_SURFACE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tuple(module.wheel_bindings())


def wheel_host_members():
    """The same, as wheel member paths under mojolearn/host/."""
    return tuple('mojolearn/host/' + name + '.so' for name in wheel_host_bindings())


def expansion_gpu_bindings(tier):
    """The expansion lanes' GPU bindings for `tier` ('all', 'classical',
    'identical-only'), read from the manifest's per-lane fragments by path
    (lane/algos-prep, 2026-09-27); empty until a lane declares one."""
    spec = importlib.util.spec_from_file_location('mojolearn_host_surface_admission', _HOST_SURFACE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tuple(module.expansion_gpu_bindings(tier))



# THE LINUX GPU PLUGIN PACKAGES (2026-09-25): mojolearn-nvidia carries
# mojolearn/cuda/..., mojolearn-amd carries mojolearn/hip/..., the core
# carries neither. The one table is bindings/mojolearn/gpu_plugins.py, read BY
# PATH like the host manifest above, so this module still never imports the
# package; the packer, the wheel audit and check_ext_lists read it here.
_GPU_PLUGINS = Path(__file__).resolve().parent.parent / 'bindings/mojolearn/gpu_plugins.py'
_GPU_PLUGINS_MODULE = None


def load_gpu_plugins():
    """bindings/mojolearn/gpu_plugins.py, loaded by path once."""
    global _GPU_PLUGINS_MODULE
    if _GPU_PLUGINS_MODULE is None:
        spec = importlib.util.spec_from_file_location('mojolearn_gpu_plugins_admission', _GPU_PLUGINS)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _GPU_PLUGINS_MODULE = module
    return _GPU_PLUGINS_MODULE
BYTE_FILES = {'byte-lm-identical.json', 'byte-lm-before.json', 'byte-lm-after.json', 'byte-lm-restored.json'}
# DEVIATION 2290. The combined Linux profile is `release-linux3`; the sets it
# carries are the registry's (RELEASE_ARCHES below), not a version.
# It was authored as `release-0.6.1`, a number that was never published; that
# name stays accepted as a deprecated alias mapping to the same code path, so
# the retained 2026-09-07 preparation evidence and the older documents still
# parse. Everything emitted says RELEASE_PROFILE. The version the profile ships
# is never a literal on the release path: release_version() below is the ONE
# reader of bindings/mojolearn/_version.py, shared by the packer, the release
# qualification checker and the alpha artifact verifier.
RELEASE_PROFILE = 'release-linux3'
RELEASE_PROFILES = frozenset({RELEASE_PROFILE, 'release-0.6.1'})

# THE RELEASE CONTRACT IS THE REGISTRY (2026-10-20). Which architecture sets a
# Linux release carries is bindings/mojolearn/gpu_plugins.py, the table the
# loader and the packer read, never a second spelling here:
#
# - REQUIRED: gpu_plugins.required_sets(vendor) -- every native slot's first
#   spelling (cuda/sm_89, hip/gfx942) plus the shipped PTX slot (cuda/sm_80,
#   packed into the mojolearn-nvidia wheel at mojolearn/cuda_ptx/sm_80 (2026-11-05)
#   and keyed cuda/sm_80 at the build layout). The PTX set is a set like any
#   other: built by its own leg, proved by its own build proof, qualified under
#   its own runtime key (Andrew 2026-10-10: PTX is a normal target; no flag).
# - OPTIONAL: every other architecture the vendor row registers (Hopper
#   sm_90/sm_90a, Blackwell sm_100.. sm_121a). A release may carry one, and a
#   carried one is checked like a required set, but none is required (0.8.37:
#   with sm_90a the NVIDIA wheel exceeds PyPI's 100 MiB file limit).
#
# DEVIATION 2293 still holds per hardware slot: the compiler emits sm_90a for
# sm_90 on an H100, so a slot may be spelled either way (sm_N or sm_Na), but
# never filled twice. An unregistered architecture is refused.
_REGISTRY = load_gpu_plugins()
LINUX_VENDORS = ('cuda', 'hip')

#: Each plugin's required sets, 'vendor/arch' (gpu_plugins.required_sets):
#: the split profile packs `mojolearn-nvidia` (native + PTX) from
#: PLUGIN_ARCHES['cuda'] and `mojolearn-amd` from PLUGIN_ARCHES['hip'].
PLUGIN_ARCHES = {vendor: frozenset('/'.join(k) for k in _REGISTRY.required_sets(vendor))
                 for vendor in LINUX_VENDORS}
#: Each plugin's registered but optional sets (Hopper, Blackwell).
OPTIONAL_ARCHES = {vendor: frozenset(vendor + '/' + a for a in _REGISTRY.plugin(vendor)['arches'])
                   - PLUGIN_ARCHES[vendor] for vendor in LINUX_VENDORS}
#: The sets a release of both vendors must carry.
RELEASE_ARCHES = frozenset().union(*PLUGIN_ARCHES.values())
#: Every set a release may carry and a qualification may be keyed by.
REGISTERED_ARCHES = RELEASE_ARCHES.union(*OPTIONAL_ARCHES.values())


def normalise_arch(key):
    """The hardware slot of a 'vendor/arch' key: an architecture-specific
    CUDA spelling collapses onto its family ('cuda/sm_90a' -> 'cuda/sm_90');
    everything else is returned unchanged."""
    vendor, _, arch = key.partition('/')
    return key[:-1] if vendor == 'cuda' and re.fullmatch(r'sm_[0-9]+a', arch) else key


def plugin_arch_set_ok(vendor, keys):
    """True when `keys` is a complete release set of `vendor`'s plugin: every
    required set, optionally registered optional sets, nothing else, and no
    hardware slot filled twice (sm_N and sm_Na)."""
    keys = list(keys)
    found = set(keys)
    return (len(keys) == len(found) and all(k.split('/')[0] == vendor for k in keys)
            and PLUGIN_ARCHES[vendor] <= found <= PLUGIN_ARCHES[vendor] | OPTIONAL_ARCHES[vendor]
            and len({normalise_arch(k) for k in found}) == len(found))


def arch_set_ok(keys):
    """True when `keys` is a complete release set of both vendors."""
    keys = list(keys)
    return all(plugin_arch_set_ok(v, [k for k in keys if k.split('/')[0] == v]) for v in LINUX_VENDORS) \
        and all(k.split('/')[0] in LINUX_VENDORS for k in keys)


def release_contract(vendors=LINUX_VENDORS):
    """The contract of `vendors` in words, for refusal messages."""
    return '; '.join(v + ': ' + ', '.join(sorted(PLUGIN_ARCHES[v])) + ' required'
                     + (', optional ' + ', '.join(sorted(OPTIONAL_ARCHES[v])) if OPTIONAL_ARCHES[v] else '')
                     for v in sorted(vendors))
VERSION_PATTERN = re.compile(r'''^__version__\s*=\s*(['"])([^'"]+)\1\s*$''', re.MULTILINE)


def release_version(root):
    """The release version: `__version__` in ROOT/bindings/mojolearn/_version.py."""
    match = VERSION_PATTERN.search((Path(root) / 'bindings/mojolearn/_version.py').read_text())
    require(match is not None, 'No __version__ in bindings/mojolearn/_version.py')
    return match[2]


def is_release_profile(audit):
    """True for the combined profile under its current name or its deprecated alias."""
    return audit.get('assembly_profile') in RELEASE_PROFILES


def expected_jobs(audit):
    # DEVIATION 2490: the smoke runs in every tier (it asserts the tree
    # lanes launch and every other binding refuses by name under fast);
    # every other surface is an identical-only family and
    # runs under identical alone.
    jobs = {('smoke', m) for m in record_modes(audit)} | {(s, 'identical') for s in SURFACES}
    if is_release_profile(audit):  # DEVIATION 2290
        jobs.add(('byte-lm', 'identical'))
    return jobs


# DEVIATION 2490 (2026-09-10): only the three tree bindings ship every tier.
# Every other binding is IDENTICAL only, so the fast set holds
# TIERED plus CLASSICAL_FAST and the identical set holds all of BINDINGS (plus the byte LM
# when packaged). bindings/check_ext_lists.py holds this set to
# mojolearn._backend._TIERED; it is spelled here because this module is the
# read-only admission side and never imports the package.
TIERED = frozenset({'_mojolearn_gbdt', '_mojolearn_rf', '_mojolearn_trees'})
# Classical ML ships the fast tier too (2026-09-25).
# bindings/check_ext_lists.py holds this to _backend._CLASSICAL_FAST.
CLASSICAL_FAST = frozenset({'_mojolearn' + suffix for suffix in (
    '', '_estimators', '_decomp', '_density','_svm', '_iforest', '_dart', '_solver', '_linkage', '_metrics', '_spectral', '_umap', '_score', '_preprocessing', '_tsa',
    '_linalg', '_arima', '_gp', '_kernel_methods', '_mixture', '_hdbscan',
    '_resample', '_ivf',
    # pharmacokinetic simulation (lane pk-ode-1, 2026-11-29)
    '_pkpd',
    # the manifest nf families (nf-integrate-1, 2026-12-01)
    '_pharmadev', '_mcrisk', '_geostat', '_chem',
    # the neural blocks (lane neural, 2026-09-27)
    '_training', '_mamba', '_transformer', '_embedding')})
# The expansion lanes' GPU bindings, appended and never spelled here:
# bindings/check_ext_lists.py holds the literal sets above to _backend's
# literals and this reader to the manifest (lane/algos-prep, 2026-09-27).
BINDINGS = BINDINGS | set(expansion_gpu_bindings('all'))
CLASSICAL_FAST = CLASSICAL_FAST | frozenset(expansion_gpu_bindings('classical'))


def expected_bindings(mode, byte_lm=False):
    if mode == 'identical':
        return BINDINGS | ({'_mojolearn_byte_lm'} if byte_lm else set())
    if mode == 'fast':
        return set(TIERED | CLASSICAL_FAST)
    raise ValueError('unknown numeric mode: ' + mode)


# THE MERGED BINDINGS (lane merged-bindings, 2026-10-20). A Linux set
# directory (<vendor>/<arch>/, <vendor>/<arch>/identical/, host/) ships either
# one <name>.so per binding ('per-binding') or one <stem>.so per group of
# bindings/merged_groups.json plus the index _mojolearn_merged.json that names
# each file's members ('merged'). The layout is read from the directory (an
# index present means merged), never from MOJOLEARN_MERGED_BINDINGS. The one
# reader is bindings/linux/merged_layout.py, loaded here by path so this
# module still never imports the package. Inventories keyed on .so keep the
# binaries in `extensions` / `host_extension`; the indexes, shipped and hashed
# like a binary, ride beside them in `merged_indexes`
# ({'<dir>/_mojolearn_merged.json': {'sha256': hex, 'files': {'<stem>.so': [members]}}}).
MERGED_INDEX = '_mojolearn_merged.json'
LAYOUTS = ('merged', 'per-binding')
HOST_GLOB = '_mojolearn_*_host.so'
_MERGED_LAYOUT = Path(__file__).resolve().parent.parent / 'bindings/linux/merged_layout.py'
_MERGED_LAYOUT_MODULE = None


def merged_layout():
    """bindings/linux/merged_layout.py, loaded by path once."""
    global _MERGED_LAYOUT_MODULE
    if _MERGED_LAYOUT_MODULE is None:
        spec = importlib.util.spec_from_file_location('mojolearn_merged_layout_admission', _MERGED_LAYOUT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MERGED_LAYOUT_MODULE = module
    return _MERGED_LAYOUT_MODULE


def expected_set_files(dir_key, byte_lm=False, layout='merged'):
    """{'<file>.so': [members]} one set directory ships in `layout`.

    `dir_key` is a numeric mode ('fast', 'identical') or 'host'. per-binding:
    one file per binding; merged: the bindings/merged_groups.json plan (its
    members are exactly the per-binding names; the plan and the binding
    lists are held equal by bindings/linux/build_sets.sh's manifest check)."""
    require(layout in LAYOUTS, 'Unknown binding layout: ' + str(layout))
    names = sorted(wheel_host_bindings()) if dir_key == 'host' else sorted(expected_bindings(dir_key, byte_lm))
    if layout == 'per-binding':
        return {n + '.so': [n] for n in names}
    plan = {f: sorted(m) for f, m in merged_layout().plan(dir_key, byte_lm).items()}
    require(sorted(n for m in plan.values() for n in m) == names,
            'bindings/merged_groups.json plan differs from the ' + dir_key + ' bindings')
    return plan


def expected_shipped_files(dir_key, byte_lm=False, layout='merged'):
    """Every file name one set directory ships in `layout`: its binaries, and
    the index when merged (sorted)."""
    files = sorted(expected_set_files(dir_key, byte_lm, layout))
    return files + ([MERGED_INDEX] if layout == 'merged' else [])


def index_record(path):
    """{'sha256': hex, 'files': {...}} of one on-disk index (merged_indexes row)."""
    files = merged_layout().read_index(Path(path).parent)
    require(files is not None, 'Missing merged index: ' + str(path))
    return {'sha256': sha(path), 'files': {f: list(m) for f, m in sorted(files.items())}}


def set_layout(prefix, binaries, indexes, names):
    """('merged' | 'per-binding', {'<file>.so': [members]}) of one set
    directory read from an inventory, never from the disk.

    `prefix` is the directory's member prefix ending in '/' (e.g.
    'mojolearn/cuda/sm_89/identical/'), `binaries` the .so basenames the
    inventory holds directly in it, `indexes` a merged_indexes map and `names`
    the bindings the directory must serve. Refuses a directory that mixes an
    own member file with the index, as merged_layout.layout does on disk."""
    names = set(names)
    binaries = set(binaries)
    row = indexes.get(prefix + MERGED_INDEX)
    if row is None:
        require(binaries == {n + '.so' for n in names},
                'Per-binding set differs from its bindings: ' + prefix)
        return 'per-binding', {n + '.so': [n] for n in sorted(names)}
    files = row.get('files') if isinstance(row, dict) else None
    require(isinstance(files, dict) and files and isinstance(row.get('sha256'), str)
            and re.fullmatch('[0-9a-f]{64}', row['sha256'])
            and all(isinstance(f, str) and f.endswith('.so') and '/' not in f and isinstance(m, list) and m
                    for f, m in files.items()), 'Invalid merged index record: ' + prefix)
    members = [n for m in files.values() for n in m]
    require(len(members) == len(set(members)), 'A member is in two merged files: ' + prefix)
    require(set(members) == names, 'Merged index members differ from the set bindings: ' + prefix)
    require(binaries == set(files), 'Merged files differ from their index: ' + prefix)
    return 'merged', {f: list(m) for f, m in files.items()}


def member_file(prefix, name, indexes):
    """The member path `name` loads from in the directory `prefix`: its merged
    file when the directory's index names it, else its own file."""
    row = indexes.get(prefix + MERGED_INDEX) or {}
    for f, m in (row.get('files') or {}).items():
        if name in m:
            return prefix + f
    return prefix + name + '.so'


def one_layout(layouts):
    """The one binding layout of an inventory; refuses mixing across sets."""
    layouts = set(layouts)
    require(len(layouts) <= 1, 'Sets mix the merged and per-binding layouts')
    return next(iter(layouts), 'per-binding')


def check_byte_lm_host(installed, audit):
    """The CPU TRAINING binding of an installed release wheel (DEVIATION 2680).

    Separate from check_byte_lm because this binary is not in
    `installed_bindings`: that inventory's every row is asserted to read back
    the leg's GPU vendor, and this one reads back 'cpu' by design and is loaded
    by path rather than through _backend's selector. A wheel that declared CPU
    training and shipped no binary would pass every other check here.
    """
    host = installed.get('installed_host_binding')
    require(isinstance(host, dict), 'Installed record carries no CPU training binding')
    require(host.get('vendor') == 'cpu' and host.get('numeric_mode') == 1,
            'Installed CPU training binding vendor/mode differs')
    # Its own file, or the merged host file the audited index names.
    member = member_file('host/', '_mojolearn_byte_lm_host', audit.get('merged_indexes') or {})
    require(host.get('sha256') == audit.get('host_extension_hashes', {}).get(member),
            'Installed CPU training binding differs from the wheel')


def check_host_bindings(installed, audit):
    """EVERY host binding of an installed release wheel (the packaging lane,
    2026-09-14): the installed record must carry one row per binding the
    manifest says a wheel ships, each read back as vendor cpu, IDENTICAL and
    the CPU kernel-matrix column, and each with the digest of the member in
    the audited wheel. A wheel that declared ten host families and installed
    nine would pass check_byte_lm_host and fail here."""
    rows = installed.get('installed_host_bindings')
    require(isinstance(rows, dict), 'Installed record carries no host binding inventory')
    hashes = audit.get('host_extension_hashes', {})
    for name in wheel_host_bindings():
        row = rows.get(name)
        require(isinstance(row, dict), 'Installed record lacks the host binding ' + name)
        require(row.get('vendor') == 'cpu' and row.get('numeric_mode') == 1 and row.get('column') == 'cpu',
                'Installed host binding read-back differs: ' + name)
        require(row.get('sha256') == hashes.get(member_file('host/', name, audit.get('merged_indexes') or {})),
                'Installed host binding differs from the wheel: ' + name)
    require(set(rows) == set(wheel_host_bindings()), 'Installed host binding inventory differs from the manifest')


def check_byte_lm(out, installed):
    import math
    for name in BYTE_FILES:
        require((out / name).stat().st_size <= 2 * 1024 * 1024, 'Byte-LM evidence too large')
    report = json.loads((out / 'byte-lm-identical.json').read_text())
    meta = report['metadata']
    require(report.get('schema') == 'mojolearn.installed-byte-lm-step.v1'
            and report.get('status') == 'PASS' and report.get('completed_steps') == 1,
            'Missing byte-LM one-step success')
    require(meta.get('native_profile') == BYTE_LM_PROFILE and meta.get('profile') == BYTE_LM_PROFILE
            and meta.get('native_numeric_mode') == 1 and meta.get('native_vendor') == installed['vendor']
            and meta.get('binding_sha256') == installed['installed_bindings']['_mojolearn_byte_lm']['sha256'],
            'Byte-LM installed profile/mode/vendor/binary differs')
    require(all(type(report[k]) in (int, float) and math.isfinite(report[k])
                for k in ('loss', 'evaluation_loss')), 'Nonfinite byte-LM loss')
    def floats(encoded):
        require(type(encoded) is str and len(encoded) == 34944 * 8, 'Wrong byte-LM array length')
        raw = bytes.fromhex(encoded)
        require(all(math.isfinite(x[0]) for x in struct.iter_unpack('<f', raw)), 'Nonfinite byte-LM array')
        return raw
    gradient = floats(report['gradients_hex'])
    require(any(x[0] != 0 for x in struct.iter_unpack('<f', gradient)), 'Zero byte-LM gradients')
    payloads = []
    expected = BYTE_FILES - {'byte-lm-identical.json'}
    require(set(report['checkpoint_sha256']) == expected, 'Missing checkpoint files')
    for name in ('byte-lm-before.json', 'byte-lm-after.json', 'byte-lm-restored.json'):
        require(sha(out / name) == report['checkpoint_sha256'][name], 'Checkpoint bytes changed')
        envelope = json.loads((out / name).read_text())
        payload = envelope['payload']
        require(envelope.get('schema') == 'mojolearn.small-byte-lm-json-checkpoint.v1'
                and envelope.get('payload_sha256') == hashlib.sha256(json.dumps(payload, sort_keys=True,
                    separators=(',', ':'), allow_nan=False).encode()).hexdigest(), 'Checkpoint payload hash differs')
        require(set(payload) == {'schema', 'profile', 'numeric_mode', 'parameter_names', 'parameter_shapes',
                'parameter_offsets', 'parameters', 'm', 'v', 'flags', 'completed_steps', 'next_batch_index',
                'config', 'data_schedule'} and payload.get('schema') == 'mojolearn.small-byte-lm-state.v1',
                'Incomplete checkpoint state schema')
        require(len(payload['parameter_names']) == len(set(payload['parameter_names'])) == 20
                and len(payload['parameter_shapes']) == 20 and len(payload['parameter_offsets']) == 21
                and payload['parameter_offsets'][0] == 0 and payload['parameter_offsets'][-1] == 34944,
                'Incomplete checkpoint parameter registry')
        for index, shape in enumerate(payload['parameter_shapes']):
            require(type(shape) is list and shape and all(type(d) is int and d > 0 for d in shape)
                    and math.prod(shape) == payload['parameter_offsets'][index + 1] - payload['parameter_offsets'][index],
                    'Invalid checkpoint parameter offsets')
        require(isinstance(payload['data_schedule'], dict) and payload['data_schedule']
                and payload['config'].get('kind') == 2, 'Missing schedule or AdamW configuration')
        require(payload.get('profile') == BYTE_LM_PROFILE and payload.get('numeric_mode') == 'identical',
                'Wrong checkpoint profile/mode')
        for key in ('parameters', 'm', 'v'):
            require(payload[key]['dtype'] == '<f4' and payload[key]['shape'] == [34944], 'Wrong state array')
            raw = floats(payload[key]['hex'])
            if key == 'v':
                require(all(x[0] >= 0 for x in struct.iter_unpack('<f', raw)), 'Negative second moments')
        require(payload['flags']['dtype'] == '<i4' and payload['flags']['shape'] == [20]
                and len(bytes.fromhex(payload['flags']['hex'])) == 80, 'Wrong optimizer flags')
        payloads.append(payload)
    before, after, restored = payloads
    require(after == restored, 'Restore/evaluation changed training state')
    require(before['completed_steps'] == before['next_batch_index'] == 0
            and after['completed_steps'] == after['next_batch_index'] == 1, 'Wrong step continuation')
    for key in ('parameters', 'm', 'v'):
        require(before[key]['hex'] != after[key]['hex'], 'Missing AdamW state update: ' + key)
    for key in ('m', 'v'):
        require(bytes.fromhex(before[key]['hex']) == bytes(34944 * 4), 'Initial moments not zero')
    # DEVIATION 2296: THE FLAGS DO NOT FLIP, AND THEY ARE NOT SUPPOSED TO.
    # This line used to require 20 zeros before and 20 ONES after, and it had
    # never been executed -- the first installed qualification ever run, on
    # gfx942, refused a correct wheel because of it.
    #
    # `flags` is `buf_initialized`, which training/checks/optimizer_fixture.mojo
    # documents as "SGD's per-tensor 'has the momentum buffer been created'
    # flag". The installed step runs kind=2 with momentum=0.0, which is AdamW:
    # no SGD momentum buffer is ever created, so the flag correctly stays 0 for
    # every tensor. tools/byte_lm_gradient_oracle.py, the reference checked
    # against PyTorch, says the same thing from the other side -- it makes
    # `flags_same` (initial_flags == post_flags) a PASS condition.
    #
    # So the rule is the oracle's rule. The flags start zeroed and the step
    # leaves them exactly as it found them; a kernel that scribbled on them
    # still fails here, which is what this line is actually for.
    require(bytes.fromhex(before['flags']['hex']) == bytes(80), 'Initial optimizer flags not zero')
    require(before['flags']['hex'] == after['flags']['hex'],
            'Optimizer step changed the buffer-initialized flags')
    mutable = {'parameters', 'm', 'v', 'flags', 'completed_steps', 'next_batch_index'}
    require({k:v for k,v in before.items() if k not in mutable} ==
            {k:v for k,v in after.items() if k not in mutable}, 'Step altered fixed checkpoint metadata')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources(root):
    paths = set((root / 'bindings/mojolearn').rglob('*.py'))
    paths.update((root / 'bindings/linux').glob('*.py'))
    paths.update((root / 'tools').glob('*.py'))
    paths.add(root / 'tools/linux_surface_qualification.sh')
    # Installed qualification scripts are witnessed separately from native builds.
    for name in ('release_linux_surface_qualification.sh', 'release_installed_checks.sh'):
        path = root / 'tools' / name
        if path.is_file():
            paths.add(path)
    # The installed Mamba surface gate reads these committed reference operands.
    if (root / 'tools/fixture_packs.py').is_file() and (root / 'checks/native_tests/fixtures/PACKS.txt').is_file():
        # Each case is tracked as one archive (tools/fixture_packs.py); recreate the case directories.
        subprocess.run([sys.executable, str(root / 'tools/fixture_packs.py'), 'unpack'], check=True,
                       stdout=subprocess.DEVNULL)
    for case in CORPUS_CASES:
        directory = root / 'checks/native_tests/fixtures/mamba' / case
        require((directory / 'x.f32').is_file(), 'Missing installed Mamba corpus: ' + case)
        paths.update(p for p in directory.rglob('*') if p.is_file())
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths)}


def check_bits(value, shape):
    require(value.get('shape') == list(shape), 'Unexpected array shape')
    rows = value.get('uint32', [])
    require(len(rows) == shape[0] and all(len(r) == shape[1] for r in rows), 'Truncated raw bits')
    cells = [v for row in rows for v in row]
    require(all(type(v) is int and 0 <= v <= 0xffffffff and (v & 0x7f800000) != 0x7f800000
                for v in cells), 'Invalid/nonfinite float32 bits')
    digest = hashlib.sha256(struct.pack('<' + 'I' * len(cells), *cells)).hexdigest()
    require(value.get('float32_le_sha256') == digest, 'Raw bits/hash disagree')


def check_quality(record, mode, binding_sha):
    require(record.get('status') == 'PASS' and record.get('profile') == 'expanded'
            and record.get('mode') == mode, 'Quality did not pass requested expanded mode')
    require(record.get('k') == 5 and record.get('thresholds') == {
        'trustworthiness': 0.85, 'retention': 0.35, 'minimum_control_margin': 0.15},
        'Quality contract changed')
    rows = record.get('results', [])
    require(len(rows) == len(FIXTURES) and {r.get('profile') for r in rows} == set(FIXTURES),
            'Missing, duplicate or unexpected quality fixture')
    for row in rows:
        require(row.get('passed') is True and row.get('binding_sha256') == binding_sha
                and row.get('binding_mode_code') == MODES[mode] and row.get('fitted_mode') == mode,
                'Quality installed binding/mode admission differs')
        n, q, d = FIXTURES[row['profile']]
        for name, shape in (('training_input', (n, 3)), ('query_input', (q, 3)),
                            ('training_embedding', (n, d)), ('query_embedding', (q, d))):
            check_bits(row[name], shape)
        require(set(row['controls']) == {'query_embedding_permutation', 'training_embedding_permutation'},
                'Missing quality controls')
        for metric, threshold in (('trustworthiness', 0.85), ('retention', 0.35)):
            measured = row['quality'][metric]
            control = max(c[metric] for c in row['controls'].values())
            require(threshold <= measured <= 1 and 0 <= control <= 1
                    and measured - control >= 0.15
                    and abs(row['control_margins'][metric] - (measured - control)) <= 1e-12,
                    'Quality threshold/control failure')


def verify(root, out):
    frozen = json.loads((out / 'qualification-sources.json').read_text())
    require(frozen == sources(root), 'Qualification source changed')
    audit = json.loads((out / 'wheel-audit.json').read_text())
    require(sha(audit['wheel']) == audit['sha256'], 'Wheel changed during qualification')
    expected = expected_jobs(audit)
    rows = [line.split('\t') for line in (out / 'results.tsv').read_text().splitlines()]
    require(len(rows) == len(expected) and all(len(r) == 3 for r in rows), 'Incomplete status inventory')
    require({(s, m) for s, m, _ in rows} == expected and all(status == '0' for _, _, status in rows),
            'Missing, duplicate or failed installed job')
    records = {}
    for surface, mode in sorted(expected):
        name = surface + '-' + mode
        require((out / (name + '.log')).is_file(), 'Missing job log')
        record = json.loads((out / (name + '.installed.json')).read_text())
        require(record.get('mode') == mode and record.get('vendor') == audit['qualification_vendor']
                and record.get('wheel_sha256') == audit['sha256'], 'Installed job provenance mismatch')
        package = Path(record['package']).parent
        require(package.is_relative_to(out / 'venv') and 'site-packages' in package.parts,
                'Package outside isolated installation')
        bindings = record['installed_bindings']
        require(set(bindings) == expected_bindings(mode, is_release_profile(audit)), 'Incomplete binding inventory')  # DEVIATION 2290
        for row in bindings.values():
            member = str(Path(row['path']).relative_to(package))
            require(row['sha256'] == audit['extension_hashes'].get(member), 'Binding differs from wheel')
            if 'mode_code' in row:
                require(row['mode_code'] == MODES[mode], 'Incorrect mode readback')
        if surface == 'umap-quality':
            check_quality(json.loads((out / (name + '.json')).read_text()), mode,
                          bindings['_mojolearn_umap']['sha256'])
        if surface == 'byte-lm':
            check_byte_lm(out, record)
            check_byte_lm_host(record, audit)
            check_host_bindings(record, audit)
        records[name] = sha(out / (name + '.installed.json'))
    return {'schema': 'mojolearn.linux.installed-surfaces.v1', 'status': 'PASSED',
            'vendor': audit['qualification_vendor'], 'wheel_sha256': audit['sha256'],
            'source_sha256': audit['source_sha256'], 'installed_records': records,
            'evidence_sha256': {p.name: sha(p) for p in sorted(out.iterdir())
                               if p.is_file() and p.name not in ('qualification.json', 'exit_code')},
            'scope': str(len(expected)) + ' installed jobs; byte-LM when present is one step only; UMAP six held-out quality fixtures per mode; not universal identity'}


# DEVIATION 2297: THE SMOKE TIER. Release policy, 2026-09-09.
#
# Re-proving every numerical surface on every architecture of every release
# mostly re-proves the same thing: the kernels are one source, and a compile
# failure for an architecture shows up at BUILD time, which is how the gfx942
# QR defect surfaced. What does NOT transfer between architectures, and what
# actually shipped broken once in 0.3.0, is the packaging: the wrong binary
# selected, a broken runtime closure, a set installed under a name it cannot
# serve. That is per-architecture risk and it is cheap to check.
#
# So: every architecture carries the SMOKE tier -- install, import, the
# selector's own read-back, and the smoke surface in all three modes. One
# architecture per vendor carries the FULL 25-job tier, plus any architecture
# whose kernels changed.
#
# A smoke column is NOT a pass for the jobs it did not run, and this function
# returns the ones it saw fail so the caller records them by name. Silence
# about a known failure is the thing this whole path exists to prevent.
SMOKE_JOBS = frozenset(('smoke', m) for m in MODES)


def smoke_retained(out):
    """Validate the reduced tier from the JOB FILES, not from the summary record.

    A driver run that fails late writes a short {"status": "FAILED", ...}
    qualification.json with no evidence inventory, so a smoke column cannot be
    read out of that record. It is read out of results.tsv and the smoke job's
    own installed records, which exist either way, and the wheel identity comes
    from wheel-audit.json.

    Returns (audit, failed_jobs). `failed_jobs` is every job in results.tsv with
    a non-zero status -- not fatal at this tier, but never dropped: the caller
    writes them into the admission record by name.
    """
    audit = json.loads((out / 'wheel-audit.json').read_text())
    rows = [line.split('\t') for line in (out / 'results.tsv').read_text().splitlines() if line.strip()]
    require(rows and all(len(r) == 3 for r in rows), 'Malformed retained statuses')
    seen = {(s_, m): r for s_, m, r in rows}
    smoke_jobs = {('smoke', m) for m in record_modes(audit)}
    require(smoke_jobs <= set(seen), 'Smoke surface missing from retained statuses')
    require(all(seen[j] == '0' for j in smoke_jobs), 'Smoke surface failed on this architecture')
    for mode in record_modes(audit):
        installed = json.loads((out / ('smoke-' + mode + '.installed.json')).read_text())
        require(installed.get('mode') == mode, 'Smoke record is for another mode')
        require(installed.get('vendor') == audit.get('qualification_vendor'),
                'Smoke record vendor differs from the audit')
        require(installed.get('wheel_sha256') == audit.get('sha256'),
                'Smoke run installed a different wheel than the audit describes')
        require(installed.get('selected_architecture', audit.get('runtime_architecture'))
                == audit.get('runtime_architecture'),
                'Smoke run selected a different architecture than the audit describes')
    failed = sorted('%s/%s' % j for j, r in seen.items() if r != '0')
    return audit, failed


# DEVIATION 2299: A DECLARED KNOWN FAILURE IS STILL A FAILURE.
#
# The smoke tier above is for "we did not run the full set". This is the other
# case: the column ran all 25 jobs, 24 passed, and the one that did not is a
# pre-existing open item this repository already tracks. Calling that column
# "smoke" would hide that it ran everything; silently passing it would hide the
# failure. So it stays FULL and the failing job is declared BY NAME against the
# document that records it as open.
#
# Nothing about the measurement changes. The job still failed, it is still
# reported, and it is written into the published admission record. What the
# declaration buys is that a KNOWN gap does not masquerade as an unknown one,
# and that an UNdeclared failure still refuses the release.
#
# The guards that make this auditable rather than a bypass:
#   * the job is named exactly, as "surface/mode"; a blanket allow is impossible
#   * a citation is required and must name a file that EXISTS in the source tree
#   * a declared job that actually PASSED is refused, so stale declarations rot
#     loudly instead of quietly widening the gate
#   * every declared failure is republished in the admission record
def read_declared_failures(out, source_root):
    """Parse KNOWN_FAILURES.json if present. Returns (allowed, entries)."""
    path = out / 'KNOWN_FAILURES.json'
    if not path.is_file():
        return frozenset(), []
    doc = json.loads(path.read_text())
    require(doc.get('schema') == 'mojolearn.linux.known-failures.v1',
            'Known-failure declaration has the wrong schema')
    entries = doc.get('failures')
    require(isinstance(entries, list) and entries, 'Known-failure declaration is empty')
    allowed = set()
    for entry in entries:
        job = entry.get('job', '')
        require(isinstance(job, str) and job.count('/') == 1 and all(job.split('/')),
                'Known failure must name one job as surface/mode: ' + repr(job))
        surface_name, mode = job.split('/')
        require(surface_name in SURFACES or surface_name == 'byte-lm',
                'Known failure names an unknown surface: ' + surface_name)
        require(mode in MODES, 'Known failure names an unknown mode: ' + mode)
        citation = entry.get('citation', '')
        require(isinstance(citation, str) and citation.strip(),
                'Known failure must cite the document that records it open: ' + job)
        require((Path(source_root) / citation).is_file(),
                'Known-failure citation does not exist in the source tree: ' + citation)
        require(isinstance(entry.get('reason'), str) and entry['reason'].strip(),
                'Known failure must give a reason: ' + job)
        allowed.add((surface_name, mode))
    return frozenset(allowed), entries


def retained(out, allowed=frozenset()):
    """Validate fetched evidence without dereferencing original remote paths."""
    record = json.loads((out / 'qualification.json').read_text())
    audit0 = json.loads((out / 'wheel-audit.json').read_text())
    if allowed:
        # DEVIATION 2299: a run with any failing job writes the short
        # {"status": "FAILED", "reason": ...} record with no evidence
        # inventory, so identity is taken from the audit and the job files.
        #
        # WHAT IS LOST HERE, STATED PLAINLY. The short record carries only
        # {status, reason}. The driver's own digests of each job file are gone
        # with it, so `installed_records` is rebuilt from the files as fetched
        # and the admission check that compares the two becomes circular for
        # this column. What still holds is everything wheel-audit.json binds:
        # the wheel sha256, the source inventory and its hash, the build proof
        # digest, the per-extension hashes and the architecture read-back. The
        # reduced guarantee is named in the admission record's scope so a
        # reader is not left to infer it.
        record = dict(record, vendor=audit0.get('qualification_vendor'),
                      wheel_sha256=audit0.get('sha256'),
                      source_sha256=audit0.get('source_sha256'),
                      installed_records={
                          s_ + '-' + m: sha(out / (s_ + '-' + m + '.installed.json'))
                          for s_, m in expected_jobs(audit0)})
    else:
        require(record.get('schema') == 'mojolearn.linux.installed-surfaces.v1'
                and record.get('status') == 'PASSED', 'Installed qualification did not pass')
        require((out / 'exit_code').read_text().strip() == '0', 'Qualification exit marker failed')
    evidence = record.get('evidence_sha256', {})
    audit = audit0
    expected = expected_jobs(audit)
    required = {'results.tsv', 'wheel-audit.json', 'qualification-sources.json',
                'installed-dependencies.txt', 'dependency-check.log'}
    required.update(s + '-' + m + suffix for s, m in expected
                    for suffix in ('.log', '.installed.json'))
    required.update('umap-quality-' + m + '.json' for s, m in expected if s == 'umap-quality')
    if ('byte-lm', 'identical') in expected:
        required.update(BYTE_FILES)
    if allowed:
        # The inventory is absent on a failed run; require the files themselves.
        for name in sorted(required):
            require((out / name).is_file(), 'Missing retained evidence file: ' + name)
    else:
        require(required <= set(evidence), 'Incomplete retained evidence inventory')
        for name, digest in evidence.items():
            require(Path(name).name == name and name not in ('.', '..'), 'Invalid evidence path')
            require(sha(out / name) == digest, 'Retained evidence hash differs: ' + name)
    rows = [line.split('\t') for line in (out / 'results.tsv').read_text().splitlines()]
    require(len(rows) == len(expected) and all(len(r) == 3 for r in rows), 'Incomplete retained statuses')
    require({(s_, m) for s_, m, _ in rows} == expected, 'Missing/duplicate retained statuses')
    failed = {(s_, m) for s_, m, r in rows if r != '0'}
    undeclared = failed - allowed
    require(not undeclared,
            'Failed installed job(s) not declared: ' + ', '.join(sorted('%s/%s' % j for j in undeclared)))
    stale = allowed - failed
    require(not stale,
            'Known-failure declaration is stale, these jobs PASSED: '
            + ', '.join(sorted('%s/%s' % j for j in stale)))
    installed = json.loads((out / 'umap-quality-identical.installed.json').read_text())
    require(installed.get('vendor') == record['vendor'] and installed.get('mode') == 'identical'
            and installed.get('wheel_sha256') == record['wheel_sha256'], 'Retained provenance mismatch')
    quality = json.loads((out / 'umap-quality-identical.json').read_text())
    check_quality(quality, 'identical', installed['installed_bindings']['_mojolearn_umap']['sha256'])
    if ('byte-lm', 'identical') in expected:
        check_byte_lm(out, json.loads((out / 'byte-lm-identical.installed.json').read_text()))
    return record, quality


def compare(left, right, left_allowed=frozenset(), right_allowed=frozenset()):
    # DEVIATION 2299: a column carrying declared known failures still takes part
    # in the cross-vendor comparison; its allowance travels with it.
    a, qa = retained(left, left_allowed)
    b, qb = retained(right, right_allowed)
    require({a['vendor'], b['vendor']} == {'cuda', 'hip'}, 'Comparison requires CUDA and HIP')
    require(a['source_sha256'] == b['source_sha256'], 'Different native build sources')
    def _sources(rec, out):
        ev = rec.get('evidence_sha256') or {}
        return ev.get('qualification-sources.json') or sha(Path(out) / 'qualification-sources.json')
    require(_sources(a, left) == _sources(b, right), 'Different qualification sources')
    ar = {r['profile']: r for r in qa['results']}
    br = {r['profile']: r for r in qb['results']}
    arrays = ('training_input', 'query_input', 'training_embedding', 'query_embedding')
    for name in FIXTURES:
        for field in (*arrays, 'parameters', 'transform_schedule', 'fitted_config', 'fitted_mode'):
            require(ar[name][field] == br[name][field], 'IDENTICAL mismatch: ' + name + '/' + field)
    return {'schema': 'mojolearn.linux.installed-umap-identity.v1', 'status': 'PASSED',
            'source_sha256': a['source_sha256'], 'fixtures': sorted(FIXTURES),
            'compared_arrays': len(FIXTURES) * len(arrays),
            'qualification_sha256': [sha(p / 'qualification.json') for p in (left, right)],
            'wheel_sha256': {r['vendor']: r['wheel_sha256'] for r in (a, b)},
            'scope': 'Six installed IDENTICAL fit/transform fixtures across AMD/NVIDIA; no other mode identity claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('snapshot', 'verify', 'compare'))
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    if args.action == 'compare':
        try:
            print(json.dumps(compare(root, out), indent=2))
            return 0
        except (ValueError, OSError, KeyError, TypeError, struct.error) as exc:
            print(json.dumps({'status': 'FAILED', 'reason': str(exc)}))
            return 1
    if args.action == 'snapshot':
        (out / 'qualification-sources.json').write_text(json.dumps(sources(root), indent=2) + '\n')
        (out / 'qualification.json').write_text('{"status": "INCOMPLETE"}\n')
        return 0
    try:
        result = verify(root, out)
    except (ValueError, OSError, KeyError, TypeError, struct.error) as exc:
        result = {'status': 'FAILED', 'reason': str(exc)}
    (out / 'qualification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    return 0 if result['status'] == 'PASSED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
